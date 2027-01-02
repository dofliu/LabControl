"""裝置設定：檔案來回、錯誤的位置、不保存密碼，以及由設定產生裝置。"""

import json
import random
import re
from datetime import date
from pathlib import Path

import pytest

from labcontrol import cli
from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Quantity
from labcontrol.io.calibration import CalibratedDevice, Calibration, Method
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    Direction,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    DeviceConfigError,
    create_device,
    dump_config,
    find_problems,
    load_config,
    parse_config,
    save_config,
)
from labcontrol.io.drivers import (
    Driver,
    DriverRegistry,
    ListedChannel,
    Secret,
    SecretError,
    Setting,
    SimulatedDriver,
    Target,
    UnknownDriverError,
    load_drivers,
    names_a_secret,
)
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

ANALOG, DIGITAL, PWM, SERVO, COUNTER = ChannelKind
INPUT, OUTPUT = Direction
DAY = date(2026, 12, 31)


class Bus(Driver):
    """和暫存器類似的驅動：通道由使用者列出，另外需要站號與密碼。"""

    type_id = "sample.bus"
    name = "匯流排"
    device = SimulatedDevice
    settings = (
        Setting(ParamSpec("station", "站號", 1, ParamKind.INTEGER, minimum=1, maximum=247)),
        Setting(ParamSpec("pause", "間隔", 0.01, unit="s", minimum=0.0)),
    )
    channel_settings = (
        Setting(
            ParamSpec(
                "register", "暫存器", 0, ParamKind.INTEGER, minimum=0, maximum=65535,
                description="暫存器的位址",
            ),
            required=True,
        ),
        Setting(
            ParamSpec(
                "format", "資料型別", "int16", ParamKind.CHOICE,
                choices={"int16": "16 位元整數", "float32": "單精度"},
            )
        ),
        Setting(ParamSpec("topic", "主題", "", ParamKind.TEXT)),
    )  # fmt: skip
    secrets = (Secret("password", "密碼"), Secret("login", "帳號", required=False))

    def targets(self):
        return ()

    def _create(self, setup):
        type(self).received = setup
        return SimulatedDevice(setup.name, [c.spec for c in setup.channels], timeout=setup.timeout)


BUS = Bus()


def listed(name="T1", *, unit="K", low=0.0, high=500.0, **settings):
    return ListedChannel(
        ChannelSpec(name, ANALOG, INPUT, low, high, unit), {"register": 7, **settings}
    )


def bus(**changes):
    return DeviceConfig(
        **{
            "name": "水槽",
            "driver": "sample.bus",
            "address": "10.0.0.5:502",
            "channels": [listed()],
        }
        | changes
    )


def line(raw_unit="V", unit="K", **extra):
    return Calibration(
        Method.TWO_POINT, (0.0, 5.0), (273.15, 373.15), raw_unit, unit, DAY, "示範", **extra
    )


# --- 檔案 ---


def random_config(rng):
    def number():
        return rng.choice([rng.uniform(-1e3, 1e3), rng.gauss(0, 1) * 1e-300, rng.randint(-9, 9)])

    def text():
        return "".join(rng.choices('aZ9 _-/.:溫度Ω"\\&<\n', k=rng.randint(1, 12)))

    names = rng.sample(["lines", "value", "unit", "key", "password", "from", "to", "A0", "T_1"], 5)

    def settings():
        values = [number(), text(), rng.random() < 0.5, Quantity(number(), "mV")]
        return dict(zip(rng.sample(["lines", "value", "unit", "a", "b"], 4), values, strict=True))

    channels = []
    for name in names[: rng.randint(0, 5)]:
        kind = rng.choice([ANALOG, DIGITAL, PWM, SERVO, COUNTER])
        direction = OUTPUT if kind in (PWM, SERVO) else rng.choice([INPUT, OUTPUT])
        direction = INPUT if kind is COUNTER else direction
        limits = {}
        if kind is ANALOG:
            low = number()
            limits = {"minimum": low, "maximum": low + 1 + rng.random(), "unit": rng.choice("VKA")}
        elif kind is SERVO:
            limits = {"minimum": 0.0005, "maximum": 0.001 + rng.random()}
        elif kind is COUNTER:
            limits = {"minimum": -rng.randrange(2**53), "maximum": rng.randint(1, 2**53)}
        spec = ChannelSpec(name, kind, direction, **limits, pin=rng.choice(["", "D9"]))
        channels.append(ListedChannel(spec, settings()))
    calibrations = {}
    for name in rng.sample(names, 2):
        method = rng.choice(list(Method))
        count = 2 if method is Method.TWO_POINT else rng.randint(3, 6)
        raw = sorted({rng.uniform(0, 5) for _ in range(count)})
        reference = [3 * x + rng.random() for x in raw]
        usable = None if method is Method.TABLE else rng.choice([None, (-1.0, 6.0)])
        calibrations[name] = Calibration(
            method, tuple(raw), tuple(reference), "V", "Pa", DAY, "依據 " + text(), usable
        )
    name = text().replace("\n", "") + "x"
    return DeviceConfig(
        name, "other.driver", "COM3", rng.uniform(1e-3, 9), settings(), channels, calibrations
    )


def test_random_configs_are_the_same_after_saving(tmp_path):
    """不需要安裝驅動；欄位名稱和檔案格式使用的名稱相同時也不受影響。"""
    rng = random.Random(20270102)
    for _ in range(300):
        config = random_config(rng)
        text = dump_config(config)
        again = parse_config(text)
        assert again == config
        assert dump_config(again) == text
    save_config(config, tmp_path / "a.lcdevice")
    assert load_config(tmp_path / "a.lcdevice") == config


def test_names_used_by_the_file_layout_can_stand_alone():
    """排版把只有 lines 的物件視為多行文字，因此另外確認。"""
    for name in ("lines", "value", "unit"):
        config = bus(channels=[listed(name)], settings={name: 3}, calibrations={name: line("K")})
        assert parse_config(dump_config(config)) == config


def test_file_is_plain_text():
    text = dump_config(bus(calibrations={"T1": line("K")}))
    data = json.loads(text)
    assert data["format"] == "labcontrol-device" and data["format_version"] == 1
    assert data["channels"][0]["settings"] == {"register": 7}
    assert "gain" not in text  # 係數重新計算，不會和校正點不一致


def test_counter_range_is_written_as_integers():
    spec = ChannelSpec("C0", COUNTER, INPUT, -(2**31), 2**31 - 1)
    text = dump_config(bus(channels=[ListedChannel(spec, {"register": 1})]))
    assert '"minimum": -2147483648' in text and '"maximum": 2147483647,' in text
    assert parse_config(text).channels[0].spec == spec


def edited(change, config=None):
    data = json.loads(dump_config(config or bus(calibrations={"T1": line("K")})))
    change(data)
    return json.dumps(data)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda d: d["channels"][0].update(minimum="0"), ["T1", "minimum"]),
        (lambda d: d["channels"][0].update(minimum=900), ["T1", "範圍"]),
        (lambda d: d["channels"][0].update(maximum=10**400), ["T1", "上限"]),
        (lambda d: d["channels"][0].update(unit="degC"), ["T1", "單位"]),
        (lambda d: d["channels"][0].pop("unit"), ["T1", "單位"]),
        (lambda d: d["channels"][0].update(kind="analogue"), ["T1", "種類", "analog（類比）"]),
        (lambda d: d["channels"][0].update(direction="in"), ["T1", "方向"]),
        (lambda d: d["channels"][0].update(scale=2), ["T1", "scale"]),
        (lambda d: d["channels"][0].pop("settings"), ["T1", "settings"]),
        (lambda d: d["channels"][0]["settings"].update(register=[1]), ["T1", "register"]),
        (lambda d: d["channels"][0].update(name="1T"), ["1T", "名稱"]),
        (lambda d: d["channels"].append(d["channels"][0]), ["T1", "重複"]),
        (lambda d: d["channels"].append(5), ["第 2 個通道"]),
        (lambda d: d["calibrations"]["T1"].update(day="昨天"), ["T1", "校正", "日期"]),
        (lambda d: d["calibrations"]["T1"].pop("basis"), ["T1", "校正", "basis"]),
        (lambda d: d.update(timeout=0), ["逾時時間"]),
        (lambda d: d.update(timeout=10**400), ["逾時時間"]),
        (lambda d: d.update(address=" "), ["位址"]),
        (lambda d: d.update(name="a\nb"), ["名稱"]),
        (lambda d: d.pop("driver"), ["driver"]),
        (lambda d: d.update(format="labcontrol-model"), ["裝置設定檔"]),
        (lambda d: d.update(format_version=2), ["第 2 版"]),
    ],
)
def test_wrong_files_name_the_channel_and_the_item(change, words):
    with pytest.raises(LabControlError) as caught:
        parse_config(edited(change))
    for word in words:
        assert word in str(caught.value)


def test_damaged_files_never_crash():
    """任一處換成其他型別的值，只會成功或得到有說明的錯誤。"""
    source = bus(
        settings={"pause": Quantity(5, "ms")}, calibrations={"T1": line("K", usable=(-1.0, 6.0))}
    )
    data = json.loads(dump_config(source))
    spots = []

    def walk(item):
        pairs = item.items() if isinstance(item, dict) else enumerate(item)
        for key, value in list(pairs):
            spots.append((item, key))
            if isinstance(value, (dict, list)):
                walk(value)

    walk(data)
    assert len(spots) > 35
    for holder, key in spots:
        kept = holder[key]
        for wrong in (None, True, -1, 0.5, 10**400, "", "x", "[", [], [1], [[1, 2]], {}, {"a": 1}):
            holder[key] = wrong
            try:
                find_problems(parse_config(json.dumps(data)), BUS)
            except LabControlError:
                pass
        holder[key] = kept
    assert parse_config(json.dumps(data)) == source


# --- 密碼 ---


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(password="hunter2"),
        lambda d: d["settings"].update(mqttPassword="hunter2"),
        lambda d: d["settings"].update(API_KEY="hunter2"),
        lambda d: d["settings"].update(accessToken="hunter2"),
        lambda d: d["channels"][0]["settings"].update(使用者密碼="hunter2"),
        lambda d: d["channels"][0].update(secret="hunter2"),
        lambda d: d["calibrations"]["T1"].update(passphrase="hunter2"),
        lambda d: d.update(address="mqtt://me:hunter2@10.0.0.5"),
        lambda d: d.update(address="me:hunter2@10.0.0.5"),
        lambda d: d["channels"][0]["settings"].update(topic="http://hunter2@10.0.0.5/a"),
    ],
)
def test_files_with_secrets_are_refused_without_repeating_them(change):
    with pytest.raises(DeviceConfigError, match="密碼") as caught:
        parse_config(edited(change))
    assert "hunter2" not in str(caught.value)
    assert "更換密碼" in caught.value.fix


@pytest.mark.parametrize(
    "config",
    [
        bus(settings={"password": "hunter2"}),
        bus(address="opc.tcp://me:hunter2@10.0.0.5:4840"),
        bus(channels=[listed(token="hunter2")]),
    ],
)
def test_secrets_are_never_written(config, tmp_path):
    with pytest.raises(DeviceConfigError) as caught:
        save_config(config, tmp_path / "a.lcdevice")
    assert "hunter2" not in str(caught.value)
    assert not list(tmp_path.iterdir())
    assert all("hunter2" not in str(issue) for issue in find_problems(config, BUS))


@pytest.mark.parametrize(
    "name", ["low_pass", "keypad", "register", "byte_order", "monkey", "topic"]
)
def test_ordinary_names_are_not_secrets(name):
    assert not names_a_secret(name)


def test_secrets_come_from_the_caller_or_the_environment():
    variable = Bus.secrets[0].variable(Bus.type_id)
    assert variable == "SAMPLE_BUS_PASSWORD"
    create_device(bus(), BUS, {"password": "甲"}, environ={variable: "乙"})
    assert dict(Bus.received.secrets) == {"password": "甲"}
    create_device(bus(), BUS, environ={variable: "乙"})
    assert dict(Bus.received.secrets) == {"password": "乙"}
    assert "乙" not in repr(Bus.received)
    with pytest.raises(SecretError, match="需要密碼") as caught:
        create_device(bus(), BUS, environ={})
    assert variable in caught.value.fix
    with pytest.raises(SecretError, match="不使用「pin」") as caught:
        create_device(bus(), BUS, {"password": "a", "pin": "hunter2"}, environ={})
    assert "hunter2" not in str(caught.value)


# --- 驅動的設定 ---


def test_driver_receives_checked_values_with_defaults():
    config = bus(settings={"pause": Quantity(5, "ms")}, timeout=2)
    device = create_device(config, BUS, {"password": "x"})
    setup = Bus.received
    assert dict(setup.settings) == {"station": 1, "pause": 0.005}
    assert dict(setup.channels[0].settings) == {"register": 7, "format": "int16", "topic": ""}
    assert (setup.name, setup.address, setup.timeout) == ("水槽", "10.0.0.5:502", 2.0)
    assert device.timeout == 2.0 and not isinstance(device, CalibratedDevice)


@pytest.mark.parametrize(
    ("changes", "channel", "item", "words"),
    [
        ({"settings": {"station": 300}}, None, "station", "站號.*超出範圍"),
        ({"settings": {"station": 1.5}}, None, "station", "站號.*型別"),
        ({"settings": {"pause": Quantity(1, "V")}}, None, "pause", "間隔.*單位"),
        ({"settings": {"speed": 1}}, None, "speed", "沒有設定「speed」"),
        ({"channels": [listed(register=-1)]}, "T1", "register", "暫存器.*超出範圍"),
        ({"channels": [listed(format="int8")]}, "T1", "format", "資料型別.*int8"),
        ({"channels": [listed(scale=2)]}, "T1", "scale", "沒有設定「scale」"),
        ({"channels": [listed(login="me")]}, "T1", "login", "不可存入"),
        ({"channels": []}, None, None, "沒有列出通道"),
        ({"calibrations": {"T9": line()}}, "T9", None, "沒有列出這個通道"),
        ({"calibrations": {"T1": line("V")}}, "T1", "校正", "單位是 K"),
        ({"driver": "sample.other"}, None, None, "sample.other"),
    ],
)
def test_wrong_settings_name_the_channel_and_the_item(changes, channel, item, words):
    config = bus(**changes)
    (issue,) = find_problems(config, BUS)
    assert (issue.channel, issue.item) == (channel, item)
    assert re.search(words, issue.reason)
    with pytest.raises(DeviceConfigError) as caught:
        create_device(config, BUS, {"password": "x"})
    assert caught.value.issues == (issue,)
    assert channel is None or f"通道「{channel}」" in str(caught.value)


def test_all_problems_are_listed_and_required_settings_cannot_be_omitted():
    missing = ListedChannel(ChannelSpec("T2", ANALOG, INPUT, 0.0, 1.0, "V"))
    found = find_problems(
        bus(channels=[listed(register=-1), missing], settings={"station": 0}), BUS
    )
    assert [(x.channel, x.item) for x in found] == [
        (None, "station"),
        ("T1", "register"),
        ("T2", "register"),
    ]
    assert "暫存器的位址" in found[2].fix


def test_blank_text_does_not_count_as_filled_in():
    class Topic(Bus):
        channel_settings = (Setting(ParamSpec("topic", "主題", "", ParamKind.TEXT), required=True),)

    channel = ListedChannel(listed().spec, {"topic": " "})
    (issue,) = find_problems(bus(channels=[channel]), Topic())
    assert (issue.channel, issue.item) == ("T1", "topic")


def test_driver_that_changes_the_channels_is_refused():
    class Careless(Bus):
        def _create(self, setup):
            spec = ChannelSpec("T1", ANALOG, INPUT, 0.0, 400.0, "K")
            return SimulatedDevice(setup.name, [spec])

    with pytest.raises(DeviceDataError, match="和設定列出的不同"):
        create_device(bus(), Careless(), {"password": "x"})


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"settings": (Setting(ParamSpec("password", "密碼", "", ParamKind.TEXT)),)}, "存入檔案"),
        ({"settings": Bus.settings * 2}, "兩個「station」"),
        ({"settings": [*Bus.settings]}, "settings 不合規定"),
        ({"settings": None}, "settings 不合規定"),
        ({"channel_settings": (ParamSpec("a", "甲", 1),)}, "channel_settings 不合規定"),
        ({"settings": (Setting(ParamSpec("a", "甲", [1], ParamKind.ARRAY)),)}, "陣列"),
        ({"settings": (Setting(ParamSpec("a", "甲", 1, unit="ms")),)}, "不是 SI 單位"),
        ({"secrets": ("password",)}, "secrets 不合規定"),
        ({"secrets": (Secret("a", "甲"), Secret("A", "乙"))}, "secrets 的名稱重複"),
        ({"_create": Driver._create}, "沒有實作"),
        ({"_create": Driver._create, "_identify": lambda *_: None}, "設定沒有使用"),
    ],
)
def test_drivers_with_wrong_descriptions_are_rejected(changes, reason):
    registry = DriverRegistry()
    registry.register(Bus)
    with pytest.raises(SpecError, match=reason):
        registry.register(type("X", (Bus,), {"type_id": "sample.x", **changes}))


# --- 通道由裝置查得的驅動 ---


class Board(Driver):
    """只實作原有介面的驅動，和序列埠驅動相同。"""

    type_id = "sample.board"
    name = "控制板"
    device = SimulatedDevice

    def targets(self):
        return (Target("P1"),)

    def _identify(self, address, timeout):
        channels = [
            ChannelSpec("AI0", ANALOG, INPUT, 0.0, 5.0, "V"),
            ChannelSpec("PWM0", PWM, OUTPUT),
        ]
        return SimulatedDevice(address, channels, timeout=timeout)


def test_existing_drivers_work_unchanged_with_calibrations():
    config = parse_config(
        dump_config(DeviceConfig("板", "sample.board", "P1", 0.3, calibrations={"AI0": line()}))
    )
    device = create_device(config, Board())
    assert device.name == "板" and device.timeout == 0.3  # 使用者取的名稱
    with device.connect("AI0"):
        assert device.read().values["AI0"] == 273.15
    wrong = DeviceConfig("板", "sample.board", "P1", calibrations={"AI9": line()})
    with pytest.raises(ChannelError) as caught:
        create_device(wrong, Board())
    assert caught.value.channel == "AI9"
    (issue,) = find_problems(DeviceConfig("板", "sample.board", "P1", channels=[listed()]), Board())
    assert "由裝置查得" in issue.reason


def test_address_alone_is_not_enough_for_drivers_that_need_a_config():
    for driver in (BUS, SimulatedDriver()):
        with pytest.raises(DeviceError, match="不能只由位址"):
            driver.identify("10.0.0.5")

    class Required(Bus):
        channel_settings, secrets = None, ()
        settings = (Setting(ParamSpec("station", "站號", 1, ParamKind.INTEGER), required=True),)

    with pytest.raises(DeviceError, match="不能只由位址"):
        Required().identify("P1")

    class Optional(Bus):
        channel_settings, secrets = None, ()

        def _create(self, setup):
            return SimulatedDevice(f"{setup.address}#{setup.settings['station']}")

    assert Optional().identify("P1").name == "P1#1"


# --- 由設定產生的模擬裝置 ---


def simulated(*channels, **changes):
    return DeviceConfig(
        **{"name": "練習", "driver": "labcontrol.simulated", "address": "simulated"}
        | {"channels": channels}
        | changes
    )


def test_simulated_device_from_a_file_runs_through_safe_outputs():
    heater = Calibration(Method.TWO_POINT, (0.0, 1.0), (0.0, 50.0), "1", "W", DAY, "示範")
    config = simulated(
        ListedChannel(ChannelSpec("AI0", ANALOG, INPUT, 0.0, 5.0, "V"), {"value": 2.5}),
        ListedChannel(ChannelSpec("DI0", DIGITAL, INPUT), {"value": 1}),
        ListedChannel(ChannelSpec("PWM0", PWM, OUTPUT)),
        calibrations={"AI0": line(), "PWM0": heater},
    )
    device = create_device(
        parse_config(dump_config(config)), load_drivers(simulated=True).get(config.driver)
    )
    assert device.simulated and device.name == "練習"
    with SafeOutputs(device, {"PWM0": OutputLimit(0.0, rate=float("inf"))}) as outputs:
        outputs.connect("AI0", "DI0")
        values = outputs.read("AI0", "DI0").values
        assert values["AI0"] == pytest.approx(323.15, abs=1e-9) and values["DI0"] is True
        outputs.enable()
        outputs.write({"PWM0": 20.0})
        assert device._device.output("PWM0") == pytest.approx(0.4, abs=1e-12)
    assert device._device.output("PWM0") == 0.0


@pytest.mark.parametrize(
    ("spec", "settings", "reason"),
    [
        (ChannelSpec("DI0", DIGITAL, INPUT), {"value": 0.5}, "不能是 0.5"),
        (ChannelSpec("DI0", DIGITAL, INPUT), {"noise": 0.5}, "不能加入雜訊"),
        (ChannelSpec("PWM0", PWM, OUTPUT), {"value": 0.5}, "不能設定讀值"),
        (ChannelSpec("C0", COUNTER, INPUT, 0, 255), {"value": 0.5}, "0.5 不是整數"),
        (ChannelSpec("C0", COUNTER, INPUT, 0, 255), {"noise": 0.5}, "不能加入雜訊"),
    ],
)
def test_simulated_device_refuses_settings_it_cannot_use(spec, settings, reason):
    with pytest.raises(ChannelError, match=reason) as caught:
        create_device(simulated(ListedChannel(spec, settings)), SimulatedDriver())
    assert caught.value.channel == spec.name


def test_simulated_noise_and_latency_are_used():
    spec = ChannelSpec("AI0", ANALOG, INPUT, 0.0, 5.0, "V")
    config = simulated(
        ListedChannel(spec, {"value": 2.0, "noise": 0.1}),
        settings={"latency": Quantity(0.1, "ms")},
    )
    device = create_device(config, SimulatedDriver())
    assert device.latency == pytest.approx(1e-4)
    with device.connect("AI0"):
        values = [device.read().values["AI0"] for _ in range(50)]
    assert len(set(values)) > 40 and abs(sum(values) / 50 - 2.0) < 0.1


def test_simulated_driver_is_only_listed_when_asked():
    """「連接裝置」與 labcontrol devices 已有模擬裝置，不重複列出。"""
    with pytest.raises(UnknownDriverError):
        load_drivers().get("labcontrol.simulated")


# --- 命令列與說明 ---


def test_command_line_checks_a_file_without_connecting(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(SimulatedDriver, "_create", lambda *_: pytest.fail("不可產生裝置"))
    spec = ChannelSpec("AI0", ANALOG, INPUT, 0.0, 5.0, "V")
    path = tmp_path / "a.lcdevice"
    save_config(simulated(ListedChannel(spec), calibrations={"AI0": line()}), path)
    assert cli.main(["devices", str(path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "練習：模擬裝置（模擬裝置）",
        "位址：simulated",
        "通道 AI0：類比輸入",
        "校正 AI0：兩點，2026-12-31",
        "設定沒有問題（沒有連線，不代表裝置可以使用）",
    ]
    save_config(simulated(ListedChannel(spec, {"gain": 2})), path)
    assert cli.main(["devices", str(path)]) == 1
    assert "[錯誤] 通道「AI0」：" in capsys.readouterr().out
    save_config(bus(), path)
    assert cli.main(["devices", str(path)]) != 0
    assert "sample.bus" in capsys.readouterr().err


def test_example_in_the_guide_prints_what_it_says(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("### 裝置設定檔\n")[1].split("\n### ")[0]
    code = re.search(r"```python\n(.*?)```", section, re.S)[1]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == re.search(r"```text\n(.*?)```", section, re.S)[1]
