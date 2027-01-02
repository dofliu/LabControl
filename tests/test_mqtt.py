"""MQTT 輸入：經由本機的代理伺服器訂閱、解析與檢查新舊；沒有實體的感測器。"""

import json
import math
import random
import shutil
import socket
import subprocess
import threading
import time
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import HOST, PASSWORD, USER, Relay, RunningBroker, Sensor, free_port

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io import mqtt
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
    WatchdogError,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    DeviceConfigError,
    create_device,
    dump_config,
    find_problems,
    parse_config,
)
from labcontrol.io.drivers import ListedChannel, load_drivers
from labcontrol.io.mqtt import MqttDriver
from labcontrol.io.safety import OutputLimit, SafeOutputs

ANALOG, DIGITAL, COUNTER = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.COUNTER
TOPIC = "lab/tank"


@pytest.fixture(autouse=True)
def no_password(monkeypatch):
    monkeypatch.delenv("LABCONTROL_MQTT_PASSWORD", raising=False)


@pytest.fixture(scope="module")
def shared():
    made = RunningBroker()
    yield made
    made.stop()


@pytest.fixture
def sensor(shared):
    made = Sensor(shared.port)
    yield made
    made.close()


def spec(kind=ANALOG, name="AI0", low=-1e6, high=1e6, unit="V"):
    if kind is DIGITAL:
        return ChannelSpec(name, kind, Direction.INPUT)
    if kind is COUNTER:
        return ChannelSpec(name, kind, Direction.INPUT, -(2**31), 2**31 - 1)
    return ChannelSpec(name, kind, Direction.INPUT, low, high, unit)


def listed(kind=ANALOG, *, name="AI0", topic=TOPIC, unit="V", **settings):
    if "payload_unit" in settings:
        settings["unit"] = settings.pop("payload_unit")
    return ListedChannel(spec(kind, name, unit=unit), {"topic": topic, **settings})


def config(port, *channels, address=HOST, **settings):
    return DeviceConfig(
        "水槽",
        "labcontrol.mqtt",
        f"{address}:{port}",
        1.0,
        {"max_age": 1.0, **settings},
        channels or (listed(),),
    )


def make(port, *channels, secrets=None, **settings):
    return create_device(config(port, *channels, **settings), MqttDriver(), secrets, environ={})


def until(device, error, seconds):
    """持續讀取，直到出現這種錯誤；傳回錯誤與經過的時間。"""
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        try:
            device.read()
        except DeviceError as found:
            assert isinstance(found, error), found
            return found, time.monotonic() - start
        time.sleep(0.005)
    raise AssertionError(f"{seconds} 秒內沒有指出問題")


def value_of(payload, kind=ANALOG, unit="V", **settings):
    """不經由代理伺服器，只解析一個訊息。"""
    if "payload_unit" in settings:
        settings["unit"] = settings.pop("payload_unit")
    defaults = {s.spec.name: s.spec.default for s in MqttDriver.channel_settings}
    found = ListedChannel(spec(kind, unit=unit), {**defaults, "topic": TOPIC, **settings})
    source = mqtt._Source.of(found)
    message = mqtt._Message(payload if isinstance(payload, bytes) else payload.encode())
    return source.value(message), source.time(message)


# --- 解析 ---


@pytest.mark.parametrize(
    ("payload", "field", "expected"),
    [
        ("25.5", "", 25.5),
        (" -1.5e-3\n", "", -0.0015),
        ("+.5", "", 0.5),
        ("7", "", 7.0),
        ('{"t": 3.25}', "t", 3.25),
        ('{"t": "3.25"}', "t", 3.25),  # 有些裝置把數字寫成文字
        ('{"a": {"b": [1, {"溫度": 9}]}}', "a.b.1.溫度", 9.0),
        ('{"0": 4}', "0", 4.0),
        ("[5, 6]", "1", 6.0),
    ],
)
def test_numbers_are_parsed(payload, field, expected):
    assert value_of(payload, field=field)[0] == expected


@pytest.mark.parametrize(
    ("payload", "field", "reason"),
    [
        ("", "", "不是數值"),
        ("nan", "", "不是數值"),
        ("inf", "", "不是數值"),
        ("1,5", "", "不是數值"),
        ("25.5 C", "", "不是數值"),
        ("1_000", "", "不是數值"),
        ("１２", "", "不是數值"),
        ("1e999", "", "太大"),
        ('{"t": 1}', "", "不是數值"),
        (b"\xff\xfe", "", "UTF-8"),
        ("{t: 1}", "t", "不是正確的 JSON"),
        ('{"t": NaN}', "t", "不是正確的 JSON"),
        ('{"t": Infinity}', "t", "不是正確的 JSON"),
        ("[" * 200_000, "t", "不是正確的 JSON"),
        ('{"t": ' + "9" * 5000 + "}", "t", "不是正確的 JSON"),
        ('{"t": ' + "9" * 400 + "}", "t", "太大"),
        ('{"t": 1e999}', "t", "太大"),
        ('{"t": null}', "t", "不是數值"),
        ('{"t": true}', "t", "不是數值"),
        ('{"T": 1}', "t", "沒有欄位"),
        ('{"t": 1}', "t.x", "沒有欄位"),
        ("[1]", "1", "只有 1 項"),
        ("[1]", "-1", "沒有欄位"),
        ("5", "t", "沒有欄位"),
    ],
)
def test_unusable_numbers_are_refused(payload, field, reason):
    with pytest.raises(mqtt._Unusable, match=reason) as caught:
        value_of(payload, field=field)
    assert len(str(caught.value)) < 120  # 不把整個訊息放進錯誤


@pytest.mark.parametrize(
    ("payload", "field", "expected"),
    [("ON", "", True), ("off", "", False), ("1", "", True), ("0", "", False),
     ('{"s": true}', "s", True), ('{"s": 0}', "s", False), ('{"s": "False"}', "s", False)],
)
def test_states_are_parsed(payload, field, expected):
    assert value_of(payload, DIGITAL, field=field)[0] is expected


@pytest.mark.parametrize("payload", ["", "2", "yes", "open", '{"s": 2}', '{"s": 1.0}', '{"s": []}'])
def test_unclear_states_are_refused(payload):
    with pytest.raises(mqtt._Unusable):
        value_of(payload, DIGITAL, field="s" if payload.startswith("{") else "")


@pytest.mark.parametrize(
    ("unit", "payload_unit", "payload", "expected"),
    [
        ("K", "degC", "25", 298.15),
        ("K", "degF", "212", 373.15),
        ("K", "K", "300", 300.0),
        ("K", "delta_degC", "5", 5.0),
        ("Pa", "bar", "1.5", 150000.0),
        ("rad/s", "rpm", "60", 2 * math.pi),
        ("V", "", "2", 2.0),
    ],
)
def test_units_are_converted(unit, payload_unit, payload, expected):
    found, _ = value_of(payload, unit=unit, payload_unit=payload_unit)
    assert found == pytest.approx(expected, rel=1e-12)


NOW = datetime(2027, 1, 2, 3, 4, 5, 250000, tzinfo=UTC)


@pytest.mark.parametrize(
    ("form", "value"),
    [
        ("unix", NOW.timestamp()),
        ("unix", str(NOW.timestamp())),
        ("unix_ms", round(NOW.timestamp() * 1000)),
        ("iso", "2027-01-02T03:04:05.25Z"),
        ("iso", NOW.astimezone(timezone(timedelta(hours=8))).isoformat()),
    ],
)
def test_source_times(form, value):
    payload = json.dumps({"v": 1, "at": value})
    found = value_of(payload, field="v", time_field="at", time_format=form)
    assert found == (1, pytest.approx(NOW.timestamp(), abs=1e-6))


@pytest.mark.parametrize(
    ("form", "value", "reason"),
    [
        ("iso", "2027-01-02T03:04:05", "沒有時區"),
        ("iso", "昨天", "ISO 8601"),
        ("iso", 5, "ISO 8601"),
        ("unix", "2027-01-02", "不是數值"),
        ("unix", None, "不是數值"),
    ],
)
def test_unusable_source_times(form, value, reason):
    payload = json.dumps({"v": 1, "at": value})
    with pytest.raises(mqtt._Unusable, match=reason):
        value_of(payload, field="v", time_field="at", time_format=form)


# --- 設定 ---


@pytest.mark.parametrize(
    ("channel", "reason"),
    [
        (listed(topic="lab/+/t"), "萬用字元"),
        (listed(topic="lab/#"), "萬用字元"),
        (listed(topic="lab/t "), "多餘的空白"),
        (listed(topic="lab\n"), "控制字元"),
        (listed(topic="$share/g/lab"), "共用的訂閱"),
        (listed(topic="x" * 65536), "太長"),
        (listed(topic=" "), "沒有填寫「主題」"),
        (listed(field="a..b"), "欄位「a..b」不合規定"),
        (listed(time_field="."), "時間的欄位「.」不合規定"),
        (listed(payload_unit="degC"), "不能換算"),
        (listed(DIGITAL, payload_unit="V"), "不能設定訊息的單位"),
        (
            ListedChannel(ChannelSpec("DO0", DIGITAL, Direction.OUTPUT), {"topic": TOPIC}),
            "MQTT 只能讀取",
        ),
    ],
)
def test_problems_are_found_before_connecting(channel, reason):
    (issue,) = find_problems(config(1, channel), MqttDriver())
    assert reason in issue.reason and issue.channel == channel.spec.name
    with pytest.raises(DeviceConfigError, match="通道"):
        make(1, channel)


def test_address_and_defaults():
    made = DeviceConfig("a", "labcontrol.mqtt", "mqtt://10.0.0.5", channels=(listed(),))
    (issue,) = find_problems(made, MqttDriver())
    assert "不可包含通訊方式" in issue.reason and ":1883" in issue.fix and "28500" not in issue.fix
    driver = load_drivers().get("labcontrol.mqtt")
    assert driver.needs_config and driver.targets() == ()
    assert driver.device.verification_label() == "尚未實機驗證"


def test_config_file_keeps_everything_but_the_password():
    made = config(1883, listed(field="a.b", payload_unit="mV"), username=USER, tls=True)
    text = dump_config(made)
    assert parse_config(text) == made and "password" not in text
    with pytest.raises(DeviceConfigError, match="password"):
        dump_config(config(1883, password=PASSWORD))


def test_outputs_are_never_possible():
    """沒有看門狗：即使略過設定的檢查，也不能選用輸出。"""
    device = make(1)
    with pytest.raises(WatchdogError):
        device.check_watchdog()
    with pytest.raises(DeviceError):
        SafeOutputs(device, {"AI0": OutputLimit(0.0, rate=1.0)})


# --- 經由代理伺服器 ---


def test_readings_follow_the_sensor(shared, sensor):
    """同一個主題的多個欄位與另一個主題；讀值和送出的內容比對。"""
    sensor.repeat("warm/up", "1")
    channels = (
        listed(name="T", unit="K", field="t", payload_unit="degC", topic="a"),
        listed(name="P", unit="Pa", field="p", payload_unit="kPa", topic="a"),
        listed(DIGITAL, name="S", field="s", topic="a"),
        listed(COUNTER, name="N", topic="b"),
    )
    rng = random.Random(1)
    sensor.repeat("a", '{"t": 0, "p": 0, "s": false}')
    sensor.repeat("b", "0")
    with make(shared.port, *channels).connect("T", "P", "S", "N") as device:
        sensor.quiet()
        time.sleep(0.05)
        for _ in range(50):
            t, p = rng.uniform(-50, 90), rng.uniform(0, 500)
            s, n = rng.random() < 0.5, rng.randrange(-(2**31), 2**31)
            sensor.send("a", json.dumps({"t": t, "p": p, "s": s}))
            sensor.send("b", str(n))
            expected = {"T": t + 273.15, "P": p * 1000, "S": s, "N": n}
            deadline = time.monotonic() + 2
            while (values := device.read().values) != pytest.approx(expected, rel=1e-12):
                assert time.monotonic() < deadline, (values, expected)
                time.sleep(0.001)
            assert type(values["S"]) is bool and type(values["N"]) is int
        assert device.read("T").values.keys() == {"T"}


def test_retained_message_is_never_a_reading(shared, sensor):
    topic = "kept"
    sensor.send(topic, "99", retain=True)
    device = make(shared.port, listed(topic=topic), max_age=0.4)
    start = time.monotonic()
    with pytest.raises(DeviceTimeoutError, match="只有代理伺服器保留的舊訊息") as caught:
        device.connect("AI0")
    assert 0.4 <= time.monotonic() - start < 1.5
    assert caught.value.channel == "AI0" and device.state is DeviceState.CLOSED
    sensor.repeat(topic, "5")
    with device.connect("AI0"):
        assert device.read().values["AI0"] == 5
    sensor.quiet()
    sensor.send(topic, b"", retain=True)  # 清除保留的訊息


def test_live_message_marked_as_retained_is_used(shared, sensor):
    """感測器每次都要求保留時，已經訂閱的電腦收到的仍是新的資料。"""
    sensor.send("always", "1", retain=True)
    device = make(shared.port, listed(topic="always"), max_age=3.0)
    timer = threading.Timer(0.3, lambda: sensor.send("always", "2", retain=True))
    timer.start()
    with device.connect("AI0"):
        assert device.read().values["AI0"] == 2
    timer.join()
    sensor.send("always", b"", retain=True)


def test_never_received(shared):
    with pytest.raises(DeviceTimeoutError, match="沒有收到任何訊息（主題「nothing」）"):
        make(shared.port, listed(topic="nothing"), max_age=0.3).connect("AI0")


def test_only_selected_channels_are_awaited(shared, sensor):
    sensor.repeat("used", "1")
    device = make(shared.port, listed(topic="used"), listed(name="X", topic="silent"))
    with device.connect("AI0"):
        assert device.read().values == {"AI0": 1}
    with device.connect():  # 沒有選用通道時只確認可以連線
        assert device.read().values == {}


def test_silence_is_reported_and_recovers(shared, sensor):
    sensor.repeat("pause", "1")
    with make(shared.port, listed(topic="pause"), max_age=0.5).connect("AI0") as device:
        sensor.quiet()
        error, seconds = until(device, DeviceTimeoutError, 3)
        assert "沒有新的訊息" in str(error) and 0.3 < seconds < 1.0
        assert device.state is DeviceState.OPEN
        sensor.repeat("pause", "2")
        time.sleep(0.2)
        assert device.read().values["AI0"] == 2


def test_bad_message_replaces_the_previous_reading(shared, sensor):
    """格式錯誤的訊息不可忽略後繼續使用前一個值。"""
    topic = "broken"
    sensor.repeat(topic, '{"v": 1}')
    with make(shared.port, listed(topic=topic, field="v"), max_age=5.0).connect("AI0") as device:
        sensor.quiet()
        for payload in ('{"v": "壞\x1b[2J"}', "{", '{"w": 1}', b"\xff", '{"v": 2e6}'):
            sensor.send(topic, payload)
            error, _ = until(device, DeviceDataError, 2)
            assert error.channel == "AI0" and "\x1b" not in str(error)
            sensor.send(topic, '{"v": 3}')
            time.sleep(0.05)
            assert device.read().values["AI0"] == 3


def test_source_time_decides_when_it_is_known(shared, sensor):
    """剛收到但很久以前量測的資料，以及時鐘不準的感測器。"""
    topic, offset = "timed", 0.0

    def payload():
        return json.dumps({"v": 1, "at": time.time() + offset})

    channel = listed(topic=topic, field="v", time_field="at")
    sensor.repeat(topic, payload)
    with make(shared.port, channel).connect("AI0") as device:
        assert abs(time.time() - device.read().time) < 1
        for offset, kind, reason in (
            (-30.0, DeviceTimeoutError, "秒前"),
            (30.0, DeviceDataError, "比電腦晚"),
        ):
            error, _ = until(device, kind, 2)
            assert reason in str(error)
            offset = 0.0
            time.sleep(0.2)
            device.read()


def test_reading_time_is_the_oldest_and_only_when_all_are_known(shared, sensor):
    base = time.time()
    sensor.repeat("t1", json.dumps({"v": 1, "at": base - 2}))
    sensor.repeat("t2", json.dumps({"v": 1, "at": base - 1}))
    sensor.repeat("t3", "1")
    timed = {"field": "v", "time_field": "at"}
    channels = (
        listed(name="A", topic="t1", **timed),
        listed(name="B", topic="t2", **timed),
        listed(name="C", topic="t3"),
    )
    with make(shared.port, *channels, max_age=60.0).connect("A", "B", "C") as device:
        assert device.read("A", "B").time == pytest.approx(base - 2, abs=1e-5)
        assert device.read("A", "C").time is None


def test_age_includes_the_time_asleep(monkeypatch):
    """電腦休眠時單調時鐘可能停止，仍須由日期時間發現資料已經太舊。"""
    message = mqtt._Message(b"1")
    later = time.time() + 3600
    monkeypatch.setattr(mqtt.time, "time", lambda: later)
    assert message.age == pytest.approx(3600, abs=5)


# --- 代理伺服器的問題 ---


def test_closed_connection_is_reported_and_not_reconnected(shared, sensor):
    relay = Relay(shared.port)
    sensor.repeat(TOPIC, "1")
    device = make(relay.port).connect("AI0")
    relay.close()
    error, seconds = until(device, DeviceLostError, 2)
    assert seconds < 1 and "代理伺服器的連線中斷" in str(error)
    assert device.state is DeviceState.LOST
    with pytest.raises(DeviceError, match="連線已中斷"):
        device.read()
    device.close()
    with pytest.raises(DeviceError, match="拒絕連線"):
        device.connect("AI0")
    assert device.state is DeviceState.CLOSED


def test_network_stall_is_reported_within_the_age_limit(shared, sensor):
    """連線沒有關閉，只是不再送來任何內容。"""
    sensor.repeat("stall", "1")
    relay = Relay(shared.port)
    device = make(relay.port, listed(topic="stall"), max_age=0.5).connect("AI0")
    relay.stall()
    _, seconds = until(device, DeviceTimeoutError, 3)
    assert seconds < 1
    device.close()
    relay.close()


def test_network_stall_is_reported_before_a_long_age_limit(shared, sensor, monkeypatch):
    """資料的期限很長時，由定期的詢問發現代理伺服器沒有回應。"""
    monkeypatch.setattr(mqtt, "KEEPALIVE", 1)
    sensor.repeat("stall2", "1")
    relay = Relay(shared.port)
    device = make(relay.port, listed(topic="stall2"), max_age=600.0).connect("AI0")
    time.sleep(2.5)
    device.read()  # 正常時詢問有得到回應
    relay.stall()
    _, seconds = until(device, DeviceLostError, 8)
    assert seconds < 5
    device.close()
    relay.close()


@pytest.mark.parametrize("closes", [True, False])
def test_something_else_is_listening(monkeypatch, closes):
    monkeypatch.setattr(mqtt, "CONNECT_TIMEOUT", 0.5)
    with socket.create_server((HOST, 0)) as server:
        device = make(server.getsockname()[1])
        if closes:
                    threading.Thread(target=lambda: server.accept()[0].close(), daemon=True).start()
        kind, reason = (
            (DeviceLostError, "時中斷") if closes else (DeviceTimeoutError, "0.5 秒內沒有回應")
        )
        with pytest.raises(kind, match=reason):
            device.connect("AI0")
    assert device.state is DeviceState.CLOSED


def test_connections_do_not_disturb_each_other(shared, sensor):
    """代號不同，因此兩個連線可以同時使用；關閉其中一個不影響另一個。"""
    sensor.repeat("both", "1")
    first = make(shared.port, listed(topic="both")).connect("AI0")
    second = make(shared.port, listed(topic="both")).connect("AI0")
    first.close()
    time.sleep(0.1)
    assert second.read().values["AI0"] == 1
    second.close()


# --- 帳號、權限與加密 ---


@pytest.fixture(scope="module")
def guarded(tmp_path_factory):
    from pwdlib.hashers.argon2 import Argon2Hasher

    path = tmp_path_factory.mktemp("auth") / "users"
    path.write_text(f"{USER}:{Argon2Hasher().hash(PASSWORD)}\n")
    name = "amqtt.plugins.authentication.FileAuthPlugin"
    acl = "amqtt.plugins.topic_checking.TopicAccessControlListPlugin"
    made = RunningBroker(
        {
            name: {"password_file": str(path)},
            acl: {"acl": {USER: ["open/#"]}, "publish_acl": {USER: ["#"]}},
        }
    )
    yield made
    made.stop()


def test_account(guarded):
    sensor = Sensor(guarded.port, USER, PASSWORD)
    sensor.repeat("open/a", "3")
    channel = listed(topic="open/a")
    with make(guarded.port, channel, username=USER, secrets={"password": PASSWORD}).connect(
        "AI0"
    ) as device:
        assert device.read().values["AI0"] == 3
        assert PASSWORD not in repr(vars(device)) + repr(device._setup)
    for settings, given in (
        ({"username": USER}, {"password": "wrong-password"}),
        ({"username": USER}, None),
        ({}, None),
    ):
        with pytest.raises(DeviceError, match="不接受這個帳號或密碼") as caught:
            make(guarded.port, channel, secrets=given, **settings).connect("AI0")
        assert "wrong-password" not in str(caught.value)
    sensor.close()


def test_topic_that_is_not_allowed(guarded):
    device = make(
        guarded.port, listed(topic="secret/a"), username=USER, secrets={"password": PASSWORD}
    )
    with pytest.raises(DeviceError, match="不允許訂閱主題「secret/a」"):
        device.connect("AI0")


def test_password_without_an_account():
    with pytest.raises(DeviceError, match="沒有填寫帳號") as caught:
        make(1, secrets={"password": PASSWORD})
    assert PASSWORD not in str(caught.value) and "LABCONTROL_MQTT_PASSWORD" in str(caught.value)


@pytest.fixture(scope="module")
def encrypted(tmp_path_factory):
    if shutil.which("openssl") is None:
        pytest.skip("沒有 openssl，無法產生測試用的憑證")
    folder = tmp_path_factory.mktemp("tls")
    for name in ("server", "other"):
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
             "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
             "-keyout", folder / f"{name}.key", "-out", folder / f"{name}.pem"],
            check=True, capture_output=True,
        )
    made = RunningBroker(
        ssl=True, certfile=str(folder / "server.pem"), keyfile=str(folder / "server.key")
    )
    made.folder = folder
    yield made
    made.stop()


def test_encrypted_connection(encrypted):
    """憑證由指定的檔案確認；憑證不符、名稱不符與沒有加密時都不使用。"""
    trusted = str(encrypted.folder / "server.pem")

    def connect(address="localhost", port=encrypted.port, **settings):
        made = config(port, address=address, max_age=0.2, **settings)
        create_device(made, MqttDriver(), environ={}).connect("AI0")

    with pytest.raises(DeviceTimeoutError, match="沒有收到任何訊息"):  # 已經連線並訂閱
        connect(tls=True, ca_file=trusted)
    with pytest.raises(DeviceError, match="無法確認代理伺服器"):
        connect(tls=True, ca_file=str(encrypted.folder / "other.pem"))
    with pytest.raises(DeviceError, match="無法確認代理伺服器"):
        connect(tls=True)
    with pytest.raises(DeviceError, match="無法確認代理伺服器"):  # 憑證只有 localhost
        connect(HOST, tls=True, ca_file=trusted)
    with pytest.raises(DeviceError, match="無法使用憑證檔"):
        connect(tls=True, ca_file=str(encrypted.folder / "沒有.pem"))
    with pytest.raises(DeviceError, match="無法使用憑證檔"):
        connect(tls=True, ca_file=str(encrypted.folder / "server.key"))


def test_encryption_with_a_plain_broker(shared, monkeypatch):
    monkeypatch.setattr(mqtt, "CONNECT_TIMEOUT", 1.0)
    with pytest.raises(DeviceError) as caught:
        make(shared.port, tls=True).connect("AI0")
    assert "無法確認" not in str(caught.value)


# --- 和其他部分一起使用 ---


def test_model_runs_in_real_time(shared, sensor):
    """模型由 MQTT 讀取溫度；感測器停止後執行也停止，並指出原因。"""
    sensor.repeat("run", "20")
    model = Model(load_library())
    reader = model.add(
        "labcontrol.hardware.value_input",
        "溫度",
        {"channel": "T", "unit": "K", "minimum": 250.0, "maximum": 400.0, "period": 0.02},
    )
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((reader, "y"), (scope, "u1"))
    simulation = Simulation(compile_model(model), "0.02")
    channel = listed(name="T", unit="K", topic="run", payload_unit="degC")
    channel = ListedChannel(spec(name="T", low=200.0, high=500.0, unit="K"), channel.settings)
    with SafeOutputs(make(shared.port, channel, max_age=0.5), {}) as outputs:
        outputs.connect("T")
        with Execution(simulation, 1000, realtime=RealTime(outputs)) as execution:
            execution.start()
            time.sleep(0.3)
            sensor.quiet()
            sensor.repeat("run", "30")
            time.sleep(0.3)
            sensor.quiet()
            assert execution.wait(5)
            assert execution.status.state is RunState.FAILED
            assert "沒有新的訊息" in str(execution.status.error)
    values = np.ravel(simulation.result.records[0].series[0].values)
    assert set(values) == {293.15, 303.15}
    assert np.all(np.diff(values) >= 0)


@pytest.mark.skipif(
    shutil.which("mosquitto") is None, reason="沒有安裝 mosquitto，只以 amqtt 測試"
)
def test_another_broker():
    """以另一個常用的代理伺服器確認保留的訊息、新的訊息與停止後的處理相同。"""
    port = free_port()
    process = subprocess.Popen(["mosquitto", "-p", str(port)], stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                socket.create_connection((HOST, port), 1).close()
                break
            except OSError:
                time.sleep(0.05)
        sensor = Sensor(port)
        sensor.send(TOPIC, "99", retain=True)
        device = make(port, max_age=0.5)
        with pytest.raises(DeviceTimeoutError, match="保留的舊訊息"):
            device.connect("AI0")
        sensor.repeat(TOPIC, "4")
        device.connect("AI0")
        assert device.read().values["AI0"] == 4
        process.terminate()
        process.wait(10)
        error, _ = until(device, DeviceLostError, 2)
        assert "連線中斷" in str(error)
        device.close()
        sensor.close()
    finally:
        process.kill()
        process.wait()
