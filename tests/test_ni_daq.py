"""NI-DAQmx 驅動：真正的 nidaqmx 套件在原廠驅動的替身上執行。沒有使用原廠驅動與硬體。"""

import math
import subprocess
import sys
from datetime import date

import numpy as np
import pytest

pytest.importorskip("nidaqmx")

import ni_runtime
from ni_runtime import DIFF, PSEUDO, RSE, E, Hardware, Runtime, install, multiplexed
from nidaqmx.constants import TerminalConfiguration, UsageTypeAI

from labcontrol import cli
from labcontrol.analysis.spectrum import find_tones
from labcontrol.apps.acquired import acquired_variables
from labcontrol.core.errors import LabControlError, MissingDependencyError
from labcontrol.io.acquisition import Acquisition, Trigger
from labcontrol.io.calibration import Method, calibrate
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
    SampleLossError,
    SpecError,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    DeviceConfigError,
    create_device,
    find_problems,
    load_config,
    save_config,
)
from labcontrol.io.drivers import load_drivers
from labcontrol.io.ni_daq import BUFFER_SECONDS, NiDriver


@pytest.fixture
def ni(monkeypatch):
    return install(monkeypatch, Runtime(Dev1=Hardware()))


def made(**settings):
    config = DeviceConfig("擷取卡", "labcontrol.nidaqmx", "Dev1", settings=settings)
    return create_device(config, NiDriver())


def names(device, kind=ChannelKind.ANALOG):
    return [c.name for c in device.channels if c.kind is kind]


def span(device):
    (found,) = {(c.minimum, c.maximum) for c in device.channels if c.kind is ChannelKind.ANALOG}
    return found


# --- 沒有套件或原廠驅動 ---


def test_missing_runtime_only_disables_this_driver():
    """這台電腦沒有原廠驅動，因此以真正的套件確認；已安裝原廠驅動的電腦略過。"""
    try:
        NiDriver()
    except MissingDependencyError as error:
        assert "原廠驅動" in error.reason and "NI-DAQmx" in error.fix
    else:
        pytest.skip("這台電腦安裝了原廠驅動")
    drivers = load_drivers()
    assert "labcontrol.nidaqmx" not in {d.type_id for d in drivers}
    assert "labcontrol.serial" in {d.type_id for d in drivers}
    assert any("nidaqmx" in str(problem) for problem in drivers.problems)


@pytest.mark.parametrize("error", ["DaqNotSupportedError('不支援')", "OSError('檔案損壞')"])
def test_unusable_runtime_is_explained(monkeypatch, error):
    import nidaqmx.errors

    found = eval(error, vars(nidaqmx.errors))

    def refuse():
        raise found

    monkeypatch.setattr("nidaqmx._library_interpreter.LibraryInterpreter", refuse)
    with pytest.raises(MissingDependencyError, match=str(found)):
        NiDriver()


def test_software_works_without_the_package():
    code = (
        "import sys; sys.modules['nidaqmx'] = None\n"
        "from labcontrol import cli; sys.exit(cli.main(['info']))"
    )
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code], capture_output=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    assert "[停用] 外掛「labcontrol：nidaqmx」已停用" in done.stdout
    assert 'pip install "nidaqmx>=1.7,<2"' in done.stdout
    assert "[驅動] 序列埠控制板" in done.stdout


# --- 由驅動查詢 ---


def test_devices_are_listed(ni, capsys):
    ni.devices |= {
        "cDAQ1": Hardware("cDAQ-9174", analog={}, lines=()),
        "cDAQ1Mod1": Hardware("NI 9215", lines=(), simulated=True),
    }
    found = {t.address: t.description for t in NiDriver().targets()}
    assert found == {"Dev1": "PCIe-6321", "cDAQ1Mod1": "NI 9215，原廠驅動的模擬裝置"}
    cli.main(["devices"])
    shown = capsys.readouterr().out
    assert "NI 擷取裝置（只能讀取）（尚未實機驗證）：2 個" in shown and "  Dev1：PCIe-6321" in shown


def test_one_broken_device_does_not_hide_others(ni, monkeypatch):
    ni.devices["Dev2"] = Hardware("USB-6009")
    usual = ni.get_device_attribute_string

    def broken(name, attribute):
        return ni.fail(E.DEV_CANNOT_BE_ACCESSED) if name == "Dev1" else usual(name, attribute)

    monkeypatch.setattr(ni, "get_device_attribute_string", broken, raising=False)
    first, second = NiDriver().targets()
    assert "目前不能使用" in first.description and second.description == "USB-6009"


def test_listing_problem_does_not_hide_other_drivers(ni, monkeypatch, capsys):
    def broken(attribute):
        ni.fail(E.PAL_RESOURCE_RESERVED)

    monkeypatch.setattr(ni, "get_system_info_attribute_string", broken, raising=False)
    assert cli.main(["devices"]) == 1
    shown = capsys.readouterr().out
    assert "[錯誤] NI 擷取裝置" in shown and "序列埠控制板" in shown


def test_nothing_about_the_device_is_assumed(ni):
    device = NiDriver().identify("dev1")  # 原廠驅動不分大小寫
    assert device.name == "NI PCIe-6321（Dev1，差動）"
    assert names(device) == [f"AI{n}" for n in range(8)]  # 差動時只有一半
    assert names(device, ChannelKind.DIGITAL) == [f"P0_{n}" for n in range(8)]
    assert span(device) == (-10.0, 10.0)
    assert device.acquisition.highest_rate(1) == device.acquisition.total_rate == 250_000
    assert all(c.direction is Direction.INPUT for c in device.channels)

    ni.devices["Dev1"] = Hardware(
        "模組",
        analog={f"ai{n}": PSEUDO for n in range(3)},
        lines=("port2/line5",),
        ranges=(-60.0, 60.0),
        rates=(1000.0, 51_200.0, 51_200.0),
        simultaneous=True,
    )
    device = NiDriver().identify("Dev1")
    assert device.name == "NI 模組（Dev1，偽差動）"
    assert names(device) == ["AI0", "AI1", "AI2"] and span(device) == (-60.0, 60.0)
    assert names(device, ChannelKind.DIGITAL) == ["P2_5"]
    assert device.acquisition.highest_rate(3) == 51_200 and device.acquisition.minimum_rate == 1000


@pytest.mark.parametrize(
    ("wiring", "count", "config"),
    [
        ("auto", 8, TerminalConfiguration.DIFF),
        ("diff", 8, TerminalConfiguration.DIFF),
        ("rse", 16, TerminalConfiguration.RSE),
        ("nrse", 16, TerminalConfiguration.NRSE),
    ],
)
def test_wiring_decides_channels_and_is_sent(ni, wiring, count, config):
    device = made(wiring=wiring)
    assert len(names(device)) == count
    with device.connect("AI1"):
        device.read()
        (channel,) = ni.made[-1].channels
        assert channel[1] == "ai1" and channel[3] == config.value


def test_unsupported_wiring_is_refused(ni):
    with pytest.raises(DeviceError, match="偽差動") as caught:
        made(wiring="pseudo_diff")
    assert "差動" in caught.value.fix and "單端" in caught.value.fix


@pytest.mark.parametrize(
    ("ranges", "largest", "expected"),
    [
        (ni_runtime.BIPOLAR, 0.0, (-10, 10)),
        (ni_runtime.BIPOLAR, 5.0, (-5, 5)),
        (ni_runtime.BIPOLAR, 5.01, (-10, 10)),
        (ni_runtime.BIPOLAR, 0.05, (-0.2, 0.2)),
        ((0.0, 5.0, 0.0, 10.0), 3.0, (0, 5)),
        ((0.0, 5.0, -10.0, 10.0), 3.0, (-10, 10)),  # 優先選擇也能量測負電壓的
        ((0.0, 10.0, -5.0, 5.0), 8.0, (0, 10)),
    ],
)
def test_smallest_sufficient_range(ni, ranges, largest, expected):
    ni.devices["Dev1"].ranges = ranges
    device = made(largest=largest)
    assert span(device) == expected
    with device.connect("AI0"):
        device.read()
        assert ni.made[-1].channels[0][4:] == expected


def test_too_large_voltage_is_refused(ni):
    with pytest.raises(DeviceError, match="不能量測到 24 V.*-10 到 10 V") as caught:
        made(largest=24.0)
    assert "分壓" in caught.value.fix


def test_other_measurements_are_left_out(ni):
    thermocouple = UsageTypeAI.TEMPERATURE_THERMOCOUPLE.value
    ni.devices["Dev1"] = Hardware(analog={"ai0": RSE}, measures={"ai1": thermocouple})
    assert names(NiDriver().identify("Dev1")) == ["AI0"]
    ni.devices["Dev1"] = Hardware(analog={}, lines=(), measures={"ai1": thermocouple})
    with pytest.raises(DeviceError, match="沒有電壓或數位"):
        NiDriver().identify("Dev1")


@pytest.mark.parametrize("address", ["Dev1/ai0", "Dev1,Dev2", "裝置", "Dev1:3"])
def test_bad_address(ni, address):
    config = DeviceConfig("卡", "labcontrol.nidaqmx", address)
    (issue,) = find_problems(config, NiDriver())
    assert issue.item == "位址" and "Dev1" in issue.fix


def test_unknown_device_lists_known_ones(ni):
    with pytest.raises(DeviceError, match="找不到 NI 裝置「Dev9」") as caught:
        NiDriver().identify("Dev9")
    assert "Dev1" in caught.value.fix


def test_config_file_round_trip(ni, tmp_path):
    config = DeviceConfig(
        "卡", "labcontrol.nidaqmx", "Dev1", settings={"wiring": "rse", "largest": 5.0}
    )
    save_config(config, tmp_path / "a.lcdevice")
    again = load_config(tmp_path / "a.lcdevice")
    assert again == config and span(create_device(again, NiDriver())) == (-5, 5)
    with pytest.raises(DeviceConfigError):
        made(largest=-1.0)


def test_simulated_hardware_is_labelled(ni):
    assert NiDriver().identify("Dev1").verification_label() == "尚未實機驗證"
    ni.devices["Dev1"].simulated = True
    device = NiDriver().identify("Dev1")
    assert "不是實測資料" in device.verification_label()
    assert not device.simulated  # 不可因此略過看門狗的檢查
    with device.connect("AI0"):
        assert "不是實測資料" in Acquisition(device, 1000, 1).run().verification


# --- 逐點讀取 ---


def test_values_reach_the_right_channels(ni):
    signals = {f"ai{n}": lambda t, n=n: n / 10 for n in range(8)}
    signals |= {f"port0/line{n}": lambda t, n=n: n % 3 == 0 for n in range(8)}
    ni.devices["Dev1"].signals = signals
    with NiDriver().identify("Dev1").connect("P0_3", "AI5", "P0_4", "AI2", "AI0") as device:
        for _ in range(3):
            reading = device.read()
            assert reading.values == {
                "AI5": 0.5,
                "AI2": 0.2,
                "AI0": 0.0,
                "P0_3": True,
                "P0_4": False,
            }
            assert type(reading.values["P0_3"]) is bool
        assert device.read("AI2").values == {"AI2": 0.2}
        assert device.read("P0_4").values == {"P0_4": False}
        assert len(ni.made) == 2  # 重複使用相同的工作
    assert not ni.tasks


def test_single_channel(ni):
    ni.devices["Dev1"].signals["ai0"] = lambda t: 1.25
    with NiDriver().identify("Dev1").connect("AI0") as device:
        assert device.read().values == {"AI0": 1.25}


@pytest.mark.parametrize("value", [10.02, -10.02, 10.49, 10.0])
def test_slightly_beyond_full_scale_is_kept(ni, value):
    ni.devices["Dev1"].signals["ai0"] = lambda t: value
    with NiDriver().identify("Dev1").connect("AI0") as device:
        assert device.read().values["AI0"] == value  # 不截斷
        ni.now = 1.0
        samples = Acquisition(device, 1000, 1).run()
        assert samples.values["AI0"].tolist() == [value]
        assert any("超出標稱的範圍 -10 到 10 V" in n for n in samples.notes) == (abs(value) > 10)


def test_far_beyond_full_scale_is_refused(ni, monkeypatch):
    monkeypatch.setattr(ni, "_values", lambda c, t: np.full(len(t), 10.6), raising=False)
    with NiDriver().identify("Dev1").connect("AI0") as device:
        with pytest.raises(DeviceDataError, match="超出範圍"):
            device.read()
        with pytest.raises(DeviceDataError, match="超出範圍"):
            Acquisition(device, 1000, 1).run()


def test_overrange_is_only_for_analog_inputs():
    for kind, direction, limits in (
        (ChannelKind.ANALOG, Direction.OUTPUT, (0.0, 5.0, "V")),
        (ChannelKind.DIGITAL, Direction.INPUT, ()),
        (ChannelKind.COUNTER, Direction.INPUT, (0, 255)),
    ):
        with pytest.raises(SpecError, match="超出範圍"):
            ChannelSpec("A", kind, direction, *limits, overrange=0.1)
    for wrong in (-1.0, math.nan, math.inf, "1"):
        with pytest.raises(SpecError, match="超出的範圍"):
            ChannelSpec("A", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V", overrange=wrong)


@pytest.mark.parametrize(("usable", "works"), [((-10.5, 10.5), True), ((-10.0, 10.0), False)])
def test_calibration_decides_beyond_full_scale(ni, usable, works):
    """校正涵蓋的部分才換算，不外插。"""
    ni.devices["Dev1"].signals["ai0"] = lambda t: 10.02
    scale = calibrate(
        Method.TWO_POINT,
        [-10, 10],
        [0, 200],
        raw_unit="V",
        unit="Pa",
        day=date(2027, 1, 2),
        basis="測試",
        usable=usable,
    )
    config = DeviceConfig("卡", "labcontrol.nidaqmx", "Dev1", calibrations={"AI0": scale})
    with create_device(config, NiDriver()).connect("AI0") as device:
        if works:
            assert device.read().values["AI0"] == pytest.approx(200.2)
            (channel,) = device.selected
            assert (channel.minimum, channel.maximum) == pytest.approx((-5, 205))
            assert channel.overrange == 0  # 不可把電壓的餘裕當成 Pa
        else:
            with pytest.raises(DeviceDataError):
                device.read()


def test_outputs_are_not_offered(ni):
    device = NiDriver().identify("Dev1")
    with pytest.raises(ChannelError):
        device.connect("AO0")
    with device.connect("AI0"), pytest.raises(ChannelError):
        device.write({"AI0": 1.0})


# --- 錯誤 ---


@pytest.mark.parametrize(
    ("code", "kind", "state"),
    [
        (E.SAMPLES_NOT_YET_AVAILABLE, DeviceTimeoutError, DeviceState.OPEN),
        (E.DEV_CANNOT_BE_ACCESSED, DeviceLostError, DeviceState.LOST),
        (E.PAL_RESOURCE_RESERVED, DeviceError, DeviceState.OPEN),
        (E.SAMPLE_RATE_NUM_CHANS_CONVERT_PERIOD_COMBO, DeviceError, DeviceState.OPEN),
    ],
)
def test_read_errors_are_explained(ni, code, kind, state):
    ni.devices["Dev1"].signals["ai0"] = lambda t: 2.0
    with NiDriver().identify("Dev1").connect("AI0") as device:
        device.read()
        ni.devices["Dev1"].fault = code
        with pytest.raises(kind) as caught:
            device.read()
        assert type(caught.value) is kind and device.state is state
        if kind is DeviceError:
            assert str(code.value) in caught.value.reason
        assert "Device: 測試" not in str(caught.value)
        if state is DeviceState.OPEN:  # 之後仍可讀取
            assert device.read().values == {"AI0": 2.0}
    assert not ni.tasks


def test_unplugged_before_and_after_connecting(ni):
    device = NiDriver().identify("Dev1")
    ni.devices["Dev1"].present = False
    with pytest.raises(DeviceLostError):
        device.connect("AI0")
    assert device.state is DeviceState.CLOSED and not ni.tasks
    ni.devices["Dev1"].present = True
    with device.connect("AI0", "P0_0"):
        ni.devices["Dev1"].present = False
        with pytest.raises(DeviceLostError):
            device.read()
    assert not ni.tasks
    del ni.devices["Dev1"]
    with pytest.raises(DeviceLostError, match="找不到裝置"):
        device.connect("AI0")


def test_busy_device_is_refused_when_connecting(ni):
    first, second = (NiDriver().identify("Dev1") for _ in range(2))
    with first.connect("AI0"):
        with pytest.raises(DeviceError, match="正在使用"):
            second.connect("AI1")
        with second.connect("P0_0"):  # 不同的部分可以同時使用
            second.read()
    with second.connect("AI1"):
        pass


# --- 連續擷取 ---


def advancing(ni, step):
    """取回之間時鐘前進 ``step`` 秒。"""

    def sleep(_):
        ni.now += step

    return {"clock": lambda: ni.now, "sleep": sleep}


@pytest.mark.parametrize("rate", [37.0, 3000.0, 44_100.0, 250_000.0])
def test_known_frequency(ni, rate):
    tone = 0.1234 * rate
    ni.devices["Dev1"].signals["ai3"] = lambda t: 4 * math.sin(2 * math.pi * tone * t)
    with made(wiring="rse").connect("AI1", "AI3") as device:
        samples = Acquisition(device, rate, 2048, "AI3", **advancing(ni, 313.7 / rate)).run()
    assert samples.complete and samples.rate >= rate
    found = find_tones(acquired_variables(samples)[0], 1)
    assert found.frequency.values[0] == pytest.approx(tone, rel=1e-6)
    assert found.amplitude.values[0] == pytest.approx(4, rel=1e-6)


def test_samples_match_their_times_in_every_channel(ni):
    ni.devices["Dev1"].signals = {"ai0": lambda t: t, "ai1": lambda t: -2 * t}
    with NiDriver().identify("Dev1").connect("AI0", "AI1", "P0_0") as device:
        ni.now = 1.0
        device.read()
        samples = Acquisition(device, 700, 1000, "AI1", "AI0", **advancing(ni, 0.031)).run()
        assert np.allclose(samples.values["AI0"], 1.0 + samples.time, atol=1e-9)
        assert np.allclose(samples.values["AI1"], -2 * (1.0 + samples.time), atol=1e-9)
        assert device.read().values.keys() == {"AI0", "AI1", "P0_0"}  # 結束後可以逐點讀取
        again = Acquisition(device, 1000, 10, "AI0", **advancing(ni, 0.01)).run()
        assert again.complete
    assert not ni.tasks


def test_trigger(ni):
    ni.devices["Dev1"].signals["ai0"] = lambda t: float(t >= 0.5)
    with NiDriver().identify("Dev1").connect("AI0") as device:
        samples = Acquisition(
            device, 1000, 100, trigger=Trigger("AI0", level=0.5, before=20), **advancing(ni, 0.05)
        ).run()
    assert samples.values["AI0"].tolist() == [0.0] * 20 + [1.0] * 80


@pytest.mark.parametrize(
    ("fault", "kind"),
    [
        (E.SAMPLES_NO_LONGER_AVAILABLE, SampleLossError),
        (E.INPUT_FIFO_OVERFLOW_2, SampleLossError),
        (E.DEV_CANNOT_BE_ACCESSED, DeviceLostError),
    ],
)
def test_failure_keeps_earlier_samples(ni, fault, kind):
    ni.devices["Dev1"].signals["ai0"] = lambda t: t
    device = NiDriver().identify("Dev1")
    with device.connect("AI0"):
        acquisition = Acquisition(device, 1000, 5000, **advancing(ni, 0))
        acquisition.start()
        ni.now = 0.5
        acquisition.poll()
        ni.devices["Dev1"].fault = fault
        ni.now = 0.6
        with pytest.raises(kind):
            acquisition.poll()
        samples = acquisition.samples
        assert len(samples) == 501 and np.allclose(samples.values["AI0"], samples.time)
        assert isinstance(samples.problem, kind)
        if kind is SampleLossError:  # 可以重新擷取
            assert Acquisition(device, 1000, 50, **advancing(ni, 0.1)).run().complete
    assert not ni.tasks


def test_slow_computer_overflows(ni):
    with NiDriver().identify("Dev1").connect("AI0") as device:
        acquisition = Acquisition(device, 10_000, 1_000_000, **advancing(ni, 0))
        acquisition.start()
        ni.now = BUFFER_SECONDS * 0.99
        acquisition.poll()
        ni.now += BUFFER_SECONDS * 1.01
        with pytest.raises(SampleLossError, match="來不及"):
            acquisition.poll()


def test_stopped_hardware_is_found_without_new_samples(ni):
    """沒有新的資料時也要查詢錯誤。"""
    with NiDriver().identify("Dev1").connect("AI0") as device:
        device.start_acquisition(1000)
        assert len(device.fetch()) == 1
        batch = device.fetch()
        assert (batch.first, len(batch)) == (1, 0)
        ni.get_read_attribute_uint32 = lambda handle, attribute: 0
        ni.devices["Dev1"].present = False
        with pytest.raises(DeviceLostError):
            device.fetch()


def test_rates_are_limited_by_the_device(ni):
    with NiDriver().identify("Dev1").connect("AI0", "AI1") as device:
        with pytest.raises(DeviceError, match="2 個通道"):
            device.start_acquisition(125_001)
        device.start_acquisition(125_000)
        device.stop_acquisition()
        # 共用的情形由裝置屬性看不出來時，由工作的上限拒絕
        ni.devices["Dev1"].simultaneous = True
    device = NiDriver().identify("Dev1")
    ni.devices["Dev1"].simultaneous = False
    with device.connect("AI0", "AI1"):
        with pytest.raises(DeviceError, match="這 2 個通道") as caught:
            device.start_acquisition(200_000)
        assert "125000" in caught.value.fix
        assert not any(task.rate for task in ni.tasks.values())
        device.read()


def test_device_without_a_clock(ni):
    ni.devices["Dev1"].rates = None
    device = NiDriver().identify("Dev1")
    assert device.acquisition is None
    with device.connect("AI0"):
        device.read()
        with pytest.raises(DeviceError, match="連續擷取"):
            Acquisition(device, 10, 10).start()


def test_device_without_continuous_sampling(ni):
    finite = [ni_runtime.AcquisitionType.FINITE.value]
    ni.get_device_attribute_int32_array = lambda name, attribute: finite
    assert NiDriver().identify("Dev1").acquisition is None


def test_device_that_only_acquires(ni):
    """沒有逐點讀取的裝置仍可連續擷取。"""
    ni.devices["Dev1"].on_demand = False
    with NiDriver().identify("Dev1").connect("AI0") as device:
        with pytest.raises(DeviceError, match="On demand"):
            device.read()
        assert Acquisition(device, 1000, 50, **advancing(ni, 0.1)).run().complete


def test_digital_lines_cannot_be_acquired(ni):
    with NiDriver().identify("Dev1").connect("AI0", "P0_0") as device:
        with pytest.raises(ChannelError, match="數位輸入"):
            Acquisition(device, 1000, 10).start()


def test_errors_are_never_raw(ni):
    """任何原廠驅動的錯誤碼都換成有說明的錯誤。"""
    for code in list(E)[::40]:
        with NiDriver().identify("Dev1").connect("AI0") as device:
            ni.devices["Dev1"].fault = code
            with pytest.raises(LabControlError):
                device.read()


def test_multiplexed_helper():
    assert multiplexed(4)["ai1"] & DIFF and not multiplexed(4)["ai2"] & DIFF
