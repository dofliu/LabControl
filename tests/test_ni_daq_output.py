"""NI-DAQmx 的輸出：看門狗先開始才輸出，停止更新時由裝置改為安全值。

真正的 nidaqmx 套件在原廠驅動的替身上執行，沒有使用原廠驅動與硬體。
"""

import math
import time
from datetime import date

import pytest

pytest.importorskip("nidaqmx")

from ni_runtime import E, Hardware, Runtime, install
from test_ni_daq import Acquisition, advancing

from labcontrol.io.calibration import CalibratedDevice, Method, calibrate
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    DeviceError,
    DeviceLostError,
    DeviceState,
    Direction,
    Fallback,
    WatchdogError,
)
from labcontrol.io.ni_daq import WATCHDOG_MARGIN, NiDriver
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError

LINES = tuple(f"port1/line{n}" for n in range(4))


def card(**changes):
    return Hardware(
        **{"analog_out": ("ao0", "ao1"), "lines_out": LINES, "guards": "AD", "simulated": True}
        | changes
    )


class RealTime(Runtime):
    """時間照實際的時鐘前進，和安全管理的背景執行緒相同。"""

    now = property(lambda self: time.monotonic(), lambda self, value: None)


@pytest.fixture
def ni(monkeypatch):
    return install(monkeypatch, Runtime(Dev1=card()))


@pytest.fixture
def live(monkeypatch):
    return install(monkeypatch, RealTime(Dev1=card()))


def outputs(device):
    return [c.name for c in device.channels if c.direction is Direction.OUTPUT]


def opened(device, *inputs, **safe):
    """直接連線，由測試控制時間。"""
    return device.connect(*inputs, *safe, fallback=Fallback(safe, 0.5))


def until(condition, seconds=5.0):
    limit = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < limit, "等待太久"
        time.sleep(0.005)


LIMITS = {"AO0": OutputLimit(0.5, -5, 5, math.inf), "DO1_2": OutputLimit(True)}


# --- 由裝置決定可以使用的輸出 ---


def test_outputs_are_listed_from_the_device(ni):
    device = NiDriver().identify("Dev1")
    assert outputs(device) == ["AO0", "AO1", "DO1_0", "DO1_1", "DO1_2", "DO1_3"]
    channel = next(c for c in device.channels if c.name == "AO1")
    assert (channel.minimum, channel.maximum, channel.unit, channel.pin) == (-10, 10, "V", "ao1")
    assert device.watchdog.max_command_timeout == 10
    assert "裝置的看門狗（尚未實機驗證）" in device.describe_watchdog(0.5)
    assert not ni.events and not ni.tasks  # 查詢不開始看門狗，也不輸出


def test_without_a_watchdog_outputs_are_refused(ni):
    ni.devices["Dev1"] = card(guards="", lines=LINES)
    device = NiDriver().identify("Dev1")
    assert device.watchdog is None and "AO0" in outputs(device)
    with pytest.raises(WatchdogError, match="類比輸出沒有可以使用的看門狗.*-200662") as caught:
        SafeOutputs(device, {"AO0": LIMITS["AO0"]})
    assert "只讀取" in caught.value.fix and "數位輸出沒有" in device.describe_watchdog()
    with pytest.raises(WatchdogError):
        opened(device, DO1_0=False)
    with device.connect("AI0", "P1_0"):  # 讀取不受影響
        device.read()
    assert not ni.events and not ni.devices["Dev1"].levels


def test_only_guarded_kinds_are_offered(ni):
    """多數多功能卡的看門狗只能保護數位輸出。"""
    ni.devices["Dev1"].guards = "D"
    device = NiDriver().identify("Dev1")
    assert outputs(device) == ["DO1_0", "DO1_1", "DO1_2", "DO1_3"]
    assert "類比輸出沒有可以使用的看門狗" in device.describe_watchdog(0.5)
    with opened(device, DO1_0=True):
        device.write({"DO1_0": True})
    assert ni.devices["Dev1"].levels == {"port1/line0": True}


def test_support_is_also_checked_by_verification(ni, monkeypatch):
    """建立時沒有拒絕，檢查設定時才說明不支援。"""

    def refuse(handle, action):
        ni.fail(E.WATCHDOG_TIMER_NOT_SUPPORTED)

    monkeypatch.setattr(ni, "task_control", refuse, raising=False)
    assert NiDriver().identify("Dev1").watchdog is None and not ni.tasks


def test_input_and_output_of_one_line_are_exclusive(ni):
    ni.devices["Dev1"].lines = LINES
    with pytest.raises(ChannelError, match="同一支腳位"):
        opened(NiDriver().identify("Dev1"), "P1_2", DO1_2=True)


def test_output_requires_safe_values(ni):
    with pytest.raises(ChannelError, match="沒有安全值"):
        NiDriver().identify("Dev1").connect("AO0")
    assert not ni.tasks and not ni.events


def test_output_only_module_is_listed(ni):
    ni.devices["Dev1"] = card(analog={}, lines=(), lines_out=())
    assert [t.address for t in NiDriver().targets()] == ["Dev1"]
    assert outputs(NiDriver().identify("Dev1")) == ["AO0", "AO1"]


# --- 順序與內容 ---


def test_watchdog_starts_before_everything_else(ni):
    device = NiDriver().identify("Dev1")
    with opened(device, "AI0", AO0=0.5, AO1=-1.0, DO1_2=True, DO1_0=False):
        assert ni.events[0] == "開始看門狗"
        assert not ni.devices["Dev1"].levels  # 連線本身不改變輸出
        (dog,) = (t for t in ni.tasks.values() if t.keeper)
        assert dog.seconds == 0.5 + WATCHDOG_MARGIN
        assert {pin: value for (_, pin), value in dog.states.items()} == {
            "ao0": 0.5,
            "ao1": -1.0,
            "port1/line2": True,
            "port1/line0": False,
        }
        device.write({"AO1": 2.0})  # 沒有指定的通道維持原來的值
        assert ni.events[-2:] == [{"ao0": 0.5, "ao1": 2.0}, "重設看門狗"]
        device.write({"DO1_0": True})
        device.write({"AO0": 3.0, "DO1_2": False})
        assert ni.devices["Dev1"].levels == {
            "ao0": 3.0,
            "ao1": 2.0,
            "port1/line2": False,
            "port1/line0": True,
        }
        assert device.read().values == {"AI0": 0.0}
        device.write({"AO0": 0.5, "AO1": -1.0, "DO1_2": True, "DO1_0": False})
    assert ni.events[-1] == "停止看門狗" and not ni.tasks


def test_reading_does_not_feed_the_watchdog(ni):
    ni.devices["Dev1"].signals["ai0"] = lambda t: t
    device = NiDriver().identify("Dev1")
    opened(device, "AI0", AO0=0.5)
    device.write({"AO0": 4.0})
    for step in range(1, 5):
        ni.now = step * 0.2
        device.read()
    with pytest.raises(DeviceLostError, match="看門狗已經動作"):
        device.write({"AO0": 4.0})
    assert ni.devices["Dev1"].levels == {"ao0": 0.5}
    device.close()


@pytest.mark.parametrize("silent", [True, False])
def test_expired_watchdog_is_found_and_not_cleared(ni, silent):
    """裝置可能忽略命令而不回報錯誤；解除鎖定由操作者決定。"""
    hardware = ni.devices["Dev1"]
    hardware.silent = silent
    device = NiDriver().identify("Dev1")
    opened(device, AO0=0.5)
    device.write({"AO0": 4.0})
    ni.now = 0.76
    with pytest.raises(DeviceLostError, match="看門狗已經動作") as caught:
        device.write({"AO0": 3.0})
    assert "NI MAX" in caught.value.fix and hardware.levels == {"ao0": 0.5}
    device.close()
    with pytest.raises(DeviceLostError, match="看門狗已經動作"):
        opened(device, AO0=0.5)
    assert device.state is DeviceState.CLOSED and not ni.tasks
    hardware.expired = False  # 操作者重設裝置
    with opened(device, AO0=0.5):
        device.write({"AO0": 0.5})


def test_refused_watchdog_time(ni, monkeypatch):
    device = NiDriver().identify("Dev1")
    for actual in (0.5, 1.5, -1.0):
        monkeypatch.setattr(
            ni, "get_watchdog_attribute_double", lambda *a, v=actual: v, raising=False
        )
        with pytest.raises(DeviceError, match="相差太多"):
            opened(device, AO0=0.5)
        assert not ni.tasks and not ni.devices["Dev1"].levels


@pytest.mark.parametrize(
    ("code", "text"),
    [
        (E.WATCHDOG_EXPIRATION_STATE_NOT_EQUAL_FOR_LINES_IN_PORT, "同一個埠"),
        (E.WATCHDOG_TIMEOUT_OUT_OF_RANGE_AND_NOT_SPECIAL_VAL, "時間"),
        (E.CANT_RESERVE_WATCHDOG_TASK_WHILE_OTHER_TASKS_RESERVED, "正在使用"),
    ],
)
def test_watchdog_errors_are_explained(ni, monkeypatch, code, text):
    device = NiDriver().identify("Dev1")
    monkeypatch.setattr(ni, "_start_watchdog", lambda task: ni.fail(code), raising=False)
    with pytest.raises(DeviceError, match=text):
        opened(device, DO1_0=True)
    assert not ni.tasks and not ni.devices["Dev1"].levels


def test_chassis_watchdog_protects_the_module(ni):
    ni.devices = {
        "cDAQ1": Hardware("cDAQ-9189", analog={}, lines=()),
        "cDAQ1Mod1": card(chassis="cDAQ1", lines=(), lines_out=(), analog={}),
        "cDAQ1Mod2": Hardware("NI 9215", chassis="cDAQ1", lines=()),
    }
    device, other = (NiDriver().identify(name) for name in ("cDAQ1Mod1", "cDAQ1Mod2"))
    with other.connect("AI0"), pytest.raises(DeviceError, match="同一個機箱"):
        opened(device, AO0=0.5)
    with opened(device, AO0=0.5):
        assert [t.keeper for t in ni.tasks.values() if t.keeper] == ["cDAQ1"]
        device.write({"AO0": 0.5})
        with other.connect("AI0"):  # 看門狗開始之後，其他模組可以使用
            other.read()


def test_acquisition_while_output_is_on(ni):
    device = NiDriver().identify("Dev1")
    with opened(device, "AI0", AO0=0.5):
        device.write({"AO0": 0.5})
        assert Acquisition(device, 1000, 50, **advancing(ni, 0.1)).run().complete
        device.keep_alive()


# --- 和安全管理一起使用，時間照實際的時鐘 ---


def test_idle_connection_keeps_the_watchdog_alive(live):
    """輸出關閉，以及啟用後還沒有命令時，不可因為沒有寫入而鎖定裝置。"""
    safe = SafeOutputs(NiDriver().identify("Dev1"), LIMITS, command_timeout=0.1).connect("AI0")
    with safe:
        time.sleep(0.5)
        safe.enable()
        time.sleep(0.5)
        assert safe.state is OutputState.ENABLED and safe.safe_confirmed
        assert safe.write({"AO0": 2.0, "DO1_2": False}) == {"AO0": 2.0, "DO1_2": False}
        assert live.devices["Dev1"].levels == {"ao0": 2.0, "port1/line2": False}
        until(lambda: safe.state is OutputState.DISABLED)  # 電腦先處理
        until(lambda: safe.safe_confirmed)
        time.sleep(0.5)
        assert safe.safe_confirmed and not live.devices["Dev1"].expired
        assert live.devices["Dev1"].levels == {"ao0": 0.5, "port1/line2": True}
    assert not live.tasks


def test_frozen_computer_leaves_safe_outputs(live, monkeypatch):
    """電腦停住、沒有任何呼叫時，由裝置自行改為安全值。"""
    safe = SafeOutputs(NiDriver().identify("Dev1"), LIMITS, command_timeout=0.1).connect()
    hardware = live.devices["Dev1"]
    safe.enable()
    with safe._lock:  # 背景執行緒也不能使用裝置
        safe.write({"AO0": 2.0, "DO1_2": False})
        assert not hardware.expired
        time.sleep(0.1 + WATCHDOG_MARGIN + 0.1)
        live._watch()
        assert hardware.expired and hardware.levels == {"ao0": 0.5, "port1/line2": True}
    until(lambda: safe.state is OutputState.DISABLED)
    assert safe.device_state is DeviceState.LOST and not safe.safe_confirmed
    with pytest.raises(UnsafeStateError):
        safe.close()
    assert not live.tasks


def test_closing_waits_for_the_watchdog_when_safe_values_fail(live):
    """安全值送不出去時，先等看門狗動作才清除，否則輸出會停在最後的命令。"""
    hardware = live.devices["Dev1"]
    safe = SafeOutputs(NiDriver().identify("Dev1"), LIMITS, command_timeout=0.2).connect()
    safe.enable()
    safe.write({"AO0": 2.0, "DO1_2": False})
    hardware.write_fault = E.INVALID_ATTRIBUTE_VALUE
    with pytest.raises(UnsafeStateError):
        safe.close()
    assert hardware.expired and hardware.levels == {"ao0": 0.5, "port1/line2": True}
    assert live.events[-1] == "停止看門狗" and not live.tasks


def test_closing_waits_when_only_part_was_sent(live, monkeypatch):
    """類比已經送出、數位失敗時，輸出同樣不是安全值。"""
    hardware = live.devices["Dev1"]
    device = opened(NiDriver().identify("Dev1"), AO0=0.5, DO1_2=True)
    device.write({"AO0": 0.5, "DO1_2": True})

    def fail(*args):
        live.fail(E.INVALID_ATTRIBUTE_VALUE)

    monkeypatch.setattr(live, "write_digital_lines", fail, raising=False)
    with pytest.raises(DeviceError):
        device.write({"AO0": 2.0, "DO1_2": False})
    assert hardware.levels == {"ao0": 2.0, "port1/line2": True}
    device.close()
    assert hardware.expired and hardware.levels["ao0"] == 0.5


def test_background_check_does_not_extend_commands(live):
    """輸出不是安全值時，只有新的命令能延長看門狗。"""
    limits = {"AO0": LIMITS["AO0"]}
    with SafeOutputs(NiDriver().identify("Dev1"), limits, command_timeout=5).connect() as safe:
        safe.enable()
        safe.write({"AO0": 2.0})
        before = list(live.events)
        time.sleep(0.4)
        assert live.events == before
        safe.write({"AO0": 2.5})
        assert live.events == [*before, {"ao0": 2.5}, "重設看門狗"]


def test_closing_does_not_wait_when_unnecessary(live):
    hardware = live.devices["Dev1"]
    device = NiDriver().identify("Dev1")
    device.connect("AO0", fallback=Fallback({"AO0": 0.5}, 9.0))
    device.write({"AO0": 0.5})
    begin = time.monotonic()
    device.close()
    device.connect("AO0", fallback=Fallback({"AO0": 0.5}, 9.0))
    device.write({"AO0": 1.0})
    hardware.present = False  # 無法通訊時等待也沒有用
    device.close()
    assert time.monotonic() - begin < 2 and not live.tasks


def test_lost_while_idle_disables_output(live):
    safe = SafeOutputs(NiDriver().identify("Dev1"), LIMITS, command_timeout=0.2).connect()
    safe.enable()
    live.devices["Dev1"].present = False
    until(lambda: safe.state is OutputState.DISABLED)
    assert "找不到裝置" in safe.reason and safe.uncertain
    with pytest.raises(UnsafeStateError):
        safe.close()


def test_calibrated_output(live):
    """看門狗使用換算後的電壓，空閒時也經由校正後的裝置重設。"""
    scale = calibrate(
        Method.TWO_POINT,
        [0, 10],
        [0, 200],
        raw_unit="V",
        unit="Pa",
        day=date(2027, 1, 2),
        basis="測試",
    )
    device = CalibratedDevice(NiDriver().identify("Dev1"), {"AO0": scale})
    assert "尚未實機驗證" in device.describe_watchdog(0.5)
    limits = {"AO0": OutputLimit(30.0, 0, 100, math.inf)}
    with SafeOutputs(device, limits, command_timeout=0.1).connect() as safe:
        (dog,) = (t for t in live.tasks.values() if t.keeper)
        assert list(dog.states.values()) == pytest.approx([1.5])
        time.sleep(0.5)
        safe.enable()
        safe.write({"AO0": 80.0})
        assert live.devices["Dev1"].levels["ao0"] == pytest.approx(4.0)
    assert live.devices["Dev1"].levels["ao0"] == pytest.approx(1.5)
    assert not live.devices["Dev1"].expired


def test_calibrated_device_explains_the_missing_watchdog(ni):
    ni.devices["Dev1"].guards = ""
    with pytest.raises(WatchdogError, match="-200662"):
        CalibratedDevice(NiDriver().identify("Dev1"), {}).check_watchdog()


def test_names_are_unique(ni):
    ni.devices["Dev1"].lines = LINES
    device = NiDriver().identify("Dev1")
    kinds = {c.name: (c.kind, c.direction) for c in device.channels}
    assert kinds["P1_2"] == (ChannelKind.DIGITAL, Direction.INPUT)
    assert kinds["DO1_2"] == (ChannelKind.DIGITAL, Direction.OUTPUT)
