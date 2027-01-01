"""硬體抽象層與模擬裝置。"""

import math
import random
import threading
import time
from datetime import date

import numpy as np
import pytest

from labcontrol.core.errors import SpecError
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
    Verification,
    Watchdog,
    WatchdogError,
)
from labcontrol.io.simulated import GENERIC_CHANNELS, FaultKind, Operation, SimulatedDevice

ANALOG, DIGITAL, PWM = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.PWM
SERVO = ChannelKind.SERVO
IN, OUT = Direction.INPUT, Direction.OUTPUT


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def device(clock):
    return SimulatedDevice(timeout=0.5, seed=1, clock=clock, sleep=clock.sleep)


# 通道的規格


@pytest.mark.parametrize(
    ("args", "words"),
    [
        (("1A", DIGITAL, IN), "名稱"),
        (("A 0", DIGITAL, IN), "名稱"),
        (("A0", "digital", IN), "種類"),
        (("A0", ANALOG, IN), "範圍"),
        (("A0", ANALOG, IN, 5.0, 0.0, "V"), "範圍"),
        (("A0", ANALOG, IN, 1.0, 1.0, "V"), "範圍"),
        (("A0", ANALOG, IN, 0.0, math.inf, "V"), "範圍"),
        (("A0", ANALOG, IN, 0.0, 5.0), "單位"),
        (("D0", DIGITAL, IN, 0.0, 1.0), "範圍"),
        (("D0", DIGITAL, IN, None, None, "V"), "範圍"),
        (("P0", PWM, IN), "PWM"),
        (("S0", SERVO, IN, 0.001, 0.002), "伺服"),
        (("S0", SERVO, OUT), "範圍"),
        (("S0", SERVO, OUT, 0.0, 0.002), "範圍"),
        (("S0", SERVO, OUT, 0.002, 0.001), "範圍"),
        (("S0", SERVO, OUT, 0.001, math.inf), "範圍"),
        (("S0", SERVO, OUT, 1.0, 2.0, "ms"), "單位"),
    ],
)
def test_bad_channel_specs_are_rejected(args, words):
    with pytest.raises(SpecError, match=words):
        ChannelSpec(*args)


def test_channel_units_must_be_si():
    for channel in GENERIC_CHANNELS:
        channel.check_units()
    with pytest.raises(SpecError, match="mV"):
        ChannelSpec("A0", ANALOG, IN, 0.0, 5000.0, "mV").check_units()


def test_channel_labels_and_default_pin():
    assert {c.label for c in GENERIC_CHANNELS} == {
        "類比輸入", "類比輸出", "數位輸入", "數位輸出", "PWM輸出", "伺服輸出",
    }  # fmt: skip
    assert ChannelSpec("D3", DIGITAL, IN).pin == "D3"
    assert ChannelSpec("P3", PWM, OUT, pin="D3").pin == "D3"


@pytest.mark.parametrize("value", [0, 0.0, -0.0, 0.0005, 0.0015, 0.0025])
def test_servo_accepts_a_pulse_or_no_pulses(device, value):
    device.connect("SERVO0")
    device.write({"SERVO0": value})
    assert device.output("SERVO0") == value


@pytest.mark.parametrize("value", [1e-9, 0.00049, 0.00251, -0.0015, math.nan])
def test_servo_refuses_other_widths(device, value):
    device.connect("SERVO0")
    with pytest.raises(ChannelError) as caught:
        device.write({"SERVO0": value})
    if not math.isnan(value):
        assert "使用 0.0005 到 0.0025 s，或以 0 停止脈波" in str(caught.value)
    assert device.output("SERVO0") is None


# 生命週期


def test_whole_life_cycle(device, clock):
    device.set_input("AI0", lambda t: 1.0 + t)
    device.set_input("DI0", True)
    assert device.state is DeviceState.CLOSED
    with device.connect("AI0", "DI0", "AO0", "DO1", "PWM0") as opened:
        assert opened is device
        assert device.state is DeviceState.OPEN
        assert [c.name for c in device.selected] == ["AI0", "DI0", "AO0", "DO1", "PWM0"]
        # 連線本身不可產生輸出。
        assert [device.output(n) for n in ("AO0", "DO1", "PWM0")] == [None] * 3
        clock.now += 2.0
        reading = device.read()
        assert dict(reading.values) == {"AI0": 3.0, "DI0": True}
        assert reading.time == 2.0
        assert dict(device.read("DI0").values) == {"DI0": True}
        device.write({"AO0": np.float64(2.5), "DO1": np.True_, "PWM0": 1})
        assert device.output("AO0") == 2.5
        assert device.output("DO1") is True
        assert device.output("PWM0") == 1.0
        assert device.output("AO1") is None
    assert device.state is DeviceState.CLOSED
    assert device.selected == ()
    assert device.output("AO0") == 2.5  # 關閉不改變輸出
    device.connect("AI0")
    assert device.output("AO0") is None
    assert device.read().time == 0.0


def test_actions_in_the_wrong_state(device):
    for action in (device.read, lambda: device.write({"AO0": 1.0}), device.close):
        with pytest.raises(DeviceStateError, match="沒有連線"):
            action()
    device.connect("AO0")
    with pytest.raises(DeviceStateError, match="已經連線"):
        device.connect("AO0")
    assert device.state is DeviceState.OPEN
    device.close()
    with pytest.raises(DeviceStateError) as caught:
        device.close()
    assert str(caught.value) == (
        "裝置「模擬裝置」：沒有連線，不能關閉\n修正方式：只在連線後關閉一次"
    )


def test_choosing_channels():
    channels = [
        ChannelSpec("D3", DIGITAL, IN),
        ChannelSpec("D3_out", DIGITAL, OUT, pin="D3"),
        ChannelSpec("PWM3", PWM, OUT, pin="D3"),
        ChannelSpec("D4", DIGITAL, OUT),
    ]
    device = SimulatedDevice(channels=channels)
    with pytest.raises(ChannelError, match="同一支腳位「D3」") as caught:
        device.connect("D4", "D3", "PWM3")
    assert caught.value.channel == "PWM3"
    with pytest.raises(ChannelError, match="沒有通道「X」"):
        device.connect("X")
    assert device.state is DeviceState.CLOSED
    device.connect("D3", "D3", "D4")
    assert [c.name for c in device.selected] == ["D3", "D4"]
    with pytest.raises(ChannelError, match="沒有選用"):
        device.write({"PWM3": 0.5})
    with pytest.raises(ChannelError, match="數位輸出，不能讀取"):
        device.read("D4")
    with pytest.raises(ChannelError, match="數位輸入，不能寫入"):
        device.write({"D3": True})


@pytest.mark.parametrize(
    ("name", "value", "words"),
    [
        ("AO0", 5.0001, "超出範圍"),
        ("AO0", -0.0001, "超出範圍"),
        ("AO0", math.nan, "有限"),
        ("AO0", math.inf, "有限"),
        ("AO0", True, "數值"),
        ("AO0", "1", "數值"),
        ("AO0", np.array([1.0]), "數值"),
        ("AO0", None, "數值"),
        ("PWM0", 1.01, "超出範圍"),
        ("DO0", 1, "布林"),
        ("DO0", 1.0, "布林"),
        ("AI0", 1.0, "不能寫入"),
        ("AO9", 1.0, "沒有通道"),
    ],
)
def test_one_bad_value_blocks_the_whole_write(device, name, value, words):
    device.connect("AI0", "AO0", "AO1", "DO0", "PWM0")
    device.write({"AO1": 1.0})
    with pytest.raises(ChannelError, match=words):
        device.write({"AO1": 2.0, name: value})
    assert device.output("AO1") == 1.0
    assert device.output("AO0") is None
    assert device.state is DeviceState.OPEN


def test_limits_themselves_are_accepted(device):
    device.connect("AO0", "PWM0")
    for low_high in ({"AO0": 0.0, "PWM0": 0.0}, {"AO0": 5.0, "PWM0": 1.0}):
        device.write(low_high)
        assert {n: device.output(n) for n in low_high} == low_high


# 故障


@pytest.mark.parametrize("applied", [False, True])
def test_write_timeout_keeps_the_connection(device, clock, applied):
    device.connect("AO0")
    device.write({"AO0": 1.0})
    device.inject(FaultKind.TIMEOUT, Operation.WRITE, applied=applied)
    before = clock.now
    with pytest.raises(DeviceTimeoutError, match=r"寫入時，0\.5 秒內沒有回應"):
        device.write({"AO0": 2.0})
    assert clock.now - before == 0.5
    assert device.output("AO0") == (2.0 if applied else 1.0)
    assert device.state is DeviceState.OPEN
    device.write({"AO0": 3.0})
    assert device.output("AO0") == 3.0


def test_faults_happen_on_the_requested_turns(device):
    device.connect("AI0", "AO0")
    device.inject(FaultKind.TIMEOUT, Operation.READ, skip=2, count=2)
    seen = []
    for _ in range(6):
        device.write({"AO0": 1.0})  # 寫入不計入讀取的次數
        try:
            device.read()
            seen.append(True)
        except DeviceTimeoutError:
            seen.append(False)
    assert seen == [True, True, False, False, True, True]


def test_simultaneous_faults_use_the_first_one(device):
    device.connect("AI0")
    device.inject(FaultKind.TIMEOUT, Operation.READ)
    device.inject(FaultKind.DISCONNECT, Operation.READ, count=2)
    with pytest.raises(DeviceTimeoutError):
        device.read()
    with pytest.raises(DeviceLostError):
        device.read()


def test_lost_connection_needs_close_and_reconnect(device):
    device.connect("AI0", "AO0")
    device.write({"AO0": 1.0})
    device.unplug()
    assert device.state is DeviceState.OPEN  # 還沒有通訊，不會知道
    with pytest.raises(DeviceLostError, match="讀取時連線中斷") as caught:
        device.read()
    assert isinstance(caught.value.__cause__, OSError)
    assert device.state is DeviceState.LOST
    device.plug()  # 接回後，舊的連線不可自行恢復
    for action in (device.read, lambda: device.write({"AO0": 2.0})):
        with pytest.raises(DeviceStateError, match="連線已中斷"):
            action()
    with pytest.raises(DeviceStateError, match="還沒有關閉"):
        device.connect("AI0")
    assert device.output("AO0") == 1.0
    device.close()
    with pytest.raises(DeviceStateError):
        device.close()
    device.connect("AI0", "AO0")
    device.write({"AO0": 2.0})
    assert device.output("AO0") == 2.0


def test_quick_replug_is_still_noticed(device):
    device.connect("AI0")
    device.unplug()
    device.plug()
    with pytest.raises(DeviceLostError):
        device.read()


@pytest.mark.parametrize("applied", [False, True])
def test_disconnect_during_write(device, applied):
    device.connect("AO0")
    device.inject(FaultKind.DISCONNECT, Operation.WRITE, applied=applied)
    with pytest.raises(DeviceLostError):
        device.write({"AO0": 2.0})
    assert device.output("AO0") == (2.0 if applied else None)
    device.close()
    with pytest.raises(DeviceLostError, match="找不到裝置"):
        device.connect("AO0")
    assert device.state is DeviceState.CLOSED
    device.plug()
    device.connect("AO0")


@pytest.mark.parametrize(
    ("kind", "error"),
    [(FaultKind.TIMEOUT, DeviceTimeoutError), (FaultKind.DISCONNECT, DeviceLostError)],
)
def test_failed_connection_leaves_the_device_closed(device, kind, error):
    device.inject(kind, Operation.CONNECT)
    with pytest.raises(error, match="連線"):
        device.connect("AI0")
    assert device.state is DeviceState.CLOSED
    assert device.selected == ()
    device.plug()
    device.connect("AI0")
    device.read()


def test_slow_response_becomes_a_timeout(device, clock):
    device.connect("AI0", "AO0")
    device.latency = 0.2
    before = clock.now
    device.read()
    assert clock.now - before == pytest.approx(0.2)
    device.latency = 0.5
    before = clock.now
    with pytest.raises(DeviceTimeoutError):
        device.write({"AO0": 1.0})
    assert clock.now - before == 0.5  # 只等到時限
    assert device.output("AO0") == 1.0


def test_random_sequences_match_an_independent_state_machine():
    """隨機的動作與故障：狀態、錯誤種類與輸出都和另外寫的狀態機相同。"""
    rng = random.Random(20261226)
    seen = set()
    for _ in range(300):
        device = SimulatedDevice(timeout=1.0, clock=lambda: 0.0, sleep=lambda s: None)
        state, plugged, link, output, pending = "closed", True, False, None, {}
        for _ in range(40):
            step = rng.choice(
                ["connect", "read", "write", "write", "close", "unplug", "plug", "fault"]
            )
            if step == "fault":
                op = rng.choice(["connect", "read", "write"])
                if op in pending:
                    continue
                kind = rng.choice(["timeout", "disconnect"])
                applied = op == "write" and rng.random() < 0.5
                pending[op] = (kind, applied)
                device.inject(FaultKind(kind), Operation(op), applied=applied)
                continue
            if step == "unplug":
                plugged = link = False
                device.unplug()
                continue
            if step == "plug":
                plugged = True
                device.plug()
                continue
            value = rng.uniform(0.0, 5.0)
            if step == "close":
                expected = DeviceStateError if state == "closed" else None
                state, link = "closed", False
            elif state != ("closed" if step == "connect" else "open"):
                expected = DeviceStateError
            elif step == "connect" and not plugged:
                expected = DeviceLostError
            else:
                link = link or step == "connect"
                kind, applied = pending.pop(step, (None, False))
                arrives = link and step == "write" and (kind is None or applied)
                if not link or kind == "disconnect":
                    expected = DeviceLostError
                    plugged = plugged and not link  # 接回後舊連線的失敗，不會再次拔除
                    link = False
                    state = "closed" if step == "connect" else "lost"
                    # 送達之後才斷線時，輸出已經改變。
                    if arrives:
                        output = value
                elif kind == "timeout":
                    expected = DeviceTimeoutError
                    link = step != "connect"
                    output = value if arrives else output
                else:
                    expected = None
                    if step == "connect":
                        state, output = "open", None
                    elif step == "write":
                        output = value
            action = {
                "connect": lambda: device.connect("AI0", "AO0"),
                "read": device.read,
                "write": lambda value=value: device.write({"AO0": value}),
                "close": device.close,
            }[step]
            raised = None
            try:
                action()
            except DeviceError as error:
                raised = type(error)
                assert error.device == "模擬裝置"
            assert raised is expected
            assert device.state.value == state
            assert device.output("AO0") == output
            seen.add((step, expected))
    # 關閉有 2 種結果；其他動作各有 4 種：成功、狀態不對、逾時、中斷。
    assert len(seen) == 2 + 3 * 4


def test_original_error_survives_a_failing_close():
    class Stuck(SimulatedDevice):
        def _close(self):
            raise OSError("卡住")

    with pytest.raises(ZeroDivisionError) as caught, Stuck().connect("AI0"):
        1 / 0  # noqa: B018
    assert "卡住" in caught.value.__notes__[0]
    device = Stuck()
    with pytest.raises(DeviceLostError, match="關閉時連線中斷（卡住）"), device.connect("AI0"):
        pass
    assert device.state is DeviceState.CLOSED
    device = Stuck().connect("AI0")
    device.unplug()
    with pytest.raises(DeviceLostError):
        device.read()
    device.close()  # 已知中斷，關閉時的錯誤不再回報


# 輸入與雜訊


def test_inputs_saturate_at_the_channel_range(device):
    device.connect("AI0", "AI1", "AI2", "DI0")
    device.set_input("AI0", 7.0)
    device.set_input("AI1", lambda t: -3)
    assert dict(device.read().values) == {"AI0": 5.0, "AI1": 0.0, "AI2": 0.0, "DI0": False}


def test_bad_inputs(device):
    for value in (math.nan, True, "1"):
        with pytest.raises(ChannelError):
            device.set_input("AI0", value)
    with pytest.raises(ChannelError):
        device.set_input("DI0", 1.0)
    with pytest.raises(ChannelError, match="類比輸出"):
        device.set_input("AO0", 1.0)
    with pytest.raises(ChannelError, match="類比輸入"):
        device.output("AI0")
    with pytest.raises(ChannelError, match="雜訊"):
        device.set_noise("DI0", 0.1)
    for value in (-0.1, math.nan, True):
        with pytest.raises(DeviceError, match="標準差"):
            device.set_noise("AI0", value)
    device.set_input("AI0", lambda t: math.nan)
    device.connect("AI0")
    with pytest.raises(ChannelError, match="有限"):
        device.read()


def test_noise_statistics_and_seed(clock):
    def samples(seed, n=20000):
        device = SimulatedDevice(seed=seed, clock=clock)
        device.set_input("AI0", 2.5)
        device.set_input("AI1", 2.5)
        device.set_noise("AI0", 0.05)
        device.connect("AI0", "AI1")
        readings = [device.read().values for _ in range(n)]
        assert {r["AI1"] for r in readings} == {2.5}
        return np.array([r["AI0"] for r in readings])

    x = samples(7)
    # 平均與標準差的抽樣誤差分別是 σ/√n 與 σ/√(2n)，容許 5 倍。
    assert abs(x.mean() - 2.5) < 5 * 0.05 / math.sqrt(x.size)
    assert abs(x.std() - 0.05) < 5 * 0.05 / math.sqrt(2 * x.size)
    # 常態分布在 1 個標準差內的比例是 68.27%。
    assert abs((abs(x - 2.5) < 0.05).mean() - 0.6827) < 5 * math.sqrt(0.6827 * 0.3173 / x.size)
    np.testing.assert_array_equal(x[:50], samples(7, 50))
    assert (x[:50] != samples(8, 50)).any()


def test_noise_cannot_leave_the_range(device):
    device.set_input("AI0", 5.0)
    device.set_noise("AI0", 1.0)
    device.connect("AI0")
    values = [device.read().values["AI0"] for _ in range(200)]
    assert max(values) == 5.0
    assert min(values) >= 0.0


@pytest.mark.parametrize("options", [{"skip": -1}, {"count": 0}, {"skip": 0.5}, {"applied": True}])
def test_bad_faults(device, options):
    with pytest.raises(DeviceError):
        device.inject(FaultKind.TIMEOUT, Operation.READ, **options)


# 驅動的規則


class Scripted(Device):
    """讀取時依序傳回或丟出指定的結果。"""

    def __init__(self, *results):
        super().__init__("測試", [ChannelSpec("A0", ANALOG, IN, 0.0, 5.0, "V")])
        self.results = list(results)
        self.closed = 0

    def _open(self, channels, fallback):
        pass

    def _read(self, channels):
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def _write(self, values):
        pass

    def _close(self):
        self.closed += 1


@pytest.mark.parametrize(
    ("reading", "words"),
    [
        (Reading({}), "沒有傳回資料"),
        (Reading({"A0": math.nan}), "有限"),
        (Reading({"A0": 5.5}), "超出範圍"),
        (Reading({"A0": True}), "數值"),
        (Reading({"A0": 1.0}, math.nan), "時間"),
    ],
)
def test_bad_data_from_a_driver_is_never_returned(reading, words):
    device = Scripted(reading, Reading({"A0": 1.0, "extra": 9.0})).connect("A0")
    with pytest.raises(DeviceDataError, match=words):
        device.read()
    good = device.read()
    assert dict(good.values) == {"A0": 1.0}
    assert good.time is None
    with pytest.raises(TypeError):
        good.values["A0"] = 2.0


def test_driver_exceptions():
    device = Scripted(TimeoutError(), OSError("拔除")).connect("A0")
    with pytest.raises(DeviceTimeoutError):
        device.read()
    assert device.state is DeviceState.OPEN
    with pytest.raises(DeviceLostError, match="拔除"):
        device.read()
    assert device.state is DeviceState.LOST
    # 驅動的缺陷不包裝，但不再信任這個連線。
    for error in (ValueError("缺陷"), KeyboardInterrupt()):
        device = Scripted(error).connect("A0")
        with pytest.raises(type(error)):
            device.read()
        assert device.state is DeviceState.LOST


def test_drivers_may_raise_device_errors_directly():
    reason = {"fix": "修正"}
    device = Scripted(DeviceTimeoutError("慢", **reason), DeviceLostError("斷", **reason))
    device.connect("A0")
    with pytest.raises(DeviceTimeoutError, match="裝置「測試」：慢"):
        device.read()
    assert device.state is DeviceState.OPEN
    with pytest.raises(DeviceLostError, match="裝置「測試」：斷"):
        device.read()
    assert device.state is DeviceState.LOST


def test_drivers_get_each_channel_once_and_no_empty_writes():
    class Recorder(Scripted):
        def _read(self, channels):
            self.seen = [c.name for c in channels]
            return Reading({"A0": 1.0})

        def _write(self, values):
            raise AssertionError("沒有值時不應該通訊")

    device = Recorder().connect("A0")
    device.read("A0", "A0")
    assert device.seen == ["A0"]
    device.write({})


def test_half_open_connection_is_cleaned_up():
    class Broken(Scripted):
        def _open(self, channels, fallback):
            raise ValueError("缺陷")

    device = Broken()
    with pytest.raises(ValueError, match="缺陷"):
        device.connect("A0")
    assert device.closed == 1
    assert device.state is DeviceState.CLOSED


def test_bad_devices():
    channel = ChannelSpec("A", DIGITAL, IN)
    with pytest.raises(SpecError, match="重複"):
        SimulatedDevice(channels=[channel, channel])
    with pytest.raises(SpecError, match="名稱"):
        SimulatedDevice(" ")
    for timeout in (0, -1, math.inf, math.nan, True):
        with pytest.raises(DeviceError, match="逾時"):
            SimulatedDevice(timeout=timeout)


def test_drivers_are_unverified_unless_recorded():
    assert SimulatedDevice().verification_label() == "模擬裝置"
    assert Scripted().verification_label() == "尚未實機驗證"

    class Checked(Scripted):
        verification = Verification(date(2027, 1, 2), "型號", "人員")

    assert Checked().verification_label() == "已實機驗證（2027-01-02，型號，人員）"


class Real(SimulatedDevice):
    """當作會驅動硬體的裝置；沒有說明看門狗。"""

    simulated = False


WATCHDOG = Watchdog("測試用的韌體", 10.0, 0.25)
SAFE = Fallback({"AO0": 0.0}, 0.5)


@pytest.mark.parametrize("value", [None, True, "有", 5.0, Watchdog])
def test_outputs_need_a_declared_watchdog(value):
    """漏填或填錯型別都視為沒有，仍然可以讀取。"""
    device = Real()
    device.watchdog = value
    for fallback in (None, SAFE):
        with pytest.raises(WatchdogError, match="沒有看門狗.*只能讀取") as caught:
            device.connect("AI0", "AO0", fallback=fallback)
        assert device.state is DeviceState.CLOSED and "watchdog" in caught.value.fix
    device.set_input("AI0", 1.5)
    assert device.connect("AI0").read().values["AI0"] == 1.5
    assert device.output("AO0") is None
    device.close()


def test_declared_watchdog_allows_outputs():
    device = Real()
    device.watchdog = WATCHDOG  # 同一種驅動可以依實際的裝置決定
    assert device.max_command_timeout == 10.0
    device.connect("AO0", fallback=SAFE).write({"AO0": 1.0})
    assert device.output("AO0") == 1.0
    assert Real().watchdog is None


def test_simulated_devices_need_no_watchdog():
    device = SimulatedDevice().connect("AO0")
    assert device.watchdog is None and device.max_command_timeout == math.inf
    assert device.describe_watchdog().startswith("不需要")


def test_old_attribute_is_not_a_watchdog():
    """只填寫舊的 ``max_command_timeout`` 的外掛，也視為沒有說明。"""

    class Old(Real):
        max_command_timeout = 5.0

    with pytest.raises(WatchdogError):
        Old().connect("AO0", fallback=SAFE)


def test_watchdog_description():
    assert WATCHDOG.describe(0.5) == "電腦停止控制約 0.75 秒後，由測試用的韌體送出安全值"
    assert "超過命令時限再過 0.25 秒後" in WATCHDOG.describe()
    assert "超過命令時限後" in Watchdog("PLC 程式", math.inf).describe()
    assert "只能讀取" in Real().describe_watchdog(0.5)


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ((" ", 1.0), "由誰負責"),
        ((None, 1.0), "由誰負責"),
        (("韌體", 0.0), "上限"),
        (("韌體", math.nan), "上限"),
        (("韌體", True), "上限"),
        (("韌體", 1.0, -0.1), "多等待"),
        (("韌體", 1.0, math.inf), "多等待"),
    ],
)
def test_bad_watchdogs(values, words):
    with pytest.raises(SpecError, match=words):
        Watchdog(*values)


def test_threads_take_turns():
    class Overlap(Scripted):
        busy = False
        overlapped = False

        def _read(self, channels):
            self.overlapped |= self.busy
            self.busy = True
            time.sleep(0.001)
            self.busy = False
            return Reading({"A0": 1.0})

    device = Overlap().connect("A0")
    threads = [
        threading.Thread(target=lambda: [device.read() for _ in range(10)]) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not device.overlapped


@pytest.mark.parametrize(
    ("values", "reason"),
    [({}, "沒有安全值"), ({"AO0": 6.0}, "超出範圍"), ({"AO0": True}, "需要一個數值")],
)
def test_unusable_fallback_is_rejected_before_connecting(values, reason):
    device = SimulatedDevice()
    with pytest.raises(ChannelError, match=reason) as caught:
        device.connect("AI0", "AO0", fallback=Fallback(values, 0.5))
    assert caught.value.channel == "AO0"
    assert device.state is DeviceState.CLOSED
    device.connect("AI0", "AO0", fallback=Fallback({"AO0": 1.0}, 0.5)).close()
