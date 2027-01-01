"""安全管理：輸出的啟用、限制、逾時與緊急停止。"""

import gc
import math
import random
import subprocess
import sys
import threading
import time
import weakref
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.io.device import (
    ChannelError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Watchdog,
    WatchdogError,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

CLOSED, DISABLED = OutputState.CLOSED, OutputState.DISABLED
ENABLED, STOPPED = OutputState.ENABLED, OutputState.STOPPED
TIMEOUT, DISCONNECT = FaultKind.TIMEOUT, FaultKind.DISCONNECT
READ, WRITE, CONNECT = Operation.READ, Operation.WRITE, Operation.CONNECT

LIMITS = {
    "AO0": OutputLimit(safe=1.0, minimum=0.5, maximum=4.0, rate=10.0),
    "DO0": OutputLimit(safe=True),
    "PWM0": OutputLimit(safe=0.0, rate=math.inf),
}
SAFE = {"AO0": 1.0, "DO0": True, "PWM0": 0.0}


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Manual(SafeOutputs):
    """不啟動背景執行緒，由測試決定何時檢查。"""

    def _start_watching(self):
        return None


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def device(clock):
    return SimulatedDevice(timeout=0.25, clock=clock, sleep=clock.sleep)


@pytest.fixture
def outputs(device, clock):
    manager = Manual(device, LIMITS, command_timeout=0.5, clock=clock)
    yield manager
    try:
        manager.close()
    except DeviceError:
        pass


def values(device, names=SAFE):
    return {name: device.output(name) for name in names}


def started(outputs):
    outputs.connect("AI0")
    outputs.enable()
    return outputs


# 啟用


def test_nothing_is_sent_until_enabled(outputs, device, clock):
    assert outputs.state is CLOSED
    outputs.connect("AI0")
    assert outputs.state is DISABLED
    assert values(device) == SAFE
    assert outputs.safe_confirmed
    assert outputs.reason == "連線後尚未啟用"
    command = {"AO0": 3.0, "DO0": False, "PWM0": 0.5}
    assert outputs.write(command) is None
    assert values(device) == SAFE
    assert outputs.read().values["AI0"] == 0.0
    outputs.enable()
    assert outputs.state is ENABLED
    assert outputs.reason == ""
    assert outputs.safe_confirmed  # 還沒送出命令
    assert values(device) == SAFE
    clock.now += 0.2
    assert dict(outputs.write(command)) == command
    assert values(device) == command
    assert not outputs.safe_confirmed
    outputs.enable()  # 已經啟用時不可打斷輸出
    assert values(device) == command
    outputs.disable()
    assert outputs.state is DISABLED
    assert outputs.reason == "操作者關閉輸出"
    assert values(device) == SAFE
    assert outputs.write(command) is None
    outputs.close()
    outputs.close()
    outputs.disable()
    assert outputs.state is CLOSED
    assert outputs.device_state is DeviceState.CLOSED


def test_actions_without_a_connection(outputs):
    for action in (outputs.read, outputs.enable, lambda: outputs.write({"AO0": 1.0})):
        with pytest.raises(DeviceStateError, match="沒有連線"):
            action()
    outputs.check()
    assert outputs.state is CLOSED


@pytest.mark.parametrize("kind", [TIMEOUT, DISCONNECT])
def test_connection_needs_a_confirmed_safe_state(outputs, device, kind):
    device.inject(kind, WRITE)
    with pytest.raises(DeviceError):
        outputs.connect()
    assert outputs.state is CLOSED
    assert not outputs.safe_confirmed
    assert device.state is DeviceState.CLOSED
    device.plug()
    outputs.connect()
    assert values(device) == SAFE


def test_enable_needs_a_confirmed_safe_state(outputs, device):
    outputs.connect()
    device.inject(TIMEOUT, WRITE)
    with pytest.raises(DeviceTimeoutError):
        outputs.enable()
    assert outputs.state is DISABLED
    assert not outputs.safe_confirmed
    outputs.enable()
    assert outputs.state is ENABLED


def test_an_output_without_limits_cannot_be_used(outputs, device):
    with pytest.raises(ChannelError, match="沒有設定限制") as caught:
        outputs.connect("AO1")
    assert caught.value.channel == "AO1"
    assert device.state is DeviceState.CLOSED
    started(outputs)
    with pytest.raises(ChannelError, match="沒有設定輸出的限制"):
        outputs.write({"AO1": 1.0})
    assert outputs.state is DISABLED


# 限制


def test_limits_match_exact_arithmetic(outputs, device, clock):
    """隨機的命令與間隔，和有理數計算的上下限與變化率比對。"""
    rng = random.Random(1)
    started(outputs)
    low, high, rate, longest = Fraction(1, 2), Fraction(4), Fraction(10), Fraction(1, 2)
    exact, moved, reached = Fraction(1), 0, 0
    for _ in range(2000):
        # 1/1024 的倍數可以用浮點數精確表示。
        gap = Fraction(rng.randrange(0, 200), 1024)
        clock.now += float(gap)
        command = Fraction(rng.randrange(-1024, 6 * 1024), 1024)
        target = min(max(command, low), high)
        step = rate * min(gap, longest)
        if abs(target - exact) <= step:
            exact, reached = target, reached + 1
        else:
            exact, moved = exact + (step if target > exact else -step), moved + 1
        sent = outputs.write({"AO0": float(command)})
        assert sent["AO0"] == device.output("AO0") == float(exact)
    assert moved > 500
    assert reached > 500


def test_servo_moves_gradually_only_between_pulses(device, clock):
    """0 是停止脈波：停止與重新開始都不經過端點，兩個脈寬之間才限制變化率。"""
    limit = OutputLimit(safe=0.0, minimum=0.001, maximum=0.002, rate=0.001)
    outputs = Manual(device, {"SERVO0": limit}, clock=clock)
    outputs.connect()
    assert device.output("SERVO0") == 0.0
    outputs.enable()

    def send(value):
        clock.now += 0.1
        sent = outputs.write({"SERVO0": value})["SERVO0"]
        assert sent == device.output("SERVO0")
        return sent

    assert send(0.0) == 0.0
    assert send(0.0015) == 0.0015  # 不先轉到 0.001
    assert [send(0.0018) for _ in range(4)] == pytest.approx([0.0016, 0.0017, 0.0018, 0.0018])
    assert send(0.0) == 0.0  # 立即停止，不逐步縮短
    assert send(0.0024) == 0.002  # 仍受上下限限制
    assert send(1e-9) == pytest.approx(0.0019)  # 不是 0，因此以下限為目標
    outputs.write({"SERVO0": 0.0019})
    outputs.emergency_stop()
    assert device.output("SERVO0") == 0.0
    outputs.close()


def test_servo_may_hold_a_position_as_its_safe_value(device, clock):
    limit = OutputLimit(safe=0.0015, minimum=0.001, maximum=0.002, rate=0.001)
    outputs = Manual(device, {"SERVO0": limit}, clock=clock)
    outputs.connect()
    outputs.enable()
    clock.now += 0.1
    assert outputs.write({"SERVO0": 0.002})["SERVO0"] == pytest.approx(0.0016)
    outputs.disable()
    assert device.output("SERVO0") == 0.0015
    outputs.close()


@pytest.mark.parametrize("name", ["minimum", "maximum"])
def test_servo_limits_cannot_be_zero(device, name):
    with pytest.raises(ChannelError, match="停止脈波"):
        SafeOutputs(device, {"SERVO0": OutputLimit(0.0, rate=1.0, **{name: 0.0})})


def test_starting_from_a_safe_value_outside_the_limits(device, clock):
    """安全值在上下限之外時，先到最近的端點，不可逐步經過不允許的範圍。"""
    limit = OutputLimit(safe=0.0, minimum=0.025, maximum=0.12, rate=0.1)
    outputs = Manual(device, {"PWM0": limit}, clock=clock)
    outputs.connect()
    outputs.enable()
    sent = [outputs.write({"PWM0": 0.075})["PWM0"]]
    for _ in range(6):
        clock.now += 0.1
        sent.append(outputs.write({"PWM0": 0.075})["PWM0"])
    assert sent == pytest.approx([0.025, 0.035, 0.045, 0.055, 0.065, 0.075, 0.075])
    # 等待後才送出第一個命令時，由範圍內最近的端點開始計算。
    outputs.disable()
    outputs.enable()
    clock.now += 0.1
    assert outputs.write({"PWM0": 0.075})["PWM0"] == pytest.approx(0.035)
    outputs.close()
    assert device.output("PWM0") == 0.0


def test_enabling_again_starts_from_the_safe_value(outputs, clock):
    started(outputs)
    for _ in range(10):
        clock.now += 0.1
        outputs.write({"AO0": 4.0})
    outputs.disable()
    clock.now += 0.1
    outputs.enable()
    clock.now += 0.125
    assert outputs.write({"AO0": 4.0})["AO0"] == 2.25  # 1 V + 10 V/s × 0.125 s


def test_a_long_pause_does_not_allow_a_big_jump(outputs, clock):
    started(outputs)
    clock.now += 1000.0  # 啟用後還沒有命令，不算逾時
    limited = Manual(outputs._device, {"AO0": OutputLimit(0.0, rate=2.0)}, clock=clock)
    outputs.close()
    limited.connect()
    limited.enable()
    clock.now += 1000.0
    limited.check()
    assert limited.state is ENABLED
    assert limited.write({"AO0": 5.0})["AO0"] == 1.0  # 2 V/s × 0.5 s
    clock.now -= 5.0  # 時鐘倒退時不改變
    assert limited.write({"AO0": 5.0})["AO0"] == 1.0
    limited.close()


def test_channels_without_a_command_keep_their_value(outputs, device, clock):
    started(outputs)
    outputs.write({"PWM0": 0.5, "DO0": False})
    clock.now += 0.2
    assert dict(outputs.write({"AO0": 2.0})) == {"AO0": 2.0}
    assert values(device) == {"AO0": 2.0, "DO0": False, "PWM0": 0.5}
    # 各通道分別計算間隔。
    clock.now += 0.125
    outputs.write({"PWM0": 0.6})
    clock.now += 0.125
    assert outputs.write({"AO0": 4.5})["AO0"] == 4.0


def test_unlimited_rate_and_types(outputs, clock):
    started(outputs)
    sent = outputs.write({"PWM0": np.float64(2.0), "DO0": np.False_})  # 間隔為 0
    assert dict(sent) == {"PWM0": 1.0, "DO0": False}
    assert type(sent["PWM0"]) is float
    assert type(sent["DO0"]) is bool
    with pytest.raises(TypeError):
        sent["PWM0"] = 0.0


@pytest.mark.parametrize(
    "command",
    [
        {"AO0": math.nan},
        {"AO0": math.inf},
        {"AO0": True},
        {"AO0": "1"},
        {"DO0": 1.0},
        {"AI0": 1.0},
        {"PWM0": 0.5, "X": 1.0},
    ],
)
def test_bad_commands_turn_the_outputs_off(outputs, device, clock, command):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    with pytest.raises(ChannelError) as caught:
        outputs.write(command)
    assert outputs.state is DISABLED
    assert outputs.reason == str(caught.value).splitlines()[0]
    assert values(device) == SAFE
    # 輸出關閉時也要指出，否則啟用後才會發現。
    with pytest.raises(ChannelError):
        outputs.write(command)


@pytest.mark.parametrize(
    ("name", "limit", "words"),
    [
        ("X", OutputLimit(0.0, rate=1.0), "不存在"),
        ("AI0", OutputLimit(0.0, rate=1.0), "類比輸入"),
        ("AO0", OutputLimit(6.0, rate=1.0), "安全值"),
        ("AO0", OutputLimit(math.nan, rate=1.0), "安全值"),
        ("DO0", OutputLimit(0.0), "安全值"),
        ("AO0", OutputLimit(0.0, minimum=-1.0, rate=1.0), "下限不合規定"),
        ("AO0", OutputLimit(0.0, maximum=5.1, rate=1.0), "上限不合規定"),
        ("AO0", OutputLimit(0.0, minimum=3.0, maximum=2.0, rate=1.0), "下限大於上限"),
        ("AO0", OutputLimit(0.0), "變化率"),
        ("AO0", OutputLimit(0.0, rate=0.0), "變化率"),
        ("AO0", OutputLimit(0.0, rate=math.nan), "變化率"),
        ("AO0", OutputLimit(0.0, rate=True), "變化率"),
        ("DO0", OutputLimit(False, rate=1.0), "數位輸出"),
        ("DO0", OutputLimit(False, minimum=0.0), "數位輸出"),
    ],
)
def test_bad_limits(device, name, limit, words):
    with pytest.raises(ChannelError, match=words) as caught:
        SafeOutputs(device, {name: limit})
    assert caught.value.channel == name


def test_bad_command_timeout(device):
    for value in (0, -1, math.inf, math.nan, True, None):
        with pytest.raises(DeviceError, match="時限"):
            SafeOutputs(device, LIMITS, command_timeout=value)


# 逾時與故障


def test_missing_commands_turn_the_outputs_off(outputs, device, clock):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    clock.now += 0.5
    outputs.write({})  # 不是新的命令
    outputs.check()
    assert outputs.state is ENABLED
    clock.now += 0.001
    outputs.check()
    assert outputs.state is DISABLED
    assert outputs.reason == "超過 0.5 秒沒有新的命令"
    assert values(device) == SAFE
    # 背景檢查還沒執行時，遲到的命令也不可送出。
    outputs.enable()
    outputs.write({"PWM0": 0.9})
    clock.now += 0.6
    assert outputs.write({"PWM0": 0.8}) is None
    assert values(device) == SAFE


@pytest.mark.parametrize("applied", [False, True])
def test_write_timeout_goes_to_the_safe_state(outputs, device, applied):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    device.inject(TIMEOUT, WRITE, applied=applied)
    with pytest.raises(DeviceTimeoutError):
        outputs.write({"PWM0": 0.8})
    assert outputs.state is DISABLED
    assert "沒有回應" in outputs.reason
    assert outputs.safe_confirmed
    assert values(device) == SAFE


def test_unconfirmed_safe_state_is_retried(outputs, device):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    device.inject(TIMEOUT, WRITE, count=3)
    with pytest.raises(UnsafeStateError, match="實際的輸出不明") as caught:
        outputs.disable()
    assert isinstance(caught.value.__cause__, DeviceTimeoutError)
    assert outputs.state is DISABLED
    assert not outputs.safe_confirmed
    outputs.check()
    outputs.check()
    assert (outputs.safe_confirmed, device.output("PWM0")) == (False, 0.9)
    outputs.check()
    assert outputs.safe_confirmed
    assert values(device) == SAFE


def test_read_failure_turns_the_outputs_off(outputs, device):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    device.inject(TIMEOUT, READ)
    with pytest.raises(DeviceTimeoutError):
        outputs.read()
    assert outputs.state is DISABLED
    assert values(device) == SAFE


def test_lost_connection_is_reported_as_unconfirmed(outputs, device):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    device.unplug()
    with pytest.raises(DeviceLostError):
        outputs.write({"PWM0": 0.8})
    assert outputs.device_state is DeviceState.LOST
    assert not outputs.safe_confirmed
    assert "連線中斷" in outputs.reason
    device.plug()
    with pytest.raises(DeviceStateError, match="連線已中斷"):
        outputs.enable()
    assert not outputs.emergency_stop()
    outputs.reset()
    with pytest.raises(UnsafeStateError):
        outputs.close()
    assert (outputs.state, device.state) == (CLOSED, DeviceState.CLOSED)
    outputs.connect()
    assert outputs.state is DISABLED
    assert values(device) == SAFE


def test_closing_retries_timeouts(outputs, device):
    started(outputs).write({"PWM0": 0.9})
    device.inject(TIMEOUT, WRITE, count=2)
    outputs.close()
    assert values(device) == SAFE
    started(outputs).write({"PWM0": 0.9})
    device.inject(TIMEOUT, WRITE, count=3)
    with pytest.raises(UnsafeStateError):
        outputs.close()
    assert (outputs.state, device.state) == (CLOSED, DeviceState.CLOSED)


def test_exceptions_in_the_caller(device, clock):
    with (
        pytest.raises(ZeroDivisionError),
        Manual(device, LIMITS, clock=clock).connect() as outputs,
    ):
        outputs.enable()
        outputs.write({"PWM0": 0.9})
        1 / 0  # noqa: B018
    assert values(device) == SAFE
    assert device.state is DeviceState.CLOSED
    with (
        pytest.raises(ZeroDivisionError) as caught,
        Manual(device, LIMITS, clock=clock).connect(),
    ):
        device.unplug()
        1 / 0  # noqa: B018
    assert "實際的輸出不明" in caught.value.__notes__[0]


def test_defective_driver_does_not_prevent_closing(clock):
    class Broken(SimulatedDevice):
        broken = False

        def _write(self, values):
            if self.broken:
                raise ValueError("缺陷")
            super()._write(values)

    device = Broken(clock=clock)
    outputs = started(Manual(device, LIMITS, clock=clock))
    device.broken = True
    with pytest.raises(ValueError, match="缺陷"):
        outputs.write({"PWM0": 0.5})
    assert outputs.reason == "程式錯誤：ValueError"
    assert outputs.state is DISABLED
    with pytest.raises(UnsafeStateError):
        outputs.close()
    assert device.state is DeviceState.CLOSED

    device = Broken(clock=clock)
    outputs = started(Manual(device, LIMITS, clock=clock))
    device.broken = True
    assert not outputs.emergency_stop()  # 送出安全值時才第一次遇到缺陷
    with pytest.raises(UnsafeStateError):
        outputs.close()

    class Stuck(SimulatedDevice):
        def _close(self):
            raise OSError("卡住")

    device = Stuck(clock=clock)
    outputs = started(Manual(device, LIMITS, clock=clock))
    with pytest.raises(DeviceLostError, match="關閉時連線中斷"):  # 安全值已確認，只有關閉失敗
        outputs.close()
    assert outputs.state is CLOSED
    assert values(device) == SAFE


# 緊急停止


def test_emergency_stop_needs_reset_and_enable(outputs, device):
    started(outputs)
    outputs.write({"PWM0": 0.9})
    assert outputs.emergency_stop()
    assert outputs.state is STOPPED
    assert outputs.reason == "緊急停止"
    assert values(device) == SAFE
    assert outputs.write({"PWM0": 0.9}) is None
    outputs.read()  # 仍可監看
    with pytest.raises(DeviceStateError, match="緊急停止"):
        outputs.enable()
    outputs.close()  # 關閉與重新連線都不會解除
    assert outputs.state is STOPPED
    outputs.connect()
    with pytest.raises(DeviceStateError, match="緊急停止"):
        outputs.enable()
    outputs.reset()
    assert outputs.state is DISABLED
    assert outputs.write({"PWM0": 0.9}) is None
    assert values(device) == SAFE
    outputs.enable()
    outputs.write({"PWM0": 0.9})
    assert device.output("PWM0") == 0.9


def test_emergency_stop_before_connecting(outputs):
    assert not outputs.emergency_stop()  # 無法確認任何事
    assert outputs.state is STOPPED
    assert outputs.reason == "緊急停止"
    outputs.connect()
    assert outputs.state is STOPPED


class Gate(SimulatedDevice):
    """可以讓下一次讀或寫停在中途，直到放行。"""

    def __init__(self, **options):
        super().__init__(**options)
        self.hold = None
        self.entered, self.release = threading.Event(), threading.Event()
        self.log = []

    def _pause(self, what):
        if self.hold == what:
            self.hold = None
            self.entered.set()
            assert self.release.wait(5)

    def _read(self, channels):
        self._pause("read")
        return super()._read(channels)

    def _write(self, values):
        self._pause("write")
        super()._write(values)
        self.log.append(dict(values))


@pytest.mark.parametrize("busy", ["read", "write"])
def test_emergency_stop_during_another_action(busy):
    """通訊進行中按下：立即生效，那次通訊之後的下一個寫入就是安全值。"""
    device = Gate()
    outputs = started(Manual(device, LIMITS, command_timeout=10))
    outputs.write({"PWM0": 0.9})
    device.hold = busy
    late = []

    def loop():
        if busy == "read":
            outputs.read()
        else:
            outputs.write({"PWM0": 0.7})
        late.extend(outputs.write({"PWM0": 0.6}) for _ in range(20))

    worker = threading.Thread(target=loop)
    worker.start()
    assert device.entered.wait(5)
    before = len(device.log)
    stopper = threading.Thread(target=outputs.emergency_stop)
    stopper.start()
    deadline = time.monotonic() + 5
    while outputs.state is not STOPPED and time.monotonic() < deadline:
        time.sleep(0.001)
    assert outputs.state is STOPPED  # 通訊還沒完成就已經生效
    device.release.set()
    worker.join(5)
    stopper.join(5)
    after = device.log[before:]
    if busy == "write":
        assert after.pop(0) == {"PWM0": 0.7}
    assert after
    assert all(entry == SAFE for entry in after)
    assert late == [None] * 20
    outputs.close()


def test_emergency_stop_while_enabling():
    device = Gate()
    outputs = Manual(device, LIMITS).connect()
    device.hold = "write"
    errors = []

    def enable():
        try:
            outputs.enable()
        except DeviceError as error:
            errors.append(error)

    worker = threading.Thread(target=enable)
    worker.start()
    assert device.entered.wait(5)
    stopper = threading.Thread(target=outputs.emergency_stop)
    stopper.start()
    while outputs.state is not STOPPED:
        time.sleep(0.001)
    device.release.set()
    worker.join(5)
    stopper.join(5)
    assert "緊急停止" in str(errors[0])
    outputs.reset()
    assert outputs.state is DISABLED
    outputs.close()


def test_waiting_emergency_stop_is_handled_by_whoever_has_the_lock(outputs, device):
    """按下之後還在等待鎖：下一個動作不論是什麼，都先送出安全值。"""
    actions = {
        "write": lambda: outputs.write({"PWM0": 0.5}),
        "read": outputs.read,
        "check": outputs.check,
        "reset": outputs.reset,
    }
    outputs.connect("AI0")
    for action in actions.values():
        outputs.reset()
        outputs.enable()
        outputs.write({"PWM0": 0.9})
        outputs._stopped = True
        action()
        assert values(device) == SAFE
        assert outputs.reason == "緊急停止"
        assert outputs.state is not ENABLED


def test_requested_stop_is_handled_by_the_next_action(outputs, device):
    """``request_stop`` 不等待；不論接著是什麼動作，都先送出安全值。"""
    actions = {
        "write": lambda: outputs.write({"PWM0": 0.5}),
        "read": outputs.read,
        "check": outputs.check,
        "reset": outputs.reset,
    }
    outputs.connect("AI0")
    for name, action in actions.items():
        outputs.reset()
        outputs.enable()
        outputs.write({"PWM0": 0.9})
        outputs.request_stop()
        assert outputs.state is STOPPED
        assert device.output("PWM0") == 0.9  # 還沒有使用裝置
        assert outputs.uncertain
        action()
        assert values(device) == SAFE
        assert outputs.reason == "緊急停止"
        assert outputs.state is (DISABLED if name == "reset" else STOPPED)
        assert not outputs.uncertain


def test_requested_stop_wakes_the_background_check():
    """背景檢查平常每 0.1 秒一次；要求緊急停止時不必等到下一次。"""
    device = SimulatedDevice()
    outputs = SafeOutputs(device, LIMITS, command_timeout=100.0).connect()
    slowest = 0.0
    try:
        for _ in range(20):
            outputs.enable()
            outputs.write({"PWM0": 0.9})
            begun = time.monotonic()
            outputs.request_stop()
            while device.output("PWM0") != 0.0:
                assert time.monotonic() - begun < 5
                time.sleep(0.0005)
            slowest += time.monotonic() - begun
            outputs.reset()
        assert slowest / 20 < 0.04  # 沒有喚醒時，平均約 0.05 秒
        begun = time.monotonic()
        for _ in range(20):
            outputs.close()  # 等待背景執行緒結束
            outputs.connect()
        assert time.monotonic() - begun < 20 * 0.04
    finally:
        outputs.close()


def test_requested_stop_repeats_the_safe_values_when_already_disabled(outputs, device):
    outputs.connect()
    device._outputs["PWM0"] = 0.3  # 裝置的輸出因其他原因改變
    outputs.request_stop()
    outputs.check()
    assert values(device) == SAFE
    assert outputs.reason == "緊急停止"


def test_requested_stop_without_a_connection(outputs):
    outputs.request_stop()
    assert outputs.state is STOPPED and not outputs.uncertain
    outputs.connect()
    with pytest.raises(DeviceStateError, match="緊急停止"):
        outputs.enable()
    assert outputs.state is STOPPED
    outputs.reset()
    outputs.enable()
    assert outputs.state is ENABLED


def test_request_during_reset_is_kept(outputs):
    started(outputs)
    trip = outputs._trip

    def pressed(*args, **options):
        result = trip(*args, **options)
        outputs._trip = trip
        outputs.request_stop()  # reset 已處理完先前的要求，還沒解除
        return result

    outputs.request_stop()
    outputs._trip = pressed
    outputs.reset()
    assert outputs.state is STOPPED
    with pytest.raises(DeviceStateError, match="緊急停止"):
        outputs.enable()


def test_reset_cannot_cancel_a_later_emergency_stop(outputs):
    """按下之後、取得鎖之前，另一個執行緒解除並重新啟用。"""
    started(outputs)
    lock = outputs._lock

    class Late:
        def __enter__(self):
            outputs._lock = lock
            outputs.reset()
            outputs.enable()
            return lock.__enter__()

        def __exit__(self, *details):
            return lock.__exit__(*details)

    outputs._lock = Late()
    outputs.emergency_stop()
    assert outputs.state is STOPPED
    assert outputs.safe_confirmed


def test_the_first_reason_is_kept(outputs, device, clock):
    started(outputs).write({"PWM0": 0.9})
    clock.now += 1.0
    outputs.check()
    outputs.disable()
    assert "沒有新的命令" in outputs.reason
    outputs.emergency_stop()
    outputs.disable()
    assert outputs.reason == "緊急停止"


# 背景檢查


def test_closed_outputs_are_released():
    outputs = SafeOutputs(SimulatedDevice(), LIMITS).connect()
    outputs.close()
    reference = weakref.ref(outputs)
    del outputs
    gc.collect()
    assert reference() is None


def test_background_check_with_the_real_clock():
    device = SimulatedDevice()
    outputs = SafeOutputs(device, LIMITS, command_timeout=0.05)
    started(outputs)
    outputs.write({"PWM0": 0.9})
    thread = outputs._watching[0]
    deadline = time.monotonic() + 5
    while outputs.state is ENABLED and time.monotonic() < deadline:
        time.sleep(0.005)
    assert outputs.state is DISABLED  # 沒有人呼叫 check
    assert outputs.safe_confirmed
    assert values(device) == SAFE
    outputs.close()
    assert not thread.is_alive()


def test_outputs_are_safe_when_the_program_ends():
    code = """
import atexit, math
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice
device = SimulatedDevice()
atexit.register(lambda: print(device.output("PWM0"), device.state.value))
outputs = SafeOutputs(device, {"PWM0": OutputLimit(0.0, rate=math.inf)}, command_timeout=60)
outputs.connect()
outputs.enable()
outputs.write({"PWM0": 0.9})
print(device.output("PWM0"))
END
"""
    for end, code_expected in (("", 0), ("raise SystemExit(3)", 3), ("1 / 0", 1)):
        done = subprocess.run(
            [sys.executable, "-c", code.replace("END", end)],
            capture_output=True, text=True, timeout=60,
        )  # fmt: skip
        assert done.returncode == code_expected
        assert done.stdout.split() == ["0.9", "0.0", "closed"]


# 隨機比對


class Reference:
    """另外寫的狀態機：由動作與預先抽出的故障，推算狀態、輸出與結果。

    faults 是之後每次寫入或讀取的結果："ok"、"lost_reply"（已套用但逾時）、"timeout"、"cut"。
    """

    def __init__(self):
        self.link = "closed"  # closed、open、lost
        self.on = self.latched = self.sure = False
        self.actual = None
        self.idle = None  # 距離上次命令的時間；None 是還沒有命令
        self.faults = {"write": [], "read": []}

    def talk(self, kind, value=None):
        if self.link != "open":
            return "state"
        result = self.faults[kind].pop(0) if self.faults[kind] else "ok"
        if kind == "write" and result in ("ok", "lost_reply"):
            self.actual = value
        if result == "cut":
            self.link = "lost"
        return {"ok": None, "lost_reply": "timeout", "timeout": "timeout", "cut": "lost"}[result]

    def off(self, tries=1):
        self.on, self.idle, self.sure = False, None, False
        for _ in range(tries):
            result = self.talk("write", 0.0)
            if result != "timeout":
                break
        self.sure = result is None
        return result

    def late(self):
        if self.on and self.idle is not None and self.idle > 512:
            self.off()

    def connect(self):
        if self.link != "closed":
            return "state"
        self.link, self.actual, self.sure = "open", None, False
        result = self.talk("write", 0.0)
        if result:
            self.link = "closed"
        else:
            self.sure = True
        return result

    def enable(self):
        if self.link == "closed" or self.latched:
            return "state"
        if self.on:
            return None
        self.sure = False
        result = self.talk("write", 0.0)
        if result is None:
            self.on = self.sure = True
            self.idle = None
        return result

    def write(self, value):
        if self.link == "closed":
            return "state"
        self.late()
        if value is None:
            self.off()
            return "channel"
        if not self.on:
            return None
        self.sure = False
        result = self.talk("write", min(max(value, 0.25), 0.75))
        if result:
            self.off()
        else:
            self.idle = 0
        return result

    def read(self):
        if self.link == "closed":
            return "state"
        result = self.talk("read")
        if result:
            self.off()
        return result

    def disable(self):
        return "unsafe" if self.link != "closed" and self.off() else None

    def stop(self):
        self.latched = True
        if self.link != "closed":
            self.off()

    def reset(self):
        self.latched = False

    def check(self):
        if self.link == "closed":
            return
        self.late()
        if not self.on and not self.sure:
            self.off()

    def close(self):
        if self.link == "closed":
            return None
        failed = self.off(tries=3)
        self.link = "closed"
        return "unsafe" if failed else None

    @property
    def state(self):
        if self.latched:
            return "stopped"
        return "closed" if self.link == "closed" else "enabled" if self.on else "disabled"


ERRORS = {
    None: type(None),
    "state": DeviceStateError,
    "timeout": DeviceTimeoutError,
    "lost": DeviceLostError,
    "channel": ChannelError,
    "unsafe": UnsafeStateError,
}


def test_random_sequences_match_an_independent_state_machine():
    rng = random.Random(20261226)
    seen = set()
    for _ in range(600):
        ticks = [0]
        device = SimulatedDevice(clock=lambda t=ticks: t[0] / 1024, sleep=lambda s: None)
        outputs = Manual(
            device,
            {"PWM0": OutputLimit(0.0, 0.25, 0.75, rate=math.inf)},
            command_timeout=0.5,
            clock=lambda t=ticks: t[0] / 1024,
        )
        model = Reference()
        for _ in range(60):
            step = rng.choices(
                ["connect", "enable", "write", "read", "disable", "stop", "reset", "check",
                 "close", "wait", "fault"],
                [4, 6, 12, 4, 1, 1, 3, 4, 1, 4, 3],
            )[0]  # fmt: skip
            if step == "wait":
                gap = rng.choice([100, 512, 513])
                ticks[0] += gap
                if model.idle is not None:
                    model.idle += gap
                continue
            if step == "fault":
                kind = rng.choice(["write", "read"])
                if model.faults[kind]:
                    continue
                skip, count = rng.randrange(2), rng.randrange(1, 5)
                name = rng.choice(["timeout", "timeout", "lost_reply", "cut"])
                if name == "cut":
                    count = 1
                if name == "lost_reply" and kind == "read":
                    name = "timeout"
                model.faults[kind] = ["ok"] * skip + [name] * count
                device.inject(
                    DISCONNECT if name == "cut" else TIMEOUT,
                    Operation(kind),
                    skip=skip,
                    count=count,
                    applied=name == "lost_reply",
                )
                continue
            args = ()
            if step == "write":
                args = (rng.choice([None, 0.0, 0.3, 0.5, 0.7, 1.0]),)
            before = model.state
            expected = getattr(model, step)(*args)
            if step == "connect":
                device.plug()
            if step == "write":
                args = ({"PWM0": math.nan if args[0] is None else args[0]},)
            action = getattr(outputs, "emergency_stop" if step == "stop" else step)
            raised = None
            try:
                result = action(*args)
            except DeviceError as error:
                raised = error
                result = None
            assert type(raised) is ERRORS[expected], (step, raised)
            assert outputs.state.value == model.state
            assert device.output("PWM0") == model.actual
            assert outputs.safe_confirmed == model.sure
            assert device.state.value == model.link
            if step == "stop":
                assert result == model.sure
            if step == "write" and raised is None:
                sent = None if result is None else result["PWM0"]
                assert sent == (model.actual if model.on else None)
            # 規格本身的要求，不經過上面的推算。
            if outputs.safe_confirmed:
                assert device.output("PWM0") == 0.0
            seen.add((step, before, expected))
        # 停用後，背景檢查最後一定會讓仍有連線的裝置回到安全值。
        try:
            outputs.disable()
        except UnsafeStateError:
            for _ in range(6):
                outputs.check()
        if device.state is DeviceState.OPEN:
            assert outputs.safe_confirmed
            assert device.output("PWM0") == 0.0
        try:
            outputs.close()
        except UnsafeStateError:
            pass
        assert device.state is DeviceState.CLOSED
    assert {"unsafe", "lost", "timeout", "state", "channel", None} == {e for *_, e in seen}
    assert len(seen) > 40


def test_threads_with_random_faults_end_in_the_safe_state():
    """多個執行緒同時操作；緊急停止完成後，沒有任何命令再送出。"""
    for seed in range(20):
        device = Gate()
        outputs = SafeOutputs(device, LIMITS, command_timeout=0.05)
        started(outputs)
        device.timeout = 0.001
        rng = random.Random(seed)
        device.inject(TIMEOUT, WRITE, skip=rng.randrange(5, 50))
        done = threading.Event()

        def run(done=done, outputs=outputs, seed=seed):
            rng = random.Random(seed)
            while not done.is_set():
                try:
                    if rng.random() < 0.1:
                        outputs.enable()
                    elif rng.random() < 0.3:
                        outputs.read()
                    else:
                        outputs.write({"PWM0": rng.random(), "DO0": False})
                except DeviceError:
                    pass

        threads = [threading.Thread(target=run) for _ in range(3)]
        for thread in threads:
            thread.start()
        time.sleep(0.02)
        outputs.emergency_stop()
        mark = len(device.log)
        time.sleep(0.01)
        done.set()
        for thread in threads:
            thread.join(5)
        assert all(entry == SAFE for entry in device.log[mark:])
        outputs.close()
        assert values(device) == SAFE


def test_device_receives_the_safe_values_and_the_command_timeout():
    seen = []

    class Spy(SimulatedDevice):
        def _open(self, channels, fallback):
            seen.append(fallback)
            super()._open(channels, fallback)

    limits = {"AO0": OutputLimit(0.5, rate=math.inf), "DO0": OutputLimit(True)}
    with SafeOutputs(Spy(), limits, command_timeout=0.3).connect("AI0"):
        pass
    (fallback,) = seen
    assert dict(fallback.values) == {"AO0": 0.5, "DO0": True}
    assert fallback.command_timeout == 0.3


def test_outputs_are_refused_without_a_watchdog():
    class Real(SimulatedDevice):
        simulated = False

    limits = {"AO0": OutputLimit(0.5, rate=math.inf)}
    with pytest.raises(WatchdogError, match="沒有看門狗"):
        SafeOutputs(Real(), limits)
    device = Real()
    device.set_input("AI0", 2.0)
    with SafeOutputs(device, {}).connect("AI0") as outputs:
        assert outputs.read().values["AI0"] == 2.0
        outputs.enable()  # 沒有輸出可以送出
        with pytest.raises(ChannelError, match="沒有設定輸出的限制"):
            outputs.write({"AO0": 1.0})
    assert device.output("AO0") is None
    device = Real()
    device.watchdog = Watchdog("測試用的韌體", 1.0)
    with pytest.raises(DeviceError, match="最長只能配合 1 秒"):
        SafeOutputs(device, limits, command_timeout=1.5)
    with SafeOutputs(device, limits, command_timeout=1.0).connect() as outputs:
        outputs.enable()
        outputs.write({"AO0": 3.0})
        assert device.output("AO0") == 3.0
    assert device.output("AO0") == 0.5
