"""同時使用多個裝置：任何一個失敗時全部停用，以及通道的對應與週期的量測。只使用模擬裝置。"""

import contextlib
import math
import random
import re
import threading
import time
from fractions import Fraction
from pathlib import Path

import pytest
from test_connection import LONG, loop, plan_of, until
from test_realtime import Recorded
from test_safety import FakeClock, Gate, Manual

from labcontrol.apps.hardware import Choice, Connection, SetupError, check, needs
from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import (
    ChannelError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Watchdog,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.safetygroup import SafeOutputGroup
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

CLOSED, DISABLED = OutputState.CLOSED, OutputState.DISABLED
ENABLED, STOPPED = OutputState.ENABLED, OutputState.STOPPED
TIMEOUT, DISCONNECT = FaultKind.TIMEOUT, FaultKind.DISCONNECT
READ, WRITE, CONNECT = Operation.READ, Operation.WRITE, Operation.CONNECT
LIMIT = OutputLimit(safe=1.0, rate=math.inf)
RUN = {"甲/AO0": 3.0, "乙/AO0": 4.0}


class Rig:
    """甲、乙有輸出，丙只讀取。預設不啟動背景執行緒，由測試決定何時檢查。"""

    def __init__(self, kind=Manual, device=SimulatedDevice, *, clock=None, **options):
        self.clock = clock or FakeClock()
        times = {} if device is Gate else {"clock": self.clock, "sleep": self.clock.sleep}
        self.a, self.b, self.c = (device(name=n, timeout=0.25, **times) for n in "甲乙丙")
        if device is not Gate:
            options["clock"] = self.clock
        self.members = [
            kind(self.a, {"AO0": LIMIT}, **options),
            kind(self.b, {"AO0": LIMIT}, **options),
            kind(self.c, {}, **options),
        ]
        self.group = SafeOutputGroup(self.members)

    def start(self):
        self.group.connect("甲/AI0", "丙/AI0", "丙/AI1")
        self.group.enable()
        assert dict(self.group.write(RUN)) == RUN
        assert self.values() == (3.0, 4.0)
        return self

    def values(self):
        return self.a.output("AO0"), self.b.output("AO0")


def shut(*managers):
    """結束時關閉，避免留到程式結束才處理；刻意斷線的會回報錯誤。"""
    for manager in managers:
        with contextlib.suppress(Exception):
            manager.close()


@pytest.fixture
def rig():
    rig = Rig()
    yield rig
    shut(rig.group)


# 一般的操作


def test_channels_are_split_between_the_devices(rig):
    group = rig.group
    assert set(group.channels) == set(group.limits) == {"甲/AO0", "乙/AO0"}
    assert group.available["丙/AI3"].name == "AI3"
    assert (group.state, group.device_state) == (CLOSED, DeviceState.CLOSED)
    rig.a.set_input("AI0", 1.5)
    rig.c.set_input("AI0", 2.5)
    group.connect("甲/AI0", "丙/AI0")
    assert (group.state, group.device_state) == (DISABLED, DeviceState.OPEN)
    assert group.reason == "連線後尚未啟用"
    assert group.write(RUN) is None
    assert rig.values() == (1.0, 1.0) and group.safe_confirmed
    group.enable()
    assert (group.state, group.reason) == (ENABLED, "")
    assert dict(group.write({"乙/AO0": 9.0})) == {"乙/AO0": 5.0}  # 各自的上限
    assert rig.values() == (1.0, 5.0)
    assert dict(group.read("丙/AI0", "甲/AI0").values) == {"甲/AI0": 1.5, "丙/AI0": 2.5}
    assert dict(group.read().values) == {"甲/AI0": 1.5, "丙/AI0": 2.5}
    assert group.read().time is None
    group.disable()
    assert (group.state, group.reason) == (DISABLED, "操作者關閉輸出")
    assert rig.values() == (1.0, 1.0)
    group.close()
    group.close()
    assert (group.state, group.device_state) == (CLOSED, DeviceState.CLOSED)


def test_names_must_identify_one_device(rig):
    with pytest.raises(SpecError, match="沒有任何裝置"):
        SafeOutputGroup([])
    with pytest.raises(SpecError, match="重複：模擬裝置"):
        SafeOutputGroup([SafeOutputs(SimulatedDevice(), {}) for _ in range(2)])
    for name in ("AI0", "丁/AI0"):
        with pytest.raises(ChannelError, match="沒有指定使用中的裝置"):
            rig.group.connect(name)
    assert rig.group.state is CLOSED
    rig.start()
    with pytest.raises(ChannelError):
        rig.group.write({"AO0": 1.0})
    assert rig.group.state is DISABLED and rig.values() == (1.0, 1.0)


def test_command_timeout_ignores_devices_without_outputs():
    devices = [SimulatedDevice(name) for name in "甲乙"]
    group = SafeOutputGroup(
        [
            SafeOutputs(devices[0], {"AO0": LIMIT}, command_timeout=0.5),
            SafeOutputs(devices[1], {}, command_timeout=0.1),
        ]
    )
    assert group.command_timeout == 0.5


# 任何一個裝置失敗


@pytest.mark.parametrize("kind", [TIMEOUT, DISCONNECT])
@pytest.mark.parametrize("who", ["a", "b", "c"])
@pytest.mark.parametrize("operation", [READ, WRITE])
def test_any_failure_stops_every_device(rig, kind, who, operation):
    if (who, operation) in (("b", READ), ("c", WRITE)):
        pytest.skip("這個裝置沒有選用輸入或輸出")
    rig.start()
    bad = getattr(rig, who)
    bad.inject(kind, operation, count=3)
    error = DeviceTimeoutError if kind is TIMEOUT else DeviceLostError
    with pytest.raises(error):
        rig.group.read() if operation is READ else rig.group.write({"甲/AO0": 2.0, "乙/AO0": 2.0})
    assert rig.group.state is DISABLED
    assert {m.state for m in rig.members} == {DISABLED}
    assert f"裝置「{bad.name}」" in rig.group.reason
    for device in (rig.a, rig.b):  # 丟出錯誤時，正常的裝置已經收到安全值
        if device is not bad:
            assert device.output("AO0") == 1.0
    assert rig.group.write(RUN) is None or kind is DISCONNECT
    # 只讀取的裝置斷線，不代表有輸出不明
    lost_writer = kind is DISCONNECT and who != "c"
    assert rig.group.uncertain is lost_writer or kind is TIMEOUT
    if kind is DISCONNECT:
        assert rig.group.device_state is DeviceState.LOST
    if lost_writer:
        with pytest.raises(UnsafeStateError, match=bad.name):
            rig.group.close()
    else:
        rig.group.close()
    assert {m.device_state for m in rig.members} == {DeviceState.CLOSED}


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "3"])
def test_a_bad_command_reaches_no_device(rig, bad):
    """乙的命令不合規定時，排在前面的甲也不可先收到這一批命令。"""
    log = []
    original = rig.a._write
    rig.a._write = lambda values: (log.append(dict(values)), original(values))
    rig.start()
    log.clear()
    with pytest.raises(ChannelError):
        rig.group.write({"甲/AO0": 2.0, "乙/AO0": bad})
    assert log and all(values == {"AO0": 1.0} for values in log)
    assert rig.values() == (1.0, 1.0) and rig.group.state is DISABLED


def test_a_late_command_to_one_device_stops_all(rig):
    rig.start()
    for _ in range(4):
        rig.clock.now += 0.2
        if rig.group.state is ENABLED:
            rig.group.write({"甲/AO0": 2.0})  # 乙沒有新的命令
        rig.group.check()
    rig.group.check()
    assert rig.group.state is DISABLED
    assert rig.group.reason == "裝置「乙」：超過 0.5 秒沒有新的命令"
    assert rig.values() == (1.0, 1.0)


def test_background_threads_link_the_devices():
    """沒有人呼叫群組時，一個裝置的時限也會停用其他裝置。"""
    rig = Rig(SafeOutputs, Gate, command_timeout=0.1)
    rig.group.connect("丙/AI0")
    rig.group.enable()
    rig.group.write({"甲/AO0": 3.0})  # 乙還沒有命令，因此沒有自己的時限
    until(lambda: rig.group.state is DISABLED and rig.members[1].safe_confirmed)
    until(lambda: rig.values() == (1.0, 1.0))
    assert {m.state for m in rig.members} == {DISABLED}
    assert rig.group.reason.startswith("裝置「甲」：超過 0.1 秒")
    rig.group.enable()  # 先前的連動不可影響重新啟用
    time.sleep(0.15)
    assert rig.group.state is ENABLED
    rig.group.close()


def test_connection_failure_closes_the_others(rig):
    rig.c.inject(DISCONNECT, CONNECT)
    with pytest.raises(DeviceLostError, match="丙"):
        rig.group.connect()
    assert {m.device_state for m in rig.members} == {DeviceState.CLOSED}
    assert rig.values() == (1.0, 1.0)


def test_enable_is_all_or_nothing(rig):
    rig.group.connect()
    rig.b.inject(TIMEOUT, WRITE)
    with pytest.raises(DeviceTimeoutError):
        rig.group.enable()
    assert {m.state for m in rig.members} == {DISABLED}
    assert "乙" in rig.group.reason
    rig.group.enable()
    assert rig.group.state is ENABLED


def test_a_device_that_stops_while_enabling_keeps_all_disabled(rig):
    rig.group.connect()
    original = rig.b._write

    def write(values):  # 啟用乙的期間，甲停用了輸出
        rig.b._write = original
        rig.members[0].disable("測試")
        original(values)

    rig.b._write = write
    with pytest.raises(DeviceStateError, match="甲"):
        rig.group.enable()
    assert {m.state for m in rig.members} == {DISABLED}


def test_enable_without_a_connection_or_after_a_stop(rig):
    with pytest.raises(DeviceStateError, match="沒有連線"):
        rig.group.enable()
    rig.group.connect()
    assert rig.group.emergency_stop()
    with pytest.raises(DeviceStateError, match="緊急停止"):
        rig.group.enable()
    assert rig.group.reason == "緊急停止"
    rig.group.reset()
    assert rig.group.state is DISABLED
    rig.group.enable()
    assert rig.group.state is ENABLED


def test_one_failure_does_not_skip_closing_the_others(rig):
    rig.start()
    rig.a._close = lambda: (_ for _ in ()).throw(RuntimeError("驅動的缺陷"))
    with pytest.raises(RuntimeError):
        rig.group.close()
    assert {m.device_state for m in rig.members} == {DeviceState.CLOSED}
    assert rig.values() == (1.0, 1.0)


def test_closing_reports_an_unknown_output_first(rig):
    rig.start()
    rig.b.unplug()
    rig.a._close = lambda: (_ for _ in ()).throw(OSError("甲無法關閉"))
    with pytest.raises(UnsafeStateError, match="乙") as caught:
        rig.group.close()
    assert "甲無法關閉" in "".join(caught.value.__notes__)
    assert rig.group.uncertain


# 一個裝置沒有回應


@pytest.mark.parametrize("stop", ["request_stop", "emergency_stop", "disable", "close"])
def test_a_stuck_device_does_not_delay_the_others(stop):
    """甲的讀取卡住時，乙仍立即收到安全值；甲放行之後也收到。"""
    rig = Rig(SafeOutputs, Gate, command_timeout=LONG).start()
    rig.a.hold = "read"
    reader = threading.Thread(target=rig.group.read)
    reader.start()
    assert rig.a.entered.wait(LONG)
    stopper = threading.Thread(target=getattr(rig.group, stop))
    stopper.start()
    try:
        until(lambda: rig.b.output("AO0") == 1.0, seconds=3.0)  # 短於甲卡住的時間
        assert rig.a.log[-1] == {"AO0": 3.0}  # 仍卡住；查詢 output 會等待同一個鎖
        assert rig.group.state is not ENABLED
    finally:
        rig.a.release.set()
        stopper.join(LONG)
        reader.join(LONG)
    until(lambda: rig.values() == (1.0, 1.0))
    if stop.endswith("stop"):
        assert rig.group.state is STOPPED
    rig.group.close()


def test_a_requested_disable_takes_effect_before_it_is_handled(rig):
    member = rig.start().members[0]
    member.request_disable("測試")
    assert member._wake.is_set()  # 背景執行緒不等到下一次定期檢查
    assert member.state is DISABLED and rig.a.output("AO0") == 3.0
    assert member.write({"AO0": 2.0}) is None
    assert rig.values() == (1.0, 4.0) and member.reason == "測試"


def test_commands_are_blocked_as_soon_as_a_stop_is_requested(rig):
    rig.start()
    rig.group.request_stop()
    assert rig.group.state is STOPPED
    assert rig.group.write(RUN) is None
    assert rig.values() == (1.0, 1.0)


def test_a_stop_between_two_devices_sends_nothing_more(rig):
    """甲收到命令之後、送給乙之前按下緊急停止。"""
    rig.start()
    original = rig.a._write

    def write(values):
        rig.a._write = original
        original(values)
        rig.group.request_stop()

    rig.a._write = write
    assert rig.group.write({"甲/AO0": 2.0, "乙/AO0": 2.0}) is None
    rig.group.check()
    assert rig.values() == (1.0, 1.0)


# 隨機的操作


@pytest.mark.parametrize("seed", range(40))
def test_a_group_of_one_behaves_like_a_single_device(seed):
    rng = random.Random(seed)
    clock = FakeClock()
    devices = [SimulatedDevice("甲", timeout=0.25, clock=clock, sleep=lambda s: None) for _ in "12"]
    limits = {"AO0": OutputLimit(1.0, 0.5, 4.0, 10.0), "DO0": OutputLimit(True)}
    single, member = (Manual(d, limits, clock=clock) for d in devices)
    group = SafeOutputGroup([member])

    def attempt(action):
        try:
            return action(), None
        except LabControlError as error:
            return None, type(error)

    for _ in range(120):
        what = rng.choice(
            "connect enable enable write write write read disable stop request reset check close "
            "fault plug wait".split()
        )
        value = rng.choice([rng.uniform(-1, 6), rng.uniform(0, 5), math.nan])
        kind, where = rng.choice([TIMEOUT, DISCONNECT]), rng.choice([READ, WRITE, CONNECT])
        found = []
        for device, outputs, prefix in zip(devices, (single, group), ("", "甲/"), strict=True):
            actions = {
                "connect": lambda o=outputs, p=prefix: o.connect(f"{p}AI0") and None,
                "enable": outputs.enable,
                "write": lambda o=outputs, p=prefix: o.write({f"{p}AO0": value, f"{p}DO0": False}),
                "read": lambda o=outputs: list(o.read().values.values()),
                "disable": outputs.disable,
                "stop": outputs.emergency_stop,
                "request": outputs.request_stop,
                "reset": outputs.reset,
                "check": outputs.check,
                "close": outputs.close,
                "fault": lambda d=device: d.inject(kind, where),
                "plug": device.plug,
                "wait": lambda: None,
            }
            result, error = attempt(actions[what])
            if what == "write" and result is not None:
                result = list(result.values())
            found.append((result, error, outputs.state, outputs.device_state))
            found[-1] += (device.output("AO0"), device.output("DO0"))
            found[-1] += (outputs.safe_confirmed, outputs.uncertain)
        assert found[0] == found[1], what
        if what == "wait":
            clock.now += rng.choice([0.05, 0.6])
    shut(single, group)


@pytest.mark.parametrize("seed", range(60))
def test_random_faults_never_leave_a_device_running(seed):
    """每次操作後：沒有啟用時，連得上而且已確認的裝置都在安全值，且沒有只啟用一部分。"""
    rng = random.Random(seed)
    rig = Rig()
    devices, group = (rig.a, rig.b, rig.c), rig.group
    enabled = tripped = 0
    for _ in range(150):
        what = rng.choice("open enable enable write write write read fault wait stop".split())
        before = group.state
        try:
            if what == "open":
                group.reset()
                if group.device_state is not DeviceState.OPEN:
                    for device in devices:
                        device.plug()
                    try:
                        group.close()
                    finally:
                        group.connect("甲/AI0", "丙/AI0")
            elif what == "enable":
                group.enable()
            elif what == "write":
                sent = group.write({n: rng.uniform(2, 5) for n in RUN})
                assert (sent is not None) == (group.state is ENABLED)
            elif what == "read":
                group.read()
            elif what == "fault":
                rng.choice(devices).inject(
                    rng.choice([TIMEOUT, TIMEOUT, DISCONNECT]), rng.choice([READ, WRITE])
                )
            elif what == "stop":
                group.emergency_stop()
            else:
                rig.clock.now += rng.choice([0.1, 0.6])
                group.check()
        except DeviceError:
            assert group.state is not ENABLED
        states = {member.state for member in rig.members}
        assert states == {ENABLED} or ENABLED not in states
        enabled += group.state is ENABLED
        tripped += before is ENABLED and group.state is not ENABLED
        if group.state is not ENABLED:
            for member, device in zip(rig.members[:2], devices, strict=False):
                value = device.output("AO0")
                assert value in (1.0, None) or member.uncertain
    assert enabled and tripped
    shut(group)


# 接到模型


class Board(SimulatedDevice):
    simulated = False
    watchdog = Watchdog("測試的韌體", 0.6)


class Meter(SimulatedDevice):
    """沒有看門狗的獨立量測裝置，只能讀取。"""

    simulated = False


def test_the_cycle_includes_every_device():
    """週期 1/64 秒：三次通訊各 1/256 秒時剛好來得及；量測再慢一些，就全部算入逾時。"""
    h = Fraction(1, 64)
    for slow, overruns in ((1 / 256, 0), (3 / 256, 32)):
        clock = FakeClock()
        board = Recorded(clock, name="板", latency=1 / 256)
        meter = Recorded(clock, name="表", latency=slow)
        group = SafeOutputGroup(
            [
                Manual(board, {"AO0": LIMIT}, clock=clock),
                Manual(meter, {}, clock=clock),
            ]
        )
        params = {"period": float(h)}
        plan = plan_of(
            ("analog_input", "A", params),
            ("analog_input", "B", params),
            ("analog_output", "C", params),
        )
        wiring = {"A": "板/AI0", "B": "表/AI0", "C": "板/AO0"}
        realtime = RealTime(group, wiring, clock=clock, sleep=clock.sleep)
        assert realtime.inputs(plan) == ("板/AI0", "表/AI0")
        group.connect(*realtime.inputs(plan))
        group.enable()
        execution = Execution(Simulation(plan, str(float(h))), 32 * float(h), realtime=realtime)
        execution.start()
        assert execution.wait(LONG)
        assert execution.status.state is RunState.FINISHED, execution.status
        stats = execution.status.timing
        assert stats.max_work == pytest.approx(2 / 256 + slow, abs=1e-12)
        assert abs(stats.overruns - overruns) <= 1
        group.close()


def test_realtime_reports_wrong_wiring(rig):
    plan = loop()
    for wiring, text in (
        ({"AI0": "丙/AI9", "PWM0": "甲/PWM0"}, "沒有通道「丙/AI9」"),
        ({"AI0": "丙/AI0", "PWM0": "甲/PWM0"}, "「甲/PWM0」沒有設定限制"),
        ({}, "沒有通道「AI0」"),
    ):
        with pytest.raises(SimulationError, match=text):
            RealTime(rig.group, wiring).link(Simulation(plan, "0.01"))


PWM = OutputLimit(safe=0.0, rate=math.inf)
CHOICES = {"AI0": Choice("AI0", device="表"), "PWM0": Choice("PWM0", PWM, device="板")}


def run(connection, plan, seconds):
    execution = Execution(Simulation(plan, "0.01"), seconds, realtime=connection.realtime(plan))
    execution.start()
    assert execution.wait(LONG)
    status = execution.status
    return status


def test_a_model_uses_an_independent_meter():
    """由沒有看門狗的裝置讀取，由控制板輸出：占空比 = 0.1 × 電壓。"""
    plan, sent = loop(), []
    board, meter = Board("板"), Meter("表")
    original = board._write
    board._write = lambda values: (sent.append(values["PWM0"]), original(values))
    meter.set_input("AI0", 3.0)
    board.set_input("AI0", 5.0)  # 不可誤讀控制板的同名通道
    connection = Connection([board, meter], needs(plan), CHOICES)
    connection.connect()
    assert connection.wait(LONG)
    connection.enable()
    assert connection.wait(LONG)
    status = connection.status
    assert status.error is None and status.output is ENABLED
    assert (status.device, status.simulated) == ("板、表", False)
    assert status.verification == "板：尚未實機驗證；表：尚未實機驗證"
    assert [(d.device, d.writes, d.link) for d in status.devices] == [
        ("板", True, DeviceState.OPEN),
        ("表", False, DeviceState.OPEN),
    ]
    assert connection.describe_outputs()[0].startswith("板/PWM0（模型的「PWM0」）：0 到 1")
    assert connection.describe_watchdog() == "板：電腦停止控制約 0.5 秒後，由測試的韌體送出安全值"
    assert run(connection, plan, 0.1).state is RunState.FINISHED
    assert sorted(set(sent)) == pytest.approx([0.0, 0.3], abs=1e-12)
    assert board.output("PWM0") == 0.0
    # 量測裝置斷線：執行停止，控制板回到安全值，而且不是「輸出不明」
    connection.enable()
    assert connection.wait(LONG)
    meter.inject(DISCONNECT, READ, skip=3)
    status = run(connection, plan, LONG)
    assert status.state is RunState.FAILED and "表" in str(status.error)
    assert board.output("PWM0") == 0.0
    status = connection.status
    assert (status.link, status.output, status.uncertain) == (DeviceState.LOST, DISABLED, False)
    assert [d.link for d in status.devices] == [DeviceState.OPEN, DeviceState.LOST]
    assert not any(d.uncertain for d in status.devices)
    connection.close()
    assert connection.wait(LONG) and connection.status.error is None


def test_setup_lists_the_problems_of_several_devices():
    plan = loop()
    found, board, meter = needs(plan), Board("板"), Meter("表")

    def problems(choices, devices=(board, meter), timeout=0.5):
        return "\n".join(map(str, check(found, devices, choices, timeout)))

    assert problems(CHOICES) == ""
    assert "沒有選擇裝置" in problems(CHOICES, ())
    assert "名稱重複：板" in problems(CHOICES, (board, Board("板")))
    assert "沒有使用裝置「表」" in problems({**CHOICES, "AI0": Choice("AI0", device="板")})
    assert "還沒有選擇裝置" in problems({**CHOICES, "AI0": Choice("AI0")})
    assert "沒有裝置「別的」" in problems({**CHOICES, "AI0": Choice("AI0", device="別的")})
    assert "還沒有選擇裝置的通道" in problems({"PWM0": CHOICES["PWM0"]})
    swapped = {"AI0": Choice("AI0", device="板"), "PWM0": Choice("PWM0", PWM, device="表")}
    assert "裝置「表」沒有看門狗" in problems(swapped)
    assert "裝置「板」：命令的時限 0.8 秒太長" in problems(CHOICES, timeout=0.8)
    with pytest.raises(SetupError):
        Connection([board, meter], found, swapped)
    # 只讀取的裝置不受自己的看門狗時限限制
    short = Board("表")
    short.watchdog = Watchdog("測試的韌體", 0.05)
    assert problems(CHOICES, (board, short)) == ""
    connection = Connection([board, short], found, CHOICES)
    assert connection.outputs.command_timeout == 0.5
    # 只要有一個實機，就不可顯示成模擬裝置
    mixed = Connection([board, SimulatedDevice("表")], found, CHOICES).status
    assert not mixed.simulated and [d.simulated for d in mixed.devices] == [False, True]
    # 只有一個裝置時可以省略名稱，也可以填寫
    for name in ("", "板"):
        one = {"AI0": Choice("AI0", device=name), "PWM0": Choice("PWM0", PWM, device=name)}
        assert problems(one, board) == problems(one, [board]) == ""
        assert set(Connection(board, found, one).outputs.channels) == {"PWM0"}


def test_the_same_pin_on_two_devices_is_not_shared():
    found = needs(plan_of(("pwm_output", "P"), ("pwm_output", "Q")))
    a, b = Board("甲"), Board("乙")
    choices = {"P": Choice("PWM0", PWM, device="甲"), "Q": Choice("PWM0", PWM, device="乙")}
    assert check(found, (a, b), choices, 0.5) == ()
    same = {**choices, "Q": Choice("PWM0", PWM, device="甲")}
    assert any("裝置「甲」的同一支腳位" in str(x) for x in check(found, (a, b), same, 0.5))


def test_the_guide_example_runs(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("### 同時使用多個裝置\n")[1].split("\n### ")[0]
    code = re.search(r"```python\n(.*?)```", section, re.S)[1]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == re.search(r"```text\n(.*?)```", section, re.S)[1]
