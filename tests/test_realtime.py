"""軟即時執行：依實際時間的週期、量測，以及暫停、停止與例外時的安全值。

時間大多使用假時鐘，因此結果固定；只有最後幾項使用真實時鐘，且只檢查不受電腦忙碌影響的一側。
"""

import importlib.util
import math
import random
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.spec import BlockSpec, PortSpec, SampleTime
from labcontrol.engine.breakpoints import Breakpoint, Condition, Trigger
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.pacing import CycleStats, CycleTimer
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import DeviceLostError, DeviceTimeoutError
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

LONG = 20.0  # 只用來避免測試卡住
H = 1 / 64  # 二進位可以精確表示，假時鐘的計算沒有誤差；小於改用 sleep 的門檻
STEP = "0.015625"
SAFE = 0.5


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds


class Hook(Block):
    """直接通過，並讓測試介入計算與釋放。"""

    spec = BlockSpec(
        "test.hook",
        "介入",
        "測試",
        "測試用",
        (PortSpec("u", "輸入"),),
        (PortSpec("y", "輸出"),),
        (),
        SampleTime.discrete(STEP),
    )
    hook = staticmethod(lambda t: None)
    closing = staticmethod(lambda: None)

    def initialize(self, context):
        return BlockState()

    def outputs(self, t, u, xc, xd):
        self.hook(t)
        return (u[0],)

    def terminate(self):
        self.closing()


class Recorded(SimulatedDevice):
    """記下每次成功讀寫的時刻與內容。"""

    def __init__(self, clock, **options):
        super().__init__(clock=clock, sleep=clock.sleep, **options)
        self.clock, self.log = clock, []

    def _read(self, channels):
        reading = super()._read(channels)
        self.log.append(("讀", self.clock(), dict(reading.values)))
        return reading

    def _write(self, values):
        super()._write(values)
        self.log.append(("寫", self.clock(), dict(values)))

    def sent(self):
        return [values["AO0"] for kind, _, values in self.log if kind == "寫"]


class Manual(SafeOutputs):
    """不啟動背景執行緒，因此只使用假時鐘。"""

    def _start_watching(self):
        return None


class Rig:
    """斜坡 1 + t → 介入模組 → AO0；安全值 0.5 不會和命令混淆。"""

    def __init__(self, monkeypatch, *, stop=None, latency=0.0, solver="rk4"):
        self.monkeypatch = monkeypatch
        self.clock = FakeClock()
        self.device = Recorded(self.clock, timeout=0.25, latency=latency)
        self.outputs = Manual(
            self.device, {"AO0": OutputLimit(SAFE, rate=math.inf)}, clock=self.clock
        )
        self.readings = []
        library = load_library()
        library.register([Hook], "測試")
        model = Model(library)
        ramp = model.add("labcontrol.sources.ramp", "斜坡", {"initial_value": 1.0})
        self.hook = model.add("test.hook", "介入")
        model.connect((ramp, "y"), (self.hook, "u"))
        plan = compile_model(model)
        self.index = next(i for i, s in enumerate(plan.signals) if s.ref.block_id == self.hook)
        self.realtime = RealTime(
            self.outputs,
            {"AO0": self.index},
            on_reading=self.readings.append,
            clock=self.clock,
            sleep=self.clock.sleep,
        )
        self.execution = Execution(Simulation(plan, STEP, solver), stop, realtime=self.realtime)

    def on(self, function):
        self.monkeypatch.setattr(Hook, "hook", staticmethod(function))

    def begin(self, **options):
        self.outputs.connect("AI0")
        self.outputs.enable()
        self.device.log.clear()
        self.execution.start(**options)
        return self

    def settle(self):
        assert self.execution.wait(LONG)
        return self.execution.status

    def is_safe(self):
        return (
            self.device.output("AO0") == SAFE
            and self.outputs.safe_confirmed
            and self.outputs.state is OutputState.DISABLED
        )

    def close(self):
        assert self.execution.stop(LONG)
        try:
            self.outputs.close()
        except UnsafeStateError:
            pass


@pytest.fixture
def rig(monkeypatch):
    made = []

    def make(**options):
        made.append(Rig(monkeypatch, **options))
        return made[-1]

    yield make
    for item in made:
        item.close()


# --- 週期的計算，和另外寫的參考方法比對 ---


def reference(h, work, late):
    """以有理數直接列舉：每次開始後，下一次是至少相隔半個週期的第一個格點。"""
    starts, ends, ticks = [], [], []
    planned, now = 0, Fraction(0)
    for cost, delay in zip(work, late, strict=True):
        now = max(now, planned * h) + delay
        tick = planned
        while (tick + 1) * h <= now:  # 已經過去的格點
            tick += 1
        starts.append(now)
        ticks.append(tick)
        planned = tick + 1
        while planned * h - now < h / 2:
            planned += 1
        now += cost
        ends.append(now)
    return starts, ends, ticks, planned


@pytest.mark.parametrize("seed", range(30))
def test_schedule_and_statistics_match_the_reference(seed):
    pick = random.Random(seed)
    h = Fraction(1, 64)
    unit = h / 32
    longest = pick.choice([8, 31, 40, 160])  # 由來得及到每次都來不及
    work = [unit * pick.randint(0, longest) for _ in range(300)]
    late = [unit * pick.choice([0, 0, 0, 1, 20, 100]) for _ in range(300)]
    late[0] = Fraction(0)
    starts, ends, ticks, planned = reference(h, work, late)

    timer, now, actual = CycleTimer(float(h)), 0.0, []
    for k, (cost, delay) in enumerate(zip(work, late, strict=True)):
        now += max(timer.delay(now, (k - 1) * float(h), k * float(h)), 0.0) + float(delay)
        actual.append(now)
        timer.begin(now)
        now += float(cost)
        timer.end(now)
    assert actual == [float(s) for s in starts]
    gaps = np.diff(actual)
    assert gaps.min() >= float(h) / 2
    stats = timer.stats
    assert stats.cycles == 300
    assert stats.cycles + stats.skipped == planned
    assert stats.overruns == sum(e > (n + 1) * h for e, n in zip(ends, ticks, strict=True))
    assert (stats.min_period, stats.max_period) == (gaps.min(), gaps.max())
    assert stats.mean_period == pytest.approx(gaps.mean(), rel=1e-12)
    assert stats.jitter == pytest.approx(gaps.std(), rel=1e-9)
    assert stats.mean_work == pytest.approx(float(sum(work)) / 300, rel=1e-12)
    assert stats.max_work == float(max(work))
    assert stats.lag == stats.skipped * float(h)


def test_statistics_before_there_is_enough_data():
    timer = CycleTimer(0.01)
    assert timer.stats == CycleStats(0.01)
    timer.begin(5.0)
    assert timer.stats == CycleStats(0.01, cycles=1)
    timer.end(5.002)
    assert timer.stats.mean_period is None
    assert timer.stats.max_work == pytest.approx(0.002)


def test_restart_does_not_count_the_pause_and_keeps_the_spacing():
    timer = CycleTimer(H)
    timer.begin(0.0)
    timer.end(0.0)
    timer.restart()
    # 很快就繼續：仍相隔一個週期。暫停很久：立即開始，不算落後。
    assert timer.delay(H / 4, 0.0, H) == H * 3 / 4
    assert timer.delay(50.0, 0.0, H) <= 0
    timer.begin(50.0)
    timer.end(50.0)
    stats = timer.stats
    assert (stats.cycles, stats.skipped, stats.overruns, stats.mean_period) == (2, 0, 0, None)
    assert timer.delay(50.0, 0.0, H) == H
    assert not timer.behind(50.0)


def test_restart_during_a_cycle_is_not_an_overrun():
    timer = CycleTimer(H)
    timer.begin(0.0)
    timer.restart()
    timer.end(H / 2)
    assert timer.stats.overruns == 0


# --- 每個週期的動作 ---


def test_reads_then_computes_then_writes_on_every_period(rig):
    r = rig(stop=20 * H, latency=H / 8)
    r.device.set_input("AI0", lambda t: 2.0)
    computed = []
    r.on(lambda t: (computed.append((t, r.clock())), r.clock.sleep(H / 4)))
    r.begin()
    begin = r.clock.now
    status = r.settle()
    assert status.state is RunState.FINISHED
    assert len(r.readings) == 21 and all(x.values == {"AI0": 2.0} for x in r.readings)
    reads = [t for kind, t, _ in r.device.log if kind == "讀"]
    writes = [(t, v["AO0"]) for kind, t, v in r.device.log if kind == "寫"]
    grid = begin + np.arange(21) * H
    assert reads == list(grid + H / 8)
    assert computed == [(k * H, grid[k] + H / 8) for k in range(21)]
    assert writes[:-1] == [(grid[k] + H / 2, 1 + k * H) for k in range(21)]
    assert writes[-1][1] == SAFE  # 完成後
    assert r.is_safe()
    assert r.outputs.reason == "模擬已完成"
    timing = status.timing
    assert (timing.cycles, timing.overruns, timing.skipped) == (21, 0, 0)
    assert (timing.period, timing.mean_period, timing.jitter) == (H, H, 0)
    assert (timing.mean_work, timing.max_work) == (H / 2, H / 2)
    assert status.speed == 1


def test_late_cycles_are_skipped_not_caught_up(rig):
    r = rig(stop=40 * H)
    begun = []
    # 第 10 步花 5.25 個週期。
    r.on(lambda t: (begun.append(r.clock()), t == 10 * H and r.clock.sleep(5.25 * H)))
    r.begin()
    begin = r.clock.now
    timing = r.settle().timing
    ticks = (np.array(begun) - begin) / H
    # 第 15 個格點晚了 0.25 個週期開始，之後回到原本的格點；第 11 到 14 個略過。
    assert list(ticks) == [*range(11), 15.25, *range(16, 45)]
    assert (timing.cycles, timing.overruns, timing.skipped) == (41, 1, 4)
    assert timing.lag == 4 * H
    # 命令沒有遺漏也沒有重複：模擬時間落後，而不是跳過計算。
    assert r.device.sent() == [*(1 + k * H for k in range(41)), SAFE]


def test_behind_is_reported_for_a_second(rig):
    r = rig()
    seen = {}

    def hook(t):
        if t == 10 * H:
            r.clock.sleep(3 * H)
        status = r.execution.status
        seen[t] = (status.behind, status.actual_speed)
        if t == 200 * H:
            r.execution.pause()

    r.on(hook)
    r.begin()
    r.settle()
    assert not seen[10 * H][0]
    assert seen[11 * H][0] and seen[60 * H][0]
    assert not seen[90 * H][0]
    assert seen[200 * H][1] == pytest.approx(1)


def test_result_is_the_same_as_without_real_time():
    """PID 控制一階系統；即時執行只改變時刻，不改變計算結果。"""

    def simulation():
        model = Model(load_library())
        step = model.add("labcontrol.sources.step", "目標", {"step_time": 0.0})
        pid = model.add("labcontrol.control.pid", "控制器", {"kp": 3.0, "ki": 2.0})
        plant = model.add("labcontrol.continuous.transfer_function", "受控體")
        scope = model.add("labcontrol.output.scope", "示波器")
        model.connect((step, "y"), (pid, "setpoint"))
        model.connect((plant, "y"), (pid, "measurement"))
        model.connect((pid, "y"), (plant, "u"))
        model.connect((plant, "y"), (scope, "u1"))
        return Simulation(compile_model(model), "0.01")

    plain = simulation()
    with plain:
        plain.run(3)
    clock = FakeClock()
    timed = simulation()
    with Execution(timed, 3, realtime=RealTime(clock=clock, sleep=clock.sleep)) as execution:
        execution.start()
        assert execution.wait(LONG)
        assert execution.status.state is RunState.FINISHED
    one, other = plain.result.records[0], timed.result.records[0]
    np.testing.assert_array_equal(one.time, other.time)
    np.testing.assert_array_equal(one.series[0].values, other.series[0].values)
    # 一階系統加 PI：和封閉迴路轉移函數 (3s+2)/(s²+4s+2) 的解析解比對。
    root = math.sqrt(2)
    p1, p2 = -2 + root, -2 - root
    t = np.asarray(one.time)
    exact = 1 + sum((3 * p + 2) / (p * (p - q)) * np.exp(p * t) for p, q in ((p1, p2), (p2, p1)))
    np.testing.assert_allclose(np.ravel(one.series[0].values), exact, atol=1e-7)


# --- 停用輸出 ---


def test_pause_disables_and_resume_does_not_enable(rig):
    r = rig()
    r.on(lambda t: t in (10 * H, 20 * H, 40 * H) and r.execution.pause())
    r.begin()
    assert r.settle().state is RunState.PAUSED
    assert r.is_safe()
    assert r.outputs.reason == "模擬已暫停"
    # 要求暫停的那一步不再送出命令。
    assert r.device.sent() == [*(1 + k * H for k in range(10)), SAFE]
    r.device.log.clear()
    r.execution.resume()
    r.settle()
    assert r.execution.status.time == 20 * H
    assert set(r.device.sent()) == {SAFE}
    # 暫停中啟用，繼續後才送出命令。
    r.outputs.enable()
    r.device.log.clear()
    r.clock.now += 100  # 暫停很久不算超過命令的時限
    r.outputs.check()
    assert r.outputs.state is OutputState.ENABLED
    r.execution.resume()
    r.settle()
    assert r.device.sent() == [*(1 + k * H for k in range(21, 40)), SAFE]
    timing = r.execution.status.timing
    assert (timing.cycles, timing.skipped, timing.max_period) == (41, 0, H)


def test_single_steps_read_but_never_send(rig):
    r = rig()
    r.begin(paused=True)
    r.settle()
    assert r.is_safe()
    r.outputs.enable()
    r.device.log.clear()
    for k in range(1, 4):
        r.execution.step()
        assert r.settle().time == k * H
    assert [kind for kind, *_ in r.device.log] == ["讀"] * 3
    assert r.outputs.state is OutputState.ENABLED
    assert r.execution.status.timing.cycles == 0


def test_pause_followed_at_once_by_resume_still_disables(rig):
    r = rig(stop=30 * H)
    r.on(lambda t: t == 10 * H and (r.execution.pause(), r.execution.resume()))
    r.begin()
    assert r.settle().state is RunState.FINISHED
    assert r.device.sent() == [*(1 + k * H for k in range(10)), SAFE, SAFE]
    assert r.outputs.reason == "模擬已暫停"


def test_pausing_again_does_not_undo_an_explicit_enable(rig):
    r = rig()
    r.begin(paused=True)
    r.settle()
    r.outputs.enable()
    r.execution.pause()
    r.execution.step()  # 之後的要求已經處理完
    r.settle()
    assert r.outputs.state is OutputState.ENABLED


def test_pause_cancelled_by_a_stop_does_not_affect_the_next_run(rig):
    r = rig(stop=10 * H)

    def hook(t):
        if t == 5 * H:
            r.execution.pause()
            r.execution._stop = True  # 等同其他執行緒呼叫 stop，但不等待

    r.on(hook)
    r.begin()
    assert r.settle().state is RunState.STOPPED
    r.on(lambda t: None)
    r.outputs.enable()
    r.device.log.clear()
    r.execution.start()
    assert r.settle().state is RunState.FINISHED
    assert r.device.sent() == [1 + k * H for k in range(11)] + [SAFE]


def test_other_threads_are_not_blocked_while_waiting(rig):
    r = rig(stop=5 * H)
    answered = []

    def sleep(seconds):
        reader = threading.Thread(target=lambda: answered.append(r.execution.status.time))
        reader.start()
        reader.join(1)
        assert not reader.is_alive()
        r.clock.now += seconds

    r.realtime.sleep = sleep
    r.begin()
    status = r.settle()
    assert (status.state, status.error) == (RunState.FINISHED, None)
    assert answered == [k * H for k in range(5)]


def test_breakpoint_disables(rig):
    r = rig()
    condition = Condition(Trigger.AT_LEAST, 1 + 8 * H)
    r.execution.set_breakpoints({"a": Breakpoint(r.index, condition)})
    r.begin()
    status = r.settle()
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 8 * H, ("a",))
    assert r.is_safe()


def test_stop_disables_before_releasing_blocks(rig, monkeypatch):
    r = rig()
    seen = []
    monkeypatch.setattr(Hook, "closing", staticmethod(lambda: seen.append(r.is_safe())))
    stopped = threading.Event()

    def hook(t):
        if t == 10 * H:
            threading.Thread(target=lambda: (r.execution.stop(LONG), stopped.set())).start()
            while not r.execution._stop:
                time.sleep(0.001)

    r.on(hook)
    r.begin()
    assert stopped.wait(LONG)
    assert r.execution.status.state is RunState.STOPPED
    assert seen == [True]
    assert r.outputs.reason == "模擬已停止"
    assert r.device.sent() == [*(1 + k * H for k in range(10)), SAFE]


@pytest.mark.parametrize("kind", [ValueError, SystemExit])
@pytest.mark.parametrize("at", [0, 10])
def test_error_disables(rig, kind, at):
    r = rig()

    def hook(t):
        if t == at * H:
            raise kind("壞了")

    r.on(hook)
    r.begin()
    status = r.settle()
    assert status.state is RunState.FAILED and isinstance(status.error, kind)
    assert r.is_safe()
    assert r.outputs.reason == "模擬發生錯誤"
    # 重新執行也不會自動啟用；量測重新開始。
    r.on(lambda t: t == 5 * H and r.execution.pause())
    r.device.log.clear()
    r.execution.start()
    assert r.settle().timing.cycles == 6
    assert set(r.device.sent()) == {SAFE}


def test_error_in_the_reading_callback_disables(rig):
    r = rig()

    def broken(reading):
        raise KeyError("x")

    r.realtime._on_reading = broken
    r.begin()
    assert isinstance(r.settle().error, KeyError)
    assert r.is_safe()


@pytest.mark.parametrize("operation", [Operation.READ, Operation.WRITE])
def test_one_timeout_ends_the_run(rig, operation):
    r = rig()
    r.device.inject(FaultKind.TIMEOUT, operation, skip=12)
    r.begin()
    status = r.settle()
    assert isinstance(status.error, DeviceTimeoutError)
    assert r.is_safe()


def test_unplugged_device_reports_the_unknown_output(rig):
    r = rig()
    r.on(lambda t: t == 10 * H and r.device.unplug())
    r.begin()
    status = r.settle()
    assert isinstance(status.error, DeviceLostError)
    assert any("實際的輸出不明" in note for note in status.error.__notes__)
    assert not r.outputs.safe_confirmed


def test_unconfirmed_safe_value_is_an_error_when_pausing(rig):
    r = rig()
    r.on(
        lambda t: t == 10 * H
        and (r.device.inject(FaultKind.TIMEOUT, Operation.WRITE), r.execution.pause())
    )
    r.begin()
    status = r.settle()
    assert status.state is RunState.FAILED
    assert isinstance(status.error, UnsafeStateError)
    assert r.is_safe()  # 結束時再送一次就成功


def test_emergency_stop_keeps_the_simulation_running(rig):
    r = rig(stop=20 * H)
    r.on(lambda t: t == 10 * H and r.outputs.emergency_stop())
    r.begin()
    assert r.settle().state is RunState.FINISHED
    assert r.device.sent()[:10] == [1 + k * H for k in range(10)]
    assert set(r.device.sent()[10:]) == {SAFE}
    assert r.outputs.state is OutputState.STOPPED
    assert r.outputs.reason == "緊急停止"
    r.outputs.reset()


def test_closing_the_window_disables(qtbot_window):
    window, outputs, device = qtbot_window
    deadline = time.monotonic() + LONG
    while device.output("AO0") == SAFE:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    window.close()
    assert window._execution.status.state is RunState.STOPPED
    assert device.output("AO0") == SAFE
    assert outputs.state is OutputState.DISABLED and outputs.safe_confirmed


@pytest.fixture
def qtbot_window(request, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    qtbot = request.getfixturevalue("qtbot")
    from labcontrol.core.modelfile import SimulationSettings, save_model
    from labcontrol.gui import main_window

    model = Model(load_library())
    model.add("labcontrol.sources.constant", "常數", {"value": 2.0})
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="100000"))
    device = SimulatedDevice()
    with SafeOutputs(device, {"AO0": OutputLimit(SAFE, rate=math.inf)}) as outputs:
        outputs.connect()
        outputs.enable()

        # 介面還不能選擇裝置（M7a-8），因此由測試換成即時執行。
        def realtime(simulation, stop_time):
            return Execution(simulation, stop_time, realtime=RealTime(outputs, {"AO0": 0}))

        monkeypatch.setattr(main_window, "Execution", realtime)
        window = main_window.MainWindow()
        qtbot.addWidget(window)
        window.show()
        window.open_file(path)
        window.run_action.trigger()
        yield window, outputs, device
        window.close()


# --- 設定的檢查 ---


def simulation_with(kind, params=None, step="0.01", solver="rk4"):
    model = Model(load_library())
    model.add(f"labcontrol.sources.{kind}", "來源", params or {})
    return Simulation(compile_model(model), step, solver)


LIMITS = {"AO0": OutputLimit(0.0, rate=1.0), "DO0": OutputLimit(False)}


@pytest.mark.parametrize(
    ("commands", "options", "message"),
    [
        ({}, {"solver": "rk45"}, "變步長"),
        ({"AO0": 0}, {"step": "0.26"}, "命令的時限 0.5"),
        ({"AO1": 0}, {}, "「AO1」沒有設定限制"),
        ({"AO0": 1}, {}, "訊號不存在"),
        ({"AO0": -1}, {}, "訊號不存在"),
        ({"DO0": 0}, {}, "需要單一的布林"),
        ({"AO0": 0}, {"params": {"value": [1.0, 2.0]}}, "需要單一的數值"),
    ],
)
def test_bad_settings_are_found_before_starting(commands, options, message):
    outputs = SafeOutputs(SimulatedDevice(), LIMITS)
    with pytest.raises(SimulationError, match=message):
        Execution(simulation_with("constant", **options), realtime=RealTime(outputs, commands))


def test_longest_period_is_half_the_command_timeout():
    outputs = SafeOutputs(SimulatedDevice(), LIMITS)
    Execution(simulation_with("constant", step="0.25"), realtime=RealTime(outputs, {"AO0": 0}))
    # 沒有命令時不受限制。
    Execution(simulation_with("constant", step="1"), realtime=RealTime(outputs))


@pytest.mark.parametrize("options", [{"commands": {"AO0": 0}}, {"on_reading": print}])
def test_reading_and_writing_need_a_device(options):
    with pytest.raises(SimulationError, match="沒有指定裝置"):
        RealTime(**options)


@pytest.mark.parametrize("speed", [2.0, None])
def test_speed_is_fixed(speed):
    with pytest.raises(SimulationError, match="不能改變倍速"):
        Execution(simulation_with("constant"), speed=speed, realtime=RealTime())
    execution = Execution(simulation_with("constant"), realtime=RealTime())
    with pytest.raises(SimulationError, match="不能改變倍速"):
        execution.set_speed(speed)
    execution.set_speed(1.0)
    assert Execution(simulation_with("constant")).status.timing is None


def test_starting_without_a_connection_fails(rig):
    r = rig()
    r.execution.start()
    status = r.settle()
    assert status.state is RunState.FAILED
    assert "沒有連線" in str(status.error)


# --- 真實時鐘 ---


def test_real_clock_is_never_early():
    waits = []
    realtime = RealTime(sleep=lambda seconds: (waits.append(seconds), time.sleep(seconds)))
    with Execution(simulation_with("constant", step="0.03"), "0.6", realtime=realtime) as run:
        begin = time.perf_counter()
        run.start()
        assert run.wait(LONG)
        elapsed = time.perf_counter() - begin
        timing = run.status.timing
    assert elapsed >= 0.6 - 1e-6
    assert timing.cycles == 21
    assert timing.min_period >= 0.015 - 1e-6
    # 每次都不早於格點，因此由第一次到最後一次至少是 20 個週期加上略過的。
    assert timing.mean_period * 20 >= 0.6 - 1e-6
    # 週期較長時，只有最後一小段使用不能中斷的 sleep。
    assert waits and max(waits) <= 0.02


def test_stuck_step_is_made_safe_by_the_watchdog(monkeypatch):
    """計算卡住時模擬的執行緒無法送出安全值，由安全管理的背景執行緒負責。"""
    release, stuck = threading.Event(), threading.Event()

    def hook(t):
        if t == 3 * H:
            stuck.set()
            release.wait(LONG)

    monkeypatch.setattr(Hook, "hook", staticmethod(hook))
    library = load_library()
    library.register([Hook], "測試")
    model = Model(library)
    model.connect(
        (model.add("labcontrol.sources.constant", "常數", {"value": 2.0}), "y"),
        (model.add("test.hook", "介入"), "u"),
    )
    device = SimulatedDevice()
    limits = {"AO0": OutputLimit(SAFE, rate=math.inf)}
    with SafeOutputs(device, limits, command_timeout=0.2) as outputs:
        outputs.connect()
        outputs.enable()
        realtime = RealTime(outputs, {"AO0": 0})
        execution = Execution(Simulation(compile_model(model), STEP), realtime=realtime)
        execution.start()
        try:
            assert stuck.wait(LONG)
            assert not execution.stop(0.01)
            deadline = time.monotonic() + LONG
            while device.output("AO0") != SAFE:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert outputs.state is OutputState.DISABLED
            assert "沒有新的命令" in outputs.reason
        finally:
            release.set()
            assert execution.stop(LONG)


def test_measuring_tool_runs(capsys):
    path = Path(__file__).parents[1] / "tools" / "realtime_check.py"
    spec = importlib.util.spec_from_file_location("realtime_check", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main(["--period", "0.01", "--seconds", "0.1"]) == 0
    row = capsys.readouterr().out.splitlines()[-1].strip("| ").split(" | ")
    assert row[:2] == ["10", "11"] and len(row) == 10
