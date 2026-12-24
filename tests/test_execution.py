"""執行控制：狀態轉換、執行緒結束與倍速。倍速的計算以假時鐘檢查，不受電腦快慢影響。"""

import sys
import threading
import time
from itertools import pairwise

import numpy as np
import pytest

from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, PortSpec, SampleTime
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import MAX_LAG, Execution, Pacer, RunState
from labcontrol.engine.simulation import DivergenceError, Simulation, SimulationError

LONG = 20.0  # 等待的上限；正常時遠比這個短，只用來避免測試卡住


class Probe(Block):
    """輸出時刻，並讓測試介入計算。"""

    spec = BlockSpec(
        "test.probe",
        "探針",
        "測試",
        "測試用",
        (),
        (PortSpec("y", "輸出"),),
        (),
        SampleTime.discrete("0.1"),
    )
    hook = staticmethod(lambda t: None)
    closing = staticmethod(lambda: None)
    log: list = []

    def initialize(self, context):
        self.log.append("開始")
        return BlockState()

    def outputs(self, t, u, xc, xd):
        self.hook(t)
        self.log.append(t)
        return (t,)

    def terminate(self):
        self.log.append("結束")
        self.closing()


@pytest.fixture
def probe(monkeypatch):
    """每個測試各自的紀錄與介入函數。"""
    monkeypatch.setattr(Probe, "log", [])
    monkeypatch.setattr(Probe, "hook", staticmethod(lambda t: None))
    monkeypatch.setattr(Probe, "closing", staticmethod(lambda: None))
    return Probe


def probe_simulation():
    registry = BlockRegistry()
    registry.register([Probe], "測試")
    model = Model(registry)
    model.add("test.probe", "探針")
    return Simulation(compile_model(model), "0.1")


@pytest.fixture
def execution(probe):
    """不限速、執行到 1 秒。結束時確認沒有留下執行緒。"""
    runs = Execution(probe_simulation(), 1, speed=None)
    yield runs
    assert runs.stop(LONG)
    assert not simulation_threads()


def simulation_threads():
    return [t for t in threading.enumerate() if t.name == "LabControl 模擬"]


def settle(execution):
    assert execution.wait(LONG)
    return execution.status


def blocking(probe, monkeypatch, at):
    """讓計算停在時刻 ``at``，直到放行。回傳「已到達」與「放行」。"""
    reached, release = threading.Event(), threading.Event()

    def hook(t):
        if t == at:
            reached.set()
            assert release.wait(LONG)

    monkeypatch.setattr(probe, "hook", staticmethod(hook))
    return reached, release


# --- 狀態轉換 ---


def test_runs_to_the_end_in_another_thread(execution, probe, monkeypatch):
    threads = set()
    monkeypatch.setattr(
        probe, "hook", staticmethod(lambda t: threads.add(threading.current_thread()))
    )
    before = execution.status
    assert (before.state, before.time, before.error) == (RunState.IDLE, 0.0, None)
    execution.start()
    status = settle(execution)
    assert (status.state, status.time, status.error) == (RunState.FINISHED, 1.0, None)
    assert (status.actual_speed, status.behind) == (None, False)
    assert threads and threading.main_thread() not in threads
    assert probe.log == ["開始", *(k / 10 for k in range(11)), "結束"]
    assert not execution.simulation.running


def test_stop_time_zero_only_computes_the_start(probe):
    with Execution(probe_simulation(), 0) as execution:
        execution.start()
        assert settle(execution).state is RunState.FINISHED
    assert probe.log == ["開始", 0.0, "結束"]


def test_stop_time_can_be_changed_while_running(execution, probe):
    execution.set_stop_time(None)
    execution.start(paused=True)
    for _ in range(13):
        execution.step()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.PAUSED, 1.3)  # 原本在 1 秒結束
    execution.set_stop_time("1.5")
    execution.resume()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.FINISHED, 1.5)
    execution.start()  # 改變後的結束時間保留到下次執行
    assert settle(execution).time == 1.5
    assert probe.log[-2:] == [1.5, "結束"]


def test_passing_the_new_stop_time_finishes_without_another_step(execution, probe):
    execution.set_stop_time(None)
    execution.start(paused=True)
    for _ in range(13):
        execution.step()
    settle(execution)
    execution.set_stop_time(1)
    assert execution.stop(LONG)  # 執行緒已經因到達結束時間而離開，或正要離開
    status = execution.status
    assert (status.state, status.time, status.error) == (RunState.FINISHED, 1.3, None)
    assert probe.log[-2:] == [1.3, "結束"]


def test_bad_new_stop_time_keeps_the_old_one(execution):
    with pytest.raises(SimulationError, match="整數倍"):
        execution.set_stop_time("0.25")
    execution.start()
    assert settle(execution).time == 1.0


def test_start_paused_and_single_steps(execution, probe):
    execution.start(paused=True)
    status = settle(execution)
    assert (status.state, status.time) == (RunState.PAUSED, 0.0)
    assert execution.simulation.signals == (0.0,)
    for k in (1, 2, 3):
        execution.step()
        status = settle(execution)
        assert (status.state, status.time) == (RunState.PAUSED, k / 10)
        assert execution.simulation.signals == (k / 10,)
    # 連續要求的單步不會遺漏。
    for _ in range(4):
        execution.step()
    assert settle(execution).time == 0.7
    execution.resume()
    assert settle(execution).state is RunState.FINISHED
    assert probe.log == ["開始", *(k / 10 for k in range(11)), "結束"]


def test_extra_steps_at_the_end_do_not_restart(execution, probe):
    execution.start(paused=True)
    for _ in range(15):
        execution.step()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.FINISHED, 1.0)
    execution.step()
    execution.pause()
    execution.resume()
    assert execution.status == status
    assert probe.log.count("開始") == 1


def test_steps_ignore_speed(probe):
    # 每一步相當於實際 1000 秒，若受倍速限制就等不到。
    with Execution(probe_simulation(), 1, speed=1e-4) as execution:
        execution.start(paused=True)
        settle(execution)
        execution.step()
        assert settle(execution).time == 0.1


def test_pause_takes_effect_after_the_current_step(execution, probe, monkeypatch):
    reached, release = blocking(probe, monkeypatch, 0.3)
    execution.start()
    assert reached.wait(LONG)
    execution.pause()
    # 這一步還在計算，不能宣稱已暫停。
    assert execution.status.state is RunState.RUNNING
    assert not execution.wait(0.02)
    release.set()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.PAUSED, 0.3)
    execution.pause()  # 重複暫停沒有影響
    assert settle(execution) == status
    execution.resume()
    execution.resume()
    assert settle(execution).state is RunState.FINISHED


def test_resume_drops_pending_steps_and_cancels_a_pending_pause(execution, probe, monkeypatch):
    reached, release = blocking(probe, monkeypatch, 0.1)
    execution.start()
    assert reached.wait(LONG)
    execution.pause()
    execution.step()
    execution.resume()
    execution.pause()
    release.set()
    assert settle(execution).time == 0.1  # 沒有留下先前的單步
    execution.resume()
    assert settle(execution).state is RunState.FINISHED


def test_commands_that_need_another_state(execution, probe, monkeypatch):
    execution.pause()
    execution.resume()
    execution.step()
    assert execution.stop()
    assert execution.wait(0)
    assert execution.status.state is RunState.IDLE
    reached, release = blocking(probe, monkeypatch, 0.2)
    execution.start()
    assert reached.wait(LONG)
    with pytest.raises(SimulationError, match="已經在執行"):
        execution.start()
    with pytest.raises(SimulationError, match="先暫停"):
        execution.step()
    execution.pause()
    release.set()
    settle(execution)
    with pytest.raises(SimulationError, match="已經在執行"):
        execution.start()


@pytest.mark.parametrize("paused", [False, True])
def test_stop_releases_blocks_and_ends_the_thread(probe, paused):
    execution = Execution(probe_simulation(), speed=None)  # 沒有結束時間
    execution.start(paused=paused)
    if paused:
        settle(execution)
    else:
        while execution.status.time < 5:
            time.sleep(0.001)
    assert execution.status.state.active
    assert execution.stop(LONG)
    assert not simulation_threads()
    status = execution.status
    assert status.state is RunState.STOPPED
    assert probe.log[-2:] == [status.time, "結束"]
    assert execution.stop()  # 重複停止沒有影響
    assert execution.status == status


def test_stop_interrupts_a_long_wait(probe):
    execution = Execution(probe_simulation(), speed=1e-300)
    execution.start()
    assert not execution.wait(0.1)  # 等待的時間超過作業系統的上限，不可因此發生錯誤
    assert execution.stop(LONG)
    assert (execution.status.state, execution.status.time) == (RunState.STOPPED, 0.0)


def test_stop_reports_when_a_step_does_not_return(execution, probe, monkeypatch):
    reached, release = blocking(probe, monkeypatch, 0.4)
    execution.start()
    assert reached.wait(LONG)
    assert not execution.stop(0.02)
    assert execution.status.state is RunState.RUNNING
    release.set()
    assert execution.stop(LONG)  # 先前的要求仍然有效
    assert (execution.status.state, execution.status.time) == (RunState.STOPPED, 0.4)


def test_context_manager_stops(probe):
    with Execution(probe_simulation(), speed=1e-6) as execution:
        execution.start()
    assert execution.status.state is RunState.STOPPED
    assert not simulation_threads()


def test_restart_clears_the_previous_run(execution, probe, monkeypatch):
    def fail(t):
        if t == 0.5:
            raise ValueError("測試")

    monkeypatch.setattr(probe, "hook", staticmethod(fail))
    execution.start()
    assert settle(execution).state is RunState.FAILED
    monkeypatch.setattr(probe, "hook", staticmethod(lambda t: None))
    probe.log.clear()
    execution.start(paused=True)
    status = settle(execution)
    assert (status.state, status.time, status.error) == (RunState.PAUSED, 0.0, None)
    execution.step()
    settle(execution)
    assert execution.stop(LONG)
    execution.start()  # 前一次的暫停與停止都不影響這次
    assert settle(execution).state is RunState.FINISHED
    assert probe.log[-13:] == ["開始", *(k / 10 for k in range(11)), "結束"]


# --- 例外 ---


@pytest.mark.parametrize("at", [0.0, 0.5])
@pytest.mark.parametrize("kind", [ValueError, SystemExit])
def test_block_errors_end_the_thread(execution, probe, monkeypatch, at, kind):
    def fail(t):
        if t == at:
            raise kind("測試")

    monkeypatch.setattr(probe, "hook", staticmethod(fail))
    execution.start()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.FAILED, at)
    assert type(status.error) is kind
    assert status.error.__notes__ == ["發生在模組「探針」"]
    assert probe.log[-1] == "結束"
    assert execution.stop(LONG)
    assert execution.status.state is RunState.FAILED  # 停止不會蓋掉錯誤
    assert not simulation_threads()


def test_error_while_releasing_is_reported(execution, probe, monkeypatch):
    def fail():
        raise OSError("無法釋放")

    monkeypatch.setattr(probe, "closing", staticmethod(fail))
    execution.start()
    status = settle(execution)
    assert (status.state, status.time) == (RunState.FAILED, 1.0)
    assert isinstance(status.error, OSError)


def oscillator(step="0.01", solver="rk4", gain=-1.0):
    """x'' = gain·x，x(0) = 1、x'(0) = 0。"""
    model = Model(load_library())
    v = model.add("labcontrol.continuous.integrator", "速度")
    x = model.add("labcontrol.continuous.integrator", "位置", {"initial_value": 1.0})
    k = model.add("labcontrol.math.gain", "增益", {"gain": gain})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((x, "y"), (k, "u"))
    model.connect((k, "y"), (v, "u"))
    model.connect((v, "y"), (x, "u"))
    model.connect((x, "y"), (scope, "u1"))
    return Simulation(compile_model(model), step, solver)


def test_divergence_keeps_the_record():
    with Execution(oscillator("1", gain=1e4), speed=None) as execution:
        execution.start()
        status = settle(execution)
        assert isinstance(status.error, DivergenceError)
        record = execution.simulation.result["示波器"]
        assert record.time[-1] == status.time > 0


# --- 結果與解析解 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_result_does_not_depend_on_control(solver):
    direct = oscillator(solver=solver)
    with direct:
        direct.run(5)
    expected = direct.result["示波器"]
    # x = cos t；RK4 步長 0.01 的整段誤差約 5·h⁴/120，rk45 由每步 1e-6 的容許誤差累積。
    assert np.abs(expected.values - np.cos(expected.time)).max() < {"rk4": 1e-9, "rk45": 1e-5}[solver]

    with Execution(oscillator(solver=solver), 5, speed=None) as execution:
        execution.start(paused=True)
        settle(execution)
        for _ in range(7):
            execution.step()
        settle(execution)
        for speed in (50, 1000, None):
            execution.resume()
            execution.set_speed(speed)
            time.sleep(0.01)
            execution.pause()
            settle(execution)
        execution.resume()
        assert settle(execution).state is RunState.FINISHED
        record = execution.simulation.result["示波器"]
    np.testing.assert_array_equal(record.time, expected.time)
    np.testing.assert_array_equal(record.values, expected.values)


def test_single_step_stops_on_both_sides_of_an_event():
    """變步長遇到零交越時，單步先停在該時刻，再走完這一步。"""
    model = Model(load_library())
    clock = model.add("labcontrol.sources.clock", "時鐘")
    limit = model.add("labcontrol.nonlinear.saturation", "飽和", {"upper": 0.25, "lower": -1.0})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((clock, "y"), (limit, "u"))
    model.connect((limit, "y"), (scope, "u1"))
    simulation = Simulation(compile_model(model), "0.1", "rk45")
    with Execution(simulation, "0.4") as execution:
        execution.start(paused=True)
        seen = [(settle(execution).time, simulation.step_count, simulation.next_time)]
        while execution.status.state.active:
            execution.step()
            seen.append((settle(execution).time, simulation.step_count, simulation.next_time))
    assert [s[0] for s in seen] == pytest.approx([0, 0.1, 0.2, 0.25, 0.3, 0.4], abs=1e-12)
    assert [s[1] for s in seen] == [0, 1, 2, 2, 3, 4]
    assert [s[2] for s in seen] == [0.1, 0.2, 0.3, 0.3, 0.4, 0.5]


# --- 倍速（假時鐘） ---


def simulate_pacing(pacer, step, cost, steps, start=100.0, first=0):
    """每步花 ``cost(k)`` 秒計算，並照指示等待。回傳每步開始計算的實際時刻與是否落後。"""
    now, starts, behind = start, [], []
    for k in range(first, first + steps):
        now += max(pacer.delay(now, k * step, (k + 1) * step), 0.0)
        assert pacer.delay(now, k * step, (k + 1) * step) <= 1e-9
        starts.append(now)
        behind.append(pacer.behind(now))
        now += cost(k)
    pacer.delay(now, (first + steps) * step, (first + steps + 1) * step)
    return np.array(starts), behind


@pytest.mark.parametrize("speed", [0.25, 1.0, 8.0])
def test_pacer_follows_the_requested_speed(speed):
    pacer = Pacer(speed)
    starts, behind = simulate_pacing(pacer, 0.01, lambda k: 1e-4, 5000)
    # 第 k 步在時刻 (k+1)·h 到達時才計算；計算時間不會累積成誤差。
    np.testing.assert_allclose(starts, 100 + np.arange(1, 5001) * 0.01 / speed, atol=1e-9)
    assert not any(behind)
    assert pacer.actual_speed == pytest.approx(speed, rel=0.01)


def test_pacer_without_limit_measures_speed():
    pacer = Pacer(None)
    assert pacer.actual_speed is None
    starts, behind = simulate_pacing(pacer, 0.01, lambda k: 0.002, 2000)
    np.testing.assert_allclose(np.diff(starts), 0.002)
    assert pacer.actual_speed == pytest.approx(5)
    assert not any(behind)


def test_pacer_reports_the_actual_speed_when_it_cannot_keep_up():
    pacer = Pacer(1.0)
    starts, behind = simulate_pacing(pacer, 0.01, lambda k: 0.02, 400)
    np.testing.assert_allclose(np.diff(starts)[1:], 0.02)  # 完全不等待
    assert pacer.actual_speed == pytest.approx(0.5)
    # 每步落後 0.01 秒，累積到上限後持續回報，不會時有時無。
    first = behind.index(True)
    assert first == pytest.approx(MAX_LAG / 0.01, abs=2)
    assert all(behind[first:])
    # 計算變快後，最多只趕上落後的上限，不會補回全部的 2 秒。
    now = starts[-1] + 0.02
    later, recovered = simulate_pacing(pacer, 0.01, lambda k: 0.0, 400, now, 400)
    assert np.sum(np.diff(later) < 1e-6) == pytest.approx(MAX_LAG / 0.01, abs=2)
    np.testing.assert_allclose(np.diff(later)[-300:], 0.01)
    assert recovered[0] and not recovered[-1]
    assert pacer.actual_speed == pytest.approx(1, rel=0.01)


def test_pacer_catches_up_after_a_short_delay():
    pacer = Pacer(1.0)
    starts, behind = simulate_pacing(pacer, 0.01, lambda k: 0.2 if k == 50 else 0.0, 200)
    expected = 100 + np.arange(1, 201) * 0.01
    np.testing.assert_allclose(starts[100:], expected[100:], atol=1e-9)
    assert not any(behind)


def test_pacer_measures_steps_longer_than_the_window():
    pacer = Pacer(2.0)
    simulate_pacing(pacer, 10.0, lambda k: 0.1, 5)
    assert pacer.actual_speed == pytest.approx(2, rel=0.03)


def test_pacer_restart_ignores_the_paused_time():
    pacer = Pacer(1.0)
    simulate_pacing(pacer, 0.01, lambda k: 0.05, 100)
    assert pacer.behind(105.0)
    pacer.restart()
    assert pacer.actual_speed is None
    starts, behind = simulate_pacing(pacer, 0.01, lambda k: 0.0, 100, 500.0, 100)
    np.testing.assert_allclose(starts, 500 + np.arange(1, 101) * 0.01, atol=1e-9)
    assert not any(behind)


# --- 倍速（真實時鐘；只檢查不受電腦忙碌影響的一側） ---


def test_real_run_is_never_faster_than_requested(probe, monkeypatch):
    stamps = []
    monkeypatch.setattr(
        probe, "hook", staticmethod(lambda t: stamps.append((t, time.perf_counter())))
    )
    with Execution(probe_simulation(), 1, speed=5) as execution:
        execution.start()
        assert settle(execution).state is RunState.FINISHED
    origin = stamps[0][1]
    assert len(stamps) == 11
    assert all(wall - origin >= t / 5 - 1e-6 for t, wall in stamps)


def test_real_run_reports_when_behind(probe, monkeypatch):
    # 每步 0.1 秒、100 倍速，因此每步只有 1 ms，但計算至少要 20 ms。
    monkeypatch.setattr(probe, "hook", staticmethod(lambda t: time.sleep(0.02)))
    with Execution(probe_simulation(), speed=100) as execution:
        execution.start()
        deadline = time.monotonic() + LONG
        while not (status := execution.status).behind:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert status.speed == 100
        assert 0 < status.actual_speed <= 5.0 + 1e-6
        execution.pause()
        status = settle(execution)
        assert (status.actual_speed, status.behind) == (None, False)


def test_speed_change_interrupts_the_wait(probe):
    with Execution(probe_simulation(), 1, speed=1e-6) as execution:
        execution.start()
        while 0.0 not in probe.log:
            time.sleep(0.001)
        assert not execution.wait(0.02)
        execution.set_speed(None)
        status = settle(execution)
        assert (status.state, status.speed) == (RunState.FINISHED, None)


@pytest.mark.parametrize("change", ["繼續", "倍速"])
def test_earlier_time_does_not_count_after_a_change(probe, monkeypatch, change):
    """暫停的時間與改變倍速之前的時間都不算落後，否則會突然快轉。"""
    now = [0.0]
    monkeypatch.setattr("labcontrol.engine.execution.perf_counter", lambda: now[0])
    with Execution(probe_simulation(), speed=1e-6) as execution:
        execution.start()
        assert not execution.wait(0.05)
        if change == "繼續":
            execution.pause()
            settle(execution)
        now[0] = 1e9
        if change == "繼續":
            execution.resume()
        else:
            execution.set_speed(1.0)
        assert not execution.wait(0.25)
        assert execution.status.time == 0.0  # 時鐘沒有再前進，因此不會計算下一步


@pytest.mark.parametrize("speed", [0, -1, float("inf"), float("nan"), True, "1"])
def test_bad_speed(probe, speed):
    with pytest.raises(SimulationError, match="倍速不合規定"):
        Execution(probe_simulation(), 1, speed=speed)
    execution = Execution(probe_simulation(), 1, speed=2)
    with pytest.raises(SimulationError, match="倍速不合規定"):
        execution.set_speed(speed)
    assert execution.status.speed == 2.0


def test_bad_stop_time(probe):
    with pytest.raises(SimulationError, match="整數倍"):
        Execution(probe_simulation(), "0.25")


# --- 多個執行緒同時操作 ---


def test_random_commands_from_several_threads(probe):
    """隨機操作後狀態仍正確：時刻逐步前進，每次開始都有對應的結束，且不留下執行緒。"""
    execution = Execution(probe_simulation(), 3, speed=None)
    unexpected = []

    def operate(seed):
        rng = np.random.default_rng(seed)
        actions = [
            execution.start,
            lambda: execution.start(paused=True),
            execution.pause,
            execution.resume,
            execution.step,
            lambda: execution.set_speed([None, 50.0, 1e4][rng.integers(3)]),
            lambda: execution.set_stop_time([3, 2, 5][rng.integers(3)]),
            execution.stop,
            lambda: execution.status,
        ]
        for index in rng.integers(len(actions), size=400):
            try:
                actions[index]()
            except SimulationError:
                pass  # 目前的狀態不允許，屬於正常情形
            except BaseException as error:
                unexpected.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        threads = [threading.Thread(target=operate, args=(seed,)) for seed in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(LONG)
            assert not thread.is_alive()
    finally:
        sys.setswitchinterval(interval)
    assert not unexpected
    assert execution.stop(LONG)
    assert not simulation_threads()
    assert execution.status.state in (RunState.STOPPED, RunState.FINISHED)

    runs = " ".join(map(str, probe.log)).split("開始")[1:]
    assert len(runs) > 5
    for run in runs:
        *times, last = run.split()
        assert last == "結束"
        times = [float(t) for t in times]
        assert times[0] == 0
        assert all(b - a == pytest.approx(0.1) for a, b in pairwise(times))
