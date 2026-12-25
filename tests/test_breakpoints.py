"""斷點的條件與執行控制：停住的時刻和解析解、有理數列舉或 Python 的逐項判斷比對。"""

import math
import random
from fractions import Fraction

import numpy as np
import pytest
from test_execution import (  # noqa: F401  execution 與 probe 是 fixture
    LONG,
    blocking,
    execution,
    probe,
    probe_simulation,
    settle,
)

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import PortSpec
from labcontrol.engine.breakpoints import (
    Breakpoint,
    BreakpointError,
    Condition,
    Trigger,
    Watch,
    choices_for,
    triggers_for,
)
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.simulation import Simulation, SimulationError

NAN, INF = math.nan, math.inf
VOLT = PortSpec("y", "電壓", unit="V")
FLAG = PortSpec("y", "狀態", SignalKind.BOOLEAN)
MODE = PortSpec("y", "模式", SignalKind.ENUM, enum=EnumSpec("模式", {2: "手動", 5: "自動"}))
ABOVE, CHANGED = Trigger.ABOVE, Trigger.CHANGED


def hits(condition, values):
    """依序檢查後，觸發的是第幾個。"""
    watch = Watch(Breakpoint(0, condition))
    return [i for i, value in enumerate(values) if watch.hit(value)]


def at(index, trigger, value=None):
    return Breakpoint(index, Condition(trigger, value))


# --- 條件 ---

RULES = {
    Trigger.ABOVE: lambda x: x > 1,
    Trigger.AT_LEAST: lambda x: x >= 1,
    Trigger.BELOW: lambda x: x < 1,
    Trigger.AT_MOST: lambda x: x <= 1,
    Trigger.EQUAL: lambda x: x == 1,
    Trigger.NOT_EQUAL: lambda x: x != 1,
    Trigger.NOT_FINITE: lambda x: not math.isfinite(x),
}


@pytest.mark.parametrize("trigger", RULES, ids=lambda t: t.name)
@pytest.mark.parametrize("size", [0, 1, 3])
def test_triggers_only_when_the_condition_becomes_true(trigger, size):
    """和逐一元素判斷的結果比對；維度 0 是純量。"""
    source = random.Random(f"{trigger.name}{size}")
    pool = [0.0, 1.0, 1.0, 1.0, math.nextafter(1, 2), math.nextafter(1, 0), 2.0, NAN, INF, -INF]
    rows = [[source.choice(pool) for _ in range(max(size, 1))] for _ in range(400)]
    if size > 1:  # 大多數元素相同，才會有全部不成立的時候
        quiet = next(x for x in pool if not RULES[trigger](x))
        rows = [[x if source.random() < 0.3 else quiet for x in row] for row in rows]
    holds = [any(map(RULES[trigger], row)) for row in rows]
    expected = [i for i, now in enumerate(holds) if now and not (i and holds[i - 1])]
    values = [np.array(row) if size else np.float64(row[0]) for row in rows]
    condition = Condition(trigger, 1.0 if trigger.needs_value else None)
    assert hits(condition, values) == expected
    assert len(expected) > 20


def test_changed_compares_with_the_previous_check():
    values = [1.0, 1.0, 2.0, 3.0, 3.0, NAN, NAN, 3.0, INF, INF]
    assert hits(Condition(CHANGED), map(np.float64, values)) == [2, 3, 5, 7, 8]
    assert hits(Condition(CHANGED), map(np.bool_, [False, False, True, True, False])) == [2, 4]
    rows = [[1.0, NAN], [1.0, NAN], [1.0, 2.0], [0.0, 2.0]]
    assert hits(Condition(CHANGED), map(np.array, rows)) == [2, 3]


def test_changed_is_not_fooled_by_a_reused_array():
    array = np.zeros(2)
    watch = Watch(at(0, CHANGED))
    assert not watch.hit(array)
    array[1] = 1.0
    assert watch.hit(array)


def test_boolean_and_enum_values():
    flags = [np.bool_(x) for x in (False, True, True, False, True)]
    assert hits(Condition(Trigger.EQUAL, 1), flags) == [1, 4]
    assert hits(Condition(Trigger.EQUAL, 0), flags) == [0, 3]
    modes = [np.int64(x) for x in (2, 5, 5, 2)]
    assert hits(Condition(Trigger.EQUAL, 5), modes) == [1]
    assert hits(Condition(Trigger.NOT_EQUAL, 5), modes) == [0, 3]


def test_what_each_kind_of_signal_offers():
    assert triggers_for(VOLT) == tuple(Trigger)
    assert triggers_for(FLAG) == (Trigger.EQUAL, CHANGED)
    assert triggers_for(MODE) == (Trigger.EQUAL, Trigger.NOT_EQUAL, CHANGED)
    assert choices_for(VOLT) == {}
    assert choices_for(FLAG) == {1: "真", 0: "假"}
    assert choices_for(MODE) == {2: "手動", 5: "自動"}


@pytest.mark.parametrize(
    ("port", "trigger", "value", "text"),
    [
        (VOLT, ABOVE, 3.0, "大於 3 V"),
        (VOLT, ABOVE, 0.1 + 0.2, "大於 0.30000000000000004 V"),
        (PortSpec("y", "比值", unit="1"), Trigger.AT_MOST, -2, "小於或等於 -2"),
        (PortSpec("y", "輸出"), CHANGED, None, "改變"),
        (FLAG, Trigger.EQUAL, 1, "等於 真"),
        (FLAG, Trigger.EQUAL, 0, "等於 假"),
        (MODE, Trigger.NOT_EQUAL, 5, "不等於 自動"),
    ],
)
def test_description(port, trigger, value, text):
    condition = Condition(trigger, value)
    condition.check(port)
    assert condition.describe(port) == text


@pytest.mark.parametrize(
    ("port", "trigger", "value", "reason"),
    [
        (VOLT, ABOVE, None, "不是有限的數值"),
        (VOLT, ABOVE, NAN, "不是有限的數值"),
        (VOLT, ABOVE, INF, "不是有限的數值"),
        (VOLT, ABOVE, True, "不是有限的數值"),
        (VOLT, ABOVE, "3", "不是有限的數值"),
        (VOLT, CHANGED, 3.0, "不需要比較的值"),
        (FLAG, ABOVE, 0.0, "布林訊號不能使用「大於」"),
        (FLAG, Trigger.EQUAL, 2, "沒有值 2"),
        (MODE, Trigger.EQUAL, 3, "沒有值 3"),
        (MODE, Trigger.NOT_FINITE, None, "列舉訊號不能使用"),
    ],
)
def test_conditions_that_do_not_fit(port, trigger, value, reason):
    with pytest.raises(BreakpointError, match=reason) as caught:
        Condition(trigger, value).check(port)
    assert caught.value.fix


# --- 執行：輸出等於時刻、每 0.1 秒一步的測試模組 ---


def test_pauses_at_the_first_step_after_the_threshold(execution, probe):  # noqa: F811
    execution.set_breakpoints({"甲": at(0, ABOVE, 0.35)})
    execution.start()
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 0.4, ("甲",))
    assert execution.latest == (0.4, (0.4,))
    assert probe.log[-1] == 0.4  # 沒有多算
    execution.resume()  # 仍然成立，不會再停
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.FINISHED, 1.0, ())


def test_a_condition_true_at_the_start_pauses_at_time_zero(execution):  # noqa: F811
    execution.set_breakpoints({1: at(0, Trigger.AT_LEAST, 0)})
    execution.start()
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 0.0, (1,))
    execution.resume()
    assert settle(execution).state is RunState.FINISHED


def test_changed_pauses_at_every_step(execution):  # noqa: F811
    execution.set_breakpoints({1: at(0, CHANGED)})
    execution.start()
    for count in range(1, 10):
        assert settle(execution).time == count / 10
        execution.resume()
    status = settle(execution)  # 結束的時刻也會檢查，但狀態是完成
    assert (status.state, status.time, status.hits) == (RunState.FINISHED, 1.0, (1,))


def test_hit_drops_the_remaining_steps(execution, probe, monkeypatch):  # noqa: F811
    reached, release = blocking(probe, monkeypatch, 0.1)
    execution.set_breakpoints({1: at(0, ABOVE, 0.25)})
    execution.start(paused=True)
    assert settle(execution).hits == ()
    for _ in range(6):
        execution.step()
    assert reached.wait(LONG)
    release.set()
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 0.3, (1,))
    execution.step()
    status = settle(execution)
    assert (status.time, status.hits) == (0.4, ())  # 時間前進後不再算是觸發


def test_several_breakpoints_are_reported_together_and_remember_their_own_state(execution):  # noqa: F811
    execution.set_breakpoints(
        {
            "a": at(0, ABOVE, 0.15),
            "b": at(0, ABOVE, 0.55),
            "c": at(0, Trigger.AT_LEAST, 0.2),
            "d": at(0, ABOVE, 5),
        }
    )
    execution.start()
    seen = []
    while (status := settle(execution)).state is RunState.PAUSED:
        seen.append((status.time, status.hits))
        execution.resume()
    assert seen == [(0.2, ("a", "c")), (0.6, ("b",))]


def test_replacing_breakpoints_while_paused(execution):  # noqa: F811
    execution.set_breakpoints({"a": at(0, ABOVE, 0.15), "b": at(0, ABOVE, 0.15)})
    execution.start()
    assert settle(execution).hits == ("a", "b")
    # 內容相同的不重新判斷；改變條件或移除的，不再算是在這個時刻觸發。
    execution.set_breakpoints({"a": at(0, ABOVE, 0.15), "b": at(0, ABOVE, 0.45)})
    assert execution.status.hits == ("a",)
    execution.resume()
    status = settle(execution)
    assert (status.time, status.hits) == (0.5, ("b",))
    execution.set_breakpoints({})
    assert execution.status.hits == ()
    execution.set_breakpoints({"c": at(0, ABOVE, 0.0)})  # 早已成立的新斷點，下一次檢查時觸發
    execution.resume()
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 0.6, ("c",))


def test_breakpoint_set_while_running(probe, monkeypatch):  # noqa: F811
    reached, release = blocking(probe, monkeypatch, 0.5)
    with Execution(probe_simulation(), speed=None) as runs:
        runs.start()
        assert reached.wait(LONG)
        runs.set_breakpoints({1: at(0, ABOVE, 0.75)})
        release.set()
        status = settle(runs)
        assert (status.state, status.time) == (RunState.PAUSED, 0.8)


def test_restarting_checks_again(execution):  # noqa: F811
    execution.set_breakpoints({1: at(0, ABOVE, 0.35)})
    for _ in range(2):
        execution.start()
        assert settle(execution).time == 0.4
        assert execution.stop(LONG)
        assert execution.status.hits == (1,)  # 停止後時刻不變
    execution.set_breakpoints({})
    execution.start()
    assert settle(execution).state is RunState.FINISHED
    assert execution.status.hits == ()


def test_nothing_is_left_from_the_previous_run(execution):  # noqa: F811
    """上次停止時仍然成立的斷點，重新開始後從頭判斷；上次觸發的紀錄也會清除。"""
    execution.set_breakpoints({"始終": at(0, Trigger.AT_LEAST, 0), "後來": at(0, ABOVE, 0.35)})
    for _ in range(2):
        execution.start()
        status = settle(execution)
        assert (status.time, status.hits) == (0.0, ("始終",))
        execution.resume()
        status = settle(execution)
        assert (status.time, status.hits) == (0.4, ("後來",))
        assert execution.stop(LONG)
    execution.set_breakpoints({"後來": at(0, ABOVE, 0.35)})
    execution.start(paused=True)
    status = settle(execution)
    assert (status.state, status.time, status.hits) == (RunState.PAUSED, 0.0, ())


def test_bad_breakpoints_keep_the_old_ones(execution):  # noqa: F811
    execution.set_breakpoints({1: at(0, ABOVE, 0.35)})
    with pytest.raises(BreakpointError):
        execution.set_breakpoints({2: at(0, ABOVE, NAN)})
    execution.start()
    assert settle(execution).hits == (1,)


# --- 執行：模組庫的模組 ---


def simulation(solver="rk4", step="0.01"):
    """常數 → 積分。"""
    model = Model(load_library())
    c = model.add("labcontrol.sources.constant", "常數", {"value": 2.0})
    i = model.add("labcontrol.continuous.integrator", "積分")
    model.connect((c, "y"), (i, "u"))
    plan = compile_model(model)
    where = {signal.ref.block_id: n for n, signal in enumerate(plan.signals)}
    return Simulation(plan, step, solver), c, where[c], where[i]


@pytest.mark.parametrize("solver", ["euler", "rk4", "rk45"])
def test_breakpoints_do_not_change_the_result(solver):
    """y = 2t 每增加 0.5 就停一次；時刻由有理數計算。"""
    runs, _, _, y = simulation(solver)
    limits = [k / 2 + 0.013 for k in range(4)]
    with Execution(runs, 1, speed=None) as execution:  # noqa: F811
        execution.set_breakpoints({x: at(y, ABOVE, x) for x in limits})
        execution.start()
        for limit in limits:
            status = settle(execution)
            steps = math.floor(Fraction(limit) / 2 * 100) + 1
            assert (status.time, status.hits) == (steps / 100, (limit,))
            assert execution.latest[1][y] == pytest.approx(2 * steps / 100, abs=1e-12)
            execution.resume()
        assert settle(execution).state is RunState.FINISHED
        assert execution.latest[1][y] == pytest.approx(2.0, abs=1e-12)


def test_tuning_while_paused_is_checked_and_not_reported_twice():
    runs, c, u, y = simulation()
    with Execution(runs, 10, speed=None) as execution:  # noqa: F811
        execution.set_breakpoints({"u": at(u, ABOVE, 5), "y": at(y, ABOVE, 1)})
        execution.start()
        assert settle(execution).hits == ("y",)
        time = execution.status.time
        execution.tune(c, {"value": 6.0})
        status = settle(execution)
        assert (status.time, status.hits) == (time, ("y", "u"))
        execution.tune(c, {"value": 7.0})  # 仍然成立
        assert settle(execution).hits == ("y", "u")
        execution.tune(c, {"value": 1.0})
        settle(execution)
        execution.tune(c, {"value": 8.0})
        assert settle(execution).hits == ("y", "u")
        execution.resume()
        assert settle(execution).state is RunState.FINISHED


def test_stop_and_commands_still_work_at_a_breakpoint():
    runs, _, _, y = simulation()
    with Execution(runs, speed=None) as execution:  # noqa: F811
        execution.set_breakpoints({1: at(y, ABOVE, 1)})
        execution.start()
        settle(execution)
        with pytest.raises(SimulationError):
            execution.start()
        execution.pause()
        assert execution.status.state is RunState.PAUSED
        assert execution.stop(LONG)
        assert execution.status.state is RunState.STOPPED
