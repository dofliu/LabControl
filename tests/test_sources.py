"""訊號源模組。預期值由解析解或有理數計算求得，不使用被測模組的算式。"""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.blocks import sources
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, ParameterError, PortSpec, SampleTime
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

VARIABLE = ["rk45", "dop853", "radau"]


class Lag(Block):
    """x' = -a x + u；a = 0 時就是積分。"""

    a = 1.0
    spec = BlockSpec(
        "test.lag",
        "一階",
        "測試",
        "測試用",
        (PortSpec("u", "輸入", feedthrough=False),),
        (PortSpec("y", "輸出"),),
        sample_time=SampleTime.continuous(),
    )

    def initialize(self, context):
        return BlockState([0.0])

    def outputs(self, t, u, xc, xd):
        return (xc[0],)

    def derivatives(self, t, u, xc, xd):
        return u[0] - self.a * xc


class Integrator(Lag):
    a = 0.0
    spec = BlockSpec(
        "test.integrator", "積分", "測試", "測試用", Lag.spec.inputs, Lag.spec.outputs,
        sample_time=SampleTime.continuous(),
    )  # fmt: skip


def simulation(kind, params, step, solver="rk4", load=None, **options):
    registry = BlockRegistry()
    registry.register(sources.BLOCKS)
    registry.register([Lag, Integrator], "測試")
    model = Model(registry)
    source = model.add(f"labcontrol.sources.{kind}", "來源", params)
    if load is not None:
        model.connect((source, "y"), (model.add(load.spec.type_id, "負載"), "u"))
    return Simulation(compile_model(model), step, solver, **options), source


def record(kind, params, step, stop, solver="rk4", load=None, **options):
    """回傳時刻、來源的輸出，以及負載的輸出（有負載時）。"""
    rows = []
    sim, _ = simulation(kind, params, step, solver, load, **options)
    with sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def value(kind, t, **params):
    block = getattr(sources, kind)("來源", params)
    empty = np.zeros(0)
    return block.outputs(t, (), empty, empty)[0]


# --- 各模組的輸出 ---


@pytest.mark.parametrize("wanted", [2.5, [1.0, -2.0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
def test_constant_keeps_any_shape(wanted):
    _, y = record("constant", {"value": wanted}, "0.5", "1")
    assert y.shape == (3, *np.shape(wanted)) and (y == np.array(wanted)).all()


def test_constant_can_change_value_but_not_shape_while_running():
    sim, block = simulation("constant", {"value": [1.0, 2.0]}, "0.1")
    with sim:
        sim.run("0.1")
        sim.tune(block, {"value": [3.0, 4.0]})
        assert list(sim.signals[0]) == [3.0, 4.0]
        with pytest.raises(ParameterError, match="停止模擬後再修改"):
            sim.tune(block, {"value": 5.0})
        assert list(sim.signals[0]) == [3.0, 4.0]


def test_jumps_take_the_new_value():
    before = math.nextafter(0.3, 0)
    step = {"step_time": 0.3, "initial_value": -1.0, "final_value": 4.0}
    assert (value("Step", before, **step), value("Step", 0.3, **step)) == (-1, 4)
    pulse = {"start_time": 0.3, "period": 1.0, "duty": 0.2, "low": 5.0, "high": 7.0}
    times = (before, 0.3, math.nextafter(0.5, 0), 0.5, math.nextafter(1.3, 0), 1.3)
    assert [value("Pulse", t, **pulse) for t in times] == [5, 7, 7, 5, 5, 7]
    square = {"start_time": 0.3, "period": 0.4, "amplitude": 2.0, "bias": 1.0}
    assert [value("Square", t, **square) for t in (before, 0.3, 0.5)] == [-1, 3, -1]


def test_step_at_or_before_zero_starts_at_the_final_value():
    assert value("Step", 0.0, step_time=0.0) == value("Step", 0.0, step_time=-1.0) == 1


def test_ramp():
    ramp = {"start_time": 1.0, "slope": -2.0, "initial_value": 3.0}
    assert [value("Ramp", t, **ramp) for t in (0.0, 1.0, 1.5, 4.0)] == [3, 3, 2, -3]


def test_sine_including_long_times():
    wave = {"amplitude": 2.0, "frequency": 0.25, "phase": Quantity(90, "deg"), "bias": 1.0}
    assert [value("Sine", t, **wave) for t in (0.0, 1.0, 2.0, 3.0)] == pytest.approx(
        [3, 1, -1, 1], abs=1e-15
    )
    # 50 Hz 執行約 11.6 天。t 的捨入誤差約 6e-11 秒，對應的相位誤差約 2e-8。
    for k in range(20):
        t = Fraction(10**6) + Fraction(7 * k, 1000)
        expected = math.sin(math.tau * float(50 * t % 1))
        assert value("Sine", float(t), frequency=50.0) == pytest.approx(expected, abs=5e-8)


def test_clock_is_exact_and_in_seconds():
    t, y = record("clock", {}, "0.1", "100")
    assert (t == y).all() and y[-1] == 100
    assert sources.Clock.spec.outputs[0].unit == "s"


def test_time_parameters_ignore_unit_conversion_residue():
    assert 9 * 1e-3 != 0.009 or 0.3 != 300 * 0.001  # 換算確實可能有尾差
    for milliseconds in range(1, 1000):
        step = {"step_time": Quantity(milliseconds, "ms")}
        assert value("Step", milliseconds / 1000, **step) == 1
        assert value("Step", math.nextafter(milliseconds / 1000, 0), **step) == 0


# --- 週期訊號與有理數計算比對 ---


def exact_pulse(t, start, period, duty, count):
    n = (t - start) // period
    active = n >= 0 and (count == 0 or n < count)
    return float(active and (t - start) - n * period < duty * period)


@pytest.mark.parametrize("seed", range(30))
def test_periodic_sources_match_exact_arithmetic_on_the_step_grid(seed):
    """跳變時刻都在步長的整數倍上，任何捨入誤差都會使輸出差一整步。"""
    rng = random.Random(seed)
    h = Fraction(rng.choice(["0.1", "0.001", "0.0003", "0.07"]))
    period = 2 * rng.randint(1, 40) * h
    start = rng.randint(-50, 50) * h
    duty = Fraction(rng.randint(0, 8), 8)
    count = rng.choice([0, 0, 1, 5])
    steps = [rng.randint(0, 10**7) for _ in range(200)] + list(range(300))
    pulse = sources.Pulse(
        "來源",
        {
            "period": float(period),
            "start_time": float(start),
            "duty": float(duty),
            "count": count,
        },
    )
    square = sources.Square("來源", {"period": float(period), "start_time": float(start)})
    for k in steps:
        t = k * h
        assert pulse.outputs(float(t), (), None, None)[0] == exact_pulse(
            t, start, period, duty, count
        )
        assert square.outputs(float(t), (), None, None)[0] == (
            1 if (t - start) % period < period / 2 else -1
        )


# --- 定步長求解：跳變剛好在步長終點 ---


@pytest.mark.parametrize("solver", ["euler", "rk4", *VARIABLE])
def test_jump_at_the_end_of_a_step_is_not_used_early(solver):
    """步階在 0.3 秒，積分應為 max(0, t - 0.3)；提前用到跳變後的值會多出 h/6。"""
    t, _, y = record("step", {"step_time": 0.3}, "0.1", "1", solver, Integrator)
    assert len(t) == 11  # 跳變在主要時間步上，不需要多停一次
    assert y == pytest.approx(np.maximum(0, t - 0.3), abs=1e-14)


def lag_response(t, edges):
    """x' = -x + u，``edges`` 是（時刻, u 的變化量）。"""
    return sum(size * np.where(t > at, -np.expm1(-(t - at)), 0) for at, size in edges)


PULSE = {"start_time": 0.2, "period": 0.8, "duty": 0.25, "count": 3}
PULSE_EDGES = [(0.2 + 0.8 * n + d, s) for n in range(3) for d, s in ((0, 1), (0.2, -1))]


def test_rk4_keeps_fourth_order_across_jumps_on_the_grid():
    errors = []
    for step in ("0.1", "0.05", "0.025"):
        t, _, y = record("pulse", PULSE, step, "3", "rk4", Lag)
        errors.append(np.abs(y - lag_response(t, PULSE_EDGES)).max())
    ratios = np.divide(errors[:-1], errors[1:])
    assert ratios == pytest.approx([16, 16], rel=0.15)


# --- 變步長求解：準確停在跳變時刻 ---


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("step", ["3", "0.5", "0.01"])
def test_variable_step_stops_at_every_pulse_edge(solver, step):
    """主要時間步比週期長時也不可漏掉跳變。"""
    t, u, y = record("pulse", PULSE, step, "3", solver, Lag, rtol=1e-9, atol=1e-12)
    changes = t[1:][np.diff(u) != 0]
    assert changes == pytest.approx([at for at, _ in PULSE_EDGES], abs=1e-14)
    # 求解器剛好停在跳變時刻，不經過內插，因此誤差在相對容許誤差以內。
    assert y == pytest.approx(lag_response(t, PULSE_EDGES), abs=1e-9)
    # 除了主要時間步，只在跳變時刻多停；次數用完後不再停。
    grid = {k * float(step) for k in range(round(3 / float(step)) + 1)}
    extra = [x for x in t if min(abs(x - g) for g in grid) > 1e-12]
    assert len(extra) <= len(PULSE_EDGES)
    if step == "3":
        assert len(t) == 2 + len(PULSE_EDGES)


@pytest.mark.parametrize("solver", VARIABLE)
def test_square_wave_integral_is_a_triangle(solver):
    square = {"period": 0.3, "start_time": 0.05}
    options = {"rtol": 1e-9, "atol": 1e-12}
    t, u, y = record("square", square, "1.9", "1.9", solver, Integrator, **options)
    edges = [0.05 + 0.15 * k for k in range(14)]
    assert t[1:][np.diff(u) != 0] == pytest.approx([e for e in edges if e < 1.9], abs=1e-14)
    knots = [0, *edges]
    slopes = [-1 if k % 2 == 0 else 1 for k in range(len(edges))]  # 0 到 0.05 秒是低位
    heights = np.concatenate([[0], np.cumsum(np.diff(knots) * slopes)])
    # 每一段的微分都是常數，求解器沒有截斷誤差，只剩捨入誤差。
    assert y == pytest.approx(np.interp(t, knots, heights), abs=1e-14)


def test_next_jump_matches_rational_edges():
    """由每次回傳的時刻接著查詢，應依序走過以有理數列舉的所有跳變。"""
    rng = random.Random(17)
    for _ in range(200):
        start, period = Fraction(rng.randint(-50, 50), 100), Fraction(rng.randint(1, 300), 1000)
        duty, count = Fraction(rng.randint(1, 9), 10), rng.randint(0, 4)
        times = {"start_time": float(start), "period": float(period)}
        for block, width, limit in (
            (sources.Square("方波", times), period / 2, 0),
            (sources.Pulse("脈衝", {**times, "duty": float(duty), "count": count}),
             duty * period, count),
        ):  # fmt: skip
            # 方波在起始時刻之前也持續切換，脈衝則由起始時刻開始。
            first = 0 if isinstance(block, sources.Pulse) else -1000
            cycles = range(first, first + limit) if limit else range(first, first + 2000)
            edges = sorted(start + n * period + d for n in cycles for d in (0, width))
            wanted = [float(e) for e in edges if e > 0][:12]
            t, found = 0.0, []
            while len(found) < 12 and (t := block.next_jump(t)) < math.inf:
                found.append(t)
            assert found == wanted


def test_ramp_and_step_stop_at_their_corner():
    for kind, name in (("ramp", "start_time"), ("step", "step_time")):
        t, *_ = record(kind, {name: 0.37}, "1", "1", "rk45", Integrator)
        assert t.tolist() == [0, 0.37, 1]


@pytest.mark.parametrize(("duty", "level"), [(0.0, 0.0), (1.0, 1.0)])
@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_duty_limits_stay_constant(solver, duty, level):
    t, u, y = record("pulse", {"duty": duty, "period": 0.3}, "0.1", "2", solver, Integrator)
    assert (u == level).all()
    assert y == pytest.approx(level * t, abs=1e-12)


@pytest.mark.parametrize("solver", VARIABLE)
def test_tuning_moves_the_next_jump(solver):
    """調整前已查到的跳變時刻不可繼續使用，提前與延後都要停在新的時刻。"""
    for moved in (0.45, 0.85):
        sim, block = simulation("step", {"step_time": 0.6}, "0.1", solver, Integrator)
        with sim:
            sim.run("0.3")
            sim.tune(block, {"step_time": moved})
            times = []
            sim.run("1", lambda s, times=times: times.append(s.time))
            assert moved in times and len(times) == 8  # 七個主要時間步加一次跳變
            assert sim.signals[1] == pytest.approx(1 - moved, abs=1e-14)


def test_restarting_repeats_the_same_jumps():
    sim, _ = simulation("pulse", PULSE, "0.5", "rk45", Integrator)
    runs = []
    for _ in range(2):
        times = []
        sim.start()
        sim.run("3", lambda s, times=times: times.append(s.time))
        runs.append(times)
    sim.close()
    # 六個主要時間步，加上不在主要時間步上的四次跳變（1.0 與 2.0 秒的跳變在主要時間步上）。
    assert runs[0] == runs[1] and len(runs[0]) == 6 + 4


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_pulse_can_be_tuned_while_running(solver):
    rows = []
    sim, block = simulation("pulse", {"period": 1.0}, "0.05", solver, Integrator)
    with sim:
        sim.run("1.2")
        sim.tune(block, {"period": 0.4, "duty": 0.25, "high": 3.0})
        start = sim.signals[1]
        sim.run("2", lambda s: rows.append((s.time, *s.signals)))
    t, u, y = np.array(rows).T
    # 新波形由起始時刻 0 推算：1.2–1.3 與 1.6–1.7 秒是高位。
    high = np.clip(t - 1.2, 0, 0.1) + np.clip(t - 1.6, 0, 0.1)
    assert y - start == pytest.approx(3 * high, abs=1e-9)
    assert set(u) == {0.0, 3.0}


# --- 錯誤輸入 ---


@pytest.mark.parametrize(
    ("kind", "params", "text"),
    [
        ("constant", {"value": float("nan")}, "數值"),
        ("constant", {"value": []}, "數值"),
        ("step", {"step_time": Quantity(1, "m")}, "步階時刻"),
        ("sine", {"frequency": -1.0}, "頻率"),
        ("sine", {"frequency": Quantity(1, "rad/s")}, "2π"),
        ("square", {"period": 0.0}, "週期"),
        ("pulse", {"period": -1.0}, "週期"),
        ("pulse", {"duty": 1.1}, "占空比"),
        ("pulse", {"count": 1.5}, "次數"),
        ("pulse", {"count": -1}, "次數"),
        ("clock", {"rate": 1.0}, "沒有參數"),
    ],
)
def test_bad_parameters_are_explained(kind, params, text):
    model = Model(load_library())
    with pytest.raises(ParameterError, match=text) as caught:
        model.add(f"labcontrol.sources.{kind}", "訊號甲", params)
    assert caught.value.block == "訊號甲" and caught.value.fix
