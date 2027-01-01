"""水槽、管路、閥與泵。

預期值由解析解、手算、以流量反求壓差的公式或 SciPy 獨立積分取得，不使用被測的算式。"""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.optimize import brentq
from test_mechanical import SOLVERS, Net, tight

from labcontrol.blocks.fluid import Pipe, Pump, Tank, Valve
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.linearization import equilibrium, linearize
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
TANK, PIPE, VALVE, PUMP = (f"fluid.{x}" for x in ("tank", "pipe", "valve", "pump"))
G = 9.80665
NONE = np.zeros(0)


def flow(block, a, b=0.0, *more):
    return block.outputs(0.0, (a, b, *more), NONE, NONE)[0]


@pytest.mark.parametrize("transition", [0, 10])
def test_undefined_pressure_is_not_zero_flow(transition):
    """NaN 要傳到引擎，才會指出來源；當成沒有流量時，模擬會以錯誤的結果完成。"""
    valve = Valve("閥", {"transition": transition})
    pump = Pump("泵", {})
    for a, b in ((math.nan, 0.0), (0.0, math.nan)):
        assert math.isnan(flow(valve, a, b, 1.0)) and math.isnan(flow(pump, a, b, 12.0))
    assert math.isnan(flow(pump, 0.0, 0.0, math.nan))
    assert flow(valve, 5.0, 5.0, 1.0) == 0


@pytest.mark.parametrize("kind", [VALVE, PUMP, PIPE, "pneumatic.valve"])
def test_undefined_pressure_is_reported_with_its_origin(kind):
    net = Net()
    minus = net.add("sources.constant", "負數", {"value": -1.0})
    root = net.add("math.function", "開根號", {"function": "sqrt"}, u=(minus, "y"))
    link = net.add(kind, "連接", a=1e5, b=(root, "y"))
    if kind == PUMP:
        net.join(link, drive=12.0)
    total = net.add("continuous.integrator", "積分", u=(link, "q"))
    with pytest.raises(LabControlError, match="開根號"):
        net.run((total, "y"), stop=1, step="0.1")


# --- 水槽 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_level_follows_the_volume(solver):
    """淨流入 3 − 1 = 2 L/min，截面積 200 cm²：每分鐘上升 0.1 m。"""
    net = Net()
    params = {"area": Quantity(200, "cm**2"), "initial_level": 0.2, "density": 800}
    tank = net.add(TANK, "槽", params, q1=3e-3 / 60, q2=1e-3 / 60)
    refs = [(tank, x) for x in ("h", "p", "overflow", "shortage")]
    t, h, p, over, short = net.run(*refs, stop=60, step="0.5", solver=solver, **tight(solver))
    assert h == pytest.approx(0.2 + 0.1 * t / 60, abs=1e-12)
    assert p == pytest.approx(800 * G * h, rel=1e-13)
    assert not over.any() and not short.any()


@pytest.mark.parametrize("transition", [0, 0.1])
@pytest.mark.parametrize("solver", SOLVERS)
def test_torricelli_emptying(solver, transition):
    """孔口流出：√h 等速下降，理想的平方根在 T = (2A / Cd a) √(h₀ / 2g) 流完。"""
    area, hole, factor, start = 0.03, 2e-4, 0.61, 0.8
    net = Net()
    tank = net.add(TANK, "槽", {"area": area, "signs": "-", "initial_level": start})
    params = {"area": hole, "discharge": factor, "transition": transition}
    valve = net.add(VALVE, "孔", params, a=(tank, "p"))
    net.join(tank, q1=(valve, "q"))
    total = 2 * area / (factor * hole) * math.sqrt(start / (2 * G))
    assert 90 < total < 110  # 約 99 秒
    options = tight(solver)
    t, h, q = net.run((tank, "h"), (valve, "q"), stop=130, step="0.05", solver=solver, **options)
    exact = start * np.maximum(1 - t / total, 0) ** 2
    assert h == pytest.approx(exact, abs=3e-4 if solver == "euler" else 1e-5)
    early = t < 0.8 * total  # 水位遠大於轉換壓差對應的 0.01 mm
    if solver != "euler":
        assert h[early] == pytest.approx(exact[early], abs=1e-7)
    assert h.min() >= 0 and q.min() >= 0
    if transition == 0:
        assert h[t > total + 0.2].max() < 1e-9


def exchange(first, second, start, *, link=None, kind=VALVE):
    net = Net()
    one = net.add(TANK, "甲", {"area": first, "signs": "-", "initial_level": start[0]})
    two = net.add(TANK, "乙", {"area": second, "signs": "+", "initial_level": start[1]})
    pipe = net.add(kind, "連通管", link, a=(one, "p"), b=(two, "p"))
    net.join(one, q1=(pipe, "q"))
    net.join(two, q1=(pipe, "q"))
    return net, one, two, pipe


@pytest.mark.parametrize("start", [(0.9, 0.1), (0.1, 0.9)])
@pytest.mark.parametrize("kind", [VALVE, PIPE])
def test_two_tanks_keep_the_volume_in_both_directions(kind, start):
    net, one, two, pipe = exchange(0.02, 0.05, start, kind=kind)
    refs = [(one, "h"), (two, "h"), (pipe, "q")]
    _, a, b, q = net.run(*refs, stop=3000, step="0.5")
    assert 0.02 * a + 0.05 * b == pytest.approx(
        np.full(len(a), 0.02 * start[0] + 0.05 * start[1]), abs=1e-14
    )
    assert np.all(q[:100] * (start[0] - start[1]) > 0)
    middle = (0.02 * start[0] + 0.05 * start[1]) / 0.07
    assert (a[-1], b[-1]) == pytest.approx((middle, middle), abs=1e-6)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_laminar_exchange_is_exponential(solver):
    """黏稠的液體是層流：水位差以固定的時間常數衰減（Hagen–Poiseuille）。"""
    link = {
        "length": 2,
        "diameter": 0.02,
        "density": 900,
        "viscosity": 0.1,
        "reynolds": True,
        "roughness": 0,
    }
    net, one, two, pipe = exchange(0.02, 0.05, (0.9, 0.1), link=link, kind=PIPE)
    for tank in (one, two):
        net.model.set_params(tank, {"density": 900})
    conductance = math.pi * 0.02**4 / (128 * 0.1 * 2)
    rate = conductance * 900 * G * (1 / 0.02 + 1 / 0.05)
    t, a, b, re = net.run(
        (one, "h"),
        (two, "h"),
        (pipe, "re"),
        stop=600,
        step="0.1",
        solver=solver,
        **tight(solver),
    )
    assert re.max() < 500
    assert a - b == pytest.approx(0.8 * np.exp(-rate * t), abs=1e-7)


# --- 溢流與不足 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_overflow_is_visible_and_the_volume_adds_up(solver):
    """進水 1 L/s 到 20 s 為止，出水固定 0.4 L/s：10 s 時滿，20 s 後下降，45 s 時空。"""
    net = Net()
    feed = net.add(
        "sources.step",
        "進水",
        {"initial_value": 1e-3, "final_value": 0, "step_time": 20},
    )
    params = {"area": 0.01, "height": 1, "initial_level": 0.4}
    tank = net.add(TANK, "槽", params, q1=(feed, "y"), q2=4e-4)
    refs = [(tank, x) for x in ("h", "overflow", "shortage")]
    t, h, over, short = net.run(*refs, stop=60, step="0.05", solver=solver, **tight(solver))
    exact = np.interp(t, [0, 10, 20, 45], [0.4, 1, 1, 0])
    assert h == pytest.approx(exact, abs=1e-9)
    # 切換時最多晚一步，避開前後各一筆。
    away = np.min(abs(t[:, None] - [10, 20, 45]), axis=1) > 0.051
    assert over[away] == pytest.approx(np.where((t > 10) & (t < 20), 6e-4, 0)[away], abs=1e-15)
    assert short[away] == pytest.approx(np.where(t > 45, 4e-4, 0)[away], abs=1e-15)
    assert h.max() <= 1 and h.min() >= 0


@pytest.mark.parametrize("step", ["0.01", "4"])
def test_switching_times_are_exact_with_a_variable_step(step):
    net = Net()
    wave = net.add("sources.sine", "流量", {"amplitude": 1e-3, "frequency": 0.05, "bias": 0})
    params = {"area": 0.01, "height": 0.5, "signs": "+", "initial_level": 0.2}
    tank = net.add(TANK, "槽", params, q1=(wave, "y"))
    lost, missing = (
        net.add("continuous.integrator", name, None, u=(tank, name))
        for name in ("overflow", "shortage")
    )
    refs = [(tank, "h"), (lost, "y"), (missing, "y")]
    options = {"rtol": 1e-10, "atol": 1e-13}
    t, h, over, short = net.run(*refs, stop=60, step=step, solver="dop853", **options)
    w = 2 * math.pi * 0.05
    swing = 1e-3 / (0.01 * w)  # 水位的振幅，約 0.318 m
    # 每個週期先升到滿，10 s 起下降到空，20 s 起再上升；第一個週期由 0.2 m 開始，之後由 0 開始。
    empty = 20 - math.acos(0.5 / swing - 1) / w
    exact = np.zeros(len(t))
    for i, s in enumerate(t):
        turn, s = divmod(s, 20)
        start = 0.2 if turn == 0 else 0.0
        if s < 10:
            exact[i] = min(start + swing * (1 - math.cos(w * s)), 0.5)
        elif s < empty:
            exact[i] = 0.5 - swing * (1 + math.cos(w * s))
    assert h == pytest.approx(exact, abs=1e-9)
    # 每次注水與排水的體積都是 2 × 振幅 × 截面積，扣除水槽的 5 L。
    each = 2 * swing * 0.01
    assert over[-1] == pytest.approx(3 * each - 0.003 - 2 * 0.005, abs=1e-9)
    assert short[-1] == pytest.approx(3 * (each - 0.005), abs=1e-9)


def test_fixed_step_drops_what_is_above_the_rim():
    """步長沒有剛好落在滿或空的時刻：反向時立刻離開，不必先抵消超出的部分。"""
    net = Net()
    wave = net.add("sources.square", "流量", {"amplitude": 1e-3, "period": 20})
    params = {"area": 0.01, "height": 0.5, "signs": "+", "initial_level": 0.43}
    tank = net.add(TANK, "槽", params, q1=(wave, "y"))
    t, h = net.run((tank, "h"), stop=20, step="1")
    exact = np.interp(t, [0, 0.7, 10, 15, 20], [0.43, 0.5, 0.5, 0, 0])
    assert h == pytest.approx(exact, abs=1e-12)


@pytest.mark.parametrize(("sign", "level"), [("+", 1), ("-", 0)])
def test_flow_that_turns_within_one_step(sign, level):
    """滿的水槽在一個時間步的中間由流入變成流出（空的相反）：誤差在求解器的容許誤差以內。"""
    net = Net()
    ramp = net.add("sources.ramp", "流量", {"slope": -1e-4, "initial_value": 1e-4})
    tank = net.add(TANK, "槽", {"signs": sign, "initial_level": level}, q1=(ramp, "y"))
    options = {"rtol": 1e-4, "atol": 1e-4}
    _, h = net.run((tank, "h"), stop=5, step="5", solver="rk45", **options)
    assert abs(h[-1] - level) == pytest.approx(0.01 * 4**2 / 2, abs=2e-4)


def test_places_where_the_solver_stops():
    """沒有滿也沒有空時是到兩端的距離，停在一端時是往內的流量。"""
    tank = Tank("槽", {"signs": "+", "height": 2})

    def values(level, place, net):
        found = tank.zero_crossings(0.0, (net,), np.array([level]), np.array([place]))
        return found.tolist()

    assert values(0.5, 0.0, 3.0) == [1.5, 0.5]
    assert values(2.0, 1.0, 3.0) == [-3.0, 2.0] and values(2.0, 1.0, -3.0) == [3.0, 2.0]
    assert values(0.0, -1.0, 3.0) == [2.0, 3.0] and values(0.0, -1.0, -3.0) == [2.0, -3.0]

    def rate(place, net):
        return tank.derivatives(0.0, (net,), np.array([1.0]), np.array([place]))[0]

    # 截面積 0.01 m²；停住時只擋住往外的流量。
    assert [rate(1.0, 3.0), rate(1.0, -3.0), rate(0.0, 3.0)] == [0, -300, 300]
    assert [rate(-1.0, 3.0), rate(-1.0, -3.0), rate(0.0, -3.0)] == [300, 0, -300]


def test_overflow_into_another_tank_keeps_the_volume():
    net = Net()
    upper = net.add(TANK, "上", {"area": 0.01, "height": 0.1, "signs": "+"}, q1=1e-4)
    lower = net.add(TANK, "下", {"area": 0.02, "signs": "+"}, q1=(upper, "overflow"))
    t, a, b = net.run((upper, "h"), (lower, "h"), stop=50, solver="rk45", step="0.5")
    assert a == pytest.approx(np.minimum(t / 100, 0.1), abs=1e-12)
    assert b == pytest.approx(np.maximum(t - 10, 0) / 200, abs=1e-12)


def test_starting_full_or_empty():
    for level, sign, name in ((1.0, "+", "overflow"), (0.0, "-", "shortage")):
        net = Net()
        tank = net.add(TANK, "槽", {"signs": sign, "initial_level": level}, q1=2e-4)
        _, h, q = net.run((tank, "h"), (tank, name), stop=1)
        assert np.all(h == level) and np.all(q == 2e-4)


# --- 閥 ---


def test_orifice_and_kv_by_hand():
    # 20 kPa、1 cm²、0.6：流速 √(2 × 20000 / 1000) = 6.3246 m/s。
    ideal = {"transition": 0}
    assert flow(Valve("閥", ideal), 2e4, 0, 1) == pytest.approx(0.6e-4 * math.sqrt(40), rel=1e-14)
    assert flow(Valve("閥", ideal), 0, 2e4, 1) == pytest.approx(-0.6e-4 * math.sqrt(40), rel=1e-14)
    # 密度是 1/4 時流速加倍。
    assert flow(Valve("閥", {"density": 250, **ideal}), 2e4, 0, 1) == pytest.approx(
        1.2e-4 * math.sqrt(40), rel=1e-14
    )
    # Kv 2.5、0.64 bar 的水：2.5 × 0.8 = 2 m³/h；比重 0.25 時加倍。
    valve = Valve("閥", {"sizing": "kv", "kv": 2.5, **ideal})
    assert flow(valve, 1.64e5, 1e5, 1) == pytest.approx(2 / 3600, rel=1e-14)
    light = Valve("閥", {"sizing": "kv", "kv": 2.5, "density": 250, **ideal})
    assert flow(light, 0.64e5, 0, 1) == pytest.approx(4 / 3600, rel=1e-14)
    # 開度成正比，超出 0 到 1 時停在界線。
    full = flow(valve, 1e4, 0, 1)
    found = [flow(valve, 1e4, 0, x) / full for x in (-0.5, 0, 0.25, 1, 1.5)]
    assert found == pytest.approx([0, 0, 0.25, 1, 1], rel=1e-14)
    assert flow(valve, 5.0, 5.0, 1) == 0


def test_small_pressure_differences_are_proportional():
    smooth, ideal = Valve("閥", {"transition": 10}), Valve("閥", {"transition": 0})
    at = flow(ideal, 10, 0, 1) / 10
    for drop in (1e-6, -1e-6, 0.01):
        assert flow(smooth, drop, 0, 1) == pytest.approx(at * drop, rel=1e-6)
    # 壓差是轉換壓差的 10 倍時相差 1/4 × 1%，100 倍時再小 100 倍。
    for ratio, gap in ((10, 2.5e-3), (100, 2.5e-5)):
        found = 1 - flow(smooth, 10 * ratio, 0, 1) / flow(ideal, 10 * ratio, 0, 1)
        assert found == pytest.approx(gap, rel=0.02)


def test_opening_changes_while_running():
    """開度的斜坡由 -0.5 升到 1.5：流過的體積是手算的面積，步長中間停在 0 與 1。"""
    net = Net()
    ramp = net.add("sources.ramp", "開度", {"slope": 0.1, "initial_value": -0.5})
    valve = net.add(VALVE, "閥", {"transition": 0}, a=2e4, opening=(ramp, "y"))
    total = net.add("continuous.integrator", "體積", None, u=(valve, "q"))
    options = {"rtol": 1e-10, "atol": 1e-14}
    t, v = net.run((total, "y"), stop=20, step="2", solver="rk45", **options)
    assert v[-1] == pytest.approx(0.6e-4 * math.sqrt(40) * (5 + 5), rel=1e-10)


# --- 管路 ---


def friction_factor(re, relative):
    """由雷諾數解 Colebrook 公式。"""
    return brentq(
        lambda f: 1 / math.sqrt(f) + 2 * math.log10(relative / 3.7 + 2.51 / (re * math.sqrt(f))),
        1e-3,
        1,
        xtol=1e-16,
        rtol=1e-14,
    )


def test_reference_formula_agrees_with_the_moody_chart():
    known = {
        (1e5, 0): 0.0180,
        (1e6, 0): 0.0116,
        (1e6, 1e-3): 0.0199,
        (1e5, 0.01): 0.0385,
    }
    for (re, relative), factor in known.items():
        assert friction_factor(re, relative) == pytest.approx(factor, abs=1.5e-4)


@pytest.mark.parametrize("seed", range(20))
def test_pipe_returns_the_flow_that_causes_the_pressure_loss(seed):
    """由流量以 Darcy–Weisbach 公式算出壓差，再由模組求回流量。"""
    rng = np.random.default_rng(seed)
    length, diameter = rng.uniform(0.2, 50), rng.uniform(0.003, 0.3)
    density, viscosity = rng.uniform(600, 1300), 10 ** rng.uniform(-4, -1)
    relative = rng.choice([0, 10 ** rng.uniform(-6, -1.31)])
    rise = rng.uniform(-3, 3)
    pipe = Pipe(
        "管",
        {
            "length": length,
            "diameter": diameter,
            "density": density,
            "viscosity": viscosity,
            "roughness": relative * diameter,
            "rise": rise,
            "reynolds": True,
        },
    )
    for re in (1e-3, 10, 1999, 4001, 3e4, 1e6, 1e8):
        for sign in (1, -1):
            speed = re * viscosity / (density * diameter)
            f = 64 / re if re < 2000 else friction_factor(re, relative)
            drop = f * length / diameter * density * speed**2 / 2
            a = sign * drop + density * G * rise
            # 高度差的壓力很大時，相減的捨入誤差限制了很小的壓差。
            rel = 1e-9 + 1e-14 * abs(density * G * rise) / drop
            q, found = pipe.outputs(0.0, (a + 500, 500.0), NONE, NONE)
            wanted = sign * speed * math.pi * diameter**2 / 4
            assert q == pytest.approx(wanted, rel=max(rel, 1e-9) * 100)
            assert found == pytest.approx(re, rel=max(rel, 1e-9) * 100)


@pytest.mark.parametrize("relative", [0, 1e-3, 0.05])
def test_flow_always_increases_with_pressure(relative):
    """層流與紊流之間沒有跳變，流量隨壓差增加。"""
    pipe = Pipe("管", {"roughness": relative * 0.01, "reynolds": True})
    drops = np.geomspace(1, 1e5, 20001)
    re = np.array([pipe.outputs(0.0, (x, 0.0), NONE, NONE)[1] for x in drops])
    steps = np.diff(re) / re[:-1]
    assert steps.min() > 0 and steps.max() < 2e-3  # 每點的壓差增加 0.058%
    assert re[0] < 2000 and re[-1] > 4000
    assert flow(pipe, 0.0) == 0


def test_height_difference_balances_the_levels():
    """乙的底部比甲低 0.3 m：平衡時水面的高度相同。"""
    link = {"rise": -0.3, "diameter": 0.02}
    net, one, two, _ = exchange(0.02, 0.02, (0.5, 0.1), link=link, kind=PIPE)
    _, a, b = net.run((one, "h"), (two, "h"), stop=2000, step="0.2")
    assert (a[-1], b[-1]) == pytest.approx((0.15, 0.45), abs=1e-6)


def test_turbulent_draining_matches_an_independent_integration():
    """水槽經 3 m 的管路流到 1 m 下方，由紊流變成層流。"""
    net = Net()
    tank = net.add(TANK, "槽", {"signs": "-", "initial_level": 0.6})
    # 出口比底部高 1 cm，水位因此停在 1 cm，流速漸漸降到層流。
    params = {"length": 3, "diameter": 0.008, "rise": 0.01, "reynolds": True}
    pipe = net.add(PIPE, "管", params, a=(tank, "p"))
    net.join(tank, q1=(pipe, "q"))
    refs = [(tank, "h"), (pipe, "re")]
    t, h, re = net.run(*refs, stop=1500, step="0.5", solver="dop853", rtol=1e-9, atol=1e-12)
    assert re[0] > 4000 and re[-1] < 2000
    unit = 1e-3 / (1000 * 0.008) * math.pi * 0.008**2 / 4  # 雷諾數 1 的流量

    def loss(number):  # 以流量求壓差，兩者之間以 √壓差 對雷諾數內插
        f = 64 / number if number <= 2000 else friction_factor(number, 1.5e-6 / 0.008)
        speed = number * 1e-3 / (1000 * 0.008)
        return f * 3 / 0.008 * 1000 * speed**2 / 2

    low, high = math.sqrt(loss(2000)), math.sqrt(loss(4000))

    def number(level):
        drop = max(1000 * G * (level - 0.01), 1e-12)
        if drop <= low**2:
            return 2000 * drop / low**2
        if drop < high**2:
            return 2000 + 2000 * (math.sqrt(drop) - low) / (high - low)
        return brentq(lambda x: loss(x) - drop, 4000, 1e6, rtol=1e-13)

    exact = solve_ivp(
        lambda _, y: [-number(y[0]) * unit / 0.01],
        (0, 1500),
        [0.6],
        "LSODA",
        t[::100],
        rtol=1e-9,
        atol=1e-11,
        max_step=5,
    ).y[0]
    assert h[::100] == pytest.approx(exact, abs=1e-6)


# --- 泵 ---

RATIO = {"drive": "ratio", "transition": 0}


def test_datasheet_points():
    """額定轉速時通過資料手冊的三個點：流量是 0、一半與最大。"""
    for half in (0.75, 0.65, 0.55):
        params = {"max_head": 4, "max_flow": 2e-4, "half_head": half, "density": 900, **RATIO}
        pump, head = Pump("泵", params), 900 * G
        assert flow(pump, 0, 4 * head * (1 - 1e-12), 1) == pytest.approx(0, abs=1e-9)
        assert flow(pump, 0, 4 * half * head, 1) == pytest.approx(1e-4, rel=1e-12)
        assert flow(pump, 0, 0, 1) == pytest.approx(2e-4, rel=1e-12)
        # 只和壓力差有關。
        assert flow(pump, 5e4, 5e4 + 4 * half * head, 1) == pytest.approx(1e-4, rel=1e-12)


@pytest.mark.parametrize("ratio", [0.3, 0.8, 1.2])
def test_affinity_laws(ratio):
    """相似定律：轉速是 s 倍時，流量是 s 倍、揚程是 s² 倍。"""
    pump = Pump("泵", {"half_head": 0.6, **RATIO})
    for pressure in (0, 5e3, 1.5e4, 2.9e4):
        assert flow(pump, 0, pressure * ratio**2, ratio) == pytest.approx(
            ratio * flow(pump, 0, pressure, 1), rel=1e-12
        )


def test_voltage_and_speed_give_the_same_ratio():
    wanted = flow(Pump("泵", RATIO), 0, 1e4, 0.75)
    volts = Pump("泵", {"rated_voltage": 24, "transition": 0})
    rpm = Pump("泵", {"drive": "speed", "rated_speed": Quantity(3000, "rpm"), "transition": 0})
    assert flow(volts, 0, 1e4, 18) == pytest.approx(wanted, rel=1e-13)
    assert flow(rpm, 0, 1e4, 75 * math.pi) == pytest.approx(wanted, rel=1e-13)
    assert flow(volts, 0, 1e4, -18) == flow(volts, 0, 1e4, 0) < 0  # 反轉視為停止


@pytest.mark.parametrize("seed", range(20))
def test_working_point_is_where_the_curves_cross(seed):
    """泵的曲線和系統曲線（高度差加管路損失）的交點，以數值解求得，不使用二次公式。"""
    rng = np.random.default_rng(seed)
    head, most = rng.uniform(1, 30), 10 ** rng.uniform(-5, -2)
    half, speed = rng.uniform(0.55, 0.75), rng.uniform(0.4, 1.3)
    loss, density = rng.uniform(0, 2) * head, rng.uniform(700, 1300)
    rise = rng.uniform(-0.5, 0.9) * head * speed**2
    params = {
        "max_head": head,
        "max_flow": most,
        "half_head": half,
        "line_loss": loss,
        "rise": rise,
        "density": density,
        **RATIO,
    }

    def curve(q):  # 額定轉速的三個點決定的二次曲線，再依相似定律縮放
        rated = np.polynomial.Polynomial.fit([0, most / 2, most], [head, half * head, 0], 2)
        return speed**2 * rated(q / speed)

    exact = brentq(
        lambda q: curve(q) - rise - loss * (q / most) ** 2, 0, 5 * most, xtol=1e-18, rtol=1e-14
    )
    assert flow(Pump("泵", params), 0, 0, speed) == pytest.approx(exact, rel=1e-9)
    # 高度差改以出口的壓力表示時相同。
    params["rise"] = 0
    pressure = density * G * rise
    assert flow(Pump("泵", params), 0, pressure, speed) == pytest.approx(exact, rel=1e-9)


def test_line_loss_equals_a_separate_restriction():
    """併入的管路損失，和泵與孔口之間隔著小水槽的穩態相同。"""
    pump = {"max_head": 3, "max_flow": 1e-4, **RATIO}
    size = 1e-4 / math.sqrt(2 * G * 1.5)  # 最大流量時損失 1.5 m
    net = Net()
    supply = net.add(PUMP, "泵", pump, a=0, drive=1)
    pipe = net.add(TANK, "立管", {"area": 1e-4, "height": 5, "initial_level": 1})
    hole = net.add(VALVE, "孔", {"discharge": 1, "area": size, "transition": 0}, a=(pipe, "p"))
    net.join(supply, b=(pipe, "p"))
    net.join(pipe, q1=(supply, "q"), q2=(hole, "q"))
    _, q = net.run((hole, "q"), stop=60, step="0.01")
    joined = Pump("泵", {"line_loss": 1.5, **pump})
    assert q[-1] == pytest.approx(flow(joined, 0, 0, 1), rel=1e-9)
    # 手算：3 (1 - x²) = 1.5 x²
    assert q[-1] == pytest.approx(1e-4 * math.sqrt(2 / 3), rel=1e-9)


@pytest.mark.parametrize("half", [0.75, 0.6])
def test_flow_changes_smoothly_through_zero(half):
    """正轉、停止與反向的流量連續，而且隨壓差單調改變。"""
    pump = Pump("泵", {"half_head": half, "drive": "ratio"})
    for speed in (0, 0.5, 1):
        shutoff = 3 * 1000 * G * speed**2
        found = np.array([flow(pump, 0, shutoff + x, speed) for x in np.linspace(-300, 300, 6001)])
        assert np.all(np.diff(found) < 0) and np.diff(found).min() > -1e-7
        assert found[3000] == pytest.approx(0, abs=1e-15)
        assert found == pytest.approx(-found[::-1], abs=1e-14)
    assert flow(Pump("泵", RATIO), 0, 0, 0) == 0


def test_stopped_pump_lets_the_water_back_unless_there_is_a_check_valve():
    """停止時曲線是 揚程 = -(流量比)²：1.2 m 的水位使流量反向，大小是 √(1.2 / 3) 倍。"""
    pressure = 1000 * G * 1.2
    assert flow(Pump("泵", RATIO), 0, pressure, 0) == pytest.approx(
        -1e-4 * math.sqrt(0.4), rel=1e-12
    )
    one_way = Pump("泵", {"check_valve": True, **RATIO})
    assert flow(one_way, 0, pressure, 0) == 0
    assert flow(one_way, 0, pressure, 0.5) == 0  # 揚程 0.75 m，推不上去
    assert flow(one_way, 0, pressure, 1) == flow(Pump("泵", RATIO), 0, pressure, 1) > 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_filling_up_to_the_shutoff_head(solver):
    """拋物線的泵注滿水槽：√(H₀ - h) 等速下降，在 T = 2 A H₀ / Q₀ 停在最大揚程。"""
    net = Net()
    params = {"max_head": 0.8, "max_flow": 2e-4, "transition": 0.1}
    pump = net.add(PUMP, "泵", params, a=0, drive=12)
    tank = net.add(TANK, "槽", {"area": 0.01, "signs": "+"}, q1=(pump, "q"))
    net.join(pump, b=(tank, "p"))
    options = tight(solver)
    t, h = net.run((tank, "h"), stop=100, step="0.05", solver=solver, **options)
    total = 2 * 0.01 * 0.8 / 2e-4  # 80 秒
    exact = 0.8 * (1 - np.maximum(1 - t / total, 0) ** 2)
    assert h == pytest.approx(exact, abs=5e-4 if solver == "euler" else 2e-5)


@pytest.mark.parametrize("check", [False, True])
def test_pumping_between_tanks_keeps_the_volume(check):
    """電壓以方波開關：總體積不變，和 SciPy 逐段積分相同；沒有逆止閥時停止後流回。"""
    net = Net()
    wave = net.add("sources.square", "電壓", {"amplitude": 6, "bias": 6, "period": 200})
    params = {
        "max_flow": 1.5e-4,
        "half_head": 0.62,
        "line_loss": 0.4,
        "rise": 0.5,
        "check_valve": check,
        "transition": 5,
    }
    low = net.add(TANK, "下", {"area": 0.05, "signs": "-", "initial_level": 0.6})
    high = net.add(TANK, "上", {"area": 0.02, "signs": "+", "initial_level": 0.1, "height": 2})
    pump = net.add(PUMP, "泵", params, a=(low, "p"), b=(high, "p"), drive=(wave, "y"))
    for tank in (low, high):
        net.join(tank, q1=(pump, "q"))
    refs = [(low, "h"), (high, "h"), (pump, "q")]
    options = {"rtol": 1e-10, "atol": 1e-12}
    t, a, b, q = net.run(*refs, stop=400, step="0.5", solver="dop853", **options)
    assert 0.05 * a + 0.02 * b == pytest.approx(np.full(len(t), 0.032), abs=1e-14)
    stopped = ((t > 100) & (t < 200)) | ((t > 300) & (t < 400))
    assert np.all(q[stopped] == 0) if check else np.all(q[stopped] < 0)

    def rate(speed):
        def slope(_, y):
            # 0.62 × 3 = 1.86 m：揚程 3 s² - 1.56 s x - 1.44 x²，另減損失 0.4 x²
            lift = 3 * speed**2 - 0.5 - y[0] + (0.6 - (y[0] - 0.1) * 0.02 / 0.05)
            if check and lift < 0:
                return [0.0]
            size = math.hypot(lift, 5 / (1000 * G))
            x = lift * 2 / (1.56 * speed + math.sqrt((1.56 * speed) ** 2 + 4 * 1.84 * size))
            return [x * 1.5e-4 / 0.02]

        return slope

    level = [0.1]
    for k in range(4):
        level = solve_ivp(rate(1 - k % 2), (0, 100), level, "DOP853", rtol=1e-11, atol=1e-13).y[
            :, -1
        ]
        at = np.flatnonzero(np.isclose(t, 100 * (k + 1)))[0]
        assert b[at] == pytest.approx(level[0], abs=1e-8)


def test_volume_with_a_ramped_command():
    """命令由負值升到額定：停在開始轉動與逆止閥打開的時刻，流過的體積和手算的積分相同。"""
    net = Net()
    ramp = net.add("sources.ramp", "命令", {"slope": 0.1, "initial_value": -0.35})
    params = {"rise": 0.75, "check_valve": True, **RATIO}
    pump = net.add(PUMP, "泵", params, a=0, drive=(ramp, "y"))
    total = net.add("continuous.integrator", "體積", None, u=(pump, "q"))
    options = {"rtol": 1e-10, "atol": 1e-14}
    _, v = net.run((total, "y"), stop=13.5, step="13.5", solver="rk45", **options)
    # q = Q₀ √(s² - ¼)，s 由 ½ 到 1，每秒增加 0.1。
    area = (math.sqrt(0.75) - 0.25 * math.acosh(2)) / 2
    assert v[-1] == pytest.approx(1e-4 * area / 0.1, rel=1e-7)


def test_places_where_the_pump_changes():
    def values(params, *u):
        return Pump("泵", params).zero_crossings(0.0, u, NONE, NONE).tolist()

    assert values(RATIO, 0.0, 1e4, 0.5) == [0.5]
    # 3 m 是 29419.95 Pa；揚程的 1/4 減去出口壓力的 1/2。
    one_way = {"check_valve": True, **RATIO}
    assert values(one_way, 0.0, 1500 * G, 0.5) == pytest.approx([0.5, -0.25], rel=1e-14)


def test_linearized_working_point():
    """泵注入有出口的水槽：平衡水位與極點由手算的斜率求得。"""
    net = Net()
    pump = net.add(PUMP, "泵", {"max_head": 2, "transition": 0}, a=0, drive=12)
    tank = net.add(TANK, "槽", {"initial_level": 0.5, "signs": "+-+"}, q1=(pump, "q"))
    feed = net.add("sources.constant", "另外的進水", {"value": 0})
    hole = {"discharge": 1, "area": 1e-4 / math.sqrt(2 * G * 2 / 3), "transition": 0}
    valve = net.add(VALVE, "孔", hole, a=(tank, "p"))
    net.join(pump, b=(tank, "p"))
    net.join(tank, q2=(valve, "q"), q3=(feed, "y"))
    result = linearize(net.model, "另外的進水", [(tank, "h")], equilibrium(net.model))
    # √(1 - h / 2) = √(h / (2 / 3))：h = 0.5，流量是 Q₀ √0.75。
    assert result.state_values == pytest.approx([0.5], rel=1e-8)
    q = 1e-4 * math.sqrt(0.75)
    slope = -q / (2 * (2 - 0.5)) - q / (2 * 0.5)
    assert result.system.a[0, 0] == pytest.approx(slope / 0.01, rel=1e-6)


def test_pump_ports_follow_the_drive():
    found = {}
    for drive in ("voltage", "speed", "ratio"):
        pump = Pump("泵", {"drive": drive})
        port = pump.input_ports[2]
        found[drive] = (port.name, port.unit, port.required, pump.port_mark("drive"))
    assert found == {
        "voltage": ("drive", "V", True, "電壓"),
        "speed": ("drive", "rad/s", True, "轉速"),
        "ratio": ("drive", "1", True, "比例"),
    }


# --- 泵的軸力矩 ---


def curves(p):
    """額定轉速時揚程與軸功率的曲線，由資料手冊的點以多項式擬合，不使用被測的算式。"""
    fit, most = np.polynomial.Polynomial.fit, p["max_flow"]
    head = fit([0, most / 2, most], [p["max_head"], p["half_head"] * p["max_head"], 0], 2)
    return head, fit([0, most], [p["shutoff_power"], p["full_power"]], 1)


def random_pump(rng):
    head, most = rng.uniform(1, 30), 10 ** rng.uniform(-5, -2)
    density = rng.uniform(700, 1300)
    size = density * G * head * most
    return {
        "max_head": head,
        "max_flow": most,
        "half_head": rng.uniform(0.55, 0.75),
        "density": density,
        "rated_speed": rng.uniform(100, 700),
        "shutoff_power": size * rng.uniform(0.02, 0.7),
        "full_power": size * rng.uniform(0.02, 1.5),
        "torque": True,
        "drive": "speed",
        "transition": 0,
    }


def test_torque_at_the_datasheet_points():
    """額定轉速：力矩乘以角速度等於填入的軸功率，中間以直線連接。"""
    params = {"half_head": 0.6, "shutoff_power": 2.5, "full_power": 4.5, "rated_speed": 250}
    pump = Pump("泵", {"torque": True, "drive": "speed", "transition": 0, **params})
    shutoff = 3 * 1000 * G
    for pressure, power in ((shutoff, 2.5), (0.6 * shutoff, 3.5), (0, 4.5)):
        _, torque = pump.outputs(0.0, (0.0, pressure, 250.0), NONE, NONE)
        assert torque * 250 == pytest.approx(power, rel=1e-12)


@pytest.mark.parametrize("ratio", [0.2, 0.7, 1.3])
def test_power_follows_the_cube_of_the_speed(ratio):
    pump = Pump("泵", {"torque": True, "drive": "speed", "half_head": 0.6, "transition": 0})
    for pressure in (0, 5e3, 1.5e4, 2.9e4):
        rated = pump.outputs(0.0, (0.0, pressure, 300.0), NONE, NONE)[1] * 300
        speed = 300 * ratio
        torque = pump.outputs(0.0, (0.0, pressure * ratio**2, speed), NONE, NONE)[1]
        assert torque * speed == pytest.approx(rated * ratio**3, rel=1e-12)


def test_torque_does_not_depend_on_how_the_speed_is_given():
    found = []
    for drive, value in (("voltage", 9.0), ("speed", 225.0), ("ratio", 0.75)):
        pump = Pump("泵", {"torque": True, "drive": drive})
        found.append(pump.outputs(0.0, (0.0, 1e4, value), NONE, NONE))
        assert found[-1][0] == flow(Pump("泵", {"drive": drive}), 0.0, 1e4, value)
    assert found[0] == pytest.approx(found[1], rel=1e-13)
    assert found[2] == pytest.approx(found[1], rel=1e-13)


def test_water_never_gets_more_power_than_the_shaft_gives():
    """隨機的參數：以細格點檢查曲線，決定應該接受或拒絕；接受時任何工作點的效率都不超過 1。"""
    rng = np.random.default_rng(7)
    counts = {True: 0, False: 0}
    for _ in range(300):
        params = random_pump(rng)
        head, power = curves(params)
        weight, most = params["density"] * G, params["max_flow"]
        q = np.linspace(0, most, 20001)
        margin = np.min(power(q) - weight * head(q) * q) / (weight * params["max_head"] * most)
        if abs(margin) < 1e-6:
            continue
        counts[bool(margin > 0)] += 1
        if margin < 0:
            with pytest.raises(LabControlError, match="軸功率太小") as caught:
                Pump("泵", params)
            assert "軸功率" in caught.value.fix
            Pump("泵", {**params, "torque": False})  # 沒有輸出力矩時不使用軸功率
            continue
        params["line_loss"] = rng.uniform(0, 1) * params["max_head"]
        pump = Pump("泵", params)
        for _ in range(20):
            ratio = rng.uniform(0.05, 1.5)
            speed = ratio * params["rated_speed"]
            pressure = rng.uniform(-0.5, 1.5) * weight * params["max_head"] * ratio**2
            found, torque = pump.outputs(0.0, (0.0, pressure, speed), NONE, NONE)
            assert torque > 0
            if found > 0:
                gained = weight * ratio**2 * head(found / ratio) * found
                assert torque * speed >= gained * (1 - 1e-9)
    assert min(counts.values()) > 50


def test_torque_outside_the_curve():
    """逆流、超過最大流量、停止與反轉：力矩停在曲線的端點，不外插。"""
    params = {"torque": True, "drive": "ratio", "rated_speed": 200, "transition": 0}
    pump = Pump("泵", params)
    shutoff = 3 * 1000 * G

    def torque(pressure, ratio, block=pump):
        return block.outputs(0.0, (0.0, pressure, ratio), NONE, NONE)

    back, held = torque(2 * shutoff, 0.5)
    assert back < 0 and held == pytest.approx(0.25 * 2 / 200, rel=1e-13)
    pushed, held = torque(-shutoff, 0.5)
    assert pushed > 0.5e-4 and held == pytest.approx(0.25 * 4 / 200, rel=1e-13)
    one_way = Pump("泵", {**params, "check_valve": True})
    assert torque(2 * shutoff, 0.5, one_way) == pytest.approx((0, 0.25 * 2 / 200), rel=1e-13)
    assert torque(shutoff, 0.0)[1] == 0
    reverse = torque(shutoff, -0.5)
    assert reverse[0] == torque(shutoff, 0.0)[0]
    assert reverse[1] == pytest.approx(-0.25 * 2 / 200, rel=1e-13)  # 阻擋反轉


def test_places_where_the_torque_changes():
    """沒有逆止閥時，力矩在流量是 0 的位置有轉折。"""
    pump = Pump("泵", {"torque": True, **RATIO})
    found = pump.zero_crossings(0.0, (0.0, 1500 * G, 0.5), NONE, NONE)
    assert found.tolist() == pytest.approx([0.5, -0.25], rel=1e-14)


MOTOR = {"resistance": 1.5, "inductance": 2e-3, "constant": 0.036, "inertia": 2e-5}


def driven(params, volts=12.0, motor=MOTOR):
    """馬達直接帶動泵：轉速接到泵，軸的力矩接回馬達。``volts`` 也可以是步階的參數。"""
    net = Net()
    if isinstance(volts, dict):
        volts = (net.add("sources.step", "電壓", volts), "y")
    pump = net.add(PUMP, "泵", {"torque": True, "drive": "speed", **params})
    shaft = net.add("motors.dc_motor", "馬達", motor, v=volts, t1=(pump, "t"))
    net.join(pump, drive=(shaft, "w"))
    return net, pump, shaft


def test_motor_against_a_closed_outlet_by_hand():
    """出口關閉：K (V - K ω) / R = P₀ ω² / ω₀³，轉速是二次方程式的正根。"""
    net, pump, shaft = driven({"check_valve": True, "shutoff_power": 2.2})
    net.join(pump, a=0, b=1e5)
    _, w, i, q, t = net.run(
        (shaft, "w"), (shaft, "i"), (pump, "q"), (pump, "t"), stop=1.5, step="0.0005"
    )
    a, b, c = 2.2 / 300**3, 0.036**2 / 1.5, 0.036 * 12 / 1.5
    speed = (-b + math.sqrt(b * b + 4 * a * c)) / (2 * a)
    assert 280 < speed < 330
    assert w[-1] == pytest.approx(speed, rel=1e-9)
    assert t[-1] == pytest.approx(a * speed**2, rel=1e-9)
    assert i[-1] == pytest.approx(a * speed**2 / 0.036, rel=1e-9)
    assert not q.any()


@pytest.mark.parametrize("solver", SOLVERS)
def test_motor_and_pump_settle_where_the_curves_cross(solver):
    """送到高 1 m：馬達的力矩－轉速直線與泵需要的力矩的交點，以數值解求得。"""
    params = {
        "half_head": 0.65,
        "line_loss": 0.6,
        "rise": 1.0,
        "transition": 0,
        "max_head": 3.0,
        "max_flow": 1e-4,
        "shutoff_power": 2.0,
        "full_power": 4.0,
    }
    head, power = curves(params)

    def working(speed):
        s = speed / 300
        q = brentq(lambda q: s * s * head(q / s) - 1 - 0.6 * (q / 1e-4) ** 2, 0, 3e-4, xtol=1e-18)
        return q, s**3 * power(q / s) / speed

    exact = brentq(lambda w: 0.036 * (12 - 0.036 * w) / 1.5 - working(w)[1], 200, 333, rtol=1e-13)
    net, pump, shaft = driven(params)
    net.join(pump, a=0)
    options = tight(solver)
    _, w, q, t = net.run(
        (shaft, "w"), (pump, "q"), (pump, "t"), stop=1.5, step="0.0005", solver=solver, **options
    )
    assert w[-1] == pytest.approx(exact, rel=1e-7)
    assert (q[-1], t[-1]) == pytest.approx(working(exact), rel=1e-6)


def test_motor_pump_and_tank_match_an_independent_integration():
    """馬達帶動泵注滿水槽，中途斷電後水流回：和 SciPy 比對，電能等於各項能量的總和。"""
    params = {"half_head": 0.75, "transition": 1, "shutoff_power": 1.5, "full_power": 3.5}
    step = {"initial_value": 12, "final_value": 0, "step_time": 6}
    net, pump, shaft = driven(params, step)
    tank = net.add(TANK, "槽", {"area": 4e-4, "signs": "+", "height": 5}, q1=(pump, "q"))
    net.join(pump, a=0, b=(tank, "p"))
    refs = [(shaft, "w"), (shaft, "i"), (tank, "h"), (pump, "q"), (pump, "t")]
    options = {"rtol": 1e-10, "atol": 1e-12}
    t, w, i, h, q, load = net.run(*refs, stop=12, step="0.002", solver="dop853", **options)

    def slope(volts):
        def rate(_, y):
            speed, current, level = y
            s = max(speed, 0) / 300
            lift = s * s - level / 3
            x = lift / (lift**2 + (1 / (3000 * G)) ** 2) ** 0.25  # 拋物線的泵
            torque = s * s * (1.5 + 2 * min(max(x / s, 0), 1)) / 300 if s > 0 else 0
            return [
                (0.036 * current - torque) / 2e-5,
                (volts - 1.5 * current - 0.036 * speed) / 2e-3,
                x * 1e-4 / 4e-4,
            ]

        return rate

    y = [0.0, 0.0, 0.0]
    for volts, when in ((12, 6), (0, 12)):
        y = solve_ivp(slope(volts), (0, 6), y, "LSODA", rtol=1e-10, atol=1e-13).y[:, -1]
        at = np.flatnonzero(np.isclose(t, when))[0]
        assert (w[at], i[at], h[at]) == pytest.approx(tuple(y), abs=1e-5)
    assert q[t < 6].min() >= 0 > q[t > 7].max()
    on = (t >= 0.5) & (t < 6)  # 起動的電流變化很快，紀錄的間隔不足以積分

    def total(power):
        return np.trapezoid(power[on], t[on])

    stored = 0.5 * 2e-5 * w[on] ** 2 + 0.5 * 2e-3 * i[on] ** 2
    work = total(load * w)
    assert total(12 * i) == pytest.approx(
        total(1.5 * i**2) + work + stored[-1] - stored[0], rel=1e-6
    )
    assert work > 0.5 * 1000 * G * 4e-4 * (h[on][-1] ** 2 - h[on][0] ** 2) > 0  # 水的位能


def test_torque_port_is_optional():
    assert [p.name for p in Pump("泵").output_ports] == ["q"]
    pump = Pump("泵", {"torque": True})
    assert [(p.name, p.unit) for p in pump.output_ports] == [("q", "m**3/s"), ("t", "N*m")]
    assert [pump.port_mark(x) for x in ("a", "b", "drive", "q", "t")] == [
        "a",
        "b",
        "電壓",
        "q",
        "T",
    ]
    assert Pump("泵").port_mark("q") == ""


def test_power_can_be_changed_while_running():
    pump = Pump("泵", {"torque": True, "drive": "ratio", "transition": 0})
    pump.tune({"full_power": 6.0})
    assert pump.outputs(0.0, (0.0, 0.0, 1.0), NONE, NONE)[1] == pytest.approx(6 / 300)
    with pytest.raises(LabControlError, match="軸功率太小"):
        pump.tune({"full_power": 0.01, "shutoff_power": 0.01})
    assert pump.outputs(0.0, (0.0, 0.0, 1.0), NONE, NONE)[1] == pytest.approx(6 / 300)


# --- 線性化與既有的範例 ---


@pytest.mark.parametrize("kind", [VALVE, PIPE])
def test_linearized_at_equal_levels(kind):
    """壓差是 0 的平衡點：斜率是有限的，水位差的極點和手算相同。"""
    net, one, two, pipe = exchange(0.02, 0.05, (0.4, 0.4), kind=kind)
    net.model.set_params(one, {"signs": "-+"})
    feed = net.add("sources.constant", "進水", {"value": 0})
    net.join(one, q2=(feed, "y"))
    result = linearize(net.model, "進水", [(one, "h")], equilibrium(net.model))
    if kind == VALVE:  # Cd a √(2 / ρ) / √Δp₀
        slope = 0.6e-4 * math.sqrt(2 / 1000) / math.sqrt(10)
    else:
        slope = math.pi * 0.01**4 / (128 * 1e-3 * 1)
    c = slope * 1000 * G
    matrix = np.array([[-c / 0.02, c / 0.02], [c / 0.05, -c / 0.05]])
    assert result.system.a == pytest.approx(matrix, rel=1e-6)
    assert result.system.b.ravel() == pytest.approx([50, 0], abs=1e-6)


def test_equilibrium_level_by_hand():
    """0.1 L/s 流過 Cd a = 0.6 cm² 的孔口：水位 (q / Cd a)² / 2g。"""
    net = Net()
    tank = net.add(TANK, "槽", {"initial_level": 0.5}, q1=1e-4)
    valve = net.add(VALVE, "孔", {"transition": 0.1}, a=(tank, "p"))
    net.join(tank, q2=(valve, "q"))
    result = linearize(net.model, [(valve, "q")], [(tank, "h")], equilibrium(net.model))
    level = (1e-4 / 0.6e-4) ** 2 / (2 * G)
    assert result.state_values[0] == pytest.approx(level, rel=1e-6)


@pytest.mark.parametrize(("transition", "start"), [(0, 0.3), (10, 0.0)])
def test_two_tank_design_starts_from_the_same_linear_system(transition, start):
    """希望下游水位 0.25 m，由程式求進水量：和 `examples/README.md` 列出的數值相同。

    有轉換壓差時，由空的水槽也能找到平衡點；它使流量少一點，結果相差在 0.01% 以內。
    """
    net = Net()
    feed = net.add("sources.constant", "進水", {"value": 0})
    tanks = {"area": 0.02, "initial_level": start}
    one, two = net.add(TANK, "上游", tanks, q1=(feed, "y")), net.add(TANK, "下游", tanks)
    sizes = [
        {"discharge": 1, "area": k / math.sqrt(2 * G), "transition": transition}
        for k in (2.5e-4, 2e-4)
    ]
    link = net.add(VALVE, "連通管", sizes[0], a=(one, "p"), b=(two, "p"))
    outlet = net.add(VALVE, "出口", sizes[1], a=(two, "p"))
    net.join(one, q2=(link, "q"))
    net.join(two, q1=(link, "q"), q2=(outlet, "q"))
    point = equilibrium(net.model, free={"進水": 0.0}, outputs={(two, "h"): 0.25})
    result = linearize(net.model, "進水", [(two, "h")], point)
    system, rel = result.system, 1e-4 if transition else 1e-6
    assert result.state_values == pytest.approx([0.41, 0.25], rel=rel)
    poles = sorted(np.linalg.eigvals(system.a).real)
    assert poles == pytest.approx([-0.0370305, -0.00421949], rel=max(rel, 2e-6))
    gain = -system.c @ np.linalg.solve(system.a, system.b)
    assert gain[0, 0] == pytest.approx(5000, rel=rel)


def test_same_result_as_the_two_tank_example():
    """以水槽與閥取代雙水槽範例的加減、乘除、積分與平方根，控制器不變。"""
    path = Path(__file__).parents[1] / "examples" / "two_tank_level.lcmodel"
    loaded = load_model(path, LIBRARY)

    def simulate():
        with Simulation(compile_model(loaded.model), loaded.settings.step) as simulation:
            simulation.run(loaded.settings.stop_time)
        records = simulation.result
        return [s.values for name in ("示波器", "流量波形") for s in records[name].series]

    before = simulate()
    net = Net()
    net.model = loaded.model
    ids = {node.name: node.id for node in net.model.nodes}
    kept = ("目標水位", "水位控制器", "另外的用水", "示波器", "流量波形")
    for name, block in ids.items():
        if name not in kept:
            net.model.remove(block)
    one = net.add(TANK, "上游水槽", {"area": 0.02}, q1=(ids["水位控制器"], "y"))
    two = net.add(TANK, "下游水槽", {"area": 0.02, "signs": "+--"})
    # k √h = Cd a √(2 g h)
    sizes = [
        {"discharge": 1, "area": k / math.sqrt(2 * G), "transition": 0} for k in (2.5e-4, 2e-4)
    ]
    link = net.add(VALVE, "連通管", sizes[0], a=(one, "p"), b=(two, "p"))
    outlet = net.add(VALVE, "出口", sizes[1], a=(two, "p"))
    net.join(one, q2=(link, "q"))
    net.join(two, q1=(link, "q"), q2=(outlet, "q"), q3=(ids["另外的用水"], "y"))
    net.join(ids["水位控制器"], measurement=(two, "h"))
    net.join(ids["示波器"], u2=(two, "h"), u3=(one, "h"))
    net.join(ids["流量波形"], u2=(link, "q"))
    found = net.model.check().problems  # 範例的控制器增益沒有單位
    assert [p.severity for p in found] == [Severity.HINT]
    for old, new, size in zip(before, simulate(), [1, 1, 1, 1e-4, 1e-4, 1e-4], strict=True):
        assert new == pytest.approx(old, abs=1e-9 * size)


# --- 參數、埠與存檔 ---


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Tank, {"area": 0}, "截面積"),
        (Tank, {"height": -1}, "高度"),
        (Tank, {"initial_level": -0.1}, "初始水位"),
        (Tank, {"signs": "+ "}, "正負號"),
        (Tank, {"density": Quantity(1, "kg")}, "密度"),
        (Pipe, {"length": 0}, "長度"),
        (Pipe, {"diameter": 0}, "內徑"),
        (Pipe, {"roughness": -1e-6}, "粗糙度"),
        (Pipe, {"roughness": 6e-4}, "5%"),
        (Pipe, {"viscosity": 0}, "黏度"),
        (Valve, {"area": 0}, "開口面積"),
        (Valve, {"kv": 0}, "Kv"),
        (Valve, {"transition": -1}, "轉換壓差"),
        (Valve, {"discharge": math.nan}, "流量係數"),
        (Pump, {"max_head": 0}, "最大揚程"),
        (Pump, {"max_flow": 0}, "最大流量"),
        (Pump, {"rated_voltage": 0}, "額定電壓"),
        (Pump, {"rated_speed": -1}, "額定轉速"),
        (Pump, {"half_head": 0.5}, "一半流量時的揚程比例"),
        (Pump, {"half_head": 0.8}, "一半流量時的揚程比例"),
        (Pump, {"line_loss": -0.1}, "管路的損失"),
        (Pump, {"shutoff_power": 0}, "流量是 0 時的軸功率"),
        (Pump, {"full_power": -1}, "最大流量時的軸功率"),
        (Pump, {"torque": True, "max_head": 30}, "軸功率太小"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_initial_level_above_the_rim():
    net = Net()
    net.add(TANK, "槽", {"initial_level": 1.2}, q1=0.0, q2=0.0)
    with pytest.raises(LabControlError, match="初始水位") as caught:
        net.run(stop=1)
    assert caught.value.block == "槽" and "高度" in caught.value.fix


def test_ports_and_marks():
    tank = Tank("槽", {"signs": "+--"})
    assert [tank.port_mark(p.name) for p in tank.input_ports] == ["+", "−", "−"]
    assert [tank.port_mark(p.name) for p in tank.output_ports] == [
        "p",
        "h",
        "溢流",
        "不足",
    ]
    groups = [(g.outputs, g.inputs) for g in tank.output_groups]
    assert groups == [((0, 1), ()), ((2, 3), (0, 1, 2))]
    assert not Tank("槽", {"signs": ""}).input_ports
    assert [Valve("閥").port_mark(x) for x in ("a", "b", "opening", "q")] == [
        "a",
        "b",
        "開度",
        "",
    ]
    for kind in (Pipe, Valve, Pump):  # 表壓須寫在名稱中，單位檢查無法分辨絕對壓力
        assert all("表壓" in p.label for p in kind("甲").input_ports[:2])
    net = Net()
    pipe = net.add(PIPE, "管")
    found = [p for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert [(p.block_id, p.error.port) for p in found] == [(pipe, "a")]


def test_level_connected_to_a_pressure_port_is_rejected():
    net = Net()
    tank = net.add(TANK, "槽", {"signs": ""})
    valve = net.add(VALVE, "閥")
    with pytest.raises(LabControlError, match="單位"):
        net.join(valve, a=(tank, "h"))
        compile_model(net.model)


def test_parameters_can_be_changed_while_running():
    """執行中把高度降到水位以下：超出的水立刻流掉；截面積改變時水位不變。"""
    net = Net()
    tank = net.add(TANK, "槽", {"signs": "+", "initial_level": 0.5}, q1=1e-3)

    def then(simulation):
        simulation.tune(tank, {"height": 0.55, "area": 0.02})

    refs = [(tank, "h"), (tank, "overflow")]
    t, h, over = net.run(*refs, stop=1, step="0.1", then=then)
    assert h[t <= 1][-1] == pytest.approx(0.6)
    assert h[-1] == 0.55 and over[-1] == 1e-3
    pipe = Pipe("管")
    before = flow(pipe, 1e3)
    with pytest.raises(LabControlError):
        pipe.tune({"diameter": 1e-6})
    assert flow(pipe, 1e3) == before


def test_file_round_trip_gives_the_same_result():
    net, one, two, pipe = exchange(0.02, 0.05, (0.9, 0.1), link={"rise": 0.1}, kind=PIPE)
    refs = [(one, "h"), (two, "h"), (pipe, "q")]
    before = net.run(*refs, stop=20, step="0.1")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=20, step="0.1"), before)


def test_flow_through_the_outlet_equals_the_lost_volume():
    net = Net()
    tank = net.add(TANK, "槽", {"signs": "-", "initial_level": 0.7})
    valve = net.add(VALVE, "閥", {"sizing": "kv", "kv": 0.8}, a=(tank, "p"), opening=0.5)
    net.join(tank, q1=(valve, "q"))
    t, h, q = net.run((tank, "h"), (valve, "q"), stop=60, step="0.05")
    assert cumulative_simpson(q, x=t, initial=0) == pytest.approx(0.01 * (0.7 - h), abs=1e-10)
