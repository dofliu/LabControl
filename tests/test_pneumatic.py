"""氣壓缸、氣壓閥與方向閥。

預期值由解析解、手算、等熵流動的馬赫數公式或 SciPy 獨立積分取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.optimize import minimize_scalar
from test_mechanical import SOLVERS, Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.blocks.pneumatic import AirValve, Cylinder, DirectionalValve
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.linearization import equilibrium, linearize, operating_point

LIBRARY = load_library()
CYLINDER, VALVE, WAY = (f"pneumatic.{x}" for x in ("cylinder", "valve", "directional_valve"))
R, ATM = 287.05, 101325.0
NONE = np.zeros(0)
BIG, SMALL = math.pi * 0.032**2 / 4, math.pi * (0.032**2 - 0.012**2) / 4  # 預設的面積


def flow(params, a, b=ATM, opening=1.0):
    return AirValve("閥", params).outputs(0.0, (a, b, opening), NONE, NONE)[0]


def iso(c, b, high, low, temperature=293.15):
    """ISO 6358 的流量公式，依標準的寫法。"""
    ratio = low / high
    shape = 1.0 if ratio <= b else math.sqrt(1 - ((ratio - b) / (1 - b)) ** 2)
    return c * high * 1.185 * math.sqrt(293.15 / temperature) * shape


def nozzle(area, high, low, temperature=293.15):
    """等熵噴嘴：由壓力比求馬赫數，再由喉部的密度、音速與面積求流量。"""
    ratio = max(low / high, (2 / 2.4) ** 3.5)
    mach = math.sqrt(5 * (ratio ** (-1 / 3.5) - 1))
    throat = temperature / (1 + mach**2 / 5)
    density = high * ratio / (R * throat)
    return density * mach * math.sqrt(1.4 * R * throat) * area


# --- 閥 ---


@pytest.mark.parametrize("sizing", ["conductance", "area"])
def test_undefined_pressure_is_not_zero_flow(sizing):
    """NaN 要傳到引擎，才會指出來源。"""
    for a, b in ((math.nan, ATM), (5e5, math.nan)):
        assert math.isnan(flow({"sizing": sizing}, a, b))
    assert flow({"sizing": sizing}, ATM, ATM) == 0


def test_flow_formula_by_hand():
    """C 是 2 dm³/(s·bar)，上游絕對壓力 7 bar：阻塞時是 14 dm³/s 的標準狀態空氣，16.59 g/s。"""
    params = {"conductance": Quantity(2, "dm**3/(s*bar)"), "critical": 0.3, "transition": 0}
    assert flow(params, 7e5) == pytest.approx(16.59e-3, rel=1e-12)
    # 壓力比 0.65 在臨界值與 1 的中間：√(1 − 0.5²)
    assert flow(params, 4e5, 2.6e5) == pytest.approx(9.48e-3 * math.sqrt(0.75), rel=1e-12)
    assert flow(params, 2.6e5, 4e5) == -flow(params, 4e5, 2.6e5)
    hot = params | {"temperature": Quantity(100, "degC")}
    assert flow(hot, 7e5) == pytest.approx(16.59e-3 * math.sqrt(293.15 / 373.15), rel=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_ideal_nozzle_agrees_with_the_mach_number(seed):
    rng = np.random.default_rng(seed)
    area, factor = rng.uniform(1e-6, 1e-4), rng.uniform(0.5, 1)
    kelvin = rng.uniform(250, 400)
    params = {
        "sizing": "area",
        "area": area,
        "discharge": factor,
        "temperature": kelvin,
        "transition": 0,
    }
    for ratio in (0, 0.2, 0.52, 0.53, 0.7, 0.95, 0.9999):
        high = rng.uniform(1e5, 1e6)
        wanted = factor * nozzle(area, high, ratio * high, kelvin)
        assert flow(params, high, ratio * high) == pytest.approx(wanted, rel=1e-9)


def test_critical_pressure_ratio():
    """理想噴嘴在 0.5283 開始阻塞；空氣的阻塞流量約是 0.0404 A p / √T（教科書的數值）。"""
    params = {"sizing": "area", "area": 1e-5, "discharge": 1, "transition": 0}
    most = flow(params, 6e5, 0)
    assert most == pytest.approx(0.0404 * 1e-5 * 6e5 / math.sqrt(293.15), rel=1e-3)
    ideal = 0.528282
    for critical, sizing in ((ideal, "area"), (0.35, "conductance")):
        kind = params | {"sizing": sizing, "critical": critical}
        most = flow(kind, 6e5, 0)
        for ratio in (0.1, critical - 1e-6):
            assert flow(kind, 6e5, ratio * 6e5) == pytest.approx(most, rel=1e-12)
        assert flow(kind, 6e5, (critical + 0.02) * 6e5) < most * (1 - 1e-4)
    # 沒有限制時，等熵公式的最大值也在同一個壓力比。
    found = minimize_scalar(
        lambda r: -(r ** (2 / 1.4) - r ** (2.4 / 1.4)), bounds=(0.1, 0.9), method="bounded"
    )
    assert found.x == pytest.approx(ideal, abs=1e-4)


@pytest.mark.parametrize("sizing", ["conductance", "area"])
def test_small_pressure_differences(sizing):
    params = {"sizing": sizing, "transition": 100}
    exact = {"sizing": sizing, "transition": 0}
    p = 5e5
    assert flow(params, p, p) == 0
    slope = flow(params, p + 1e-3, p) / 1e-3
    assert flow(params, p + 1, p) == pytest.approx(slope, rel=1e-4)
    assert flow(params, p, p + 1) == pytest.approx(-slope, rel=1e-4)
    # 理想的公式和 √Δp 成正比，因此轉換後的斜率是 k / √100。
    assert slope == pytest.approx(flow(exact, p, p - 1) / 10, rel=1e-4)
    assert flow(params, p, p - 1000) == pytest.approx(0.9975 * flow(exact, p, p - 1000), rel=1e-4)
    drops = np.linspace(0, 5e5, 2001)
    flows = np.array([flow(params, p, p - d) for d in drops])
    assert np.all(np.diff(flows) >= 0) and np.diff(flows).max() < 0.1 * flows.max()


def test_opening_and_vacuum():
    full = flow({}, 7e5)
    assert [flow({}, 7e5, ATM, x) for x in (-1, 0, 0.25, 1, 3)] == pytest.approx(
        [0, 0, full / 4, full, full], abs=0
    )
    assert flow({}, 0, 0) == 0
    assert flow({}, ATM, 0) > 0
    for sizing in ("conductance", "area"):
        assert flow({"sizing": sizing}, 0.0, ATM) == -flow({"sizing": sizing}, ATM, 0.0)


def test_gauge_pressure_below_zero_is_rejected():
    for a, b, port in ((-5e3, ATM, "a"), (ATM, -5e3, "b")):
        net = Net()
        net.add(VALVE, "閥", a=a, b=b)
        with pytest.raises(LabControlError, match="絕對壓力") as caught:
            net.run(stop=1)
        assert caught.value.port == port and "101325" in caught.value.fix


# --- 固定的體積 ---


def still(params=None, x=0.0, **inputs):
    net = Net()
    block = net.add(CYLINDER, "缸", params, x=x, v=0.0, **inputs)
    return net, block


@pytest.mark.parametrize("solver", SOLVERS)
def test_charging_through_a_valve_has_an_exact_solution(solver):
    """ISO 6358 充氣：阻塞時壓力等速上升，之後壓力比是弦波的一段，在有限的時間充滿。"""
    c, b, supply = 4e-9, 0.4, 7e5
    net, block = still({"signs2": "", "dead1": 1e-4})
    params = {"conductance": c, "critical": b, "transition": 0 if solver != "radau" else 0.01}
    valve = net.add(VALVE, "閥", params, a=supply, b=(block, "p1"))
    net.join(block, q1_1=(valve, "q"))
    rate = R * 293.15 * c * 1.185 / 1e-4  # 壓力比每秒增加多少
    start = ATM / supply
    choked = (b - start) / rate
    end = choked + (1 - b) * math.pi / 2 / rate
    t, p, q = net.run((block, "p1"), (valve, "q"), stop=0.45, step="0.0005" if solver in ("euler", "rk4") else "0.002", solver=solver,
                      **tight(solver))  # fmt: skip
    angle = np.clip((t - choked) * rate / (1 - b), 0, math.pi / 2)
    ratio = np.where(t < choked, start + rate * t, b + (1 - b) * np.sin(angle))
    assert choked > 0.05 and end < 0.4
    assert p / supply == pytest.approx(ratio, abs=2e-3 if solver == "euler" else 3e-5)
    if solver != "euler":
        early = t < 0.9 * end
        assert (p / supply)[early] == pytest.approx(ratio[early], abs=1e-7)
    assert q[t < choked - 1e-3] == pytest.approx(c * supply * 1.185, rel=1e-6)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_choked_discharge_is_exponential(solver):
    """氣室 2 向真空排氣：一直阻塞，壓力以固定的時間常數衰減，不會低於 0。"""
    net, block = still({"signs1": "", "signs2": "-", "dead2": 2e-4, "initial_pressure2": 6e5}, 0.1)
    valve = net.add(VALVE, "閥", {"transition": 0}, a=(block, "p2"), b=0.0)
    net.join(block, q2_1=(valve, "q"))
    t, p, other = net.run((block, "p2"), (block, "p1"), stop=2, step="0.001", solver=solver,
                          **tight(solver))  # fmt: skip
    rate = R * 293.15 * 1e-8 * 1.185 / 2e-4
    assert rate * t[-1] > 9
    assert p == pytest.approx(6e5 * np.exp(-rate * t), abs=0.1)
    assert np.all(p > 0) and np.all(other == ATM)


def test_volume_of_each_chamber():
    """相同的流量，壓力上升的速度和體積成反比；n 是 1.4 時快 1.4 倍。"""
    p = {"retracted": -0.05, "dead1": 3e-6, "dead2": 7e-6, "temperature": 300}
    for exponent in (1.0, 1.4):
        params = {**p, "exponent": exponent, "signs1": "+-", "signs2": "-"}
        net, block = still(params, x=-0.02, q1_1=3e-5, q1_2=1e-5, q2_1=1e-6)
        t, first, second = net.run((block, "p1"), (block, "p2"), stop=0.1)
        gain = exponent * R * 300
        assert first - ATM == pytest.approx(gain * 2e-5 * t / (3e-6 + BIG * 0.03), rel=1e-9)
        assert second - ATM == pytest.approx(-gain * 1e-6 * t / (7e-6 + SMALL * 0.07), rel=1e-9)


# --- 壓縮與力 ---


def moving(params, amplitude=0.045, rate=20.0):
    """活塞以弦波來回，位置是 0.05 + a sin(ωt)。"""
    net = Net()
    wave = {"amplitude": amplitude, "frequency": rate / math.tau, "bias": 0.05}
    x = net.add("sources.sine", "位置", wave)
    v = net.add(
        "sources.sine",
        "速度",
        {"amplitude": amplitude * rate, "frequency": rate / math.tau, "phase": math.pi / 2},
    )
    return net, net.add(CYLINDER, "缸", params, x=(x, "y"), v=(v, "y")), x


@pytest.mark.parametrize("exponent", [1.0, 1.25, 1.4])
@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_closed_chambers_follow_the_gas_law(solver, exponent):
    """封閉時 p Vⁿ 不變；n = 1 就是等溫壓縮的 Boyle 定律。"""
    start = {"initial_pressure1": 3e5, "initial_pressure2": 5e5}
    net, block, x = moving({**start, "signs1": "", "signs2": "", "exponent": exponent})
    refs = [(x, "y"), *((block, port) for port in ("p1", "p2", "f"))]
    _, x, p1, p2, f = net.run(*refs, stop=1, step="0.0005", solver=solver, **tight(solver))
    v1, v2 = 5e-6 + BIG * x, 5e-6 + SMALL * (0.1 - x)
    assert v1.max() / v1.min() > 5
    assert p1 == pytest.approx(3e5 * (v1[0] / v1) ** exponent, rel=1e-6)
    assert p2 == pytest.approx(5e5 * (v2[0] / v2) ** exponent, rel=1e-6)
    assert f == pytest.approx((p1 - ATM) * BIG - (p2 - ATM) * SMALL, abs=1e-8)


def test_isothermal_work_by_hand():
    """1 bar 的空氣壓縮到一半的體積是 2 bar，外界作的功是 p V ln 2。"""
    net = Net()
    ramp = net.add("sources.ramp", "位置", {"slope": -0.05, "initial_value": 0.1})
    params = {"signs1": "", "signs2": "", "rod": 0, "initial_pressure1": 1e5}
    params |= {"dead1": 1e-9, "initial_pressure2": 0.0}  # 沒有桿：大氣的力相消
    block = net.add(CYLINDER, "缸", params, x=(ramp, "y"), v=-0.05)
    t, f, p = net.run((block, "f"), (block, "p1"), stop=1, step="0.001")
    assert p[-1] == pytest.approx(2e5, rel=1e-4)
    work = cumulative_simpson(f * 0.05, x=t)[-1]
    assert work == pytest.approx(1e5 * BIG * 0.1 * math.log(2), rel=1e-4)


def test_force_by_hand():
    """6 bar 表壓、缸徑 32 mm：伸出 482.5 N，縮回時扣除 12 mm 的桿是 414.7 N。"""
    for first, second, wanted in ((7.01325e5, ATM, 482.5), (ATM, 7.01325e5, -414.7)):
        params = {"initial_pressure1": first, "initial_pressure2": second}
        block = Cylinder("缸", params)
        state = block.initialize(None).continuous
        assert block.outputs(0.0, (None,) * 4, state, NONE)[0] == pytest.approx(wanted, abs=0.05)


# --- 完整的氣壓系統 ---

LOAD, FRICTION, SUPPLY = 5.0, 600.0, 7e5
FEED = {"conductance": 6e-9, "critical": 0.35, "exhaust": 0.5, "transition": 500}


def drive(command, *, mass=None, stops=True, cylinder=None, valve=None):
    """方向閥、氣壓缸、有黏滯摩擦的質量與兩端的擋塊。"""
    net = Net()
    signs = "+-" if stops else "+"
    params = {"mass": LOAD, "viscous": FRICTION, "signs": signs} | (mass or {})
    load = net.add("mechanical.mass", "負載", params)
    piston = net.add(CYLINDER, "缸", cylinder, x=(load, "x"), v=(load, "v"))
    way = net.add(WAY, "閥", FEED | (valve or {}), supply=SUPPLY, command=command,
                  p1=(piston, "p1"), p2=(piston, "p2"))  # fmt: skip
    net.join(piston, q1_1=(way, "q1"), q2_1=(way, "q2"))
    net.join(load, f1=(piston, "f"))
    if stops:
        stop = net.add("mechanical.stop", "擋塊", {"lower": 0, "upper": 0.1, "stiffness": 1e6,
                       "damping": 1e3}, a=(load, "x"), va=(load, "v"))  # fmt: skip
        net.join(load, f2=(stop, "f"))
    return net, load, piston, way


def motion(t, y, command):
    x, v, first, second = y
    pressures = [first, second]
    q = []
    for k, p in enumerate(pressures):
        feeding = (command > 0) == (k == 0)
        source, c = (SUPPLY, 6e-9) if feeding else (ATM, 3e-9)
        high, low = max(source, p), min(source, p)
        soft = math.sqrt((high - low) / math.hypot(high - low, 500))
        q.append(math.copysign(iso(c, 0.35, high, low) * soft * abs(command), source - p))
    force = (first - ATM) * BIG - (second - ATM) * SMALL
    volumes = 5e-6 + BIG * x, 5e-6 + SMALL * (0.1 - x)
    rates = [
        (R * 293.15 * q[k] - p * area * speed) / volumes[k]
        for k, (p, area, speed) in enumerate(((first, BIG, v), (second, SMALL, -v)))
    ]
    return [v, (force - FRICTION * v) / LOAD, *rates]


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
@pytest.mark.parametrize(("command", "start"), [(1.0, 0.0), (-0.6, 0.1)])
def test_stroke_matches_an_independent_integration(solver, command, start):
    net, load, piston, _ = drive(command, mass={"initial_position": start}, stops=False)
    refs = [(load, "x"), (load, "v"), (piston, "p1"), (piston, "p2")]
    stop = 0.15 if command > 0 else 0.2
    t, *found = net.run(*refs, stop=stop, step="0.0002", solver=solver, **tight(solver))
    exact = solve_ivp(motion, (0, stop), [start, 0, ATM, ATM], args=(command,), t_eval=t,
                      rtol=1e-11, atol=1e-10, method="DOP853")  # fmt: skip
    assert exact.success and 0.03 < abs(found[0][-1] - start) < 0.1
    for a, b, size in zip(found, exact.y, (0.1, 1, 1e6, 1e6), strict=True):
        assert a == pytest.approx(b, abs=1e-6 * size)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_air_mass_is_conserved_over_a_full_cycle(solver):
    """伸出、停在擋塊、縮回：兩個氣室的空氣（p V / R T）等於流進的流量積分。"""
    net, load, piston, way = drive(0.0)
    command = net.add("sources.step", "切換", {"initial_value": 1, "final_value": -1,
                      "step_time": 0.3})  # fmt: skip
    old = next(c for c in net.model.connections if c.target.port == "command")
    net.model.disconnect(old.target)
    net.join(way, command=(command, "y"))
    refs = [(load, "x"), (piston, "p1"), (piston, "p2")]
    refs += [(way, port) for port in ("q1", "q2", "used")]
    options = {} if solver == "rk4" else {"rtol": 1e-7, "atol": 1e-9}
    t, x, p1, p2, q1, q2, used = net.run(*refs, stop=0.9, step="0.0001" if solver == "rk4" else "0.0002", solver=solver, **options)
    middle = np.searchsorted(t, 0.3)
    assert x[middle] == pytest.approx(0.1, abs=1e-3) and x[-1] == pytest.approx(0, abs=1e-3)
    for p, q, volume in (
        (p1, q1, 5e-6 + BIG * x),
        (p2, q2, 5e-6 + SMALL * (0.1 - x)),
    ):
        mass = p * volume / (R * 293.15)
        flowed = np.concatenate([[0], np.cumsum(np.diff(t) * (q[1:] + q[:-1]) / 2)])
        assert np.ptp(mass) > 3e-4
        assert mass - mass[0] == pytest.approx(flowed, abs=4e-7)  # 切換的那一步，梯形積分有誤差
    assert used[t < 0.299] == pytest.approx(q1[t < 0.299], abs=0)
    assert used[t > 0.301] == pytest.approx(q2[t > 0.301], abs=0)


def test_exhaust_throttling_sets_the_speed():
    """排氣阻塞時，穩定的速度是 R T C ρ₀ / A₂，和負載無關（排氣節流的原理）。"""
    small = {"exhaust": 0.05, "conductance": 1e-8, "critical": 0.2}
    long = {"stroke": 2.0, "initial_pressure1": 7e5, "initial_pressure2": 8e5}
    wanted = R * 293.15 * 0.05 * 1e-8 * 1.185 / SMALL
    for friction in (50.0, 300.0):
        net, load, _, _ = drive(1.0, mass={"viscous": friction}, stops=False, cylinder=long,
                                valve=small)  # fmt: skip
        _, v = net.run((load, "v"), stop=10, step="0.001")
        assert v[-1] == pytest.approx(wanted, rel=2e-3)
    assert 0.06 < wanted < 0.08


def test_natural_frequency_of_the_air_spring():
    """封閉的氣室是彈簧，剛度 n (p₁A₁²/V₁ + p₂A₂²/V₂)。"""
    for exponent in (1.0, 1.4):
        # 兩側的力平衡：p₂ 使活塞的力是 0。
        first = 5e5
        second = ATM + (first - ATM) * BIG / SMALL
        net = Net()
        load = net.add("mechanical.mass", "負載", {"mass": 3, "initial_position": 0.04,
                                                     "signs": "++"}, f2=0.0)  # fmt: skip
        params = {"signs1": "", "signs2": "", "exponent": exponent,
                  "initial_pressure1": first, "initial_pressure2": second}  # fmt: skip
        piston = net.add(CYLINDER, "缸", params, x=(load, "x"), v=(load, "v"))
        net.join(load, f1=(piston, "f"))
        push = next(c.source for c in net.model.connections if c.target.port == "f2")
        result = linearize(net.model, [(push.block_id, "y")], [(load, "x")],
                           operating_point(net.model, 0))  # fmt: skip
        stiffness = exponent * (
            first * BIG**2 / (5e-6 + BIG * 0.04) + second * SMALL**2 / (5e-6 + SMALL * 0.06)
        )
        fastest = max(abs(np.linalg.eigvals(result.system.a).imag))
        assert fastest == pytest.approx(math.sqrt(stiffness / 3), rel=1e-6)


# --- 方向閥 ---


def test_directional_valve_connections():
    params = {**FEED, "transition": 0, "atmosphere": 9e4}
    block = DirectionalValve("閥", params)

    def at(command, first=3e5, second=5e5):
        return [float(x) for x in block.outputs(0.0, (SUPPLY, first, second, command), NONE, NONE)]

    into = iso(6e-9, 0.35, SUPPLY, 3e5)
    out = iso(3e-9, 0.35, 5e5, 9e4)
    assert at(1) == pytest.approx([into, -out, into], rel=1e-12)
    assert at(0.25) == pytest.approx([into / 4, -out / 4, into / 4], rel=1e-12)
    assert at(7) == at(1) and at(-7) == at(-1)
    into, out = iso(6e-9, 0.35, SUPPLY, 5e5), iso(3e-9, 0.35, 3e5, 9e4)
    assert at(-1) == pytest.approx([-out, into, into], rel=1e-12)
    assert at(0) == [0, 0, 0]
    # 排氣沒有阻塞時，和排氣端的大氣壓力有關。
    assert at(1, second=1.2e5)[1] == pytest.approx(-iso(3e-9, 0.35, 1.2e5, 9e4), rel=1e-12)
    # 氣室的壓力高於供氣時流回供氣端。
    assert at(1, first=9e5)[0] == pytest.approx(-iso(6e-9, 0.35, 9e5, SUPPLY), rel=1e-12)


def test_same_as_four_separate_valves():
    """方向閥等於兩個供氣閥與兩個排氣閥；多個流量以正負號接到同一個氣室。"""
    net, load, piston, _ = drive(1.0, stops=False)
    refs = [(load, "x"), (piston, "p1"), (piston, "p2")]
    before = net.run(*refs, stop=0.15, step="0.0005")
    net = Net()
    params = {"mass": LOAD, "viscous": FRICTION}
    load = net.add("mechanical.mass", "負載", params)
    signs = {"signs1": "+-", "signs2": "+-"}
    piston = net.add(CYLINDER, "缸", signs, x=(load, "x"), v=(load, "v"))
    net.join(load, f1=(piston, "f"))
    size = {"conductance": 6e-9, "critical": 0.35, "transition": 500}
    half = {**size, "conductance": 3e-9}
    for k, (feed, vent) in enumerate(((1.0, 0.0), (0.0, 1.0)), 1):
        chamber = (piston, f"p{k}")
        supply = net.add(VALVE, f"供氣 {k}", size, a=SUPPLY, b=chamber, opening=feed)
        exhaust = net.add(VALVE, f"排氣 {k}", half, a=chamber, opening=vent)
        net.join(piston, **{f"q{k}_1": (supply, "q"), f"q{k}_2": (exhaust, "q")})
    after = net.run((load, "x"), (piston, "p1"), (piston, "p2"), stop=0.15, step="0.0005")
    assert after == pytest.approx(before, rel=1e-12)


def test_places_where_the_valves_change():
    net = Net()
    ramp = net.add("sources.ramp", "命令", {"slope": 1, "initial_value": -1.55})
    way = net.add(WAY, "閥", supply=SUPPLY, p1=3e5, p2=3e5, command=(ramp, "y"))
    t, *_ = net.run((way, "q1"), stop=3, step="0.1", solver="rk45")
    for wanted in (0.55, 1.55, 2.55):
        assert min(abs(t - wanted)) < 1e-9
    net = Net()
    ramp = net.add("sources.ramp", "開度", {"slope": 1, "initial_value": -1.55})
    valve = net.add(VALVE, "閥", a=SUPPLY, opening=(ramp, "y"))
    t, *_ = net.run((valve, "q"), stop=3, step="0.1", solver="rk45")
    assert min(abs(t - 1.55)) < 1e-9 and min(abs(t - 2.55)) < 1e-9


# --- 行程的終點 ---


def test_leaving_the_stroke_is_explained():
    for command, start, chamber in ((1.0, 0.0, 2), (-1.0, 0.1, 1)):
        net, *_ = drive(command, mass={"initial_position": start}, stops=False)
        with pytest.raises(LabControlError, match=f"超出行程.*氣室 {chamber}") as caught:
            net.run(stop=3, step="0.001")
        assert caught.value.block == "缸" and "擋塊" in caught.value.fix


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_hitting_the_end_with_a_coarse_step(solver):
    """步長中間的試算超出行程時不會停止；停在擋塊後，力等於供氣壓力乘以面積。"""
    net, load, piston, _ = drive(1.0, valve={"conductance": 2e-8, "exhaust": 1.0, "transition": 5e3},
                                 mass={"mass": 2.0}, cylinder={"dead2": 2e-6})  # fmt: skip
    step = "0.0001" if solver == "rk4" else "0.05"
    _, x, f = net.run((load, "x"), (piston, "f"), stop=1, step=step, solver=solver)
    assert x.max() < 0.103 and x[-1] == pytest.approx(0.1, abs=1e-3)
    assert f[-1] == pytest.approx((SUPPLY - ATM) * BIG, rel=1e-3)


def test_trial_states_outside_the_range_stay_finite():
    """求解器的試算超出行程或壓力小於 0 時：體積不低於餘隙的一成，負的壓力視為真空。"""
    block = Cylinder("缸")
    state = np.array([3e5, 5e5])
    for x, chamber in ((0.2, 1), (-0.1, 0)):
        rate = block.derivatives(0.0, (1e-3, 1e-3, x, 0.0), state, NONE)[chamber]
        assert rate == pytest.approx(R * 293.15 * 1e-3 / 5e-7, rel=1e-12)
    assert flow({}, 5e5, -1e6) == flow({}, 5e5, 0.0)
    assert flow({}, -1e6, -2e6) == 0


def test_empty_chamber_is_explained():
    net, _ = still({"signs1": "-"}, q1_1=1e-4, q2_1=0.0)
    with pytest.raises(LabControlError, match="氣室 1 的空氣已經抽完") as caught:
        net.run(stop=5)
    assert caught.value.fix


# --- 參數、埠與存檔 ---


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Cylinder, {"bore": 0}, "缸徑"),
        (Cylinder, {"rod": 0.032}, "桿徑"),
        (Cylinder, {"rod": -0.001}, "桿徑"),
        (Cylinder, {"stroke": 0}, "行程"),
        (Cylinder, {"dead1": 0}, "餘隙"),
        (Cylinder, {"signs2": "+*"}, "氣室 2 的正負號"),
        (Cylinder, {"initial_pressure1": -1}, "初始壓力"),
        (Cylinder, {"exponent": 0.9}, "多變指數"),
        (Cylinder, {"exponent": 1.5}, "多變指數"),
        (Cylinder, {"temperature": 0}, "空氣溫度"),
        (Cylinder, {"temperature": Quantity(10, "delta_degC")}, "空氣溫度"),
        (AirValve, {"conductance": 0}, "聲速傳導係數"),
        (AirValve, {"critical": 1}, "臨界壓力比"),
        (AirValve, {"area": -1}, "開口面積"),
        (AirValve, {"discharge": math.nan}, "流量係數"),
        (DirectionalValve, {"transition": -1}, "轉換壓差"),
        (DirectionalValve, {"exhaust": 0}, "排氣的大小比例"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_ports_and_marks():
    block = Cylinder("缸", {"signs1": "+-", "signs2": "-"})
    marks = {p.name: block.port_mark(p.name) for p in block.input_ports}
    assert marks == {"q1_1": "1+", "q1_2": "1−", "q2_1": "2−", "x": "x", "v": "v"}
    assert not any(p.feedthrough for p in block.input_ports)  # 接成一圈不會是代數迴路
    assert [p.name for p in Cylinder("缸", {"signs1": "", "signs2": ""}).input_ports] == ["x", "v"]
    for kind in (Cylinder, AirValve, DirectionalValve):  # 和水槽的表壓以名稱分辨
        ports = (*kind("甲").input_ports, *kind("甲").output_ports)
        assert all("絕對壓力" in p.label for p in ports if p.unit == "Pa")
        assert all(kind("甲").port_mark(p.name) for p in ports if p.name != "q")
    net, *_ = drive(1.0)
    assert not [p for p in net.model.check().problems if p.severity is not Severity.HINT]


def test_liquid_flow_connected_to_a_chamber_is_rejected():
    net, block = still({"signs2": ""})
    pump = net.add("fluid.valve", "水閥", a=1e5)
    with pytest.raises(LabControlError, match="單位"):
        net.join(block, q1_1=(pump, "q"))
        net.run(stop=1)


def test_equilibrium_pressure_between_two_valves():
    """供氣與排氣各一個相同的閥：兩邊都阻塞時，中間的壓力和供氣相同的比例不存在；由手算求得。"""
    net, block = still({"signs1": "+-", "signs2": ""})
    size = {"critical": 0.5, "transition": 0}
    feed = net.add(VALVE, "供氣", size, a=9e5, b=(block, "p1"))
    vent = net.add(VALVE, "排氣", size, a=(block, "p1"))
    net.join(block, q1_1=(feed, "q"), q1_2=(vent, "q"))
    point = equilibrium(net.model)
    result = linearize(net.model, [(vent, "q")], [(block, "p1")], point)
    # 排氣阻塞：r = √(1 − (2r − 1)²)，解是 r = 4/5。
    assert result.state_values[0] == pytest.approx(7.2e5, rel=1e-6)


def test_parameters_can_be_changed_while_running():
    net, load, piston, way = drive(1.0)

    def then(simulation):
        simulation.tune(way, {"conductance": 1e-9})
        simulation.tune(piston, {"exponent": 1.4, "dead1": 9e-6})
        with pytest.raises(LabControlError, match="不能在執行中"):
            simulation.tune(piston, {"initial_pressure1": 2e5})

    _, x = net.run((load, "x"), stop=0.2, step="0.0005", then=then)
    assert np.isfinite(x).all()
    block = Cylinder("缸")
    with pytest.raises(LabControlError, match="桿徑"):
        block.tune({"bore": 0.01})
    assert block.params["bore"] == 0.032


def test_file_round_trip_gives_the_same_result():
    net, load, piston, way = drive(0.7)
    refs = [(load, "x"), (piston, "p2"), (way, "used")]
    before = net.run(*refs, stop=0.1, step="0.0005")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.1, step="0.0005"), before)
