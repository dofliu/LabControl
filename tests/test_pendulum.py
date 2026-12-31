"""單擺，以及滑車與單擺。

預期值由橢圓函數、解析解或 SciPy 獨立積分取得，不使用被測的算式：獨立積分直接解聯立方程式，
不使用消去後的等效質量。"""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import ellipj, ellipk
from test_mechanical import INERTIA, SOLVERS, Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.blocks.pendulum import CartPendulum, Pendulum
from labcontrol.core.errors import LabControlError
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize, operating_point
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
PENDULUM, CART = "labcontrol.mechanical.pendulum", "labcontrol.mechanical.cart_pendulum"
G = 9.80665
READINGS = ("x", "v", "angle", "w")
zeros = pytest.mark.parametrize("zero", ["down", "up"])


def swing(net=None, name="擺", params=None, **inputs):
    net = net or Net()
    return net, net.add(PENDULUM, name, params, **inputs)


# --- 單擺 ---


@pytest.mark.parametrize("inertia", [0.0, 0.7 * 0.8**2 / 12])
def test_small_swings_have_the_hand_calculated_period(inertia):
    """點質量是 2π√(l/g)；一端懸掛的均勻桿子（全長 0.8 m）是 2π√(2L/3g)。"""
    net, block = swing(
        params={"mass": 0.7, "length": 0.4, "inertia": inertia, "initial_angle": 1e-4}
    )
    exact = 2 * math.pi * math.sqrt((2 * 0.8 / 3 if inertia else 0.4) / G)
    t, angle = net.run((block, "angle"), stop=4, solver="dop853", rtol=1e-11, atol=1e-16)
    assert angle == pytest.approx(1e-4 * np.cos(2 * math.pi * t / exact), abs=1e-11)


@zeros
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("degrees", [30, 90, 170])
def test_large_swings_follow_the_elliptic_functions(zero, solver, degrees):
    """由靜止放開：sin(θ/2) = k cd(√(g/l) t, k)，k = sin(θ₀/2)。"""
    first, length = math.radians(degrees), 0.5
    shift = math.pi if zero == "up" else 0.0
    net, block = swing(params={"length": length, "zero": zero, "initial_angle": first - shift})
    step = "0.0002" if solver == "euler" else "0.002"
    stop = 1 if solver == "euler" else 3
    t, angle, w = net.run(
        (block, "angle"), (block, "w"), stop=stop, step=step, solver=solver, **tight(solver)
    )
    rate, k = math.sqrt(G / length), math.sin(first / 2)
    sn, cn, dn, _ = ellipj(rate * t, k**2)
    near = 2e-2 if solver == "euler" else 1e-6
    assert angle + shift == pytest.approx(2 * np.arcsin(k * cn / dn), abs=near)
    # d/dt 2 asin(k cd) = −2 k k'² ω₀ sn / dn² / √(1 − k² cd²)，化簡後是 −2 k k' ω₀ sn / dn
    assert w == pytest.approx(-2 * k * math.sqrt(1 - k**2) * rate * sn / dn, abs=5 * near)


def test_large_swing_period():
    """90° 時的週期是 4 K(k) √(l/g)，比小角度長 18%；擺長選成週期剛好是 1.2 s。"""
    assert 4 * ellipk(0.5) / (2 * math.pi) == pytest.approx(1.18034, abs=1e-5)
    length = G * (1.2 / (4 * ellipk(0.5))) ** 2
    net, block = swing(params={"length": length, "initial_angle": Quantity(90, "deg")})
    refs = [(block, "angle"), (block, "w")]
    _, angle, w = net.run(*refs, stop="1.2", step="0.3", solver="dop853", **tight("dop853"))
    assert angle == pytest.approx(np.array([1, 0, -1, 0, 1]) * math.pi / 2, abs=1e-7)
    assert w[4] == pytest.approx(0, abs=1e-6)


def test_pendulum_that_goes_over_the_top_keeps_its_energy():
    """速度足夠時一直往同一個方向轉，角度持續累加。"""
    params = {"mass": 0.4, "length": 0.25, "inertia": 0.002, "initial_speed": 15}
    net, block = swing(params=params)
    _, angle, w = net.run((block, "angle"), (block, "w"), stop=3, solver="rk45", **tight("rk45"))
    assert np.all(w > 0) and angle[-1] > 4 * math.pi
    energy = (0.002 + 0.4 * 0.25**2) * w**2 / 2 - 0.4 * G * 0.25 * np.cos(angle)
    assert energy == pytest.approx(np.full(len(w), energy[0]), rel=1e-8)


@zeros
def test_driven_arm_follows_scipy(zero):
    """兩個有正負號的力矩、折算慣量、黏滯摩擦與角加速度輸出。"""
    m, length, j, added, c = 0.6, 0.35, 0.01, 0.03, 0.05
    net = Net()
    push = net.add("sources.sine", "驅動", {"amplitude": 3, "frequency": 0.8})
    _, block = swing(
        net,
        params={"mass": m, "length": length, "inertia": j, "zero": zero, "signs": "+-",
                "viscous": c, "initial_angle": 0.3, "initial_speed": -1, "acceleration": True},
        t1=(push, "y"), t2=0.4, added=added,
    )  # fmt: skip
    total, way = j + added + m * length**2, 1 if zero == "up" else -1

    def slope(s, y):
        torque = 3 * math.sin(2 * math.pi * 0.8 * s) - 0.4 - c * y[1]
        return [y[1], (torque + way * m * G * length * math.sin(y[0])) / total]

    refs = [(block, name) for name in ("angle", "w", "acceleration")]
    t, angle, w, a = net.run(*refs, stop=3, solver="rk45", **tight("rk45"))
    exact = solve_ivp(slope, (0, 3), [0.3, -1], "DOP853", t, rtol=1e-12, atol=1e-13).y
    assert angle == pytest.approx(exact[0], abs=1e-7) and w == pytest.approx(exact[1], abs=1e-6)
    assert a == pytest.approx([slope(*z)[1] for z in zip(t, exact.T, strict=True)], abs=1e-5)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
@pytest.mark.parametrize("side", [1, -1])
def test_dry_friction_holds_the_arm_until_the_hand_calculated_angle(solver, side):
    """重力的力矩 m g l sin θ 小於靜摩擦時停住，速度剛好是 0；大於時落下。"""
    size = 0.2 * G * 0.3
    limit = math.asin(0.25 / size)
    for angle, moves in ((limit - 1e-4, False), (limit + 1e-4, True)):
        params = {"static": 0.25, "kinetic": 0.2, "initial_angle": side * angle}
        net, block = swing(params=params)
        _, place, w = net.run((block, "angle"), (block, "w"), stop=1, solver=solver,
                              **tight(solver))  # fmt: skip
        if moves:
            assert abs(place[-1] - place[0]) > 0.01 and w[5] * side < 0
        else:
            assert np.all(place == place[0]) and np.all(w == 0)


@pytest.mark.parametrize(("solver", "near"), [("rk45", 1e-6), ("radau", 1e-6), ("rk4", 1e-3)])
def test_swings_die_out_under_dry_friction(solver, near):
    """每擺一次停一瞬間；半個週期內能量的損失是 動摩擦 × 經過的角度，最後停在不能再起動的角度。"""
    net, block = swing(params={"static": 0.06, "kinetic": 0.05, "initial_angle": 1.2})
    step = "0.001" if solver == "rk4" else "0.01"
    _, angle, w = net.run((block, "angle"), (block, "w"), stop=8, step=step, solver=solver,
                          **tight(solver))  # fmt: skip
    size = 0.2 * G * 0.3
    # 由能量逐次求出每個轉折的角度，不使用時間積分。
    turn, side = 1.2, 1
    while size * math.sin(turn) > 0.06:
        low, high = 0.0, turn
        if size * (1 - math.cos(turn)) <= 0.05 * turn:  # 回不到最低點
            low, high = -turn, 0.0
        for _ in range(80):
            middle = (low + high) / 2
            left = size * (math.cos(middle) - math.cos(turn)) - 0.05 * (turn + middle)
            low, high = (middle, high) if left > 0 else (low, middle)
        turn, side = low, -side
    assert w[-1] == 0 and angle[-1] == pytest.approx(side * turn, abs=near)


# --- 滑車與單擺 ---

BODY = {"mass": 0.8, "bob": 0.3, "length": 0.4, "inertia": 0.006}
M, B, L, J = BODY.values()


def exact_slope(
    zero="down", force=lambda s, y: 0.0, torque=lambda s, y: 0.0, added=0.0, held=False
):
    """直接解水平方向與轉軸的聯立方程式。``held`` 是滑車停住，只剩下擺。"""
    way = 1 if zero == "up" else -1

    def slope(s, y):
        _, v, angle, w = y
        sin, cos = math.sin(angle), math.cos(angle)
        turning = torque(s, y) + way * B * G * L * sin
        if held:
            return [0.0, 0.0, w, turning / (J + B * L**2)]
        left = [[M + B + added, B * L * cos], [B * L * cos, J + B * L**2]]
        a, spin = np.linalg.solve(left, [force(s, y) + B * L * w**2 * sin, turning])
        return [v, a, w, spin]

    return slope


def cart(net, params=None, **inputs):
    given = {**BODY, "signs": "", **(params or {})}
    block = net.add(CART, "吊車", given, **inputs)
    return block, [(block, name) for name in READINGS]


@zeros
@pytest.mark.parametrize("solver", SOLVERS)
def test_cart_and_pendulum_follow_scipy(zero, solver):
    """力、力矩、折算質量與兩種黏滯摩擦都有，和聯立方程式的獨立積分比對。"""
    net = Net()
    push = net.add("sources.sine", "推力", {"amplitude": 6, "frequency": 0.7})
    twist = net.add("sources.sine", "力矩", {"amplitude": 0.5, "frequency": 1.1, "phase": 1})
    start = {"initial_position": 0.2, "initial_speed": -0.5, "initial_angle": 0.6,
             "initial_angular_speed": 2.0}  # fmt: skip
    params = {**start, "zero": zero, "signs": "+-", "torques": "-+", "viscous": 0.9, "pivot": 0.02}
    _, refs = cart(net, params, f1=(push, "y"), f2=0.7, t1=(twist, "y"), t2=0.1, added=0.25)
    slope = exact_slope(
        zero,
        lambda s, y: 6 * math.sin(2 * math.pi * 0.7 * s) - 0.7 - 0.9 * y[1],
        lambda s, y: 0.1 - 0.5 * math.sin(2 * math.pi * 1.1 * s + 1) - 0.02 * y[3],
        added=0.25,
    )
    step, stop, near = {"euler": ("0.0002", 1, 2e-2), "rk4": ("0.002", 2, 1e-6)}.get(
        solver, ("0.01", 2, 1e-6)
    )
    t, *found = net.run(*refs, stop=stop, step=step, solver=solver, **tight(solver))
    exact = solve_ivp(slope, (0, stop), [0.2, -0.5, 0.6, 2.0], "DOP853", t, rtol=1e-11, atol=1e-13)
    assert np.array(found) == pytest.approx(exact.y, abs=near)


def energy_and_momentum(x, v, angle, w, zero):
    """由兩個質量的速度向量計算，不使用合併後的算式。"""
    height = L * np.cos(angle) * (1 if zero == "up" else -1)
    across, up = v + L * w * np.cos(angle), -L * w * np.sin(angle)
    kinetic = M * v**2 / 2 + B * (across**2 + up**2) / 2 + J * w**2 / 2
    return kinetic + B * G * height, M * v + B * across


@zeros
@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_energy_and_horizontal_momentum_are_conserved(zero, solver):
    net = Net()
    start = {"initial_speed": 0.4, "initial_angle": 1.3, "initial_angular_speed": -2}
    _, refs = cart(net, {**start, "zero": zero})
    t, *found = net.run(*refs, stop=4, step="0.002", solver=solver, **tight(solver))
    energy, momentum = energy_and_momentum(*found, zero)
    assert np.ptp(found[1]) > 0.5
    assert momentum == pytest.approx(np.full(len(t), momentum[0]), abs=1e-8)
    assert energy == pytest.approx(np.full(len(t), energy[0]), abs=1e-6)


def test_same_motion_with_either_zero():
    """直立的角度等於垂下的角度減 180°，兩種零點是同一個物體。"""
    results = []
    for zero, shift in (("down", 0), ("up", math.pi)):
        net = Net()
        # 由直立的位置看，擺往另一側偏，因此滑車的力與位置也相反。
        way = 1 if zero == "down" else -1
        _, refs = cart(
            net, {"zero": zero, "initial_angle": 2.0 - shift, "signs": "+"}, f1=2.0 * way
        )
        _, x, v, angle, w = net.run(*refs, stop=2, solver="rk45", **tight("rk45"))
        results.append(np.array([way * x, way * v, angle + shift, w]))
    assert results[0] == pytest.approx(results[1], abs=1e-7)


def test_crane_period_with_a_free_trolley():
    """滑車可以自由移動時，小角度的頻率是 √((M + m) g / (M l))，點質量。"""
    net = Net()
    _, refs = cart(net, {"inertia": 0, "initial_angle": 1e-4})
    rate = math.sqrt((M + B) * G / (M * L))
    t, x, _, angle, _ = net.run(*refs, stop=3, solver="dop853", rtol=1e-11, atol=1e-16)
    assert angle == pytest.approx(1e-4 * np.cos(rate * t), abs=1e-11)
    assert (M + B) * x + B * L * angle == pytest.approx(np.full(len(t), B * L * 1e-4), abs=1e-12)


def test_heavy_or_held_cart_equals_the_pendulum_alone():
    """滑車很重，或摩擦大到不會動時，擺和單擺模組相同；停住時滑車的速度剛好是 0。"""
    params = {"length": L, "inertia": J, "initial_angle": 2.5}
    net, block = swing(params={"mass": B, "viscous": 0.01, **params})
    _, alone = net.run((block, "angle"), stop=3, solver="rk45", **tight("rk45"))
    for change in ({"mass": 1e9}, {"static": 50, "kinetic": 50}):
        net = Net()
        _, refs = cart(net, {**params, "pivot": 0.01, **change})
        _, x, v, angle, _ = net.run(*refs, stop=3, solver="rk45", **tight("rk45"))
        assert angle == pytest.approx(alone, abs=1e-6)
        assert abs(x).max() < 1e-7
        assert "static" not in change or (np.all(x == 0) and np.all(v == 0))


def rubbing_motion(times, static, kinetic, start, force, zero):
    """滑車有乾摩擦時的分段積分：停住與兩個滑動的方向各自是平滑的方程式。"""
    still = exact_slope(zero, held=True)
    found, now, y, changes = np.empty((4, len(times))), 0.0, np.array(start, float), 0
    leaving = False  # 剛達到靜摩擦的上限，不必再比較大小

    def reaction(s, y):
        """滑車不動時，軌道以外的水平力：推力減去擺的水平慣性力。"""
        spin = still(s, y)[3]
        return force(s) - B * L * (spin * math.cos(y[2]) - y[3] ** 2 * math.sin(y[2]))

    while now < times[-1]:
        assert changes < 100
        push = reaction(now, y)
        way = np.sign(y[1]) if y[1] else (np.sign(push) if leaving or abs(push) >= static else 0)
        if way:
            slope = exact_slope(zero, lambda s, y, way=way: force(s) - way * kinetic)

            def over(s, y, way=way, since=now):
                return y[1] * way if s > since + 1e-7 else 1.0

        else:
            slope = still

            def over(s, y):
                return static - abs(reaction(s, y))

        over.terminal, over.direction = True, -1
        part = solve_ivp(slope, (now, times[-1]), y, "DOP853", rtol=1e-11, atol=1e-13,
                         events=over, dense_output=True, max_step=0.02)  # fmt: skip
        inside = (times >= now - 1e-11) & (times <= part.t[-1])
        if inside.any():
            found[:, inside] = part.sol(times[inside])
        now, y, leaving = part.t[-1], part.y[:, -1].copy(), not way
        y[1], changes = 0.0, changes + 1
    return found, changes


@zeros
@pytest.mark.parametrize(
    ("solver", "step", "near"),
    [("rk45", "0.01", 1e-5), ("radau", "0.01", 1e-5), ("rk4", "0.0005", 5e-3)],
)
def test_cart_with_dry_friction_follows_scipy(zero, solver, step, near):
    """擺的反作用使滑車反覆停住與滑動。"""
    net = Net()
    push = net.add("sources.sine", "推力", {"amplitude": 2.5, "frequency": 0.5})
    params = {"signs": "+", "static": 1.6, "kinetic": 1.1, "zero": zero, "initial_angle": 0.9}
    _, refs = cart(net, params, f1=(push, "y"))
    t, *found = net.run(*refs, stop=4, step=step, solver=solver, **tight(solver))
    exact, changes = rubbing_motion(
        t, 1.6, 1.1, [0, 0, 0.9, 0], lambda s: 2.5 * math.sin(math.pi * s), zero
    )
    assert changes >= 6 and np.any(found[1] == 0) and np.ptp(found[0]) > 0.02
    assert np.array(found) == pytest.approx(exact, abs=near)


def test_overshoot_correction_uses_the_mass_felt_by_the_cart():
    """垂下的點質量不妨礙滑車開始移動，因此減速度的下限是 動摩擦 ÷ 滑車的質量，不含擺。"""
    params = {**BODY, "inertia": 0, "static": 1.5, "kinetic": 1.0, "signs": "+"}
    block = CartPendulum("吊車", params)
    # 剛越過 0，推力剛好和動摩擦相抵，現在的加速度是 0。
    found = block.reset(0.0, (1.0, 0.0), np.array([0.3, -0.01, 0.0, 0.0]), np.array([1.0]))
    assert found == pytest.approx([0.3 + 0.01**2 * M / 2, 0, 0, -0.01 / L], abs=1e-15)


def test_outside_friction_equals_the_parameter():
    """外加的摩擦（例如煞車）和相同大小的參數，結果逐位元相同。"""
    results = []
    for params, inputs in (
        ({"static": 1, "kinetic": 1}, {}),
        ({"outside": True}, {"friction": 1.0}),
    ):
        net = Net()
        _, refs = cart(net, {"initial_angle": 1.5, **params}, **inputs)
        results.append(net.run(*refs, stop=2, solver="rk45"))
    assert np.array_equal(*results)


# --- 和範例比對 ---


def test_equals_the_example_built_from_basic_blocks():
    """把倒單擺範例的子系統換成這個模組，閉迴路的結果相同。"""
    path = Path(__file__).parents[1] / "examples" / "inverted_pendulum.lcmodel"
    results = []
    for replace in (False, True):
        net = Net()
        net.model = parse_model(path.read_text("utf-8"), LIBRARY).model
        ids = {node.name: node.id for node in net.model.nodes}
        inner = {n.name: n.id for n in net.model.inner(ids["倒單擺"]).nodes}
        outer = ids["倒單擺"]
        refs = [(outer, inner["推車位置"]), (outer, inner["擺角"])]
        if replace:
            block = net.add(CART, "新的擺", {
                "mass": 0.5, "bob": 0.2, "length": 0.3, "zero": "up", "viscous": 0.1,
                "gravity": 9.81, "initial_angle": 0.05,
            })  # fmt: skip
            net.join(block, f1=(ids["合力"], "y"))
            new = dict(zip(refs, [(block, "x"), (block, "angle")], strict=True))
            for link in list(net.model.connections):
                source = (link.source.block_id, link.source.port)
                if source in new:
                    net.model.disconnect(link.target)
                    net.model.connect(new[source], (link.target.block_id, link.target.port))
            net.model.remove(outer)
            refs = list(new.values())
        scope = ids["示波器"]
        with Simulation(compile_model(net.model), "0.002") as simulation:
            simulation.run("10")
        record = simulation.result["示波器"]
        assert record.block_id == scope
        results.append(np.array([series.values for series in record.series]))
    assert np.ptp(results[0][1]) > 0.1
    assert results[0] == pytest.approx(results[1], abs=1e-10)


# --- 線性化 ---


@zeros
@pytest.mark.parametrize("acceleration", [False, True])
def test_linearization_equals_the_hand_calculated_matrices(zero, acceleration):
    """點質量：x'' = (F − b v ∓ m g θ) / M，θ'' = (−F + b v ± (M + m) g θ) / (M l)。"""
    net = Net()
    push = net.add("sources.constant", "推力", {"value": 0.0})
    params = {
        "inertia": 0,
        "zero": zero,
        "signs": "+",
        "viscous": 0.2,
        "acceleration": acceleration,
    }
    block, refs = cart(net, params, f1=(push, "y"))
    way = 1 if zero == "up" else -1
    system = linearize(net.model, "推力", refs, operating_point(net.model, 0)).system
    a = [[0, 1, 0, 0], [0, -0.2 / M, -way * B * G / M, 0], [0, 0, 0, 1],
         [0, 0.2 / (M * L), way * (M + B) * G / (M * L), 0]]  # fmt: skip
    assert system.a == pytest.approx(np.array(a), abs=1e-6)
    assert np.ravel(system.b) == pytest.approx([0, 1 / M, 0, -1 / (M * L)], abs=1e-8)


def test_equilibrium_of_an_arm_under_a_constant_torque():
    """平衡時 T = m g l sin θ；切線的剛度是 m g l cos θ。"""
    net = Net()
    twist = net.add("sources.constant", "力矩", {"value": 0.3})
    _, block = swing(net, params={"signs": "+", "viscous": 0.05}, t1=(twist, "y"))
    result = linearize(net.model, "力矩", [(block, "angle")], equilibrium(net.model))
    size, total = 0.2 * G * 0.3, 0.2 * 0.09
    angle = math.asin(0.3 / size)
    assert result.state_values == pytest.approx([angle, 0], abs=1e-8)
    expected = [[0, 1], [-size * math.cos(angle) / total, -0.05 / total]]
    assert result.system.a == pytest.approx(np.array(expected), abs=1e-5)


# --- 埠、加速度與代數迴路 ---


def test_accelerations_agree_with_the_differences_of_the_speeds():
    net = Net()
    params = {"signs": "+", "torques": "+", "initial_angle": 1, "acceleration": True, "static": 0.2,
              "kinetic": 0.2}  # fmt: skip
    block, refs = cart(net, params, f1=3.0, t1=0.2)
    refs = [(block, n) for n in ("v", "w", "acceleration", "angular_acceleration")]
    _, v, w, a, spin = net.run(*refs, stop=1, step="0.001")
    assert v.min() >= 0
    assert a[1:-1] == pytest.approx((v[2:] - v[:-2]) / 0.002, abs=1e-3)
    assert spin[1:-1] == pytest.approx((w[2:] - w[:-2]) / 0.002, abs=1e-2)


def test_state_feedback_is_not_a_loop_but_acceleration_feedback_is():
    for port, loop in (("w", False), ("angular_acceleration", True)):
        net = Net()
        block, refs = cart(net, {"torques": "-", "acceleration": True, "initial_angle": 1})
        gain = net.add("math.gain", "回授", {"gain": 0.01}, u=(block, port))
        net.join(block, t1=(gain, "y"))
        if loop:
            with pytest.raises(CompileError, match="代數迴路"):
                compile_model(net.model)
        else:
            net.run(*refs, stop=0.1)


def test_ports_follow_the_parameters():
    plain = CartPendulum("甲")
    assert plain.input_ports == CartPendulum.spec.inputs
    assert Pendulum("乙").input_ports == Pendulum.spec.inputs
    assert not any(p.feedthrough for p in plain.input_ports)
    full = CartPendulum(
        "丙", {"signs": "+-", "torques": "-+", "outside": True, "acceleration": True}
    )
    names = ["f1", "f2", "t1", "t2", "added", "friction"]
    assert [p.name for p in full.input_ports] == names
    assert [full.port_mark(n) for n in names] == ["+", "−", "T−", "T+", "m", "Ff"]
    assert [full.port_mark(p.name) for p in full.output_ports] == [""] * 6
    assert all(p.feedthrough for p in full.input_ports)
    groups = [(g.outputs, g.inputs) for g in full.output_groups]
    assert groups == [((0, 1, 2, 3), ()), ((4, 5), (0, 1, 2, 3, 4, 5))]


# --- 參數、調整與存檔 ---


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Pendulum, {"mass": 0}, "擺的質量"),
        (Pendulum, {"length": 0}, "擺長"),
        (Pendulum, {"length": Quantity(1, "kg")}, "擺長"),
        (Pendulum, {"inertia": -1}, "對質心的轉動慣量"),
        (Pendulum, {"zero": "left"}, "角度的零點"),
        (Pendulum, {"signs": "*"}, r"正負號[\s\S]*例如 \+"),
        (Pendulum, {"static": 0.1, "kinetic": 0.2}, "靜摩擦力矩"),
        (CartPendulum, {"mass": 0}, "滑車的質量"),
        (CartPendulum, {"bob": math.nan}, "擺的質量"),
        (CartPendulum, {"torques": "+ -"}, "擺的力矩的正負號"),
        (CartPendulum, {"static": 0.1, "kinetic": 0.2}, "靜摩擦力"),
        (CartPendulum, {"pivot": -1}, "轉軸的黏滯係數"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


@pytest.mark.parametrize("port", ["added", "friction"])
def test_negative_sizes_are_refused(port):
    net = Net()
    block, refs = cart(net, {"outside": True, "torques": "+"}, t1=0.0,
                       **{"added": 0.0, "friction": 0.0, port: -0.5})  # fmt: skip
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run(*refs, stop=1)
    assert caught.value.block == "吊車" and caught.value.port == port


def test_infinite_force_is_reported_even_while_held():
    net = Net()
    ramp = net.add("sources.ramp", "斜坡", {"slope": 1, "start_time": 0.5})
    limit = net.add("math.product", "相除", {"operations": "*/"}, u1=0.0, u2=(ramp, "y"))
    _, refs = cart(net, {"signs": "+", "static": 5, "kinetic": 5}, f1=(limit, "y"))
    with pytest.raises(LabControlError), np.errstate(all="ignore"):
        net.run(*refs, stop=1)


@pytest.mark.parametrize("kind", ["單擺", "滑車與單擺"])
def test_tuning_keeps_the_motion_continuous(kind):
    """中途改變擺長與重力，之後和由當時的狀態重新開始的模型相同。"""
    change = {"length": 0.6, "gravity": 1.62}
    net = Net()
    if kind == "單擺":
        _, block = swing(net, params={"initial_angle": 1})
        names, start = ("angle", "w"), ("initial_angle", "initial_speed")
    else:
        block, _ = cart(net, {"initial_angle": 1})
        names = READINGS
        start = ("initial_position", "initial_speed", "initial_angle", "initial_angular_speed")
    refs = [(block, name) for name in names]
    _, *found = net.run(*refs, stop=1, then=lambda s: s.tune(block, change))
    found = np.array(found)
    middle = found.shape[1] // 2
    net.model.set_params(
        block, {**change, **dict(zip(start, found[:, middle].tolist(), strict=True))}
    )
    _, *again = net.run(*refs, stop=1)
    assert found[:, middle + 1 :][:, -100:] == pytest.approx(np.array(again)[:, -100:], abs=1e-12)


def test_arm_behind_a_gear():
    """馬達經減速機帶動手臂：馬達是慣量，手臂的力矩經齒輪傳回，和直接合成一個擺相同。"""
    ratio, rotor = 20, 1e-5
    net = Net()
    arm = net.add(PENDULUM, "手臂", {"signs": "+", "initial_angle": 0.5}, t1=0.2 * ratio / 10,
                  added=rotor * ratio**2)  # fmt: skip
    t, angle = net.run((arm, "angle"), stop=1, solver="rk45", **tight("rk45"))
    # 馬達側寫成一條方程式：重力由正弦函數與齒輪傳回。
    net = Net()
    motor = net.add(INERTIA, "馬達", {"inertia": rotor, "signs": "+-", "initial_angle": 10.0},
                    t1=0.2 / 10)  # fmt: skip
    gear = net.add("mechanical.gear", "齒輪", {"ratio": ratio, "load": 0.2 * 0.09},
                   w1=(motor, "w"), angle1=(motor, "angle"))  # fmt: skip
    sine = net.add("math.function", "正弦", {"function": "sin"}, u=(gear, "angle2"))
    weight = net.add("math.gain", "重力", {"gain": 0.2 * G * 0.3}, u=(sine, "y"))
    net.join(gear, t2=(weight, "y"))
    net.join(motor, t2=(gear, "t1"), added=(gear, "added"))
    _, same = net.run((gear, "angle2"), stop=1, solver="rk45", **tight("rk45"))
    assert np.ptp(angle) > 0.3 and angle == pytest.approx(same, abs=1e-6)


def test_file_round_trip_gives_the_same_result():
    net = Net()
    wave = net.add("sources.sine", "推力", {"amplitude": 4, "frequency": 0.7})
    params = {"signs": "+", "zero": "up", "static": 1, "kinetic": 0.5,
              "initial_angle": Quantity(5, "deg")}  # fmt: skip
    _, refs = cart(net, params, f1=(wave, "y"))
    before = net.run(*refs, stop=2)
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=2), before)
