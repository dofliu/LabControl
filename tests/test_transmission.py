"""齒輪、皮帶、齒條與螺桿，以及質量與慣量的外加摩擦。

預期值由解析解或 SciPy 獨立積分取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from test_mechanical import INERTIA, MASS, SOLVERS, Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.blocks.mechanical import Inertia
from labcontrol.blocks.transmission import Belt, Gear, Rack, Screw
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.linearization import linearize, operating_point
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
# 模組、參數、手算的「每 1 rad 的輸出量」，以及負載、速度與位置的埠。
KINDS = {
    "齒輪": (Gear, {"ratio": 4}, 0.25, "t2", "w2", "angle2"),
    "皮帶": (
        Belt,
        {"driver": Quantity(20, "mm"), "driven": Quantity(5, "cm")},
        0.4,
        "t2",
        "w2",
        "angle2",
    ),
    "齒條": (Rack, {"diameter": Quantity(60, "mm")}, 0.03, "f2", "v2", "x2"),
    "螺桿": (Screw, {"lead": Quantity(10, "mm")}, 0.01 / (2 * math.pi), "f2", "v2", "x2"),
}
kinds = pytest.mark.parametrize("kind", KINDS)
ways = pytest.mark.parametrize("way", [1, -1])


def drive(kind, way=1, *, load=0.0, efficiency=1.0, inertia=0.3, torque=None, body=None, **given):
    """輸入側的慣量加上傳動。``torque`` 是輸入側的驅動力矩；回傳各模組與手算的比例。"""
    block, params, k, port, speed, place = KINDS[kind]
    net = Net()
    outside = {"outside": True} if efficiency < 1 else {}
    motor = net.add(INERTIA, "馬達", {"inertia": inertia, "signs": "+-", **outside, **(body or {})})
    gear = net.add(
        block.spec.type_id,
        "傳動",
        {**params, "reversed": way < 0, "load": load, "efficiency": efficiency},
        w1=(motor, "w"),
        angle1=(motor, "angle"),
    )
    net.join(motor, t2=(gear, "t1"))
    if torque is not None:
        net.join(motor, t1=torque)
    if load:
        net.join(motor, added=(gear, "added"))
    if efficiency < 1:
        net.join(motor, friction=(gear, "friction"))
    if "force" in given:
        net.join(gear, **{port: given["force"]})
    return net, motor, gear, way * k, port, speed, place


# --- 理想的比例 ---


@kinds
@ways
@pytest.mark.parametrize("seed", range(3))
def test_ratio_and_power_balance(kind, way, seed):
    """速度、位置與力矩的比例和手算相同，沒有損失時輸入與輸出的功率相等。"""
    w, angle, load, mass = np.random.default_rng(seed).uniform(-9, 9, 4)
    block, params, k, *_ = KINDS[kind]
    gear = block("傳動", {**params, "reversed": way < 0, "load": abs(mass)})
    speed, place, back, added = gear.outputs(0.0, (w, angle, load), np.zeros(0), np.zeros(0))
    assert (speed, place, back) == pytest.approx((way * k * w, way * k * angle, way * k * load))
    assert back * w == pytest.approx(load * speed)
    # 動能相同：負載的動能等於折算慣量在輸入側的動能。
    assert added * w**2 == pytest.approx(abs(mass) * speed**2)


@kinds
@ways
@pytest.mark.parametrize("solver", SOLVERS)
def test_reflected_load_equals_one_equation(kind, way, solver):
    """馬達、傳動、負載的慣量、阻尼與固定的負載，和折算成一條方程式的解析解相同。"""
    k = KINDS[kind][2]
    j, load, c, force = 0.3, 0.5 / k**2, 0.4 / k**2, 0.7 / k  # 折算後的大小和馬達相近
    net, motor, gear, k, port, speed, place = drive(kind, way, load=load, torque=2.0)
    damper = net.add("mechanical.damper" if port == "f2" else "mechanical.rotary_damper", "阻尼",
                     {"damping": c}, a=(gear, speed))  # fmt: skip
    out = "f" if port == "f2" else "t"
    both = net.add("math.sum", "合計", None, u1=(damper, out), u2=force)
    net.join(gear, **{port: (both, "y")})
    refs = [(motor, "w"), (gear, speed), (gear, place)]
    t, w, v, x = net.run(*refs, stop=2, step="0.002", solver=solver, **tight(solver))
    total, damping, push = j + load * k**2, c * k**2, 2.0 - k * force
    rate = damping / total
    exact = push / damping * (1 - np.exp(-rate * t))
    moved = push / damping * (t - (1 - np.exp(-rate * t)) / rate)
    near = 5e-3 if solver == "euler" else 1e-7
    assert w == pytest.approx(exact, rel=near, abs=near)
    assert v == pytest.approx(k * exact, rel=near, abs=near * abs(k))
    assert x == pytest.approx(k * moved, rel=near, abs=near * abs(k))


@ways
@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_momentum_through_an_elastic_shaft(way, solver):
    """負載經彈性軸接在齒輪的輸出：折算到輸入側的角動量與總能量守恆。"""
    net, motor, gear, k, *_ = drive("齒輪", way, torque=0, body={"initial_speed": 3})
    wheel = net.add(INERTIA, "負載", {"inertia": 2})
    shaft = net.add("mechanical.torsion_spring", "軸", {"stiffness": 50},
                    a=(gear, "angle2"), b=(wheel, "angle"))  # fmt: skip
    net.join(gear, t2=(shaft, "t"))
    net.join(wheel, t1=(shaft, "t"))
    refs = [(motor, "w"), (wheel, "w"), (shaft, "t")]
    _, w, v, twist = net.run(*refs, stop=2, step="0.002", solver=solver, **tight(solver))
    assert np.ptp(v) > 0.1
    assert 0.3 * w + k * 2 * v == pytest.approx(0.9, abs=1e-9)
    energy = 0.3 * w**2 / 2 + 2 * v**2 / 2 + twist**2 / 50 / 2
    assert energy == pytest.approx(0.3 * 9 / 2, abs=1e-7)


# --- 效率 ---


@kinds
@ways
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("solver", SOLVERS)
def test_efficiency_in_both_directions_of_power(kind, way, side, solver):
    """帶動負載時力矩除以 η；負載帶動輸入側時乘以 2 − 1/η。運動方向與負載方向的四種組合。"""
    eta, j, load = 0.8, 0.3, 0.2 / KINDS[kind][2] ** 2
    force = 1.2 / KINDS[kind][2]
    for start in (5.0, -5.0):
        net, motor, gear, k, port, speed, _ = drive(
            kind, way, load=load, efficiency=eta, torque=0.1, force=side * force,
            body={"initial_speed": start},
        )  # fmt: skip
        ideal = k * side * force
        needed = ideal / eta if ideal * start > 0 else ideal * (2 - 1 / eta)
        rate = (0.1 - needed) / (j + load * k**2)
        t, w = net.run((motor, "w"), stop=0.5, solver=solver, **tight(solver))
        assert np.all(w * start > 0)  # 這段時間沒有反向
        assert w == pytest.approx(start + rate * t, abs=1e-8)


def test_measured_efficiency_at_constant_speed():
    """等速提升時，輸出功率除以輸入功率就是填入的效率。"""
    eta, weight = 0.35, 200.0
    k = KINDS["螺桿"][2]
    torque = k * weight / eta
    net, motor, gear, *_ = drive("螺桿", efficiency=eta, torque=torque, force=weight,
                                 body={"initial_speed": 10})  # fmt: skip
    _, w, v = net.run((motor, "w"), (gear, "v2"), stop=1)
    assert w == pytest.approx(np.full(101, 10.0), abs=1e-9)
    assert weight * v[-1] / (torque * w[-1]) == pytest.approx(eta)


@ways
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(("eta", "locked"), [(0.3, True), (0.5, True), (0.51, False), (0.9, False)])
def test_screw_locks_itself_below_half_efficiency(way, solver, eta, locked):
    """馬達沒有力矩時，效率不超過 0.5 的螺桿停住；超過時被負載推動，加速度和手算相同。"""
    weight, j = 800.0, 0.02
    net, motor, _, k, *_ = drive("螺桿", way, efficiency=eta, inertia=j, torque=0, force=weight)
    t, w = net.run((motor, "w"), stop=1, solver=solver, **tight(solver))
    if locked:
        assert not w.any()
    else:
        assert w == pytest.approx(-k * weight * (2 - 1 / eta) / j * t, abs=1e-8)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_torque_needed_to_start_lifting_and_lowering(solver):
    """停住的範圍：高於 k F / η 才會上升，低於 k F (2 − 1/η) 才會下降。"""
    eta, weight = 0.7, 500.0
    ideal = KINDS["螺桿"][2] * weight
    up, down = ideal / eta, ideal * (2 - 1 / eta)
    for torque, way in ((up + 1e-6, 1), (up - 1e-6, 0), (down + 1e-6, 0), (down - 1e-6, -1)):
        net, motor, *_ = drive("螺桿", efficiency=eta, torque=torque, force=weight)
        w = net.run((motor, "w"), stop=1, solver=solver)[1]
        assert np.sign(w[-1]) == way


@pytest.mark.parametrize("solver", SOLVERS)
def test_friction_that_grows_from_zero(solver):
    """由靜止開始，負載只有阻尼：一開始沒有摩擦，損失隨速度增加，和解析解相同。"""
    eta, c, j = 0.6, 3.0, 0.3
    for torque in (1.5, -1.5):
        net, motor, gear, k, *_ = drive("齒輪", efficiency=eta, torque=torque)
        damper = net.add("mechanical.rotary_damper", "阻尼", {"damping": c}, a=(gear, "w2"))
        net.join(gear, t2=(damper, "t"))
        t, w = net.run((motor, "w"), stop=2, step="0.002", solver=solver, **tight(solver))
        damping = c * k**2 / eta
        exact = torque / damping * (1 - np.exp(-damping * t / j))
        assert w == pytest.approx(exact, abs=5e-3 if solver == "euler" else 1e-7)


def lossy_drive(times, k, eta, j, torque, load_of):
    """以 SciPy 分段積分：每一段的方向固定，停住時等到力矩超出停住的範圍。"""
    now, state = 0.0, np.zeros(2)
    found, changes = np.empty((2, len(times))), 0

    def net_torque(t, y, way):
        load = k * load_of(k * y[0], k * y[1])
        return torque(t) - load - way * abs(load) * (1 / eta - 1)

    while now < times[-1]:
        way = float(np.sign(state[1]))
        if not way:
            way = next((s for s in (1.0, -1.0) if s * net_torque(now, state, s) > 0), 0.0)

        def slope(t, y, way=way):
            return [y[1], net_torque(t, y, way) / j] if way else [0.0, 0.0]

        def ends(t, y, way=way, since=now):
            if t < since + 1e-7:
                return -1.0
            if way:
                return -way * y[1]
            return max(net_torque(t, y, 1.0), -net_torque(t, y, -1.0))

        ends.terminal, ends.direction = True, 1
        part = solve_ivp(slope, (now, times[-1]), state, "DOP853", events=ends, max_step=0.01,
                         rtol=1e-11, atol=1e-13, dense_output=True)  # fmt: skip
        use = (times >= now - 1e-9) & (times <= part.t[-1])  # 包含跳過的 1e-9 秒
        found[:, use] = part.sol(np.maximum(times[use], now))
        now, state = part.t[-1], part.y[:, -1].copy()
        state[1] = state[1] if abs(state[1]) > 1e-9 else 0.0
        if way:
            state[1] = 0.0 if now < times[-1] else state[1]
        else:
            now += 1e-9
        changes += 1
    return found, changes


@ways
@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_reversing_against_a_spring_follows_scipy(way, solver):
    """負載是彈簧、力矩來回改變：反覆停住、被彈簧推回與反向，和 SciPy 比對；損失只增不減。"""
    eta, j, stiffness = 0.7, 0.05, 400.0
    net, motor, gear, k, *_ = drive("齒輪", way, efficiency=eta, inertia=j)
    wave = net.add("sources.sine", "力矩", {"amplitude": 2, "frequency": 0.8})
    spring = net.add("mechanical.torsion_spring", "彈簧", {"stiffness": stiffness},
                     a=(gear, "angle2"))  # fmt: skip
    net.join(motor, t1=(wave, "y"))
    net.join(gear, t2=(spring, "t"))
    refs = [(motor, "angle"), (motor, "w")]
    t, angle, w = net.run(*refs, stop=3, step="0.0005", solver=solver, **tight(solver))
    source = lambda s: 2 * math.sin(2 * math.pi * 0.8 * s)  # noqa: E731
    exact, changes = lossy_drive(t, k, eta, j, source, lambda x, _: stiffness * x)
    assert changes >= 6 and np.mean(w == 0) > 0.02
    near = 2e-2 if solver == "rk4" else 1e-5
    assert np.array([angle, w]) == pytest.approx(exact, abs=near)
    # 供給的功減去儲存的能量就是損失。
    power = np.array([source(s) for s in t]) * w
    work = np.concatenate([[0], np.cumsum((power[1:] + power[:-1]) / 2 * np.diff(t))])
    lost = work - j * w**2 / 2 - stiffness * (k * angle) ** 2 / 2
    assert np.diff(lost).min() > (-1e-4 if solver == "rk4" else -1e-6) and lost[-1] > 0.05


@pytest.mark.parametrize("separate", [False, True])
def test_loss_of_accelerating_the_load(separate):
    """負載直接填在傳動時，加速負載的力矩沒有計入損失；經過彈性軸相接時才有。說明文件寫明這一點。"""
    eta, j, wheel_inertia, torque = 0.8, 0.3, 4.8, 2.0
    if not separate:
        net, motor, _, k, *_ = drive(
            "齒輪", load=wheel_inertia, efficiency=eta, torque=torque, force=0.0
        )
        reflected = wheel_inertia * k**2
    else:
        net, motor, gear, k, *_ = drive("齒輪", efficiency=eta, torque=torque)
        wheel = net.add(INERTIA, "負載", {"inertia": wheel_inertia, "signs": "++"})
        shaft = net.add("mechanical.torsion_spring", "軸", {"stiffness": 2000},
                        a=(gear, "angle2"), b=(wheel, "angle"))  # fmt: skip
        damper = net.add("mechanical.rotary_damper", "軸的阻尼", {"damping": 60},
                         a=(gear, "w2"), b=(wheel, "w"))  # fmt: skip
        both = net.add("math.sum", "合計", None, u1=(shaft, "t"), u2=(damper, "t"))
        net.join(gear, t2=(both, "y"))
        net.join(wheel, t1=(shaft, "t"), t2=(damper, "t"))
        reflected = wheel_inertia * k**2 / eta
    t, w = net.run((motor, "w"), stop=3, step="0.001")
    late = t > 2
    slope = np.polyfit(t[late], w[late], 1)[0]
    assert slope == pytest.approx(torque / (j + reflected), rel=1e-6)


def test_backward_efficiency_agrees_with_the_friction_angle():
    """2 − 1/η 和螺紋摩擦角的公式相同到一階：導程角與摩擦角都小時，差距以平方縮小。"""
    gaps = []
    for size in (0.1, 0.05):
        lead, rub = size, 0.4 * size
        forward = math.tan(lead) / math.tan(lead + rub)
        backward = math.tan(lead - rub) / math.tan(lead)
        gaps.append(abs(2 - 1 / forward - backward))
    assert gaps[0] < 0.01 and gaps[1] == pytest.approx(gaps[0] / 4, rel=0.05)


# --- 外加的摩擦 ---


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(("block", "force", "speed"), [(MASS, "f1", "v"), (INERTIA, "t1", "w")])
def test_constant_outside_friction_equals_the_parameter(block, force, speed, solver):
    """固定的外加摩擦和填在參數的摩擦結果相同，包含停住與反向。"""
    amount = "preload" if block == MASS else "kinetic"
    results = []
    for outside in (False, True):
        net = Net()
        friction = {"outside": True} if outside else {amount: 0.8}
        if block == INERTIA and not outside:
            friction["static"] = 0.8
        body = net.add(block, "物體", friction)
        wave = net.add("sources.sine", "力", {"amplitude": 2, "frequency": 0.5})
        net.join(body, **{force: (wave, "y")})
        if outside:
            net.join(body, friction=0.8)
        results.append(net.run((body, speed), stop=3, solver=solver))
    assert np.count_nonzero(results[0][1] == 0) > 10
    assert np.array_equal(*results)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_brake_stops_and_releases_a_wheel(solver):
    """煞車的力矩隨時間改變：滑行、煞停、保持，放開後由負載帶動。"""
    net = Net()
    brake = net.add("sources.step", "煞車", {"step_time": 1, "initial_value": 3, "final_value": 0})
    wheel = net.add(INERTIA, "輪子", {"inertia": 2, "initial_speed": 0.5, "outside": True},
                    t1=1.0, friction=(brake, "y"))  # fmt: skip
    t, w = net.run((wheel, "w"), stop=2, step="0.01", solver=solver, **tight(solver))
    assert w[t < 0.49] == pytest.approx(0.5 - t[t < 0.49], abs=1e-9)
    held = (t > 0.52) & (t <= 1)
    assert np.all(w[held] == 0)
    # 定步長在放開的那一筆才更新狀態，不會晚一步。
    assert w[t >= 1] == pytest.approx((t[t >= 1] - 1) / 2, abs=1e-9)


@pytest.mark.parametrize("acceleration", [False, True])
def test_negative_outside_friction_is_refused(acceleration):
    net = Net()
    body = net.add(MASS, "滑台", {"outside": True, "acceleration": acceleration}, f1=1, friction=-2)
    with pytest.raises(LabControlError, match="外加的摩擦力是 -2 N，不可小於 0") as caught:
        net.run((body, "v"), stop=1)
    assert caught.value.block == "滑台" and caught.value.fix


def test_outside_friction_limits_the_correction_when_reversing():
    """力在越過 0 的那一步結束時跳變：以外加摩擦的減速度為下限，不可除以很小的數。"""
    body = Inertia("物體", {"outside": True})
    angle, w = body.reset(1.0, (0.5 + 1e-9, 0.0, 0.5), np.array([0.0, -0.01]), np.array([1.0]))
    assert w == pytest.approx(0, abs=1e-9) and 0 <= angle <= 0.01**2 / (2 * 0.5) + 1e-12


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_held_body_does_not_hide_a_bad_friction(bad):
    body = Inertia("物體", {"outside": True})
    assert np.isnan(body.derivatives(0.0, (1.0, 0.0, bad), np.zeros(2), np.zeros(1))[1])


# --- 接線與檢查 ---


def warnings_of(net):
    return [p.error for p in net.model.check().problems if p.severity is Severity.WARNING]


def test_outputs_appear_only_when_needed_and_must_be_used():
    """有慣量或損失時多出對應的輸出；沒有接上時提醒，才不會悄悄漏掉。"""
    names = ["w2", "angle2", "t1"]
    assert [p.name for p in Gear("甲").output_ports] == names
    assert [p.name for p in Gear("甲", {"load": 1}).output_ports] == [*names, "added"]
    assert [p.name for p in Gear("甲", {"efficiency": 0.9}).output_ports] == [*names, "friction"]
    net = Net()
    net.add("mechanical.gear", "齒輪", {"load": 1, "efficiency": 0.9}, w1=1, angle1=0)
    assert {e.port for e in warnings_of(net)} >= {"added", "friction"}


@kinds
def test_complete_loop_is_not_an_algebraic_loop(kind):
    """轉速往前、力矩往回都接上，仍然可以編譯，單位也相符。"""
    net, _, gear, _, port, speed, _ = drive(kind, load=1, efficiency=0.9, torque=1)
    damper = net.add("mechanical.damper" if port == "f2" else "mechanical.rotary_damper", "阻尼",
                     a=(gear, speed))  # fmt: skip
    net.join(gear, **{port: (damper, "f" if port == "f2" else "t")})
    compile_model(net.model)
    assert [e.port for e in warnings_of(net)] == [KINDS[kind][5]]  # 只有位置沒有使用


@kinds
def test_each_output_depends_only_on_its_own_input(kind):
    """轉速、角度與力矩互不影響，折算慣量是常數，摩擦只由負載決定。"""
    block, params, *_ = KINDS[kind]
    gear = block("傳動", {**params, "load": 1, "efficiency": 0.9})
    groups = [(g.outputs, g.inputs) for g in gear.output_groups]
    assert groups == [((0,), (0,)), ((1,), (1,)), ((2, 4), (2,)), ((3,), ())]


def test_linear_load_is_not_accepted_by_a_rotary_transmission():
    net = Net()
    force = net.add("sources.constant", "力", {"value": Quantity(3, "N")})
    net.add("mechanical.gear", "齒輪", None, w1=0, angle1=0, t2=(force, "y"))
    assert any(e.port == "t2" for e in warnings_of(net))


def test_tuning_while_running():
    """執行中改變減速比與效率；使輸出增減的調整要停止後才能做，拒絕後保持原本的值。"""
    net, motor, gear, *_ = drive("齒輪", load=1.6, efficiency=0.8, torque=1.0, force=2.0)

    def change(simulation):
        simulation.tune(gear, {"ratio": 2, "efficiency": 0.5, "load": 0.4})
        for refused in ({"efficiency": 1}, {"load": 0}):
            with pytest.raises(LabControlError, match="改變埠"):
                simulation.tune(gear, refused)

    t, w = net.run((motor, "w"), stop=1, then=change)
    first = (1 - 2 / 4 / 0.8) / (0.3 + 0.1)
    assert w[t <= 1] == pytest.approx(first * t[t <= 1], abs=1e-9)
    # 之後需要 2 N·m 才能帶動，因此減速到停住。
    exact = first + (1 - 2 / 2 / 0.5) / 0.4 * (t - 1)
    assert w[(t > 1) & (exact > 0)] == pytest.approx(exact[(t > 1) & (exact > 0)], abs=1e-9)
    assert exact[-1] < -0.01 and np.all(w[exact < -0.03] == 0)  # 定步長最多晚一步才停住


@pytest.mark.parametrize(
    ("block", "params", "words"),
    [
        (Gear, {"ratio": 0}, "減速比"),
        (Gear, {"ratio": -3}, "減速比"),
        (Belt, {"driver": 0}, "主動輪直徑"),
        (Belt, {"driven": Quantity(3, "rad/s")}, "從動輪直徑"),
        (Rack, {"diameter": -1}, "輪子直徑"),
        (Screw, {"lead": 0}, "導程"),
        (Screw, {"load": Quantity(1, "kg*m**2")}, "負載側的質量"),
        (Gear, {"load": -1}, "負載側的慣量"),
        (Gear, {"efficiency": 0}, "效率"),
        (Gear, {"efficiency": 1.01}, "效率"),
    ],
)
def test_wrong_parameters(block, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        block("傳動", params)
    assert caught.value.fix


def test_linearization_while_driving():
    """正在帶動負載時，線性化得到的阻尼包含效率。"""
    net, motor, gear, k, *_ = drive("齒輪", load=1.6, efficiency=0.8, body={"initial_speed": 1})
    push = net.add("sources.constant", "力矩", {"value": 1.0})
    damper = net.add("mechanical.rotary_damper", "阻尼", {"damping": 2}, a=(gear, "w2"))
    net.join(motor, t1=(push, "y"))
    net.join(gear, t2=(damper, "t"))
    system = linearize(net.model, "力矩", [(motor, "w")], operating_point(net.model, 0.5)).system
    total = 0.3 + 1.6 * k**2
    assert system.a[-1, -1] == pytest.approx(-2 * k**2 / 0.8 / total, rel=1e-6)
    assert np.ravel(system.b)[-1] == pytest.approx(1 / total, rel=1e-6)


@kinds
def test_file_round_trip_gives_the_same_result(kind):
    net, motor, gear, *_, speed, place = drive(
        kind, -1, load=0.7, efficiency=0.6, torque=1.3, force=2.0, body={"initial_speed": -4}
    )
    refs = [(motor, "w"), (gear, speed), (gear, place)]
    before = net.run(*refs, stop=1)
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=1), before)


def test_time_step_does_not_change_while_locked():
    """自鎖時沒有多餘的切換。"""
    net, motor, *_ = drive("螺桿", efficiency=0.3, torque=0, force=800.0)
    with Simulation(compile_model(net.model), "0.01", "rk45") as simulation:
        times = []
        simulation.run(1, lambda s: times.append(s.time))
    assert len(times) == 101 and motor
