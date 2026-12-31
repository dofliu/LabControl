"""永磁同步馬達。

預期值由手算、解析解，或以三相的線圈（隨角度改變的電感矩陣與磁鏈）列式的 SciPy 積分取得，
不使用被測的 d-q 算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from test_mechanical import LIBRARY, SOLVERS, Net, tight
from test_transforms import three_phase

from labcontrol.blocks.motors import PMSM
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import linearize, operating_point

MOTOR = "motors.pmsm"
R, LD, LQ, FLUX, PAIRS, J = 0.5, 1e-3, 1e-3, 0.01, 4, 3e-5  # 預設值


def single(vd=0.0, vq=10.0, load=0.0, **params):
    net = Net()
    return net, net.add(MOTOR, "馬達", params, vd=vd, vq=vq, t1=load)


def ports(block, *names):
    return [(block, name) for name in names]


# --- 和手算比對 ---


def test_steady_state_of_a_salient_motor():
    """指定 id = −3、iq = 5、ω = 200，手算需要的電壓與負載。"""
    p = {"ld": 1e-3, "lq": 3e-3, "resistance": 0.4, "flux": 0.02, "pole_pairs": 3}
    # ωe = 600；力矩 = 1.5 × 3 × (0.02 × 5 + (−0.002)(−3)(5)) = 4.5 × 0.13 = 0.585
    vd = 0.4 * -3 - 600 * 3e-3 * 5  # −10.2
    vq = 0.4 * 5 + 600 * (1e-3 * -3 + 0.02)  # 12.2
    net, block = single(vd, vq, 0.585 - 1e-4 * 200, viscous=1e-4, heat=True, torque=True,
                        initial_speed=190, **p)  # fmt: skip
    refs = ports(block, "w", "id", "iq", "power", "torque")
    _, *found = net.run(*refs, stop=1, step="0.0001")
    exact = [200, -3, 5, 1.5 * 0.4 * 34, 0.585]
    assert [x[-1] for x in found] == pytest.approx(exact, rel=1e-8)
    # 功率：1.5 (vd id + vq iq) = 發熱 + 力矩 × 角速度
    assert 1.5 * (vd * -3 + vq * 5) == pytest.approx(20.4 + 0.585 * 200, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_locked_rotor_has_two_electrical_time_constants(solver):
    net, block = single(2.0, -3.0, static=9.0, kinetic=9.0, ld=1e-3, lq=4e-3)
    refs = ports(block, "id", "iq", "w")
    t, d, q, w = net.run(*refs, stop=0.02, step="0.00002", solver=solver, **tight(solver))
    near = 0.03 if solver == "euler" else 1e-6
    assert d == pytest.approx(4 * (1 - np.exp(-t / 2e-3)), abs=near)
    assert q == pytest.approx(-6 * (1 - np.exp(-t / 8e-3)), abs=near)
    assert not w.any()


def test_no_load_speed_and_field_weakening():
    """無載時 iq = 0：ω = vq / (p ψ)；d 軸通負電流後 ω = vq / (p (ψ + Ld id))。"""
    for vd, current, speed in ((0.0, 0.0, 250.0), (-2.5, -5.0, 500.0)):
        net, block = single(vd, 10.0, initial_speed=speed * 0.9)
        _, w, d, q = net.run(*ports(block, "w", "id", "iq"), stop=3, step="0.0002")
        assert (w[-1], d[-1]) == pytest.approx((speed, current), rel=1e-6)
        assert abs(q[-1]) < 1e-6


def test_shorted_terminals_brake():
    """三相短路、以固定的力矩帶動：機械功率全部變成熱，並和手算的短路力矩相同。"""
    speed = 50.0  # ωe = 200
    # 0 = −R id + ωe L iq，0 = −R iq − ωe (L id + ψ)
    q = -R * 200 * FLUX / (R**2 + (200 * LD) ** 2)
    torque = 1.5 * PAIRS * FLUX * q
    net, block = single(0.0, 0.0, torque, heat=True)
    _, w, iq, heat = net.run(*ports(block, "w", "iq", "power"), stop=1, step="0.0001")
    assert (w[-1], iq[-1]) == pytest.approx((speed, q), rel=1e-6)
    assert heat[-1] == pytest.approx(-torque * speed, rel=1e-6)


@pytest.mark.parametrize(("volts", "moves"), [(0.99, False), (1.01, True), (-0.99, False)])
def test_starting_voltage(volts, moves):
    """靜摩擦 0.12 N·m 需要 iq = 0.12 / 0.06 = 2 A，也就是 1 V。"""
    net, block = single(0.0, volts, static=0.12, kinetic=0.05)
    _, w = net.run((block, "w"), stop=0.1, step="0.0001")
    assert (abs(w[-1]) > 1) == moves
    if not moves:
        assert not w.any()


def test_step_that_passes_zero_speed_is_corrected():
    """定步長越過速度 0：停住並扣除多算的角度，兩個電流不變。"""
    block = PMSM("甲", {"static": 0.2, "kinetic": 0.12})
    # 電磁力矩 0.06 × 0.5 = 0.03 和負載相抵，只由動摩擦減速：0.12 / 3e-5 = 4000 rad/s²
    state = np.array([1.0, -0.5, 7.0, 0.5])
    found = block.reset(0.0, (3.0, 5.0, 0.03, 0.0), state, np.array([1.0]))
    assert found == pytest.approx([1.0 + 0.25 / 8000, 0.0, 7.0, 0.5], abs=1e-15)
    assert found[1] == 0


def test_margin_before_starting_to_move():
    """停住時的零交越函數是靜摩擦減去淨力矩：0.2 − |0.06 × 1 − 0.1|；電壓不計入。"""
    block = PMSM("甲", {"static": 0.2, "kinetic": 0.12})
    state = np.array([1.0, 0.0, 7.0, 1.0])
    found = block.zero_crossings(0.0, (3.0, 5.0, 0.1, 0.0), state, np.array([0.0]))
    assert found == pytest.approx([0.16], abs=1e-15)


# --- 能量 ---


def test_electrical_energy_becomes_work_heat_and_stored_energy():
    net, block = single(-3.0, 9.0, 0.05, ld=1e-3, lq=2.5e-3, viscous=1e-4, static=0.01,
                        kinetic=0.01, initial_speed=-150, initial_id=4, initial_iq=-3,
                        heat=True)  # fmt: skip
    refs = ports(block, "w", "id", "iq", "power")
    t, w, d, q, heat = net.run(*refs, stop=0.05, step="0.00001")
    assert w[0] < 0 < w[-1]  # 先煞車發電，再反轉

    def total(values):
        return cumulative_simpson(values, x=t, initial=0)

    stored = J * w**2 / 2 + 0.75 * (1e-3 * d**2 + 2.5e-3 * q**2)
    lost = heat + 1e-4 * w**2 + 0.01 * np.abs(w)
    left = total(1.5 * (-3 * d + 9 * q)) - (stored - stored[0]) - total(lost + 0.05 * w)
    assert np.abs(left).max() < 2e-5 * np.abs(total(lost)).max()


# --- 三相的線圈：和 SciPy 獨立積分比對 ---


def phases(stop, times, amplitude, hertz, load):
    """每一相的磁鏈與電流：v = R i + dλ/dt，λ = L(θ) i + ψ(θ)，力矩由磁能對角度的導數得到。"""
    leak, mean, swing = 0.4e-3, 0.8e-3, -0.3e-3  # 由自感與互感的隨角度變化給定
    shift = np.array([0, 2, 4]) * math.pi / 3
    pair = shift[:, None] + shift[None, :]
    level = mean * np.where(np.eye(3) > 0, 1.0, -0.5) + leak * np.eye(3)

    def coils(e):
        return level + swing * np.cos(2 * e - pair), -2 * swing * np.sin(2 * e - pair)

    def currents(flux, e):
        return np.linalg.solve(coils(e)[0], flux - 0.02 * np.cos(e - shift))

    def rates(s, y):
        angle, w, flux = y[0], y[1], y[2:]
        e = 3 * angle
        i = currents(flux, e)
        volts = amplitude * np.cos(2 * math.pi * hertz * s + 0.4 - shift)
        torque = 3 * (i @ coils(e)[1] @ i / 2 - 0.02 * i @ np.sin(e - shift))
        return [w, (torque - load - 2e-3 * w) / 2e-4, *(volts - 0.4 * i)]

    start = [0.1, 80.0, *(0.02 * np.cos(0.3 - shift))]
    found = solve_ivp(rates, (0, stop), start, "DOP853", t_eval=times, rtol=1e-11, atol=1e-13)
    i = np.array([currents(y[2:], 3 * y[0]) for y in found.y.T]).T
    # d 軸對齊時的電感：Ld = 漏感 + 1.5 (mean + swing)，Lq = 漏感 + 1.5 (mean − swing)
    return found.y[0], found.y[1], i, leak + 1.5 * (mean + swing), leak + 1.5 * (mean - swing)


@pytest.mark.parametrize(("solver", "step"), [("rk4", "0.00005"), ("rk45", "0.0005")])
def test_three_phase_drive_follows_the_phase_coils(solver, step):
    """凸極馬達接上三相弦波電壓，轉速振盪後和電源同步。"""
    times = np.linspace(0, 0.2, 401)
    angle, w, (a, b, c), ld, lq = phases(0.2, times, 8.0, 40, 0.1)
    assert w.max() > 90 and w.min() < 80  # 同步轉速 2π × 40 / 3 = 83.8
    assert np.abs(a + b + c).max() < 1e-9
    net = Net()
    volts = three_phase(net, 8.0, 40, math.degrees(0.4))
    to_dq = net.add("math.abc_to_dq", "電壓", {"multiple": 3},
                    **dict(zip("abc", volts, strict=True)))  # fmt: skip
    block = net.add(
        MOTOR,
        "馬達",
        {"resistance": 0.4, "ld": ld, "lq": lq, "flux": 0.02, "pole_pairs": 3, "inertia": 2e-4,
         "viscous": 2e-3, "initial_angle": 0.1, "initial_speed": 80},
        vd=(to_dq, "d"),
        vq=(to_dq, "q"),
        t1=0.1,
    )  # fmt: skip
    net.join(to_dq, angle=(block, "angle"))
    to_abc = net.add("math.dq_to_abc", "電流", {"multiple": 3}, d=(block, "id"), q=(block, "iq"),
                     angle=(block, "angle"))  # fmt: skip
    refs = [*ports(block, "angle", "w"), *ports(to_abc, "a", "b", "c")]
    t, *found = net.run(*refs, stop=0.2, step=step, solver=solver, **tight(solver))
    at = np.searchsorted(t, times - 1e-9)
    assert t[at] == pytest.approx(times, abs=1e-12)
    for values, exact in zip(found, (angle, w, a, b, c), strict=True):
        assert values[at] == pytest.approx(exact, abs=1e-6 * np.abs(exact).max())


# --- 和其他元件相接 ---


def test_gearbox_load():
    """折算慣量、負載力矩與損失和直流馬達的接法相同：1.0 / (5 × 0.8) = 0.25 N·m。"""
    net = Net()
    block = net.add(MOTOR, "馬達", {"outside": True, "viscous": 1e-5}, vd=0.0, vq=10.0)
    gear = net.add("mechanical.gear", "減速機", {"ratio": 5, "efficiency": 0.8, "load": 1e-3},
                   w1=(block, "w"), angle1=(block, "angle"), t2=1.0)  # fmt: skip
    net.join(block, t1=(gear, "t1"), added=(gear, "added"), friction=(gear, "friction"))
    _, w, q = net.run(*ports(block, "w", "iq"), stop=1.0, step="0.0001")
    assert w[-1] == pytest.approx(w[-500], rel=1e-9) and w[-1] > 20
    assert 0.06 * q[-1] == pytest.approx(0.25 + 1e-5 * w[-1], rel=1e-8)


# --- 代數迴路與各輸出使用的輸入 ---


def test_only_the_acceleration_uses_the_torques():
    block = PMSM("甲", {"acceleration": True, "outside": True, "heat": True, "torque": True})
    outputs = [p.name for p in block.output_ports]
    inputs = [p.name for p in block.input_ports]
    assert outputs == ["w", "angle", "id", "iq", "acceleration", "power", "torque"]
    assert inputs == ["vd", "vq", "t1", "added", "friction"]
    groups = {
        tuple(outputs[k] for k in g.outputs): [inputs[k] for k in g.inputs]
        for g in block.output_groups
    }
    states = ("w", "angle", "id", "iq", "power", "torque")
    assert groups == {states: [], ("acceleration",): inputs[2:]}


def test_acceleration_value_and_loop():
    """由力矩手算：(0.06 × 5 − 0.1 − 1e-3 × 20) / 6e-5 = 3000。"""
    net = Net()
    block = net.add(MOTOR, "馬達", {"acceleration": True, "viscous": 1e-3, "initial_iq": 5,
                                  "initial_speed": 20}, vd=0.0, vq=0.0, t1=0.1,
                    added=3e-5)  # fmt: skip
    _, rate = net.run((block, "acceleration"), stop=0.0001, step="0.0001")
    assert rate[0] == pytest.approx(3000, rel=1e-12)
    net = Net()
    block = net.add(MOTOR, "馬達", {"acceleration": True}, vd=0.0, vq=0.0)
    net.join(block, t1=(net.add("math.gain", None, u=(block, "acceleration")), "y"))
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(net.model)


# --- 參數、埠、線性化與存檔 ---


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"resistance": 0}, "相電阻"),
        ({"ld": 0}, "d 軸電感"),
        ({"lq": -1e-3}, "q 軸電感"),
        ({"flux": 0}, "磁鏈"),
        ({"flux": Quantity(1, "V")}, "磁鏈"),
        ({"pole_pairs": 0}, "極對數"),
        ({"pole_pairs": 1.5}, "極對數"),
        ({"inertia": math.inf}, "轉子慣量"),
        ({"static": 0.1, "kinetic": 0.2}, "靜摩擦力矩"),
        ({"signs": "x"}, "正負號"),
    ],
)
def test_wrong_parameters(params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        PMSM("甲", params)
    assert caught.value.fix


def test_flux_accepts_the_units_in_a_datasheet():
    """5 V/krpm（電氣轉速）= 5 / (1000 × 2π / 60) V·s。"""
    for value in (Quantity(5, "V/krpm"), Quantity(5 / (100 * math.pi / 3), "V*s/rad")):
        found = PMSM("甲", {"flux": value}).params["flux"]
        assert found == pytest.approx(0.0477464829, rel=1e-8)


@pytest.mark.parametrize("port", ["added", "friction"])
def test_negative_inertia_or_friction_is_explained(port):
    net, block = single(outside=True)
    net.join(block, **{"friction": 0.0, port: -1e-3})
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run((block, "w"), stop=0.01, step="0.001")
    assert caught.value.port == port


def test_required_inputs_and_marks():
    net = Net()
    block = net.add(MOTOR, "馬達", {"signs": "-+", "outside": True, "torque": True})
    found = [p.error.port for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert found == ["vd", "vq", "t1", "t2", "friction"]
    motor = net.model.node(block).block
    marks = [motor.port_mark(p.name) for p in motor.input_ports]
    assert marks == ["Vd", "Vq", "T−", "T+", "J", "Tf"]
    assert [motor.port_mark(p.name) for p in motor.output_ports] == ["", "", "", "", "T"]


def test_parameters_can_be_changed_while_running():
    """無載時磁鏈加倍，轉速減半。"""
    net, block = single()
    _, w = net.run((block, "w"), stop=1, step="0.0001",
                   then=lambda s: s.tune(block, {"flux": 0.02}))  # fmt: skip
    assert w[10000] == pytest.approx(250, rel=1e-6)
    assert w[-1] == pytest.approx(125, rel=1e-6)


def test_linearized_poles_and_gain():
    """在 vd、vq 固定的穩態，和手寫的雅可比矩陣比對。"""
    ld, lq, b = 1e-3, 2e-3, 1e-3
    net, block = single(0.0, 10.0, 0.05, lq=lq, viscous=b)
    volts = next(n.id for n in net.model.nodes if n.block.params.get("value") == 10.0)
    at = operating_point(net.model, "1", SimulationSettings(step="0.0001"))
    system = linearize(net.model, [(volts, "y")], [(block, "w")], at).system
    _, w, d, q = (x[-1] for x in net.run(*ports(block, "w", "id", "iq"), stop=1, step="0.0001"))
    assert abs(d) > 1 and abs(q) > 1  # 交叉項都有作用
    a = np.array(
        [
            [-b / J, 6 * (ld - lq) * q / J, 6 * (FLUX + (ld - lq) * d) / J],
            [4 * lq * q / ld, -R / ld, 4 * w * lq / ld],
            [-4 * (ld * d + FLUX) / lq, -4 * w * ld / lq, -R / lq],
        ]
    )
    for s in (1j, 300j, 100 + 2000j):
        exact = np.linalg.solve(s * np.eye(3) - a, [0, 0, 1 / lq])[0]
        size = np.eye(len(system.a))
        found = system.c @ np.linalg.solve(s * size - system.a, system.b) + system.d
        assert found.item() == pytest.approx(exact, rel=1e-5)


def test_file_round_trip_gives_the_same_result():
    net, block = single(-1.0, 8.0, 0.02, lq=2e-3, static=0.01, heat=True, torque=True)
    refs = ports(block, "w", "angle", "id", "iq", "power", "torque")
    before = net.run(*refs, stop=0.02, step="0.0001")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.02, step="0.0001"), before)
