"""直流馬達。

預期值由手算、矩陣指數、SciPy 的分段積分或 examples/ 中由基本模組組成的馬達取得，
不使用被測的算式。"""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.linalg import expm
from test_examples import assert_motor
from test_examples import motor as exact_drive
from test_mechanical import LIBRARY, SOLVERS, Net, tight

from labcontrol.blocks.motors import DCMotor
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import linearize, operating_point

MOTOR = "motors.dc_motor"
EXAMPLE = Path(__file__).parents[1] / "examples" / "dc_motor_speed.lcmodel"
R, L, K, J = 2.0, 1e-3, 0.05, 5e-5  # 預設值，和範例相同


def single(volts=24.0, load=0.0, **params):
    net = Net()
    return net, net.add(MOTOR, "馬達", params, v=volts, t1=load)


def ports(block, *names):
    return [(block, name) for name in names]


# --- 和手算比對 ---


def test_steady_state():
    """24 V、負載 0.1 N·m、黏滯 1e-4：由兩條穩態方程式手算。"""
    net, block = single(load=0.1, viscous=1e-4, heat=True)
    _, w, i, heat = net.run(*ports(block, "w", "i", "power"), stop=1, step="0.0001")
    # K i = 0.1 + 1e-4 ω，24 = 2 i + 0.05 ω → ω = (24 − 4) / (0.05 + 0.004)
    speed = 20 / 0.054
    assert w[-1] == pytest.approx(speed, rel=1e-9)
    assert i[-1] == pytest.approx(2 + speed / 500, rel=1e-9)
    assert heat[-1] == pytest.approx(2 * (2 + speed / 500) ** 2, rel=1e-9)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(3))
def test_transient_follows_the_matrix_exponential(seed, solver):
    """包含兩個負載、折算慣量與三個初始值。"""
    rng = np.random.default_rng(seed)
    r, l, k = rng.uniform(0.5, 4), rng.uniform(1e-3, 4e-3), rng.uniform(0.02, 0.1)
    j, more, b = *rng.uniform(2e-5, 9e-5, 2), rng.uniform(0, 3e-4)
    volts, one, two = rng.uniform(-24, 24), *rng.uniform(-0.1, 0.1, 2)
    start = angle, speed, current = rng.uniform(-3, 3), rng.uniform(-90, 90), rng.uniform(-5, 5)
    net = Net()
    block = net.add(
        MOTOR,
        "馬達",
        {
            "resistance": r,
            "inductance": l,
            "constant": k,
            "inertia": j,
            "viscous": b,
            "signs": "-+",
            "initial_angle": angle,
            "initial_speed": speed,
            "initial_current": current,
            "acceleration": True,
        },
        v=volts,
        t1=one,
        t2=two,
        added=more,
    )
    refs = ports(block, "angle", "w", "i", "acceleration")
    t, *found, rate = net.run(*refs, stop=0.04, step="0.00002", solver=solver, **tight(solver))
    total = j + more
    a = np.array(
        [
            [0, 1, 0, 0],
            [0, -b / total, k / total, (two - one) / total],
            [0, -k / l, -r / l, volts / l],
            [0, 0, 0, 0],
        ]
    )
    pick = slice(None, None, 100)
    exact = np.array([expm(a * s) @ [*start, 1] for s in t[pick]]).T
    near = 2e-2 if solver == "euler" else 1e-7
    for values, wanted in zip(found, exact[:3], strict=True):
        assert values[pick] == pytest.approx(wanted, rel=near, abs=near)
    slope = (a[1] @ exact).T
    assert rate[pick] == pytest.approx(slope, rel=near, abs=near * np.abs(slope).max())


def test_mechanical_time_constant():
    """電感很小時，轉速是一階響應，時間常數 J R / K² = 40 ms。"""
    net, block = single(inductance=1e-6)
    t, w = net.run((block, "w"), stop=0.2, step="0.001", solver="radau", rtol=1e-9, atol=1e-11)
    assert w == pytest.approx(480 * (1 - np.exp(-t / 0.04)), abs=0.02)


def test_locked_rotor_has_the_electrical_time_constant():
    """轉子卡住時只剩線圈：時間常數 L / R = 0.5 ms，堵轉電流 V / R。"""
    net, block = single(static=1.0, kinetic=1.0)
    t, w, angle, i = net.run(*ports(block, "w", "angle", "i"), stop=0.005, step="0.00001")
    assert i == pytest.approx(12 * (1 - np.exp(-t / 5e-4)), abs=1e-7)
    assert not w.any() and not angle.any()


@pytest.mark.parametrize(("volts", "moves"), [(1.99, False), (2.01, True), (-1.99, False)])
def test_starting_voltage(volts, moves):
    """靜摩擦 0.05 N·m 需要 1 A，也就是 2 V；差一點就完全不動。"""
    net, block = single(volts, static=0.05, kinetic=0.02)
    _, w = net.run((block, "w"), stop=0.1, step="0.0001")
    assert (abs(w[-1]) > 1) == moves
    if not moves:
        assert not w.any()


def test_no_load_current_comes_from_the_friction():
    """無載電流 0.2 A 對應的摩擦力矩是 K i = 0.01 N·m。"""
    net, block = single(static=0.01, kinetic=0.01)
    _, w, i = net.run(*ports(block, "w", "i"), stop=1, step="0.0001")
    assert i[-1] == pytest.approx(0.2, abs=1e-6)
    assert w[-1] == pytest.approx((24 - 0.4) / 0.05, rel=1e-6)


# --- 能量 ---


@pytest.mark.parametrize("volts", [24.0, 0.0, -24.0])
def test_electrical_energy_becomes_work_heat_and_stored_energy(volts):
    """包含減速、短路煞車與反接。用到停住之前或反轉之後的整段。"""
    net, block = single(
        volts,
        0.02,
        viscous=1e-4,
        static=0.01,
        kinetic=0.01,
        initial_speed=300,
        initial_current=-1,
        heat=True,
    )
    refs = ports(block, "w", "i", "power")
    t, w, i, heat = net.run(*refs, stop=0.03, step="0.00001")

    def total(values):
        return cumulative_simpson(values, x=t, initial=0)

    stored = J * w**2 / 2 + L * i**2 / 2
    lost = heat + 1e-4 * w**2 + 0.01 * np.abs(w)
    left = total(volts * i) - (stored - stored[0]) - total(lost + 0.02 * w)
    assert np.abs(left).max() < 1e-5 * stored[0]
    if volts <= 0:
        assert i[-1] < 0  # 發電，或反向驅動


def test_driven_shaft_generates():
    """負載帶動馬達、兩端短路：全部的機械功率變成熱。"""
    net, block = single(0.0, -0.1, heat=True)
    _, w, i, heat = net.run(*ports(block, "w", "i", "power"), stop=0.6, step="0.0001")
    assert i[-1] == pytest.approx(-2.0, rel=1e-5)
    assert w[-1] == pytest.approx(80.0, rel=1e-5)
    assert heat[-1] == pytest.approx(0.1 * w[-1], rel=1e-5)


# --- 摩擦與換向：和 SciPy 的分段積分比對 ---


def sticking(volts, static, kinetic, viscous, stop, times):
    """以事件切換停住與滑動，每段使用固定方向的摩擦。"""
    t, y, way = 0.0, np.zeros(3), 0
    found = np.zeros((3, len(times)))
    while t < stop:

        def rates(s, y, way=way):
            _, w, i = y
            slip = (K * i - way * kinetic - viscous * w) / J if way else 0.0
            return [w if way else 0.0, slip, (volts(s) - R * i - K * w) / L]

        def event(s, y, way=way):
            return y[1] * way if way else static - abs(K * y[2])

        event.terminal, event.direction = True, -1
        part = solve_ivp(rates, (t, stop), y, "DOP853", events=event, dense_output=True,
                         rtol=1e-11, atol=1e-13, max_step=1e-3)  # fmt: skip
        inside = (times >= t) & (times <= part.t[-1])
        found[:, inside] = part.sol(times[inside])
        t, y = part.t[-1], part.y[:, -1].copy()
        if part.status != 1:
            break
        if way:
            y[1] = 0.0
            way = int(np.sign(y[2])) if abs(K * y[2]) >= static else 0
        else:
            way = int(np.sign(y[2]))
    return found


@pytest.mark.parametrize(
    ("solver", "step", "near"),
    [("rk4", "0.0001", 5e-3), ("rk45", "0.001", 1e-5), ("radau", "0.001", 1e-5)],
)
def test_stops_and_restarts_in_both_directions(solver, step, near):
    net = Net()
    source = net.add("sources.sine", "電壓", {"amplitude": 6, "frequency": Quantity(5, "Hz")})
    block = net.add(
        MOTOR,
        "馬達",
        {"static": 0.06, "kinetic": 0.04, "viscous": 1e-4},
        v=(source, "y"),
        t1=0.0,
    )
    refs = ports(block, "angle", "w", "i")
    t, *found = net.run(*refs, stop=0.5, step=step, solver=solver, **tight(solver))
    exact = sticking(lambda s: 6 * math.sin(10 * math.pi * s), 0.06, 0.04, 1e-4, 0.5, t)
    stopped = exact[1] == 0
    assert stopped[1:].any() and exact[1].max() > 20 and exact[1].min() < -20
    for values, wanted in zip(found, exact, strict=True):
        assert values == pytest.approx(wanted, abs=near * np.abs(wanted).max())


def test_step_that_passes_zero_speed_is_corrected():
    """定步長越過速度 0：改為停住，扣除多算的角度，電流不變。"""
    block = DCMotor("甲", {"static": 0.06, "kinetic": 0.04})
    # 馬達力矩 0.05 × 0.2 = 0.01，和負載相抵，因此只由動摩擦減速：0.04 / 5e-5 = 800 rad/s²。
    state = np.array([1.0, -0.5, 0.2])
    found = block.reset(0.0, (5.0, 0.01, 0.0), state, np.array([1.0]))
    assert found == pytest.approx([1.0 + 0.5**2 / (2 * 800), 0.0, 0.2], abs=1e-15)
    assert found[1] == 0


# --- 和由基本模組組成的馬達比對 ---


def replaced():
    """把範例中組成馬達的模組換成一個直流馬達，接線的位置不變。"""
    model = load_model(EXAMPLE, LIBRARY).model
    ids = {n.block.name: n.id for n in model.nodes}
    for name in ("電阻壓降", "反電動勢", "電感", "電感電壓", "電流變化率", "電流", "馬達轉矩",
                 "摩擦轉矩", "轉動慣量", "淨轉矩", "角加速度", "轉速"):  # fmt: skip
        model.remove(ids.pop(name))
    block = model.add("labcontrol.motors.dc_motor", "馬達", {"viscous": 1e-5})
    model.connect((ids["速度控制器"], "y"), (block, "v"))
    model.connect((ids["負載轉矩"], "y"), (block, "t1"))
    model.connect((block, "w"), (ids["速度控制器"], "measurement"))
    model.connect((block, "w"), (ids["示波器"], "u2"))
    model.connect((block, "i"), (ids["示波器"], "u4"))
    return model


def scope(model):
    net = Net()
    net.model = model
    ids = {n.block.name: n.id for n in model.nodes}
    sources = {c.target.port: c.source for c in model.connections
               if c.target.block_id == ids["示波器"]}  # fmt: skip
    refs = [(sources[f"u{i}"].block_id, sources[f"u{i}"].port) for i in range(1, 6)]
    return net.run(*refs, stop=0.6, step="0.0001")[1:]


def test_closed_loop_equals_the_example_built_from_basic_blocks():
    before, after = scope(load_model(EXAMPLE, LIBRARY).model), scope(replaced())
    assert before[1].max() > 190  # 已經到達目標，並受負載影響
    for old, new in zip(before, after, strict=True):
        assert new == pytest.approx(old, abs=1e-10 * np.abs(old).max())
    names = ("目標", "轉速", "速度控制器", "電流", "負載")
    assert_motor(dict(zip(names, after, strict=True)), exact_drive("clamping"), 1e-5, every=10)


# --- 和其他元件相接 ---


def geared(ratio=5.0, eta=0.8, load=0.4, wheel=2e-3):
    net = Net()
    source = net.add("electrical.source", "電源", {"voltage": 24, "resistance": 0.3})
    bridge = net.add(
        "electrical.h_bridge", "H 橋", {"resistance": 0.2}, duty=0.75, supply=(source, "v")
    )
    block = net.add(MOTOR, "馬達", {"outside": True, "heat": True}, v=(bridge, "v"))
    gear = net.add(
        "mechanical.gear",
        "減速機",
        {"ratio": ratio, "efficiency": eta, "load": wheel},
        w1=(block, "w"),
        angle1=(block, "angle"),
        t2=load,
    )
    net.join(bridge, i=(block, "i"))
    net.join(source, i1=(bridge, "i_supply"))
    net.join(block, t1=(gear, "t1"), added=(gear, "added"))
    net.join(block, friction=(gear, "friction") if eta < 1 else 0.0)
    return net, source, bridge, block, gear


def test_drive_with_a_bridge_and_a_gearbox_has_no_loop():
    """穩態手算：馬達力矩 0.4 / (5 × 0.8) = 0.1 N·m，電流 2 A。"""
    net, source, bridge, block, gear = geared()
    refs = [(source, "v"), (bridge, "i_supply"), (gear, "w2"), *ports(block, "w", "i")]
    _, vs, drawn, out, w, i = net.run(*refs, stop=2.5, step="0.0001")
    assert i[-1] == pytest.approx(2.0, rel=1e-6)
    assert drawn[-1] == pytest.approx(1.5, rel=1e-6)
    speed = (0.75 * (24 - 0.3 * 1.5) - 2 * (2 + 0.2)) / 0.05
    assert w[-1] == pytest.approx(speed, rel=1e-6)
    assert vs[-1] * drawn[-1] == pytest.approx(0.4 * out[-1] / 0.8 + 4 * 2.2, rel=1e-6)


def test_gearbox_inertia_slows_the_start():
    """折算慣量 2e-3 / 25 = 8e-5，機械時間常數由 J 與它的和決定。"""
    for wheel in (1e-9, 2e-3):
        net, *_, block, _ = geared(eta=1.0, load=0.0, wheel=wheel)
        t, w = net.run((block, "w"), stop=1.0, step="0.0001")
        total = J + wheel / 25
        ohms = 2 + 0.2 + 0.75**2 * 0.3
        rise = np.interp((1 - math.exp(-1)) * w[-1], w, t)
        # 電氣時間常數很短，近似為延遲 L / R。
        assert rise == pytest.approx(total * ohms / K**2 + L / ohms, rel=0.02)


# --- 代數迴路與各輸出使用的輸入 ---


def test_only_the_acceleration_uses_the_torques():
    block = DCMotor("甲", {"acceleration": True, "outside": True, "heat": True})
    outputs = [p.name for p in block.output_ports]
    inputs = [p.name for p in block.input_ports]
    assert outputs == ["w", "angle", "i", "acceleration", "power"]
    assert inputs == ["v", "t1", "added", "friction"]
    groups = {
        tuple(outputs[k] for k in g.outputs): [inputs[k] for k in g.inputs]
        for g in block.output_groups
    }
    assert groups == {("w", "angle", "i", "power"): [], ("acceleration",): inputs[1:]}


def test_acceleration_fed_back_as_a_torque_is_a_loop():
    net = Net()
    block = net.add(MOTOR, "馬達", {"acceleration": True}, v=1.0)
    gain = net.add("math.gain", "倍率", {"gain": 0.1}, u=(block, "acceleration"))
    net.join(block, t1=(gain, "y"))
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(net.model)
    # 由轉速或電流決定電壓與負載則不是。
    net = Net()
    block = net.add(MOTOR, "馬達", {"acceleration": True})
    for port, source in (("v", "i"), ("t1", "w")):
        net.join(block, **{port: (net.add("math.gain", None, u=(block, source)), "y")})
    compile_model(net.model)


# --- 參數、埠、線性化與存檔 ---


@pytest.mark.parametrize(
    ("value", "exact"),
    [
        (Quantity(50, "mN*m/A"), 0.05),
        (Quantity(0.05, "V*s/rad"), 0.05),
        (Quantity(5, "V/krpm"), 5 / (1000 * 2 * math.pi / 60)),
    ],
)
def test_constant_accepts_both_forms_in_a_datasheet(value, exact):
    assert DCMotor("甲", {"constant": value}).params["constant"] == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"resistance": 0}, "電樞電阻"),
        ({"inductance": 0}, "電樞電感"),
        ({"constant": -0.1}, "馬達常數"),
        ({"constant": Quantity(1, "V")}, "馬達常數"),
        ({"inertia": 0}, "轉子慣量"),
        ({"inertia": math.nan}, "轉子慣量"),
        ({"viscous": -1}, "黏滯係數"),
        ({"static": 0.1, "kinetic": 0.2}, "靜摩擦力矩"),
        ({"signs": "x"}, "正負號"),
    ],
)
def test_wrong_parameters(params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        DCMotor("甲", params)
    assert caught.value.fix


@pytest.mark.parametrize("port", ["added", "friction"])
def test_negative_inertia_or_friction_is_explained(port):
    net = Net()
    block = net.add(MOTOR, "馬達", {"outside": True}, v=1.0, t1=0.0, **{port: -1e-3})
    if port == "added":
        net.join(block, friction=0.0)
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run((block, "w"), stop=0.01, step="0.001")
    assert caught.value.port == port


def test_required_inputs_and_marks():
    net = Net()
    block = net.add(MOTOR, "馬達", {"signs": "-+", "outside": True})
    found = [p.error.port for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert found == ["v", "t1", "t2", "friction"]
    motor = net.model.node(block).block
    assert [motor.port_mark(p.name) for p in motor.input_ports] == ["V", "T−", "T+", "J", "Tf"]
    assert not any(motor.port_mark(p.name) for p in motor.output_ports)


def test_motor_without_a_load_input():
    net = Net()
    block = net.add(MOTOR, "馬達", {"signs": ""}, v=24.0)
    _, w = net.run((block, "w"), stop=0.6, step="0.0001")
    assert w[-1] == pytest.approx(480, rel=1e-5)


def test_parameters_can_be_changed_while_running():
    """穩態後電阻加倍：無負載的轉速不變，有負載時下降 R T / K²。"""
    net, block = single(load=0.05)
    _, w, i = net.run(
        *ports(block, "w", "i"),
        stop=0.8,
        step="0.0001",
        then=lambda s: s.tune(block, {"resistance": 4.0}),
    )
    assert w[8000] == pytest.approx(440, rel=1e-6)
    assert w[-1] == pytest.approx(400, rel=1e-4)
    assert i[-1] == pytest.approx(1.0, rel=1e-3)


def test_linearized_poles_and_gain():
    """極點是 L J s² + (R J + L b) s + R b + K² 的根。"""
    net, block = single(12.0, 0.05, viscous=1e-4)
    volts = next(n.id for n in net.model.nodes if n.block.params.get("value") == 12.0)
    at = operating_point(net.model, "0.1", SimulationSettings(step="0.0001"))
    system = linearize(net.model, [(volts, "y")], [(block, "w")], at).system
    poles = np.sort(np.linalg.eigvals(system.a).real)
    slow = [L * J, R * J + L * 1e-4, R * 1e-4 + K**2]
    moving = poles[np.abs(poles) > 1e-6]  # 沒有列出角度時，可能仍有它的 0
    assert moving == pytest.approx(np.sort(np.roots(slow).real), rel=1e-6)
    # 轉移函數 K / (L J s² + …)，在 s = 30j 比對。
    s = 30j
    found = system.c @ np.linalg.solve(s * np.eye(len(system.a)) - system.a, system.b) + system.d
    assert found.item() == pytest.approx(K / np.polyval(slow, s), rel=1e-6)


def test_file_round_trip_gives_the_same_result():
    net, *_, block, gear = geared()
    refs = [*ports(block, "w", "angle", "i", "power"), (gear, "w2")]
    before = net.run(*refs, stop=0.02, step="0.0001")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.02, step="0.0001"), before)
