"""質量、慣量、彈簧、阻尼與擋塊。

預期值由解析解、矩陣指數或 SciPy 獨立積分取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from labcontrol.blocks.library import load_library
from labcontrol.blocks.mechanical import (
    AngleStop,
    Damper,
    Inertia,
    Mass,
    RotaryDamper,
    Spring,
    Stop,
    TorsionSpring,
)
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
MASS, INERTIA = "labcontrol.mechanical.mass", "labcontrol.mechanical.inertia"
SOLVERS = ["euler", "rk4", "rk45", "dop853", "radau"]
G = 9.80665


class Net:
    """以少量文字建立模型。``inputs`` 是埠名稱 → 來源（模組，輸出埠）或固定的數值。"""

    def __init__(self):
        self.model = Model(LIBRARY)

    def add(self, kind, name, params=None, **inputs):
        block = self.model.add(
            kind if kind.startswith("labcontrol.") else f"labcontrol.{kind}", name, params
        )
        self.join(block, **inputs)
        return block

    def join(self, block, **inputs):
        for port, source in inputs.items():
            if not isinstance(source, tuple):
                value = self.model.add("labcontrol.sources.constant", None, {"value": source})
                source = (value, "y")
            self.model.connect(source, (block, port))

    def run(self, *wanted, stop, step="0.01", solver="rk4", then=None, **options):
        """回傳時刻，以及 ``wanted`` 中每個輸出的紀錄。"""
        plan = compile_model(self.model)
        index = [
            next(i for i, s in enumerate(plan.signals) if (s.ref.block_id, s.ref.port) == ref)
            for ref in wanted
        ]
        rows = []

        def record(simulation):
            rows.append((simulation.time, *(simulation.signals[i] for i in index)))

        with Simulation(plan, step, solver, **options) as simulation:
            simulation.run(stop, record)
            if then is not None:
                then(simulation)
                simulation.run(2 * stop, record)
        return np.array(rows, dtype=float).T


def tight(solver):
    return {} if solver in ("euler", "rk4") else {"rtol": 1e-10, "atol": 1e-12}


# --- 等加速度 ---


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(4))
def test_constant_force_follows_the_exact_solution(seed, solver):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 5))
    signs = "".join(rng.choice(["+", "-"], count))
    forces = rng.uniform(-20, 20, count)
    mass, added = rng.uniform(0.2, 5), rng.uniform(0, 3)
    angle, gravity = rng.uniform(-1.5, 1.5), rng.uniform(1, 12)
    x0, v0 = rng.uniform(-3, 3, 2)
    net = Net()
    block = net.add(
        MASS,
        "質量",
        {
            "mass": mass,
            "signs": signs,
            "incline": angle,
            "gravity": gravity,
            "initial_position": x0,
            "initial_speed": v0,
            "acceleration": True,
        },
        added=added,
        **{f"f{i}": force for i, force in enumerate(forces, 1)},
    )
    outputs = [(block, name) for name in ("v", "x", "acceleration")]
    t, v, x, a = net.run(*outputs, stop=2, solver=solver, **tight(solver))
    push = sum(f if s == "+" else -f for s, f in zip(signs, forces, strict=True))
    exact = (push - mass * gravity * math.sin(angle)) / (mass + added)
    # Euler 法的位置使用每一步開始的速度，因此少了 a h t / 2。
    late = 0.01 if solver == "euler" else 0
    assert a == pytest.approx(np.full(len(t), exact), rel=1e-12)
    assert v == pytest.approx(v0 + exact * t, abs=1e-8)
    assert x == pytest.approx(x0 + v0 * t + exact * t * (t - late) / 2, abs=1e-8)


def test_thrown_upwards_without_any_force_input():
    """垂直上拋：最高點 v²/2g，回到原處時速度相反。"""
    net = Net()
    params = {"signs": "", "incline": Quantity(90, "deg"), "initial_speed": G}
    block = net.add(MASS, "球", params)
    t, v, x = net.run((block, "v"), (block, "x"), stop=2)
    assert x[100] == pytest.approx(G / 2, abs=1e-12) and v[100] == pytest.approx(0, abs=1e-12)
    assert x[200] == pytest.approx(0, abs=1e-12) and v[200] == pytest.approx(-G, abs=1e-12)
    energy = v**2 / 2 + G * x
    assert energy == pytest.approx(np.full(len(t), G**2 / 2), rel=1e-13)


@pytest.mark.parametrize(("degrees", "exact"), [(0, 0), (30, -G / 2), (90, -G), (-90, G)])
def test_gravity_depends_on_the_incline(degrees, exact):
    net = Net()
    block = net.add(
        MASS, "質量", {"signs": "", "incline": Quantity(degrees, "deg"), "acceleration": True}
    )
    _, a = net.run((block, "acceleration"), stop=0.1)
    assert a == pytest.approx(np.full(11, exact), abs=1e-14)


def test_weight_does_not_act_on_the_added_mass():
    """2 kg 的重物拉動折算質量 3 kg 的滾筒：加速度是 2g / 5，不是 g。"""
    net = Net()
    params = {"mass": 2, "signs": "", "incline": math.pi / 2, "acceleration": True}
    block = net.add(MASS, "重物", params, added=3.0)
    _, a = net.run((block, "acceleration"), stop=0.1)
    assert a == pytest.approx(np.full(11, -0.4 * G), rel=1e-14)


# --- 和其他模組組成的系統 ---


def test_hanging_mass_oscillates_about_the_static_deflection():
    mass, spring = 0.5, 80.0
    net = Net()
    block = net.add(MASS, "質量", {"mass": mass, "signs": "-", "incline": math.pi / 2})
    net.join(block, f1=(net.add("math.gain", "彈簧", {"gain": spring}, u=(block, "x")), "y"))
    t, v, x = net.run((block, "v"), (block, "x"), stop=3, step="0.001")
    w = math.sqrt(spring / mass)
    assert x == pytest.approx(-mass * G / spring * (1 - np.cos(w * t)), abs=1e-9)
    energy = mass * v**2 / 2 + spring * x**2 / 2 + mass * G * x
    assert np.abs(energy).max() < 1e-9  # 由靜止開始，總和是 0


def shaft(acceleration=False, torque=0.7):
    """外加力矩 → 慣量一 → 彈性軸與阻尼 → 慣量二。軸的力矩由一到二為正。"""
    net = Net()
    first = net.add(
        INERTIA,
        "慣量一",
        {"inertia": 0.02, "signs": "+-", "initial_speed": 5, "acceleration": acceleration},
        t1=torque,
    )
    second = net.add(
        INERTIA, "慣量二", {"inertia": 0.05, "initial_angle": 0.1, "acceleration": acceleration}
    )
    twist = net.add("math.sum", "扭轉", {"signs": "+-"}, u1=(first, "angle"), u2=(second, "angle"))
    slip = net.add("math.sum", "速度差", {"signs": "+-"}, u1=(first, "w"), u2=(second, "w"))
    spring = net.add("math.gain", "彈簧", {"gain": Quantity(3, "N*m/rad")}, u=(twist, "y"))
    damper = net.add("math.gain", "阻尼", {"gain": Quantity(0.01, "N*m*s/rad")}, u=(slip, "y"))
    total = net.add("math.sum", "軸的力矩", None, u1=(spring, "y"), u2=(damper, "y"))
    net.join(first, t2=(total, "y"))
    net.join(second, t1=(total, "y"))
    return net, first, second


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_two_inertias_conserve_momentum(solver):
    net, first, second = shaft()
    refs = [(first, "w"), (second, "w"), (first, "angle"), (second, "angle")]
    t, w1, w2, q1, q2 = net.run(*refs, stop=2, step="0.001", solver=solver, **tight(solver))
    # 內力互相抵消，角動量只隨外加力矩增加。
    assert 0.02 * w1 + 0.05 * w2 == pytest.approx(0.02 * 5 + 0.7 * t, abs=1e-10)
    j, k, c = np.array([0.02, 0.05]), 3.0, 0.01
    a = np.zeros((5, 5))  # 最後一個狀態固定是 1，代表外加力矩
    a[0, 2] = a[1, 3] = 1
    a[2, :] = np.array([-k, k, -c, c, 0.7]) / j[0]
    a[3, :] = np.array([k, -k, c, -c, 0]) / j[1]
    exact = np.array([expm(a * s) @ [0, 0.1, 5, 0, 1] for s in t[::200]]).T
    found = np.array([q1, q2, w1, w2])[:, ::200]
    assert found == pytest.approx(exact[:4], abs=2e-7)


def test_varying_force_follows_scipy():
    """正弦的力與速度平方的阻力。"""
    net = Net()
    source = net.add("sources.sine", "力", {"amplitude": 6, "frequency": 0.8})
    block = net.add(MASS, "車", {"mass": 1.5, "signs": "+-"}, f1=(source, "y"))
    size = net.add("math.abs", "大小", None, u=(block, "v"))
    drag = net.add("math.product", "平方", None, u1=(size, "y"), u2=(block, "v"))
    net.join(block, f2=(drag, "y"))
    t, v, x = net.run((block, "v"), (block, "x"), stop=4, step="0.002")

    def slope(s, y):
        return [y[1], (6 * math.sin(2 * math.pi * 0.8 * s) - y[1] * abs(y[1])) / 1.5]

    exact = solve_ivp(slope, (0, 4), [0, 0], "DOP853", t, rtol=1e-12, atol=1e-13).y
    assert np.array([x, v]) == pytest.approx(exact, abs=1e-8)


def test_sampled_force_is_held_between_samples():
    net = Net()
    ramp = net.add("sources.ramp", "斜坡", {"slope": 1})
    hold = net.add("discrete.zero_order_hold", "取樣", {"period": 0.5}, u=(ramp, "y"))
    block = net.add(MASS, "質量", {"mass": 2}, f1=(hold, "y"))
    t, v = net.run((block, "v"), stop=2, step="0.1")
    assert v[[5, 10, 15, 20]] == pytest.approx([0, 0.125, 0.375, 0.75], abs=1e-14)


# --- 加速度輸出與代數迴路 ---


def test_acceleration_output_does_not_create_a_false_loop():
    """速度經過阻尼接回力，速度本身不受力影響，因此不是代數迴路，也不改變結果。"""
    speeds = []
    for acceleration in (False, True):
        net, first, second = shaft(acceleration)
        t, *found = net.run((first, "w"), (second, "w"), stop=1)
        speeds.append(np.array(found))
    assert np.array_equal(*speeds)
    _, a1, a2, w1 = net.run(
        (first, "acceleration"), (second, "acceleration"), (first, "w"), stop=1, step="0.001"
    )
    assert 0.02 * a1 + 0.05 * a2 == pytest.approx(np.full(1001, 0.7), abs=1e-12)
    # 由速度的中央差分核對，不使用力矩。
    assert a1[1:-1] == pytest.approx((w1[2:] - w1[:-2]) / 0.002, abs=2e-3 * np.abs(a1).max())


def test_acceleration_fed_back_is_a_real_loop():
    net = Net()
    block = net.add(MASS, "質量", {"acceleration": True})
    net.join(block, f1=(net.add("math.gain", "回授", None, u=(block, "acceleration")), "y"))
    with pytest.raises(CompileError, match="代數迴路") as caught:
        compile_model(net.model)
    assert "質量" in str(caught.value) and "回授" in str(caught.value)


@pytest.mark.parametrize("kind", [Mass, Inertia])
def test_direct_feedthrough_is_declared_only_for_the_acceleration(kind):
    plain, full = kind("甲"), kind("乙", {"acceleration": True})
    assert plain.input_ports == kind.spec.inputs and plain.output_ports == kind.spec.outputs
    assert not any(p.feedthrough for p in plain.input_ports)
    assert all(p.feedthrough for p in full.input_ports)
    assert [(g.outputs, g.inputs) for g in full.output_groups] == [((0, 1), ()), ((2,), (0, 1))]


# --- 折算慣量 ---


def test_added_inertia_equals_one_larger_inertia():
    results = []
    for inertia, added in ((0.25, 0.5), (0.75, 0.0)):
        net = Net()
        source = net.add("sources.sine", "力矩", {"frequency": 1})
        block = net.add(INERTIA, "馬達", {"inertia": inertia}, t1=(source, "y"), added=added)
        results.append(net.run((block, "w"), (block, "angle"), stop=1))
    assert np.array_equal(*results)


@pytest.mark.parametrize("acceleration", [False, True])
def test_negative_added_inertia_is_refused(acceleration):
    net = Net()
    block = net.add(INERTIA, "馬達", {"acceleration": acceleration}, t1=1.0, added=-0.5)
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run((block, "w"), stop=1)
    assert caught.value.block == "馬達" and caught.value.port == "added"


# --- 參數 ---


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Mass, {"mass": 0}, "質量"),
        (Mass, {"mass": -1}, "質量"),
        (Mass, {"mass": math.inf}, "質量"),
        (Mass, {"mass": Quantity(1, "N")}, "質量"),
        (Mass, {"incline": Quantity(91, "deg")}, "仰角"),
        (Mass, {"gravity": -9.8}, "重力加速度"),
        (Mass, {"signs": "+ -"}, "正負號"),
        (Mass, {"signs": "*"}, "正負號"),
        (Mass, {"signs": "+" * 33}, "正負號"),
        (Inertia, {"inertia": 0}, "轉動慣量"),
        (Inertia, {"initial_speed": Quantity(1, "Hz")}, "初始角速度"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_parameters_accept_other_units():
    block = Inertia(
        "轉子", {"inertia": Quantity(300, "g*cm**2"), "initial_speed": Quantity(60, "rpm")}
    )
    assert block.params["inertia"] == pytest.approx(3e-5, rel=1e-14)
    assert block.params["initial_speed"] == pytest.approx(2 * math.pi, rel=1e-14)


def test_signs_are_shown_on_the_diagram():
    block = Mass("質量", {"signs": "+--"})
    assert [p.name for p in block.input_ports] == ["f1", "f2", "f3", "added"]
    assert [block.port_mark(p.name) for p in block.input_ports] == ["+", "−", "−", "m"]
    assert block.port_mark("v") == ""
    assert Inertia("慣量").port_mark("added") == "J"


def test_wrong_connection_is_an_error():
    """力接上速度時，兩端的單位都已知，因此不能執行。"""
    net = Net()
    block = net.add(MASS, "質量")
    with pytest.raises(LabControlError):
        net.model.connect((block, "v"), (block, "f1"))
        compile_model(net.model)


def test_unused_readings_are_not_reported_when_one_is_used():
    net = Net()
    block = net.add(MASS, "質量")
    found = [(p.severity, p.error.port) for p in net.model.check().problems]
    warning = Severity.WARNING
    assert sorted(found, key=str) == sorted(
        [(Severity.ERROR, "f1"), (warning, "v"), (warning, "x")], key=str
    )
    net.add("output.terminator", "終端", None, u=(block, "v"))
    net.join(block, f1=1.0)
    assert [p for p in net.model.check().problems if p.severity is warning] == []


def test_tuning_keeps_the_motion_continuous():
    net = Net()
    block = net.add(MASS, "質量", {"mass": 1, "signs": "+"}, f1=2.0)

    def change(simulation):
        simulation.tune(block, {"mass": 4, "signs": "-"})
        with pytest.raises(ParameterError):
            simulation.tune(block, {"signs": "+-"})  # 會改變埠的個數
        with pytest.raises(ParameterError, match="初始速度"):
            simulation.tune(block, {"initial_speed": 1})

    t, v, x = net.run((block, "v"), (block, "x"), stop=1, then=change)
    late = np.maximum(t - 1, 0)
    early = np.minimum(t, 1)
    assert v == pytest.approx(2 * early - 0.5 * late, abs=1e-12)
    assert x == pytest.approx(early**2 + 2 * late - 0.25 * late**2, abs=1e-12)


def test_tuning_the_incline_and_gravity():
    net = Net()
    block = net.add(MASS, "質量", {"signs": ""})

    def tilt(simulation):
        simulation.tune(block, {"incline": Quantity(-30, "deg"), "gravity": 8})

    t, v = net.run((block, "v"), stop=1, then=tilt)
    assert v == pytest.approx(4 * np.maximum(t - 1, 0), abs=1e-12)


# --- 存檔與線性化 ---


def test_file_round_trip_gives_the_same_result():
    net, first, second = shaft(acceleration=True)
    refs = [(first, "w"), (second, "angle"), (second, "acceleration")]
    before = net.run(*refs, stop=0.5)
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.5), before)


@pytest.mark.parametrize("acceleration", [False, True])
def test_linearization(acceleration):
    """彈簧與阻尼支撐的垂直質量：平衡點是靜態的下沉量，極點和手算相同。"""
    net = Net()
    push = net.add("sources.constant", "推力", {"value": 0.0})
    params = {"mass": 2, "signs": "+--", "incline": math.pi / 2, "acceleration": acceleration}
    block = net.add(MASS, "質量", params, f1=(push, "y"))
    net.join(
        block,
        f2=(net.add("math.gain", "彈簧", {"gain": 50.0}, u=(block, "x")), "y"),
        f3=(net.add("math.gain", "阻尼", {"gain": 4.0}, u=(block, "v")), "y"),
    )
    result = linearize(net.model, "推力", [(block, "x")], equilibrium(net.model))
    assert result.system.a == pytest.approx(np.array([[0, 1], [-25, -2]]), abs=1e-6)
    assert np.ravel(result.system.b) == pytest.approx([0, 0.5], abs=1e-9)
    assert result.state_values == pytest.approx([-2 * G / 50, 0], abs=1e-9)


# --- 彈簧與阻尼 ---

SPRINGS = {
    "平移": (MASS, "mass", "f", "x", "v", "spring", "damper"),
    "轉動": (INERTIA, "inertia", "t", "angle", "w", "torsion_spring", "rotary_damper"),
}
kinds = pytest.mark.parametrize("kind", SPRINGS)


def oscillator(kind, m, k, c, start, speed, rest=0.0):
    """一端固定的彈簧與阻尼。回傳模型，以及位置與速度的輸出。"""
    body, amount, flow, place, rate, spring, damper = SPRINGS[kind]
    net = Net()
    names = ("initial_position",) if kind == "平移" else ("initial_angle",)
    block = net.add(
        body, "物體", {amount: m, "signs": "--", names[0]: start, "initial_speed": speed}
    )
    pull = net.add(f"mechanical.{spring}", "彈簧", {"stiffness": k, "rest": rest}, a=(block, place))
    drag = net.add(f"mechanical.{damper}", "阻尼", {"damping": c}, a=(block, rate))
    net.join(block, **{f"{flow}1": (pull, flow), f"{flow}2": (drag, flow)})
    return net, (block, place), (block, rate)


@kinds
@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
@pytest.mark.parametrize("ratio", [0.0, 0.15, 1.0, 2.5])
def test_grounded_spring_and_damper_follow_the_exact_solution(kind, solver, ratio):
    """沒有阻尼、欠阻尼、臨界阻尼與過阻尼。"""
    m, k, rest = 0.8, 45.0, 0.3
    w = math.sqrt(k / m)
    net, x, v = oscillator(kind, m, k, 2 * ratio * math.sqrt(k * m), 0.5, -1.2, rest)
    t, x, v = net.run(x, v, stop=2, step="0.002", solver=solver, **tight(solver))
    p = np.roots([1, 2 * ratio * w, w * w]).astype(complex)
    y0, s0 = 0.5 - rest, -1.2
    if ratio == 1:
        y = (y0 + (s0 + w * y0) * t) * np.exp(-w * t)
        s = (s0 - w * (s0 + w * y0) * t) * np.exp(-w * t)
    else:
        c1 = (s0 - p[1] * y0) / (p[0] - p[1])
        parts = c1 * np.exp(p[0] * t), (y0 - c1) * np.exp(p[1] * t)
        y = (parts[0] + parts[1]).real
        s = (p[0] * parts[0] + p[1] * parts[1]).real
    assert x == pytest.approx(rest + y, abs=1e-7)
    assert v == pytest.approx(s, abs=1e-6)


@kinds
def test_two_bodies_oscillate_at_the_hand_calculated_frequency(kind):
    """不接地的兩個物體：質心等速，相對運動的角頻率是 sqrt(k (1/m1 + 1/m2))。"""
    body, amount, flow, place, rate, spring, _ = SPRINGS[kind]
    m1, m2, k, rest = 0.5, 2.0, 80.0, -0.2
    net = Net()
    first = net.add(body, "一", {amount: m1, "signs": "-", "initial_speed": 1.5})
    second = net.add(body, "二", {amount: m2})
    link = net.add(
        f"mechanical.{spring}",
        "彈簧",
        {"stiffness": k, "rest": rest},
        a=(first, place),
        b=(second, place),
    )
    net.join(first, **{f"{flow}1": (link, flow)})
    net.join(second, **{f"{flow}1": (link, flow)})
    refs = [(first, place), (second, place), (first, rate), (second, rate)]
    t, x1, x2, v1, v2 = net.run(*refs, stop=2, step="0.001")
    w = math.sqrt(k * (1 / m1 + 1 / m2))
    assert w == pytest.approx(math.sqrt(200))
    # 開始時位置差是 0，因此彈簧由 -rest 的變形開始。
    gap = rest - rest * np.cos(w * t) + 1.5 / w * np.sin(w * t)
    assert x1 - x2 == pytest.approx(gap, abs=1e-8)
    assert m1 * v1 + m2 * v2 == pytest.approx(np.full(len(t), m1 * 1.5), abs=1e-12)
    energy = m1 * v1**2 / 2 + m2 * v2**2 / 2 + k * (x1 - x2 - rest) ** 2 / 2
    assert energy == pytest.approx(np.full(len(t), energy[0]), rel=1e-8)


def test_modes_of_two_masses_between_two_walls():
    """三個彈簧與兩個質量：固有角頻率和特徵方程式的手算相同。

    m = 1、k = 100 時，ω² = k 與 3k。以同相與反相的初始位置分別激發。
    """
    for start, square in ((1.0, 100.0), (-1.0, 300.0)):
        net = Net()
        a = net.add(MASS, "甲", {"signs": "--", "initial_position": 0.1})
        b = net.add(MASS, "乙", {"signs": "+-", "initial_position": 0.1 * start})
        for block, port in ((a, "f1"), (b, "f2")):
            wall = net.add("mechanical.spring", None, {"stiffness": 100}, a=(block, "x"))
            net.join(block, **{port: (wall, "f")})
        middle = net.add("mechanical.spring", "中間", {"stiffness": 100}, a=(a, "x"), b=(b, "x"))
        net.join(a, f2=(middle, "f"))
        net.join(b, f1=(middle, "f"))
        t, xa, xb = net.run((a, "x"), (b, "x"), stop=2, step="0.001")
        exact = 0.1 * np.cos(math.sqrt(square) * t)
        assert xa == pytest.approx(exact, abs=1e-8) and xb == pytest.approx(start * exact, abs=1e-8)


@kinds
def test_damper_between_two_bodies(kind):
    """只有阻尼時，速度差以 c (1/m1 + 1/m2) 的速率衰減，最後一起運動；損失的能量和手算相同。"""
    body, amount, flow, _, rate, _, damper = SPRINGS[kind]
    m1, m2, c = 1.5, 0.5, 0.6
    net = Net()
    first = net.add(body, "一", {amount: m1, "signs": "-", "initial_speed": 4})
    second = net.add(body, "二", {amount: m2, "initial_speed": -2})
    link = net.add(
        f"mechanical.{damper}", "阻尼", {"damping": c}, a=(first, rate), b=(second, rate)
    )
    net.join(first, **{f"{flow}1": (link, flow)})
    net.join(second, **{f"{flow}1": (link, flow)})
    t, v1, v2 = net.run((first, rate), (second, rate), stop=20)
    decay = 6 * np.exp(-c * (1 / m1 + 1 / m2) * t)
    assert v1 == pytest.approx(2.5 + m2 / (m1 + m2) * decay, abs=1e-8)
    assert v2 == pytest.approx(2.5 - m1 / (m1 + m2) * decay, abs=1e-8)
    lost = m1 * 4**2 / 2 + m2 * 2**2 / 2 - (m1 * v1[-1] ** 2 + m2 * v2[-1] ** 2) / 2
    assert lost == pytest.approx(m1 * m2 / (m1 + m2) * 6**2 / 2, rel=1e-6)


@pytest.mark.parametrize(
    ("block", "inputs", "expected"),
    [
        (Spring("彈簧", {"stiffness": 200, "rest": 0.1}), (0.4, 0.1), 40),
        (TorsionSpring("軸", {"stiffness": 3, "rest": -0.5}), (0.0, 1.0), -1.5),
        (Damper("阻尼", {"damping": 5}), (1.0, 3.0), -10),
        (RotaryDamper("阻尼", {"damping": 0.2}), (10.0, 0.0), 2),
    ],
)
def test_force_is_positive_from_a_to_b(block, inputs, expected):
    (force,) = block.outputs(0.0, inputs, np.zeros(0), np.zeros(0))
    assert force == pytest.approx(expected, rel=1e-14)
    assert [block.port_mark(p.name) for p in block.input_ports] == ["a", "b"]
    assert [p.required for p in block.input_ports] == [True, False]


# --- 行程擋塊 ---

STOPS = {
    "平移": (MASS, "mass", "f", "x", "v", "stop"),
    "轉動": (INERTIA, "inertia", "t", "angle", "w", "angle_stop"),
}


def rebound(ratio):
    """碰撞後與碰撞前的速率比。擋塊的推力降到 0 時分離，之後不會拉住物體。"""
    s = math.sqrt(1 - ratio**2)
    return math.exp(-ratio / s * math.acos(2 * ratio**2 - 1))


def test_rebound_formula_agrees_with_scipy():
    """先以 SciPy 獨立積分確認下面使用的公式。"""
    for ratio in (0.05, 0.3, 0.8):

        def slope(t, y, c=2 * ratio):
            return [y[1], -y[0] - c * y[1]]

        def push(t, y, c=2 * ratio):
            return y[0] + c * y[1]

        push.terminal, push.direction = True, -1
        end = solve_ivp(slope, (0, 10), [0, 1], "DOP853", rtol=1e-12, atol=1e-13, events=push)
        assert -end.y_events[0][0, 1] == pytest.approx(rebound(ratio), rel=1e-9)


@pytest.mark.parametrize("kind", STOPS)
@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
@pytest.mark.parametrize("ratio", [0.0, 0.05, 0.3, 0.8])
@pytest.mark.parametrize("side", [1, -1])
def test_collision_with_a_stop(kind, solver, ratio, side):
    """等速撞上擋塊：最大壓入深度與反彈的速率和解析解相同，沒有接觸時速度不變。"""
    body, amount, flow, place, rate, stop = STOPS[kind]
    m, k, speed = 0.5, 5000.0, 2.0
    w = math.sqrt(k / m)
    net = Net()
    block = net.add(body, "物體", {amount: m, "signs": "-", "initial_speed": side * speed})
    params = {"stiffness": k, "damping": 2 * ratio * m * w, "lower": -0.1, "upper": 0.1}
    wall = net.add(f"mechanical.{stop}", "擋塊", params, a=(block, place), va=(block, rate))
    net.join(block, **{f"{flow}1": (wall, flow)})
    refs = [(block, place), (block, rate), (wall, flow)]
    fixed = solver == "rk4"  # 定步長不會停在接觸的時刻
    step = "0.00005" if fixed else "0.0001"
    t, x, v, f = net.run(*refs, stop=0.1, step=step, solver=solver, **tight(solver))
    x, v, f = side * x, side * v, side * f
    s = math.sqrt(1 - ratio**2)
    deepest = speed / w * math.exp(-ratio / s * math.acos(ratio))
    assert v[t < 0.0499] == pytest.approx(speed, rel=1e-12)
    assert x.max() - 0.1 == pytest.approx(deepest, rel=5e-3 if fixed else 1e-4)
    assert v[-1] == pytest.approx(-speed * rebound(ratio), rel=5e-3 if fixed else 1e-6)
    assert f.min() == 0 and f[-1] == 0  # 只推不拉
    depth = np.maximum(x - 0.1, 0)
    energy = m * v**2 / 2 + k * depth**2 / 2
    assert np.diff(energy).max() < (1e-3 if fixed else 1e-7) * energy[0]


def bouncing(**options):
    """球落在地面上，地面是只有下限的擋塊。"""
    net = Net()
    params = {"mass": 0.2, "signs": "-", "incline": math.pi / 2, "initial_position": 0.5}
    ball = net.add(MASS, "球", params)
    params = {"limit": "lower", "lower": 0, "stiffness": 2e4, "damping": 12}
    ground = net.add("mechanical.stop", "地面", params, a=(ball, "x"), va=(ball, "v"))
    net.join(ball, f1=(ground, "f"))
    return net.run((ball, "x"), (ball, "v"), (ground, "f"), stop=3, **options)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_bouncing_ball_loses_energy_and_comes_to_rest(solver):
    step = 0.0001 if solver == "rk4" else 0.001
    t, x, v, f = bouncing(step=str(step), solver=solver, **tight(solver))
    energy = 0.2 * v**2 / 2 + 0.2 * G * x + 2e4 * np.minimum(x, 0) ** 2 / 2
    # 定步長最多晚一步才發現接觸，這段時間沒有擋塊的力，因此能量最多多出 k (v h)² / 2。
    late = 2e4 * (np.abs(v).max() * step) ** 2 / 2
    assert np.diff(energy).max() < (late if solver == "rk4" else 1e-7 * energy[0])
    assert x[-1] == pytest.approx(-0.2 * G / 2e4, rel=1e-6)  # 靜止時由地面支撐重量
    assert v[-1] == pytest.approx(0, abs=1e-8) and f[-1] == pytest.approx(-0.2 * G, rel=1e-6)
    first = np.argmax(x < 0)
    assert t[first] == pytest.approx(math.sqrt(2 * 0.5 / G), abs=step)


def test_bouncing_ball_follows_scipy():
    t, x, v, _ = bouncing(step="0.001", solver="dop853", rtol=1e-10, atol=1e-13)

    def push(s, y):
        return -2e4 * y[0] - 12 * y[1]

    def flying(s, y):
        return [y[1], -G]

    def touching(s, y):
        return [y[1], push(s, y) / 0.2 - G]

    def landing(s, y):
        return y[0]

    for event in (landing, push):
        event.terminal, event.direction = True, -1
    # 分段積分，每段的方程式都是平滑的；和被測的事件處理無關。
    now, state, exact, touch = 0.0, [0.5, 0.0], np.empty((2, len(t))), False
    while now < 1.2:
        part = solve_ivp(
            touching if touch else flying,
            (now, 3),
            state,
            "DOP853",
            rtol=1e-12,
            atol=1e-14,
            events=push if touch else landing,
            dense_output=True,
        )
        inside = (t >= now) & (t <= part.t[-1])
        exact[:, inside] = part.sol(t[inside])
        now, state, touch = part.t[-1], part.y[:, -1], not touch
        if part.status == 0:
            break
    early = t < 1.2
    assert np.array([x, v])[:, early] == pytest.approx(exact[:, early], abs=2e-6)


@pytest.mark.parametrize("kind", STOPS)
@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_gap_between_two_bodies_conserves_momentum(kind, solver):
    """兩個物體之間的間隙（例如聯軸器與齒隙）：來回碰撞，動量守恆而能量只減少。"""
    body, amount, flow, place, rate, stop = STOPS[kind]
    m1, m2, k = 0.3, 0.7, 2000.0
    net = Net()
    first = net.add(body, "一", {amount: m1, "signs": "-", "initial_speed": 3})
    second = net.add(body, "二", {amount: m2})
    params = {"between": True, "lower": -0.02, "upper": 0.03, "stiffness": k, "damping": 4}
    link = net.add(
        f"mechanical.{stop}",
        "間隙",
        params,
        a=(first, place),
        b=(second, place),
        va=(first, rate),
        vb=(second, rate),
    )
    net.join(first, **{f"{flow}1": (link, flow)})
    net.join(second, **{f"{flow}1": (link, flow)})
    refs = [(first, place), (second, place), (first, rate), (second, rate)]
    step = "0.0001" if solver == "rk4" else "0.0005"
    t, x1, x2, v1, v2 = net.run(*refs, stop=0.5, step=step, solver=solver, **tight(solver))
    assert m1 * v1 + m2 * v2 == pytest.approx(np.full(len(t), m1 * 3), abs=1e-10)
    gap = x1 - x2
    depth = np.maximum(gap - 0.03, 0) + np.maximum(-0.02 - gap, 0)
    energy = m1 * v1**2 / 2 + m2 * v2**2 / 2 + k * depth**2 / 2
    assert np.diff(energy).max() < (2e-4 if solver == "rk4" else 1e-7) * energy[0]
    assert (gap > 0.03).any() and (gap < -0.02).any()  # 兩邊都碰到
    # 第一次碰撞前速度不變；第一次分離時的相對速度和公式相同。
    reduced = m1 * m2 / (m1 + m2)
    apart = np.argmax((v1 - v2 < 0) & (depth == 0))
    ratio = 4 / (2 * math.sqrt(k * reduced))
    assert v2[apart] - v1[apart] == pytest.approx(3 * rebound(ratio), rel=5e-3)


def force_of(block, *inputs):
    """開始時的力，接觸與否還沒有固定。"""
    return block.outputs(0.0, inputs, np.zeros(0), np.zeros(3))[0]


@pytest.mark.parametrize("solver", ["rk45", "dop853", "radau"])
@pytest.mark.parametrize("depth", [0.0, 0.001])
def test_resting_on_the_stop_from_the_start(solver, depth):
    """放在地面上的物體由靜止開始下沉，主要時間步比接觸的時間長也不會穿過。"""
    net = Net()
    params = {"mass": 2, "signs": "-", "incline": math.pi / 2, "initial_position": -depth}
    block = net.add(MASS, "箱子", params)
    params = {"limit": "lower", "lower": 0, "stiffness": 800, "damping": 8}
    ground = net.add("mechanical.stop", "地面", params, a=(block, "x"), va=(block, "v"))
    net.join(block, f1=(ground, "f"))
    t, x = net.run((block, "x"), stop=2, step="0.5", solver=solver, **tight(solver))
    # 靜止下沉量是 mg/k，角頻率 20、阻尼比 0.1。
    sink, wd = 2 * G / 800, 20 * math.sqrt(0.99)
    decay = np.exp(-2 * t) * (np.cos(wd * t) + 2 / wd * np.sin(wd * t))
    assert x == pytest.approx(-sink + (sink - depth) * decay, abs=1e-8)


def test_stop_only_pushes():
    block = Stop("擋塊", {"lower": -1, "upper": 2, "stiffness": 100, "damping": 10})
    assert force_of(block, 1.9, 50.0) == 0 and force_of(block, -0.9, -50.0) == 0
    assert force_of(block, 2.5, 1.0) == 60 and force_of(block, -1.5, -1.0) == -60
    assert force_of(block, 2.5, -4.0) == 10
    assert force_of(block, 2.5, -6.0) == 0  # 離開得比回彈快，不會拉住
    assert force_of(block, -1.5, 6.0) == 0
    # 剛好在邊界上：進入時有阻尼力，離開或靜止時沒有。
    assert [force_of(block, 2.0, v) for v in (3.0, 0.0, -3.0)] == [30, 0, 0]


@pytest.mark.parametrize("limit", ["both", "upper", "lower"])
def test_unused_limit_has_no_force(limit):
    params = {"limit": limit, "lower": -1, "upper": 1, "stiffness": 100, "damping": 0}
    block = AngleStop("擋塊", params)
    assert force_of(block, 1.5, 0.0) == (50 if limit != "lower" else 0)
    assert force_of(block, -1.5, 0.0) == (-50 if limit != "upper" else 0)
    if limit != "both":  # 沒有使用的一側不檢查大小順序
        AngleStop("擋塊", {**params, "lower": 3})


def test_both_velocities_are_required_between_two_bodies():
    """漏接一邊的速度會使阻尼的方向錯誤，因此不可略過。"""
    alone, pair = Stop("甲"), Stop("乙", {"between": True})
    assert [p.name for p in alone.input_ports] == ["a", "va"]
    assert [p.name for p in pair.input_ports] == ["a", "b", "va", "vb"]
    assert [p.label for p in pair.input_ports] == ["a 的位置", "b 的位置", "a 的速度", "b 的速度"]
    assert [p.unit for p in pair.input_ports] == ["m", "m", "m/s", "m/s"]
    assert all(p.required for p in (*alone.input_ports, *pair.input_ports))
    assert [pair.port_mark(p.name) for p in pair.input_ports] == ["a", "b", "va", "vb"]


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Spring, {"stiffness": -1}, "彈簧常數"),
        (Spring, {"stiffness": Quantity(1, "N*m/rad")}, "彈簧常數"),
        (Spring, {"rest": math.nan}, "不受力的位置差"),
        (TorsionSpring, {"stiffness": Quantity(1, "N/m")}, "扭轉剛度"),
        (Damper, {"damping": -0.1}, "阻尼係數"),
        (RotaryDamper, {"damping": Quantity(1, "N*s/m")}, "旋轉阻尼係數"),
        (Stop, {"lower": 2}, "下限"),
        (Stop, {"stiffness": 0}, "接觸剛度"),
        (Stop, {"damping": -1}, "接觸阻尼"),
        (Stop, {"limit": "none"}, "擋塊"),
        (AngleStop, {"upper": Quantity(1, "m")}, "上限"),
    ],
)
def test_wrong_link_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_link_parameters_accept_other_units():
    assert Spring("彈簧", {"stiffness": Quantity(2, "N/mm")}).params["stiffness"] == 2000
    block = AngleStop("極限", {"lower": Quantity(-90, "deg"), "upper": Quantity(90, "deg")})
    assert force_of(block, 1.57, 0) == 0 and force_of(block, 1.58, 0) > 0


def test_swapped_position_and_speed_are_refused():
    net = Net()
    block = net.add(MASS, "質量")
    with pytest.raises(LabControlError):
        net.add("mechanical.spring", "彈簧", None, a=(block, "v"))
        compile_model(net.model)


def test_tuning_links_while_running():
    """執行中改變彈簧常數與不受力的位置：新的平衡點和手算相同，不能改變擋塊的埠。"""
    net, x, v = oscillator("平移", 1.0, 100.0, 20.0, 0.0, 0.0)
    spring = next(n.id for n in net.model.nodes if n.name == "彈簧")
    wall = net.add("mechanical.stop", "擋塊", None, a=x, va=v)
    net.add("output.terminator", "終端", None, u=(wall, "f"))

    def change(simulation):
        simulation.tune(spring, {"stiffness": 400, "rest": 0.25})
        simulation.tune(wall, {"upper": 0.5, "damping": 0})
        for params in ({"between": True}, {"limit": "upper"}, {"upper": -2}):
            with pytest.raises(ParameterError):
                simulation.tune(wall, params)

    t, found = net.run(x, stop=2, then=change)
    assert found[t <= 2] == pytest.approx(0, abs=1e-15)
    assert found[-1] == pytest.approx(0.25, abs=1e-6)


def test_linearization_with_links_and_a_stop():
    """沒有接觸時擋塊不影響極點；壓在擋塊上時，剛度與阻尼直接相加。"""
    for push, stiffness, damping in ((0.0, 50, 4), (100.0, 1050, 9)):
        net, x, v = oscillator("平移", 2.0, 50.0, 4.0, 0.0, 0.0)
        source = net.add("sources.constant", "推力", {"value": push})
        block = x[0]
        net.model.set_params(block, {"signs": "--+-"})
        params = {"lower": -1, "upper": 1, "stiffness": 1000, "damping": 5}
        wall = net.add("mechanical.stop", "擋塊", params, a=x, va=v)
        net.join(block, f3=(source, "y"), f4=(wall, "f"))
        guess = equilibrium(net.model)
        a = linearize(net.model, "推力", [x], guess).system.a
        assert a == pytest.approx(np.array([[0, 1], [-stiffness / 2, -damping / 2]]), abs=1e-4)


def test_links_file_round_trip_gives_the_same_result():
    net = Net()
    first = net.add(INERTIA, "一", {"inertia": 0.02, "signs": "---", "initial_speed": 5})
    second = net.add(INERTIA, "二", {"inertia": 0.05, "signs": "+++"})
    ends = {"a": (first, "angle"), "b": (second, "angle")}
    rates = {"a": (first, "w"), "b": (second, "w")}
    params = {"stiffness": Quantity(3, "N*m/rad"), "rest": Quantity(2, "deg")}
    links = [
        net.add("mechanical.torsion_spring", "軸", params, **ends),
        net.add("mechanical.rotary_damper", "阻尼", {"damping": 0.01}, **rates),
        net.add(
            "mechanical.angle_stop",
            "間隙",
            {"between": True, "upper": Quantity(5, "deg"), "stiffness": 50, "damping": 0.02},
            **ends,
            va=(first, "w"),
            vb=(second, "w"),
        ),
    ]
    for i, link in enumerate(links, 1):
        for body in (first, second):
            net.join(body, **{f"t{i}": (link, "t")})
    refs = [(first, "w"), (second, "angle"), (links[2], "t")]
    before = net.run(*refs, stop=0.5, step="0.001")
    assert before[3].max() > 0  # 確實碰到擋塊
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.5, step="0.001"), before)
