"""質量與慣量。預期值由解析解、矩陣指數或 SciPy 獨立積分取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from labcontrol.blocks.library import load_library
from labcontrol.blocks.mechanical import Inertia, Mass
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
