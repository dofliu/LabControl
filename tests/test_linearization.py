"""模型的線性化與平衡點：和手算的偏微分、複數步進的微分、python-control 及模擬的結果比對。"""

import math
from pathlib import Path

import control
import numpy as np
import pytest
from scipy.linalg import expm

from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.systems import Stability, transfer_function
from labcontrol.blocks.library import BUILTIN_BLOCKS
from labcontrol.core.block import Block, BlockState
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import BlockSpec, PortSpec, SampleTime
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.linearization import (
    LinearizationError,
    equilibrium,
    linearize,
    operating_point,
)
from labcontrol.engine.simulation import Simulation
from labcontrol.engine.slopes import slope


class Remember(Block):
    """輸出前一個時間步的輸入，以連續方式執行。"""

    spec = BlockSpec(
        "test.remember",
        "記住",
        "測試",
        "測試用",
        (PortSpec("u", "輸入"),),
        (PortSpec("y", "輸出"),),
        sample_time=SampleTime.continuous(),
    )

    def initialize(self, context):
        return BlockState(discrete=np.zeros(1))

    def outputs(self, t, u, xc, xd):
        return (u[0] - xd[0],)

    def update(self, t, u, xc, xd):
        return np.array([u[0]])


REGISTRY = BlockRegistry()
REGISTRY.register(BUILTIN_BLOCKS)
REGISTRY.register([Remember], "測試")


class Net:
    """以算式般的寫法組成方塊圖；每個方法傳回輸出埠。"""

    def __init__(self):
        self.model = Model(REGISTRY)

    def add(self, kind, name=None, params=None, **inputs):
        kind = kind if kind.startswith("test.") else f"labcontrol.{kind}"
        block = self.model.add(kind, name, params or {})
        for port, source in inputs.items():
            self.model.connect(source, (block, port))
        return (block, self.model.node(block).block.output_ports[0].name)

    def const(self, value, name=None):
        return self.add("sources.constant", name, {"value": value})

    def sum(self, signs, *sources, name=None):
        ports = {f"u{i}": s for i, s in enumerate(sources, 1)}
        return self.add("math.sum", name, {"signs": signs}, **ports)

    def mul(self, operations, *sources, name=None):
        ports = {f"u{i}": s for i, s in enumerate(sources, 1)}
        return self.add("math.product", name, {"operations": operations}, **ports)

    def gain(self, k, u, name=None):
        return self.add("math.gain", name, {"gain": k}, u=u)

    def fn(self, function, u, name=None):
        return self.add("math.function", name, {"function": function}, u=u)

    def integral(self, name, initial=0.0, **params):
        return self.add("continuous.integrator", name, {"initial_value": initial, **params})

    def feed(self, source, target, port="u"):
        self.model.connect(source, (target[0], port))


def through(kind, value, params=None, **options):
    """輸入 → 模組 → 積分，在輸入等於 ``value`` 時線性化。"""
    net = Net()
    u = net.const(value, "輸入")
    y = net.add(kind, "受測", params, u=u)
    net.feed(y, net.integral("積分"))
    return linearize(net.model, "輸入", "受測", operating_point(net.model, 0), **options)


# --- 手算的例子 ---

M, m, L, G = 1.2, 0.3, 0.45, 9.81


def cart_pole(state, force):
    """直立時角度是 0；可以代入複數。"""
    _, v, a, w = state
    s, c = np.sin(a), np.cos(a)
    acceleration = (force + m * L * w * w * s - m * G * s * c) / (M + m * s * s)
    return np.array([v, acceleration, w, (G * s - c * acceleration) / L])


def pendulum_model(initial=(0.0, 0.0, 0.0, 0.0), force=0.0):
    net = Net()
    f = net.const(force, "推力")
    x, v, a, w = (
        net.integral(n, x0)
        for n, x0 in zip(("位置", "速度", "角度", "角速度"), initial, strict=True)
    )
    net.feed(v, x)
    net.feed(w, a)
    s, c = net.fn("sin", a), net.fn("cos", a)
    spin = net.gain(m * L, net.mul("***", w, w, s))
    pull = net.gain(m * G, net.mul("**", s, c))
    mass = net.sum("++", net.const(M), net.gain(m, net.mul("**", s, s)))
    acceleration = net.mul("*/", net.sum("++-", f, spin, pull), mass)
    net.feed(acceleration, v)
    net.feed(net.gain(1 / L, net.sum("+-", net.gain(G, s), net.mul("**", c, acceleration))), w)
    return net.model


def test_upright_pendulum_matches_the_hand_derivation():
    model = pendulum_model()
    result = linearize(model, "推力", ["位置", "角度"], equilibrium(model))
    a = [[0, 1, 0, 0], [0, 0, -m * G / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * G / (M * L), 0]]
    assert result.states == ("位置", "速度", "角度", "角速度")
    assert np.allclose(result.system.a, a, rtol=1e-9, atol=1e-12)
    assert np.allclose(result.system.b.T, [[0, 1 / M, 0, -1 / (M * L)]], rtol=1e-9, atol=1e-12)
    assert np.array_equal(result.system.c, [[1, 0, 0, 0], [0, 0, 1, 0]])
    assert not result.system.d.any()
    assert result.system.continuous and result.system.stability is Stability.UNSTABLE
    assert not [n for n in result.notes if "平衡點" in n]


@pytest.mark.parametrize("position", [0.0, 0.4])
@pytest.mark.parametrize("start", [-0.3, 0.05, 0.5])
def test_upright_balance_is_found_from_a_tilted_start(start, position):
    """平衡時角度、速度與推力都剛好是 0，沒有可以比較的大小，仍要能前進並確認。"""
    model = pendulum_model((position, 0, start, 0))
    still = equilibrium(model)  # 推力固定為 0，位置不能由條件決定
    assert still.value("角度") == 0 and still.value("位置") == position
    assert any("「位置」不能由條件決定" in n for n in still.notes)
    # 推力由程式決定，位置與角度都有希望的數值
    wanted = {"位置": position + 0.1, "角度": 0}
    point = equilibrium(model, free={"推力": 1.0}, outputs=wanted)
    assert point.value("位置") == pytest.approx(position + 0.1, rel=1e-12)
    assert [point.value(n) for n in ("推力", "速度", "角度", "角速度")] == [0, 0, 0, 0]
    assert not point.notes
    result = linearize(model, "推力", "角度", point)
    assert not [n for n in result.notes if "不是平衡點" in n]


@pytest.mark.parametrize("start", [3.0, 2.5, -3.3])
def test_hanging_balance_is_found_from_nearby(start):
    """下垂時 sin(π) 的捨入誤差和正弦本身一樣大，不能因此當成不平衡。"""
    model = pendulum_model((0, 0, start, 0))
    for point in (
        equilibrium(model),
        equilibrium(model, free={"推力": 0}, outputs={"位置": 0, "角度": None}),
    ):
        assert point.value("角度") == pytest.approx(math.copysign(math.pi, start), rel=1e-14)


def test_small_balance_is_not_rounded_to_zero():
    """x' = 1e-12 - x 的平衡點是 1e-12，雖然比起始值 1 小得多，但不是捨入誤差。"""
    net = Net()
    x = net.integral("x", 1.0)
    net.feed(net.sum("+-", net.const(1e-12, "輸入"), x), x)
    assert equilibrium(net.model).value("x") == pytest.approx(1e-12, rel=1e-9)


def test_impossible_balance_near_zero_is_still_refused():
    """數值很小不代表平衡：固定的推力只有 1e-12 N 時，直立的推車仍會一直加速。"""
    with pytest.raises(LabControlError, match="找不到平衡點"):
        equilibrium(pendulum_model(force=1e-12), outputs={"角度": 0, "位置": None})


def test_pendulum_away_from_the_top_matches_complex_step_derivatives():
    rng = np.random.default_rng(1)
    for _ in range(10):
        state, force = rng.normal(size=4) * [1, 2, 2, 3], float(rng.normal() * 5)
        model = pendulum_model(state, force)
        result = linearize(model, "推力", ["位置", "角度"], operating_point(model, 0))
        step = 1e-30j
        a = np.array([cart_pole(state + step * e, force).imag / 1e-30 for e in np.eye(4)]).T
        b = cart_pole(state.astype(complex), force + step).imag / 1e-30
        assert np.allclose(result.system.a, a, rtol=1e-7, atol=1e-8)
        assert np.allclose(result.system.b[:, 0], b, rtol=1e-7, atol=1e-8)
        assert any("不是平衡點" in n for n in result.notes)
        assert np.array_equal(result.state_values, state) and result.input_values[0] == force


A1, A2, K1, K2 = 0.02, 0.03, 4e-4, 3e-4


def tanks(flow=2e-4, start=0.1):
    net = Net()
    q = net.const(flow, "進水")
    levels = [net.integral(n, start) for n in ("水位一", "水位二")]
    drains = [net.gain(k, net.fn("sqrt", h)) for k, h in zip((K1, K2), levels, strict=True)]
    net.feed(net.gain(1 / A1, net.sum("+-", q, drains[0])), levels[0])
    net.feed(net.gain(1 / A2, net.sum("+-", *drains)), levels[1])
    return net.model


@pytest.mark.parametrize("start", [0.0, 1e-3, 0.1, 5.0])
def test_tanks_settle_and_linearize_like_the_hand_derivation(start):
    q = 2e-4
    model = tanks(q, start)
    point = equilibrium(model)
    h1, h2 = (q / K1) ** 2, (q / K2) ** 2
    assert point.value("水位一") == pytest.approx(h1, rel=1e-9)
    assert point.value("水位二") == pytest.approx(h2, rel=1e-9)
    s1, s2 = K1 / (2 * math.sqrt(h1)), K2 / (2 * math.sqrt(h2))
    system = linearize(model, "進水", "水位二", point).system
    assert np.allclose(system.a, [[-s1 / A1, 0], [s1 / A2, -s2 / A2]], rtol=1e-8)
    assert np.allclose(system.b, [[1 / A1], [0]], rtol=1e-9)
    assert not point.notes


def test_equilibrium_finds_the_input_for_a_wanted_output():
    model = tanks()
    point = equilibrium(model, free={"進水": 1e-4}, outputs={"水位二": 0.25})
    assert point.value("進水") == pytest.approx(K2 * 0.5, rel=1e-9)
    assert point.value("水位一") == pytest.approx((K2 * 0.5 / K1) ** 2, rel=1e-9)
    # 只在工作點改變輸入，模型的常數不變
    result = linearize(model, "進水", "水位二", point)
    assert result.input_values[0] == pytest.approx(K2 * 0.5)
    assert result.output_values[0] == pytest.approx(0.25)
    assert result.system.steady_gain[0, 0] == pytest.approx(2 * 0.5 / K2, rel=1e-7)


def test_prediction_matches_a_simulation_with_a_small_change():
    model = tanks()
    point = equilibrium(model)
    system = linearize(model, "進水", "水位二", point).system
    change = 1e-8
    moved = tanks(2e-4 + change)
    for block, state in point.states.items():
        if state.continuous.size:
            moved.set_params(block, {"initial_value": float(state.continuous[0])})
    settings = SimulationSettings(step="0.5", solver="dop853", rtol=1e-12, atol=1e-15)
    found = operating_point(moved, 60, settings).value("水位二") - point.value("水位二")
    whole = np.zeros((3, 3))
    whole[:2, :2], whole[:2, 2:] = system.a * 60, system.b * 60
    assert found == pytest.approx((system.c @ expm(whole)[:2, 2])[0] * change, rel=1e-4)


# --- 迴路的斷開與閉合 ---


def motor_loop(**pid):
    net = Net()
    r = net.const(2.0, "命令")
    motor = net.add(
        "continuous.transfer_function", "馬達", {"numerator": [3], "denominator": [0.5, 1]}
    )
    controller = net.add("control.pid", "控制器", {"kp": 0.8, "ki": 2.0, **pid}, setpoint=r)
    net.feed(motor, controller, "measurement")
    net.feed(controller, motor)
    return net.model


def same_response(system, other):
    points = 1j * np.logspace(-2, 2, 25)
    if not system.continuous:
        points = np.exp(1j * np.linspace(0.01, 3.1, 25))
    values = np.array([other(p) for p in points]) if callable(other) else other.evaluate(points)
    return np.allclose(system.evaluate(points).ravel(), np.ravel(values), rtol=1e-8)


def test_loop_can_be_opened_or_kept():
    model = motor_loop()
    point = equilibrium(model)
    assert point.value("馬達") == pytest.approx(2) and point.value("控制器") == pytest.approx(2 / 3)
    plant = transfer_function([3], [0.5, 1])
    pi = transfer_function([0.8, 2], [1, 0])

    opened = linearize(model, "控制器", "馬達", point)
    assert opened.system.order == 1 and same_response(opened.system, plant)
    assert any("「控制器」的狀態不影響" in n for n in opened.notes)

    whole = linearize(model, "命令", "馬達", point)
    assert whole.system.order == 2 and whole.system.stable  # 不使用的微分濾波不是狀態
    assert same_response(whole.system, feedback(series(pi, plant)))

    disturbed = linearize(model, "控制器", "馬達", point, closed=True)
    assert same_response(disturbed.system, feedback(plant, pi))

    # 同一個訊號當成輸入與輸出：繞一圈的增益；不斷開時是靈敏度
    around = linearize(model, "控制器", "控制器", point)
    assert same_response(around.system, series(plant, pi, -1))
    sensitivity = linearize(model, "控制器", "控制器", point, closed=True)
    assert same_response(sensitivity.system, feedback(1, series(plant, pi)))


def test_motor_example_with_a_sampled_controller():
    """範例的控制器每 1 ms 取樣，受控體是連續的；由控制器的輸出斷開後，和電樞方程式比對。"""
    path = Path(__file__).parents[1] / "examples" / "dc_motor_speed.lcmodel"
    opened = load_model(path, REGISTRY)
    point = operating_point(opened.model, "0.3", opened.settings)
    result = linearize(opened.model, ["速度控制器", "負載轉矩"], "轉速", point)
    resistance, inductance, k, friction, inertia = 2.0, 1e-3, 0.05, 1e-5, 5e-5
    whole = [inductance * inertia, inductance * friction + resistance * inertia]
    whole.append(resistance * friction + k * k)
    voltage = transfer_function([k], whole)
    load = transfer_function([-inductance, -resistance], whole)
    assert result.system.continuous and result.states == ("電流", "轉速")
    points = 1j * np.logspace(-1, 5, 30)
    for column, expected in enumerate((voltage, load)):
        found = result.system.channel(0, column).evaluate(points)
        assert np.allclose(found, expected.evaluate(points), rtol=1e-8)
    with pytest.raises(LinearizationError, match="「速度控制器」"):
        linearize(opened.model, "目標轉速", "轉速", point)


def test_derivative_action_and_measurement_mode():
    model = motor_loop(kd=0.1, filter_time=0.05, derivative_on="measurement")
    whole = linearize(model, "命令", "馬達", equilibrium(model)).system
    s = control.tf("s")
    plant, d = 3 / (0.5 * s + 1), 0.1 * s / (0.05 * s + 1)
    expected = plant * (0.8 + 2 / s) / (1 + plant * (0.8 + 2 / s + d))
    assert same_response(whole, expected)
    # 在時刻 0 尚未更新記號，仍得到相同的結果
    assert same_response(
        linearize(model, "命令", "馬達", operating_point(model, 0)).system, expected
    )


def test_saturated_controller_is_reported():
    model = motor_loop(limit="both", lower=-0.5, upper=0.5)
    point = equilibrium(model, outputs={"馬達": None})
    result = linearize(model, "命令", "馬達", point)
    assert point.value("馬達") == pytest.approx(1.5)
    assert result.system.steady_gain[0, 0] == 0
    assert any("「命令」在工作點附近不影響" in n for n in result.notes)


def test_several_vector_signals():
    net = Net()
    a = np.array([[-1.0, 2.0], [0.5, -3.0]])
    b, c = np.array([[1.0, 0.0], [2.0, 1.0]]), np.array([[1.0, 1.0], [0.0, 4.0]])
    u = net.const([1.0, 2.0], "輸入")
    y = net.add("continuous.state_space", "受控體", {"a": a, "b": b, "c": c}, u=u)
    net.gain([2.0, 3.0], net.add("math.product", "平方", {"operations": "**"}, u1=y, u2=y), "輸出")
    point = equilibrium(net.model)
    steady = -c @ np.linalg.solve(a, b @ [1, 2])
    result = linearize(net.model, "輸入", ["輸出", "受控體"], point)
    assert np.allclose(point.value("受控體"), steady)
    assert np.array_equal(result.system.a, a) and np.array_equal(result.system.b, b)
    assert np.allclose(result.system.c, np.vstack([np.diag([2, 3]) * 2 * steady @ c, c]), rtol=1e-9)
    assert result.inputs == ("輸入[0]", "輸入[1]")
    assert result.outputs == ("輸出[0]", "輸出[1]", "受控體[0]", "受控體[1]")
    assert result.states == ("受控體[0]", "受控體[1]")


# --- 轉折 ---

DEAD = "nonlinear.dead_zone"


@pytest.mark.parametrize(
    ("kind", "params", "value", "expected"),
    [
        ("nonlinear.saturation", {}, 0.999999, 1),
        ("nonlinear.saturation", {}, 1.000001, 0),
        (DEAD, {}, 0.3, 0),
        (DEAD, {}, -0.5001, 1),
        ("math.abs", {}, -1e-7, -1),
        ("math.function", {"function": "floor"}, 1000.5, 0),
        ("math.function", {"function": "mod"}, 7.25, 1),
        ("math.function", {"function": "square"}, 0.0, 0),
        ("math.function", {"function": "sin"}, 1e4, math.cos(1e4)),
        ("math.function", {"function": "exp"}, 20.0, math.exp(20)),
        ("math.function", {"function": "sqrt"}, 1e-8, 0.5e4),
        ("math.function", {"function": "log"}, 1e-9, 1e9),
        ("nonlinear.hysteresis", {}, 0.2, 0),
        ("nonlinear.hysteresis", {}, 0.5, 0),  # 剛到門檻時已經切換，稍微退回也不會切換回去
    ],
)
def test_slope_near_and_away_from_kinks(kind, params, value, expected):
    if params.get("function") == "mod":
        net = Net()
        u = net.const(value, "輸入")
        net.add(kind, "受測", params, u1=u, u2=net.const(2.0))
        result = linearize(net.model, "輸入", "受測", operating_point(net.model, 0))
    else:
        result = through(kind, value, params)
    assert result.system.d[0, 0] == pytest.approx(expected, rel=1e-6, abs=1e-12)
    flat = expected == 0 and kind != "math.function"
    assert any("不隨輸入改變" in n for n in result.notes) == (
        flat or params.get("function") in ("floor", "square")
    )


@pytest.mark.parametrize(
    ("kind", "params", "value", "message"),
    [
        ("nonlinear.saturation", {}, 1.0, "輸入減少時 1，增加時 0"),
        ("nonlinear.saturation", {}, 1 - 1e-12, "太接近轉折點"),
        (DEAD, {}, 0.5, "輸入減少時 0，增加時 1"),
        ("math.abs", {}, 0.0, "輸入減少時 -1，增加時 1"),
        ("math.function", {"function": "sqrt"}, 0.0, "沒有確定的斜率"),
        ("math.function", {"function": "signed_sqrt"}, 0.0, "沒有確定的斜率"),
        ("math.function", {"function": "sign"}, 0.0, "沒有確定的斜率"),
        ("math.function", {"function": "floor"}, 3.0, "沒有確定的斜率"),
        ("test.remember", {}, 1.0, "立即改變"),
        ("actuators.position_servo", {}, 0.0015, "自行決定的時刻"),
    ],
)
def test_no_single_slope_is_explained(kind, params, value, message):
    with pytest.raises(LinearizationError, match=message) as caught:
        through(kind, value, params)
    assert caught.value.block == "受測" and caught.value.fix


def test_kink_that_the_input_does_not_reach_is_ignored():
    net = Net()
    u = net.const(1.0, "輸入")
    limited = net.add("nonlinear.saturation", None, {}, u=net.const(1.0))
    net.mul("**", u, limited, name="輸出")
    assert linearize(net.model, "輸入", "輸出", operating_point(net.model, 0)).system.d == 1


def test_undeclared_kinks_and_singularities_in_a_function():
    def none(x):
        return np.zeros(0)

    kinked = slope(lambda x: np.array([abs(x - 2), x**3, np.tanh(x / 1e-6)]), none, 2.0)
    assert list(kinked.problems) == [0] and "減少時 -1，增加時 1" in kinked.problems[0]
    assert kinked.values[1] == pytest.approx(12, rel=1e-10)
    sharp = slope(lambda x: np.array([np.tanh(x / 1e-6), np.sin(2 * np.pi * x * 32)]), none, 0.0)
    assert not sharp.problems
    assert np.allclose(sharp.values, [1e6, 64 * np.pi], rtol=1e-8)


def test_limited_integrator():
    net = Net()
    u = net.const(0.3, "輸入")
    x = net.integral("水量", 1.0, limit="both", lower=0.0, upper=1.0)
    net.feed(u, x)
    stuck = linearize(net.model, "輸入", "水量", operating_point(net.model, 0))
    assert stuck.system.order == 0 and stuck.system.d == 0  # 往外推，停在上限
    assert any("視為常數" in n for n in stuck.notes)
    net.model.set_params(x[0], {"initial_value": 0.5})
    inside = linearize(net.model, "輸入", "水量", operating_point(net.model, 0))
    assert inside.system.order == 1 and inside.system.b == 1


# --- 離散與多取樣率 ---


def sampled_loop(period=0.1, plant_period=0.1):
    net = Net()
    r = net.const(1.0, "命令")
    timing = {"period": plant_period}
    plant = net.add(
        "discrete.transfer_function",
        "受控體",
        {"numerator": [0.2], "denominator": [1, -0.9], **timing},
    )
    pid = {"kp": 0.5, "ki": 1.0, "kd": 0.02, "timing": "discrete", "period": period}
    controller = net.add("control.pid", "控制器", pid, setpoint=r)
    net.feed(plant, controller, "measurement")
    net.feed(controller, plant)
    return net.model


def test_sampled_loop_is_a_discrete_system():
    model = sampled_loop()
    point = equilibrium(model)
    assert point.value("受控體") == pytest.approx(1) and point.value("控制器") == pytest.approx(0.5)
    result = linearize(model, "命令", "受控體", point)
    assert result.system.sample_time == 0.1 and result.system.order == 3
    # 後向差分的 PID：積分項在輸出之後更新，微分濾波時間加上一個週期
    z = control.tf("z")
    z.dt = 0.1
    lag = 0.01 + 0.1
    derivative = 0.02 / lag * (z - 1) / (z - 1 + 0.1 / lag)
    controller = 0.5 + 0.1 / (z - 1) + derivative
    plant = 0.2 / (z - 0.9)
    assert same_response(result.system, controller * plant / (1 + controller * plant))


def test_discrete_step_matches_the_simulation():
    model = sampled_loop()
    system = linearize(model, "命令", "受控體", equilibrium(model)).system
    x, expected = np.zeros(3), []
    for _ in range(20):
        expected.append((system.c @ x)[0])
        x = system.a @ x + system.b[:, 0]
    found = []
    plan = compile_model(model)
    at = next(i for i, s in enumerate(plan.signals) if s.label == "受控體")
    with Simulation(plan, "0.1") as simulation:
        simulation.run("1.9", lambda s: found.append(s.signals[at]))
    # 由靜止開始，且模型是線性的，因此變化量就是實際的值；第一步的微分也相同
    assert np.allclose(found, expected, atol=1e-10)


def test_mixed_and_multirate_models_are_explained():
    net = Net()
    r = net.const(1.0, "命令")
    motor = net.add("continuous.transfer_function", "馬達", {"numerator": [2]})
    pid = {"kp": 0.5, "ki": 1.0, "timing": "discrete", "period": 0.1}
    controller = net.add("control.pid", "控制器", pid, setpoint=r)
    net.feed(motor, controller, "measurement")
    net.feed(controller, motor)
    point = equilibrium(net.model)
    assert point.value("馬達") == pytest.approx(1)
    with pytest.raises(
        LinearizationError, match="連續的動態（「馬達」）與取樣的模組（「控制器」）"
    ):
        linearize(net.model, "命令", "馬達", point)
    # 在交界斷開就能分別取得
    assert same_response(
        linearize(net.model, "控制器", "馬達", point).system, transfer_function([2], [1, 1])
    )
    part = linearize(net.model, "馬達", "控制器", point).system
    assert part.sample_time == 0.1 and part.evaluate(-1)[0, 0] == pytest.approx(-0.5 + 0.05)

    model = sampled_loop(0.2, 0.1)
    with pytest.raises(LinearizationError, match=r"2 種取樣時刻.*每 0\.1 秒.*每 0\.2 秒"):
        linearize(model, "命令", "受控體", equilibrium(model))


def test_kink_after_a_sampler():
    net = Net()
    u = net.const(1.0, "輸入")
    net.add(
        "nonlinear.saturation", "限制", {}, u=net.add("discrete.zero_order_hold", None, {}, u=u)
    )
    with pytest.raises(LinearizationError, match="輸入減少時 1，增加時 0"):
        linearize(net.model, "輸入", "限制", operating_point(net.model, 0))
    point = equilibrium(net.model, inputs={"輸入": 1 - 1e-6})
    result = linearize(net.model, "輸入", "限制", point)
    assert result.system.d == 1 and result.system.sample_time == 0.1


def test_sampled_part_without_the_input_is_held():
    net = Net()
    held = net.add("discrete.zero_order_hold", "取樣", {"period": 0.1}, u=net.add("sources.clock"))
    x = net.integral("積分")
    net.feed(net.mul("**", net.const(3.0, "輸入"), held), x)
    result = linearize(
        net.model,
        "輸入",
        "積分",
        operating_point(net.model, "0.25", SimulationSettings(step="0.05")),
    )
    assert result.system.b == pytest.approx(0.2)  # 0.2 秒取樣後保持，不是 0.25
    assert any("「取樣」不受輸入影響" in n for n in result.notes)


@pytest.mark.parametrize(
    ("kind", "params", "expected"),
    [
        ("signal.filter", {}, None),
        ("signal.fir", {"coefficients": [0.2, 0.3, 0.5]}, lambda z: 0.2 + 0.3 / z + 0.5 / z**2),
        ("signal.moving_average", {"count": 3}, lambda z: (1 + 1 / z + 1 / z**2) / 3),
        ("signal.rms", {"count": 3}, lambda z: (1 + 1 / z + 1 / z**2) / 3),
        ("discrete.unit_delay", {}, lambda z: 1 / z),
        ("discrete.zero_order_hold", {}, lambda z: 1),
    ],
)
def test_sampled_blocks(kind, params, expected):
    net = Net()
    net.add(kind, "受測", params, u=net.const(2.0, "輸入"))
    point = equilibrium(net.model)
    system = linearize(net.model, "輸入", "受測", point).system
    assert point.value("受測") == pytest.approx(2) and not system.continuous
    assert system.evaluate(1.0)[0, 0] == pytest.approx(1, rel=1e-9)
    if expected is not None:
        z = np.exp(0.7j)
        assert system.evaluate(z)[0, 0] == pytest.approx(expected(z), rel=1e-9)


# --- 平衡點 ---


def test_start_decides_which_equilibrium():
    model = pendulum_model()
    hanging = equilibrium(model, states={"角度": 3.0, "位置": 0.7})
    assert hanging.value("角度") == pytest.approx(math.pi)
    assert hanging.value("位置") == 0.7
    assert any("「位置」不能由條件決定" in n for n in hanging.notes)
    system = linearize(model, "推力", "角度", hanging).system
    assert system.a[1, 0] == pytest.approx(-(M + m) * G / (M * L), rel=1e-8)


def test_no_equilibrium_names_the_state():
    with pytest.raises(LinearizationError, match="「角速度」的變化率 -1.852"):
        equilibrium(pendulum_model(), inputs={"推力": 1.0}, outputs={"角度": 0.0})
    net = Net()
    net.feed(net.const(2.0, "輸入"), net.integral("水量"))
    with pytest.raises(LinearizationError, match="「水量」的變化率 2") as caught:
        equilibrium(net.model)
    assert "一直固定的積分" in caught.value.fix


def test_oscillating_switch_and_timed_blocks_have_no_equilibrium():
    net = Net()
    x = net.integral("溫度")
    relay = net.add("nonlinear.hysteresis", None, {"low_output": 1.0, "high_output": -1.0}, u=x)
    net.feed(relay, x)
    with pytest.raises(LinearizationError, match="找不到平衡點"):
        equilibrium(net.model)
    net = Net()
    net.add("actuators.position_servo", "伺服機", u=net.const(0.0015))
    with pytest.raises(LinearizationError, match="自行決定更新的時刻"):
        equilibrium(net.model)


def test_source_that_changes_with_time_is_mentioned():
    net = Net()
    net.feed(
        net.sum(
            "+-",
            net.add("sources.step", "步階", {"step_time": 1.0, "final_value": 3.0}),
            x := net.integral("狀態"),
        ),
        x,
    )
    before, after = equilibrium(net.model), equilibrium(net.model, time=2.0)
    assert before.value("狀態") == 0 and after.value("狀態") == pytest.approx(3)
    assert "「步階」會隨時間改變" in before.notes[-1]


def test_controller_is_left_out_when_only_the_plant_matters():
    model = motor_loop()
    with pytest.raises(LinearizationError, match="找不到平衡點") as caught:
        # 控制器由基本模組組成時，積分不可能平衡
        net = Net()
        plant = net.add("continuous.transfer_function", "受控體")
        error = net.sum("+-", net.const(5.0, "命令"), plant)
        part = net.integral("積分")
        net.feed(error, part)
        net.feed(net.sum("++", error, part, name="控制量"), plant)
        equilibrium(net.model, inputs={"控制量": 1.0})
    assert "「只算相關部分」" in caught.value.fix
    point = equilibrium(net.model, inputs={"控制量": 1.0}, outputs={"受控體": None})
    assert point.value("受控體") == pytest.approx(1)
    assert any("沒有處理「積分」" in n for n in point.notes)
    # 直接產生這個訊號的模組不必另外排除
    assert equilibrium(model, inputs={"控制器": 1.0}).value("馬達") == pytest.approx(3)
    held = linearize(model, "命令", "馬達", equilibrium(model, inputs={"控制器": 1.0}))
    assert any("「控制器」在工作點另外指定了數值" in n for n in held.notes)


def test_units_of_the_states_do_not_matter():
    # 每個狀態的單位相差 10⁶ 倍；平衡點的有效位數不變
    for scale in (1e-6, 1.0, 1e6):
        net = Net()
        x = net.integral("狀態", 0.2 * scale)
        cube = net.gain(scale, net.fn("square", net.gain(1 / scale, x)))
        net.feed(net.sum("+-", net.const(2 * scale), cube), x)
        assert equilibrium(net.model).value("狀態") == pytest.approx(math.sqrt(2) * scale, rel=1e-9)


def test_marks_are_not_states():
    """記號（在高位或低位、已有的筆數、是否已經開始、布林）不是狀態。"""
    net = Net()
    u = net.const(0.2, "輸入")
    held = net.add("discrete.zero_order_hold", None, {}, u=u)
    relay = net.add("nonlinear.hysteresis", "遲滯", {}, u=held)
    above = net.add("logic.compare", None, {}, u1=held, u2=net.const(0.0))
    late = net.add("discrete.unit_delay", None, {"kind": "boolean"}, u=above)
    chosen = net.add("logic.switch", "切換", {}, control=late, u1=held, u2=relay)
    average = net.add("signal.moving_average", "平均", {"count": 50}, u=held)
    filtered = net.add("signal.filter", "濾波", {}, u=held)
    # 在時刻 0 還沒有累積足夠的筆數，仍得到累積之後的關係
    for point in (operating_point(net.model, 0), equilibrium(net.model)):
        assert linearize(net.model, "輸入", "遲滯", point).system.order == 0
        assert linearize(net.model, "輸入", "切換", point).system.order == 0
        result = linearize(net.model, "輸入", "平均", point)
        assert result.system.order == 49
        assert result.system.evaluate(1.0)[0, 0] == pytest.approx(1)
        size = net.model.node(filtered[0]).block.sections.shape[0] * 2 + 2
        assert linearize(net.model, "輸入", "濾波", point).system.order == size
    assert average and chosen


def test_value_that_is_not_finite_is_explained():
    net = Net()
    net.gain(2.0, net.fn("log", net.const(-1.0, "輸入"), "對數"), "輸出")
    with pytest.raises(LinearizationError, match="無限大或 NaN") as caught:
        linearize(net.model, "輸入", "輸出", operating_point(net.model, 0))
    assert caught.value.block == "對數"


def test_small_but_real_drift_is_not_an_equilibrium():
    net = Net()
    net.feed(net.sum("+-", net.const(1.0), net.const(1 - 1e-7)), net.integral("水量"))
    with pytest.raises(LinearizationError, match="「水量」的變化率 1e-07"):
        equilibrium(net.model)
    # 0.1 + 0.2 - 0.3 不是 0，但只是捨入誤差
    net = Net()
    net.feed(net.sum("++-", *(net.const(x) for x in (0.1, 0.2, 0.3))), net.integral("水量", 5.0))
    assert equilibrium(net.model).value("水量") == 5


# --- 錯誤的輸入 ---


@pytest.mark.parametrize(
    ("run", "message"),
    [
        (lambda m, p: linearize(m, "沒有", "馬達", p), "沒有訊號「沒有」"),
        (lambda m, p: linearize(m, ("b9", "y"), "馬達", p), "沒有訊號「b9、y」"),
        (lambda m, p: linearize(m, [], "馬達", p), "沒有選擇輸入"),
        (lambda m, p: linearize(m, "命令", ["馬達", "馬達"], p), "重複的輸出"),
        (lambda m, p: linearize(tanks(), "進水", "水位一", p), "工作點和模型"),
        (lambda m, p: equilibrium(m, inputs={"命令": math.nan}), "不合規定"),
        (lambda m, p: equilibrium(m, inputs={"命令": [1, 2]}), "不合規定"),
        (lambda m, p: equilibrium(m, inputs={"命令": "x"}), "不合規定"),
        (lambda m, p: equilibrium(m, inputs={"命令": 1}, free={"命令": 1}), "指定了兩次"),
        (lambda m, p: equilibrium(m, inputs={"命令": 1}, outputs={"命令": 1}), "同時是"),
        (lambda m, p: equilibrium(m, states={"命令": 1}), "有狀態的模組"),
        (lambda m, p: equilibrium(m, states={"馬達": [1, 2, 3]}), "起始值"),
        (lambda m, p: equilibrium(m, time=math.inf), "時刻不是有限"),
        (
            lambda m, p: linearize(
                m, "控制器", "馬達", equilibrium(m, inputs={"控制器": 1}), closed=True
            ),
            "迴路是斷開的",
        ),
        (lambda m, p: operating_point(m, "0.015"), "整數倍"),
    ],
)
def test_wrong_input_is_explained(run, message):
    model = motor_loop()
    with pytest.raises(LabControlError, match=message) as caught:
        run(model, equilibrium(model))
    assert caught.value.fix


def test_boolean_signal_and_repeated_names():
    net = Net()
    u = net.const(1.0, "輸入")
    net.add("logic.compare", "比較", u1=u, u2=net.const(0.0))
    with pytest.raises(LinearizationError, match="不是數值"):
        linearize(net.model, "輸入", "比較", operating_point(net.model, 0))


def test_signals_by_identifier_and_inside_a_subsystem():
    model = motor_loop()
    ids = {n.name: k for k, n in zip(("b1", "b2", "b3"), model.nodes, strict=True)}
    point = equilibrium(model)
    a = linearize(model, (ids["控制器"], "y"), [(ids["馬達"], "y")], point).system
    assert np.array_equal(a.a, linearize(model, "控制器", "馬達", point).system.a)


def test_model_and_results_are_not_changed():
    model = tanks()
    before = model.state()
    point = equilibrium(model, free={"進水": 1e-4}, outputs={"水位二": 0.25})
    result = linearize(model, "進水", "水位二", point)
    assert model.state().same_as(before)
    for array in (result.system.a, result.system.d, result.state_values):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 1


@pytest.mark.parametrize("kind", [b.spec.type_id for b in BUILTIN_BLOCKS])
def test_every_builtin_block_gives_a_result_or_an_explanation(kind):
    """記號以外的離散狀態都是可以連續改變的數值：平衡之後，改變狀態不會產生例外。"""
    net = Net()
    # 預設的行程 0.1 m 容不下位置 0.3 m
    block = net.model.add(kind, None, {"stroke": 1.0} if kind.endswith("cylinder") else None)
    for port in net.model.node(block).block.input_ports:
        if port.kind in (None, SignalKind.NUMBER):
            shape = port.shape or ()
            net.model.connect(net.const(np.full(shape, 0.3)), (block, port.name))
        elif port.required:
            source = net.add("logic.compare", u1=net.const(1.0), u2=net.const(0.0))
            net.model.connect(source, (block, port.name))
    codes = net.model.pending_code
    net.model.approve_code(codes)
    node = net.model.node(block).block
    outputs = [(block, p.name) for p in node.output_ports if p.kind is SignalKind.NUMBER]
    inputs = [
        c.source
        for c in net.model.connections
        if c.target.block_id == block
        and net.model.node(c.source.block_id).block.output_ports[0].kind.name == "NUMBER"
    ]
    if not outputs or not inputs:
        return
    try:
        result = linearize(net.model, inputs, outputs, equilibrium(net.model))
    except LinearizationError as error:
        still_moving = ("mass", "inertia", "cart_pendulum", "dc_motor", "inductor", "capacitor")
        still_moving += ("stepper",)  # 負載 0.3 N·m 超過電流比例 0.3 時的保持力矩 0.12 N·m
        still_moving += ("pmsm",)  # 0.3 V 的堵轉力矩 0.06 × 0.6 = 0.036 N·m，擋不住 0.3 N·m
        still_moving += ("stepper_winding",)  # 兩相 0.3 V 的保持力矩 √2 × 0.2 × 0.2 = 0.057 N·m
        still_moving += ("fluid.tank",)  # 由空的開始，剛好在水位停在 0 的轉折點
        still_moving += ("pneumatic.cylinder",)  # 活塞一直以 0.3 m/s 移動
        assert kind.endswith(("position_servo", "integrator", "minmax", "peak", *still_moving)), error
        assert error.fix  # 固定的力、電壓或電流使狀態一直增加，沒有平衡點
    else:
        assert np.isfinite(result.system.a).all() and np.isfinite(result.system.d).all()


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 模型的線性化\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
