"""連續動態模組。預期值來自解析解、矩陣指數、SciPy 或 python-control，不使用被測的算式。"""

import math

import control
import numpy as np
import pytest
from scipy import signal
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from labcontrol.blocks import continuous
from labcontrol.blocks.library import BUILTIN_BLOCKS
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import BlockSpec, ParameterError, PortSpec, SampleTime
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

VARIABLE = ["rk45", "dop853", "radau"]
ALL = ["rk4", *VARIABLE]
TIGHT = {"rtol": 1e-10, "atol": 1e-12}


class Hold(Block):
    """每 0.1 秒取樣並保持，沒有延遲。"""

    spec = BlockSpec(
        "test.hold",
        "保持",
        "測試",
        "測試用",
        (PortSpec("u", "輸入"),),
        (PortSpec("y", "輸出"),),
        sample_time=SampleTime.discrete("0.1"),
    )

    def outputs(self, t, u, xc, xd):
        return (u[0],)


class Counter(Block):
    """每個主要時間步加 1，用來計算停下的次數。"""

    spec = BlockSpec("test.counter", "計數", "測試", "測試用", outputs=(PortSpec("y", "輸出"),),
                     sample_time=SampleTime.continuous())  # fmt: skip

    def initialize(self, context):
        return BlockState(discrete=[0.0])

    def outputs(self, t, u, xc, xd):
        return (xd[0],)

    def update(self, t, u, xc, xd):
        return xd + 1


def build(blocks, links):
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源, 目標, 目標埠)。"""
    registry = BlockRegistry()
    registry.register(BUILTIN_BLOCKS)
    registry.register([Hold, Counter], "測試")
    model = Model(registry)
    ids = {}
    for name, (kind, params) in blocks.items():
        prefix = "" if kind.startswith("test.") else "labcontrol."
        ids[name] = model.add(prefix + kind, name, params)
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return model, ids


def simulate(model, step, stop, solver="rk4", **options):
    """回傳時刻與每個訊號的紀錄；訊號的順序與加入模組的順序相同。"""
    rows = []
    with Simulation(compile_model(model), step, solver, **options) as sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def respond(kind, params, source, step, stop, solver="rk4", **options):
    """一個訊號源接一個連續動態模組，回傳時刻與輸出。"""
    model, _ = build({"源": source, "系統": (f"continuous.{kind}", params)}, [("源", "系統", "u")])
    t, _, y = simulate(model, step, stop, solver, **options)
    return t, y


def constant(value):
    return ("sources.constant", {"value": value})


def cosine(**params):
    return ("sources.sine", {"phase": math.pi / 2, "frequency": 1 / (2 * math.pi), **params})


# --- 積分 ---


@pytest.mark.parametrize("solver", ALL)
@pytest.mark.parametrize(
    ("initial", "rate"),
    [
        (2.0, 3.0),
        (0.5, [1.0, -2.0]),
        ([1.0, 2.0], 3.0),
        ([1.0, 2.0], [3.0, -4.0]),
        ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[1.0, 0.0, -1.0], [2.0, 0.5, 3.0]]),
        ([1.0], 1.0),
    ],
)
def test_integral_of_a_constant(solver, initial, rate):
    t, y = respond("integrator", {"initial_value": initial}, constant(rate), "0.1", 1, solver)
    for time, value in zip(t, y, strict=True):
        expected = np.array(initial) + np.array(rate) * time
        assert value.shape == expected.shape and value == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("solver", ALL)
def test_integral_of_a_cosine(solver):
    t, y = respond("integrator", {}, cosine(), "0.05", 10, solver, **TIGHT)
    # 對只與時間有關的輸入，RK4 等於 Simpson 法：誤差約 h^4/2880，約 2e-9。
    assert y == pytest.approx(np.sin(t), abs=1e-8)


def limited_cosine(t):
    """x' = cos t、x(0) = 0，限制在 -1 到 0.5 之間。

    30° 碰到上限，90° 離開後 x = sin t - 0.5，210° 碰到下限，270° 離開後 x = sin t，之後重複。
    """
    angle = np.degrees(t) % 360
    s = np.sin(t)
    return np.select([angle < 30, angle < 90, angle < 210, angle < 270], [s, 0.5, s - 0.5, -1.0], s)


@pytest.mark.parametrize("solver", VARIABLE)
def test_limits_match_the_analytic_solution(solver):
    params = {"limit": "both", "lower": -1, "upper": 0.5}
    t, y = respond("integrator", params, cosine(), "0.5", 20, solver, **TIGHT)
    assert y == pytest.approx(limited_cosine(t), abs=1e-7 if solver == "rk45" else 1e-8)
    assert y.max() == 0.5 and y.min() == -1.0  # 完全相等，不會超過
    # 碰到與離開的時刻都停下。離開時斜率為 0，時刻只受正弦的捨入誤差影響。
    extra = t[np.abs(t * 2 - np.round(t * 2)) > 1e-9]
    turns = [k * 360 + a for k in range(4) for a in (30, 90, 210, 270)]
    wanted = [math.radians(a) for a in turns if math.radians(a) < 20]
    assert extra == pytest.approx(wanted, abs=1e-7)


def test_limits_converge_with_fixed_steps():
    params = {"limit": "both", "lower": -1, "upper": 0.5}
    errors = []
    for step in ("0.01", "0.001"):
        t, y = respond("integrator", params, cosine(), step, 20)
        errors.append(np.abs(y - limited_cosine(t)).max())
        assert y.max() == 0.5 and y.min() == -1.0
    # 碰到上下限後就沒有誤差；離開時的誤差是步長的平方。
    assert errors[0] < 2e-4 and errors[1] < 2e-6


@pytest.mark.parametrize("solver", ["euler", *ALL])
def test_no_windup_at_the_limit(solver):
    """推向上限 5 秒後反向：立刻離開，不必先抵消超過的部分。"""
    source = ("sources.step", {"step_time": 5, "initial_value": 1, "final_value": -1})
    params = {"limit": "upper", "upper": 2}
    t, y = respond("integrator", params, source, "0.5", 9, solver)
    assert y == pytest.approx(np.where(t < 5, np.minimum(t, 2), 7 - t), abs=1e-12)


@pytest.mark.parametrize("solver", ALL)
def test_each_element_has_its_own_limit_state(solver):
    params = {"limit": "both", "lower": -1, "upper": 1, "initial_value": [0, 0, 0.5]}
    t, y = respond("integrator", params, constant([1, -2, 0]), "0.25", 2, solver)
    expected = [np.minimum(t, 1), np.maximum(-2 * t, -1), np.full(t.size, 0.5)]
    assert y.T == pytest.approx(np.array(expected), abs=1e-12)


@pytest.mark.parametrize("solver", ALL)
@pytest.mark.parametrize(
    ("limit", "rate", "final"),
    [("upper", 1, 1), ("upper", -1, -3), ("lower", 1, 3), ("lower", -1, -1), ("none", 1, 3)],
)
def test_one_sided_limits(solver, limit, rate, final):
    _, y = respond("integrator", {"limit": limit}, constant(rate), "0.5", 3, solver)
    assert y[-1] == pytest.approx(final, abs=1e-12)


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("outward", [True, False])
@pytest.mark.parametrize("side", [1, -1])
def test_starting_at_the_limit_with_zero_input(solver, outward, side):
    """由界限開始，輸入由剛好 0 往外或往內，都不可超過界限，也不可在一步之內算錯。"""
    limit = {"limit": "upper", "upper": 1} if side > 0 else {"limit": "lower", "lower": -1}
    model, _ = build(
        {
            "源": cosine(phase=0),
            "方向": ("math.gain", {"gain": side if outward else -side}),
            "積分": ("continuous.integrator", {"initial_value": side, **limit}),
        },
        [("源", "方向", "u"), ("方向", "積分", "u")],
    )
    t, _, rate, y = simulate(model, 4, 8, solver, **TIGHT)
    assert rate[0] == 0
    # sin t 往外推：停住到 π，之後 x = 1 + (-1 - cos t) = -cos t，3π 才再碰到。往內：x = cos t。
    pushed = np.where(t < math.pi, 1.0, -np.cos(t))
    assert y * side == pytest.approx(pushed if outward else np.cos(t), abs=1e-7)
    assert (y * side).max() <= 1


def test_limited_integrator_stops_only_when_needed():
    blocks = {"源": constant(1), "計數": ("test.counter", {})}
    for limit, stops in [("none", 1), ("upper", 2)]:
        blocks["積分"] = ("continuous.integrator", {"limit": limit})
        t, *_ = simulate(build(blocks, [("源", "積分", "u")])[0], 5, 5, "rk45")
        assert len(t) == stops + 1


def test_limits_can_be_tuned():
    model, ids = build(
        {"源": constant(1), "積分": ("continuous.integrator", {"limit": "both", "upper": 3})},
        [("源", "積分", "u")],
    )
    for solver in ALL:
        with Simulation(compile_model(model), 1, solver) as sim:
            sim.run(2)
            assert sim.signals[-1] == pytest.approx(2)
            sim.tune(ids["積分"], {"upper": 1.5})  # 低於目前的值：立刻拉回
            assert sim.signals[-1] == 1.5
            sim.run(3)
            assert sim.signals[-1] == 1.5
            with pytest.raises(ParameterError, match="沒有小於"):
                sim.tune(ids["積分"], {"lower": 1.5})
            sim.tune(ids["積分"], {"upper": 5})  # 放寬後由 1.5 繼續
            sim.run(5)
            assert sim.signals[-1] == pytest.approx(3.5, abs=1e-12)


@pytest.mark.parametrize("solver", ALL)
def test_oscillator_loop_needs_only_the_initial_value(solver):
    """x'' = -x 以向量積分器組成：維度由初始值決定，迴路可以推導。"""
    model, _ = build(
        {
            "x": ("continuous.integrator", {"initial_value": 1}),
            "v": ("continuous.integrator", {}),
            "負": ("math.gain", {"gain": -1}),
        },
        [("v", "x", "u"), ("x", "負", "u"), ("負", "v", "u")],
    )
    t, x, v, _ = simulate(model, "0.01", 10, solver, **TIGHT)
    assert x == pytest.approx(np.cos(t), abs=5e-9)
    assert v == pytest.approx(-np.sin(t), abs=5e-9)


@pytest.mark.parametrize("solver", ALL)
def test_vector_feedback_takes_its_size_from_the_initial_value(solver):
    model, _ = build(
        {
            "x": ("continuous.integrator", {"initial_value": [1, 2]}),
            "衰減": ("math.gain", {"gain": -0.5}),
        },
        [("x", "衰減", "u"), ("衰減", "x", "u")],
    )
    t, x, _ = simulate(model, "0.01", 2, solver, **TIGHT)
    assert x == pytest.approx(np.outer(np.exp(-t / 2), [1, 2]), abs=1e-9)


def test_infinite_input_is_reported():
    model, _ = build(
        {
            "零": constant(0),
            "倒數": ("math.product", {"operations": "/"}),
            "積分": ("continuous.integrator", {"limit": "upper"}),
        },
        [("零", "倒數", "u1"), ("倒數", "積分", "u")],
    )
    with pytest.raises(DivergenceError, match="倒數"):
        simulate(model, 1, 2)


# --- 轉移函數 ---


def second_order_step(t, w, z):
    """w² / (s² + 2 z w s + w²) 的單位步階響應。"""
    if z == 1:
        return 1 - np.exp(-w * t) * (1 + w * t)
    if z < 1:
        wd = w * math.sqrt(1 - z * z)
        return 1 - np.exp(-z * w * t) * (np.cos(wd * t) + z * w / wd * np.sin(wd * t))
    p, q = (w * (z + s * math.sqrt(z * z - 1)) for s in (1, -1))
    return 1 + (q * np.exp(-p * t) - p * np.exp(-q * t)) / (p - q)


@pytest.mark.parametrize("solver", ALL)
def test_first_order_step(solver):
    """3 / (2 s + 1)：y = 3 (1 - e^(-t/2))。"""
    params = {"numerator": [3], "denominator": [2, 1]}
    t, y = respond("transfer_function", params, constant(1), "0.01", 10, solver, **TIGHT)
    assert y == pytest.approx(3 * (1 - np.exp(-t / 2)), abs=1e-9)


@pytest.mark.parametrize("solver", ALL)
@pytest.mark.parametrize("damping", [0, 0.2, 0.7, 1, 3])
def test_second_order_step(solver, damping):
    w = 2.0
    params = {"numerator": [w * w], "denominator": [1, 2 * damping * w, w * w]}
    t, y = respond("transfer_function", params, constant(1), "0.01", 5, solver, **TIGHT)
    # RK4 的誤差約 (極點大小 × h)^4 的數量級，最快的極點約 12 rad/s。
    assert y == pytest.approx(second_order_step(t, w, damping), abs=2e-6 if damping > 1 else 1e-7)


@pytest.mark.parametrize("w", [1e-4, 1e6])
def test_default_tolerances_work_for_very_slow_and_fast_systems(w):
    """係數相差很大時（例如 RLC 電路），預設的絕對誤差仍然適用。"""
    params = {"numerator": [w * w], "denominator": [1, 0.4 * w, w * w]}
    t, y = respond("transfer_function", params, constant(1), 1 / w, 20 / w, "rk45")
    assert len(t) == 21
    assert y == pytest.approx(second_order_step(t, w, 0.2), abs=1e-5)


def test_slow_high_order_system_with_default_tolerances():
    """w³ / (s + w)³、w = 1e-6：內部狀態只有約 1e-12，遠小於預設的絕對誤差 1e-9，輸出仍須準確。"""
    w = 1e-6
    params = {"numerator": [w**3], "denominator": np.poly([-w] * 3)}
    t, y = respond("transfer_function", params, constant(1), 5 / w, 20 / w, "rk45")
    x = w * t
    assert y == pytest.approx(1 - np.exp(-x) * (1 + x + x * x / 2), abs=1e-5)


@pytest.mark.parametrize("seed", range(8))
def test_random_transfer_functions_match_scipy_and_control(seed):
    generator = np.random.default_rng(seed)
    order = 1 + seed % 5
    poles = -generator.uniform(0.3, 3, order).astype(complex)
    for i in range(0, order - 1, 2):  # 部分改成共軛極點
        poles[i : i + 2] = complex(poles[i].real, 2) * np.array([1, 0]) + np.array(
            [0, complex(poles[i].real, -2)]
        )
    denominator = np.real(np.poly(poles)) * generator.uniform(0.5, 5)
    numerator = generator.uniform(-2, 2, generator.integers(1, order + 2))
    params = {"numerator": numerator, "denominator": denominator}
    t, y = respond("transfer_function", params, cosine(), "0.01", 5, "dop853", **TIGHT)
    u = np.cos(t)
    system = control.ss(*signal.tf2ss(numerator, denominator))
    # 獨立以 solve_ivp 積分 SciPy 的狀態空間（控制標準型，與被測的實現不同）。
    a, b, c, d = signal.tf2ss(numerator, denominator)
    states = solve_ivp(lambda s, x: a @ x + b[:, 0] * math.cos(s), (0, 5), np.zeros(order),
                       "DOP853", t, rtol=1e-12, atol=1e-13).y  # fmt: skip
    assert y == pytest.approx((c @ states)[0] + d[0, 0] * u, abs=1e-8)
    # python-control 對輸入做線性內插，誤差約 h²/8 × 增益。
    other = control.forced_response(system, t, u).outputs
    assert y == pytest.approx(other, abs=1e-3)


@pytest.mark.parametrize("solver", ALL)
def test_double_integrator_and_leading_zeros(solver):
    """[0, 2] / [0, 1, 0, 0] = 2 / s²：y = t²。"""
    params = {"numerator": [0, 0, 0, 0, 2], "denominator": [0, 1, 0, 0]}
    t, y = respond("transfer_function", params, constant(1), "0.1", 3, solver)
    assert y == pytest.approx(t**2, abs=1e-9)


def test_direct_feedthrough_depends_on_the_degrees():
    for numerator, denominator, direct in [
        ([1], [1, 1], False),
        ([1, 0], [1, 1], True),
        ([2], [4], True),
        ([0], [4], False),
        ([0, 1], [1, 1], False),
    ]:
        block = continuous.TransferFunction(
            "系統", {"numerator": numerator, "denominator": denominator}
        )
        assert block.input_ports[0].feedthrough is direct


def test_high_pass_and_pure_gain():
    # s / (s + 1) 的步階響應 e^-t；時刻 0 就有輸出。
    t, y = respond(
        "transfer_function", {"numerator": [1, 0], "denominator": [1, 1]}, constant(1), "0.01", 3
    )
    assert y == pytest.approx(np.exp(-t), abs=1e-9)
    t, y = respond("transfer_function", {"numerator": [3], "denominator": [2]}, constant(4), 1, 3)
    assert y.tolist() == [6] * 4
    _, y = respond(
        "transfer_function", {"numerator": [0], "denominator": [1, 1]}, constant(4), 1, 3
    )
    assert y.tolist() == [0] * 4


@pytest.mark.parametrize("solver", ALL)
def test_unity_feedback_loop(solver):
    """受控體 1 / (s (s + 1)) 加增益 4 的單位回授：4 / (s² + s + 4)。"""
    model, _ = build(
        {
            "目標": constant(1),
            "誤差": ("math.sum", {"signs": "+-"}),
            "增益": ("math.gain", {"gain": 4}),
            "受控體": ("continuous.transfer_function", {"denominator": [1, 1, 0]}),
        },
        [
            ("目標", "誤差", "u1"),
            ("受控體", "誤差", "u2"),
            ("誤差", "增益", "u"),
            ("增益", "受控體", "u"),
        ],
    )
    t, *_, y = simulate(model, "0.01", 10, solver, **TIGHT)
    assert y == pytest.approx(second_order_step(t, 2, 0.25), abs=1e-8)


def test_direct_feedthrough_makes_an_algebraic_loop():
    blocks = {"系統": ("continuous.transfer_function", {"numerator": [1, 0]})}
    blocks["負"] = ("math.gain", {"gain": -1})
    model, _ = build(blocks, [("系統", "負", "u"), ("負", "系統", "u")])
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(model)


@pytest.mark.parametrize("solver", ALL)
def test_discrete_input_is_held(solver):
    """輸入每 0.1 秒取樣並保持：與零階保持離散化的精確解相同。"""
    model, _ = build(
        {
            "源": cosine(),
            "保持": ("test.hold", {}),
            "系統": ("continuous.transfer_function", {"denominator": [1, 1]}),
        },
        [("源", "保持", "u"), ("保持", "系統", "u")],
    )
    t, *_, y = simulate(model, "0.05", 3, solver, **TIGHT)
    expected = [0.0]
    for k in range(30):
        expected.append(math.exp(-0.1) * expected[-1] + (1 - math.exp(-0.1)) * math.cos(0.1 * k))
    assert y[::2] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("solver", ALL)
def test_tuning_coefficients_keeps_the_output_continuous(solver):
    """第 1 秒把時間常數由 1 改為 0.25、增益由 1 改為 2。"""
    model, ids = build(
        {"源": constant(1), "系統": ("continuous.transfer_function", {})}, [("源", "系統", "u")]
    )
    with Simulation(compile_model(model), "0.01", solver, **TIGHT) as sim:
        sim.run(1)
        before = sim.signals[-1]
        sim.tune(ids["系統"], {"numerator": [2], "denominator": [0.25, 1]})
        assert sim.signals[-1] == before == pytest.approx(1 - math.exp(-1), abs=1e-9)
        sim.run(2)
        # RK4：極點 4 rad/s，誤差約 (0.04)^4/120 × 4。
        assert sim.signals[-1] == pytest.approx(2 + (before - 2) * math.exp(-4), abs=1e-7)
        for change, text in [
            ({"denominator": [1, 1, 1]}, "狀態個數"),
            ({"numerator": [1, 0]}, "直接饋通"),
            ({"numerator": [1, 0, 0]}, "無法實現"),
        ]:
            with pytest.raises(ParameterError, match=text):
                sim.tune(ids["系統"], change)
        assert sim.running
        sim.run(8)
        assert sim.signals[-1] == pytest.approx(2, abs=1e-9)


def test_tuning_a_second_order_system_matches_an_independent_integration():
    """調整後輸出與其斜率（輸入項之外）的意義不變：y'' + a1 y' + a2 y = b u 的可觀測型。"""
    model, ids = build(
        {
            "源": constant(1),
            "系統": ("continuous.transfer_function", {"numerator": [9], "denominator": [1, 1, 9]}),
        },
        [("源", "系統", "u")],
    )
    with Simulation(compile_model(model), "0.01", "dop853", **TIGHT) as sim:
        sim.run(1)
        sim.tune(ids["系統"], {"numerator": [4], "denominator": [1, 1, 4]})
        sim.run(2)
        result = sim.signals[-1]

    def slope(t, x):  # x1' = -a1 x1 + x2，x2' = -a2 x1 + b
        a1, a2, b = (1, 9, 9) if t < 1 else (1, 4, 4)
        return [-a1 * x[0] + x[1], -a2 * x[0] + b]

    middle = solve_ivp(slope, (0, 1 - 1e-15), [0, 0], "DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    final = solve_ivp(slope, (1, 2), middle, "DOP853", rtol=1e-12, atol=1e-13).y[0, -1]
    assert result == pytest.approx(final, abs=1e-8)


# --- 狀態空間 ---


@pytest.mark.parametrize("solver", ALL)
@pytest.mark.parametrize(("n", "m", "p"), [(1, 1, 1), (2, 1, 1), (3, 2, 1), (3, 1, 2), (4, 2, 3)])
@pytest.mark.parametrize("direct", [False, True])
def test_state_space_matches_the_matrix_exponential(solver, n, m, p, direct):
    generator = np.random.default_rng(100 * n + 10 * m + p)
    a = generator.uniform(-1, 1, (n, n)) - 1.5 * np.eye(n)
    b, c = generator.uniform(-1, 1, (n, m)), generator.uniform(-1, 1, (p, n))
    d = generator.uniform(-1, 1, (p, m)) if direct else np.zeros((p, m))
    x0, u = generator.uniform(-1, 1, n), generator.uniform(-1, 1, m)
    params = {"a": a, "b": b, "c": c, "initial_state": x0, **({"d": d} if direct else {})}
    source = constant(u[0] if m == 1 else u)
    t, y = respond("state_space", params, source, "0.02", 2, solver, **TIGHT)
    assert y.shape == ((len(t),) if p == 1 else (len(t), p))
    # 把固定的輸入併入狀態後，矩陣指數就是精確解。
    whole = np.block([[a, b], [np.zeros((m, n + m))]])
    for time, value in zip(t[::10], y[::10], strict=True):
        z = expm(whole * time) @ np.concatenate([x0, u])
        assert np.atleast_1d(value) == pytest.approx(c @ z[:n] + d @ u, abs=2e-7)


def test_state_space_shorthand():
    """一維的 B 是一行、一維的 C 是一列，純量用於一階系統。"""
    full = {
        "a": [[0, 1], [-4, -1]],
        "b": [[0], [4]],
        "c": [[1, 0]],
        "d": [[0]],
        "initial_state": [1, 1],
    }
    short = {"a": [[0, 1], [-4, -1]], "b": [0, 4], "c": [1, 0], "initial_state": 1}
    results = [respond("state_space", p, constant(1), "0.1", 2)[1] for p in (full, short)]
    assert results[0].tolist() == results[1].tolist()
    t, y = respond(
        "state_space", {"a": -2, "b": 3, "c": 4, "d": 5, "initial_state": 1}, constant(1), "0.01", 2
    )
    assert y == pytest.approx(4 * (1.5 - 0.5 * np.exp(-2 * t)) + 5, abs=1e-7)


def test_state_space_equals_transfer_function():
    n, d = [1, 5, 2], [1, 3, 4, 7]
    a, b, c, e = signal.tf2ss(n, d)
    _, one = respond("transfer_function", {"numerator": n, "denominator": d}, cosine(), "0.1", 9,
                     "dop853", **TIGHT)  # fmt: skip
    _, two = respond("state_space", {"a": a, "b": b, "c": c, "d": e}, cosine(), "0.1", 9,
                     "dop853", **TIGHT)  # fmt: skip
    assert one == pytest.approx(two, abs=1e-8)


def test_tuning_the_state_space():
    model, ids = build(
        {"源": constant(1), "系統": ("continuous.state_space", {"initial_state": 3})},
        [("源", "系統", "u")],
    )
    with Simulation(compile_model(model), "0.01") as sim:
        sim.start()
        sim.tune(ids["系統"], {"a": -2, "c": 10})
        assert sim.signals[-1] == 30
        sim.run(1)
        assert sim.signals[-1] == pytest.approx(10 * (0.5 + 2.5 * math.exp(-2)), abs=1e-7)
        for change, text in [
            ({"a": -np.eye(2), "b": [1, 1], "c": [1, 1]}, "狀態個數"),
            ({"d": 1}, "直接饋通"),
            ({"b": [[1, 2]]}, "會改變埠"),
            ({"initial_state": 1}, "不能在執行中調整"),
        ]:
            with pytest.raises(ParameterError, match=text):
                sim.tune(ids["系統"], change)
        assert sim.running


# --- 錯誤輸入 ---


@pytest.mark.parametrize(
    ("cls", "params", "text"),
    [
        ("Integrator", {"limit": "both", "lower": 1, "upper": 1}, "沒有小於"),
        ("Integrator", {"limit": "yes"}, "限制"),
        ("Integrator", {"initial_value": math.nan}, "初始值"),
        ("Integrator", {"upper": math.inf}, "上限"),
        ("TransferFunction", {"numerator": [1, 0, 0]}, "分子是 2 次，高於分母的 1 次，無法實現"),
        ("TransferFunction", {"numerator": [1, 0], "denominator": [0, 5]}, "無法實現"),
        ("TransferFunction", {"denominator": [0, 0]}, "全部是 0"),
        ("TransferFunction", {"denominator": []}, "分母"),
        ("TransferFunction", {"numerator": [[1]]}, "分子"),
        ("TransferFunction", {"denominator": [1e-300, 1e300]}, "相差太大"),
        ("StateSpace", {"a": [[1, 2]]}, "「A」是1×2 的矩陣，應為1×1 的矩陣"),
        ("StateSpace", {"a": [-1, 2]}, "A"),
        ("StateSpace", {"b": [1, 2]}, "「B」是2×1 的矩陣，應為1×1 的矩陣"),
        ("StateSpace", {"c": [1, 2]}, "「C」是1×2 的矩陣，應為1×1 的矩陣"),
        ("StateSpace", {"b": [[1, 2]], "d": 1}, "「D」是1×1 的矩陣，應為1×2 的矩陣"),
        ("StateSpace", {"initial_state": [1, 2]}, "初始狀態"),
    ],
)
def test_bad_parameters_are_explained(cls, params, text):
    with pytest.raises(ParameterError, match=text) as caught:
        getattr(continuous, cls)("模組甲", params)
    assert caught.value.block == "模組甲" and caught.value.fix


def test_initial_value_outside_the_limits_is_rejected_at_start():
    for initial in (2, -2, [0, 2]):
        with pytest.raises(ParameterError, match="初始值") as caught:
            respond("integrator", {"limit": "both", "initial_value": initial}, constant(0), 1, 1)
        assert caught.value.block == "系統"


@pytest.mark.parametrize(
    ("kind", "params", "value", "text"),
    [
        ("integrator", {"initial_value": [1, 2]}, [1, 2, 3], "長度 3"),
        ("transfer_function", {}, [1, 2], "需要純量"),
        ("state_space", {"b": [[1, 2]]}, 1, "長度 2"),
    ],
)
def test_wrong_dimensions_are_explained(kind, params, value, text):
    with pytest.raises((CompileError, SignalError), match=text):
        respond(kind, params, constant(value), 1, 1)
