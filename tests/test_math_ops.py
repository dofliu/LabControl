"""數學模組。預期值逐元素以 Python 的 math 模組、有理數或解析解計算，不使用被測的算式。"""

import math
import random
import re
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from labcontrol.blocks import math_ops, sources
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model, Severity
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import BlockSpec, ParameterError, PortSpec, SampleTime
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

VARIABLE = ["rk45", "dop853", "radau"]
SHAPES = [(), (3,), (2, 3)]
INF, NAN = math.inf, math.nan
DOC = Path(__file__).parents[1] / "docs" / "blocks" / "math.md"


class Integrator(Block):
    """x' = u，x(0) = 0。"""

    spec = BlockSpec(
        "test.integrator",
        "積分",
        "測試",
        "測試用",
        (PortSpec("u", "輸入", feedthrough=False),),
        (PortSpec("y", "輸出"),),
        sample_time=SampleTime.continuous(),
    )

    def initialize(self, context):
        return BlockState([0.0])

    def outputs(self, t, u, xc, xd):
        return (xc[0],)

    def derivatives(self, t, u, xc, xd):
        return np.array([u[0]])


class Sampler(Block):
    """每 0.2 秒取樣一次，輸出前一次的值。"""

    spec = BlockSpec(
        "test.sampler",
        "取樣",
        "測試",
        "測試用",
        (PortSpec("u", "輸入", feedthrough=False),),
        (PortSpec("y", "輸出"),),
        sample_time=SampleTime.discrete("0.2"),
    )

    def initialize(self, context):
        return BlockState(discrete=[0.0])

    def outputs(self, t, u, xc, xd):
        return (xd[0],)

    def update(self, t, u, xc, xd):
        return np.array([u[0]])


def build(blocks, links):
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源, 目標, 目標埠)。類型省略開頭。"""
    registry = BlockRegistry()
    registry.register(sources.BLOCKS + math_ops.BLOCKS)
    registry.register([Integrator, Sampler], "測試")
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


def calculate(kind, params, inputs):
    """在完整的模型中，以常數作為輸入計算一次；引擎會檢查輸出的型別與維度。"""
    names = [f"輸入{i}" for i in range(len(inputs))]
    blocks = {n: ("sources.constant", {"value": v}) for n, v in zip(names, inputs, strict=True)}
    model, ids = build({**blocks, "運算": (f"math.{kind}", params)}, [])
    ports = [p.name for p in model.node(ids["運算"]).block.input_ports]
    for name, port in zip(names, ports, strict=True):
        model.connect((ids[name], "y"), (ids["運算"], port))
    with Simulation(compile_model(model), 1) as sim, warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.start()
        return sim.signals[-1]


def apply(function, *values):
    with np.errstate(all="ignore"):
        block = math_ops.MathFunction("函數", {"function": function})
        return float(block.outputs(0, [np.float64(v) for v in values], None, None)[0])


def random_inputs(rng, count):
    """隨機混合純量與同一種維度的輸入，數值避開 0。"""
    shape = rng.choice(SHAPES)
    generator = np.random.default_rng(rng.randrange(2**32))
    shapes = [rng.choice([(), shape]) for _ in range(count)]
    values = [generator.uniform(0.5, 3, s) * generator.choice([-1, 1], s) for s in shapes]
    return values, max(shapes, key=len)


def elements(values, shape):
    """每個位置的輸入值，轉成 Python 浮點數。"""
    for index in np.ndindex(shape):
        yield index, [float(v[index] if np.ndim(v) else v) for v in values]


# --- 正常值：純量、向量、矩陣與混合 ---


@pytest.mark.parametrize("seed", range(20))
def test_sum_product_and_minmax_match_scalar_arithmetic(seed):
    rng = random.Random(seed)
    count = rng.randint(1, 5)
    values, shape = random_inputs(rng, count)
    signs = "".join(rng.choice("+-") for _ in range(count))
    operations = "".join(rng.choice("*/") for _ in range(count))
    total = calculate("sum", {"signs": signs}, values)
    product = calculate("product", {"operations": operations}, values)
    assert np.shape(total) == np.shape(product) == shape
    for index, row in elements(values, shape):
        exact = [Fraction(x) for x in row]
        wanted = sum(x if s == "+" else -x for s, x in zip(signs, exact, strict=True))
        assert total[index] == pytest.approx(float(wanted), rel=1e-14, abs=1e-14)
        wanted = math.prod(x if s == "*" else 1 / x for s, x in zip(operations, exact, strict=True))
        assert product[index] == pytest.approx(float(wanted), rel=1e-14)
    if count > 1:
        for function, choose in (("max", max), ("min", min)):
            result = calculate("minmax", {"function": function, "inputs": count}, values)
            assert np.shape(result) == shape
            assert all(result[index] == choose(row) for index, row in elements(values, shape))


@pytest.mark.parametrize("gain", SHAPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_gain_and_abs(gain, shape):
    generator = np.random.default_rng(1)
    k, u = generator.uniform(-2, 2, gain), generator.uniform(-2, 2, shape)
    if () not in (gain, shape) and gain != shape:
        with pytest.raises(CompileError, match="與增益的") as caught:
            calculate("gain", {"gain": k}, [u])
        assert (caught.value.problems[0].error.block, caught.value.problems[0].error.port) == (
            "運算",
            "u",
        )
        return
    result = calculate("gain", {"gain": k}, [u])
    assert np.shape(result) == max(gain, shape, key=len)
    for index, (a, b) in elements([k, u], np.shape(result)):
        assert result[index] == a * b
    magnitude = calculate("abs", {}, [u])
    assert all(magnitude[index] == math.fabs(x) for index, (x,) in elements([u], shape))


# 以不同的公式或標準函式庫計算；兩個輸入的函數以相同順序給值。
REFERENCE = {
    "sqrt": lambda x: math.exp(0.5 * math.log(x)),
    "signed_sqrt": lambda x: math.copysign(math.sqrt(abs(x)), x),
    "square": lambda x: float(Fraction(x) ** 2),
    "pow": math.pow,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "hypot": math.hypot,
    "mod": lambda a, b: float(Fraction(a) - Fraction(b) * (Fraction(a) // Fraction(b))),
    "sign": lambda x: (x > 0) - (x < 0),
    "round": lambda x: math.copysign(math.floor(abs(Fraction(x)) + Fraction(1, 2)), x),
    "floor": lambda x: Fraction(x).__floor__(),
    "ceil": lambda x: Fraction(x).__ceil__(),
}
RANGES = {
    **dict.fromkeys(["sqrt", "log", "log10", "pow"], (0.01, 4)),
    **dict.fromkeys(["asin", "acos"], (-1, 1)),
}


@pytest.mark.parametrize("name", math_ops._FUNCTIONS)
def test_functions_match_reference(name):
    generator = np.random.default_rng(2)
    count = len(math_ops._FUNCTIONS[name].inputs)
    for shape in SHAPES:
        for _ in range(20):
            values = [generator.uniform(*RANGES.get(name, (-4, 4)), shape) for _ in range(count)]
            result = calculate("function", {"function": name}, values)
            assert np.shape(result) == shape
            for index, row in elements(values, shape):
                assert result[index] == pytest.approx(REFERENCE[name](*row), rel=1e-13, abs=1e-14)


def test_function_reference_and_documentation_cover_every_choice():
    choices = list(math_ops.MathFunction.spec.params[0].choices)
    table = DOC.read_text("utf-8").split("### 可用的函數")[1].split("\n## ")[0]
    assert re.findall(r"^\| `(\w+)` \|", table, re.M) == choices == list(REFERENCE)


# --- 邊界值：除以零、定義域外、剛好一半 ---


@pytest.mark.parametrize(
    ("operations", "values", "wanted"),
    [
        ("*/", (1, 0), INF),
        ("*/", (-1, 0), -INF),
        ("*/", (0, 0), NAN),
        ("/", (0,), INF),
        ("/", (4,), 0.25),
        ("*/*", (1, 0, 0), NAN),
    ],
)
def test_division_by_zero(operations, values, wanted):
    assert calculate("product", {"operations": operations}, values) == pytest.approx(
        wanted, nan_ok=True
    )


def test_division_by_zero_affects_only_that_element():
    result = calculate("product", {"operations": "*/"}, [[1.0, 0.0, 6.0], [0.0, 0.0, 3.0]])
    assert result == pytest.approx([INF, NAN, 2], nan_ok=True)


@pytest.mark.parametrize(
    ("function", "values", "wanted"),
    [
        ("sqrt", (-1e-300,), NAN),
        ("sqrt", (0,), 0),
        ("signed_sqrt", (-4,), -2),
        ("signed_sqrt", (0,), 0),
        ("pow", (-8, 1 / 3), NAN),
        ("pow", (-2, 3), -8),
        ("pow", (0, -1), INF),
        ("pow", (0, 0), 1),
        ("exp", (709.7,), math.exp(709.7)),
        ("exp", (709.8,), INF),
        ("log", (0,), -INF),
        ("log", (-1,), NAN),
        ("log10", (0,), -INF),
        ("log10", (-1,), NAN),
        ("asin", (1,), math.pi / 2),
        ("asin", (math.nextafter(1, 2),), NAN),
        ("acos", (-1.1,), NAN),
        ("atan2", (0, 0), 0),
        ("atan2", (0, -1), math.pi),
        ("sinh", (-711,), -INF),
        ("cosh", (-711,), INF),
        ("tanh", (1000,), 1),
        ("hypot", (3e200, 4e200), 5e200),
        ("mod", (1, 0), NAN),
        ("mod", (-1, 3), 2),
        ("mod", (1, -3), -2),
        ("sign", (0,), 0),
        ("round", (0.5,), 1),
        ("round", (2.5,), 3),
        ("round", (-2.5,), -3),
        ("round", (0.49999999999999994,), 0),
        ("round", (2.0**52 + 1,), 2.0**52 + 1),
        ("round", (INF,), INF),
        ("floor", (-0.5,), -1),
        ("ceil", (-0.5,), 0),
    ],
)
def test_function_edges(function, values, wanted):
    assert apply(function, *values) == pytest.approx(wanted, rel=1e-15, nan_ok=True)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("function", ["max", "min"])
def test_minmax_propagates_nan(function, position):
    values = [np.float64(x) for x in (1, 2, 3)]
    values[position] = np.float64(NAN)
    block = math_ops.MinMax("比較", {"function": function, "inputs": 3})
    assert math.isnan(block.outputs(0, values, None, None)[0])


# --- 起因的說明 ---


def failure(blocks, links, solver, step="0.1", stop="3"):
    model, _ = build(blocks, links)
    with pytest.raises(DivergenceError) as caught:
        simulate(model, step, stop, solver)
    return caught.value


@pytest.mark.parametrize("solver", ["euler", "rk4", *VARIABLE])
def test_error_names_where_the_undefined_value_began(solver):
    """√(0.95 - t) 在步長中間變成 NaN，經過兩個模組後進入積分；另一個分支的無限大無關。"""
    error = failure(
        {
            "無關": ("math.product", {"operations": "/"}),
            "零": ("sources.constant", {"value": 0}),
            "水位": ("sources.ramp", {"initial_value": 0.95, "slope": -1}),
            "開根號": ("math.function", {}),
            "係數": ("math.gain", {"gain": 2}),
            "相加": ("math.sum", {}),
            "積分": ("test.integrator", {}),
        },
        [
            ("零", "無關", "u1"),
            ("水位", "開根號", "u"),
            ("開根號", "係數", "u"),
            ("零", "相加", "u1"),
            ("係數", "相加", "u2"),
            ("相加", "積分", "u"),
        ],
        solver,
    )
    assert error.block == "積分"
    assert "訊號最先在模組「開根號」的輸出「y」變成無限大或 NaN" in error.reason


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_error_names_the_division_at_the_start(solver):
    """1/t 在時刻 0 是無限大；RK4 之後的試算輸入都是有限值，仍要找出第一次試算的起因。"""
    error = failure(
        {
            "時間": ("sources.clock", {}),
            "倒數": ("math.product", {"operations": "/"}),
            "積分": ("test.integrator", {}),
        },
        [("時間", "倒數", "u1"), ("倒數", "積分", "u")],
        solver,
    )
    assert "訊號最先在模組「倒數」" in error.reason


def test_error_is_not_blamed_on_the_state_it_reached():
    """x' = 1/t - x：第一次試算後 x 變成無限大並經回授傳開，起因仍是除法。"""
    error = failure(
        {
            "時間": ("sources.clock", {}),
            "倒數": ("math.product", {"operations": "/"}),
            "積分": ("test.integrator", {}),
            "相減": ("math.sum", {"signs": "-+"}),
        },
        [
            ("時間", "倒數", "u1"),
            ("積分", "相減", "u1"),
            ("倒數", "相減", "u2"),
            ("相減", "積分", "u"),
        ],
        "rk4",
    )
    assert "訊號最先在模組「倒數」" in error.reason


def test_error_names_the_origin_for_discrete_states():
    error = failure(
        {
            "時間": ("sources.clock", {}),
            "倒數": ("math.product", {"operations": "/"}),
            "取樣": ("test.sampler", {}),
        },
        [("時間", "倒數", "u1"), ("倒數", "取樣", "u")],
        "rk4",
    )
    assert error.block == "取樣" and "「倒數」" in error.reason


def test_undefined_values_outside_states_do_not_stop_the_simulation():
    model, _ = build(
        {
            "時間": ("sources.ramp", {"initial_value": 0.5, "slope": -1}),
            "根": ("math.function", {}),
        },
        [("時間", "根", "u")],
    )
    t, _, y = simulate(model, "0.25", "1")
    assert len(t) == 5 and y == pytest.approx([0.5**0.5, 0.5, 0, NAN, NAN], nan_ok=True)


# --- 變步長求解：停在轉折與跳變的時刻 ---


def integrate(source, block, solver, stop, extra=()):
    """回傳時刻、運算輸出與它的積分；整段是一個主要時間步，因此多出的時刻都是事件。"""
    blocks = {"來源": source, "運算": block, "積分": ("test.integrator", {}), **dict(extra)}
    ports = ["u"] if not extra else ["u1", "u2"]
    links = [(name, "運算", port) for name, port in zip(["來源", *dict(extra)], ports, strict=True)]
    model, _ = build(blocks, [*links, ("運算", "積分", "u")])
    t, _, y, x, *_ = simulate(model, stop, stop, solver, rtol=1e-9, atol=1e-12)
    return t, y, x


@pytest.mark.parametrize("solver", VARIABLE)
def test_corners_and_jumps_are_located(solver):
    line = ("sources.ramp", {"initial_value": -0.7})  # u = t - 0.7
    # 有跳變時，rk45 在事件時刻的內插較不準。
    close = {"abs": 1e-7 if solver == "rk45" else 5e-9}

    t, _, x = integrate(line, ("math.abs", {}), solver, "2")
    assert t == pytest.approx([0, 0.7, 2], abs=1e-14)
    assert x[-1] == pytest.approx((0.7**2 + 1.3**2) / 2, **close)

    t, y, x = integrate(line, ("math.function", {"function": "sign"}), solver, "2")
    assert t == pytest.approx([0, 0.7, 2], abs=1e-14)
    assert y[0] == -1 and y[-1] == 1 and x[-1] == pytest.approx(1.3 - 0.7, **close)

    limit = {"上限": ("sources.constant", {"value": 0.5})}
    t, _, x = integrate(line, ("math.minmax", {"function": "min"}), solver, "2", limit)
    assert t == pytest.approx([0, 1.2, 2], abs=1e-14)
    assert x[-1] == pytest.approx((0.5**2 - 0.7**2) / 2 + 0.5 * 0.8, **close)


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("slope", [1, -1])
@pytest.mark.parametrize(
    ("function", "shift", "reference"),
    [("floor", 0, math.floor), ("ceil", 0, math.ceil), ("round", 0.5, lambda u: round(u))],
)
def test_staircases_stop_at_every_edge(solver, slope, function, shift, reference):
    """u 由 0.2 開始，以每秒 ±1 變化；跳變在整數（或整數加 0.5）。"""
    line = ("sources.ramp", {"initial_value": 0.2, "slope": slope})
    t, _, x = integrate(line, ("math.function", {"function": function}), solver, "3")
    levels = [n + shift for n in range(-5, 6)]
    edges = sorted(e for e in ((n - 0.2) * slope for n in levels) if 0 < e < 3)
    assert t == pytest.approx([0, *edges, 3], abs=1e-14)
    # 每一段是常數，取中點的值。
    knots = [0, *edges, 3]
    area = sum(
        (b - a) * reference(0.2 + slope * (a + b) / 2)
        for a, b in zip(knots[:-1], knots[1:], strict=True)
    )
    # 每次事件的內插誤差約為相對容許誤差的 50 倍（rk45）或 2 倍，見架構文件；此處每題 3 次事件。
    tolerance = (50 if solver == "rk45" else 2) * 1e-9 * abs(area) * len(edges)
    assert x[-1] == pytest.approx(area, abs=tolerance)


@pytest.mark.parametrize("solver", VARIABLE)
def test_sawtooth_from_remainder(solver):
    divisor = {"除數": ("sources.constant", {"value": 0.8})}
    line = ("sources.ramp", {})
    t, _, x = integrate(line, ("math.function", {"function": "mod"}), solver, "2", divisor)
    assert t == pytest.approx([0, 0.8, 1.6, 2], abs=1e-14)
    assert x[-1] == pytest.approx(0.8**2 + 0.4**2 / 2, abs=1e-7 if solver == "rk45" else 5e-9)


def test_vector_crossings_are_watched_per_element():
    model, _ = build(
        {
            "時間": ("sources.ramp", {}),
            "位移": ("sources.constant", {"value": [0.3, 0.9, 5.0]}),
            "差": ("math.sum", {"signs": "+-"}),
            "大小": ("math.abs", {}),
        },
        [("時間", "差", "u1"), ("位移", "差", "u2"), ("差", "大小", "u")],
    )
    t, *_, y = simulate(model, 2, 2, "rk45")
    assert t == pytest.approx([0, 0.3, 0.9, 2], abs=1e-14)
    assert y[-1] == pytest.approx([1.7, 1.1, 3])


# --- 組成系統 ---


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_feedback_loop_matches_the_analytic_solution(solver):
    """x' = 3 (2 - x)，x(0) = 0：x = 2 (1 - e^(-3t))。"""
    model, _ = build(
        {
            "目標": ("sources.constant", {"value": 2}),
            "誤差": ("math.sum", {"signs": "+-"}),
            "控制": ("math.gain", {"gain": 3}),
            "積分": ("test.integrator", {}),
        },
        [
            ("目標", "誤差", "u1"),
            ("積分", "誤差", "u2"),
            ("誤差", "控制", "u"),
            ("控制", "積分", "u"),
        ],
    )
    t, *_, x = simulate(model, "0.01", 2, solver, rtol=1e-9, atol=1e-12)
    # RK4 的單步誤差約 (3h)^5/120，累積後約 1e-8。
    assert x == pytest.approx(2 * (1 - np.exp(-3 * t)), abs=2e-8)


def test_torricelli_outflow_empties_the_tank():
    """h' = -√h，h(0) = 1：h = (1 - t/2)²，在 t = 2 流空。液位以 1 + 積分表示。"""
    model, _ = build(
        {
            "初始": ("sources.constant", {"value": 1}),
            "液位": ("math.sum", {}),
            "流速": ("math.function", {"function": "signed_sqrt"}),
            "流出": ("math.gain", {"gain": -1}),
            "積分": ("test.integrator", {}),
        },
        [
            ("初始", "液位", "u1"),
            ("積分", "液位", "u2"),
            ("液位", "流速", "u"),
            ("流速", "流出", "u"),
            ("流出", "積分", "u"),
        ],
    )
    t, _, level, *_ = simulate(model, "0.01", "1.9")
    assert level == pytest.approx((1 - t / 2) ** 2, abs=1e-8)


def test_discrete_inputs_are_computed_only_at_sample_times():
    model, ids = build(
        {
            "時間": ("sources.clock", {}),
            "取樣": ("test.sampler", {}),
            "倍率": ("math.gain", {"gain": 10}),
        },
        [("時間", "取樣", "u"), ("取樣", "倍率", "u")],
    )
    plan = compile_model(model)
    times = {s.block_id: s.sample_time for s in plan.steps}
    assert times[ids["倍率"]] == SampleTime.discrete("0.2")
    *_, y = simulate(model, "0.1", "0.7")
    assert y == pytest.approx([0, 0, 0, 0, 2, 2, 4, 4])


# --- 執行中調整參數 ---


@pytest.mark.parametrize(
    ("kind", "params", "change", "wanted", "refused"),
    [
        ("sum", {"signs": "++"}, {"signs": "-+"}, -4, {"signs": "+++"}),
        ("product", {"operations": "**"}, {"operations": "*/"}, 3, {"operations": "*"}),
        ("minmax", {}, {"function": "min"}, 2, {"inputs": 3}),
    ],
)
def test_tuning_two_input_blocks(kind, params, change, wanted, refused):
    model, ids = build(
        {
            "甲": ("sources.constant", {"value": 6}),
            "乙": ("sources.constant", {"value": 2}),
            "運算": (f"math.{kind}", params),
        },
        [("甲", "運算", "u1"), ("乙", "運算", "u2")],
    )
    with Simulation(compile_model(model), 1) as sim:
        sim.run(1)
        sim.tune(ids["運算"], change)
        assert sim.signals[-1] == wanted
        with pytest.raises(ParameterError, match="停止模擬後再修改"):
            sim.tune(ids["運算"], refused)
        sim.run(2)
        assert sim.signals[-1] == wanted


@pytest.mark.parametrize("old", [2.0, [1.0, 2.0], [[1.0, 2.0]]])
@pytest.mark.parametrize("new", [3.0, [3.0, 4.0], [3.0, 4.0, 5.0], [[3.0, 4.0]]])
def test_gain_keeps_its_shape_while_running(old, new):
    model, ids = build(
        {"輸入": ("sources.constant", {"value": 2}), "倍率": ("math.gain", {"gain": old})},
        [("輸入", "倍率", "u")],
    )
    with Simulation(compile_model(model), 1) as sim:
        sim.run(1)
        if np.shape(old) == np.shape(new):
            sim.tune(ids["倍率"], {"gain": new})
            assert np.array_equal(sim.signals[-1], 2 * np.array(new))
        else:
            with pytest.raises(ParameterError, match="停止模擬後再修改"):
                sim.tune(ids["倍率"], {"gain": new})
            assert np.array_equal(sim.signals[-1], 2 * np.array(old))


def test_function_cannot_change_while_running():
    block = math_ops.MathFunction("函數", {})
    with pytest.raises(ParameterError, match="不能在執行中調整"):
        block.tune({"function": "sign"})


# --- 錯誤輸入 ---


@pytest.mark.parametrize(
    ("cls", "params", "text"),
    [
        ("Sum", {"signs": ""}, "正負號"),
        ("Sum", {"signs": "+ -"}, "正負號"),
        ("Sum", {"signs": "＋－"}, "正負號"),
        ("Sum", {"signs": "+" * 33}, "正負號"),
        ("Sum", {"signs": 2}, "正負號"),
        ("Product", {"operations": "+"}, "運算符號"),
        ("Gain", {"gain": NAN}, "增益"),
        ("Gain", {"gain": "2"}, "增益"),
        ("MinMax", {"inputs": 1}, "輸入個數"),
        ("MinMax", {"inputs": 33}, "輸入個數"),
        ("MinMax", {"function": "mean"}, "運算"),
        ("MathFunction", {"function": "gamma"}, "函數"),
        ("Abs", {"gain": 1}, "沒有參數"),
    ],
)
def test_bad_parameters_are_explained(cls, params, text):
    with pytest.raises(ParameterError, match=text) as caught:
        getattr(math_ops, cls)("運算甲", params)
    assert caught.value.block == "運算甲" and caught.value.fix


def test_limits_on_the_number_of_inputs_are_usable():
    assert calculate("sum", {"signs": "+" * 32}, range(32)) == 496
    assert calculate("minmax", {"inputs": 32}, range(32)) == 31


@pytest.mark.parametrize("kind", ["sum", "product", "minmax"])
def test_mismatched_inputs_name_the_port(kind):
    with pytest.raises(CompileError) as caught:
        calculate(kind, {}, [[1.0, 2.0], [1.0, 2.0, 3.0]])
    error = caught.value.problems[0].error
    assert (error.block, error.port) == ("運算", "u2")


def test_angles_are_checked():
    clock, wave = ("sources.clock", {}), ("math.function", {"function": "sin"})
    with pytest.raises(SignalError, match="rad"):
        build({"時間": clock, "波": wave}, [("時間", "波", "u")])
    model, ids = build(
        {"角度": ("math.function", {"function": "atan"}), "波": wave}, [("角度", "波", "u")]
    )
    problems = model.check().problems
    assert not [p for p in problems if p.severity is Severity.HINT and p.block_id == ids["波"]]
