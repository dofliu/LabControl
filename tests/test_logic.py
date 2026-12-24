"""邏輯與路由模組。預期值逐元素以 Python 的比較、有理數或解析解計算，不使用被測的算式。"""

import itertools
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.blocks import logic, math_ops, sources
from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import SignalError, SignalKind
from labcontrol.core.spec import BlockSpec, ParameterError, PortSpec, SampleTime
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import Simulation, SimulationError

VARIABLE = ["rk45", "dop853", "radau"]
SHAPES = [(), (3,), (2, 3)]
INF, NAN = math.inf, math.nan
OPERATORS = list(logic.Compare.spec.params[0].choices)


class Integrator(Block):
    """x' = u。初始值由參數以外的類別屬性提供，供兩個狀態不同的測試使用。"""

    start = 0.0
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
        return BlockState([self.start])

    def outputs(self, t, u, xc, xd):
        return (xc[0],)

    def derivatives(self, t, u, xc, xd):
        return np.array([u[0]])


class IntegratorFromOne(Integrator):
    start = 1.0
    spec = BlockSpec(
        "test.from_one",
        "積分",
        "測試",
        "測試用",
        Integrator.spec.inputs,
        Integrator.spec.outputs,
        sample_time=SampleTime.continuous(),
    )


class Flags(Block):
    """固定的布林訊號。"""

    spec = BlockSpec(
        "test.flags",
        "布林",
        "測試",
        "測試用",
        outputs=(PortSpec("y", "輸出", SignalKind.BOOLEAN, shape=None),),
        params=(math_ops.Gain.spec.params[0],),  # 借用可接任何維度的參數
        sample_time=SampleTime.constant(),
    )

    def output_shapes(self, input_shapes):
        return (self.params["gain"].shape,)

    def outputs(self, t, u, xc, xd):
        return (self.params["gain"] != 0,)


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
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源或「來源.埠」, 目標, 目標埠)。"""
    registry = BlockRegistry()
    registry.register(sources.BLOCKS + math_ops.BLOCKS + logic.BLOCKS)
    registry.register([Integrator, IntegratorFromOne, Flags, Sampler], "測試")
    model = Model(registry)
    ids = {}
    for name, (kind, params) in blocks.items():
        prefix = "" if kind.startswith("test.") else "labcontrol."
        ids[name] = model.add(prefix + kind, name, params)
    for source, target, port in links:
        name, _, output = source.partition(".")
        model.connect((ids[name], output or "y"), (ids[target], port))
    return model, ids


def simulate(model, step, stop, solver="rk4", **options):
    """回傳時刻與每個訊號的紀錄；訊號的順序與加入模組的順序相同。"""
    rows = []
    with Simulation(compile_model(model), step, solver, **options) as sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def calculate(kind, params, inputs):
    """在完整的模型中計算一次，回傳所有輸出；引擎會檢查型別與維度。布林輸入自動使用布林來源。"""
    names = [f"輸入{i}" for i in range(len(inputs))]
    blocks = {
        n: ("test.flags", {"gain": np.asarray(v, float)})
        if np.asarray(v).dtype == bool
        else ("sources.constant", {"value": v})
        for n, v in zip(names, inputs, strict=True)
    }
    model, ids = build({**blocks, "運算": (f"logic.{kind}", params)}, [])
    ports = [p.name for p in model.node(ids["運算"]).block.input_ports]
    for name, port in zip(names, ports, strict=True):
        model.connect((ids[name], "y"), (ids["運算"], port))
    with Simulation(compile_model(model), 1) as sim:
        sim.start()
        return sim.signals[len(inputs) :]


def at(value, index):
    return value[index] if np.ndim(value) else value


def expected_comparison(symbol, a, b):
    a, b = Fraction(float(a)), Fraction(float(b))
    sign = (a > b) - (a < b)
    return (
        sign in {">": {1}, ">=": {0, 1}, "<": {-1}, "<=": {-1, 0}, "==": {0}, "!=": {-1, 1}}[symbol]
    )


# --- 比較 ---


@pytest.mark.parametrize("symbol", OPERATORS)
@pytest.mark.parametrize(
    "shapes", [(a, b) for a in SHAPES for b in SHAPES if () in (a, b) or a == b]
)
def test_compare_matches_exact_arithmetic(symbol, shapes):
    generator = np.random.default_rng(3)
    for _ in range(5):
        a, b = (generator.integers(-2, 3, s) / 10 for s in shapes)  # 數值少，常常相等
        (result,) = calculate("compare", {"operator": symbol}, [a, b])
        assert np.shape(result) == max(shapes, key=len)
        for index in np.ndindex(np.shape(result)):
            assert result[index] == expected_comparison(symbol, at(a, index), at(b, index))


@pytest.mark.parametrize(
    ("a", "b", "true"),
    [
        (NAN, 1, {"!="}),
        (NAN, NAN, {"!="}),
        (INF, INF, {">=", "<=", "=="}),
        (-INF, INF, {"<", "<=", "!="}),
        (0.0, -0.0, {">=", "<=", "=="}),
        (1.0, math.nextafter(1, 2), {"<", "<=", "!="}),
        (0.1 + 0.2, 0.3, {">", ">=", "!="}),
        (5e-324, 0, {">", ">=", "!="}),
    ],
)
def test_compare_edges(a, b, true):
    for symbol in OPERATORS:
        block = logic.Compare("比較", {"operator": symbol})
        with np.errstate(all="ignore"):
            u = (np.float64(a), np.float64(b))
            assert block.outputs(0, u, None, None)[0] == (symbol in true)
            # 零交越的正負號與輸出相同，且不會是 0。
            sign = block.zero_crossings(0, u, None, None)
        assert sign.shape == (1,)
        assert np.isnan(sign[0]) or (sign[0] > 0) == (symbol in true) and sign[0] != 0


# --- 邏輯 ---

TRUTH = {
    "and": all,
    "or": any,
    "nand": lambda row: not all(row),
    "nor": lambda row: not any(row),
    "xor": lambda row: row.count(True) in (1, 3, 5),
    "xnor": lambda row: row.count(True) in (0, 2, 4),
}


@pytest.mark.parametrize("name", TRUTH)
@pytest.mark.parametrize("count", [2, 3, 5])
def test_logic_truth_table(name, count):
    """每個輸入是一個向量，各元素涵蓋所有真假組合。"""
    rows = list(itertools.product([False, True], repeat=count))
    inputs = [np.array(column) for column in zip(*rows, strict=True)]
    (result,) = calculate("logic", {"operator": name, "inputs": count}, inputs)
    assert result.tolist() == [TRUTH[name](row) for row in rows]
    block = logic.Logic("邏輯", {"operator": name, "inputs": count})
    for row in rows:  # 純量
        assert block.outputs(0, [np.bool_(x) for x in row], None, None)[0] == TRUTH[name](row)


def test_not_has_one_input_and_logic_broadcasts_scalars():
    assert calculate("logic", {"operator": "not"}, [np.array([True, False])])[0].tolist() == [
        False,
        True,
    ]
    assert calculate("logic", {"operator": "not", "inputs": 5}, [np.array(True)])[0] == False  # noqa: E712
    (result,) = calculate("logic", {}, [np.array([[True, False]]), np.array(True)])
    assert result.tolist() == [[True, False]]


# --- 切換開關 ---


@pytest.mark.parametrize("kind", ["number", "boolean"])
@pytest.mark.parametrize("shapes", list(itertools.product([(), (2, 3)], repeat=3)))
def test_switch_selects_per_element(kind, shapes):
    generator = np.random.default_rng(4)
    control = generator.integers(0, 2, shapes[0]).astype(bool)
    a, b = (generator.integers(0, 2, s) for s in shapes[1:])
    if kind == "boolean":
        a, b = a.astype(bool), b.astype(bool)
    else:
        a, b = a + 10.0, b + 20.0
    (result,) = calculate("switch", {"kind": kind}, [np.array(control), np.array(a), np.array(b)])
    assert np.shape(result) == max(shapes, key=len)
    assert np.asarray(result).dtype == (bool if kind == "boolean" else float)
    for index in np.ndindex(np.shape(result)):
        assert result[index] == (at(a, index) if at(control, index) else at(b, index))


def test_switch_ignores_undefined_values_that_are_not_selected():
    block = logic.Switch("切換")
    u = np.float64(NAN), np.float64(7)
    assert block.outputs(0, (np.False_, *u), None, None)[0] == 7
    assert math.isnan(block.outputs(0, (np.True_, *u), None, None)[0])


# --- 合併與分解 ---


@pytest.mark.parametrize("seed", range(12))
def test_merge_and_split_keep_order_and_are_inverse(seed):
    rng = random.Random(seed)
    kind = rng.choice(["number", "boolean"])
    sizes = [rng.randint(1, 4) for _ in range(rng.randint(1, 6))]
    counter = itertools.count()
    parts = []
    for n in sizes:
        values = [next(counter) for _ in range(n)]
        if kind == "boolean":
            values = [rng.random() < 0.5 for _ in values]
        parts.append(
            np.array(values[0] if n == 1 else values, bool if kind == "boolean" else float)
        )
    (merged,) = calculate("merge", {"inputs": len(sizes), "kind": kind}, parts)
    assert merged.tolist() == [x for part in parts for x in np.ravel(part).tolist()]
    split = calculate("split", {"sizes": sizes, "kind": kind}, [merged])
    assert [np.asarray(x).tolist() for x in split] == [x.tolist() for x in parts]


def test_merge_accepts_vectors_of_length_one():
    (merged,) = calculate("merge", {"inputs": 3}, [[1.0], 2.0, [3.0, 4.0]])
    assert merged.tolist() == [1, 2, 3, 4]


def test_limits_on_the_number_of_ports_are_usable():
    assert calculate("merge", {"inputs": 32}, range(32))[0].tolist() == list(range(32))
    assert calculate("split", {"sizes": [1] * 32}, [list(range(32))]) == tuple(range(32))
    assert calculate("logic", {"inputs": 32}, [np.array(True)] * 32)[0]


# --- 變步長求解：停在條件改變的時刻 ---


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("slope", [1, -1])
@pytest.mark.parametrize("edge", [0.5, 0.7])  # 0.5 可以剛好停在兩者相等的時刻
@pytest.mark.parametrize("symbol", [">", ">=", "<", "<="])
def test_threshold_is_located_and_output_has_changed(solver, slope, edge, symbol):
    model, _ = build(
        {
            "來源": ("sources.ramp", {"initial_value": -slope * edge, "slope": slope}),
            "門檻": ("sources.constant", {"value": 0}),
            "條件": ("logic.compare", {"operator": symbol}),
            "真": ("sources.constant", {"value": 3}),
            "假": ("sources.constant", {"value": -1}),
            "速度": ("logic.switch", {}),
            "積分": ("test.integrator", {}),
        },
        [
            ("來源", "條件", "u1"),
            ("門檻", "條件", "u2"),
            ("條件", "速度", "control"),
            ("真", "速度", "u1"),
            ("假", "速度", "u2"),
            ("速度", "積分", "u"),
        ],
    )
    t, _, _, state, _, _, _, x = simulate(model, 2, 2, solver, rtol=1e-9, atol=1e-12)
    after = (slope > 0) == (symbol[0] == ">")
    assert t == pytest.approx([0, edge, 2], abs=1e-14)
    assert state.tolist() == [not after, after, after]
    first, second = (-1, 3) if after else (3, -1)
    # 事件時刻的狀態由內插求得，誤差見架構文件。
    tolerance = 2e-7 if solver == "rk45" else 1e-8
    assert x[-1] == pytest.approx(first * edge + second * (2 - edge), abs=tolerance)


@pytest.mark.parametrize("solver", VARIABLE)
def test_equality_is_detected_when_values_stay_equal(solver):
    """min(t, 1) == 1 由 t = 1 起一直成立。"""
    model, _ = build(
        {
            "時間": ("sources.ramp", {}),
            "上限": ("sources.constant", {"value": 1}),
            "飽和": ("math.minmax", {"function": "min"}),
            "到達": ("logic.compare", {"operator": "=="}),
        },
        [
            ("時間", "飽和", "u1"),
            ("上限", "飽和", "u2"),
            ("飽和", "到達", "u1"),
            ("上限", "到達", "u2"),
        ],
    )
    t, *_, reached = simulate(model, 3, 3, solver)
    assert t[[0, -1]].tolist() == [0, 3] and reached[-1] and not reached[0]
    assert t[np.argmax(reached)] == pytest.approx(1, abs=1e-14)


@pytest.mark.parametrize("solver", VARIABLE)
def test_vector_conditions_are_watched_per_element(solver):
    model, _ = build(
        {
            "時間": ("sources.ramp", {}),
            "門檻": ("sources.constant", {"value": [0.3, 0.9, 5.0]}),
            "條件": ("logic.compare", {}),
        },
        [("時間", "條件", "u1"), ("門檻", "條件", "u2")],
    )
    t, *_, y = simulate(model, 2, 2, solver)
    assert t == pytest.approx([0, 0.3, 0.9, 2], abs=1e-14)
    assert y.sum(axis=1).tolist() == [0, 1, 2, 2]


def test_switching_back_and_forth_is_explained():
    """x > 0 時往下、否則往上，會在 0 來回切換；錯誤指出比較模組。"""
    model, _ = build(
        {
            "積分": ("test.from_one", {}),
            "零": ("sources.constant", {"value": 0}),
            "條件": ("logic.compare", {}),
            "下": ("sources.constant", {"value": -1}),
            "上": ("sources.constant", {"value": 1}),
            "速度": ("logic.switch", {}),
        },
        [
            ("積分", "條件", "u1"),
            ("零", "條件", "u2"),
            ("條件", "速度", "control"),
            ("下", "速度", "u1"),
            ("上", "速度", "u2"),
            ("速度", "積分", "u"),
        ],
    )
    with pytest.raises(SimulationError, match="切換超過") as caught:
        simulate(model, 2, 2, "rk45")
    assert caught.value.block == "條件" and "遲滯" in caught.value.fix


# --- 組成系統 ---


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_mode_change_matches_the_analytic_solution(solver):
    """1 秒前等速上升 x' = 1，之後衰減 x' = -x：x = t，接著 e^(1-t)。"""
    model, _ = build(
        {
            "時間": ("sources.ramp", {}),
            "切換時刻": ("sources.constant", {"value": 1}),
            "衰減中": ("logic.compare", {"operator": ">="}),
            "積分": ("test.integrator", {}),
            "衰減": ("math.gain", {"gain": -1}),
            "上升": ("sources.constant", {"value": 1}),
            "速度": ("logic.switch", {}),
        },
        [
            ("時間", "衰減中", "u1"),
            ("切換時刻", "衰減中", "u2"),
            ("積分", "衰減", "u"),
            ("衰減中", "速度", "control"),
            ("衰減", "速度", "u1"),
            ("上升", "速度", "u2"),
            ("速度", "積分", "u"),
        ],
    )
    t, _, _, _, x, *_ = simulate(model, "0.01", 3, solver, rtol=1e-9, atol=1e-12)
    # RK4 的累積誤差約 h^4/120，切換剛好在步長終點，不會降低階數。
    assert x == pytest.approx(np.where(t < 1, t, np.exp(1 - t)), abs=1e-8)


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_oscillator_through_merge_and_split(solver):
    """x' = -y、y' = x，x(0) = 1：回授經過向量，x = cos t、y = sin t。"""
    model, _ = build(
        {
            "x": ("test.from_one", {}),
            "y": ("test.integrator", {}),
            "合併": ("logic.merge", {}),
            "倍率": ("math.gain", {"gain": [1, -1]}),
            "分解": ("logic.split", {}),
        },
        [
            ("x", "合併", "u1"),
            ("y", "合併", "u2"),
            ("合併", "倍率", "u"),
            ("倍率", "分解", "u"),
            ("分解.y1", "y", "u"),
            ("分解.y2", "x", "u"),
        ],
    )
    t, x, y, *_ = simulate(model, "0.01", 10, solver, rtol=1e-10, atol=1e-12)
    # RK4 的相位誤差約 t·h^4/120，10 秒約 8e-10。
    assert x == pytest.approx(np.cos(t), abs=5e-9)
    assert y == pytest.approx(np.sin(t), abs=5e-9)


def test_discrete_inputs_are_computed_only_at_sample_times():
    model, ids = build(
        {
            "時間": ("sources.clock", {}),
            "取樣": ("test.sampler", {}),
            "門檻": ("sources.constant", {"value": 0.3}),
            "條件": ("logic.compare", {}),
        },
        [("時間", "取樣", "u"), ("取樣", "條件", "u1"), ("門檻", "條件", "u2")],
    )
    times = {s.block_id: s.sample_time for s in compile_model(model).steps}
    assert times[ids["條件"]] == SampleTime.discrete("0.2")
    *_, y = simulate(model, "0.1", "0.8")
    # 0.4 秒取樣的值到 0.6 秒才輸出。
    assert y.tolist() == [False] * 6 + [True] * 3


# --- 執行中調整參數 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_tuning_the_condition(solver):
    model, ids = build(
        {
            "時間": ("sources.ramp", {}),
            "門檻": ("sources.constant", {"value": 2.5}),
            "條件": ("logic.compare", {}),
        },
        [("時間", "條件", "u1"), ("門檻", "條件", "u2")],
    )
    times = []
    with Simulation(compile_model(model), 1, solver) as sim:
        sim.run(1, lambda s: times.append(s.time))
        assert not sim.signals[-1]
        sim.tune(ids["條件"], {"operator": "<"})
        assert sim.signals[-1]
        sim.run(4, lambda s: times.append(s.time))
        assert not sim.signals[-1]
    # 改變條件本身不是事件，之後的交越仍會停下。
    wanted = [0, 1, 2, 3, 4] if solver == "rk4" else [0, 1, 2, 2.5, 3, 4]
    assert times == pytest.approx(wanted, abs=1e-14)


def test_tuning_logic_cannot_change_the_inputs():
    block = logic.Logic("邏輯", {"inputs": 3})
    block.tune({"operator": "or"})
    u = [np.False_, np.True_, np.False_]
    assert block.outputs(0, u, None, None)[0]
    with pytest.raises(ParameterError, match="停止模擬後再修改"):
        block.tune({"operator": "not"})
    assert block.outputs(0, u, None, None)[0]


@pytest.mark.parametrize(
    ("cls", "change"),
    [
        ("Logic", {"inputs": 3}),
        ("Switch", {"kind": "boolean"}),
        ("Merge", {"inputs": 3}),
        ("Split", {"sizes": [2]}),
    ],
)
def test_structure_cannot_change_while_running(cls, change):
    with pytest.raises(ParameterError, match="不能在執行中調整"):
        getattr(logic, cls)("模組").tune(change)


# --- 錯誤輸入 ---


@pytest.mark.parametrize(
    ("cls", "params", "text"),
    [
        ("Compare", {"operator": "="}, "運算子"),
        ("Logic", {"operator": "if"}, "運算"),
        ("Logic", {"inputs": 1}, "輸入個數"),
        ("Logic", {"inputs": 33}, "輸入個數"),
        ("Switch", {"kind": "enum"}, "訊號型別"),
        ("Merge", {"inputs": 0}, "輸入個數"),
        ("Merge", {"inputs": 33}, "輸入個數"),
        ("Merge", {"inputs": 2.0}, "輸入個數"),
        ("Split", {"sizes": []}, "各輸出的長度"),
        ("Split", {"sizes": 2}, "各輸出的長度"),
        ("Split", {"sizes": [1.5, 1]}, "各輸出的長度"),
        ("Split", {"sizes": [0, 1]}, "各輸出的長度"),
        ("Split", {"sizes": [1] * 33}, "各輸出的長度"),
    ],
)
def test_bad_parameters_are_explained(cls, params, text):
    with pytest.raises(ParameterError, match=text) as caught:
        getattr(logic, cls)("模組甲", params)
    assert caught.value.block == "模組甲" and caught.value.fix


@pytest.mark.parametrize(
    ("kind", "params", "inputs", "port", "text"),
    [
        ("compare", {}, [[1.0, 2.0], [1.0, 2.0, 3.0]], "u2", "長度 3"),
        ("logic", {}, [np.array([True] * 2), np.array([True] * 3)], "u2", "長度 3"),
        ("switch", {}, [np.array([True] * 2), 1.0, [1.0, 2.0, 3.0]], "u2", "長度 3"),
        ("merge", {}, [1.0, [[1.0, 2.0]]], "u2", "1×2 的矩陣，不能合併"),
        ("split", {"sizes": [2, 1]}, [[1.0, 2.0]], "u", "需要長度 3 的向量"),
        ("split", {}, [1.0], "u", "需要長度 2 的向量"),
    ],
)
def test_wrong_dimensions_name_the_port(kind, params, inputs, port, text):
    with pytest.raises((CompileError, SignalError), match=text) as caught:
        calculate(kind, params, inputs)
    error = (
        caught.value.problems[0].error if isinstance(caught.value, CompileError) else caught.value
    )
    assert (error.block, error.port) == ("運算", port)


def test_kind_mismatch_suggests_the_block_to_use():
    blocks = {
        "數值": ("sources.constant", {}),
        "條件": ("logic.compare", {}),
        "切換": ("logic.switch", {}),
        "合併": ("logic.merge", {}),
    }
    with pytest.raises(SignalError) as caught:
        build(blocks, [("數值", "切換", "control")])
    assert "比較模組" in caught.value.fix
    with pytest.raises(SignalError) as caught:
        build(blocks, [("條件", "合併", "u1")])
    assert "切換開關" in caught.value.fix


def test_growing_feedback_is_rejected():
    """合併的輸出接回自己（經過增益），維度每繞一圈就變長。"""
    model, _ = build(
        {
            "常數": ("sources.constant", {}),
            "合併": ("logic.merge", {}),
            "倍率": ("math.gain", {}),
        },
        [("常數", "合併", "u1"), ("倍率", "合併", "u2"), ("合併", "倍率", "u")],
    )
    assert any("每繞一圈就改變" in str(p) for p in model.check().errors)
