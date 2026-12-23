"""編譯：執行順序、取樣時間推導與代數迴路。模組只供測試。"""

import dataclasses
import random
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model, PortRef
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import (
    BlockSpec,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    SpecError,
)
from labcontrol.engine.compiler import AlgebraicLoopError, CompileError, compile_model

U = PortSpec("u", "輸入", shape=None)
Y = PortSpec("y", "輸出", shape=None)
COUNT = ParamSpec("count", "輸入數", 2, ParamKind.INTEGER, minimum=0)
CONTINUOUS, INHERITED = SampleTime.continuous(), SampleTime.inherited()


def make(type_id, label, inputs, outputs, params=(), sample_time=INHERITED, /, **methods):
    spec = BlockSpec(
        f"test.{type_id}", label, "測試", "測試用", inputs, outputs, params, sample_time
    )
    return type(type_id, (Block,), {"spec": spec, **methods})


Const = make(
    "const",
    "常數",
    (),
    (Y,),
    (ParamSpec("value", "值", [1.0], ParamKind.ARRAY, ndim=(0, 1), tunable=True),),
    SampleTime.constant(),
    output_shapes=lambda self, shapes: (self.params["value"].shape,),
    outputs=lambda self, t, u, xc, xd: (self.params["value"],),
)
Clock = make("clock", "時鐘", (), (PortSpec("y", "輸出"),), (), CONTINUOUS)
Free = make("free", "無輸入", (), (PortSpec("y", "輸出"),))
Sampled = make(
    "sampled",
    "取樣",
    (PortSpec("u", "輸入", required=False, default=0.0),),
    (PortSpec("y", "輸出"),),
    (ParamSpec("period", "週期", 0.1), ParamSpec("offset", "偏移", 0.0)),
    define_sample_time=lambda self: SampleTime.discrete(
        self.params["period"], self.params["offset"]
    ),
)
Sum = make(
    "sum",
    "加總",
    (),
    (Y,),
    (COUNT,),
    define_inputs=lambda self: tuple(
        PortSpec(f"u{i + 1}", f"輸入 {i + 1}", shape=None) for i in range(self.params["count"])
    ),
    outputs=lambda self, t, u, xc, xd: (sum(u),),
)
Gain = make("gain", "倍率", (U,), (Y,), (ParamSpec("k", "倍率", 2.0),))
Integrator = make(
    "integrator", "積分", (dataclasses.replace(U, feedthrough=False),), (Y,), (), CONTINUOUS
)
Delay = make("delay", "延遲", (dataclasses.replace(U, feedthrough=False),), (Y,))
Lead = make(
    "lead",
    "可選直通",
    (U,),
    (Y,),
    (ParamSpec("direct", "直接增益", 0.0),),
    define_inputs=lambda self: (dataclasses.replace(U, feedthrough=self.params["direct"] != 0),),
)
Options = make(
    "options",
    "預設值",
    (
        PortSpec("a", "甲", shape=(2,), required=False, default=1.5),
        PortSpec("b", "乙", shape=None, required=False, default=3.0),
        PortSpec("u", "輸入", shape=None),
    ),
    (Y,),
)
ALL = [Const, Clock, Free, Sampled, Sum, Gain, Integrator, Delay, Lead, Options]


@pytest.fixture
def model():
    registry = BlockRegistry()
    registry.register(ALL, "測試")
    return Model(registry)


def add(model, *types):
    return [model.add(f"test.{t}") for t in types]


def wire(model, *links):
    """每項是（來源識別碼, 目標識別碼, 輸入埠）。"""
    for source, target, port in links:
        model.connect((source, "y"), (target, port))


def order_of(plan):
    return [step.block_id for step in plan.steps]


def times_of(plan):
    return {step.block_id: step.sample_time for step in plan.steps}


def loops(model):
    with pytest.raises(CompileError) as caught:
        compile_model(model)
    return caught.value.problems


# --- 執行計畫 ---


def test_order_follows_signal_flow_not_insertion(model):
    total, gain, one, two = add(model, "sum", "gain", "const", "const")
    wire(model, (gain, total, "u1"), (two, total, "u2"), (one, gain, "u"))
    plan = compile_model(model)
    # 可任意先後的模組依加入順序：加入順序較前的模組一旦就緒就先執行。
    assert order_of(plan) == [one, gain, two, total]


def test_plan_refers_to_signals_by_position(model):
    vec, opt = add(model, "const", "options")
    model.set_params(vec, {"value": [1.0, 2.0]})
    wire(model, (vec, opt, "u"))
    plan = compile_model(model)
    step = plan.steps[-1]
    assert [s.ref for s in plan.signals] == [PortRef(vec, "y"), PortRef(opt, "y")]
    assert [s.shape for s in plan.signals] == [(2,), (2,)]
    assert step.sources == (None, None, 0) and step.outputs == (1,)
    assert step.input_shapes == ((2,), (), (2,))
    np.testing.assert_array_equal(step.defaults[0], [1.5, 1.5])
    assert not step.defaults[0].flags.writeable
    assert step.defaults[1] == 3.0 and step.defaults[1].dtype == np.float64
    assert step.defaults[2] is None


def test_plan_is_independent_of_the_model(model):
    a, g = add(model, "const", "gain")
    wire(model, (a, g, "u"))
    plan = compile_model(model)
    assert all(s.block is not model.node(s.block_id).block for s in plan.steps)
    model.set_params(g, {"k": 9.0})
    model.rename(a, "新名稱")
    model.remove(a)
    assert plan.steps[1].block.params["k"] == 2.0 and plan.steps[0].block.name == "常數"


def test_empty_model(model):
    plan = compile_model(model)
    assert plan.steps == () and plan.signals == ()


def test_model_errors_are_all_reported(model):
    add(model, "gain", "sum")
    with pytest.raises(CompileError) as caught:
        compile_model(model)
    assert [(p.error.block, p.error.port) for p in caught.value.problems] == [
        ("倍率", "u"),
        ("加總", "u1"),
        ("加總", "u2"),
    ]
    assert "3 個錯誤" in str(caught.value) and "模組「倍率」的埠「u」" in str(caught.value)


# --- 代數迴路 ---


def test_loop_lists_the_whole_path_and_a_fix(model):
    ref, total, gain, sink = add(model, "const", "sum", "gain", "gain")
    wire(model, (ref, total, "u1"), (gain, total, "u2"), (total, gain, "u"), (gain, sink, "u"))
    (problem,) = loops(model)
    error = problem.error
    assert isinstance(error, AlgebraicLoopError)
    assert (error.block, error.port, problem.block_id) == ("加總", "u2", total)
    assert error.path == (((total, "y"), (gain, "u")), ((gain, "y"), (total, "u2")))
    assert "「加總」的 y → 「倍率」的 u；「倍率」的 y → 「加總」的 u2" in error.reason
    assert "單位延遲" in error.fix and "積分" in error.fix
    assert "其他代數迴路" not in error.reason  # 下游的「倍率 2」不算在迴路中
    assert "倍率 2" not in error.reason


def test_self_loop_and_separate_loops(model):
    a, b, c = add(model, "sum", "gain", "gain")
    wire(model, (a, a, "u1"), (a, a, "u2"), (b, c, "u"), (c, b, "u"))
    first, second = loops(model)
    assert first.error.path == (((a, "y"), (a, "u1")),)
    assert "其他代數迴路" in first.error.reason  # u2 也接回自己
    assert len(second.error.path) == 2 and "其他代數迴路" not in second.error.reason


@pytest.mark.parametrize("kind", ["integrator", "delay", "lead"])
def test_feedback_through_state_is_not_a_loop(model, kind):
    ref, total, gain, state = add(model, "const", "sum", "gain", kind)
    wire(model, (ref, total, "u1"), (state, total, "u2"), (total, gain, "u"), (gain, state, "u"))
    assert order_of(compile_model(model)) == [ref, state, total, gain]


def test_direct_feedthrough_depends_on_parameters(model):
    ref, total, lead = add(model, "const", "sum", "lead")
    wire(model, (ref, total, "u1"), (lead, total, "u2"), (total, lead, "u"))
    compile_model(model)
    model.set_params(lead, {"direct": 0.5})
    assert len(loops(model)) == 1
    model.set_params(lead, {"direct": 0.0})
    compile_model(model)


def test_long_chain_and_long_loop(model):
    """大模型不可受遞迴深度限制。"""
    first, *rest = ids = add(model, *["gain"] * 3000)
    wire(model, *((a, b, "u") for a, b in zip(ids, rest, strict=False)))
    source = add(model, "const")[0]
    wire(model, (source, first, "u"))
    assert order_of(compile_model(model)) == [source, *ids]
    model.disconnect((first, "u"))
    wire(model, (ids[-1], first, "u"))
    assert len(loops(model)[0].error.path) == 3000


def test_random_graphs_match_matrix_methods(model):
    """以可達矩陣獨立判斷迴路；沒有迴路時依計畫逐一計算，與聯立方程式的解比對。"""
    rng = random.Random(2)
    outcomes = {True: 0, False: 0}
    for _ in range(300):
        graph = Model(model._registry)
        n = rng.randint(2, 8)
        kinds = rng.choices(["sum", "delay", "const"], (4, 3, 2), k=n)
        ids = add(graph, *kinds)
        a, links = np.zeros((n, n)), []
        for i, kind in enumerate(kinds):
            for port in {"sum": ("u1", "u2"), "delay": ("u",), "const": ()}[kind]:
                j = rng.randrange(n)
                links.append((ids[j], ids[i], port))
                a[i, j] += kind == "sum"  # 只有加總有直接饋通
        rng.shuffle(links)
        wire(graph, *links)

        reach = a > 0
        for _ in range(n):
            reach = reach | ((reach.astype(int) @ reach.astype(int)) > 0)
        looped = {ids[i] for i in range(n) if reach[i, i]}
        groups = {
            frozenset(ids[j] for j in range(n) if reach[i, j] and reach[j, i])
            for i in range(n)
            if reach[i, i]
        }
        outcomes[not looped] += 1
        if looped:
            found = loops(graph)
            assert len(found) == len(groups)
            for problem in found:
                path = problem.error.path
                members = [edge.source.block_id for edge in path]
                assert any(set(members) <= g for g in groups)
                assert len(set(members)) == len(members)
                for edge, after in zip(path, (*path[1:], path[0]), strict=True):
                    assert edge in graph.connections
                    assert edge.target.block_id == after.source.block_id
                    assert kinds[ids.index(edge.target.block_id)] == "sum"
            continue

        b = np.array([0.0 if kind == "sum" else rng.uniform(-1, 1) for kind in kinds])
        plan = compile_model(graph)
        assert order_of(plan) == order_of(compile_model(graph))
        values = [None] * n
        for step in plan.steps:
            i = ids.index(step.block_id)
            if kinds[i] == "sum":
                (values[step.outputs[0]],) = step.block.outputs(
                    0.0, [values[s] for s in step.sources], np.zeros(0), np.zeros(0)
                )
            else:
                values[step.outputs[0]] = b[i]
        np.testing.assert_allclose(values, np.linalg.solve(np.eye(n) - a, b), atol=1e-10)
    assert min(outcomes.values()) > 50  # 兩種情形都要測到


def test_order_ignores_connection_order(model):
    ids = add(model, "sum", "sum", "gain", "delay", "const")
    links = [
        (ids[1], ids[0], "u1"),
        (ids[2], ids[0], "u2"),
        (ids[3], ids[1], "u1"),
        (ids[4], ids[1], "u2"),
        (ids[4], ids[2], "u"),
        (ids[0], ids[3], "u"),
    ]
    results = set()
    for seed in range(20):
        other = Model(model._registry)
        add(other, "sum", "sum", "gain", "delay", "const")
        random.Random(seed).shuffle(links)
        wire(other, *links)
        results.add(tuple(order_of(compile_model(other))))
    assert len(results) == 1


# --- 取樣時間 ---


def sampled(model, period, offset=0.0):
    return model.add("test.sampled", params={"period": period, "offset": offset})


def test_inherit_from_single_source(model):
    clock, slow = add(model, "clock")[0], sampled(model, 0.1, 0.02)
    g1, g2, g3 = add(model, "gain", "gain", "delay")
    wire(model, (clock, g1, "u"), (slow, g2, "u"), (g2, g3, "u"))
    plan = compile_model(model)
    times = times_of(plan)
    assert times[g1] == CONTINUOUS
    assert times[g2] == times[g3] == SampleTime.discrete("0.1", "0.02")
    contexts = {s.block_id: s.context for s in plan.steps}
    assert contexts[g3].period == Fraction(1, 10) and contexts[g1].period is None


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0.1, 0), (0.2, 0), ("0.1", 0)),  # 整數倍時採用較快的
        ((0.1, 0), (0.25, 0), ("0.05", 0)),
        ((0.2, 0), (0.2, 0.1), ("0.1", 0)),  # 週期相同但錯開
        ((0.3, 0.1), (0.6, 0.4), ("0.3", "0.1")),
        ((0.3, 0.2), (0.2, 0.1), ("0.1", 0)),
    ],
)
def test_merge_of_two_rates(model, a, b, expected):
    s1, s2 = sampled(model, *a), sampled(model, *b)
    total = add(model, "sum")[0]
    wire(model, (s1, total, "u1"), (s2, total, "u2"))
    assert times_of(compile_model(model))[total] == SampleTime.discrete(*expected)


def test_constant_does_not_change_the_rate(model):
    """常數設定值接到離散控制器時，控制器不可因此變成連續。"""
    const, slow = add(model, "const")[0], sampled(model, 0.1)
    scaled, total, only = add(model, "gain", "sum", "gain")
    wire(model, (const, scaled, "u"), (scaled, total, "u1"), (slow, total, "u2"))
    wire(model, (const, only, "u"))
    model.set_params(const, {"value": 1.0})
    times = times_of(compile_model(model))
    assert times[total] == SampleTime.discrete("0.1")
    assert times[only] == times[scaled] == CONTINUOUS
    assert times[const] == SampleTime.constant()


def test_blocks_without_any_basis_are_continuous(model):
    free, d1, d2 = add(model, "free", "delay", "delay")
    wire(model, (d1, d2, "u"), (d2, d1, "u"))
    assert set(times_of(compile_model(model)).values()) == {CONTINUOUS}
    assert free


def test_explicit_rate_is_kept(model):
    clock, slow = add(model, "clock")[0], sampled(model, 0.5)
    gain = add(model, "gain")[0]
    wire(model, (clock, slow, "u"), (slow, gain, "u"))
    assert times_of(compile_model(model))[gain] == SampleTime.discrete("0.5")


def test_random_rates_match_brute_force(model):
    """以圖的可達性找出每個模組的離散來源，再逐格列舉時刻，確認涵蓋所有來源且最疏。"""
    rng = random.Random(3)
    kinds_seen = set()
    for _ in range(200):
        graph = Model(model._registry)
        roots = {}
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.15:
                roots[graph.add("test.clock")] = None
            else:
                p = rng.choice([2, 3, 4, 6, 12])
                o = rng.randrange(p)
                roots[sampled(graph, p / 100, o / 100)] = (p, o)
        # 加總以延遲隔開，可以任意接成迴路而不產生代數迴路。
        pairs = [add(graph, "delay", "sum") for _ in range(rng.randint(1, 5))]
        parents = {}
        for delay, total in pairs:
            wire(graph, (total, delay, "u"))
            parents[delay] = [total]
            parents[total] = [rng.choice([*roots, *(d for d, _ in pairs)]) for _ in range(2)]
            wire(graph, *((s, total, f"u{i + 1}") for i, s in enumerate(parents[total])))
        times = times_of(compile_model(graph))
        for block in parents:
            seen, stack = set(), [block]
            while stack:
                for parent in parents.get(stack.pop(), ()):
                    if parent not in seen:
                        seen.add(parent)
                        stack.append(parent)
            found = [roots[x] for x in seen if x in roots]
            time = times[block]
            if not found or None in found:
                assert time == CONTINUOUS
                kinds_seen.add("continuous")
                continue
            ticks = {t for p, o in found for t in range(o, 240, p)}
            best = max(
                (p, o) for p in range(1, 13) for o in range(p) if all(t % p == o for t in ticks)
            )
            assert (time.period * 100, time.offset * 100) == best
            kinds_seen.add("same" if len(set(found)) == 1 else "merged")
    assert kinds_seen == {"continuous", "same", "merged"}


def test_constant_sample_time_is_only_for_blocks_without_inputs():
    bad = make("bad", "錯誤", (U,), (Y,), (), SampleTime.constant())
    with pytest.raises(SpecError, match="常值"):
        bad("甲")
    with pytest.raises(SpecError, match="不可設定"):
        SampleTime("constant", Fraction(1))


def test_initial_state_uses_the_context(model):
    """編譯提供的資訊足以初始化模組。"""
    a, d = add(model, "const", "delay")
    model.set_params(a, {"value": [1.0, 2.0, 3.0]})
    wire(model, (a, d, "u"))
    step = compile_model(model).steps[0]
    assert step.block_id == a and isinstance(step.block.initialize(step.context), BlockState)
    delay = compile_model(model).steps[1]
    assert delay.context.input_shapes == ((3,),)
