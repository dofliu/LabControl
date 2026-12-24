"""模型圖的編輯與檢查。模組只供測試，用來組合出各種埠。"""

import itertools
import random

import pytest

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, ModelError, PortRef, Severity
from labcontrol.core.registry import BlockRegistry, UnknownBlockError
from labcontrol.core.signals import EnumSpec, SignalError, SignalKind
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SpecError,
)
from labcontrol.core.units import Quantity, Temperature

ABS, DIFF = Temperature.ABSOLUTE, Temperature.DIFFERENCE
MODE = EnumSpec("模式", {0: "停止", 1: "運轉"})
MODE_COPY = EnumSpec("模式", {1: "運轉", 0: "停止"})
MODE_MORE = EnumSpec("模式", {0: "停止", 1: "運轉", 2: "故障"})
COLOR = EnumSpec("顏色", {0: "紅", 1: "綠"})

# 名稱 → 埠的設定，來源與接收模組各產生一個。
KINDS = {
    "plain": {},
    "one": {"unit": "1"},
    "volt": {"unit": "V"},
    "amp": {"unit": "A"},
    "hertz": {"unit": "Hz"},
    "speed": {"unit": "rad/s"},
    "temp": {"unit": "K", "temperature": ABS},
    "rise": {"unit": "K", "temperature": DIFF},
    "vec2": {"shape": (2,)},
    "vec3": {"shape": (3,)},
    "len1": {"shape": (1,)},
    "mat23": {"shape": (2, 3)},
    "bool": {"kind": SignalKind.BOOLEAN},
    "mode": {"kind": SignalKind.ENUM, "enum": MODE},
    "mode_copy": {"kind": SignalKind.ENUM, "enum": MODE_COPY},
    "mode_more": {"kind": SignalKind.ENUM, "enum": MODE_MORE},
    "color": {"kind": SignalKind.ENUM, "enum": COLOR},
}


def make(type_id, label, inputs=(), outputs=(), params=(), **methods):
    spec = BlockSpec(f"test.{type_id}", label, "測試", "測試用", inputs, outputs, params)
    return type(type_id, (Block,), {"spec": spec, **methods})


SOURCES = [
    make(f"src_{k}", f"來源 {k}", (), (PortSpec("y", "輸出", **v),)) for k, v in KINDS.items()
]
SINKS = [make(f"snk_{k}", f"接收 {k}", (PortSpec("u", "輸入", **v),)) for k, v in KINDS.items()]
Y = PortSpec("y", "輸出", shape=None)
COUNT = ParamSpec("count", "輸入數", 2, ParamKind.INTEGER, minimum=0)


def many(shape):
    return lambda self: tuple(
        PortSpec(f"u{i + 1}", f"輸入 {i + 1}", shape=shape) for i in range(self.params["count"])
    )


Sum = make("sum", "加總", (), (Y,), (COUNT,), define_inputs=many(None))
Mux = make(
    "mux",
    "串接",
    (),
    (Y,),
    (COUNT,),
    define_inputs=many(None),
    output_shapes=lambda self, shapes: ((sum(s[0] if s else 1 for s in shapes),),),
)
Gain = make(
    "gain",
    "倍率",
    (PortSpec("u", "輸入", shape=None),),
    (Y,),
    (ParamSpec("k", "倍率", 1.0, unit="s"),),
)
Bias = make(
    "bias",
    "偏移",
    (PortSpec("u", "輸入"), PortSpec("b", "偏移", shape=None, required=False, default=0.0)),
    (Y,),
)
ByUnit = make(
    "by_unit",
    "可選單位",
    (),
    (PortSpec("y", "輸出"),),
    (ParamSpec("unit", "單位", "V", ParamKind.TEXT),),
    define_outputs=lambda self: (PortSpec("y", "輸出", unit=self.params["unit"]),),
)
Split = make(
    "split",
    "取前兩項",
    (PortSpec("u", "輸入", shape=None),),
    (PortSpec("y", "輸出"),),
    output_shapes=lambda self, shapes: _split(self, shapes),
)
Broken = make("broken", "錯誤", (), (Y,), output_shapes=lambda self, shapes: ())


def _split(self, shapes):
    if shapes[0] == ():
        raise SignalError("需要向量", fix="接向量", block=self.name, port="u")
    return ((),)


@pytest.fixture(scope="module")
def registry():
    result = BlockRegistry()
    result.register([*SOURCES, *SINKS, Sum, Mux, Gain, Bias, ByUnit, Split, Broken], "測試")
    return result


@pytest.fixture
def model(registry):
    return Model(registry)


def errors(model):
    return [(p.error.block, p.error.port, p.error.reason) for p in model.check().errors]


def snapshot(model):
    return [(n.id, n.name, dict(n.params), n.block) for n in model.nodes], model.connections


# --- 編輯 ---


def test_add_names_and_ids(model):
    a, b = model.add("test.gain"), model.add("test.gain")
    c = model.add("test.gain", "  我的倍率 ")
    assert [n.name for n in model.nodes] == ["倍率", "倍率 2", "我的倍率"]
    assert [a, b, c] == ["b1", "b2", "b3"]
    model.remove(c)
    assert model.add("test.gain") == "b4"  # 識別碼不重複使用


@pytest.mark.parametrize("name", ["", "  ", "甲\n乙", None, 3])
def test_bad_name(model, name):
    a = model.add("test.gain", "甲")
    with pytest.raises(ModelError):
        model.rename(a, name)
    assert model.node(a).name == "甲"


def test_rename(model):
    a, b = model.add("test.src_volt", "甲"), model.add("test.snk_volt", "乙")
    model.connect((a, "y"), (b, "u"))
    model.rename(a, "丙")
    model.rename(a, "丙")  # 改成原本的名稱不算重複
    assert model.connections == (((a, "y"), (b, "u")),)
    before = snapshot(model)
    with pytest.raises(ModelError, match="已經使用"):
        model.rename(a, "乙")
    with pytest.raises(ModelError, match="已經使用"):
        model.add("test.gain", "乙")
    assert snapshot(model) == before


def test_failed_add_changes_nothing(model):
    with pytest.raises(UnknownBlockError):
        model.add("test.nothing")
    with pytest.raises(ParameterError, match="型別不符"):
        model.add("test.gain", params={"k": "x"})
    assert model.nodes == () and model.add("test.gain") == "b1"


def test_remove_drops_only_related_connections(model):
    a, g, h = model.add("test.src_plain"), model.add("test.gain"), model.add("test.gain")
    for source, target in ((a, g), (a, h)):
        model.connect((source, "y"), (target, "u"))
    model.remove(g)
    assert model.connections == (((a, "y"), (h, "u")),)
    with pytest.raises(ModelError, match="b2"):
        model.node(g)
    with pytest.raises(ModelError):
        model.remove(g)


def test_params_keep_user_units_and_are_copied(model):
    raw = {"k": Quantity(5, "ms")}
    g = model.add("test.gain", params=raw)
    raw["k"] = 9
    assert model.node(g).params["k"] == Quantity(5, "ms")
    assert model.node(g).block.params["k"] == pytest.approx(0.005, rel=1e-15)
    before = snapshot(model)
    with pytest.raises(ParameterError):
        model.set_params(g, {"k": Quantity(5, "kg")})
    assert snapshot(model) == before


def test_disconnect(model):
    a, g = model.add("test.src_plain"), model.add("test.gain")
    model.connect((a, "y"), (g, "u"))
    model.disconnect((g, "u"))
    assert model.connections == ()
    with pytest.raises(ModelError, match="沒有連線") as caught:
        model.disconnect((g, "u"))
    assert (caught.value.block, caught.value.port) == ("倍率", "u")


def test_connect_structure_errors(model):
    a, b, g = model.add("test.src_plain", "甲"), model.add("test.src_plain"), model.add("test.gain")
    model.connect((a, "y"), (g, "u"))
    cases = [
        ((b, "y"), (g, "u"), "倍率", "u", "已經接到模組「甲」的埠「y」"),
        ((a, "y"), (g, "u"), "倍率", "u", "已經接到"),
        ((g, "u"), (g, "u"), "倍率", "u", "這是輸入埠，不是輸出埠"),
        ((a, "y"), (g, "y"), "倍率", "y", "這是輸出埠，不是輸入埠"),
        ((a, "z"), (g, "u"), "甲", "z", "沒有這個輸出埠"),
        (("b9", "y"), (g, "u"), None, None, "b9"),
    ]
    for source, target, block, port, reason in cases:
        with pytest.raises(ModelError) as caught:
            model.connect(source, target)
        assert (caught.value.block, caught.value.port) == (block, port)
        assert reason in caught.value.reason and caught.value.fix
    assert len(model.connections) == 1


# --- 兩埠能否相接 ---

SAME = [(k, k) for k in KINDS] + [("mode", "mode_copy"), ("mode_copy", "mode")]
# 未指定單位可接任何單位。
UNITLESS = [k for k, v in KINDS.items() if not v or set(v) <= {"unit", "temperature"}]
HINTED = [(k, "plain") for k in UNITLESS if k != "plain"]
HINTED += [(b, a) for a, b in HINTED]


@pytest.mark.parametrize(("source", "target"), list(itertools.product(KINDS, KINDS)))
def test_every_pair(registry, source, target):
    """所有組合：只有列出的可以相接，其餘在連線時就拒絕並指出兩端。"""
    model = Model(registry)
    a, b = model.add(f"test.src_{source}", "甲"), model.add(f"test.snk_{target}", "乙")
    if (source, target) in SAME + HINTED:
        model.connect((a, "y"), (b, "u"))
        result = model.check()
        assert result.ok
        assert bool(result.problems) == ((source, target) in HINTED)
        assert all(p.severity is Severity.HINT for p in result.problems)
        return
    with pytest.raises(SignalError) as caught:
        model.connect((a, "y"), (b, "u"))
    error = caught.value
    assert (error.block, error.port) == ("乙", "u")
    assert "模組「甲」的埠「y」" in error.reason and error.fix
    assert model.connections == ()


@pytest.mark.parametrize(
    ("source", "target", "text"),
    [
        ("volt", "amp", "不能換算"),
        ("hertz", "speed", "2π"),
        ("temp", "rise", "需要溫差，但來源是溫度"),
        ("rise", "temp", "需要溫度，但來源是溫差"),
        ("bool", "plain", "需要數值，但來源是布林"),
        ("mode", "color", "需要列舉「顏色」，但來源是列舉「模式」"),
        ("mode", "mode_more", "成員不同"),
        ("len1", "vec3", "需要長度 3 的向量，但來源是長度 1 的向量"),
        ("plain", "len1", "需要長度 1 的向量，但來源是純量"),
    ],
)
def test_mismatch_reason(model, source, target, text):
    a, b = model.add(f"test.src_{source}"), model.add(f"test.snk_{target}")
    with pytest.raises(SignalError, match=text):
        model.connect((a, "y"), (b, "u"))


def test_dynamic_port_units_are_checked(model):
    a = model.add("test.by_unit", params={"unit": "A"})
    for unit, text in (("mV", "不是 SI 單位"), ("K", "temperature"), ("abcxyz", "無法辨識")):
        with pytest.raises(SpecError, match=text):
            model.set_params(a, {"unit": unit})
        with pytest.raises(SpecError, match=text):
            model.add("test.by_unit", params={"unit": unit})
    assert model.node(a).block.params["unit"] == "A" and len(model.nodes) == 1


# --- 整個模型的檢查 ---


def test_empty_model(model):
    assert model.check().problems == ()


def test_unconnected_ports(model):
    bias = model.add("test.bias")
    result = model.check()
    found = [(p.severity, p.block_id, p.error.port) for p in result.problems]
    # 有預設值的輸入 b 可以不接。
    assert found == [(Severity.ERROR, bias, "u"), (Severity.WARNING, bias, "y")]
    assert str(result.problems[0]).startswith("[錯誤] 模組「偏移」的埠「u」：")
    assert all(p.error.fix for p in result.problems)


def test_ports_removed_by_params(model):
    a, s = model.add("test.src_plain", "甲"), model.add("test.sum")
    g = model.add("test.snk_plain")
    for port in ("u1", "u2"):
        model.connect((a, "y"), (s, port))
    model.connect((s, "y"), (g, "u"))
    assert model.check().problems == ()
    model.set_params(s, {"count": 1})
    problem = model.check().problems
    assert len(problem) == 1 and problem[0].block_id == s
    assert (problem[0].error.block, problem[0].error.port) == ("加總", "u2")
    assert "已經不存在" in problem[0].error.reason
    model.set_params(s, {"count": 2})
    assert model.check().problems == ()  # 改回來就復原
    model.set_params(s, {"count": 1})
    model.disconnect((s, "u2"))  # 埠不存在時也能刪除連線
    assert model.check().ok


def test_mismatch_after_params_change(model):
    a, b = model.add("test.by_unit"), model.add("test.snk_volt")
    model.connect((a, "y"), (b, "u"))
    assert model.check().problems == ()
    model.set_params(a, {"unit": "A"})
    assert [e[:2] for e in errors(model)] == [("接收 volt", "u")]


# --- 維度推導 ---


def test_shape_follows_through_chain_to_fixed_input(model):
    a = model.add("test.src_vec3")
    # 先加入下游，確認結果與加入順序無關。
    sink, g2, g1 = (model.add(f"test.{t}") for t in ("snk_vec2", "gain", "gain"))
    for source, target in ((a, g1), (g1, g2), (g2, sink)):
        model.connect((source, "y"), (target, "u"))
    result = model.check()
    assert result.shapes[PortRef(g2, "y")] == (3,)
    assert [(p.block_id, p.error.port) for p in result.errors] == [(sink, "u")]
    assert "長度 3 的向量" in result.errors[0].error.reason


def test_conflicting_inputs(model):
    a, b, s = (model.add(f"test.{t}") for t in ("src_vec2", "src_vec3", "sum"))
    g = model.add("test.gain")
    model.connect((a, "y"), (s, "u1"))
    model.connect((b, "y"), (s, "u2"))
    model.connect((s, "y"), (g, "u"))
    found = errors(model)
    assert len(found) == 1 and found[0][:2] == ("加總", "u2")  # 下游不再重複報錯


def test_loop_takes_shape_from_outside(model):
    a, s, g = (model.add(f"test.{t}") for t in ("src_mat23", "sum", "gain"))
    for source, target in (((a, "y"), (s, "u1")), ((g, "y"), (s, "u2")), ((s, "y"), (g, "u"))):
        model.connect(source, target)
    result = model.check()
    assert result.ok
    assert set(result.shapes.values()) == {(2, 3)} and len(result.shapes) == 6


def test_loop_errors(model):
    # 每繞一圈就多一個元素。
    a, m = model.add("test.src_plain"), model.add("test.mux")
    model.connect((a, "y"), (m, "u1"))
    model.connect((m, "y"), (m, "u2"))
    assert [(e[0], "每繞一圈" in e[2]) for e in errors(model)] == [("串接", True)]
    # 迴路外的向量與迴路內的向量不同。
    other = Model(model._registry)
    ids = [other.add(f"test.{t}") for t in ("src_vec2", "src_vec3", "sum")]
    other.set_params(ids[2], {"count": 3})
    for source, port in zip((*ids[:2], ids[2]), ("u1", "u2", "u3"), strict=True):
        other.connect((source, "y"), (ids[2], port))
    assert [e[:2] for e in errors(other)] == [("加總", "u2")]


def test_wrong_assumption_inside_loop_is_not_reported(model):
    """「取前兩項」遇到純量會報錯；迴路推導途中的純量假設不可讓它誤報。"""
    a, s, g, p = (model.add(f"test.{t}") for t in ("src_vec2", "sum", "gain", "split"))
    for source, target in (((g, "y"), (s, "u2")), ((s, "y"), (g, "u")), ((g, "y"), (p, "u"))):
        model.connect(source, target)
    model.connect((a, "y"), (s, "u1"))
    assert model.check().ok
    model.disconnect((s, "u1"))
    # 迴路受未連接影響時，只回報未連接。
    assert [e[:2] for e in errors(model)] == [("加總", "u1")]


def test_wrong_output_shapes_implementation(model):
    model.add("test.broken")
    assert "output_shapes" in errors(model)[0][2]


def test_random_graphs_match_reachability(registry):
    """逐元素運算的維度，應等於上游所有來源中唯一的非純量維度；以圖的可達性獨立計算比對。"""
    rng = random.Random(1)
    source_shapes = {"src_plain": (), "src_vec2": (2,), "src_vec3": (3,)}
    outcomes = {True: 0, False: 0}
    for _ in range(300):
        model = Model(registry)
        weights = rng.choice([(1, 1, 0), (1, 2, 2)])
        kinds = rng.choices(list(source_shapes), weights, k=rng.randint(2, 5))
        base = {model.add(f"test.{kind}"): source_shapes[kind] for kind in kinds}
        sums = [model.add("test.sum") for _ in range(rng.randint(1, 7))]
        parents = {s: [rng.choice([*base, *sums]) for _ in range(2)] for s in sums}
        links = [((p, "y"), (s, f"u{i + 1}")) for s in sums for i, p in enumerate(parents[s])]
        rng.shuffle(links)
        for link in links:
            model.connect(*link)

        expected = {}
        for s in sums:
            seen, stack = set(), [s]
            while stack:
                for parent in parents.get(stack.pop(), ()):
                    if parent not in seen:
                        seen.add(parent)
                        stack.append(parent)
            expected[s] = {base[x] for x in seen if x in base} - {()}
        valid = all(len(shapes) <= 1 for shapes in expected.values())
        result = model.check()
        assert result.ok == valid
        outcomes[valid] += 1
        if valid:
            for s, shapes in expected.items():
                assert result.shapes[PortRef(s, "y")] == (shapes.pop() if shapes else ())
    assert min(outcomes.values()) > 30  # 兩種情形都要測到


def test_check_is_repeatable(model):
    s = model.add("test.sum")
    model.connect((s, "y"), (s, "u1"))
    first, second = model.check(), model.check()
    assert [str(p) for p in first.problems] == [str(p) for p in second.problems]
    assert first.shapes == second.shapes
    assert all(isinstance(p.error, LabControlError) for p in first.problems)


def test_positions(model):
    a, b = model.add("test.sum"), model.add("test.sum")
    assert model.position(a) is None
    model.place({a: (10, -20), b: (0, 0)})
    model.rename(a, "甲")
    model.set_params(a, {"count": 3})
    assert model.position(a) == (10, -20)
    assert (model.position(a).x, model.position(a).y) == (10, -20)
    model.place({b: None})
    assert model.position(b) is None
    model.remove(a)
    with pytest.raises(ModelError, match="沒有識別碼"):
        model.position(a)
    assert model.position(model.add("test.sum")) is None


@pytest.mark.parametrize(
    "bad", [(1,), (1, 2, 3), (0.5, 0), (1.0, 2), (True, 0), ("1", "2"), (10**7 + 1, 0), (0, -(10**8))]
)
def test_bad_position_changes_nothing(model, bad):
    a, b = model.add("test.sum"), model.add("test.sum", "乙")
    model.place({a: (1, 2)})
    with pytest.raises(ModelError, match="位置") as caught:
        model.place({a: (5, 6), b: bad})
    assert caught.value.block == "乙"
    with pytest.raises(ModelError, match="沒有識別碼"):
        model.place({a: (5, 6), "b99": (0, 0)})
    assert (model.position(a), model.position(b)) == ((1, 2), None)
