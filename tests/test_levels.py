"""各層子系統的編輯，以及把一組模組收成子系統：不使用圖形介面的部分。"""

import random
from fractions import Fraction

import numpy as np
import pytest
from test_subsystem import (
    CONSTANT,
    EXAMPLES,
    GAIN,
    IN,
    INTEGRATOR,
    LIBRARY,
    OUT,
    SCOPE,
    SUM,
    cascade,
    errors,
    simulate,
)

from labcontrol.apps.diagram import (
    GAP_X,
    GAP_Y,
    WIDTH,
    block_height,
    place_missing,
    port_offset,
)
from labcontrol.apps.history import ModelHistory
from labcontrol.apps.levels import Levels, can_enter, group
from labcontrol.core.block import Block
from labcontrol.core.hierarchy import MAX_DEPTH, Inport, Outport
from labcontrol.core.model import POSITION_LIMIT, Model, ModelError
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model, parse_model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, PortSpec


def wires(model):
    return {(tuple(link.source), tuple(link.target)) for link in model.connections}


def ports(model, block_id):
    block = model.node(block_id).block
    return [p.label for p in block.input_ports], [p.label for p in block.output_ports]


# --- 收成子系統 ---


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_grouping_at_random_levels_gives_the_same_results(path):
    """每次在隨機的一層收成子系統並存檔再載入，模擬結果逐點相同。"""
    opened = load_model(path, LIBRARY)
    step = opened.settings.step
    settings = SimulationSettings("rk4", step, 1000 * Fraction(step))
    expected = simulate(opened.model, settings)
    source, deepest = random.Random(path.stem), 0
    for _ in range(4):
        model = parse_model(dump_model(opened.model), LIBRARY).model
        place_missing(model)
        problems = len(model.check().problems)
        levels = Levels(model)
        for _ in range(5):
            where = [()] + [
                tuple(i.split("/")) for i, _, node in model.walk() if node.inner is not None
            ]
            levels.open(source.choice(where))
            ids = [
                node.id
                for node in levels.model.nodes
                if not isinstance(node.block, (Inport, Outport))
            ]
            system = group(levels.model, source.sample(ids, source.randrange(1, len(ids) + 1)))
            levels.commit()
            assert can_enter(levels.model, system)
        assert model.check().ok and len(model.check().problems) == problems
        deepest = max(deepest, model.depth)
        again = parse_model(dump_model(model, settings), LIBRARY).model
        found = simulate(again, settings)
        assert found.keys() == expected.keys()
        for name, record in expected.items():
            for a, b in zip(found[name].series, record.series, strict=True):
                assert np.array_equal(a.values, b.values)
    assert deepest >= 2


def test_ports_wires_and_places_of_a_group():
    """兩個輸入、一個內層輸出接到兩處；同一個外側輸出只用一個埠。"""
    model = Model(LIBRARY)
    low = model.add(CONSTANT, "下方")
    high = model.add(CONSTANT, "上方")
    a = model.add(SUM, "相加", {"signs": "++-"})
    k = model.add(GAIN, "放大", {"gain": 3})
    s, t = model.add(SCOPE, "示波器"), model.add(GAIN, "另一個")
    model.place(
        {low: (0, 300), high: (0, 0), a: (200, 100), k: (400, 100), s: (600, 100), t: (600, 300)}
    )
    model.connect((low, "y"), (a, "u3"))  # 先接下方的；順序仍依畫面由上往下
    model.connect((high, "y"), (a, "u1"))
    model.connect((high, "y"), (a, "u2"))
    model.connect((a, "y"), (k, "u"))
    model.connect((k, "y"), (s, "u1"))
    model.connect((k, "y"), (t, "u"))
    system = group(model, [k, a])
    assert [n.id for n in model.nodes] == [low, high, s, t, system]
    assert ports(model, system) == (["上方", "下方"], ["放大 輸出"])
    inner = model.inner(system)
    ids = {n.name: n.id for n in inner.nodes}
    assert ids["相加"] == a and ids["放大"] == k  # 識別碼、參數與位置不變
    assert inner.node(k).params["gain"] == 3
    assert inner.position(a) == (200, 100) and inner.position(k) == (400, 100)
    up, down, out = ids["上方"], ids["下方"], ids["放大 輸出"]
    assert wires(inner) == {
        ((up, "y"), (a, "u1")), ((up, "y"), (a, "u2")), ((down, "y"), (a, "u3")),
        ((a, "y"), (k, "u")), ((k, "y"), (out, "u")),
    }  # fmt: skip
    assert wires(model) == {
        ((high, "y"), (system, up)), ((low, "y"), (system, down)),
        ((system, out), (s, "u1")), ((system, out), (t, "u")),
    }  # fmt: skip
    # 新的埠在兩側，離開原有的模組，彼此不重疊；子系統放在原本的範圍中央。
    assert inner.position(up).x == inner.position(down).x == 200 - GAP_X - WIDTH
    assert inner.position(down).y - inner.position(up).y >= 60 + GAP_Y
    assert inner.position(out) == (400 + WIDTH + GAP_X, 100)
    assert model.position(system) == (300, 110)


def test_group_avoids_the_blocks_that_stay():
    model = Model(LIBRARY)
    ids = [model.add(GAIN) for _ in range(3)]
    model.place({ids[0]: (0, 0), ids[1]: (200, 0), ids[2]: (400, 0)})
    system = group(model, [ids[0], ids[2]])
    y, stay = model.position(system).y, model.node(ids[1]).block
    assert model.position(system).x == 200 and y == block_height(stay) + GAP_Y


def test_names_do_not_repeat_and_booleans_keep_their_kind():
    model = Model(LIBRARY)
    a = model.add(CONSTANT, "值")
    c = model.add("labcontrol.logic.compare", "比較")
    n = model.add("labcontrol.logic.logic", "邏輯", {"operator": "not"})
    taken = model.add(GAIN, "比較 結果")
    model.connect((a, "y"), (c, "u1"))
    model.connect((c, "y"), (n, "u"))
    place_missing(model)
    system = group(model, [c, taken])
    assert ports(model, system) == (["值"], ["比較 結果 2"])
    assert model.node(system).block.output_ports[0].kind is SignalKind.BOOLEAN
    system = group(model, [system])  # 來源是子系統時，名稱含有埠
    assert ports(model, system) == (["值"], ["子系統 比較 結果 2"])
    inner = group(model, [n])
    assert ports(model, inner)[0] == ["子系統 2 子系統 比較 結果 2"]


def test_several_outputs_of_one_block_are_told_apart():
    model = Model(LIBRARY)
    s = model.add("labcontrol.logic.split", "分解", {"sizes": (1, 1)})
    a = model.add(SUM, "相加")
    names = [p.name for p in model.node(s).block.output_ports]
    model.connect((s, names[1]), (a, "u1"))
    model.connect((s, names[0]), (a, "u2"))
    place_missing(model)
    labels = [f"分解 {p.label}" for p in model.node(s).block.output_ports]
    assert ports(model, group(model, [a]))[0] == labels[::-1]  # 依接到的位置由上往下


def test_group_near_the_limit_is_rearranged():
    model = Model(LIBRARY)
    a, b = model.add(CONSTANT), model.add(GAIN)
    model.connect((a, "y"), (b, "u"))
    model.place({a: (-POSITION_LIMIT, 0), b: (-POSITION_LIMIT, 100)})
    inner = model.inner(group(model, [b]))
    points = [inner.position(node.id) for node in inner.nodes]
    assert None not in points and len({p.x for p in points}) == 2


class Mode(Block):
    spec = BlockSpec(
        "test.mode",
        "模式",
        "測試",
        "列舉的來源與去處",
        inputs=(PortSpec("u", "輸入", SignalKind.ENUM, enum=EnumSpec("模式", {0: "關", 1: "開"})),),
        outputs=(
            PortSpec("y", "輸出", SignalKind.ENUM, enum=EnumSpec("模式", {0: "關", 1: "開"})),
        ),
    )


def test_what_cannot_be_grouped_leaves_the_model_unchanged():
    def refuse(model, ids, match):
        place_missing(model)
        text = dump_model(model)
        with pytest.raises(ModelError, match=match):
            group(model, ids)
        assert dump_model(model) == text

    refuse(cascade(), [], "沒有選取模組")
    inner = cascade().inner("b2")
    refuse(inner, ["b1", "b3"], "不能再收進另一層")
    refuse(inner, ["b5"], "不能再收進另一層")

    for chosen in (0, 1):  # 沒有這個埠的一端在外側或內側
        model = Model(LIBRARY)
        ids = [model.add(CONSTANT), model.add(SUM, None, {"signs": "+++"})]
        model.connect((ids[0], "y"), (ids[1], "u3"))
        model.set_params(ids[1], {"signs": "++"})
        refuse(model, [ids[chosen]], "已經不存在")

    model = Model(LIBRARY)
    a, b = model.add(CONSTANT), model.add_subsystem(cascade().inner("b2"))
    model.connect((a, "y"), (b, "b1"))
    changed = model.inner(b)
    changed.set_params("b1", {"kind": "boolean"})
    model.set_inner(b, changed)
    refuse(model, [a], "型別不同")

    registry = BlockRegistry()
    registry.register([Mode])
    model = Model(registry)
    a, b = model.add("test.mode"), model.add("test.mode")
    model.connect((a, "y"), (b, "u"))
    refuse(model, [a], "不能傳遞列舉")
    assert model.inner(group(model, [a, b])).connections  # 一起選取時可以


def nested(depth):
    model = Model(LIBRARY)
    model.add(GAIN)
    for _ in range(depth):
        outer = Model(LIBRARY)
        outer.add_subsystem(model)
        model = outer
    place_missing(model)
    return model


def test_depth_limit_is_checked_from_the_outermost_level():
    model = nested(MAX_DEPTH)
    text = dump_model(model)
    with pytest.raises(ModelError, match="層"):
        group(model, ["b1"])
    levels = Levels(model)
    levels.open(("b1",) * MAX_DEPTH)
    group(levels.model, ["b1"])  # 這一層自己沒有超過
    with pytest.raises(ModelError, match="層"):
        levels.commit()
    assert dump_model(model) == text


# --- 各層的編輯 ---


def test_every_level_gets_positions():
    model = cascade()
    assert model.inner("b2").position("b1") is None
    assert place_missing(model)
    for _, _, node in model.walk():
        if node.inner is not None:
            assert all(node.inner.position(n.id) is not None for n in node.inner.nodes)
    text = dump_model(model)
    assert not place_missing(model) and dump_model(model) == text
    inner = model.inner("b3")
    inner.place({"b4": None})
    model.set_inner("b3", inner)
    assert place_missing(model)  # 只有內層缺少位置
    assert model.node("b3").inner.position("b4") is not None


def test_edit_in_a_nested_level_reaches_the_whole_model():
    model = nested(2)
    levels = Levels(model)
    assert levels.model is model and levels.names == [] and levels.full_id("b1") == "b1"
    levels.open(("b1", "b1"))
    assert levels.names == ["子系統", "子系統"] and levels.full_id("b1") == "b1/b1/b1"
    levels.model.set_params("b1", {"gain": 7})
    assert model.find("b1/b1/b1").params == {}
    levels.commit()
    assert model.find("b1/b1/b1").params["gain"] == 7
    with pytest.raises(ModelError):
        levels.open(("b1", "b1", "b1"))  # 不是子系統
    assert levels.path == ("b1", "b1")


def test_ids_inside_are_not_reused_after_undo():
    model = nested(1)
    history, levels = ModelHistory(model), Levels(model)
    levels.open(("b1",))
    first = levels.model.add(GAIN)
    levels.commit()
    assert history.record("加入", level=levels.path)
    assert history.level(-1) == ("b1",) and history.level(1) is None
    assert history.go(-1) and history.level(1) == ("b1",)
    for path in ((), ("b1",)):  # 離開再進入也一樣
        levels.open(path)
    second = levels.model.add(GAIN)
    assert (first, second) == ("b2", "b3")


def test_moving_inside_a_subsystem_is_not_a_change_of_the_content():
    model = nested(2)
    history, levels = ModelHistory(model), Levels(model)
    levels.open(("b1", "b1"))
    levels.commit()
    assert not history.record("沒有改變")
    levels.model.place({"b1": (500, 500)})
    levels.commit()
    assert history.record("移動", level=levels.path)
    assert not history.rewires(-1)
    text = dump_model(model)
    levels.model.rename("b1", "新名稱")
    levels.commit()
    assert history.record("改名", level=levels.path)
    assert history.rewires(-1)
    assert history.go(-1) and dump_model(model) == text
    levels.open(levels.path)
    levels.model.set_params("b1", {"gain": 2})
    levels.commit()
    assert history.record("修改", level=levels.path) and history.rewires(-1)


def test_same_operation_in_another_level_is_a_separate_step():
    model = nested(1)
    history, levels = ModelHistory(model), Levels(model)
    for path, x in (((), 10), (("b1",), 10), (("b1",), 20)):
        levels.open(path)
        levels.model.place({"b1": (x, 0)})
        levels.commit()
        assert history.record("移動 1 個模組", merge=True, level=path)
    assert history.go(-1)
    assert history.level(-1) == () and history.undo_label


def test_port_rows_line_up_with_the_blocks():
    """單獨的埠和相連的模組在同一條水平線上。"""
    model = Model(LIBRARY)
    a, x, s = model.add(CONSTANT), model.add(INTEGRATOR), model.add(SCOPE)
    model.connect((a, "y"), (x, "u"))
    model.connect((x, "y"), (s, "u1"))
    place_missing(model)
    inner = model.inner(group(model, [x]))
    rows = {
        inner.position(ref.block_id).y
        + port_offset(inner.node(ref.block_id).block, ref.port, output=i == 0).y
        for link in inner.connections
        for i, ref in enumerate(link)
    }
    assert len(rows) == 1 and not errors(model)
    assert {node.type_id for node in inner.nodes} == {IN, OUT, INTEGRATOR}
