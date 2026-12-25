"""模組面板的內容：分類、搜尋，以及放置位置的計算。"""

import random

import pytest

from labcontrol.apps.catalog import Entry, catalog, matches, search
from labcontrol.apps.diagram import GAP_X, GAP_Y, GRID, WIDTH, block_height, dropped, free_spot
from labcontrol.blocks.library import BUILTIN_BLOCKS, load_library
from labcontrol.core.block import Block
from labcontrol.core.hierarchy import STRUCTURE
from labcontrol.core.model import POSITION_LIMIT, Model, ModelError, Point
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec

LIBRARY = load_library()
LISTED = (*BUILTIN_BLOCKS, *STRUCTURE.values())  # 子系統的模組不在模組庫中，另外列在最後
ENTRIES = [entry for entries in catalog(LIBRARY).values() for entry in entries]


def labels(query):
    return [entry.label for entry in search(query, ENTRIES)]


def test_catalog_lists_every_block_once_in_library_order():
    groups = catalog(LIBRARY)
    assert list(groups) == list(dict.fromkeys(b.spec.category for b in LISTED))
    assert {e.type_id for e in ENTRIES} == {b.spec.type_id for b in LISTED}
    assert len(ENTRIES) == len(LISTED)
    for category, entries in groups.items():
        expected = [b.spec.type_id for b in LISTED if b.spec.category == category]
        assert [e.type_id for e in entries] == expected


def test_plugin_blocks_name_their_source():
    registry = BlockRegistry()
    cls = type("A", (Block,), {"spec": BlockSpec("other.a", "名稱", "測試", "說明")})
    registry.register([cls], "工具：main")
    (entry,) = catalog(registry)["測試"]
    assert "工具：main" in entry.details
    assert "來源" not in ENTRIES[0].details
    assert search("工具", [entry]) == [entry]


def test_search_puts_label_matches_first():
    assert labels("積分")[0] == "積分"
    assert "PID" in labels("積分")  # 說明中提到
    first = Entry("a.a", "甲", "測試", "和乙相反", "內建")
    second = Entry("a.b", "乙", "測試", "說明", "內建")
    assert search("乙", [first, second]) == [second, first]
    assert labels("延遲")[0] == "單位延遲"
    assert labels("PULSE") == ["脈衝"]  # 類型代號，不分大小寫
    assert labels("ｐｉｄ")[0] == "PID"  # 全形
    assert labels("  ") == [e.label for e in ENTRIES]
    assert labels("沒有這種模組") == []


def test_every_word_must_match():
    assert matches("轉移 離散", "離散轉移函數")
    assert not matches("轉移 連續", "離散轉移函數")
    assert set(labels("離散 轉移")) < set(labels("轉移"))


@pytest.mark.parametrize("block", LISTED, ids=lambda b: b.spec.type_id)
def test_every_listed_block_can_be_added_with_defaults(block):
    model = Model(LIBRARY)
    node = model.node(model.add(block.spec.type_id))
    assert node.name == block.spec.label and node.problem is None


# --- 放置位置 ---


def test_dropped_block_is_centered_on_the_grid():
    block = Model(LIBRARY)
    block = block.node(block.add("labcontrol.math.gain")).block
    assert block_height(block) == 60
    assert dropped(block, 50, 30) == (0, 0)
    assert dropped(block, 54.9, 35.1) == (0, 10)
    assert dropped(block, -233, 131) == (-280, 100)
    far = 10.0 * POSITION_LIMIT
    assert dropped(block, far, -far) == (POSITION_LIMIT, -POSITION_LIMIT)


def test_free_spot_is_the_first_one_below_that_touches_nothing():
    """和逐格往下找的結果比對。"""
    source = random.Random(7)
    kinds = ("labcontrol.math.gain", "labcontrol.control.pid", "labcontrol.sources.clock")
    moved = 0
    for _ in range(200):
        model = Model(LIBRARY)
        for _ in range(source.randrange(12)):
            block_id = model.add(source.choice(kinds))
            place = source.randrange(-30, 30) * GRID, source.randrange(-40, 40) * GRID
            model.place({block_id: place})
        new = model.add(source.choice(kinds))  # 還沒有位置，不可擋住自己
        block = model.node(new).block
        height = block_height(block)

        def clear(y, model=model, height=height):
            return all(
                abs(p.x) >= WIDTH + GAP_X
                or p.y >= y + height + GAP_Y
                or p.y + block_height(n.block) + GAP_Y <= y
                for n in model.nodes
                if (p := model.position(n.id)) is not None
            )

        expected = next(y for y in range(0, 100_000, GRID) if clear(y))
        assert free_spot(model, block, Point(0, 0)) == (0, expected)
        moved += expected > 0
    assert moved > 50


def test_free_spot_stays_inside_the_limit():
    model = Model(LIBRARY)
    a = model.add("labcontrol.math.gain")
    model.place({a: (0, POSITION_LIMIT)})
    wanted = Point(0, POSITION_LIMIT)
    assert free_spot(model, model.node(a).block, wanted) == wanted


def test_block_that_crashes_is_reported_and_leaves_the_model_unchanged():
    class Broken(Block):
        spec = BlockSpec("other.broken", "壞掉的模組", "測試", "說明")

        def prepare(self):
            raise ZeroDivisionError("oops")

    registry = BlockRegistry()
    registry.register([Broken], "外掛")
    model = Model(registry)
    with pytest.raises(ModelError, match="ZeroDivisionError：oops") as caught:
        model.add("other.broken")
    assert caught.value.block == "壞掉的模組"
    assert isinstance(caught.value.__cause__, ZeroDivisionError)
    assert model.nodes == () and model.last_id == 0
