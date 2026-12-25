"""方塊圖的幾何與自動排列。期望的欄位以獨立的方式（最長路徑的遞迴定義）計算。"""

import random
import sys
from pathlib import Path

import pytest
from scipy.optimize import isotonic_regression

from labcontrol.apps.diagram import (
    GAP_X,
    GAP_Y,
    GRID,
    WIDTH,
    _spaced,
    arrange,
    block_height,
    link_path,
    moved,
    place_missing,
    port_captions,
    port_offset,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.model import POSITION_LIMIT, Model, Point
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.core.registry import BlockRegistry

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
STEP = WIDTH + GAP_X


def build(kinds, links, order=None):
    """``kinds`` 是名稱 → （類型, 參數）；``links`` 是（來源, 目標, 輸入埠）。"""
    model = Model(LIBRARY)
    ids = {n: model.add(f"labcontrol.{k}", n, p) for n, (k, p) in kinds.items()}
    for source, target, port in order or links:
        model.connect((ids[source], "y"), (ids[target], port))
    return model, ids


def assert_apart(model, positions):
    """任兩個模組之間，至少有一個方向留有間隔。"""
    items = [(p.x, p.y, block_height(model.node(i).block)) for i, p in positions.items()]
    for k, (x, y, height) in enumerate(items):
        assert x % GRID == y % GRID == 0
        for x2, y2, height2 in items[k + 1 :]:
            assert abs(x - x2) >= STEP or y + height + GAP_Y <= y2 or y2 + height2 + GAP_Y <= y


def port_y(model, positions, ref, output):
    node = model.node(ref.block_id)
    return positions[ref.block_id].y + port_offset(node.block, ref.port, output=output).y


# --- 大小與埠的位置 ---


def test_ports_are_evenly_spaced_on_the_grid():
    model, ids = build(
        {"一": ("sources.clock", {}), "四": ("output.scope", {"inputs": 4})}, [("一", "四", "u1")]
    )
    one, four = model.node(ids["一"]).block, model.node(ids["四"]).block
    assert (block_height(one), block_height(four)) == (60, 100)
    assert port_offset(one, "y", output=True) == (WIDTH, 30)
    assert [port_offset(four, f"u{i}", output=False) for i in range(1, 5)] == [
        (0, 20),
        (0, 40),
        (0, 60),
        (0, 80),
    ]
    assert port_offset(four, "u9", output=False) == (0, 50)  # 已經不存在的埠
    for count in range(1, 33):
        model.set_params(ids["四"], {"inputs": count})
        block = model.node(ids["四"]).block
        ys = [port_offset(block, p.name, output=False).y for p in block.input_ports]
        assert all(y % GRID == 0 for y in ys)
        assert ys[0] == block_height(block) - ys[-1] >= GRID
        assert {b - a for a, b in zip(ys, ys[1:], strict=False)} <= {20}


# --- 自動排列 ---


def test_feedback_loop_reads_from_left_to_right():
    model, ids = build(
        {
            "示波器": ("output.scope", {}),
            "受控體": ("continuous.integrator", {}),
            "增益": ("math.gain", {}),
            "誤差": ("math.sum", {"signs": "+-"}),
            "目標": ("sources.step", {}),
        },
        [
            ("目標", "誤差", "u1"),
            ("受控體", "誤差", "u2"),
            ("誤差", "增益", "u"),
            ("增益", "受控體", "u"),
            ("受控體", "示波器", "u1"),
        ],
    )
    positions = arrange(model)
    names = ["目標", "誤差", "增益", "受控體", "示波器"]
    assert [positions[ids[n]].x for n in names] == [0, STEP, 2 * STEP, 3 * STEP, 4 * STEP]
    # 主要路徑上，單一輸入的模組之間是水平的連線。
    for link in model.connections:
        if model.node(link.target.block_id).name in ("增益", "受控體", "示波器"):
            assert port_y(model, positions, link.source, True) == port_y(
                model, positions, link.target, False
            )


def test_source_is_next_to_the_block_that_uses_it():
    model, ids = build(
        {
            "甲": ("sources.clock", {}),
            "乙": ("math.gain", {}),
            "丙": ("math.gain", {}),
            "積": ("math.product", {}),
            "常數": ("sources.constant", {}),
        },
        [("甲", "乙", "u"), ("乙", "丙", "u"), ("丙", "積", "u1"), ("常數", "積", "u2")],
    )
    positions = arrange(model)
    assert positions[ids["常數"]].x == positions[ids["丙"]].x == 2 * STEP
    assert positions[ids["丙"]].y < positions[ids["常數"]].y  # 和埠的上下順序相同


def test_blocks_are_ordered_to_avoid_crossings():
    """丙由下往上接到第 5 個輸入時，應排在上方，即使較晚加入。"""
    model, ids = build(
        {
            "甲": ("sources.clock", {}),
            "乙": ("output.scope", {}),
            "丙": ("output.scope", {"inputs": 5}),
        },
        [("甲", "乙", "u1"), ("甲", "丙", "u5")],
    )
    positions = arrange(model)
    assert positions[ids["丙"]].y + 120 + GAP_Y == positions[ids["乙"]].y


def test_equal_blocks_keep_the_order_of_the_model():
    model = Model(LIBRARY)
    clock = model.add("labcontrol.sources.clock")
    gains = [model.add("labcontrol.math.gain") for _ in range(12)]  # 識別碼含 b2 與 b10
    for block_id in reversed(gains):
        model.connect((clock, "y"), (block_id, "u"))
    positions = arrange(model)
    first = positions[gains[0]].y
    assert [positions[i].y - first for i in gains] == [k * (60 + GAP_Y) for k in range(12)]
    assert positions[clock].y == first + 550  # 正中央


def test_near_connections_matter_more_than_far_ones():
    model, ids = build(
        {
            "甲": ("sources.clock", {}),
            "乙": ("math.gain", {}),
            "丙": ("math.gain", {}),
            "丁": ("math.sum", {"signs": "+" * 9}),
        },
        [("甲", "乙", "u"), ("乙", "丙", "u"), ("丙", "丁", "u1"), ("甲", "丁", "u9")],
    )
    positions = arrange(model)
    y = {n: positions[ids[n]].y for n in "甲乙丙丁"}
    # 甲接到丁的 u9（高度 180）需要的位置是 y丁 + 180 − 30；距離 3 欄，權重為 1/3。
    wanted = (y["乙"] + (y["丁"] + 150) / 3) / (1 + 1 / 3)
    assert y["丁"] + 150 != y["乙"]
    assert abs(y["甲"] - wanted) <= GRID / 2


@pytest.mark.parametrize("seed", range(20))
def test_spacing_is_the_least_squares_solution(seed):
    """和 SciPy 的保序迴歸比對，再對齊格線。"""
    rng = random.Random(seed)
    names = [f"m{i}" for i in range(rng.randint(1, 12))]
    heights = {n: 20 * rng.randint(3, 9) for n in names}
    wanted = [(rng.uniform(-300, 300), n) for n in names]
    offsets = [sum(heights[n] + GAP_Y for n in names[:i]) for i in range(len(names))]
    best = isotonic_regression([y - o for (y, _), o in zip(wanted, offsets, strict=True)]).x
    rows = _spaced(wanted, heights)
    for name, start, offset in zip(names, best, offsets, strict=True):
        assert abs(rows[name] - offset - start) <= GRID / 2 + 1e-9


def random_model(seed, cyclic):
    rng = random.Random(seed)
    model = Model(LIBRARY)
    ids = [
        model.add("labcontrol.output.scope", params={"inputs": rng.randint(1, 7)})
        if rng.random() < 0.2
        else model.add("labcontrol.math.sum", params={"signs": "+" * rng.randint(1, 6)})
        for _ in range(rng.randint(1, 30))
    ]
    rank = ids[:]
    rng.shuffle(rank)
    links = []
    for i, target in enumerate(rank):
        for port in model.node(target).block.input_ports:
            sources = [s for s in (rank if cyclic else rank[:i]) if model.node(s).block.output_ports]
            if sources and rng.random() < 0.5:
                links.append(((rng.choice(sources), "y"), (target, port.name)))
    rng.shuffle(links)
    for link in links:
        model.connect(*link)
    return model, links


@pytest.mark.parametrize("seed", range(60))
def test_without_feedback_every_signal_goes_right(seed):
    model, _ = random_model(seed, cyclic=False)
    positions = arrange(model)
    assert list(positions) == [n.id for n in model.nodes]
    assert_apart(model, positions)
    sources = {n.id: set() for n in model.nodes}
    for link in model.connections:
        sources[link.target.block_id].add(link.source.block_id)

    def depth(block_id):
        return max((depth(s) + 1 for s in sources[block_id]), default=0)

    for block_id, found in sources.items():
        if found:
            assert positions[block_id].x == depth(block_id) * STEP
        else:
            users = [positions[t].x for t, s in sources.items() if block_id in s]
            assert positions[block_id].x == min(users, default=STEP) - STEP


@pytest.mark.parametrize("seed", range(60))
def test_with_feedback_blocks_do_not_overlap(seed):
    model, links = random_model(seed, cyclic=True)
    positions = arrange(model)
    assert_apart(model, positions)
    # 往回的連線只出現在迴路中：去除後沒有迴路，且只要兩端不在同一迴路就往右。
    following = {n.id: set() for n in model.nodes}
    for link in model.connections:
        following[link.source.block_id].add(link.target.block_id)

    def reachable(start):
        seen, stack = set(), [start]
        while stack:
            for i in following[stack.pop()] - seen:
                seen.add(i)
                stack.append(i)
        return seen

    reach = {i: reachable(i) for i in following}
    for link in model.connections:
        a, b = link.source.block_id, link.target.block_id
        assert positions[a].x < positions[b].x or a in reach[b]
    # 與接線的先後無關，計算時也不改變模型。
    again = Model(LIBRARY)
    for node in model.nodes:
        again.add(node.type_id, node.name, node.params)
    for link in sorted(links, reverse=True):
        again.connect(*link)
    assert arrange(again) == positions
    assert all(model.position(n.id) is None for n in model.nodes)


def test_separate_parts_do_not_share_rows():
    kinds = {}
    links = []
    for k in "甲乙丙":
        kinds |= {f"{k}源": ("sources.clock", {}), f"{k}圖": ("output.scope", {"inputs": 3})}
        links.append((f"{k}源", f"{k}圖", "u1"))
    kinds["單獨"] = ("sources.clock", {})
    model, ids = build(kinds, links)
    positions = arrange(model)
    ends = -GAP_Y
    for group in (["甲源", "甲圖"], ["乙源", "乙圖"], ["丙源", "丙圖"], ["單獨"]):
        spans = [
            (positions[ids[n]].y, positions[ids[n]].y + block_height(model.node(ids[n]).block))
            for n in group
        ]
        assert min(top for top, _ in spans) == ends + GAP_Y
        ends = max(bottom for _, bottom in spans)


def test_only_unplaced_blocks_are_arranged():
    model, ids = build(
        {
            "甲": ("sources.clock", {}),
            "乙": ("math.gain", {}),
            "丙": ("math.gain", {}),
            "丁": ("sources.clock", {}),
        },
        [("甲", "乙", "u"), ("乙", "丙", "u")],
    )
    model.place({ids["甲"]: (-300, 500), ids["丁"]: (70, 0)})
    assert place_missing(model)
    assert model.position(ids["甲"]) == (-300, 500)
    assert model.position(ids["乙"]) == (-300, 600)
    assert model.position(ids["丙"]) == (-300 + STEP, 600)
    text = dump_model(model)
    assert not place_missing(model)
    assert dump_model(model) == text


def test_empty_model():
    model = Model(LIBRARY)
    assert arrange(model) == {}
    assert not place_missing(model)


def test_unavailable_blocks_and_missing_ports_are_arranged():
    model, ids = build(
        {"甲": ("sources.clock", {}), "乙": ("math.gain", {}), "丙": ("output.scope", {"inputs": 2})},
        [("甲", "乙", "u"), ("乙", "丙", "u2")],
    )
    model.set_params(ids["丙"], {"inputs": 1})
    unknown = parse_model(dump_model(model), BlockRegistry()).model
    for case in (model, unknown):
        positions = arrange(case)
        assert [positions[ids[n]].x for n in "甲乙丙"] == [0, STEP, 2 * STEP]


def test_long_chain_exceeds_the_recursion_limit():
    model = Model(LIBRARY)
    count = sys.getrecursionlimit() + 100
    ids = [model.add("labcontrol.math.gain", f"g{i}") for i in range(count)]
    for a, b in zip(ids, ids[1:], strict=False):
        model.connect((a, "y"), (b, "u"))
    model.connect((ids[-1], "y"), (ids[0], "u"))
    positions = arrange(model)
    assert [positions[i] for i in ids] == [(k * STEP, 0) for k in range(count)]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_are_saved_with_positions(path):
    model = load_model(path, LIBRARY).model
    positions = {n.id: model.position(n.id) for n in model.nodes}
    assert None not in positions.values()
    assert_apart(model, positions)


# --- 畫布使用的計算 ---


def test_captions_come_from_marks_or_labels():
    model = Model(LIBRARY)

    def captions(kind, params=None, *, output=False):
        block = model.node(model.add(f"labcontrol.{kind}", params=params)).block
        return port_captions(block, output=output)

    assert captions("math.sum", {"signs": "+-+"}) == ["+", "−", "+"]
    assert captions("math.sum", {"signs": "-"}) == ["−"]  # 單一輸入的負號也要看得到
    assert captions("math.product", {"operations": "*/"}) == ["×", "÷"]
    assert captions("math.sum", output=True) == [""]
    assert captions("math.gain") == [""]
    assert captions("sources.clock") == []
    assert captions("logic.split", output=True) == ["1", "2"]
    assert captions("control.pid") == ["設定值", "量測值", "自動", "手動輸入"]


def test_links_leave_and_enter_horizontally():
    model, ids = build(
        {"甲": ("continuous.integrator", {}), "乙": ("math.sum", {"signs": "++"})},
        [("甲", "乙", "u2"), ("乙", "乙", "u1")],
    )
    positions = {ids["甲"]: Point(5, 7), ids["乙"]: Point(300, 200)}
    straight, loop = model.connections
    assert link_path(model, positions, straight) == [(105, 37), (115, 37), (290, 240), (300, 240)]
    # 接回自己時由上方繞過，不會被模組蓋住。
    assert link_path(model, positions, loop) == [
        (400, 230),
        (410, 230),
        (410, 190),
        (290, 190),
        (290, 220),
        (300, 220),
    ]


def test_moving_aligns_the_anchor_and_keeps_the_others_relative():
    starts = {"a": Point(3, -7), "b": Point(103, 50)}
    assert moved(starts, "a", 11, 0) == {"a": (10, -10), "b": (110, 47)}
    assert moved(starts, "b", 11, 0) == {"a": (10, -7), "b": (110, 50)}
    rng = random.Random(5)
    for _ in range(300):
        starts = {i: Point(rng.randint(-99, 99), rng.randint(-99, 99)) for i in "abc"}
        dx, dy = rng.uniform(-200, 200), rng.uniform(-200, 200)
        after = moved(starts, "b", dx, dy)
        assert after["b"].x % GRID == after["b"].y % GRID == 0
        assert abs(after["b"].x - starts["b"].x - dx) <= GRID / 2
        assert abs(after["b"].y - starts["b"].y - dy) <= GRID / 2
        shifts = {(after[i].x - starts[i].x, after[i].y - starts[i].y) for i in "abc"}
        assert len(shifts) == 1


def test_moving_stops_at_the_limit_of_the_file_format():
    starts = {"a": Point(0, 0), "b": Point(POSITION_LIMIT - 20, -POSITION_LIMIT)}
    assert moved(starts, "a", 1e9, -1e9) == {"a": (20, 0), "b": (POSITION_LIMIT, -POSITION_LIMIT)}
