"""面板的擺放計算：找空位、移動、縮放與排列，和逐格列舉或手算比對。"""

import random

import pytest

from labcontrol.apps.layout import (
    ARRANGEMENTS,
    CELL,
    LIMIT,
    Rect,
    arrange,
    find_space,
    moved,
    needed,
    resized,
    round_up,
    snap,
)


def test_snapping():
    assert [snap(v) for v in (-6, -5, -4, 0, 4, 5, 14.9, 15)] == [-10, 0, 0, 0, 0, 10, 10, 20]
    assert [round_up(v) for v in (0, 1, 10, 11)] == [0, 10, 10, 20]


def test_overlap():
    a = Rect(10, 10, 20, 20)
    assert a.overlaps(Rect(29, 29, 5, 5)) and not a.overlaps(Rect(30, 10, 5, 5))
    assert a.overlaps(Rect(39, 10, 5, 5), 10) and not a.overlaps(Rect(40, 10, 5, 5), 10)


def test_equal_items_fill_rows():
    placed = []
    for _ in range(5):
        placed.append(find_space(200, 150, placed, 440))
    assert [(r.x, r.y) for r in placed] == [(10, 10), (220, 10), (10, 170), (220, 170), (10, 330)]
    assert find_space(200, 150, placed[:1], 429) == Rect(10, 170, 200, 150)  # 差 1 點就換列
    assert find_space(900, 50, placed, 440) == Rect(10, 490, 900, 50)  # 比面板寬


def test_free_space_agrees_with_an_exhaustive_search():
    source = random.Random(1)

    def size():
        return source.randint(1, 6) * CELL, source.randint(1, 6) * CELL

    for _ in range(150):
        room, placed = source.randint(8, 20) * CELL, []
        for _ in range(source.randint(0, 8)):
            placed.append(find_space(*size(), placed, room))
        if placed and source.random() < 0.7:  # 移除後留下的空位要能再使用
            placed.pop(source.randrange(len(placed)))
        width, height = size()
        found = find_space(width, height, placed, room)
        first = next(
            (x, y)
            for y in range(CELL, 1000, CELL)
            for x in range(CELL, max(room - width - CELL, CELL) + 1, CELL)
            if not any(Rect(x, y, width, height).overlaps(r, CELL) for r in placed)
        )
        assert (found.x, found.y) == first


def test_a_group_stops_at_the_border_together():
    group = [Rect(20, 30, 50, 50), Rect(100, 5, 50, 50)]
    assert moved(group, 10, 10) == [Rect(30, 40, 50, 50), Rect(110, 15, 50, 50)]
    assert moved(group, -30, -30) == [Rect(0, 25, 50, 50), Rect(80, 0, 50, 50)]
    far = moved(group, 10**6, 10**6)
    assert max(r.right for r in far) == max(r.bottom for r in far) == LIMIT
    outside = [Rect(LIMIT, 0, 50, 50)]
    assert moved(outside, 10, 0) == outside  # 已在範圍外時不會往回跳
    assert moved(outside, -10, 0) == [Rect(LIMIT - 10, 0, 50, 50)]


@pytest.mark.parametrize(
    ("edges", "dx", "dy", "expected"),
    [
        ((1, 1), 23, -18, Rect(100, 100, 120, 80)),
        ((-1, -1), 23, -18, Rect(120, 80, 80, 120)),
        ((1, 0), 23, 50, Rect(100, 100, 120, 100)),
        ((0, -1), 23, 50, Rect(100, 150, 100, 50)),
        ((1, 1), -500, -500, Rect(100, 100, 60, 40)),
        ((-1, -1), 500, 500, Rect(140, 160, 60, 40)),
        ((-1, -1), -500, -500, Rect(0, 0, 200, 200)),
        ((1, 1), 10**6, 10**6, Rect(100, 100, LIMIT - 100, LIMIT - 100)),
    ],
)
def test_resizing_keeps_the_opposite_edge(edges, dx, dy, expected):
    assert resized(Rect(100, 100, 100, 100), edges, dx, dy, (60, 40)) == expected


THREE = [Rect(100, 20, 40, 60), Rect(10, 50, 80, 20), Rect(200, 100, 50, 50)]
SMALL = [(10, 10)] * 3


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("left", [(10, 20), (10, 50), (10, 100)]),
        ("center", [(110, 20), (90, 50), (105, 100)]),  # 外框 10 至 250，中線 130
        ("right", [(210, 20), (170, 50), (200, 100)]),
        ("top", [(100, 20), (10, 20), (200, 20)]),
        ("middle", [(100, 55), (10, 75), (200, 60)]),  # 外框 20 至 150，中線 85
        ("bottom", [(100, 90), (10, 130), (200, 100)]),
        ("spread_x", [(125, 20), (10, 50), (200, 100)]),  # 間距 (240 − 170) / 2 = 35
        ("spread_y", [(100, 20), (10, 80), (200, 100)]),  # 間距 (130 − 130) / 2 = 0
    ],
)
def test_alignment(command, expected):
    result = arrange(command, THREE, SMALL)
    assert [(r.x, r.y) for r in result] == expected
    assert [(r.width, r.height) for r in result] == [(r.width, r.height) for r in THREE]


def test_equal_sizes_follow_the_first_item_and_respect_the_minimum():
    minimums = [(10, 10), (10, 10), (45, 70)]
    widths = arrange("same_width", THREE, minimums)
    heights = arrange("same_height", THREE, minimums)
    assert [r.width for r in widths] == [40, 40, 45]
    assert [r.height for r in heights] == [60, 60, 70]
    assert [(r.x, r.y, r.height) for r in widths] == [(r.x, r.y, r.height) for r in THREE]
    assert [(r.x, r.y, r.width) for r in heights] == [(r.x, r.y, r.width) for r in THREE]


def test_spreading_random_items():
    source = random.Random(2)
    for _ in range(200):
        rects = [
            Rect(source.randrange(500), 0, source.randint(10, 90), 10)
            for _ in range(source.randint(3, 7))
        ]
        result = sorted(arrange("spread_x", rects, [(1, 1)] * len(rects)), key=lambda r: r.x)
        total = max(r.right for r in rects) - min(r.x for r in rects)
        exact = (total - sum(r.width for r in rects)) / (len(rects) - 1)
        if exact < 0:
            continue
        assert (result[0].x, result[-1].right) == (
            min(r.x for r in rects),
            max(r.right for r in rects),
        )
        for a, b in zip(result, result[1:], strict=False):
            assert abs(b.x - a.right - exact) < 1


def test_too_few_items_do_not_change():
    for command in ARRANGEMENTS:
        few = THREE[: needed(command) - 1]
        assert arrange(command, few, SMALL[: len(few)]) == few
