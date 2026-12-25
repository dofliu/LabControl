"""自動走線：以幾何檢查路徑的性質，最小代價以 SciPy 的 Dijkstra 獨立計算後比對。"""

import random
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import dijkstra

from labcontrol.apps import routing
from labcontrol.apps.diagram import STUB, WIDTH, arrange, block_height, port_offset
from labcontrol.apps.routing import junctions, on_path, route_links
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model, Point
from labcontrol.core.modelfile import load_model

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
SUM = "labcontrol.math.sum"


def chain(count, links):
    """``count`` 個兩個輸入的加減；``links`` 是（來源, 目標, 輸入埠的編號）。"""
    model = Model(LIBRARY)
    ids = [model.add(SUM, params={"signs": "++"}) for _ in range(count)]
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], f"u{port}"))
    return model, ids


def random_model(rng, count):
    links = [
        (rng.randrange(count), target, port)
        for target in range(count)
        for port in (1, 2)
        if rng.random() < 0.7
    ]
    return chain(count, links)[0]


def port(model, positions, ref, output):
    x, y = positions[ref.block_id]
    dx, dy = port_offset(model.node(ref.block_id).block, ref.port, output=output)
    return Point(x + dx, y + dy)


def bodies(model, positions):
    for node in model.nodes:
        x, y = positions[node.id]
        yield x, y, x + WIDTH, y + block_height(node.block)


def crosses(a, b, box):
    """線段是否經過方塊的內部；只碰到邊界不算。"""
    left, top, right, bottom = box
    return (
        max(a.x, b.x) > left
        and min(a.x, b.x) < right
        and max(a.y, b.y) > top
        and min(a.y, b.y) < bottom
    )


def assert_well_formed(model, positions, paths):
    assert list(paths) == list(model.connections)
    for link, path in paths.items():
        assert path[0] == port(model, positions, link.source, True)
        assert path[-1] == port(model, positions, link.target, False)
        assert path[1].y == path[0].y and path[1].x >= path[0].x + STUB  # 往右離開
        assert path[-2].y == path[-1].y and path[-2].x <= path[-1].x - STUB  # 往右進入
        for a, b in pairwise(path):
            assert (a.x == b.x) != (a.y == b.y)
        for a, b, c in zip(path, path[1:], path[2:], strict=False):
            assert (a.x == b.x) != (b.x == c.x)  # 只記錄轉角


def overlap(first, second):
    """兩條路徑重疊的長度。"""
    total = 0
    for a, b in pairwise(first):
        for c, d in pairwise(second):
            for fixed, along in ((0, 1), (1, 0)):
                if a[fixed] == b[fixed] == c[fixed] == d[fixed]:
                    low = max(min(a[along], b[along]), min(c[along], d[along]))
                    high = min(max(a[along], b[along]), max(c[along], d[along]))
                    total += max(high - low, 0)
    return total


def assert_clear(model, positions, paths):
    """不經過任何模組，不同輸出的連線不重疊，也不碰到彼此的轉角。"""
    for path in paths.values():
        for box in bodies(model, positions):
            assert not any(crosses(a, b, box) for a, b in pairwise(path))
    items = list(paths.items())
    for i, (link, path) in enumerate(items):
        for other, second in items[i + 1 :]:
            if link.source != other.source:
                assert overlap(path, second) == 0
                assert not any(on_path(point, second) for point in path)
                assert not any(on_path(point, path) for point in second)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_examples_are_routed_clearly(path, monkeypatch):
    monkeypatch.setattr(routing, "_GREEDS", ())  # 一般的模型都要在上限內找到最好的路徑
    model = load_model(path, LIBRARY).model
    positions = arrange(model)
    paths = route_links(model, positions)
    assert_well_formed(model, positions, paths)
    assert_clear(model, positions, paths)
    for node in model.nodes:  # 也不穿過名稱
        x, y = positions[node.id]
        middle, bottom = x + WIDTH / 2, y + block_height(node.block)
        half = 6 * len(node.name)
        area = (middle - half, bottom + 2, middle + half, bottom + 20)
        assert not any(crosses(a, b, area) for path in paths.values() for a, b in pairwise(path))


@pytest.mark.parametrize("seed", range(25))
def test_random_models_are_routed_clearly(seed):
    """含回授與接回自己；自動排列的間隔足夠，因此都避得開。"""
    model = random_model(random.Random(seed), 8)
    positions = arrange(model)
    paths = route_links(model, positions)
    assert_well_formed(model, positions, paths)
    assert_clear(model, positions, paths)


def test_level_ports_are_joined_by_a_straight_line():
    model, ids = chain(2, [(0, 1, 1)])
    positions = {ids[0]: Point(3, 7), ids[1]: Point(300, 17)}  # 不在格線上也可以
    (path,) = route_links(model, positions).values()
    assert path == [(103, 37), (300, 37)]


def test_a_line_goes_around_the_block_in_between():
    model, ids = chain(3, [(0, 2, 1)])
    positions = {ids[0]: Point(0, 0), ids[1]: Point(200, 0), ids[2]: Point(400, 10)}
    (path,) = route_links(model, positions).values()
    # 上方較近（下方還有名稱），並和方塊保持距離；離開與進入各兩個轉角。
    assert len(path) == 6
    assert min(point.y for point in path) == -20
    assert_clear(model, positions, {model.connections[0]: path})


def test_names_are_avoided():
    """兩個輸入埠高度不同時，在名稱以外的地方轉彎。"""
    model, ids = chain(3, [(0, 1, 1)])
    # 第三個模組的名稱正好在直線上。
    positions = {ids[0]: Point(0, 100), ids[1]: Point(400, 110), ids[2]: Point(200, 58)}
    (path,) = route_links(model, positions).values()
    assert len(path) > 2
    middle = 200 + WIDTH / 2
    bottom = 58 + block_height(model.node(ids[2]).block)
    for a, b in pairwise(path):
        assert not crosses(a, b, (middle - 20, bottom, middle + 20, bottom + 20))


def test_loop_goes_around_its_own_block():
    model, ids = chain(1, [(0, 0, 1)])
    positions = {ids[0]: Point(0, 0)}
    (path,) = route_links(model, positions).values()
    assert_well_formed(model, positions, {model.connections[0]: path})
    assert_clear(model, positions, {model.connections[0]: path})


def test_links_of_one_output_share_a_trunk_and_mark_the_branch():
    model, ids = chain(3, [(0, 1, 1), (0, 2, 1)])
    positions = {ids[0]: Point(0, 0), ids[1]: Point(200, 10), ids[2]: Point(200, 210)}
    first, second = route_links(model, positions).values()
    assert first == [(100, 30), (200, 30)]
    (dot,) = junctions([first, second])
    assert dot.y == 30 and 100 < dot.x < 200 - STUB
    assert second == [(100, 30), dot, (dot.x, 230), (200, 230)]
    assert overlap(first, second) == dot.x - 100


def test_a_far_target_branches_from_the_nearest_part_of_the_trunk():
    """第二條連線單獨走時由下方繞過；已有連線時由附近分支，新增的線才最短。"""
    model, ids = chain(4, [(0, 1, 1), (0, 2, 1)])
    wall = model.add("labcontrol.output.scope", params={"inputs": 5})
    positions = {
        ids[0]: Point(0, 30),
        ids[1]: Point(500, -60),
        ids[2]: Point(700, 60),  # 較遠，因此後走
        ids[3]: Point(0, 600),
        wall: Point(250, 0),
    }
    upper, lower = model.connections
    alone = route_links(model, positions, [lower])[lower]
    paths = route_links(model, positions)
    assert max(point.y for point in alone) > 120 and min(point.y for point in alone) >= 60
    assert min(point.y for point in paths[lower]) < 0
    assert overlap(paths[upper], paths[lower]) > 300
    assert_clear(model, positions, paths)


def test_crossing_is_preferred_to_a_detour():
    """直接穿過兩條平行的連線，不繞過整個模組。"""
    model, ids = chain(3, [(1, 2, 1)])
    split = model.add("labcontrol.logic.split")
    for name in ("1", "2"):
        model.connect((split, f"y{name}"), (ids[0], f"u{name}"))
    positions = {
        split: Point(0, 0),
        ids[0]: Point(500, 0),
        ids[1]: Point(0, -110),
        ids[2]: Point(500, 120),
    }
    paths = route_links(model, positions)
    assert sorted(len(path) for path in paths.values()) == [2, 2, 4]
    assert_clear(model, positions, paths)


def test_many_feedback_links_have_separate_lanes():
    count = 24
    model, _ = chain(count, [(count - 1 - i, i, 1) for i in range(count // 2)])
    ids = [node.id for node in model.nodes]
    positions = {block_id: Point(i * 400, 0) for i, block_id in enumerate(ids)}
    assert_clear(model, positions, route_links(model, positions))


def test_junctions_are_only_where_paths_separate():
    def points(*pairs):
        return [Point(*pair) for pair in pairs]

    trunk = points((0, 0), (100, 0))
    up, down = points((0, 0), (50, 0), (50, -40)), points((0, 0), (50, 0), (50, 40))
    assert junctions([trunk]) == junctions([up]) == junctions([trunk, trunk]) == set()
    assert junctions([trunk, up]) == junctions([up, down]) == {(50, 0)}
    later = points((0, 0), (80, 0), (80, 40))
    assert junctions([trunk, up, later]) == {(50, 0), (80, 0)}


def test_result_does_not_depend_on_the_order_of_connecting():
    rng = random.Random(4)
    links = [(rng.randrange(9), target, port) for target in range(9) for port in (1, 2)]
    expected = None
    for _ in range(4):
        model, _ids = chain(9, links)
        paths = route_links(model, arrange(model))
        assert expected in (None, paths)
        expected = paths
        rng.shuffle(links)


def test_only_the_chosen_links_are_computed():
    model, ids = chain(3, [(0, 1, 1), (1, 2, 1)])
    positions = arrange(model)
    chosen = model.connections[1]
    assert list(route_links(model, positions, [chosen])) == [chosen]
    assert route_links(model, positions, []) == {}


def test_near_links_are_routed_first(monkeypatch):
    """額度用完時，近的連線仍是最好的路徑。"""
    model, ids = chain(3, [(0, 1, 1), (1, 2, 1)])
    positions = {ids[0]: Point(0, 0), ids[1]: Point(900, 300), ids[2]: Point(1100, 310)}
    asked = []
    search = routing._Grid._search
    monkeypatch.setattr(
        routing._Grid, "_search", lambda *args: asked.append(args[1]) or search(*args)
    )
    route_links(model, positions)
    assert [ref.block_id for ref in asked] == [ids[1], ids[0]]


def test_covered_ports_are_still_connected():
    """模組可以重疊；埠被蓋住時仍要畫出連線。"""
    rng = random.Random(9)
    for _ in range(15):
        model = random_model(rng, 6)
        positions = {
            node.id: Point(rng.randint(-120, 120), rng.randint(-120, 120)) for node in model.nodes
        }
        assert_well_formed(model, positions, route_links(model, positions))


def test_missing_port_is_drawn_at_the_middle_of_the_side():
    model, ids = chain(2, [(0, 1, 2)])
    model.set_params(ids[1], {"signs": "+"})
    positions = arrange(model)
    assert_well_formed(model, positions, route_links(model, positions))


def test_search_limit_still_gives_a_complete_path(monkeypatch):
    """超過上限時不可停住或漏畫。"""
    model = random_model(random.Random(2), 10)
    positions = arrange(model)
    exact = route_links(model, positions)
    searches, greeds = [], []
    search = routing._Grid._search

    def record(self, source, begin, goal, greed):
        greeds.append(greed)
        searches.append(search(self, source, begin, goal, greed))
        return searches[-1]

    monkeypatch.setattr(routing._Grid, "_search", record)
    monkeypatch.setattr(routing, "_BUDGET", 1)
    quick = route_links(model, positions)
    assert quick != exact
    assert_well_formed(model, positions, quick)
    assert_clear(model, positions, quick)
    assert greeds.count(1) == 1  # 第一條用完額度，其餘直接加快
    monkeypatch.setattr(routing, "_LIMIT", 1)
    for link, path in route_links(model, positions).items():
        assert path[0] == port(model, positions, link.source, True)
        assert path[-1] == port(model, positions, link.target, False)
        assert all(a.x == b.x or a.y == b.y for a, b in pairwise(path))
    assert None in searches


# --- 最小代價 ---


def static_cost(model, positions, a, b):
    """一段線的長度與經過模組、名稱附近的代價，直接由定義計算。"""
    total = abs(a[0] - b[0]) + abs(a[1] - b[1])
    for node in model.nodes:
        x, y = positions[node.id]
        bottom = y + block_height(node.block)
        half = routing._name_width(node.name) / 2
        for box, weight in (
            ((x, y, x + WIDTH, bottom), 20),
            ((x - 10, y - 10, x + WIDTH + 10, bottom + 10), 1),
            ((x + 50 - half, bottom, x + 50 + half, bottom + 25), 4),
        ):
            spans = [(min(a[i], b[i]), max(a[i], b[i]), box[i], box[i + 2]) for i in range(2)]
            if all(low <= end and high >= begin for low, high, begin, end in spans):
                total += weight * sum(
                    min(high, end) - max(low, begin)
                    for low, high, begin, end in spans
                    if low < high
                )
    return total


@pytest.mark.parametrize("seed", range(12))
def test_single_link_has_the_least_cost(seed):
    rng = random.Random(seed)
    model, ids = chain(4, [(0, 1, 1)])
    positions = {i: Point(rng.randint(0, 45) * 10, rng.randint(0, 30) * 10) for i in ids}
    link = model.connections[0]
    path = route_links(model, positions)[link]
    start, end = path[0], path[-1]
    grid = routing._Grid(model, positions, [start.y, end.y], 1)
    xs, ys = grid.xs, grid.ys
    # 狀態是（點, 水平或垂直, 正或負向），以矩陣交給 SciPy。
    ways = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    size = len(xs) * len(ys) * 4
    flat = np.arange(size).reshape(len(xs), len(ys), 4)
    rows, columns, costs = [], [], []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for way, (dx, dy) in enumerate(ways):
                for turn in {(way + 1) % 4, (way + 3) % 4}:  # 原地轉彎
                    rows.append(flat[i, j, way])
                    columns.append(flat[i, j, turn])
                    costs.append(30)
                if 0 <= i + dx < len(xs) and 0 <= j + dy < len(ys):
                    rows.append(flat[i, j, way])
                    columns.append(flat[i + dx, j + dy, way])
                    after = xs[i + dx], ys[j + dy]
                    costs.append(static_cost(model, positions, (x, y), after))
    graph = coo_array((costs, (rows, columns)), shape=(size, size)).tocsr()
    begin = flat[xs.index(start.x + STUB), ys.index(start.y), 0]
    goal = flat[xs.index(end.x - STUB), ys.index(end.y), 0]
    least = dijkstra(graph, indices=begin)[goal]
    inner = [Point(start.x + STUB, start.y), *path[1:-1], Point(end.x - STUB, end.y)]
    inner = [p for k, p in enumerate(inner) if k == 0 or p != inner[k - 1]]
    actual = sum(static_cost(model, positions, a, b) for a, b in pairwise(inner))
    actual += 30 * (len(path) - 2)
    assert actual == pytest.approx(least)
