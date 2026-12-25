"""方塊圖的自動走線：直角連線，避開模組，同一個輸出的連線共用路徑。

在模組四周的候選線所組成的格子上，以 A* 逐條尋找代價最小的路徑。代價是長度，加上轉彎、交叉，
以及經過模組、名稱與其他連線的代價。經過模組只是代價很高而不是禁止，因此模組重疊、埠被蓋住時
仍然畫得出連線。結果只由模型的內容與位置決定，和接線的先後無關。不依賴 Qt。
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from heapq import heappop, heappush
from itertools import pairwise

from labcontrol.apps.diagram import STUB, WIDTH, block_height, port_offset
from labcontrol.core.model import Connection, Model, Point, PortRef

LANE = 10  # 並排的連線的間隔
_LANES_X = 4  # 模組左右兩側的候選線；自動排列的欄距是 80，兩側合起來填滿
_LANES_Y = 3
_NAME_HEIGHT = 25  # 模組下方留給名稱的高度，往下才是候選線
_BEND, _CROSS = 30, 20  # 代價以長度表示：為了少一個轉彎或交叉，可以多走這麼遠
_TOUCH = 300  # 碰到其他連線的轉角、分支，或開始與結束重疊，會看成相連
# 每單位長度增加的代價。
_IN_BLOCK, _IN_NAME, _NEAR_BLOCK = 20, 4, 1
# 避免很大的模型讓畫面停住：一條連線每次最多檢查的狀態數，以及全部連線尋找最小代價的總數。
# 超過後依序以 _GREEDS 加重剩餘距離，很快找到可用但不一定最好的路徑；再找不到才直接相連。
_LIMIT, _BUDGET = 12_000, 60_000
_GREEDS = (3, 30)

_RIGHT, _DOWN, _LEFT, _UP, _ANY = range(5)  # 前進方向；_ANY 是由既有的連線分支
_STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))

_Cell = tuple[int, int]  # 候選線的編號（x，y）


def route_links(
    model: Model, positions: Mapping[str, Point], links: Iterable[Connection] | None = None
) -> dict[Connection, list[Point]]:
    """每條連線經過的點，由輸出埠到輸入埠，每一段都是水平或垂直。

    ``positions`` 是所有模組的位置；``links`` 是要計算的連線，省略時為全部。不在 ``links``
    中的連線不列入考慮，因此同一個輸出的連線要一起計算才會共用路徑。
    """
    chosen = list(model.connections if links is None else links)
    if not chosen:
        return {}
    ends = {link: _ends(model, positions, link) for link in chosen}
    grid = _Grid(model, positions, [y for a, b in ends.values() for y in (a.y, b.y)], len(chosen))

    def order(link: Connection) -> tuple:
        # 近而直的先走，遠的再繞，額度也先給近的；接線的先後不影響結果。
        start, end = ends[link]
        a, b = grid.cell(start.x + STUB, start.y), grid.cell(end.x - STUB, end.y)
        return grid.estimate(a, _RIGHT, b), link.source, link.target

    paths = {}
    for link in sorted(chosen, key=order):
        start, end = ends[link]
        inner = grid.connect(link.source, start, end)
        paths[link] = _corners([start, *inner, end])
    return {link: paths[link] for link in chosen}


def junctions(paths: Iterable[list[Point]]) -> set[Point]:
    """同一個輸出的連線分開的位置，也就是有三個以上方向的點。"""
    paths = list(paths)
    corners = {point for path in paths for point in path}
    ways: dict[Point, set[_Cell]] = defaultdict(set)
    for path in paths:
        for a, b in pairwise(path):
            step = (_sign(b.x - a.x), _sign(b.y - a.y))
            # 分開的位置必定是某一條連線的轉角。
            for point in corners:
                if _on_segment(a, point, b):
                    if point != b:
                        ways[point].add(step)
                    if point != a:
                        ways[point].add((-step[0], -step[1]))
    return {point for point, found in ways.items() if len(found) > 2}


def on_path(point: Point, path: list[Point]) -> bool:
    return any(_on_segment(a, point, b) for a, b in pairwise(path))


def _on_segment(a: Point, point: Point, b: Point) -> bool:
    return min(a.x, b.x) <= point.x <= max(a.x, b.x) and min(a.y, b.y) <= point.y <= max(a.y, b.y)


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _ends(model: Model, positions: Mapping[str, Point], link: Connection) -> tuple[Point, Point]:
    def locate(ref: PortRef, output: bool) -> Point:
        corner = positions[ref.block_id]
        offset = port_offset(model.node(ref.block_id).block, ref.port, output=output)
        return Point(corner.x + offset.x, corner.y + offset.y)

    return locate(link.source, True), locate(link.target, False)


def _corners(points: list[Point]) -> list[Point]:
    """只留下兩端與轉角。"""
    kept: list[Point] = []
    for point in points:
        if kept and point == kept[-1]:
            continue
        if len(kept) > 1:
            (a, b), c = kept[-2:], point
            if (a.x == b.x == c.x) or (a.y == b.y == c.y):
                kept.pop()
        kept.append(point)
    return kept


def _name_width(name: str) -> float:
    """名稱大約的寬度；實際的字型由介面決定，這裡只用來避開。"""
    return min(sum(12 if ord(char) > 0x2E7F else 7 for char in name) + 8, WIDTH + 70)


class _Grid:
    """候選線與已經走過的連線。"""

    def __init__(
        self, model: Model, positions: Mapping[str, Point], port_ys: Iterable[int], links: int
    ) -> None:
        # （左，上，右，下，每單位長度的代價），邊界也算在內。
        self._areas: list[tuple[float, float, float, float, int]] = []
        xs, ys = set(), set(port_ys)
        for node in model.nodes:
            left, top = positions[node.id]
            right, bottom = left + WIDTH, top + block_height(node.block)
            for i in range(1, _LANES_X + 1):
                xs |= {left - LANE * i, right + LANE * i}
            for i in range(1, _LANES_Y + 1):
                ys |= {top - LANE * i, bottom + _NAME_HEIGHT - LANE // 2 + LANE * i}
            self._areas.append((left, top, right, bottom, _IN_BLOCK))
            near = (left - LANE, top - LANE, right + LANE, bottom + LANE, _NEAR_BLOCK)
            self._areas.append(near)
            middle, half = left + WIDTH / 2, _name_width(node.name) / 2
            name = (middle - half, bottom, middle + half, bottom + _NAME_HEIGHT, _IN_NAME)
            self._areas.append(name)
        # 回授較多時，最外側要有足夠的候選線。
        low, high = min(ys), max(ys)
        for i in range(1, min(links, 20) + 1):
            ys |= {low - LANE * i, high + LANE * i}
        self.xs, self.ys = sorted(xs), sorted(ys)
        self._x_index = {x: i for i, x in enumerate(self.xs)}
        self._y_index = {y: i for i, y in enumerate(self.ys)}
        self._rows: dict[int, list[float]] = {}  # 水平線上每一小段的代價
        self._columns: dict[int, list[float]] = {}
        self._budget = _BUDGET
        # 走過的連線：每一小段屬於哪些輸出。
        self._used_h: dict[_Cell, set[PortRef]] = defaultdict(set)  # 由此點往右的一小段
        self._used_v: dict[_Cell, set[PortRef]] = defaultdict(set)  # 由此點往下的一小段
        # 每個輸出已走過的點，以及它的前一點；起點的前一點是 None。
        self._trees: dict[PortRef, dict[_Cell, _Cell | None]] = {}

    def cell(self, x: int, y: int) -> _Cell:
        return self._x_index[x], self._y_index[y]

    def connect(self, source: PortRef, start: Point, end: Point) -> list[Point]:
        """尋找一條連線並記錄下來，回傳兩端的埠之間經過的點。"""
        begin = self.cell(start.x + STUB, start.y)
        goal = self.cell(end.x - STUB, end.y)
        tree = self._trees.setdefault(source, {begin: None})
        greeds = (1, *_GREEDS) if self._budget > 0 else _GREEDS
        tries = (self._search(source, begin, goal, greed) for greed in greeds)
        found = next((path for path in tries if path is not None), None)
        if found is None:  # 超過檢查上限：直接相連
            corner = (begin[0], goal[1])
            found = [begin, *self._straight(begin, corner), *self._straight(corner, goal)]
        prefix = [found[0]]
        while (before := tree[prefix[-1]]) is not None:
            prefix.append(before)
        cells = prefix[::-1] + found[1:]
        for a, b in pairwise(found):
            tree.setdefault(b, a)
            horizontal = a[1] == b[1]
            (self._used_h if horizontal else self._used_v)[min(a, b)].add(source)
        return [Point(self.xs[i], self.ys[j]) for i, j in cells]

    @staticmethod
    def _straight(a: _Cell, b: _Cell) -> list[_Cell]:
        """由 a 到 b 的每一點，不含 a；兩點在同一條候選線上。"""
        dx, dy = _sign(b[0] - a[0]), _sign(b[1] - a[1])
        count = abs(b[0] - a[0]) + abs(b[1] - a[1])
        return [(a[0] + dx * i, a[1] + dy * i) for i in range(1, count + 1)]

    def estimate(self, cell: _Cell, way: int, goal: _Cell) -> float:
        """到終點的代價下限：直角距離與最少的轉彎，終點必須往右進入。"""
        dx = self.xs[goal[0]] - self.xs[cell[0]]
        dy = self.ys[goal[1]] - self.ys[cell[1]]
        if way == _RIGHT:
            bends = 4 if dx < 0 else 2 if dy else 0
        elif way == _LEFT:
            bends = 2
        elif way == _ANY:
            bends = 3 if dx < 0 else 2 if dy else 1
        else:
            toward = dy >= 0 if way == _DOWN else dy <= 0
            bends = 1 if dx >= 0 and toward else 3
        return abs(dx) + abs(dy) + bends * _BEND

    def _search(
        self, source: PortRef, begin: _Cell, goal: _Cell, greed: float
    ) -> list[_Cell] | None:
        """A*。狀態是位置與前進方向，由這個輸出已有的連線上任何一點出發。"""
        starts = [(begin, _RIGHT)] if len(self._trees[source]) == 1 else []
        starts += [(cell, _ANY) for cell in self._trees[source]]
        best = dict.fromkeys(starts, 0.0)
        came: dict[tuple[_Cell, int], tuple[_Cell, int]] = {}
        queue: list[tuple[float, int, float, _Cell, int]] = []
        count = 0
        for cell, way in starts:
            heappush(queue, (greed * self.estimate(cell, way, goal), count, 0.0, cell, way))
            count -= 1
        width, height = len(self.xs), len(self.ys)
        checked = 0
        while queue:
            _, _, cost, cell, way = heappop(queue)
            state = cell, way
            if cost > best[state]:
                continue
            if cell == goal and way == _RIGHT:
                found = [cell]
                while (state := came.get(state)) is not None:
                    if state[0] != found[-1]:  # 在終點轉向時位置不變
                        found.append(state[0])
                return found[::-1]
            checked += 1
            self._budget -= 1
            if checked > _LIMIT:
                return None
            x, y = cell
            moves = []
            if cell == goal and way != _LEFT:  # 轉向後進入輸入埠
                moves.append((cost + _BEND + self._meet(source, cell, way, _RIGHT), cell, _RIGHT))
            for turn, (dx, dy) in enumerate(_STEPS):
                after = x + dx, y + dy
                if way != _ANY and turn == (way + 2) % 4:
                    continue
                if cell == begin and turn == _LEFT:  # 不可沿原路退回輸出埠
                    continue
                if not (0 <= after[0] < width and 0 <= after[1] < height):
                    continue
                total = cost + self._meet(source, cell, way, turn)
                total += self._segment(min(cell, after), dy == 0)
                if turn != way:
                    total += _BEND
                moves.append((total, after, turn))
            for total, after, turn in moves:
                state = after, turn
                if total < best.get(state, math.inf):
                    best[state] = total
                    came[state] = cell, way
                    count -= 1  # 代價相同時先檢查最新的，較快到達終點
                    entry = (
                        total + greed * self.estimate(after, turn, goal),
                        count,
                        total,
                        after,
                        turn,
                    )
                    heappush(queue, entry)
        return None

    def _segment(self, cell: _Cell, horizontal: bool) -> float:
        """由 ``cell`` 往右或往下一小段的長度與代價。"""
        x, y = cell
        if horizontal:
            return (self._rows.get(y) or self._line(y, horizontal=True))[x]
        return (self._columns.get(x) or self._line(x, horizontal=False))[y]

    def _line(self, index: int, *, horizontal: bool) -> list[float]:
        """一條候選線上每一小段的長度與經過模組、名稱的代價；用到時才計算。"""
        along = self.xs if horizontal else self.ys
        at = (self.ys if horizontal else self.xs)[index]
        costs = [float(b - a) for a, b in pairwise(along)]
        for left, top, right, bottom, weight in self._areas:
            low, high, begin, end = (
                (top, bottom, left, right) if horizontal else (left, right, top, bottom)
            )
            if not low <= at <= high:
                continue
            first = max(bisect_right(along, begin) - 1, 0)
            for i in range(first, min(bisect_left(along, end), len(costs))):
                inside = min(along[i + 1], end) - max(along[i], begin)
                costs[i] += weight * inside
        (self._rows if horizontal else self._columns)[index] = costs
        return costs

    def _meet(self, source: PortRef, cell: _Cell, way: int, turn: int) -> float:
        """在 ``cell`` 由 ``way`` 轉為 ``turn`` 時，和其他輸出的連線相遇的代價。"""
        x, y = cell
        arms = (
            self._used_h.get(cell),
            self._used_v.get(cell),
            self._used_h.get((x - 1, y)),
            self._used_v.get((x, y - 1)),
        )
        if not any(arms):
            return 0
        others = {ref for arm in arms if arm for ref in arm if ref != source}
        cost = 0
        for ref in others:
            right, down, left, up = (arm is not None and ref in arm for arm in arms)
            level, upright = left and right, up and down
            if turn % 2:  # 上下移動
                along, across = upright and not (left or right), level and not (up or down)
            else:
                along, across = level and not (up or down), upright and not (left or right)
            if way == turn and across:
                cost += _CROSS
            elif not (way == turn and along):  # 重疊的兩端已計入
                cost += _TOUCH
        return cost
