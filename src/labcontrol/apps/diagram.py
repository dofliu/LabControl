"""方塊圖的幾何計算：模組的大小、埠的位置與自動排列。

單位是介面的點，都是整數；向右、向下為正。不依賴 Qt。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from labcontrol.core.block import Block
from labcontrol.core.model import POSITION_LIMIT, Connection, Model, Point

GRID = 10  # 格線；模組的大小與埠的位置都是它的倍數，水平的連線才能拉直
WIDTH = 100
MIN_HEIGHT = 60
PORT_GAP = 20
GAP_X = 80  # 自動排列時的間隔，留給連線
GAP_Y = 40  # 留給模組下方的名稱
STUB = 10  # 連線在埠旁邊保持水平的長度，看得出接到哪一側
_SWEEPS = 8


def block_height(block: Block) -> int:
    """容納較多埠的一側；是 20 的倍數，因此埠都在格線上。"""
    ports = max(len(block.input_ports), len(block.output_ports))
    return max(MIN_HEIGHT, PORT_GAP * (ports + 1))


def port_offset(block: Block, port: str, *, output: bool) -> Point:
    """埠相對於模組左上角的位置：輸入在左、輸出在右。

    已經不存在的埠（例如參數修改後留下的連線）放在該側的中央。
    """
    names = [p.name for p in (block.output_ports if output else block.input_ports)]
    y = block_height(block) // 2
    if port in names:
        y += PORT_GAP * names.index(port) - PORT_GAP * (len(names) - 1) // 2
    return Point(WIDTH if output else 0, y)


def port_captions(block: Block, *, output: bool) -> list[str]:
    """方塊內一側的埠名稱，依埠的順序；只有一個埠且沒有特別的符號時是空的。

    左側是輸入、右側是輸出，因此「輸入 1」只需寫成「1」。
    """
    ports, prefix = (block.output_ports, "輸出 ") if output else (block.input_ports, "輸入 ")
    marks = [block.port_mark(port.name) for port in ports]
    if len(ports) < 2 and not any(marks):
        return [""] * len(ports)
    return [
        mark or port.label.removeprefix(prefix) for mark, port in zip(marks, ports, strict=True)
    ]


def link_path(model: Model, positions: Mapping[str, Point], link: Connection) -> list[Point]:
    """連線經過的點，由輸出埠到輸入埠。中間是直線，可能經過其他模組。

    接回同一個模組時由上方繞過，否則整條線都會被模組蓋住。
    """

    def locate(ref, output: bool) -> Point:
        corner = positions[ref.block_id]
        offset = port_offset(model.node(ref.block_id).block, ref.port, output=output)
        return Point(corner.x + offset.x, corner.y + offset.y)

    start, end = locate(link.source, True), locate(link.target, False)
    leave, enter = Point(start.x + STUB, start.y), Point(end.x - STUB, end.y)
    around = []
    if link.source.block_id == link.target.block_id:
        above = positions[link.source.block_id].y - STUB
        around = [Point(leave.x, above), Point(enter.x, above)]
    return [start, leave, *around, enter, end]


def moved(starts: Mapping[str, Point], anchor: str, dx: float, dy: float) -> dict[str, Point]:
    """一起移動數個模組後的位置：``anchor`` 對齊格線，其他模組和它的相對位置不變。"""

    def shift(axis: int, distance: float) -> int:
        values = [point[axis] for point in starts.values()]
        origin = starts[anchor][axis]
        wanted = math.floor((origin + distance) / GRID + 0.5) * GRID - origin
        return min(max(wanted, -POSITION_LIMIT - min(values)), POSITION_LIMIT - max(values))

    x, y = shift(0, dx), shift(1, dy)
    return {block_id: Point(p.x + x, p.y + y) for block_id, p in starts.items()}


@dataclass(frozen=True)
class _Edge:
    source: str
    target: str
    rise: int  # 目標減來源的垂直位置，等於此值時連線是水平的


def arrange(model: Model, block_ids: Iterable[str] | None = None) -> dict[str, Point]:
    """計算新的位置，不修改模型。訊號大致由左往右，回授除外；模組互不重疊。

    ``block_ids`` 是要排列的模組，省略時為全部；其他已有位置的模組不動，新排列的放在它們下方。
    互不相連的部分上下分開。結果只由模型的內容決定。
    """
    chosen = {node.id for node in model.nodes}
    if block_ids is not None:
        chosen &= set(block_ids)
    nodes = [node.id for node in model.nodes if node.id in chosen]
    heights = {node.id: block_height(node.block) for node in model.nodes}
    edges = [
        _Edge(
            source.block_id,
            target.block_id,
            port_offset(model.node(source.block_id).block, source.port, output=True).y
            - port_offset(model.node(target.block_id).block, target.port, output=False).y,
        )
        # 排序後，結果與接線的先後無關。
        for target, source in sorted((link.target, link.source) for link in model.connections)
        if source.block_id in chosen and target.block_id in chosen
    ]
    fixed = [
        (point, heights[node.id])
        for node in model.nodes
        if node.id not in chosen and (point := model.position(node.id)) is not None
    ]
    left = min((point.x for point, _ in fixed), default=0)
    top = max((point.y + height + GAP_Y for point, height in fixed), default=0)
    result: dict[str, Point] = {}
    for group in _groups(nodes, edges):
        inside = set(group)
        forward = _forward_edges(group, [e for e in edges if e.source in inside])
        columns = _columns(group, forward)
        rows = _rows(columns, forward, heights)
        first = min(rows.values())
        for column, members in enumerate(columns):
            for block_id in members:
                x = left + column * (WIDTH + GAP_X)
                result[block_id] = Point(x, top + rows[block_id] - first)
        top += max(rows[i] + heights[i] for i in group) - first + GAP_Y
    return {block_id: result[block_id] for block_id in nodes}


def dropped(block: Block, x: float, y: float) -> Point:
    """以（x, y）為中心放置模組時的左上角，對齊格線並限制在允許的範圍內。"""

    def corner(center: float, size: int) -> int:
        value = math.floor((center - size / 2) / GRID + 0.5) * GRID
        return min(max(value, -POSITION_LIMIT), POSITION_LIMIT)

    return Point(corner(x, WIDTH), corner(y, block_height(block)))


def free_spot(model: Model, block: Block, wanted: Point) -> Point:
    """由 ``wanted`` 往下找第一個不碰到其他模組與名稱的位置；找到範圍之外時仍用 ``wanted``。"""
    height, y = block_height(block), wanted.y
    near = [
        (point.y, point.y + block_height(node.block) + GAP_Y)
        for node in model.nodes
        if (point := model.position(node.id)) is not None
        and abs(point.x - wanted.x) < WIDTH + GAP_X
    ]
    for top, bottom in sorted(near):
        if top < y + height + GAP_Y and y < bottom:
            y = math.ceil(bottom / GRID) * GRID
    return Point(wanted.x, y) if y <= POSITION_LIMIT else wanted


def place_missing(model: Model) -> bool:
    """替還沒有位置的模組排列位置；全部都有位置時不改變並回傳 False。"""
    missing = [node.id for node in model.nodes if model.position(node.id) is None]
    model.place(arrange(model, missing))
    return bool(missing)


def _groups(nodes: Sequence[str], edges: Sequence[_Edge]) -> list[list[str]]:
    """互相連接的模組為一組，不考慮方向。"""
    near: dict[str, list[str]] = {i: [] for i in nodes}
    for edge in edges:
        near[edge.source].append(edge.target)
        near[edge.target].append(edge.source)
    order = {block_id: i for i, block_id in enumerate(nodes)}
    groups, seen = [], set()
    for start in nodes:
        if start in seen:
            continue
        seen.add(start)
        group = [start]
        for block_id in group:  # 走訪時繼續加長
            fresh = [i for i in dict.fromkeys(near[block_id]) if i not in seen]
            seen.update(fresh)
            group += fresh
        groups.append(sorted(group, key=order.__getitem__))
    return groups


def _forward_edges(nodes: Sequence[str], edges: Sequence[_Edge]) -> list[_Edge]:
    """去除回授的連線，剩下的沒有迴路。由沒有輸入的模組開始，深度優先走訪。

    依完成順序的相反順序排列時，只有回到走訪途中模組的連線會往回指。
    """
    following: dict[str, list[str]] = {i: [] for i in nodes}
    for edge in edges:
        following[edge.source].append(edge.target)
    fed = {edge.target for edge in edges}
    finished: dict[str, int] = {}
    seen: set[str] = set()
    for start in sorted(nodes, key=lambda i: i in fed):
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(following[start]))]  # 不用遞迴，長串的模型才不會超過深度限制
        while stack:
            block_id, rest = stack[-1]
            target = next((i for i in rest if i not in seen), None)
            if target is None:
                finished[block_id] = len(finished)
                stack.pop()
            else:
                seen.add(target)
                stack.append((target, iter(following[target])))
    kept = [e for e in edges if finished[e.source] > finished[e.target]]
    return sorted(kept, key=lambda e: -finished[e.source])  # 來源的先後即拓撲順序


def _columns(nodes: Sequence[str], forward: Sequence[_Edge]) -> list[list[str]]:
    """每個模組在所有來源的右側；沒有來源的模組緊鄰第一個使用它的模組。"""
    column = dict.fromkeys(nodes, 0)
    for edge in forward:
        column[edge.target] = max(column[edge.target], column[edge.source] + 1)
    fed = {edge.target for edge in forward}
    nearest: dict[str, int] = {}
    for edge in forward:
        if edge.source not in fed:
            nearest[edge.source] = min(nearest.get(edge.source, len(nodes)), column[edge.target])
    column |= {block_id: value - 1 for block_id, value in nearest.items()}
    result: list[list[str]] = [[] for _ in range(max(column.values()) + 1)]
    for block_id in nodes:
        result[column[block_id]].append(block_id)
    return result


def _rows(
    columns: Sequence[Sequence[str]], forward: Sequence[_Edge], heights: dict[str, int]
) -> dict[str, int]:
    """垂直位置：輪流對齊左側與右側相連的模組，讓連線盡量水平、少交叉。"""
    before: dict[str, list[tuple[str, int, float]]] = {i: [] for c in columns for i in c}
    after: dict[str, list[tuple[str, int, float]]] = {i: [] for c in columns for i in c}
    place = {block_id: i for i, column in enumerate(columns) for block_id in column}
    for edge in forward:
        weight = 1 / (place[edge.target] - place[edge.source])  # 相鄰的優先，主要路徑才會直
        before[edge.target].append((edge.source, edge.rise, weight))
        after[edge.source].append((edge.target, -edge.rise, weight))
    rows: dict[str, int] = {}
    for column in columns:
        rows |= _spaced([(0.0, i) for i in column], heights)
    for sweep in range(_SWEEPS):
        near, order = (before, columns) if sweep % 2 == 0 else (after, columns[::-1])
        for column in order:
            wanted = [
                (
                    sum((rows[i] + rise) * w for i, rise, w in near[b])
                    / sum(w for *_, w in near[b])
                    if near[b]
                    else rows[b],
                    b,
                )
                for b in column
            ]
            wanted.sort(key=lambda item: item[0])  # 相同時保持原本的先後
            rows |= _spaced(wanted, heights)
    return rows


def _spaced(wanted: Sequence[tuple[float, str]], heights: dict[str, int]) -> dict[str, int]:
    """依序排開且不重疊，與希望位置的差的平方和最小（保序迴歸），再對齊格線。"""
    offsets, total = [], 0
    for _, block_id in wanted:
        offsets.append(total)
        total += heights[block_id] + GAP_Y
    blocks: list[tuple[float, int]] = []  # （平均值，個數）
    for (y, _), offset in zip(wanted, offsets, strict=True):
        mean, count = y - offset, 1
        while blocks and blocks[-1][0] > mean:
            last, size = blocks.pop()
            mean, count = (mean * count + last * size) / (count + size), count + size
        blocks.append((mean, count))
    # 先對齊再加上累積的高度，先後不變，因此不會重疊。
    starts = [math.floor(mean / GRID + 0.5) * GRID for mean, count in blocks for _ in range(count)]
    return {
        block_id: start + offset
        for (_, block_id), start, offset in zip(wanted, starts, offsets, strict=True)
    }
