"""操作面板的擺放計算：格線、找空位、移動、縮放與對齊。

單位是介面的點，都是整數；原點在面板左上角，向右、向下為正。不依賴 Qt。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

CELL = 10  # 拖曳與方向鍵的間隔，也是元件之間預留的空隙
LIMIT = 10_000  # 移動與縮放的範圍上限，避免元件被移到找不回來的地方


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def overlaps(self, other: Rect, gap: int = 0) -> bool:
        """重疊，或距離小於 ``gap``。"""
        return (
            self.x < other.right + gap
            and other.x < self.right + gap
            and self.y < other.bottom + gap
            and other.y < self.bottom + gap
        )


ARRANGEMENTS = {
    "left": "靠左對齊",
    "center": "水平置中",
    "right": "靠右對齊",
    "top": "靠上對齊",
    "middle": "垂直置中",
    "bottom": "靠下對齊",
    "same_width": "相同寬度",
    "same_height": "相同高度",
    "spread_x": "水平等距",
    "spread_y": "垂直等距",
}


def needed(command: str) -> int:
    """``arrange`` 至少需要的元件個數；兩個元件之間只有一個間距，不能談等距。"""
    return 3 if command.startswith("spread") else 2


def snap(value: float) -> int:
    """最接近的格線。"""
    return math.floor(value / CELL + 0.5) * CELL


def round_up(value: float) -> int:
    """不小於 ``value`` 的格線。"""
    return math.ceil(value / CELL) * CELL


def find_space(width: int, height: int, others: Sequence[Rect], room: int) -> Rect:
    """由上而下、由左而右，第一個不碰到其他元件且不超出寬度 ``room`` 的位置。

    比 ``room`` 還寬的元件放在最左邊。
    """
    columns = sorted({CELL, *(round_up(other.right) + CELL for other in others)})
    rows = sorted({CELL, *(round_up(other.bottom) + CELL for other in others)})
    for y in rows:
        for x in columns:
            rect = Rect(x, y, width, height)
            if x > CELL and rect.right + CELL > room:
                break
            if not any(rect.overlaps(other, CELL) for other in others):
                return rect
    raise AssertionError("最下方一定有空位")


def moved(rects: Sequence[Rect], dx: int, dy: int) -> list[Rect]:
    """一起移動；碰到邊界時整組停住，相對位置不變。"""
    dx = _limited(dx, min(r.x for r in rects), max(r.right for r in rects))
    dy = _limited(dy, min(r.y for r in rects), max(r.bottom for r in rects))
    return [replace(r, x=r.x + dx, y=r.y + dy) for r in rects]


def _limited(delta: int, low: int, high: int) -> int:
    return max(-low, min(delta, max(LIMIT - high, 0)))


def resized(
    rect: Rect, edges: tuple[int, int], dx: float, dy: float, minimum: tuple[int, int]
) -> Rect:
    """拖動邊緣，對齊格線；另一側的邊緣不動。

    ``edges`` 是水平與垂直方向拖動的邊緣：-1 為左或上，1 為右或下，0 為不變。
    """
    x, width = _stretched(rect.x, rect.right, edges[0], dx, minimum[0])
    y, height = _stretched(rect.y, rect.bottom, edges[1], dy, minimum[1])
    return Rect(x, y, width, height)


def _stretched(low: int, high: int, edge: int, delta: float, minimum: int) -> tuple[int, int]:
    if edge < 0:
        low = max(min(snap(low + delta), high - minimum), 0)
    elif edge > 0:
        high = max(min(snap(high + delta), LIMIT), low + minimum)
    return low, high - low


def arrange(command: str, rects: Sequence[Rect], minimums: Sequence[tuple[int, int]]) -> list[Rect]:
    """對齊、統一大小或等距排列。

    對齊與等距以整組的外框為準；統一大小以第一個元件為準，但不小於各元件需要的大小。
    """
    if len(rects) < needed(command):
        return list(rects)
    if command == "same_width":
        return [
            replace(r, width=max(rects[0].width, low[0]))
            for r, low in zip(rects, minimums, strict=True)
        ]
    if command == "same_height":
        return [
            replace(r, height=max(rects[0].height, low[1]))
            for r, low in zip(rects, minimums, strict=True)
        ]
    left, right = min(r.x for r in rects), max(r.right for r in rects)
    top, bottom = min(r.y for r in rects), max(r.bottom for r in rects)
    match command:
        case "left":
            return [replace(r, x=left) for r in rects]
        case "center":
            return [replace(r, x=(left + right - r.width) // 2) for r in rects]
        case "right":
            return [replace(r, x=right - r.width) for r in rects]
        case "top":
            return [replace(r, y=top) for r in rects]
        case "middle":
            return [replace(r, y=(top + bottom - r.height) // 2) for r in rects]
        case "bottom":
            return [replace(r, y=bottom - r.height) for r in rects]
        case "spread_x":
            starts = _spread([(r.x, r.width) for r in rects], right - left)
            return [replace(r, x=max(x, 0)) for r, x in zip(rects, starts, strict=True)]
        case "spread_y":
            starts = _spread([(r.y, r.height) for r in rects], bottom - top)
            return [replace(r, y=max(y, 0)) for r, y in zip(rects, starts, strict=True)]
    raise ValueError(command)


def _spread(spans: Sequence[tuple[int, int]], total: int) -> list[int]:
    """保持原有的先後順序，讓相鄰元件的間距相等（相差最多 1 點）；放不下時等量重疊。

    重疊很多時結果可能是負數，由 ``arrange`` 限制在面板內。
    """
    order = sorted(range(len(spans)), key=lambda i: 2 * spans[i][0] + spans[i][1])
    free = total - sum(size for _, size in spans)
    starts = [0] * len(spans)
    used = min(start for start, _ in spans)
    for position, index in enumerate(order):
        starts[index] = used + free * position // (len(spans) - 1)
        used += spans[index][1]
    return starts
