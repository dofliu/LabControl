"""方塊圖的複製與貼上：剪貼簿的內容與貼上的位置。不依賴 Qt。"""

from __future__ import annotations

from collections.abc import Collection

from labcontrol.apps.diagram import WIDTH, block_height, free_shift, moved, place_missing
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import dump_model, parse_model

MIME = "application/x-labcontrol-blocks"


class ClipboardError(LabControlError):
    """剪貼簿沒有可以貼上的模組。"""


def copy_blocks(model: Model, block_ids: Collection[str]) -> str:
    """選取的模組與它們之間的連線，格式和模型檔相同，因此沿用相同的檢查與版本升級。"""
    return dump_model(model, only=block_ids)


def read_blocks(text: str, model: Model) -> Model:
    """把剪貼簿的內容讀成另一個模型，還沒有加入 ``model``。內容可能來自其他程式，須完整檢查。"""
    part = parse_model(text, model.registry).model
    if not part.nodes:
        raise ClipboardError("剪貼簿沒有模組", fix="在方塊圖選取模組並複製後，再貼上")
    place_missing(part)
    return part


def bounds(model: Model) -> tuple[int, int, int, int]:
    """全部的方塊占用的範圍：左、上、右、下。模組都要有位置。"""
    corners = [(model.position(node.id), block_height(node.block)) for node in model.nodes]
    return (
        min(p.x for p, _ in corners),
        min(p.y for p, _ in corners),
        max(p.x for p, _ in corners) + WIDTH,
        max(p.y + height for p, height in corners),
    )


def center_at(part: Model, x: float, y: float) -> None:
    """整組移到以（x, y）為中心的位置並對齊格線，相對位置不變。"""
    left, top, right, bottom = bounds(part)
    _shift(part, x - (left + right) / 2, y - (top + bottom) / 2)


def avoid(part: Model, model: Model) -> None:
    """整組往下移到不碰到 ``model`` 中其他模組與名稱的位置，相對位置不變。"""
    placed = [(node.block, part.position(node.id)) for node in part.nodes]
    _shift(part, 0, free_shift(model, placed))


def _shift(part: Model, dx: float, dy: float) -> None:
    starts = {node.id: part.position(node.id) for node in part.nodes}
    part.place(moved(starts, next(iter(starts)), dx, dy))
