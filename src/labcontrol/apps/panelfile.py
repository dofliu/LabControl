"""面板檔：以 JSON 文字儲存操作面板的元件，和模型檔分開存放。

只儲存元件的種類、屬性、綁定與位置，不儲存參數的值。元件的屬性是否合規定，由建立元件的
一方檢查；綁定是否有效，連到模型時才知道。
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from labcontrol.apps.binding import Binding, ParamBinding, SignalBinding, SignalsBinding
from labcontrol.apps.layout import Rect
from labcontrol.apps.levels import Moves, relocate
from labcontrol.core.documents import DocumentFormat, Upgrades, render
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import NAME_SEPARATOR
from labcontrol.core.model import Model

FORMAT = "labcontrol-panel"
FORMAT_VERSION = 2
SUFFIX = ".lcpanel"

# 第 n 版 → 把第 n 版的內容換成第 n+1 版的函式，做法和模型檔相同。
UPGRADES: Upgrades = MappingProxyType(
    {
        1: lambda data: data,  # 第 2 版增加一組訊號的綁定（signals），原有的內容不變
    }
)

_FARTHEST = 100_000  # 位置與大小的上限（點），遠大於介面能擺放的範圍


class PanelFileError(LabControlError):
    """面板檔無法讀取、寫入，或內容不合規定。"""


@dataclass(frozen=True)
class SavedItem:
    """一個元件的完整設定。"""

    type_id: str
    properties: Mapping[str, Any]
    binding: Binding
    place: Rect


@dataclass(frozen=True)
class PanelFile:
    """``blocks`` 是存檔時，綁定的模組識別碼與名稱；用來發現識別碼已改指向其他模組。"""

    items: tuple[SavedItem, ...]
    blocks: Mapping[str, str]


def _document() -> DocumentFormat:
    return DocumentFormat(FORMAT, FORMAT_VERSION, SUFFIX, "面板檔", PanelFileError, UPGRADES)


def panel_path(model_path: Path) -> Path:
    """模型檔旁邊同名的面板檔，開啟模型時會自動載入。"""
    return model_path.with_suffix(SUFFIX)


# --- 綁定的模組名稱 ---


def bound_names(
    items: Iterable[SavedItem], model: Model, known: Mapping[str, str]
) -> dict[str, str]:
    """綁定的模組目前的名稱；模型中沒有的模組，沿用先前知道的名稱。"""
    names = {**known, **{path: name for path, name, _ in model.walk()}}
    return {x: names[x] for x in _bound(items) if x in names}


def renamed(
    items: Iterable[SavedItem], model: Model, known: Mapping[str, str]
) -> list[tuple[str, str, str]]:
    """名稱和先前不同的模組：路徑、先前與目前的名稱。可能只是改名，也可能已是不同的模組。"""
    names = {path: name for path, name, _ in model.walk()}
    return [
        (x, known[x], names[x])
        for x in _bound(items)
        if x in known and x in names and known[x] != names[x]
    ]


def relocated_names(known: Mapping[str, str], model: Model, moves: Moves) -> dict[str, str]:
    """模組的路徑改變後，先前知道的名稱；``model`` 是改變之後的模型。

    名稱含有所在的子系統，因此一起更新。模組本身的名稱已經和先前不同時保留，才會繼續提醒。
    """
    now = {path: (name, node.name) for path, name, node in model.walk()}
    result = {}
    for old, name in known.items():
        new = relocate(old, moves)
        if new != old and new in now:
            full, own = now[new]
            if name == own or name.endswith(NAME_SEPARATOR + own):
                name = full
        result[new] = name
    return result


def _bound(items: Iterable[SavedItem]) -> list[str]:
    return list(dict.fromkeys(x for item in items for x in item.binding.block_ids))


# --- 存檔 ---


def save_panel(path: str | os.PathLike[str], panel: PanelFile) -> None:
    """存成面板檔；失敗時原有的檔案不受影響。"""
    _document().write(path, dump_panel(panel))


def dump_panel(panel: PanelFile) -> str:
    """轉成面板檔的文字；內容相同時，文字也相同。元件依前後順序排列，後面的在上方。"""
    document = _document()
    data = {
        **document.header,
        "blocks": dict(sorted(panel.blocks.items())),
        "items": [
            {
                "type": item.type_id,
                "place": [item.place.x, item.place.y, item.place.width, item.place.height],
                "binding": _dump_binding(document, item.binding),
                "properties": {
                    name: document.encode(value, f"屬性「{name}」")
                    for name, value in sorted(item.properties.items())
                },
            }
            for item in panel.items
        ],
    }
    return render(data) + "\n"


def _dump_binding(document: DocumentFormat, binding: Binding) -> dict[str, Any]:
    """沒有指定的項目不寫出。"""
    if isinstance(binding, SignalsBinding):
        return {"signals": {name: _dump_binding(document, one) for name, one in binding.signals}}
    data: dict[str, Any] = {"block": binding.block_id}
    if isinstance(binding, ParamBinding):
        data["param"] = binding.param
        data |= {
            name: document.encode(value, f"「{name}」")
            for name, value in (("on", binding.on), ("off", binding.off))
            if value is not None
        }
    else:
        data["port"] = binding.port
    if binding.unit is not None:
        data["unit"] = binding.unit
    if binding.element:
        data["element"] = [int(i) for i in binding.element]
    return data


# --- 載入 ---


def load_panel(path: str | os.PathLike[str]) -> PanelFile:
    """開啟面板檔；不修改磁碟上的檔案。"""
    return _document().read(path, parse_panel)


def parse_panel(text: str) -> PanelFile:
    """由面板檔的文字還原內容。"""
    document = _document()
    data, _ = document.parse(text)
    document.fields(
        data, "檔案", format=str, format_version=int, app_version=str, blocks=dict, items=list
    )
    if not all(isinstance(name, str) for name in data["blocks"].values()):
        raise document.invalid("blocks", '使用 {"模組識別碼": "模組名稱"}')
    items = tuple(_load_item(document, item, i) for i, item in enumerate(data["items"], 1))
    return PanelFile(items, data["blocks"])


def _load_item(document: DocumentFormat, item: Any, number: int) -> SavedItem:
    where = f"第 {number} 個元件"
    document.fields(item, where, type=str, place=list, binding=dict, properties=dict)
    place = item["place"]
    if (
        len(place) != 4
        or not all(type(x) is int and 0 <= x <= _FARTHEST for x in place)
        or 0 in place[2:]
    ):
        raise document.invalid("place", "使用 [左, 上, 寬, 高]，都是不小於 0 的整數", where)
    properties = {
        name: document.decode(value, name, where) for name, value in item["properties"].items()
    }
    return SavedItem(
        item["type"], properties, _load_binding(document, item["binding"], where), Rect(*place)
    )


def _load_binding(document: DocumentFormat, data: Any, where: str) -> Binding:
    where += "的 binding "
    if "signals" in data:
        document.fields(data, where, signals=dict)
        return SignalsBinding(
            tuple(
                (name, _load_single(document, one, f"{where}的訊號 {name} ", signal=True))
                for name, one in data["signals"].items()
            )
        )
    return _load_single(document, data, where, signal="port" in data)


def _load_single(
    document: DocumentFormat, data: Any, where: str, *, signal: bool
) -> ParamBinding | SignalBinding:
    number = (int, float, str)
    required: dict[str, Any] = {"block": str}
    optional: dict[str, Any] = {"unit": str, "element": list}
    if signal:
        required["port"] = str
    else:
        required["param"] = str
        optional |= {"on": number, "off": number}
    present = {
        name: kind for name, kind in optional.items() if isinstance(data, dict) and name in data
    }
    document.fields(data, where, **required, **present)
    element = data.get("element", [])
    if not all(type(i) is int and i >= 1 for i in element):
        raise document.invalid("element", "使用從 1 開始的整數，例如 [2] 或 [1, 3]", where)
    unit = data.get("unit")
    if signal:
        return SignalBinding(data["block"], data["port"], unit, tuple(element))
    return ParamBinding(
        data["block"], data["param"], unit, tuple(element), data.get("on"), data.get("off")
    )
