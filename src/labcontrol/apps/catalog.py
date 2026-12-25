"""模組面板的內容：模組庫的分類與搜尋。不依賴 Qt。"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from labcontrol.core.hierarchy import STRUCTURE
from labcontrol.core.registry import BUILTIN, BlockRegistry


@dataclass(frozen=True)
class Entry:
    """模組庫中的一種模組。``source`` 是「內建」或外掛名稱。"""

    type_id: str
    label: str
    category: str
    description: str
    source: str

    @property
    def details(self) -> str:
        origin = "" if self.source == BUILTIN else f"\n來源：外掛「{self.source}」"
        return f"{self.label}\n{self.description}{origin}"


def catalog(registry: BlockRegistry) -> dict[str, list[Entry]]:
    """類別 → 模組，都依註冊順序，最後是子系統。模組庫只註冊已完成的模組，因此全部列出。"""
    groups: dict[str, list[Entry]] = {}
    for cls in (*registry, *STRUCTURE.values()):
        spec = cls.spec
        source = BUILTIN if spec.type_id in STRUCTURE else registry.source(spec.type_id)
        entry = Entry(spec.type_id, spec.label, spec.category, spec.description, source)
        groups.setdefault(spec.category, []).append(entry)
    return groups


def matches(query: str, *texts: str) -> bool:
    """以空白分隔的每個詞都要出現；不分大小寫與全形半形。空白的搜尋符合全部。"""
    found = _normal("\n".join(texts))
    return all(word in found for word in _normal(query).split())


def search(query: str, entries: Iterable[Entry]) -> list[Entry]:
    """符合的模組。名稱符合的在前，其次才是只有代號、類別或說明符合的。"""
    found = [
        e
        for e in entries
        if matches(query, e.label, e.type_id, e.category, e.description, e.source)
    ]
    return sorted(found, key=lambda e: not matches(query, e.label))


def _normal(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()
