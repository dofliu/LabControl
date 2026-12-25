"""模組面板的內容：模組庫與使用者模組庫的分類與搜尋。不依賴 Qt。"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from labcontrol.apps.userlibrary import UserLibrary, UserModule
from labcontrol.core.hierarchy import STRUCTURE
from labcontrol.core.registry import BUILTIN, BlockRegistry

USER_CATEGORY = "使用者模組庫"
_USER = "user-module:"  # 類型代號不含冒號，因此不會混淆


@dataclass(frozen=True)
class Entry:
    """模組面板中的一項。``source`` 是「內建」、外掛名稱或使用者模組庫。

    ``type_id`` 是類型代號；使用者模組沒有類型代號，由 ``user_key`` 產生。
    """

    type_id: str
    label: str
    category: str
    description: str
    source: str
    note: str = ""  # 使用者模組的版本與檔名

    @property
    def details(self) -> str:
        if self.note:
            return "\n".join(filter(None, (self.label, self.description, self.note)))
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


def user_key(module: UserModule) -> str:
    return _USER + module.id


def user_module(key: str, library: UserLibrary | None) -> UserModule | None:
    """``user_key`` 指的使用者模組；是其他模組，或模組庫中已經沒有時為 None。"""
    if library is None or not key.startswith(_USER):
        return None
    return library.get(key.removeprefix(_USER))


def user_entries(library: UserLibrary) -> list[Entry]:
    return [
        Entry(
            user_key(module),
            module.name,
            USER_CATEGORY,
            module.description,
            USER_CATEGORY,
            f"第 {module.revision} 版，檔案 {module.path.name}",
        )
        for module in library.modules
    ]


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
