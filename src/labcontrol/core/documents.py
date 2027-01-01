"""LabControl 各種檔案共用的 JSON 讀寫：版本、升級、錯誤說明與固定的排版。

檔案只含資料，開啟時不執行其中的任何內容。
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from labcontrol import __version__
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import replace_file
from labcontrol.core.units import Quantity

Upgrades = Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]]


@dataclass(frozen=True)
class DocumentFormat:
    """一種檔案。``upgrades`` 的第 n 項把第 n 版的內容換成第 n+1 版。"""

    name: str  # 檔案中 ``format`` 欄位的值
    version: int
    suffix: str
    label: str  # 訊息中的稱呼，例如「模型檔」
    error: type[LabControlError]
    upgrades: Upgrades

    # --- 存檔 ---

    @property
    def header(self) -> dict[str, Any]:
        return {"format": self.name, "format_version": self.version, "app_version": __version__}

    def write(self, path: str | os.PathLike[str], text: str) -> None:
        """先寫到暫存檔再取代，中途失敗時原有的檔案不受影響。"""
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as error:
            raise self.error(
                f"無法儲存「{Path(path).name}」：文字含有無法編碼的字元",
                fix="重新輸入含有特殊字元的文字",
            ) from error
        self.write_bytes(path, data)

    def write_bytes(self, path: str | os.PathLike[str], data: bytes) -> None:
        """和 ``write`` 相同，內容不是文字時使用。"""
        try:
            replace_file(path, data)
        except OSError as error:
            raise self.error(
                f"無法寫入「{path}」：{error.strerror or error}",
                fix="確認資料夾存在、有寫入權限，且磁碟還有空間",
            ) from error

    def encode(self, value: Any, where: str, block: str | None = None) -> Any:
        """設定值 → JSON 的值；數值不損失精確度。"""
        if isinstance(value, Quantity):
            return {"value": self.encode(value.value, where, block), "unit": value.unit}
        if isinstance(value, (np.ndarray, np.generic)):
            value = value.tolist()
        if isinstance(value, (bool, str)):
            return str(value) if isinstance(value, str) else value
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            number = float(value)
            if math.isfinite(number):
                return number
        elif isinstance(value, (list, tuple)):
            return [self.encode(x, where, block) for x in value]
        elif hasattr(value, "__array__") or isinstance(value, range):
            return self.encode(np.asarray(value), where, block)
        raise self.error(
            f"{where}的值「{value}」不能存檔", fix="改用數值、文字、布林值或陣列", block=block
        )

    # --- 載入 ---

    def read[T](self, path: str | os.PathLike[str], parse: Callable[[str], T]) -> T:
        """讀取文字檔並以 ``parse`` 解讀；錯誤訊息會指出檔名。"""
        return self.read_bytes(path, lambda data: parse(self.text(data)))

    def read_bytes[T](self, path: str | os.PathLike[str], parse: Callable[[bytes], T]) -> T:
        """和 ``read`` 相同，``parse`` 收到的是檔案原本的內容。"""
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as error:
            raise self.error(
                f"無法讀取「{path}」：{error.strerror or error}", fix="確認檔案存在且有讀取權限"
            ) from error
        try:
            return parse(data)
        except LabControlError as error:
            raise self.error(
                f"無法開啟「{path.name}」：{error.reason}",
                fix=error.fix,
                block=error.block,
                port=error.port,
            ) from error

    def text(self, data: bytes) -> str:
        try:
            return data.decode("utf-8-sig")  # 有些編輯器會在開頭加上 BOM
        except UnicodeDecodeError as error:
            raise self.error(
                "檔案不是 UTF-8 文字",
                fix=f"確認選擇的是{self.label}；用其他編輯器改過時，以 UTF-8 重新儲存",
            ) from error

    def parse(self, text: str) -> tuple[dict[str, Any], int]:
        """解讀 JSON 並升級到目前的版本；回傳內容與檔案原本的版本。"""
        data = self._json(text)
        if not isinstance(data, dict) or data.get("format") != self.name:
            raise self.error(
                f"這不是 LabControl {self.label}", fix=f"選擇副檔名為 {self.suffix} 的檔案"
            )
        version = data.get("format_version")
        if type(version) is not int or version < 1:
            raise self.invalid("format_version", "使用從 1 開始的整數")
        if version > self.version:
            raise self.error(
                f"檔案格式是第 {version} 版，"
                f"這一版 LabControl（{__version__}）只支援到第 {self.version} 版",
                fix=f"更新 LabControl；這個檔案由 {data.get('app_version', '未知')} 版儲存",
            )
        original = version
        while version < self.version:
            try:
                data = self.upgrades[version](data)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
                raise self.error(
                    f"無法由第 {version} 版格式升級，檔案的內容可能不完整",
                    fix="改用備份或先前的版本",
                ) from error
            version += 1
        return data, original

    def _json(self, text: str) -> Any:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = dict(pairs)
            if len(result) != len(pairs):
                names = [name for name, _ in pairs]
                repeated = next(name for name in names if names.count(name) > 1)
                raise self.error(f"欄位「{repeated}」重複", fix="只保留其中一個")
            return result

        def finite(literal: str) -> float:
            value = float(literal)
            if not math.isfinite(value):
                raise self.error(f"數值「{literal}」不是有限的數值", fix="改用有限的數值")
            return value

        try:
            return json.loads(
                text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
            )
        except json.JSONDecodeError as error:
            raise self.error(
                f"第 {error.lineno} 行第 {error.colno} 個字附近不是正確的 JSON，檔案可能不完整或損壞",
                fix="改用備份；曾用 git 合併時，檢查是否留下衝突標記",
            ) from error
        except (ValueError, RecursionError) as error:  # 位數過多的整數，或過深的巢狀結構
            raise self.error("檔案含有過長的數字或過深的結構", fix="改用備份") from error

    def decode(self, value: Any, name: str, where: str) -> Any:
        """JSON 的值 → 設定值。型別與範圍由參數規格檢查，這裡只確認結構。"""
        number = value
        if isinstance(value, dict):
            if set(value) != {"value", "unit"} or not isinstance(value["unit"], str):
                raise self.invalid(name, '帶單位的數值使用 {"value": 數值, "unit": "單位"}', where)
            number = value["value"]
        rows = number if isinstance(number, list) else [number]
        items = [x for row in rows for x in (row if isinstance(row, list) else [row])]
        if not all(isinstance(x, (bool, int, float, str)) for x in items):
            raise self.invalid(name, "使用數值、文字、布林值，或最多兩層的陣列", where)
        return Quantity(number, value["unit"]) if isinstance(value, dict) else value

    def fields(self, item: Any, where: str, **kinds: type | tuple[type, ...]) -> None:
        """欄位須完全符合。不認識的欄位也拒絕，否則再次存檔時會悄悄遺失。"""
        fix = f"改用備份，或對照其他{self.label}修正"
        if not isinstance(item, dict):
            raise self.error(f"{where}的格式不正確", fix=fix)
        unknown, missing = sorted(item.keys() - kinds), [x for x in kinds if x not in item]
        if unknown or missing:
            reasons = [f"缺少欄位「{'、'.join(missing)}」"] if missing else []
            reasons += [f"有不認識的欄位「{'、'.join(unknown)}」"] if unknown else []
            raise self.error(f"{where}{'，'.join(reasons)}", fix=fix)
        for name, kind in kinds.items():
            if not isinstance(item[name], kind) or isinstance(item[name], bool):
                raise self.invalid(name, fix, where)

    def invalid(self, name: str, fix: str, where: str = "檔案") -> LabControlError:
        return self.error(f"{where}的欄位「{name}」不合規定", fix=fix)


def render(value: Any, indent: str = "") -> str:
    """固定的排版：陣列、帶單位的數值、每條連線與多行文字的每一行各占一行，方便用 git 比對。"""
    inner = indent + "  "
    if isinstance(value, dict) and set(value) == {"lines"} and isinstance(value["lines"], list):
        lines = [inner + _compact(x) for x in value["lines"]]
        return '{"lines": [\n' + ",\n".join(lines) + f"\n{indent}]}}"
    if isinstance(value, dict) and value and set(value) not in ({"from", "to"}, {"value", "unit"}):
        lines = [f"{inner}{_compact(key)}: {render(x, inner)}" for key, x in value.items()]
        return "{\n" + ",\n".join(lines) + f"\n{indent}}}"
    if isinstance(value, list) and any(isinstance(x, dict) for x in value):
        return "[\n" + ",\n".join(inner + render(x, inner) for x in value) + f"\n{indent}]"
    return _compact(value)


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)
