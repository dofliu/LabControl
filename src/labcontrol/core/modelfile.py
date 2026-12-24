"""模型檔：以 JSON 文字存檔與載入。只含資料，開啟時不執行檔案中的任何內容。"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol import __version__
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Connection, Model, SavedBlock
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.units import Quantity

FORMAT = "labcontrol-model"
FORMAT_VERSION = 1
SUFFIX = ".lcmodel"

# 第 n 版 → 把第 n 版的內容換成第 n+1 版的函式。改變格式時提高 FORMAT_VERSION 並在此加入一項。
UPGRADES: Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]] = MappingProxyType({})

# 不接受很大的指數，否則精確換算會耗盡記憶體。
_SECONDS = re.compile(r"(\d+\.?\d*|\.\d+)([eE][+-]?\d{1,3})?|\d+/\d+", re.ASCII)
_MAX_SECONDS_LENGTH = 100


class ModelFileError(LabControlError):
    """模型檔無法讀取、寫入，或內容不合規定。"""


@dataclass(frozen=True)
class SimulationSettings:
    """隨模型儲存的模擬設定。時間是秒數文字，避免浮點誤差；可用分數，例如 ``"1/3"``。

    這裡只檢查各值本身；求解器是否存在、結束時間能否被步長整除，由引擎檢查。
    """

    solver: str = "rk4"
    step: str = "0.01"
    stop_time: str = "10"
    rtol: float = 1e-6
    atol: float = 1e-9

    def __post_init__(self) -> None:
        if not isinstance(self.solver, str) or not self.solver.strip():
            raise ModelFileError("沒有指定求解器", fix="填入求解器名稱，例如 rk4")
        step, stop = _seconds(self.step, "步長"), _seconds(self.stop_time, "結束時間")
        if float(Fraction(step)) == 0:
            raise ModelFileError("步長必須大於 0", fix="輸入大於 0 的秒數，例如 0.001")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "stop_time", stop)
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 < value < math.inf
                or float(value) == 0
            ):
                raise ModelFileError(
                    f"容許誤差 {name} 的值「{value}」不合規定", fix="輸入大於 0 的數值，例如 1e-6"
                )
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True)
class ModelFile:
    """載入的內容。檔案是舊版格式時，``upgraded_from`` 是原本的版本；磁碟上的檔案不變。"""

    model: Model
    settings: SimulationSettings
    upgraded_from: int | None = None


# --- 存檔 ---


def save_model(
    path: str | os.PathLike[str], model: Model, settings: SimulationSettings | None = None
) -> None:
    """存成模型檔。先寫到暫存檔再取代，中途失敗時原有的檔案不受影響。"""
    path = Path(path)
    try:
        data = dump_model(model, settings).encode("utf-8")
        target = path.resolve()  # 路徑是符號連結時，更新它指向的檔案
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with open(temporary, "xb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, target)
        except BaseException:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise
    except UnicodeEncodeError as error:
        raise ModelFileError(
            f"無法儲存「{path.name}」：文字含有無法編碼的字元",
            fix="重新輸入模組的文字參數",
        ) from error
    except OSError as error:
        raise ModelFileError(
            f"無法寫入「{path}」：{error.strerror or error}",
            fix="確認資料夾存在、有寫入權限，且磁碟還有空間",
        ) from error


def dump_model(model: Model, settings: SimulationSettings | None = None) -> str:
    """轉成模型檔的文字。結果只由模型的內容決定，與接線及填寫參數的先後無關。"""
    settings = settings or SimulationSettings()
    order = {node.id: i for i, node in enumerate(model.nodes)}

    def position(link: Connection) -> tuple[int, list[tuple[int, str]]]:
        # 數字部分依大小排列，讓 u10 排在 u2 之後。不使用模組的埠順序，因為外掛可能沒有安裝。
        parts = re.findall(r"[0-9]+|[^0-9]+", link.target.port)
        return order[link.target.block_id], [
            (int(x), "") if x[0] in "0123456789" else (-1, x) for x in parts
        ]

    data = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "app_version": __version__,
        "simulation": {
            "solver": settings.solver,
            "step": settings.step,
            "stop_time": settings.stop_time,
            "rtol": settings.rtol,
            "atol": settings.atol,
        },
        "last_id": model.last_id,
        "blocks": [
            {
                "id": node.id,
                "type": node.type_id,
                "type_version": node.version,
                "name": node.name,
                "params": {
                    name: _encode(node.params[name], name, node.name)
                    for name in sorted(node.params)
                },
            }
            for node in model.nodes
        ],
        "connections": [
            {"from": list(link.source), "to": list(link.target)}
            for link in sorted(model.connections, key=position)
        ],
    }
    return _render(data) + "\n"


def _encode(value: Any, name: str, block: str) -> Any:
    """參數值 → JSON 的值；數值不損失精確度。"""
    if isinstance(value, Quantity):
        return {"value": _encode(value.value, name, block), "unit": value.unit}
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
        return [_encode(x, name, block) for x in value]
    elif hasattr(value, "__array__") or isinstance(value, range):
        return _encode(np.asarray(value), name, block)
    raise ModelFileError(
        f"參數「{name}」的值「{value}」不能存檔", fix="改用數值、文字、布林值或陣列", block=block
    )


def _render(value: Any, indent: str = "") -> str:
    """固定的排版：陣列、帶單位的數值與每條連線各占一行，用 git 比對時容易看出改了什麼。"""
    inner = indent + "  "
    if isinstance(value, dict) and value and set(value) not in ({"from", "to"}, {"value", "unit"}):
        lines = [f"{inner}{_compact(key)}: {_render(x, inner)}" for key, x in value.items()]
        return "{\n" + ",\n".join(lines) + f"\n{indent}}}"
    if isinstance(value, list) and any(isinstance(x, dict) for x in value):
        return "[\n" + ",\n".join(inner + _render(x, inner) for x in value) + f"\n{indent}]"
    return _compact(value)


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


# --- 載入 ---


def load_model(path: str | os.PathLike[str], registry: BlockRegistry) -> ModelFile:
    """開啟模型檔。缺少外掛等問題仍可開啟，由 ``Model.check`` 列出；不修改磁碟上的檔案。"""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ModelFileError(
            f"無法讀取「{path}」：{error.strerror or error}", fix="確認檔案存在且有讀取權限"
        ) from error
    try:
        try:
            text = data.decode("utf-8-sig")  # 有些編輯器會在開頭加上 BOM
        except UnicodeDecodeError as error:
            raise ModelFileError(
                "檔案不是 UTF-8 文字",
                fix="確認選擇的是模型檔；用其他編輯器改過時，以 UTF-8 重新儲存",
            ) from error
        return parse_model(text, registry)
    except LabControlError as error:
        raise ModelFileError(
            f"無法開啟「{path.name}」：{error.reason}",
            fix=error.fix,
            block=error.block,
            port=error.port,
        ) from error


def parse_model(text: str, registry: BlockRegistry) -> ModelFile:
    """由模型檔的文字還原模型。"""
    data = _parse_json(text)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ModelFileError("這不是 LabControl 模型檔", fix=f"選擇副檔名為 {SUFFIX} 的檔案")
    version = data.get("format_version")
    if type(version) is not int or version < 1:
        raise _invalid("format_version", "使用從 1 開始的整數")
    if version > FORMAT_VERSION:
        raise ModelFileError(
            f"檔案格式是第 {version} 版，這一版 LabControl（{__version__}）只支援到第 {FORMAT_VERSION} 版",
            fix=f"更新 LabControl；這個檔案由 {data.get('app_version', '未知')} 版儲存",
        )
    original = version
    while version < FORMAT_VERSION:
        try:
            data = UPGRADES[version](data)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            raise ModelFileError(
                f"無法由第 {version} 版格式升級，檔案的內容可能不完整", fix="改用備份或先前的版本"
            ) from error
        version += 1

    _fields(
        data,
        "檔案",
        format=str,
        format_version=int,
        app_version=str,
        simulation=dict,
        last_id=int,
        blocks=list,
        connections=list,
    )
    simulation = data["simulation"]
    number = (int, float)
    _fields(simulation, "simulation", solver=str, step=str, stop_time=str, rtol=number, atol=number)
    settings = SimulationSettings(**simulation)
    if data["last_id"] < 0:
        raise _invalid("last_id", "使用大於或等於 0 的整數")
    model = Model.restore(
        registry,
        [_saved_block(item, i) for i, item in enumerate(data["blocks"], 1)],
        [_saved_link(item, i) for i, item in enumerate(data["connections"], 1)],
        data["last_id"],
    )
    return ModelFile(model, settings, original if original != FORMAT_VERSION else None)


def _parse_json(text: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            names = [name for name, _ in pairs]
            repeated = next(name for name in names if names.count(name) > 1)
            raise ModelFileError(f"欄位「{repeated}」重複", fix="只保留其中一個")
        return result

    def finite(literal: str) -> float:
        value = float(literal)
        if not math.isfinite(value):
            raise ModelFileError(f"數值「{literal}」不是有限的數值", fix="改用有限的數值")
        return value

    try:
        return json.loads(text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    except json.JSONDecodeError as error:
        raise ModelFileError(
            f"第 {error.lineno} 行第 {error.colno} 個字附近不是正確的 JSON，檔案可能不完整或損壞",
            fix="改用備份；曾用 git 合併時，檢查是否留下衝突標記",
        ) from error
    except (ValueError, RecursionError) as error:  # 位數過多的整數，或過深的巢狀結構
        raise ModelFileError("檔案含有過長的數字或過深的結構", fix="改用備份") from error


def _saved_block(item: Any, number: int) -> SavedBlock:
    where = f"第 {number} 個模組"
    _fields(item, where, id=str, type=str, type_version=int, name=str, params=dict)
    if item["type_version"] < 1:
        raise _invalid("type_version", "使用從 1 開始的整數", where)
    params = {name: _decode(value, name, where) for name, value in item["params"].items()}
    return SavedBlock(item["id"], item["type"], item["type_version"], item["name"], params)


def _saved_link(item: Any, number: int) -> tuple[tuple[str, str], tuple[str, str]]:
    where = f"第 {number} 條連線"
    _fields(item, where, **{"from": list, "to": list})
    for name in ("from", "to"):
        ref = item[name]
        if len(ref) != 2 or not all(isinstance(x, str) and x for x in ref):
            raise _invalid(name, '使用 ["模組識別碼", "埠名稱"]', where)
    return tuple(item["from"]), tuple(item["to"])


def _decode(value: Any, name: str, where: str) -> Any:
    """JSON 的值 → 參數值。型別與範圍由參數規格檢查，這裡只確認結構。"""
    number = value
    if isinstance(value, dict):
        if set(value) != {"value", "unit"} or not isinstance(value["unit"], str):
            raise _invalid(name, '帶單位的數值使用 {"value": 數值, "unit": "單位"}', where)
        number = value["value"]
    rows = number if isinstance(number, list) else [number]
    items = [x for row in rows for x in (row if isinstance(row, list) else [row])]
    if not all(isinstance(x, (bool, int, float, str)) for x in items):
        raise _invalid(name, "使用數值、文字、布林值，或最多兩層的陣列", where)
    return Quantity(number, value["unit"]) if isinstance(value, dict) else value


def _fields(item: Any, where: str, **kinds: type | tuple[type, ...]) -> None:
    """欄位須完全符合。不認識的欄位也拒絕，否則再次存檔時會悄悄遺失。"""
    if not isinstance(item, dict):
        raise ModelFileError(f"{where}的格式不正確", fix="改用備份，或對照其他模型檔修正")
    unknown, missing = sorted(item.keys() - kinds), [x for x in kinds if x not in item]
    if unknown or missing:
        reasons = [f"缺少欄位「{'、'.join(missing)}」"] if missing else []
        reasons += [f"有不認識的欄位「{'、'.join(unknown)}」"] if unknown else []
        raise ModelFileError(f"{where}{'，'.join(reasons)}", fix="改用備份，或對照其他模型檔修正")
    for name, kind in kinds.items():
        if not isinstance(item[name], kind) or isinstance(item[name], bool):
            raise _invalid(name, "改用備份，或對照其他模型檔修正", where)


def _invalid(name: str, fix: str, where: str = "檔案") -> ModelFileError:
    return ModelFileError(f"{where}的欄位「{name}」不合規定", fix=fix)


def _seconds(value: Any, what: str) -> str:
    """檢查秒數並轉成文字。"""
    text = value
    if isinstance(value, (Integral, Fraction)) and not isinstance(value, bool):
        text = str(value)
    elif isinstance(value, Real) and not isinstance(value, bool):
        text = f"{float(value):.15g}"  # 與 exact_seconds 對浮點數的處理相同
    if isinstance(text, str):
        text = text.strip()
        if len(text) <= _MAX_SECONDS_LENGTH and _SECONDS.fullmatch(text):
            with contextlib.suppress(OverflowError, ZeroDivisionError):
                float(Fraction(text))
                return text
    raise ModelFileError(
        f"{what}「{str(text)[:_MAX_SECONDS_LENGTH]}」不合規定",
        fix="輸入不小於 0 的秒數，例如 0.01 或 1/3",
    )
