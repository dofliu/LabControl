"""模型檔：以 JSON 文字存檔與載入。只含資料，開啟時不執行檔案中的任何內容。"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from collections.abc import Collection
from dataclasses import asdict, dataclass
from fractions import Fraction
from numbers import Integral, Real
from types import MappingProxyType, NoneType
from typing import Any

from labcontrol.core.documents import DocumentFormat, Upgrades, render
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import Subsystem
from labcontrol.core.model import (
    Connection,
    LibraryRef,
    Model,
    ModelError,
    SavedBlock,
    check_depth,
)
from labcontrol.core.registry import BlockRegistry

FORMAT = "labcontrol-model"
FORMAT_VERSION = 4
SUFFIX = ".lcmodel"


def _add_positions(data: dict[str, Any]) -> dict[str, Any]:
    """第 2 版加入模組的位置，以及逐行儲存的多行文字；第 1 版的模組都沒有位置。"""
    return {**data, "blocks": [{**block, "position": None} for block in data["blocks"]]}


# 第 n 版 → 把第 n 版的內容換成第 n+1 版的函式。改變格式時提高 FORMAT_VERSION 並在此加入一項。
# 第 3 版起模組可以有內層（model），改變模組的欄位時須逐層處理。
UPGRADES: Upgrades = MappingProxyType(
    {
        1: _add_positions,
        2: lambda data: data,  # 第 3 版增加子系統的內層，原有的內容不變
        3: lambda data: data,  # 第 4 版的子系統可以有 library，記錄取自哪個使用者模組
    }
)

# 不接受很大的指數，否則精確換算會耗盡記憶體。
_SECONDS = re.compile(r"(\d+\.?\d*|\.\d+)([eE][+-]?\d{1,3})?|\d+/\d+", re.ASCII)
_MAX_SECONDS_LENGTH = 100


class ModelFileError(LabControlError):
    """模型檔無法讀取、寫入，或內容不合規定。"""


def _document() -> DocumentFormat:
    return DocumentFormat(FORMAT, FORMAT_VERSION, SUFFIX, "模型檔", ModelFileError, UPGRADES)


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
    """存成模型檔；失敗時原有的檔案不受影響。"""
    _document().write(path, dump_model(model, settings))


def dump_model(
    model: Model,
    settings: SimulationSettings | None = None,
    *,
    only: Collection[str] | None = None,
) -> str:
    """轉成模型檔的文字。結果只由模型的內容決定，與接線及填寫參數的先後無關。

    ``only`` 是要包含的模組，省略時是全部；只寫出兩端都包含在內的連線。
    """
    settings = settings or SimulationSettings()
    data = {
        **_document().header,
        "simulation": {
            "solver": settings.solver,
            "step": settings.step,
            "stop_time": settings.stop_time,
            "rtol": settings.rtol,
            "atol": settings.atol,
        },
        **_graph(model, only),
    }
    return render(data) + "\n"


def _graph(model: Model, only: Collection[str] | None = None) -> dict[str, Any]:
    """一層的模組與連線；子系統的內層放在該模組的 ``model``。"""
    nodes = [node for node in model.nodes if only is None or node.id in only]
    order = {node.id: i for i, node in enumerate(nodes)}
    links = [link for link in model.connections if all(ref.block_id in order for ref in link)]

    def position(link: Connection) -> tuple[int, list[tuple[int, str]]]:
        # 數字部分依大小排列，讓 u10 排在 u2 之後。不使用模組的埠順序，因為外掛可能沒有安裝。
        parts = re.findall(r"[0-9]+|[^0-9]+", link.target.port)
        return order[link.target.block_id], [
            (int(x), "") if x[0] in "0123456789" else (-1, x) for x in parts
        ]

    return {
        "last_id": model.last_id,
        "blocks": [
            {
                "id": node.id,
                "type": node.type_id,
                "type_version": node.version,
                "name": node.name,
                "position": model.position(node.id),
                "params": {
                    name: _encode_param(node.params[name], name, node.name)
                    for name in sorted(node.params)
                },
                **({} if node.library is None else {"library": asdict(node.library)}),
                **({} if node.inner is None else {"model": _graph(node.inner)}),
            }
            for node in nodes
        ],
        "connections": [
            {"from": list(link.source), "to": list(link.target)}
            for link in sorted(links, key=position)
        ],
    }


def _encode_param(value: Any, name: str, block: str) -> Any:
    """多行文字逐行儲存，用 git 比對時才看得出改了哪一行。"""
    if isinstance(value, str) and "\n" in value:
        return {"lines": value.split("\n")}
    return _document().encode(value, f"參數「{name}」", block)


def content_digest(model: Model) -> str:
    """模型內容的指紋。不含位置、最後使用的編號，以及內層取自模組庫的哪一版，它們不影響結果。"""
    graph = _graph(model)
    _strip(graph)
    return hashlib.sha256(json.dumps(graph, sort_keys=True).encode("ascii")).hexdigest()


def _strip(graph: dict[str, Any]) -> None:
    del graph["last_id"]
    for block in graph["blocks"]:
        del block["position"]
        block.pop("library", None)
        if "model" in block:
            _strip(block["model"])


# --- 載入 ---


def load_model(path: str | os.PathLike[str], registry: BlockRegistry) -> ModelFile:
    """開啟模型檔。缺少外掛等問題仍可開啟，由 ``Model.check`` 列出；不修改磁碟上的檔案。"""
    return _document().read(path, lambda text: parse_model(text, registry))


def parse_model(text: str, registry: BlockRegistry) -> ModelFile:
    """由模型檔的文字還原模型。"""
    document = _document()
    data, original = document.parse(text)
    document.fields(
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
    document.fields(
        simulation, "simulation", solver=str, step=str, stop_time=str, rtol=number, atol=number
    )
    settings = SimulationSettings(**simulation)
    model = _restore(data, registry, "檔案", "", 0)
    return ModelFile(model, settings, original if original != FORMAT_VERSION else None)


def _restore(
    data: dict[str, Any], registry: BlockRegistry, where: str, prefix: str, depth: int
) -> Model:
    """還原一層；``prefix`` 在訊息中指出是哪一個子系統。"""
    check_depth(depth)
    if data["last_id"] < 0:
        raise _document().invalid("last_id", "使用大於或等於 0 的整數", where)
    blocks = [
        _saved_block(item, f"{prefix}第 {i} 個模組", registry, depth)
        for i, item in enumerate(data["blocks"], 1)
    ]
    links = [
        _saved_link(item, f"{prefix}第 {i} 條連線") for i, item in enumerate(data["connections"], 1)
    ]
    return Model.restore(registry, blocks, links, data["last_id"])


def _saved_block(item: Any, where: str, registry: BlockRegistry, depth: int) -> SavedBlock:
    document = _document()
    nested = isinstance(item, dict) and item.get("type") == Subsystem.spec.type_id
    document.fields(
        item,
        where,
        id=str,
        type=str,
        type_version=int,
        name=str,
        position=(list, NoneType),
        params=dict,
        **({"model": dict} if nested else {}),
        **({"library": dict} if nested and "library" in item else {}),
    )
    if item["type_version"] < 1:
        raise document.invalid("type_version", "使用從 1 開始的整數", where)
    params = {name: _decode_param(value, name, where) for name, value in item["params"].items()}
    inner = None
    if nested:
        inside = f"子系統「{item['name']}」"
        document.fields(item["model"], inside, last_id=int, blocks=list, connections=list)
        try:
            inner = _restore(item["model"], registry, inside, f"{inside}的", depth + 1)
        except ModelError as error:  # 只有模組名稱，不知道是哪一層
            error.reason = f"{inside}內：{error.reason}"
            raise
    return SavedBlock(
        item["id"],
        item["type"],
        item["type_version"],
        item["name"],
        params,
        item["position"],
        inner,
        _library_ref(item["library"], where) if "library" in item else None,
    )


def _library_ref(item: Any, where: str) -> LibraryRef:
    document = _document()
    document.fields(item, f"{where}的 library", id=str, revision=int, digest=str)
    try:
        return LibraryRef(**item)
    except ModelError as error:
        raise document.error(f"{where}的{error.reason}", fix=error.fix) from error


def _decode_param(value: Any, name: str, where: str) -> Any:
    if not isinstance(value, dict) or set(value) != {"lines"}:
        return _document().decode(value, name, where)
    lines = value["lines"]
    if not isinstance(lines, list) or not lines or not all(isinstance(x, str) for x in lines):
        raise _document().invalid(name, '多行文字使用 {"lines": ["第一行", "第二行"]}', where)
    return "\n".join(lines)


def _saved_link(item: Any, where: str) -> tuple[tuple[str, str], tuple[str, str]]:
    document = _document()
    document.fields(item, where, **{"from": list, "to": list})
    for name in ("from", "to"):
        ref = item[name]
        if len(ref) != 2 or not all(isinstance(x, str) and x for x in ref):
            raise document.invalid(name, '使用 ["模組識別碼", "埠名稱"]', where)
    return tuple(item["from"]), tuple(item["to"])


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
