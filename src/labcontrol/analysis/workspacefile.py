"""工作區檔（``.lcwork``）：ZIP 檔，內含變數與系統的清單 ``workspace.json`` 與 NumPy 的 ``.npy`` 陣列。

不使用 pickle，開啟時不執行檔案中的任何內容。
"""

from __future__ import annotations

import io
import math
import os
import zipfile
from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.core.documents import DocumentFormat, render
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature

if TYPE_CHECKING:  # 會載入 scipy.linalg，因此有系統時才匯入，主控台才能很快啟動
    from labcontrol.analysis.namedsystem import NamedSystem

_LIST = "workspace.json"
_NONE = type(None)
_VARIABLE, _SYSTEM = "variable", "system"
_DATE = (1980, 1, 1, 0, 0, 0)  # 固定的時間，相同的工作區才會存出相同的檔案
_DTYPES = tuple(np.dtype(x) for x in ("<f8", "<c16", "|b1", "<i8"))
_DAMAGED = "改用備份，或重新匯入資料"


class WorkspaceFileError(WorkspaceError):
    """工作區檔無法讀寫，或內容不正確。"""


def _with_kinds(document: dict[str, Any]) -> dict[str, Any]:
    """第 1 版只有變數。"""
    rest = {key: value for key, value in document.items() if key != "variables"}
    return rest | {"items": [{"kind": _VARIABLE} | item for item in document["variables"]]}


FORMAT = DocumentFormat(
    name="labcontrol-workspace",
    version=2,
    suffix=".lcwork",
    label="工作區檔",
    error=WorkspaceFileError,
    upgrades={1: _with_kinds},
)


def save_workspace(path: str | os.PathLike[str], workspace: Workspace) -> None:
    """儲存全部變數；失敗時原有的檔案不變。"""
    FORMAT.write_bytes(path, dump_workspace(workspace))


def load_workspace(path: str | os.PathLike[str]) -> Workspace:
    return FORMAT.read_bytes(path, parse_workspace)


def dump_workspace(workspace: Workspace) -> bytes:
    arrays: list[np.ndarray] = []
    positions: dict[bytes, int] = {}

    def store(array: np.ndarray) -> int:
        """回傳陣列的編號；內容相同的陣列（例如共用的時間）只存一份。"""
        data = _npy(array)
        if data not in positions:
            positions[data] = len(arrays)
            arrays.append(array)
        return positions[data]

    def listed(item: Variable | NamedSystem) -> dict[str, Any]:
        if not isinstance(item, Variable):
            return {
                "kind": _SYSTEM,
                "name": item.name,
                "note": item.note,
                "sample_time": item.system.sample_time,
                "arrays": {
                    k: store(np.ascontiguousarray(v).reshape(v.shape))
                    for k, v in item.system.parts.items()
                },
            }
        enum = item.enum
        return {
            "kind": _VARIABLE,
            "name": item.name,
            "unit": item.unit,
            "temperature": None if item.temperature is None else item.temperature.value,
            "enum": None
            if enum is None
            else {"name": enum.name, "members": [list(x) for x in enum.members.items()]},
            "note": item.note,
            "values": store(item.values),
            "time": None if item.time is None else store(item.time),
        }

    items = [listed(item) for item in workspace]
    try:
        text = (render(FORMAT.header | {"items": items}) + "\n").encode("utf-8")
    except UnicodeEncodeError as error:
        raise WorkspaceFileError(
            "變數的說明或單位含有無法編碼的字元", fix="重新輸入含有特殊字元的文字"
        ) from error
    buffer = io.BytesIO()
    # 不壓縮：讀寫較快，也能由檔案大小直接判斷內容是否合理。
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr(zipfile.ZipInfo(_LIST, _DATE), text)
        for data, position in positions.items():
            archive.writestr(zipfile.ZipInfo(_entry(position), _DATE), data)
    return buffer.getvalue()


def parse_workspace(data: bytes) -> Workspace:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            # 沒有壓縮時，內容不會比檔案大；別人給的檔案可能以很小的檔案展開成極大的內容。
            stored = all(e.compress_type == zipfile.ZIP_STORED for e in entries)
            if not stored or sum(e.file_size for e in entries) > len(data):
                raise WorkspaceFileError(
                    "檔案被其他程式重新壓縮過，或內容不正確", fix="改用 LabControl 儲存的檔案"
                )
            contents = {e.filename: archive.read(e) for e in entries}
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError, ValueError) as error:
        raise WorkspaceFileError(
            "檔案不是工作區檔，或不完整、已損壞", fix=f"確認選擇的是 .lcwork 檔；{_DAMAGED}"
        ) from error
    if _LIST not in contents or len(contents) != len(entries):
        raise WorkspaceFileError("檔案中沒有變數清單，或內容重複", fix=_DAMAGED)
    document, _ = FORMAT.parse(FORMAT.text(contents.pop(_LIST)))
    FORMAT.fields(document, "檔案", format=str, format_version=int, app_version=str, items=list)
    items = document["items"]
    for number, item in enumerate(items, 1):
        _check_fields(item, f"第 {number} 個變數")
    used = {i for item in items for i in _positions(item)}
    if {_entry(i) for i in used} != contents.keys():
        raise WorkspaceFileError("變數清單和檔案中的陣列不相符", fix=_DAMAGED)
    arrays = {i: _array(contents[_entry(i)]) for i in used}
    return Workspace(
        [
            (_system if item["kind"] == _SYSTEM else _variable)(item, arrays, f"第 {n} 個變數")
            for n, item in enumerate(items, 1)
        ]
    )


def _positions(item: dict[str, Any]) -> list[int]:
    """使用的陣列的編號。"""
    if item["kind"] == _SYSTEM:
        return list(item["arrays"].values())
    return [i for i in (item["values"], item["time"]) if i is not None]


def _check_fields(item: Any, where: str) -> None:
    if isinstance(item, dict) and item.get("kind") == _SYSTEM:
        FORMAT.fields(
            item,
            where,
            kind=str,
            name=str,
            note=str,
            sample_time=(int, float, _NONE),
            arrays=dict,
        )
        FORMAT.fields(item["arrays"], f"{where}的陣列", **dict.fromkeys(item["arrays"], int))
        return
    FORMAT.fields(
        item,
        where,
        kind=str,
        name=str,
        unit=(str, _NONE),
        temperature=(str, _NONE),
        enum=(dict, _NONE),
        note=str,
        values=int,
        time=(int, _NONE),
    )
    if item["kind"] != _VARIABLE:
        raise FORMAT.invalid("kind", "更新 LabControl，或改用備份", where)
    if item["enum"] is not None:
        FORMAT.fields(item["enum"], f"{where}的列舉", name=str, members=list)


def _variable(item: dict[str, Any], arrays: dict[int, np.ndarray], where: str) -> Variable:
    values = arrays[item["values"]]
    if (values.dtype == np.int64) != (item["enum"] is not None):
        raise WorkspaceFileError(f"{where}的型別和列舉的設定不相符", fix=_DAMAGED)
    try:
        temperature = item["temperature"]
        enum = item["enum"]
        return Variable(
            item["name"],
            values,
            item["unit"],
            None if item["time"] is None else arrays[item["time"]],
            None if temperature is None else Temperature(temperature),
            None if enum is None else EnumSpec(enum["name"], _members(enum["members"])),
            item["note"],
        )
    except LabControlError as error:
        raise WorkspaceFileError(f"{where}不正確：{error.reason}", fix=error.fix) from error
    except (ValueError, TypeError) as error:
        raise WorkspaceFileError(f"{where}的溫度或列舉設定不正確", fix=_DAMAGED) from error


def _system(item: dict[str, Any], arrays: dict[int, np.ndarray], where: str) -> NamedSystem:
    from labcontrol.analysis.namedsystem import NamedSystem
    from labcontrol.analysis.systems import from_parts

    try:
        parts = {name: arrays[position] for name, position in item["arrays"].items()}
        return NamedSystem(item["name"], from_parts(parts, item["sample_time"]), item["note"])
    except LabControlError as error:
        raise WorkspaceFileError(f"{where}不正確：{error.reason}", fix=_DAMAGED) from error


def _members(pairs: list[Any]) -> dict[int, str]:
    members = {value: label for value, label in pairs}
    if len(members) != len(pairs):
        raise ValueError("列舉的值重複")
    return members


def _entry(position: int) -> str:
    return f"{position}.npy"


def _npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    little = array.astype(array.dtype.newbyteorder("<"), copy=False)
    np.lib.format.write_array(buffer, little, version=(1, 0), allow_pickle=False)
    return buffer.getvalue()


def _array(data: bytes) -> np.ndarray:
    """讀取 ``.npy``。先確認大小與型別才建立陣列，不相信檔案宣稱的大小。"""
    stream = io.BytesIO(data)
    try:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("不支援的版本")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        body = memoryview(data)[stream.tell() :]
        if fortran or dtype not in _DTYPES or math.prod(shape) * dtype.itemsize != len(body):
            raise ValueError("型別或大小不正確")
        return np.frombuffer(body, dtype).reshape(shape)
    except Exception as error:  # 損壞的標頭會使 NumPy 丟出多種例外
        raise WorkspaceFileError("變數的陣列資料不正確", fix=_DAMAGED) from error
