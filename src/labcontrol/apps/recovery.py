"""自動復原檔：保存還沒存檔的模型與面板，程式異常結束後可以取回。

每個執行中的程式最多有一份復原檔，並鎖定旁邊的鎖定檔；沒有被鎖定的復原檔，就是異常結束時
留下的。內容只有模型檔與面板檔的文字及它們的位置，開啟時不執行其中的任何內容。
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType, NoneType
from typing import Any

from labcontrol.apps.panelfile import PanelFile, dump_panel, parse_panel
from labcontrol.core.documents import DocumentFormat, render
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import FileLock, fingerprint
from labcontrol.core.modelfile import ModelFile, dump_model, parse_model
from labcontrol.core.registry import BlockRegistry

FORMAT = "labcontrol-recovery"
FORMAT_VERSION = 1
SUFFIX = ".lcrecovery"
_LOCK = ".lock"


class RecoveryError(LabControlError):
    """復原檔無法讀取、寫入，或內容不合規定。"""


@dataclass(frozen=True)
class Origin:
    """內容對應的檔案。``digest`` 是開啟或存檔時的指紋，``modified`` 表示有未儲存的改變。"""

    path: Path | None = None
    digest: str | None = None
    modified: bool = False

    @property
    def unsaved(self) -> bool:
        """磁碟上沒有相同的內容；包含檔案後來被改過或刪除。"""
        if self.path is None:
            return self.modified
        return self.modified or fingerprint(self.path) != self.digest


@dataclass(frozen=True)
class Snapshot:
    model: ModelFile
    panel: PanelFile
    model_origin: Origin
    panel_origin: Origin


def _document() -> DocumentFormat:
    return DocumentFormat(
        FORMAT, FORMAT_VERSION, SUFFIX, "復原檔", RecoveryError, MappingProxyType({})
    )


def dump_snapshot(snapshot: Snapshot) -> str:
    model, panel = snapshot.model, snapshot.panel
    data = {
        **_document().header,
        "upgraded_from": model.upgraded_from,
        "model_file": _dump_origin(snapshot.model_origin),
        "panel_file": _dump_origin(snapshot.panel_origin),
        "model": {"lines": dump_model(model.model, model.settings).split("\n")},
        "panel": {"lines": dump_panel(panel).split("\n")},
    }
    return render(data) + "\n"


def _dump_origin(origin: Origin) -> dict[str, Any]:
    # 下次啟動時的工作目錄可能不同，因此使用絕對路徑。
    path = None if origin.path is None else os.path.abspath(origin.path)
    return {"path": path, "digest": origin.digest, "modified": int(origin.modified)}


def parse_snapshot(text: str, registry: BlockRegistry) -> Snapshot:
    document = _document()
    data, _ = document.parse(text)
    document.fields(
        data,
        "檔案",
        format=str,
        format_version=int,
        app_version=str,
        upgraded_from=(int, NoneType),
        model_file=dict,
        panel_file=dict,
        model=dict,
        panel=dict,
    )
    opened = parse_model(_lines(data, "model"), registry)
    return Snapshot(
        ModelFile(opened.model, opened.settings, data["upgraded_from"] or opened.upgraded_from),
        parse_panel(_lines(data, "panel")),
        _load_origin(data, "model_file"),
        _load_origin(data, "panel_file"),
    )


def _lines(data: dict[str, Any], name: str) -> str:
    document = _document()
    document.fields(data[name], f"欄位「{name}」", lines=list)
    lines = data[name]["lines"]
    if not all(isinstance(x, str) for x in lines):
        raise document.invalid(name, "改用其他復原檔")
    return "\n".join(lines)


def _load_origin(data: dict[str, Any], name: str) -> Origin:
    item, text = data[name], (str, NoneType)
    _document().fields(item, f"欄位「{name}」", path=text, digest=text, modified=int)
    path = None if item["path"] is None else Path(item["path"])
    return Origin(path, item["digest"], bool(item["modified"]))


class Leftover:
    """異常結束時留下的復原檔。取得期間鎖定，其他視窗不會同時處理同一份。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.time = datetime.fromtimestamp(path.stat().st_mtime)

    def load(self, registry: BlockRegistry) -> Snapshot:
        return _document().read(self.path, lambda text: parse_snapshot(text, registry))

    def discard(self) -> None:
        _remove(self.path)


class RecoveryStore:
    """這個視窗的復原檔，以及其他程式留下的復原檔。"""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._path: Path | None = None
        self._lock: FileLock | None = None

    def write(self, snapshot: Snapshot) -> None:
        """寫入目前的內容，取代這個視窗先前的復原檔；失敗時先前的仍在。"""
        text = dump_snapshot(snapshot)
        if self._path is None:
            # 每次重新開始都用新的名稱，才不會和正在檢查舊檔的其他程式互相干擾。
            path = self._folder / f"{uuid.uuid4().hex}{SUFFIX}"
            try:
                self._folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                lock = FileLock(path.with_suffix(_LOCK))
            except OSError as error:
                raise RecoveryError(
                    f"無法寫入「{self._folder}」：{error.strerror or error}",
                    fix="確認資料夾有寫入權限，且磁碟還有空間",
                ) from error
            try:
                _document().write(path, text)
            except BaseException:
                lock.release(remove=True)
                raise
            self._path, self._lock = path, lock
        else:
            _document().write(self._path, text)

    def clear(self) -> None:
        """內容已存檔或放棄，不再需要復原檔。"""
        if self._path is not None:
            _remove(self._path)
            self._lock.release(remove=True)
            self._path = self._lock = None

    def leftovers(self) -> Iterator[Leftover]:
        """異常結束時留下的復原檔，新的在前；取得下一個時，解除前一個的鎖定。"""
        try:
            found = [(path.stat().st_mtime, path) for path in self._folder.glob(f"*{SUFFIX}")]
        except OSError:
            return
        for _, path in sorted(found, reverse=True):
            try:
                lock = FileLock(path.with_suffix(_LOCK))
            except OSError:  # 還在使用，包含這個視窗自己的
                continue
            try:
                if path.exists():  # 檢查途中可能已由另一個視窗處理完
                    yield Leftover(path)
            finally:
                lock.release(remove=not path.exists())


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        raise RecoveryError(
            f"無法刪除復原檔「{path}」：{error.strerror or error}", fix="關閉程式後自行刪除這個檔案"
        ) from error
