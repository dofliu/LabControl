"""使用者模組庫：把子系統存成模組檔，在其他模型重複使用。不依賴 Qt。

模型保存完整的內容，另外記下取自哪個模組的哪一版（``LibraryRef``），因此沒有模組庫時仍可開啟
並模擬；模組庫有新版時也不自動改變模型，由使用者以 ``update`` 更新。
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType

from labcontrol.apps.checking import Notice
from labcontrol.apps.diagram import place_missing
from labcontrol.apps.levels import Levels
from labcontrol.core.documents import DocumentFormat, render
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.hierarchy import SEPARATOR
from labcontrol.core.model import LibraryRef, Model, Node, Severity, unused_name
from labcontrol.core.modelfile import content_digest, dump_model, parse_model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import PortSpec

FORMAT = "labcontrol-block"
FORMAT_VERSION = 1
SUFFIX = ".lcblock"
FOLDER_VARIABLE = "LABCONTROL_LIBRARY"

_FORBIDDEN = re.compile(r'[<>:"/\\|?*\s]')  # Windows 檔名不可使用的字元，以及空白
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)
_MAX_NAME_LENGTH = 60


class UserLibraryError(LabControlError):
    """使用者模組無法讀取、儲存或更新。"""


def default_folder() -> Path:
    """模組庫的資料夾；可用環境變數 ``LABCONTROL_LIBRARY`` 指定，例如多人共用的資料夾。"""
    chosen = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(chosen).expanduser() if chosen else Path.home() / "LabControl" / "library"


# --- 模組檔 ---


@dataclass(frozen=True)
class UserModule:
    """一個模組檔。``id`` 不會因改名或改檔名而改變；``revision`` 每次修改加 1。

    ``model`` 是子系統的內層，不可修改；放入模型時使用它的複本。
    """

    id: str
    revision: int
    name: str
    description: str
    model: Model
    path: Path | None = None

    @property
    def ref(self) -> LibraryRef:
        return LibraryRef(self.id, self.revision, content_digest(self.model))


def _document() -> DocumentFormat:
    return DocumentFormat(
        FORMAT, FORMAT_VERSION, SUFFIX, "模組檔", UserLibraryError, MappingProxyType({})
    )


def dump_module(module: UserModule) -> str:
    # 內容使用模型檔的格式，舊版的升級與檢查才能共用。
    data = {
        **_document().header,
        "id": module.id,
        "revision": module.revision,
        "name": module.name,
        "description": module.description,
        "model": json.loads(dump_model(module.model)),
    }
    return render(data) + "\n"


def parse_module(text: str, registry: BlockRegistry) -> UserModule:
    document = _document()
    data, _ = document.parse(text)
    document.fields(
        data,
        "檔案",
        format=str,
        format_version=int,
        app_version=str,
        id=str,
        revision=int,
        name=str,
        description=str,
        model=dict,
    )
    if not re.fullmatch(r"[0-9a-f]{32}", data["id"]):
        raise document.invalid("id", "改用備份，或刪除這個檔案後重新存入模組庫")
    if data["revision"] < 1:
        raise document.invalid("revision", "使用從 1 開始的整數")
    if data["name"] != _check_name(data["name"]):
        raise document.invalid("name", "刪除名稱前後的空白")
    model = parse_model(json.dumps(data["model"]), registry).model
    place_missing(model)
    return UserModule(data["id"], data["revision"], data["name"], data["description"], model)


def _check_name(name: str) -> str:
    """和模組的名稱使用相同的規則，因為放入模型時就是模組的名稱。"""
    if not name.strip() or not name.isprintable():
        raise UserLibraryError(f"名稱「{name}」不合規定", fix="填入一行文字，不可空白")
    return name.strip()


# --- 模組庫 ---


class UserLibrary:
    """一個資料夾中的全部模組檔（不含子資料夾）。

    無法使用的檔案列在 ``problems``，不影響其他模組。檔案可能由其他程式或其他人修改，
    以 ``reload`` 重新讀取。
    """

    def __init__(self, folder: str | os.PathLike[str], registry: BlockRegistry) -> None:
        self.folder = Path(folder)
        self._registry = registry
        self._modules: dict[str, UserModule] = {}
        self.problems: tuple[LabControlError, ...] = ()
        self.reload()

    def reload(self) -> None:
        found: dict[str, UserModule] = {}
        problems: list[LabControlError] = []
        for path in self._files(problems):
            try:
                module = self._read(path)
            except LabControlError as error:
                problems.append(error)
                continue
            other = found.get(module.id)
            if other is not None:
                kept, ignored = (
                    (module, other) if module.revision > other.revision else (other, module)
                )
                problems.append(
                    UserLibraryError(
                        f"「{ignored.path.name}」和「{kept.path.name}」是同一個模組，"
                        f"使用版本較新的「{kept.path.name}」（第 {kept.revision} 版）",
                        fix="只保留其中一個檔案；要當成另一個模組時，放入模型後另存成新的模組",
                    )
                )
                module = kept
            found[module.id] = module
        self._modules = dict(sorted(found.items(), key=lambda item: (item[1].name, item[0])))
        self.problems = tuple(problems)

    def _files(self, problems: list[LabControlError]) -> list[Path]:
        try:
            return sorted(p for p in self.folder.iterdir() if p.suffix.lower() == SUFFIX)
        except FileNotFoundError:
            return []  # 還沒有存過任何模組
        except OSError as error:
            problems.append(
                UserLibraryError(
                    f"無法讀取模組庫「{self.folder}」：{error.strerror or error}",
                    fix="確認它是資料夾且有讀取權限",
                )
            )
            return []

    def _read(self, path: Path) -> UserModule:
        module = _document().read(path, lambda text: parse_module(text, self._registry))
        return replace(module, path=path)

    @property
    def modules(self) -> tuple[UserModule, ...]:
        """依名稱排列。"""
        return tuple(self._modules.values())

    def get(self, module_id: str) -> UserModule | None:
        return self._modules.get(module_id)

    def create(self, name: str, inner: Model, description: str = "") -> UserModule:
        """把 ``inner`` 存成新的模組；失敗時不留下檔案。"""
        name = _check_name(name)
        if any(module.name == name for module in self.modules):
            raise UserLibraryError(
                f"模組庫已經有「{name}」", fix="改用其他名稱；要修改原有的模組時，存成它的新版本"
            )
        inner = _checked(inner)
        module = UserModule(uuid.uuid4().hex, 1, name, description, inner)
        text = dump_module(module)  # 內容不能存檔時，先丟出錯誤再建立資料夾
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise UserLibraryError(
                f"無法建立模組庫的資料夾「{self.folder}」：{error.strerror or error}",
                fix=f"確認有寫入權限，或以環境變數 {FOLDER_VARIABLE} 指定其他資料夾",
            ) from error
        return self._write(unused_path(self.folder, name, SUFFIX), text)

    def revise(
        self,
        base: LibraryRef,
        inner: Model,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> UserModule:
        """以 ``inner`` 存成模組的下一版，取代原本的檔案。沒有任何改變時不寫入檔案。

        ``base`` 是修改時依據的版本；模組庫已經有別的版本時拒絕，避免蓋掉別人的修改。
        """
        known = self.get(base.id)
        if known is None:
            raise UserLibraryError(
                "模組庫中沒有這個模組，不能存成它的新版本", fix="改存成新的模組，或先放回原本的檔案"
            )
        current = self._read(known.path)  # 讀取後可能又被其他程式改過
        if current.id != base.id:
            raise UserLibraryError(
                f"「{known.path.name}」已經換成其他模組", fix="重新讀取模組庫後再存一次"
            )
        if _revision_differs(current, base):
            raise UserLibraryError(
                f"模組庫的「{current.name}」已經是另一個內容（第 {current.revision} 版），"
                f"這裡是由第 {base.revision} 版修改而來",
                fix="先更新到模組庫的版本再修改，或存成新的模組",
            )
        name = current.name if name is None else _check_name(name)
        if any(module.name == name and module.id != base.id for module in self.modules):
            raise UserLibraryError(f"模組庫已經有「{name}」", fix="改用其他名稱")
        inner = _checked(inner, base.id)
        description = current.description if description is None else description
        if (
            content_digest(inner) == content_digest(current.model)
            and _positions(inner) == _positions(current.model)
            and (name, description) == (current.name, current.description)
        ):
            return current
        module = UserModule(base.id, current.revision + 1, name, description, inner)
        return self._write(known.path, dump_module(module))

    def _write(self, path: Path, text: str) -> UserModule:
        _document().write(path, text)
        # 由檔案的內容建立，因此和之後重新讀取的相同，也不和模型共用。
        module = replace(parse_module(text, self._registry), path=path)
        self._modules[module.id] = module
        self._modules = dict(
            sorted(self._modules.items(), key=lambda item: (item[1].name, item[0]))
        )
        return module


def unused_path(folder: Path, name: str, suffix: str) -> Path:
    """由名稱決定還沒有使用的檔名；Windows 不能使用的字元換成底線。"""
    base = _FORBIDDEN.sub("_", name)[:_MAX_NAME_LENGTH]
    if _RESERVED.fullmatch(base) or base.startswith("."):
        base = f"_{base}"
    path, number = folder / f"{base}{suffix}", 2
    while path.exists():
        path, number = folder / f"{base}-{number}{suffix}", number + 1
    return path


def _revision_differs(module: UserModule, ref: LibraryRef) -> bool:
    return (module.revision, module.ref.digest) != (ref.revision, ref.digest)


def _positions(model: Model) -> dict[str, tuple[int, int] | None]:
    return {path: owner.position(node.id) for path, owner, node in _walk_owned(model)}


def _walk_owned(model: Model, prefix: str = "") -> Iterator[tuple[str, Model, Node]]:
    for node in model.nodes:
        yield prefix + node.id, model, node
        if node.inner is not None:
            yield from _walk_owned(node.inner, prefix + node.id + SEPARATOR)


def _checked(inner: Model, module_id: str | None = None) -> Model:
    """確認內容可以存入模組庫，並回傳排列好位置的複本。"""
    if not inner.nodes:
        raise UserLibraryError("子系統沒有內容", fix="先加入模組再存入模組庫")
    for _, name, node in inner.walk():
        if node.problem is not None:
            raise UserLibraryError(
                f"內容含有無法使用的模組：{node.problem.reason}",
                fix="先處理好這個模組，或刪除它，再存入模組庫",
                block=name,
            )
        if module_id is not None and node.library is not None and node.library.id == module_id:
            raise UserLibraryError(
                "模組的內容不能包含它自己", fix="刪除內層的這個模組，或存成新的模組", block=name
            )
    inner = inner.copy()
    place_missing(inner)
    return inner


# --- 模型中的使用者模組 ---


class Status(Enum):
    """模型使用的版本和模組庫的關係。"""

    CURRENT = "和模組庫的版本相同"
    OUTDATED = "模組庫有較新的版本"
    AHEAD = "模組庫的版本較舊"
    CONFLICT = "模組庫有版本編號相同但內容不同的模組"
    MISSING = "模組庫中沒有這個模組"


@dataclass(frozen=True)
class Use:
    """模型中取自模組庫的一個子系統。``path`` 與 ``name`` 含有各層的路徑。

    ``modified`` 表示放入後在模型中修改過；更新時會失去這些修改。
    """

    path: str
    name: str
    ref: LibraryRef
    status: Status
    modified: bool
    module: UserModule | None

    @property
    def replaceable(self) -> bool:
        """模組庫的內容和模型中的不同，可以用 ``update`` 換成模組庫的版本。"""
        return self.module is not None and (self.modified or self.status is not Status.CURRENT)

    @property
    def safe(self) -> bool:
        """可以直接更新：由舊版換成新版，而且沒有在模型中修改過。"""
        return self.status is Status.OUTDATED and not self.modified


def uses(model: Model, library: UserLibrary) -> tuple[Use, ...]:
    """列出模型中取自模組庫的子系統。

    不列出使用者模組內層的其他使用者模組：單獨更新它們會使外層和模組庫不同，應更新外層的模組。
    """
    found: list[Use] = []
    for path, name, node in model.walk():
        if node.library is None or node.inner is None:
            continue
        if not found or not path.startswith(found[-1].path + SEPARATOR):
            found.append(_use(path, name, node, library))
    return tuple(found)


def use_of(model: Model, path: str, library: UserLibrary) -> Use:
    """``path`` 的使用者模組，不論是否在其他使用者模組裡面。"""
    return _use(path, _full_name(model, path), _library_node(model, path), library)


def _use(path: str, name: str, node: Node, library: UserLibrary) -> Use:
    ref, module = node.library, library.get(node.library.id)
    digest = content_digest(node.inner)
    modified = digest != ref.digest
    if module is None:
        status = Status.MISSING
    elif module.revision != ref.revision:
        status = Status.OUTDATED if module.revision > ref.revision else Status.AHEAD
        if module.ref.digest == digest:  # 例如存成新版後又復原：更新不會失去任何內容
            modified = False
    elif module.ref.digest == digest:
        # 內建模組改版後，兩邊會一起升級而和當時的指紋不同，因此先直接比較內容。
        status, modified = Status.CURRENT, False
    else:
        status = Status.CURRENT if module.ref.digest == ref.digest else Status.CONFLICT
    return Use(path, name, ref, status, modified, module)


def explain(use: Use) -> str:
    """說明模型中的內容和模組庫的關係，以及可以怎麼做。"""
    if use.status is Status.MISSING:
        return (
            f"{use.status.value}，不能更新。模型保存了完整的內容，仍可模擬。"
            "修正方式：把模組檔放回模組庫後重新讀取，或把這個子系統存成新的模組"
        )
    if not use.replaceable:
        return use.status.value
    if use.safe:
        return "模組庫有較新的版本，可以更新；模型中的內容沒有修改過"
    reason = use.status.value
    if use.modified:
        reason = "內容在模型中修改過"
        if use.status is not Status.CURRENT:
            reason += f"，而且{use.status.value}"
    return f"{reason}。更新會失去模型中的內容；要保留時，先把它存成新的模組"


def notices(model: Model, library: UserLibrary) -> tuple[Notice, ...]:
    """和模組庫不同的地方。都不影響模擬，因為模型保存了完整的內容。"""
    result = []
    for use in uses(model, library):
        if use.status is Status.CURRENT and not use.modified:
            continue
        reason = use.status.value
        if use.status is Status.CURRENT:
            reason = "內容在模型中修改過，和模組庫不同"
        elif use.modified:
            reason += "，而且內容在模型中修改過"
        versions = f"模型使用第 {use.ref.revision} 版"
        if use.module is not None:
            versions += f"，模組庫是第 {use.module.revision} 版"
        severity = Severity.WARNING if use.status is Status.CONFLICT else Severity.HINT
        text = f"模組「{use.name}」：{reason}（{versions}）；模擬使用模型中保存的內容"
        result.append(Notice(severity, visible(text), (use.path,)))
    return tuple(result)


def insert(model: Model, module: UserModule, name: str | None = None) -> str:
    """把模組庫的模組放入模型並回傳識別碼；省略 ``name`` 時依模組的名稱自動命名。"""
    if name is None:
        name = unused_name(module.name, {node.name for node in model.nodes})
    return model.add_subsystem(module.model, name, module.ref)


def save_new(
    model: Model, block_id: str, library: UserLibrary, name: str, description: str = ""
) -> UserModule:
    """把模型中的子系統存成新的模組，並記下它取自這個模組。"""
    module = library.create(name, model.inner(block_id), description)
    model.set_library(block_id, module.ref)
    return module


def save_revision(
    model: Model,
    block_id: str,
    library: UserLibrary,
    *,
    name: str | None = None,
    description: str | None = None,
) -> UserModule:
    """把模型中修改過的使用者模組存成下一版。同一模型或其他模型中的複本不會跟著改變。"""
    inner, ref = model.inner(block_id), model.node(block_id).library
    if ref is None:
        raise UserLibraryError(
            "這個子系統不是取自模組庫",
            fix="先存成新的模組",
            block=model.node(block_id).name,
        )
    module = library.revise(ref, inner, name=name, description=description)
    model.set_library(block_id, module.ref)
    return module


def update(
    model: Model, path: str, library: UserLibrary, *, discard_changes: bool = False
) -> tuple[str, ...]:
    """把 ``path`` 的使用者模組換成模組庫的版本；失敗時模型不變。

    名稱、位置與外側的連線保留；無法確定要接到哪個埠的連線會刪除，並回傳這些埠的名稱。
    ``discard_changes`` 表示同意失去在模型中的修改，或換成較舊、內容不同的版本。
    """
    use = use_of(model, path, library)
    if use.module is None:
        raise UserLibraryError(
            f"{use.status.value}，不能更新",
            fix="把模組檔放回模組庫；不更新也能繼續使用模型中保存的內容",
            block=use.name,
        )
    if not use.replaceable:
        return ()
    if not use.safe and not discard_changes:
        reason = "內容在模型中修改過" if use.modified else use.status.value
        raise UserLibraryError(
            f"{reason}，更新後會失去模型中的內容",
            fix="先存成新的模組保留它，或確認不需要後再更新",
            block=use.name,
        )
    levels = Levels(model)
    *outer, block_id = path.split(SEPARATOR)
    levels.open(tuple(outer))
    level = levels.model
    old = level.node(block_id).block
    links = level.connections
    level.set_inner(block_id, use.module.model)
    new = level.node(block_id).block
    moves: dict[str, str | None] = {}
    for used, before, after in (
        ((t.port for _, t in links if t.block_id == block_id), old.input_ports, new.input_ports),
        ((s.port for s, _ in links if s.block_id == block_id), old.output_ports, new.output_ports),
    ):
        moves |= _match(used, before, after, trusted=use.safe)
    level.move_links(block_id, moves)
    level.set_library(block_id, use.module.ref)
    levels.commit()
    labels = {port.name: port.label for port in (*old.input_ports, *old.output_ports)}
    return tuple(labels.get(port, port) for port, target in moves.items() if target is None)


def _match(
    used: Iterable[str], old: Iterable[PortSpec], new: Iterable[PortSpec], *, trusted: bool
) -> Mapping[str, str | None]:
    """有連線的埠要改接到新版的哪個埠；只列出需要改變的，None 表示無法判斷。

    埠的名稱是內層模組的識別碼。直接由舊版換成新版時（``trusted``），相同的識別碼就是同一個埠，
    改了顯示名稱也一樣；在模型中修改過時，兩邊可能各自用同一個編號加入不同的埠，因此還要比對顯示名稱。
    """
    before = {port.name: port.label for port in old}
    after = {port.name: port.label for port in new}
    by_label = {label: name for name, label in after.items()}
    used = dict.fromkeys(used)
    kept = {p for p in used if p in after and (trusted or before.get(p) == after[p])}
    moves: dict[str, str | None] = {}
    for port in used:
        if port in kept:
            continue
        same = by_label.get(before.get(port))
        if same is not None and same not in kept:
            moves[port] = same  # 刪除後又以同樣的名稱加入的埠
        elif port in after:
            moves[port] = None
        # 其餘是新版沒有的埠：連線保留，由 Model.check 指出。
    return moves


def _library_node(model: Model, path: str) -> Node:
    node = model.find(path)
    if node.library is None or node.inner is None:
        raise UserLibraryError(
            "這個模組不是取自模組庫", fix="選擇取自模組庫的子系統", block=_full_name(model, path)
        )
    return node


def _full_name(model: Model, path: str) -> str:
    return next(name for found, name, _ in model.walk() if found == path)
