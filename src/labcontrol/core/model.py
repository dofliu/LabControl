"""模型圖：模組、連線與檢查。只描述模型，不執行模擬。"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Integral
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import (
    MAX_DEPTH,
    SEPARATOR,
    STRUCTURE,
    Expanded,
    Inport,
    Outport,
    Subsystem,
    expand,
    port_text,
    renamed,
    walk,
)
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.shapes import infer_shapes
from labcontrol.core.signals import Shape, SignalError, SignalKind, describe_shape
from labcontrol.core.signalunits import SignalUnit, clash, infer_units
from labcontrol.core.spec import BlockSpec, PortSpec, check_si_units
from labcontrol.core.units import Quantity, Temperature, UnitError, conversion

POSITION_LIMIT = 10_000_000  # 座標的絕對值上限，遠大於實際需要，只用來擋下錯誤的內容


class ModelError(LabControlError):
    """模型的組成有誤，例如名稱重複或接到不存在的埠。"""


class PortRef(NamedTuple):
    """模型中的一個埠。``block_id`` 不會因改名而改變。"""

    block_id: str
    port: str


class Point(NamedTuple):
    """模組在方塊圖上的位置（左上角）。單位是介面的點，向右、向下為正，可為負數。"""

    x: int
    y: int


class Connection(NamedTuple):
    source: PortRef
    target: PortRef


@dataclass(frozen=True)
class LibraryRef:
    """子系統取自使用者模組庫的哪個模組、哪一版。

    ``digest`` 是放入時內容的指紋，用來判斷之後有沒有在模型中修改過。內容仍完整存在模型中，
    因此沒有模組庫也能模擬。
    """

    id: str
    revision: int
    digest: str

    def __post_init__(self) -> None:
        if not (
            isinstance(self.id, str)
            and re.fullmatch(r"[0-9a-f]{32}", self.id)
            and type(self.revision) is int
            and self.revision >= 1
            and isinstance(self.digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", self.digest)
        ):
            raise ModelError("使用者模組的識別資料不合規定", fix="改用備份，或重新由模組庫放入")


@dataclass(frozen=True)
class Node:
    """模型中的一個模組。

    ``block`` 供查詢埠與檢查使用；模擬時須另建新的實例，以免執行狀態殘留在模型中。
    ``params`` 是使用者輸入的原值，保留單位；換算後的 SI 數值在 ``block.params``。
    由檔案載入但無法建立的模組，``problem`` 說明原因，``block`` 只是沒有埠的替代品，
    ``type_id``、``version``、``params`` 與 ``inner`` 保留檔案的內容，再次存檔不會遺失。
    ``inner`` 是子系統的內層，其他模組為 None。它不會再被修改，因此復原紀錄與複本可以共用；
    要修改時以 ``Model.inner`` 取得複本，再以 ``Model.set_inner`` 放回。
    ``library`` 只用於取自使用者模組庫的子系統。
    """

    id: str
    type_id: str
    params: Mapping[str, Any]
    block: Block
    version: int
    problem: LabControlError | None = None
    inner: Model | None = None
    library: LibraryRef | None = None

    @property
    def name(self) -> str:
        return self.block.name


class SavedBlock(NamedTuple):
    """檔案中的一個模組，還沒有確認能否建立。"""

    id: str
    type_id: str
    version: int
    name: str
    params: Mapping[str, Any]
    position: tuple[int, int] | None = None
    inner: Model | None = None
    library: LibraryRef | None = None


class _Unavailable(Block):
    """無法建立的模組的替代品；沒有埠，也不會被執行。"""

    spec = BlockSpec("labcontrol.unavailable", "無法使用的模組", "其他", "保留無法建立的模組")


class Severity(Enum):
    """錯誤會阻止模擬；警告與提示不會。"""

    ERROR = "error"
    WARNING = "warning"
    HINT = "hint"

    @property
    def label(self) -> str:
        return {"error": "錯誤", "warning": "警告", "hint": "提示"}[self.value]


@dataclass(frozen=True)
class Problem:
    """檢查發現的一個問題。``block_id`` 供介面跳到該模組；在子系統內時是路徑，例如 ``b3/b2``。"""

    severity: Severity
    block_id: str
    error: LabControlError

    def __str__(self) -> str:
        return f"[{self.severity.label}] {self.error}"


@dataclass(frozen=True)
class CheckResult:
    """``shapes`` 是推導出的各埠維度；只有 ``ok`` 時才保證完整。

    ``units`` 是指定或推導出的單位，不知道的不列出。
    兩者都以展開後的路徑識別，只含真正執行的模組，不含子系統的埠。
    """

    problems: tuple[Problem, ...]
    shapes: Mapping[PortRef, Shape]
    units: Mapping[PortRef, SignalUnit]

    @property
    def errors(self) -> tuple[Problem, ...]:
        return tuple(p for p in self.problems if p.severity is Severity.ERROR)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True, eq=False)
class ModelState:
    """某一時刻的模型內容，供復原使用。只能交還給產生它的 ``Model``。

    ``Node`` 建立後只有名稱會改變，因此引用原本的物件並另外記下名稱，不必複製。
    子系統的內層放回時會換成新的 ``Node``，因此比較它的內容，才分得出內層只是移動位置。
    """

    nodes: tuple[Node, ...]
    names: tuple[str, ...]
    links: tuple[tuple[PortRef, PortRef], ...]
    positions: Mapping[str, Point]
    last_id: int

    def same_content(self, other: ModelState) -> bool:
        """位置以外的內容是否相同，包含各層子系統。順序也算，因為會影響存檔的文字。"""
        return self._same(other, placed=False)

    def same_as(self, other: ModelState) -> bool:
        return self._same(other, placed=True)

    def _same(self, other: ModelState, *, placed: bool) -> bool:
        return (
            len(self.nodes) == len(other.nodes)
            and self.names == other.names
            and self.links == other.links
            and (not placed or self.positions == other.positions)
            and all(
                _same_node(a, b, placed=placed)
                for a, b in zip(self.nodes, other.nodes, strict=True)
            )
        )


def _same_node(a: Node, b: Node, *, placed: bool) -> bool:
    """名稱以外的內容是否相同；子系統逐層比較，其他模組只看是不是同一次建立的。"""
    if a is b:
        return True
    if a.id != b.id or a.type_id != b.type_id or a.library != b.library:
        return False
    if a.inner is None or b.inner is None:
        return a.params is b.params  # 複本共用同一份參數；修改參數時一定會換成新的
    return a.inner is b.inner or a.inner.state()._same(b.inner.state(), placed=placed)


class Model:
    """可編輯的模型圖。每個編輯動作不是全部成功，就是丟出錯誤且模型不變。"""

    def __init__(self, registry: BlockRegistry) -> None:
        self._registry = registry
        self._nodes: dict[str, Node] = {}
        self._links: dict[PortRef, PortRef] = {}  # 輸入埠 → 輸出埠，因此每個輸入只有一個來源
        self._positions: dict[str, Point] = {}  # 只含已經有位置的模組
        self._last_id = 0
        self._spent_id = 0  # 曾經使用的最大編號；復原會改回 _last_id，但不會改回它
        self._approved: set[tuple[str, str]] = set()  # 同意執行的（類型代號，程式碼）

    @classmethod
    def restore(
        cls,
        registry: BlockRegistry,
        blocks: Iterable[SavedBlock],
        connections: Iterable[tuple[tuple[str, str], tuple[str, str]]],
        last_id: int,
    ) -> Model:
        """由檔案的內容還原模型，保留識別碼。

        無法建立的模組與不相容的連線都會保留，由 ``check`` 回報，使用者才能開啟後修正。
        只有會使模型無法辨識的問題才丟出錯誤，例如識別碼或名稱重複。
        """
        model = cls(registry)
        for saved in blocks:
            number = re.fullmatch(r"b([1-9][0-9]{0,17})", saved.id)
            if number is None or saved.id in model._nodes:
                raise ModelError(
                    f"模組的識別碼「{saved.id}」重複或不合規定",
                    fix="改用沒有使用過的識別碼，格式是 b 加上正整數，並一併修改相關的連線",
                )
            if int(number[1]) > last_id:
                raise ModelError(
                    f"模組的識別碼「{saved.id}」大於最後使用的編號 {last_id}",
                    fix="把最後使用的編號改成不小於所有識別碼的數字",
                )
            name = model._check_name(saved.name)
            model._nodes[saved.id] = _restore_node(registry, saved, name)
            model.place({saved.id: saved.position})
        for source, target in connections:
            source, target = PortRef(*source), PortRef(*target)
            for ref in (source, target):
                model.node(ref.block_id)
            if target in model._links:
                raise ModelError(
                    "輸入有兩條以上的連線",
                    fix="只保留其中一條",
                    block=model.node(target.block_id).name,
                    port=target.port,
                )
            model._links[target] = source
        model._last_id = model._spent_id = last_id
        return model

    # --- 查詢 ---

    @property
    def registry(self) -> BlockRegistry:
        return self._registry

    @property
    def last_id(self) -> int:
        """最後使用過的識別碼編號，包含已刪除的模組，不包含已復原的加入。"""
        return self._last_id

    @property
    def spent_id(self) -> int:
        """曾經使用過的最大編號，包含已復原的加入；新的模組由下一號開始。"""
        return self._spent_id

    def reserve_ids(self, number: int) -> None:
        """不再使用 ``number`` 以前的編號。

        由復原紀錄取回的內層不知道後來用過哪些編號；重複使用會使面板的綁定改指新的模組。
        """
        self._spent_id = max(self._spent_id, number)

    @property
    def nodes(self) -> tuple[Node, ...]:
        """依加入順序列出。"""
        return tuple(self._nodes.values())

    @property
    def connections(self) -> tuple[Connection, ...]:
        """依連接順序列出。"""
        return tuple(Connection(source, target) for target, source in self._links.items())

    def node(self, block_id: str) -> Node:
        try:
            return self._nodes[block_id]
        except KeyError:
            raise ModelError(
                f"模型中沒有識別碼為「{block_id}」的模組", fix="確認模組沒有被刪除"
            ) from None

    def find(self, path: str) -> Node:
        """以路徑尋找任何一層的模組，例如 ``b3/b2``。只供查詢；編輯只能用於自己這一層。"""
        block_id, _, rest = path.partition(SEPARATOR)
        node = self.node(block_id)
        if not rest:
            return node
        if node.inner is None:
            raise ModelError(f"模型中沒有識別碼為「{path}」的模組", fix="確認模組沒有被刪除")
        return node.inner.find(rest)

    def walk(self) -> Iterator[tuple[str, str, Node]]:
        """包含子系統內的全部模組：（路徑，含路徑的名稱，模組）。"""
        return walk(self)

    @property
    def depth(self) -> int:
        """子系統的層數；沒有子系統時為 0。"""
        return max((1 + n.inner.depth for n in self.nodes if n.inner is not None), default=0)

    def port_text(self, ref: tuple[str, str]) -> str:
        """訊息中的埠名稱；子系統的埠使用內層模組的名稱。"""
        block_id, port = ref
        return port_text(self.node(block_id).block, port)

    def position(self, block_id: str) -> Point | None:
        """方塊圖上的位置；還沒有位置時為 None，例如以 Python 建立的模型。"""
        return self._positions.get(self.node(block_id).id)

    # --- 編輯 ---

    def add(
        self, type_id: str, name: str | None = None, params: Mapping[str, Any] | None = None
    ) -> str:
        """加入模組並回傳識別碼。省略 ``name`` 時依顯示名稱自動命名。"""
        cls = block_type(self._registry, type_id)
        inner = Model(self._registry) if cls is Subsystem else None
        return self._add(cls, name, params or {}, inner)

    def add_subsystem(
        self, inner: Model, name: str | None = None, library: LibraryRef | None = None
    ) -> str:
        """加入內層與 ``inner`` 相同的子系統；之後修改 ``inner`` 不影響它。"""
        return self._add(Subsystem, name, {}, self._check_inner(inner), library)

    def _add(
        self,
        cls: type[Block],
        name: str | None,
        params: Mapping[str, Any],
        inner: Model | None,
        library: LibraryRef | None = None,
    ) -> str:
        name = self._free_name(cls.spec.label) if name is None else self._check_name(name)
        block_id = f"b{self._spent_id + 1}"
        try:
            node = _build(block_id, cls, name, params, inner, library)
        except LabControlError:
            raise
        except Exception as found:
            raise _crashed(found, name) from found
        self._nodes[block_id] = node
        # 刪除或復原後也不重複使用識別碼，面板的綁定才不會悄悄改指新的模組。
        self._spent_id += 1
        self._last_id = self._spent_id
        return block_id

    def copy(self) -> Model:
        """內容相同、可以分別編輯的模型，包含識別碼。對程式碼的同意不會帶過去。"""
        result = Model(self._registry)
        result._nodes = {node.id: renamed(node, node.id, node.name) for node in self.nodes}
        result._links = dict(self._links)
        result._positions = dict(self._positions)
        result._last_id, result._spent_id = self._last_id, self._spent_id
        return result

    def inner(self, block_id: str) -> Model:
        """子系統內層的複本。修改後以 ``set_inner`` 放回才會生效。"""
        return self._subsystem(block_id).copy()

    def set_inner(self, block_id: str, inner: Model) -> None:
        """換掉子系統的內層。

        內層的輸入或輸出模組被刪除時，外側的連線會保留並由 ``check`` 回報，和修改參數的規則相同。
        """
        self._subsystem(block_id)
        node = self.node(block_id)
        self._nodes[block_id] = _build(
            block_id, Subsystem, node.name, node.params, self._check_inner(inner), node.library
        )

    def set_library(self, block_id: str, library: LibraryRef | None) -> None:
        """記下子系統取自哪個使用者模組；None 表示不再和模組庫有關。內容不變。"""
        self._subsystem(block_id)
        self._nodes[block_id] = replace(self.node(block_id), library=library)

    def move_links(self, block_id: str, ports: Mapping[str, str | None]) -> None:
        """把模組外側的連線改接到其他的埠；None 表示刪除連線。沒有列出的埠不變。

        不檢查新的埠是否存在或相符，由 ``check`` 回報，和修改參數的規則相同。
        """
        self.node(block_id)

        def moved(ref: PortRef) -> PortRef | None:
            if ref.block_id != block_id:
                return ref
            port = ports.get(ref.port, ref.port)
            return None if port is None else PortRef(block_id, port)

        links: dict[PortRef, PortRef] = {}
        count = 0
        for target, source in self._links.items():
            target, source = moved(target), moved(source)
            if target is not None and source is not None:
                links[target] = source
                count += 1
        if len(links) != count:
            raise ModelError("改接後有輸入接到兩條以上的連線", fix="讓每個埠改接到不同的埠")
        self._links = links

    def _subsystem(self, block_id: str) -> Model:
        node = self.node(block_id)
        if node.problem is not None:
            raise node.problem
        if node.inner is None:
            raise ModelError("這個模組不是子系統", fix="選擇子系統", block=node.name)
        return node.inner

    def _check_inner(self, inner: Model) -> Model:
        if inner._registry is not self._registry:
            raise ModelError("內層使用不同的模組庫", fix="以相同的模組庫建立內層的模型")
        check_depth(inner.depth + 1)
        return inner.copy()

    def insert(self, other: Model) -> dict[str, str]:
        """加入 ``other`` 的全部模組、連線與位置，回傳原本的識別碼 → 新的識別碼。

        ``other`` 不變，兩者也不共用模組。名稱已經使用時改用其他編號。無法使用的模組與失效的連線
        和開啟檔案時一樣保留，由 ``check`` 回報。對 ``other`` 的程式碼的同意不會帶過來。
        """
        ids: dict[str, str] = {}
        nodes: dict[str, Node] = {}
        used = {node.name for node in self.nodes}
        for number, node in enumerate(other.nodes, self._spent_id + 1):
            name = unused_name(node.name, used)
            used.add(name)
            ids[node.id] = block_id = f"b{number}"
            saved = SavedBlock(
                block_id,
                node.type_id,
                node.version,
                name,
                node.params,
                inner=node.inner,
                library=node.library,
            )
            nodes[block_id] = _restore_node(self._registry, saved, name)
        if not nodes:
            return ids
        self._nodes |= nodes
        for source, target in other.connections:
            self._links[PortRef(ids[target.block_id], target.port)] = PortRef(
                ids[source.block_id], source.port
            )
        self._positions |= {ids[i]: point for i, point in other._positions.items()}
        self._spent_id += len(nodes)
        self._last_id = self._spent_id
        return ids

    def remove(self, block_id: str) -> None:
        """刪除模組與它的所有連線。"""
        self.node(block_id)
        self._links = {
            target: source
            for target, source in self._links.items()
            if block_id not in (target.block_id, source.block_id)
        }
        self._positions.pop(block_id, None)
        del self._nodes[block_id]

    def place(self, positions: Mapping[str, tuple[int, int] | None]) -> None:
        """一次設定數個模組的位置，None 表示清除。位置不影響檢查與模擬。"""
        checked = {self.node(i).id: self._check_position(i, p) for i, p in positions.items()}
        for block_id, point in checked.items():
            if point is None:
                self._positions.pop(block_id, None)
            else:
                self._positions[block_id] = point

    def rename(self, block_id: str, name: str) -> None:
        node = self.node(block_id)
        _set_name(node, self._check_name(name, block_id))

    def set_params(self, block_id: str, changes: Mapping[str, Any]) -> None:
        """修改部分參數。

        埠因此消失時，原有連線會保留並由 ``check`` 回報；參數改回來就能復原，不會悄悄遺失連線。
        因參數不合規格而無法使用的模組，改正參數後就能恢復。
        """
        node = self.node(block_id)
        cls = self.block_class(block_id)
        self._nodes[block_id] = _build(
            block_id, cls, node.name, {**node.params, **changes}, node.inner, node.library
        )

    def block_class(self, block_id: str) -> type[Block]:
        """模組的類別，供產生參數的表單。沒有這種模組或版本不同，不能修改參數時丟出原因。"""
        node = self.node(block_id)
        if node.problem is None:
            return type(node.block)
        try:
            cls = block_type(self._registry, node.type_id)
        except LabControlError:
            raise node.problem from None
        if cls.spec.version != node.version:
            raise node.problem
        return cls

    def configure(self, block_id: str, name: str, params: Mapping[str, Any]) -> bool:
        """一次設定名稱與全部的參數，沒有列出的參數使用預設值；沒有改變時回傳 False。

        內容相同時不建立新的模組，介面才不會把按下「套用」當成一次修改。
        """
        node = self.node(block_id)
        name = self._check_name(name, block_id)
        if same_value(dict(node.params), dict(params)):
            if name == node.name:
                return False
            _set_name(node, name)
            return True
        cls = self.block_class(block_id)
        try:
            self._nodes[block_id] = _build(block_id, cls, name, params, node.inner, node.library)
        except LabControlError:
            raise
        except Exception as found:
            raise _crashed(found, name) from found
        return True

    def connect(self, source: tuple[str, str], target: tuple[str, str]) -> None:
        """由輸出埠接到輸入埠。跟隨輸入的維度要看整個模型，由 ``check`` 檢查。"""
        error = self.connect_error(source, target)
        if error is not None:
            raise error
        self._links[PortRef(*target)] = PortRef(*source)

    def connect_error(
        self, source: tuple[str, str], target: tuple[str, str]
    ) -> LabControlError | None:
        """``connect`` 會丟出的錯誤；可以連接時為 None。不修改模型，供介面在放開滑鼠前檢查。"""
        try:
            return self._connect_error(PortRef(*source), PortRef(*target))
        except LabControlError as error:  # 模組或埠不存在
            return error

    def _connect_error(self, source: PortRef, target: PortRef) -> LabControlError | None:
        output = self._find_port(source, output=True)
        input_ = self._find_port(target, output=False)
        existing = self._links.get(target)
        if existing is not None:
            return ModelError(
                f"輸入已經接到{_describe(self._nodes, existing)}",
                fix="先刪除原有的連線；要合成多個訊號時，使用加減或合併模組",
                block=self.node(target.block_id).name,
                port=target.port,
                port_label=self.port_text(target),
            )
        return _mismatch(self._nodes, source, output, output.shape, target, input_)

    def disconnect(self, target: tuple[str, str]) -> None:
        """刪除接到這個輸入埠的連線。"""
        target = PortRef(*target)
        node = self.node(target.block_id)
        if target not in self._links:
            raise ModelError(
                "輸入沒有連線",
                fix="選擇已連接的輸入埠",
                block=node.name,
                port=target.port,
                port_label=self.port_text(target),
            )
        del self._links[target]

    # --- 復原 ---

    def state(self) -> ModelState:
        """目前的內容；之後的編輯不會改變它。同意執行的程式碼不是模型的內容，不包含在內。"""
        return ModelState(
            self.nodes,
            tuple(node.name for node in self.nodes),
            tuple(self._links.items()),
            MappingProxyType(dict(self._positions)),
            self._last_id,
        )

    def reset(self, state: ModelState) -> None:
        """回到 ``state`` 的內容，包含識別碼與順序，因此存檔的文字也相同。"""
        for node, name in zip(state.nodes, state.names, strict=True):
            _set_name(node, name)
        self._nodes = {node.id: node for node in state.nodes}
        self._links = dict(state.links)
        self._positions = dict(state.positions)
        self._last_id = state.last_id

    # --- 自訂程式碼 ---

    @property
    def pending_code(self) -> Mapping[str, str]:
        """還沒有同意執行的自訂程式碼：路徑 → 程式碼全文，包含子系統內的模組。"""
        return MappingProxyType(
            {
                path: code
                for path, _, node in self.walk()
                if (code := node.block.custom_code()) is not None
                and (node.type_id, code) not in self._approved
            }
        )

    def approve_code(self, codes: Mapping[str, str]) -> None:
        """同意執行自訂程式碼。``codes`` 是使用者看過的內容，格式與 ``pending_code`` 相同。

        程式碼沒有隔離保護，同意前必須讓使用者看過全文。同意的是程式碼的內容：修改後須重新同意，
        改名或調整其他參數則不用。紀錄只在這個 ``Model`` 中，不寫入檔案，否則檔案可以自稱已獲同意。
        """
        approved = set()
        for block_id, code in codes.items():
            node = self.find(block_id)
            if node.block.custom_code() != code:
                raise ModelError(
                    "程式碼與同意的內容不同",
                    fix="重新檢視目前的程式碼後再同意",
                    block=node.name,
                )
            approved.add((node.type_id, code))
        self._approved |= approved

    # --- 檢查 ---

    def check(self) -> CheckResult:
        """檢查整個模型，一次列出所有問題。結果依模組加入順序與埠順序排列。"""
        problems: list[Problem] = []

        def report(
            block_id: str, error: LabControlError, severity: Severity = Severity.ERROR
        ) -> None:
            problems.append(Problem(severity, block_id, error))

        tree = expand(self)
        nodes = tree.nodes
        blocks = {path: node.block for path, node in tree.leaves.items()}
        inferred = infer_shapes(blocks, tree.links, report)
        shapes = {PortRef(*ref): shape for ref, shape in inferred.items()}
        # 推導得到的不符只是警告：先前可以執行的模型檔仍然可以執行。
        found = infer_units(
            blocks,
            {path: node.params for path, node in tree.leaves.items()},
            tree.links,
            lambda path, error: report(path, error, Severity.WARNING),
        )
        units = {PortRef(*ref): unit for ref, unit in found.items()}
        for path, node in nodes.items():
            if node.problem is not None:
                report(path, node.problem)
            if isinstance(node.block, (Inport, Outport)) and SEPARATOR not in path:
                report(path, misplaced_port(node.block.spec.label, node.name))
        for path in self.pending_code:
            error = ModelError(
                "含有自訂程式碼，尚未同意執行",
                fix="先檢視程式碼，確認來源可信後再同意；它沒有隔離保護，擁有與本軟體相同的權限",
                block=nodes[path].name,
            )
            report(path, error)
        for ref in tree.cycles:
            error = ModelError(
                "連線在子系統的輸入與輸出之間繞成一圈，沒有任何模組產生訊號",
                fix="刪除其中一條連線，或在迴路中接上產生訊號的模組",
                block=nodes[ref.block_id].name,
                port=ref.port,
                port_label=port_text(nodes[ref.block_id].block, ref.port),
            )
            report(ref.block_id, error)
        _check_missing(nodes, tree.wires, report)
        _check_links(tree, shapes, units, report)
        order = {
            (path, port.name): (i, j)
            for i, (path, node) in enumerate(nodes.items())
            for j, port in enumerate((*node.block.input_ports, *node.block.output_ports))
        }
        index = {path: i for i, path in enumerate(nodes)}
        # 不屬於任何現有埠的問題排在該模組最前面。
        problems.sort(key=lambda p: order.get((p.block_id, p.error.port), (index[p.block_id], -1)))
        return CheckResult(tuple(problems), MappingProxyType(shapes), MappingProxyType(units))

    # --- 內部 ---

    def _find_port(self, ref: PortRef, output: bool) -> PortSpec:
        node = self.node(ref.block_id)
        if node.problem is not None:
            raise node.problem
        ports = _ports(node, output)
        if ref.port in ports:
            return ports[ref.port]
        want, other = ("輸出", "輸入") if output else ("輸入", "輸出")
        if ref.port in _ports(node, not output):
            reason = f"這是{other}埠，不是{want}埠"
        else:
            reason = f"沒有這個{want}埠"
        raise ModelError(
            reason,
            fix=f"連線要由輸出埠接到輸入埠；這個模組的{want}埠："
            f"{'、'.join(port_text(node.block, p) for p in ports) or '（無）'}",
            block=node.name,
            port=ref.port,
            port_label=self.port_text(ref),
        )

    def _check_position(self, block_id: str, position: tuple[int, int] | None) -> Point | None:
        if position is None:
            return None
        values = tuple(position)
        if len(values) != 2 or not all(
            isinstance(x, Integral) and not isinstance(x, bool) and abs(x) <= POSITION_LIMIT
            for x in values
        ):
            raise ModelError(
                f"模組的位置「{values}」不合規定",
                fix=f"使用兩個整數（水平、垂直），絕對值不超過 {POSITION_LIMIT}",
                block=self.node(block_id).name,
            )
        return Point(int(values[0]), int(values[1]))

    def _free_name(self, label: str) -> str:
        return unused_name(label, {node.name for node in self.nodes})

    def _check_name(self, name: str, block_id: str | None = None) -> str:
        """錯誤訊息以名稱指出模組，因此同一模型中不可重複。``block_id`` 是改名的模組本身。"""
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            raise ModelError(f"模組名稱「{name}」不合規定", fix="填入一行文字，不可空白")
        name = name.strip()
        if any(node.name == name and node.id != block_id for node in self.nodes):
            raise ModelError(f"模組名稱「{name}」已經使用", fix="改用不同的名稱")
        return name


def misplaced_port(label: str, name: str | None = None) -> ModelError:
    return ModelError(
        f"「{label}」只能放在子系統內",
        fix="移到子系統內；最外層改接訊號源或輸出模組",
        block=name,
    )


def check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise ModelError(f"子系統超過 {MAX_DEPTH} 層", fix="減少層數，把部分子系統改放在同一層")


def has_block_type(registry: BlockRegistry, type_id: str) -> bool:
    return type_id in STRUCTURE or type_id in registry


def block_type(registry: BlockRegistry, type_id: str) -> type[Block]:
    """子系統的三種模組是模型的結構，不在模組庫中。"""
    return STRUCTURE.get(type_id) or registry.get(type_id)


# --- 檢查 ---


def _describe(nodes: Mapping[str, Node], ref: PortRef) -> str:
    node = nodes[ref.block_id]
    return f"模組「{node.name}」的埠「{port_text(node.block, ref.port)}」"


def _ports(node: Node, output: bool) -> dict[str, PortSpec]:
    return {p.name: p for p in (node.block.output_ports if output else node.block.input_ports)}


def _check_missing(
    nodes: Mapping[str, Node], links: Mapping[PortRef, PortRef], report: Callable[..., None]
) -> None:
    used = set(links.values())
    for path, node in nodes.items():
        for port in node.block.input_ports:
            if port.required and PortRef(path, port.name) not in links:
                error = ModelError(
                    "輸入沒有連接",
                    fix="接上一個訊號",
                    block=node.name,
                    port=port.name,
                    port_label=port_text(node.block, port.name),
                )
                report(path, error)
        idle = [p for p in node.block.output_ports if PortRef(path, p.name) not in used]
        if not (node.block.outputs_are_readings and len(idle) < len(node.block.output_ports)):
            for port in idle:
                error = ModelError(
                    "輸出沒有使用",
                    fix="接到其他模組；不需要這個訊號時可以忽略",
                    block=node.name,
                    port=port.name,
                    port_label=port_text(node.block, port.name),
                )
                report(path, error, Severity.WARNING)


def _check_links(
    tree: Expanded,
    shapes: Mapping[PortRef, Shape],
    units: Mapping[PortRef, SignalUnit],
    report: Callable[..., None],
) -> None:
    """先檢查每一層畫出的連線，再檢查經過子系統的埠之後，兩端真正的模組是否相符。"""
    nodes = tree.nodes
    for target, source in tree.wires.items():
        output = _ports(nodes[source.block_id], output=True).get(source.port)
        input_ = _ports(nodes[target.block_id], output=False).get(target.port)
        for ref, port in ((source, output), (target, input_)):
            # 無法使用的模組已經回報原因，不再逐一列出它的連線。
            if port is None and nodes[ref.block_id].problem is None:
                node = nodes[ref.block_id]
                error = ModelError(
                    "連線使用的埠已經不存在，可能是修改了參數或子系統的內容，或模組的版本不同",
                    fix="把內容改回來，或刪除"
                    f"{_describe(nodes, source)}到{_describe(nodes, target)}的連線",
                    block=node.name,
                    port=ref.port,
                )
                report(ref.block_id, error)
        if output is None or input_ is None:
            continue
        # 子系統的埠沒有維度與單位，這裡只會比對型別。
        mismatch = _mismatch(nodes, source, output, shapes.get(source), target, input_)
        if mismatch is not None:
            report(target.block_id, mismatch)
        elif target.block_id not in tree.leaves:
            continue
        elif source.block_id in tree.leaves:
            _check_unit(nodes, source, output, target, input_, units, report)
        elif (origin := tree.links.get(target)) is not None:
            output = _ports(nodes[origin.block_id], output=True).get(origin.port)
            if output is None or input_.kind not in (None, output.kind):
                continue  # 中途的連線已經回報
            mismatch = _mismatch(nodes, origin, output, shapes.get(origin), target, input_)
            if mismatch is not None:
                report(target.block_id, mismatch)
            else:
                _check_unit(nodes, origin, output, target, input_, units, report)


def _check_unit(
    nodes: Mapping[str, Node],
    source: PortRef,
    output: PortSpec,
    target: PortRef,
    input_: PortSpec,
    units: Mapping[PortRef, SignalUnit],
    report: Callable[..., None],
) -> None:
    """兩端不是都由規格指定單位時，以推導得到的單位檢查；不能檢查時提示。"""
    if input_.kind is not SignalKind.NUMBER or (output.unit and input_.unit):
        return  # 兩端都指定時已由 _mismatch 檢查
    node, where = nodes[target.block_id], _describe(nodes, source)
    known = units.get(source)
    if input_.unit is not None and known is not None:
        wanted = SignalUnit(input_.unit, input_.temperature)
        if clash(known, wanted):
            error = SignalError(
                f"{where}的單位推導為{known}，但這裡需要{wanted}",
                fix="由來源往前檢查參數的單位；單位都正確時，檢查接線",
                block=node.name,
                port=target.port,
            )
            report(target.block_id, error, Severity.WARNING)
        return
    if input_.unit is not None:
        reason = f"輸入的單位是「{input_.unit}」，但來源沒有指定單位，無法檢查是否相符"
    elif output.unit is not None and type(node.block).infer_units is Block.infer_units:
        reason = f"來源的單位是「{output.unit}」，但輸入沒有指定單位，無法檢查是否相符"
    else:
        return
    hint = SignalError(
        reason,
        fix=f"自行確認{where}與這個輸入的單位一致",
        block=node.name,
        port=target.port,
    )
    report(target.block_id, hint, Severity.HINT)


def _mismatch(
    nodes: Mapping[str, Node],
    source: PortRef,
    output: PortSpec,
    shape: Shape | None,
    target: PortRef,
    input_: PortSpec,
) -> SignalError | None:
    """兩個埠不能相接時回傳錯誤。``shape`` 是輸出的實際維度，還不知道時為 None。"""
    found = _kind_or_unit_mismatch(output, input_)
    if found is None and None not in (shape, input_.shape) and shape != input_.shape:
        assert shape is not None and input_.shape is not None
        found = (
            f"需要{describe_shape(input_.shape)}，但來源是{describe_shape(shape)}",
            "讓兩端的維度相同，或用合併、分解模組調整",
        )
    if found is None:
        return None
    node = nodes[target.block_id]
    return SignalError(
        f"不能接{_describe(nodes, source)}：{found[0]}",
        fix=found[1],
        block=node.name,
        port=target.port,
        port_label=port_text(node.block, target.port),
    )


def unused_name(name: str, used: Collection[str]) -> str:
    """沒有使用過的名稱：需要時加上編號，已有編號時由下一號開始。"""
    if name not in used:
        return name
    found = re.fullmatch(r"(.*\S) ([1-9][0-9]{0,8})", name)
    label, number = (found[1], int(found[2])) if found else (name, 1)
    while name in used:
        number += 1
        name = f"{label} {number}"
    return name


def same_value(a: Any, b: Any) -> bool:
    """兩個參數原值是否相同；1 與 1.0 相同，單位的寫法不同則不同。"""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[key], b[key]) for key in a)
    if isinstance(a, Quantity) and isinstance(b, Quantity):
        return a.unit == b.unit and same_value(a.value, b.value)
    a, b = (x.tolist() if isinstance(x, np.ndarray | np.generic) else x for x in (a, b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(same_value, a, b))
    return isinstance(a, bool) == isinstance(b, bool) and bool(a == b)


def _set_name(node: Node, name: str) -> None:
    node.block.name = name
    if node.problem is not None:
        node.problem.block = name


def _build(
    block_id: str,
    cls: type[Block],
    name: str,
    params: Mapping[str, Any],
    inner: Model | None = None,
    library: LibraryRef | None = None,
) -> Node:
    params = MappingProxyType(deepcopy(dict(params)))
    block = Subsystem(name, params, inner) if cls is Subsystem else cls(name, params)
    # 固定的埠在註冊時檢查過；由參數決定的埠到這裡才知道。
    if (block.input_ports, block.output_ports) != (cls.spec.inputs, cls.spec.outputs):
        check_si_units((*block.input_ports, *block.output_ports), name)
    return Node(
        block_id, cls.spec.type_id, params, block, cls.spec.version, inner=inner, library=library
    )


def _crashed(found: Exception, name: str) -> ModelError:
    """外掛的程式有誤，建立模組時丟出預期之外的例外。"""
    return ModelError(
        f"建立模組時發生例外（{type(found).__name__}：{found}）",
        fix="更新提供這個模組的外掛；仍無法解決時，把這段訊息提供給外掛作者",
        block=name,
    )


def _restore_node(registry: BlockRegistry, saved: SavedBlock, name: str) -> Node:
    try:
        cls = block_type(registry, saved.type_id)
        params, version = saved.params, cls.spec.version
        if saved.version > version:
            raise ModelError(
                f"檔案使用第 {saved.version} 版的模組「{saved.type_id}」，目前安裝的是第 {version} 版",
                fix="更新 LabControl 或提供這個模組的外掛",
            )
        if saved.version < version:
            params = cls.upgrade_params(params, saved.version)
        return _build(saved.id, cls, name, params, saved.inner, saved.library)
    except Exception as found:
        if isinstance(found, LabControlError):
            error = found
        else:  # 外掛的程式有誤時，仍要能開啟檔案
            error = _crashed(found, name)
            error.__cause__ = found
        error.block = name
        params = MappingProxyType(deepcopy(dict(saved.params)))
        return Node(
            saved.id,
            saved.type_id,
            params,
            _Unavailable(name),
            saved.version,
            error,
            saved.inner,
            saved.library,
        )


def _kind_or_unit_mismatch(output: PortSpec, input_: PortSpec) -> tuple[str, str] | None:
    """型別、列舉或單位不符時，回傳原因與修正方式。"""
    if input_.kind is None:
        return None
    assert output.kind is not None  # 輸出埠一定有型別
    if output.kind is not input_.kind:
        return (
            f"需要{input_.kind.label}，但來源是{output.kind.label}",
            input_.kind.fix,
        )
    if output.enum != input_.enum:
        assert output.enum is not None and input_.enum is not None
        if output.enum.name == input_.enum.name:
            return f"兩端的列舉「{input_.enum.name}」成員不同", "讓兩端使用相同的列舉成員"
        return (
            f"需要列舉「{input_.enum.name}」，但來源是列舉「{output.enum.name}」",
            f"改接列舉「{input_.enum.name}」的訊號",
        )
    if output.unit is None or input_.unit is None:
        return None
    if None not in (output.temperature, input_.temperature) and (
        output.temperature is not input_.temperature
    ):
        names = {Temperature.ABSOLUTE: "溫度", Temperature.DIFFERENCE: "溫差"}
        return (
            f"需要{names[input_.temperature]}，但來源是{names[output.temperature]}",
            f"改接{names[input_.temperature]}訊號；兩個溫度相減才是溫差",
        )
    try:
        conversion(output.unit, input_.unit, input_.temperature)
    except UnitError as error:
        return error.reason, f"改接單位是「{input_.unit}」的訊號，或檢查模組的選擇"
    return None
