"""子系統：內層是另一個模型的模組，以及內外相接的埠。

這三種模組屬於模型的結構，不是可以執行的運算，因此不在模組庫中註冊；編譯前由 ``expand`` 換成
內層的模組與連線。內層的模組以路徑識別，例如 ``b3/b2`` 是子系統 ``b3`` 裡的 ``b2``。
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec

if TYPE_CHECKING:
    from labcontrol.core.model import Model, Node, PortRef

MAX_DEPTH = 20  # 子系統最多幾層，遠大於實際需要；避免損壞的檔案耗盡堆疊
SEPARATOR = "/"  # 識別碼的路徑
NAME_SEPARATOR = " › "  # 顯示的路徑，例如「控制器 › 增益」

_CATEGORY = "子系統"
_PARAMS = (
    ParamSpec(
        "kind",
        "訊號型別",
        "number",
        ParamKind.CHOICE,
        choices={k.value: k.label for k in (SignalKind.NUMBER, SignalKind.BOOLEAN)},
        description="內外兩側都使用這個型別；單位與維度不限，展開後以兩端的模組檢查",
    ),
    ParamSpec(
        "order",
        "順序",
        1,
        ParamKind.INTEGER,
        minimum=1,
        description="在子系統外側由上往下的順序；相同時依加入的先後",
    ),
)


class Inport(Block):
    """子系統外側的一個輸入，在內層是訊號的來源。"""

    spec = BlockSpec(
        "labcontrol.subsystem.input",
        "子系統輸入",
        _CATEGORY,
        "把子系統外側的輸入訊號帶進內層",
        outputs=(PortSpec("y", "輸出", SignalKind.NUMBER, shape=None),),
        params=_PARAMS,
    )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("y", "輸出", SignalKind(self.params["kind"]), shape=None),)


class Outport(Block):
    """子系統外側的一個輸出，在內層接收訊號。"""

    spec = BlockSpec(
        "labcontrol.subsystem.output",
        "子系統輸出",
        _CATEGORY,
        "把內層的訊號送到子系統外側",
        inputs=(PortSpec("u", "輸入", SignalKind.NUMBER, shape=None),),
        params=_PARAMS,
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", SignalKind(self.params["kind"]), shape=None),)


class Subsystem(Block):
    """內層的模型決定埠：埠的名稱是內層輸入、輸出模組的識別碼，因此在內層改名不影響外側的連線。"""

    spec = BlockSpec(
        "labcontrol.subsystem.system", "子系統", _CATEGORY, "把一組模組收成一個，可以多層"
    )

    def __init__(
        self, name: str, params: Mapping[str, Any] | None = None, inner: Model | None = None
    ) -> None:
        self._inner = inner
        super().__init__(name, params)

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return self._ports(Inport)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return self._ports(Outport)

    def _ports(self, cls: type[Block]) -> tuple[PortSpec, ...]:
        nodes = () if self._inner is None else self._inner.nodes
        found = [node for node in nodes if isinstance(node.block, cls)]
        found.sort(key=lambda node: node.block.params["order"])  # 穩定排序，相同時維持加入的先後
        return tuple(
            PortSpec(n.id, n.name, SignalKind(n.block.params["kind"]), shape=None) for n in found
        )


STRUCTURE: Mapping[str, type[Block]] = MappingProxyType(
    {cls.spec.type_id: cls for cls in (Subsystem, Inport, Outport)}
)


def is_structure(block: Block) -> bool:
    """不執行、展開後就消失的模組。"""
    return isinstance(block, (Subsystem, Inport, Outport))


def port_text(block: Block, port: str) -> str:
    """訊息中的埠名稱。子系統的埠名稱是識別碼，改用內層模組的名稱才看得懂。"""
    if isinstance(block, Subsystem):
        for spec in (*block.input_ports, *block.output_ports):
            if spec.name == port:
                return spec.label
    return port


@dataclass(frozen=True)
class Expanded:
    """展開後的模型。識別碼都是路徑，模組的名稱也含有路徑。

    ``nodes`` 與 ``wires`` 是每一層原本的模組與連線，供檢查各層的接線；``leaves`` 與 ``links``
    只有真正執行的模組，``links`` 直接由來源接到目的，不再經過子系統的埠。
    ``cycles`` 是只在子系統的埠之間繞圈、沒有經過任何模組的連線（各列出其中一個輸入）。
    """

    nodes: Mapping[str, Node]
    wires: Mapping[PortRef, PortRef]
    leaves: Mapping[str, Node]
    links: Mapping[PortRef, PortRef]
    cycles: tuple[PortRef, ...] = ()


def walk(model: Model) -> Iterator[tuple[str, str, Node]]:
    """每一層的模組：（路徑，含路徑的名稱，模組）。子系統之後接著列出它的內層。

    名稱不重複：模組名稱本身剛好含有路徑符號而重複時，加上編號。
    """
    from labcontrol.core.model import unused_name

    used = {node.name for node in model.nodes}

    def visit(model: Model, ids: str, names: str) -> Iterator[tuple[str, str, Node]]:
        for node in model.nodes:
            name = node.name
            if ids:
                name = unused_name(names + name, used)
                used.add(name)
            yield ids + node.id, name, node
            if isinstance(node.block, Subsystem) and node.inner is not None:
                yield from visit(node.inner, ids + node.id + SEPARATOR, name + NAME_SEPARATOR)

    return visit(model, "", "")


def expand(model: Model) -> Expanded:
    """展開全部的子系統；``model`` 不變。有問題的部分也保留，由 ``Model.check`` 回報。"""
    from labcontrol.core.model import PortRef

    if not any(is_structure(node.block) for node in model.nodes):
        nodes = {node.id: node for node in model.nodes}
        wires = {link.target: link.source for link in model.connections}
        return Expanded(nodes, wires, nodes, wires)

    nodes = {}
    wires = {link.target: link.source for link in model.connections}
    for path, name, node in walk(model):
        nodes[path] = renamed(node, path, name)
        if isinstance(node.block, Subsystem) and node.inner is not None:
            for source, target in node.inner.connections:
                wires[PortRef(f"{path}{SEPARATOR}{target.block_id}", target.port)] = PortRef(
                    f"{path}{SEPARATOR}{source.block_id}", source.port
                )

    leaves = {path: node for path, node in nodes.items() if not is_structure(node.block)}
    links: dict[PortRef, PortRef] = {}
    cycles: dict[frozenset[PortRef], PortRef] = {}

    def follow(target: PortRef) -> PortRef | None:
        """沿著子系統的埠往上游，找到真正產生訊號的輸出；中途沒有接上時為 None。"""
        passed: list[PortRef] = []
        while (source := wires.get(target)) is not None:
            if target in passed:
                cycle = passed[passed.index(target) :]
                cycles.setdefault(frozenset(cycle), cycle[0])
                return None
            passed.append(target)
            target = _behind(nodes, source)
            if target is None:
                return source
        return None

    for target in wires:
        source = follow(target)
        if source is not None and target.block_id in leaves:
            links[target] = source
    return Expanded(nodes, wires, leaves, links, tuple(cycles.values()))


def _behind(nodes: Mapping[str, Node], source: PortRef) -> PortRef | None:
    """子系統的輸出，或內層的子系統輸入，它的訊號由哪一個輸入得到；真正產生訊號的輸出為 None。"""
    from labcontrol.core.model import PortRef

    block = nodes[source.block_id].block
    if isinstance(block, Subsystem):
        return PortRef(f"{source.block_id}{SEPARATOR}{source.port}", "u")
    if isinstance(block, Inport):
        parent, _, port = source.block_id.rpartition(SEPARATOR)
        return PortRef(parent, port)
    return None


def origin(tree: Expanded, source: PortRef) -> PortRef | None:
    """任何一層的輸出埠 ``source``，真正產生它的訊號的輸出；模組不存在或中途沒有接上時為 None。"""
    passed: set[PortRef] = set()
    while source is not None and source not in passed and source.block_id in tree.nodes:
        target = _behind(tree.nodes, source)
        if target is None:
            return source
        passed.add(source)
        source = tree.wires.get(target)
    return None


def trace(
    tree: Expanded, target: PortRef, stop: Collection[PortRef] = frozenset()
) -> PortRef | None:
    """輸入埠 ``target`` 的訊號來源。先經過 ``stop`` 中的子系統輸入時，回傳該輸入；沒有接上時為 None。"""
    passed: set[PortRef] = set()
    while target not in passed and (source := tree.wires.get(target)) is not None:
        passed.add(target)
        behind = _behind(tree.nodes, source)
        if behind is None:
            return source
        if behind in stop:
            return behind
        target = behind
    return None


def renamed(node: Node, block_id: str, name: str) -> Node:
    """改用其他識別碼與名稱的複本；兩者不共用會改變的部分。只供查詢，不可執行。"""
    block = copy.copy(node.block)
    block.name = name
    problem = node.problem
    if problem is not None:
        problem = _copy_error(problem)
        problem.block = name
    return replace(node, id=block_id, block=block, problem=problem)


def _copy_error(error: LabControlError) -> LabControlError:
    # copy.copy 會以 args 重新呼叫建構式，但 fix 是必填的關鍵字參數。
    cls = type(error)
    result = cls.__new__(cls, *error.args)
    result.__dict__.update(error.__dict__)
    result.__cause__ = error.__cause__
    return result
