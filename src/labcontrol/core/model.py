"""模型圖：模組、連線與檢查。只描述模型，不執行模擬。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, NamedTuple

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.shapes import infer_shapes
from labcontrol.core.signals import Shape, SignalError, describe_shape
from labcontrol.core.spec import PortSpec, check_si_units
from labcontrol.core.units import Temperature, UnitError, conversion


class ModelError(LabControlError):
    """模型的組成有誤，例如名稱重複或接到不存在的埠。"""


class PortRef(NamedTuple):
    """模型中的一個埠。``block_id`` 不會因改名而改變。"""

    block_id: str
    port: str


class Connection(NamedTuple):
    source: PortRef
    target: PortRef


@dataclass(frozen=True)
class Node:
    """模型中的一個模組。

    ``block`` 供查詢埠與檢查使用；模擬時須另建新的實例，以免執行狀態殘留在模型中。
    ``params`` 是使用者輸入的原值，保留單位；換算後的 SI 數值在 ``block.params``。
    """

    id: str
    type_id: str
    params: Mapping[str, Any]
    block: Block

    @property
    def name(self) -> str:
        return self.block.name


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
    """檢查發現的一個問題。``block_id`` 供介面跳到該模組。"""

    severity: Severity
    block_id: str
    error: LabControlError

    def __str__(self) -> str:
        return f"[{self.severity.label}] {self.error}"


@dataclass(frozen=True)
class CheckResult:
    """``shapes`` 是推導出的各埠維度；只有 ``ok`` 時才保證完整。"""

    problems: tuple[Problem, ...]
    shapes: Mapping[PortRef, Shape]

    @property
    def errors(self) -> tuple[Problem, ...]:
        return tuple(p for p in self.problems if p.severity is Severity.ERROR)

    @property
    def ok(self) -> bool:
        return not self.errors


class Model:
    """可編輯的模型圖。每個編輯動作不是全部成功，就是丟出錯誤且模型不變。"""

    def __init__(self, registry: BlockRegistry) -> None:
        self._registry = registry
        self._nodes: dict[str, Node] = {}
        self._links: dict[PortRef, PortRef] = {}  # 輸入埠 → 輸出埠，因此每個輸入只有一個來源
        self._last_id = 0

    # --- 查詢 ---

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

    # --- 編輯 ---

    def add(
        self, type_id: str, name: str | None = None, params: Mapping[str, Any] | None = None
    ) -> str:
        """加入模組並回傳識別碼。省略 ``name`` 時依顯示名稱自動命名。"""
        cls = self._registry.get(type_id)
        name = self._free_name(cls.spec.label) if name is None else self._check_name(name)
        block_id = f"b{self._last_id + 1}"
        self._nodes[block_id] = _build(block_id, cls, name, params or {})
        self._last_id += 1  # 刪除後也不重複使用識別碼
        return block_id

    def remove(self, block_id: str) -> None:
        """刪除模組與它的所有連線。"""
        self.node(block_id)
        self._links = {
            target: source
            for target, source in self._links.items()
            if block_id not in (target.block_id, source.block_id)
        }
        del self._nodes[block_id]

    def rename(self, block_id: str, name: str) -> None:
        node = self.node(block_id)
        node.block.name = self._check_name(name, block_id)

    def set_params(self, block_id: str, changes: Mapping[str, Any]) -> None:
        """修改部分參數。

        埠因此消失時，原有連線會保留並由 ``check`` 回報；參數改回來就能復原，不會悄悄遺失連線。
        """
        node = self.node(block_id)
        self._nodes[block_id] = _build(
            block_id, type(node.block), node.name, {**node.params, **changes}
        )

    def connect(self, source: tuple[str, str], target: tuple[str, str]) -> None:
        """由輸出埠接到輸入埠。跟隨輸入的維度要看整個模型，由 ``check`` 檢查。"""
        source, target = PortRef(*source), PortRef(*target)
        output = self._find_port(source, output=True)
        input_ = self._find_port(target, output=False)
        existing = self._links.get(target)
        if existing is not None:
            raise ModelError(
                f"輸入已經接到{self._describe(existing)}",
                fix="先刪除原有的連線；要合成多個訊號時，使用加減或合併模組",
                block=self.node(target.block_id).name,
                port=target.port,
            )
        error = self._mismatch(source, output, output.shape, target, input_)
        if error is not None:
            raise error
        self._links[target] = source

    def disconnect(self, target: tuple[str, str]) -> None:
        """刪除接到這個輸入埠的連線。"""
        target = PortRef(*target)
        node = self.node(target.block_id)
        if target not in self._links:
            raise ModelError(
                "輸入沒有連線", fix="選擇已連接的輸入埠", block=node.name, port=target.port
            )
        del self._links[target]

    # --- 檢查 ---

    def check(self) -> CheckResult:
        """檢查整個模型，一次列出所有問題。結果依模組加入順序與埠順序排列。"""
        problems: list[Problem] = []

        def report(
            block_id: str, error: LabControlError, severity: Severity = Severity.ERROR
        ) -> None:
            problems.append(Problem(severity, block_id, error))

        blocks = {node.id: node.block for node in self.nodes}
        inferred = infer_shapes(blocks, self._links, report)
        shapes = {PortRef(*ref): shape for ref, shape in inferred.items()}
        self._check_missing(report)
        self._check_links(shapes, report)
        order = {
            (node.id, port.name): (i, j)
            for i, node in enumerate(self.nodes)
            for j, port in enumerate((*node.block.input_ports, *node.block.output_ports))
        }
        index = {block_id: i for i, block_id in enumerate(self._nodes)}
        # 不屬於任何現有埠的問題排在該模組最前面。
        problems.sort(key=lambda p: order.get((p.block_id, p.error.port), (index[p.block_id], -1)))
        return CheckResult(tuple(problems), MappingProxyType(shapes))

    def _check_missing(self, report: Callable[..., None]) -> None:
        used = set(self._links.values())
        for node in self.nodes:
            for port in node.block.input_ports:
                if port.required and PortRef(node.id, port.name) not in self._links:
                    error = ModelError(
                        "輸入沒有連接", fix="接上一個訊號", block=node.name, port=port.name
                    )
                    report(node.id, error)
            for port in node.block.output_ports:
                if PortRef(node.id, port.name) not in used:
                    error = ModelError(
                        "輸出沒有使用",
                        fix="接到其他模組；不需要這個訊號時可以忽略",
                        block=node.name,
                        port=port.name,
                    )
                    report(node.id, error, Severity.WARNING)

    def _check_links(self, shapes: Mapping[PortRef, Shape], report: Callable[..., None]) -> None:
        for target, source in self._links.items():
            output = self._ports(source.block_id, output=True).get(source.port)
            input_ = self._ports(target.block_id, output=False).get(target.port)
            for ref, port in ((source, output), (target, input_)):
                if port is None:
                    error = ModelError(
                        "修改參數後，連線使用的埠已經不存在",
                        fix="把參數改回來，或刪除"
                        f"{self._describe(source)}到{self._describe(target)}的連線",
                        block=self.node(ref.block_id).name,
                        port=ref.port,
                    )
                    report(ref.block_id, error)
            if output is None or input_ is None:
                continue
            mismatch = self._mismatch(source, output, shapes.get(source), target, input_)
            if mismatch is not None:
                report(target.block_id, mismatch)
            elif input_.kind is not None and (output.unit is None) != (input_.unit is None):
                known, blank = ("來源", "輸入") if input_.unit is None else ("輸入", "來源")
                hint = SignalError(
                    f"{known}的單位是「{output.unit or input_.unit}」，但{blank}沒有指定單位，"
                    "無法檢查是否相符",
                    fix=f"自行確認{self._describe(source)}與這個輸入的單位一致",
                    block=self.node(target.block_id).name,
                    port=target.port,
                )
                report(target.block_id, hint, Severity.HINT)

    def _mismatch(
        self,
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
        return SignalError(
            f"不能接{self._describe(source)}：{found[0]}",
            fix=found[1],
            block=self.node(target.block_id).name,
            port=target.port,
        )

    # --- 內部 ---

    def _describe(self, ref: PortRef) -> str:
        return f"模組「{self.node(ref.block_id).name}」的埠「{ref.port}」"

    def _ports(self, block_id: str, output: bool) -> dict[str, PortSpec]:
        block = self.node(block_id).block
        return {p.name: p for p in (block.output_ports if output else block.input_ports)}

    def _find_port(self, ref: PortRef, output: bool) -> PortSpec:
        ports = self._ports(ref.block_id, output)
        if ref.port in ports:
            return ports[ref.port]
        want, other = ("輸出", "輸入") if output else ("輸入", "輸出")
        if ref.port in self._ports(ref.block_id, not output):
            reason = f"這是{other}埠，不是{want}埠"
        else:
            reason = f"沒有這個{want}埠"
        raise ModelError(
            reason,
            fix=f"連線要由輸出埠接到輸入埠；這個模組的{want}埠：{'、'.join(ports) or '（無）'}",
            block=self.node(ref.block_id).name,
            port=ref.port,
        )

    def _free_name(self, label: str) -> str:
        used = {node.name for node in self.nodes}
        name, number = label, 1
        while name in used:
            number += 1
            name = f"{label} {number}"
        return name

    def _check_name(self, name: str, block_id: str | None = None) -> str:
        """錯誤訊息以名稱指出模組，因此同一模型中不可重複。``block_id`` 是改名的模組本身。"""
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            raise ModelError(f"模組名稱「{name}」不合規定", fix="填入一行文字，不可空白")
        name = name.strip()
        if any(node.name == name and node.id != block_id for node in self.nodes):
            raise ModelError(f"模組名稱「{name}」已經使用", fix="改用不同的名稱")
        return name


def _build(block_id: str, cls: type[Block], name: str, params: Mapping[str, Any]) -> Node:
    params = MappingProxyType(deepcopy(dict(params)))
    block = cls(name, params)
    # 固定的埠在註冊時檢查過；由參數決定的埠到這裡才知道。
    if (block.input_ports, block.output_ports) != (cls.spec.inputs, cls.spec.outputs):
        check_si_units((*block.input_ports, *block.output_ports), name)
    return Node(block_id, cls.spec.type_id, params, block)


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
