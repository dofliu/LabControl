"""把模型編譯成執行計畫：檢查、推導取樣時間、排序，並找出代數迴路。"""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import gcd, lcm
from typing import Any

import numpy as np

from labcontrol.blocks.hardware import HardwareBlock
from labcontrol.core.block import Block, InitContext
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import SEPARATOR, expand
from labcontrol.core.model import CheckResult, Connection, Model, PortRef, Problem, Severity
from labcontrol.core.signals import Shape, SignalKind
from labcontrol.core.signalunits import SignalUnit, param_units
from labcontrol.core.spec import PortSpec, SampleTime
from labcontrol.io.device import Direction


class AlgebraicLoopError(LabControlError):
    """一組模組在同一時刻互相需要對方的輸出。``path`` 是迴路依序經過的連線。"""

    def __init__(self, path: tuple[Connection, ...], reason: str, **where: str) -> None:
        super().__init__(
            reason,
            fix="先確認沒有接錯；需要這個回授時，在迴路中加入單位延遲（會延後一個取樣週期），"
            "或把其中一個模組改成沒有直接饋通的形式，例如以積分或分母階數較高的轉移函數描述受控體",
            **where,
        )
        self.path = path


class CompileError(LabControlError):
    """模型不能執行。``problems`` 列出每一個錯誤，供介面逐項顯示。"""

    def __init__(self, problems: Iterable[Problem]) -> None:
        self.problems = tuple(problems)
        details = "\n".join(str(p) for p in self.problems)
        super().__init__(
            f"模型有 {len(self.problems)} 個錯誤，不能模擬\n{details}", fix="依各項說明修正後再執行"
        )


@dataclass(frozen=True)
class Signal:
    """一個輸出埠的訊號。引擎以它在 ``Plan.signals`` 的位置存取數值。

    ``block_name`` 是來源模組的名稱；``label`` 在有多個輸出時再加上埠的名稱。由控制板計算的訊號，
    來源模組不在 ``Plan.steps`` 中，因此名稱記在這裡。

    規格沒有指定單位時，``port`` 的單位是推導得到的，此時 ``derived`` 為 True；推導不出來時仍是 None。
    """

    ref: PortRef
    port: PortSpec
    shape: Shape
    block_name: str
    label: str
    derived: bool = False


@dataclass(frozen=True)
class Step:
    """執行計畫中的一個模組。各 tuple 依埠的順序排列。

    ``sources`` 是輸入訊號的位置；沒有連接時為 None，改用 ``defaults`` 的值。
    ``sample_time`` 已推導完成，不會是「繼承」。``units`` 是各參數的單位，由使用者輸入的原值得到；
    不知道時是 None。
    """

    block_id: str
    block: Block
    sample_time: SampleTime
    sources: tuple[int | None, ...]
    defaults: tuple[Any, ...]
    input_shapes: tuple[Shape, ...]
    outputs: tuple[int, ...]
    units: Mapping[str, SignalUnit | None] = field(default_factory=dict)

    @property
    def context(self) -> InitContext:
        return InitContext(self.input_shapes, self.sample_time.period)


@dataclass(frozen=True)
class Plan:
    """依 ``order`` 計算輸出，每個直接饋通的輸入都已先算好。

    ``steps`` 的每一項是一個模組。``order`` 的每一項是（``steps`` 的位置，``output_groups`` 的位置）：
    各輸出使用不同輸入的模組（``Block.define_dependencies``）會分幾次計算，其他模組只有一次。
    ``steps`` 依第一次計算的先後排列。

    ``external`` 是由外部（例如控制板）計算的子系統的路徑，沒有時是 None。它內層的模組不在
    ``steps`` 中，因此沒有參數可以調整；內層的訊號只有接到子系統外的才在 ``signals`` 中。
    """

    steps: tuple[Step, ...]
    signals: tuple[Signal, ...]
    order: tuple[tuple[int, int], ...]
    external: str | None = None

    def is_external(self, block_id: str) -> bool:
        """這個模組是否由外部計算。"""
        return self.external is not None and block_id.startswith(self.external + SEPARATOR)

    @property
    def sample_times(self) -> dict[PortRef, SampleTime]:
        """各訊號的取樣時間；由外部計算的，是交換資料的時間。"""
        return {self.signals[i].ref: step.sample_time for step in self.steps for i in step.outputs}


def _signal(ref: PortRef, port: PortSpec, block: Block, checked: CheckResult) -> Signal:
    """訊號的單位在這裡補上推導的結果，記錄、面板與分析因此都使用相同的單位。"""
    unit = checked.units.get(ref)
    derived = port.unit is None and unit is not None and port.kind is SignalKind.NUMBER
    label = _label(block, port)
    if derived:
        port = replace(port, unit=unit.text, temperature=unit.temperature)
    return Signal(ref, port, checked.shapes[ref], block.name, label, derived)


def _label(block: Block, port: PortSpec) -> str:
    return f"{block.name}：{port.label}" if len(block.output_ports) > 1 else block.name


def compile_model(model: Model) -> Plan:
    """編譯模型；有錯誤時丟出 ``CompileError``。

    子系統內的模組以路徑識別（例如 ``b3/b2``），名稱也含有路徑（例如「控制器 › 增益」）。
    計畫使用另外建立的模組實例，因此之後編輯模型不影響計畫，執行狀態也不會留在模型中。
    """
    checked = model.check()
    if not checked.ok:
        raise CompileError(checked.errors)

    # 子系統只是模型的結構：展開後只剩真正執行的模組，因此不影響執行順序與速度。
    flat = expand(model)
    blocks = {path: type(node.block)(node.name, node.params) for path, node in flat.leaves.items()}
    if problems := _repeated_problems(blocks):
        raise CompileError(problems)
    links = flat.links
    order = _sort(blocks, links)
    times = _resolve_sample_times(blocks, links)

    signals = tuple(
        _signal(ref, port, blocks[block_id], checked)
        for block_id in blocks
        for port in blocks[block_id].output_ports
        for ref in [PortRef(block_id, port.name)]
    )
    position = {signal.ref: i for i, signal in enumerate(signals)}

    def step(block_id: str) -> Step:
        block = blocks[block_id]
        inputs = [PortRef(block_id, port.name) for port in block.input_ports]
        shapes = tuple(checked.shapes[ref] for ref in inputs)
        return Step(
            block_id,
            block,
            times[block_id],
            tuple(position[links[ref]] if ref in links else None for ref in inputs),
            tuple(
                None if ref in links else _default(port, shape)
                for ref, port, shape in zip(inputs, block.input_ports, shapes, strict=True)
            ),
            shapes,
            tuple(position[PortRef(block_id, port.name)] for port in block.output_ports),
            param_units(block.spec, flat.leaves[block_id].params),
        )

    index = {block_id: i for i, block_id in enumerate(dict.fromkeys(x for x, _ in order))}
    return Plan(
        tuple(step(block_id) for block_id in index),
        signals,
        tuple((index[block_id], group) for block_id, group in order),
    )


def structure_problems(model: Model) -> list[Problem]:
    """重複的變數名稱或輸出通道，以及代數迴路。模型有其他錯誤而不能編譯時也能檢查，才能一次列出。"""
    flat = expand(model)
    blocks = {path: node.block for path, node in flat.leaves.items()}
    problems = _repeated_problems(blocks)
    try:
        _sort(blocks, flat.links)
    except CompileError as error:
        problems += error.problems
    return problems


def _repeated_problems(blocks: Mapping[str, Block]) -> list[Problem]:
    """工作區的變數名稱與硬體的輸出通道不可重複，否則其中一個會被蓋掉。"""
    owners: dict[tuple[str, str], str] = {}
    problems = []
    for block_id, block in blocks.items():
        recording = block.define_recording()
        if recording is not None and recording.variable is not None:
            what, name = "變數名稱", recording.variable
        elif isinstance(block, HardwareBlock) and block.channel.direction is Direction.OUTPUT:
            what, name = "輸出通道", block.channel.name
        else:
            continue
        owner = owners.setdefault((what, name), block.name)
        if owner != block.name:
            error = LabControlError(
                f"{what}「{name}」已經由模組「{owner}」使用",
                fix=f"改用不同的{what}",
                block=block.name,
            )
            problems.append(Problem(Severity.ERROR, block_id, error))
    return problems


def _default(port: PortSpec, shape: Shape) -> Any:
    value = np.full(shape, port.default, dtype=port.kind.dtype)
    value.flags.writeable = False
    return value[()]


# --- 取樣時間 ---


def _resolve_sample_times(
    blocks: Mapping[str, Block], links: Mapping[PortRef, PortRef]
) -> dict[str, SampleTime]:
    """繼承的模組採用能涵蓋所有來源取樣時刻的最疏時間；任一來源是連續時就是連續。

    常值來源不影響結果；沒有任何依據的模組視為連續。
    """
    sources: defaultdict[str, dict[str, None]] = defaultdict(dict)  # 用 dict 保持固定順序
    consumers: defaultdict[str, dict[str, None]] = defaultdict(dict)
    for target, source in links.items():
        sources[target.block_id][source.block_id] = None
        consumers[source.block_id][target.block_id] = None
    times = {
        block_id: block.sample_time
        for block_id, block in blocks.items()
        if block.sample_time.mode in ("continuous", "discrete")
    }
    inherited = {x for x, block in blocks.items() if block.sample_time.mode == "inherited"}
    # 每次改變都只會變密或變成連續，因此迴路中也會收斂，且結果與處理順序無關。
    queue = deque(x for x in blocks if x in inherited)
    while queue:
        block_id = queue.popleft()
        found = [times[x] for x in sources[block_id] if x in times]
        if not found:
            continue
        merged = found[0]
        for other in found[1:]:
            merged = _merge(merged, other)
        if times.get(block_id) != merged:
            times[block_id] = merged
            queue.extend(x for x in consumers[block_id] if x in inherited)
    return {
        x: times.get(x, SampleTime.continuous() if x in inherited else block.sample_time)
        for x, block in blocks.items()
    }


def _merge(a: SampleTime, b: SampleTime) -> SampleTime:
    if a == b or a.mode == "continuous":
        return a
    if b.mode == "continuous":
        return b
    assert a.period is not None and b.period is not None
    # 兩組時刻都落在同一個等間隔網格上的最大間隔。
    period = common_divisor(a.period, b.period, a.offset - b.offset)
    return SampleTime("discrete", period, a.offset % period)


def common_divisor(*values: Fraction) -> Fraction:
    """能整除所有值的最大有理數；0 不影響結果。"""
    scale = lcm(*(x.denominator for x in values))
    return Fraction(gcd(*(int(x * scale) for x in values)), scale)


# --- 執行順序與代數迴路 ---

# 一次計算：（模組的識別碼，``Block.output_groups`` 的位置）。
_Part = tuple[str, int]


@dataclass(frozen=True)
class _Edge:
    """``connection`` 的來源須先算好，才能計算 ``target``。"""

    connection: Connection
    source: _Part
    target: _Part


def _sort(blocks: Mapping[str, Block], links: Mapping[PortRef, PortRef]) -> list[_Part]:
    """依直接饋通排序；可以任意先後的模組依加入模型的順序，因此結果固定。"""
    parts = [(x, k) for x, block in blocks.items() for k in range(len(block.output_groups))]
    index = {part: i for i, part in enumerate(parts)}
    producer = {
        PortRef(x, block.output_ports[i].name): (x, k)
        for x, block in blocks.items()
        for k, group in enumerate(block.output_groups)
        for i in group.outputs
    }
    edges: dict[_Part, list[_Edge]] = {part: [] for part in parts}  # 來源 → 直接饋通的連線
    waiting = dict.fromkeys(parts, 0)
    for part in parts:
        block_id, k = part
        block = blocks[block_id]
        for i in block.output_groups[k].inputs:
            target = PortRef(block_id, block.input_ports[i].name)
            if target in links:
                source = links[target]
                # 模型有錯誤時也會檢查迴路，來源的埠可能已經不存在；連線的問題另外回報。
                first = producer.get(source, (source.block_id, 0))
                edges[first].append(_Edge(Connection(source, target), first, part))
                waiting[part] += 1

    ready = [(index[x], x) for x in parts if not waiting[x]]
    order = []
    while ready:
        _, part = heapq.heappop(ready)
        order.append(part)
        for edge in edges[part]:
            waiting[edge.target] -= 1
            if not waiting[edge.target]:
                heapq.heappush(ready, (index[edge.target], edge.target))
    if len(order) < len(parts):
        raise CompileError(_loop_problems(blocks, edges, [x for x in parts if waiting[x]]))
    return order


def _loop_problems(
    blocks: Mapping[str, Block], edges: Mapping[_Part, list[_Edge]], stuck: list[_Part]
) -> list[Problem]:
    """每一組互相依賴的模組回報一條最短的迴路。"""
    problems = []
    for group in _loop_groups(edges, stuck):
        path = _shortest_loop(edges, group)
        steps = "；".join(
            f"「{blocks[a.block_id].name}」的 {a.port} → 「{blocks[b.block_id].name}」的 {b.port}"
            for a, b in path
        )
        reason = f"代數迴路：這些連線繞成一圈，同一時刻互相需要對方的輸出，無法決定先後。{steps}"
        if sum(edge.target in group for x in group for edge in edges[x]) > len(path):
            reason += "。這些模組之間還有其他代數迴路，修正後請再檢查一次"
        last = path[-1].target
        error = AlgebraicLoopError(path, reason, block=blocks[last.block_id].name, port=last.port)
        problems.append(Problem(Severity.ERROR, last.block_id, error))
    return problems


def _loop_groups(edges: Mapping[_Part, list[_Edge]], nodes: list[_Part]) -> list[list[_Part]]:
    """找出含迴路的強連通分量（Kosaraju 演算法，不用遞迴以免大模型超過深度上限）。"""
    inside = set(nodes)
    after = {x: [e.target for e in edges[x] if e.target in inside] for x in nodes}
    before: dict[_Part, list[_Part]] = {x: [] for x in nodes}
    for x in nodes:
        for y in after[x]:
            before[y].append(x)

    finished: list[_Part] = []
    seen: set[_Part] = set()
    for root in nodes:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(after[root]))]
        while stack:
            x, rest = stack[-1]
            following = next((y for y in rest if y not in seen), None)
            if following is None:
                finished.append(x)
                stack.pop()
            else:
                seen.add(following)
                stack.append((following, iter(after[following])))

    index = {x: i for i, x in enumerate(nodes)}
    groups = []
    seen.clear()
    for root in reversed(finished):
        if root in seen:
            continue
        seen.add(root)
        group = [root]
        for x in group:  # 迴圈中會繼續加入元素
            for y in before[x]:
                if y not in seen:
                    seen.add(y)
                    group.append(y)
        if len(group) > 1 or root in after[root]:
            groups.append(sorted(group, key=index.__getitem__))
    return sorted(groups, key=lambda group: index[group[0]])


def _shortest_loop(
    edges: Mapping[_Part, list[_Edge]], group: list[_Part]
) -> tuple[Connection, ...]:
    """經過 ``group`` 第一項的最短迴路。"""
    start, inside = group[0], set(group)
    came: dict[_Part, _Edge] = {}
    queue = deque([start])
    while start not in came:
        for edge in edges[queue.popleft()]:
            if edge.target in inside and edge.target not in came:
                came[edge.target] = edge
                queue.append(edge.target)
    path = [came[start]]
    while path[-1].source != start:
        path.append(came[path[-1].source])
    return tuple(edge.connection for edge in reversed(path))
