"""推導模型中每個埠的維度，包含回授迴路。"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.signals import Shape, SignalError

Port = tuple[str, str]  # （模組識別碼，埠名稱）


def infer_shapes(
    blocks: Mapping[str, Block],
    links: Mapping[Port, Port],
    report: Callable[[str, LabControlError], None],
) -> dict[Port, Shape]:
    """``links`` 是「輸入埠 → 輸出埠」。回傳能推導出的維度，問題交給 ``report(識別碼, 錯誤)``。

    先由已知的輸入往下推；剩下的都在迴路中或其下游，把未知的輸入當成純量，反覆推導到
    不再改變。受其他錯誤影響的部分不推導，避免一個錯誤引出一串錯誤。
    """
    shapes: dict[Port, Shape] = {}
    consumers: defaultdict[str, dict[str, None]] = defaultdict(dict)  # 用 dict 保持固定順序
    for target, source in links.items():
        consumers[source[0]][target[0]] = None
    existing: set[Port] = set()
    for block_id, block in blocks.items():
        for port in block.output_ports:
            existing.add((block_id, port.name))
            if port.shape is not None:
                shapes[block_id, port.name] = port.shape

    def inputs_of(block_id: str) -> list[Shape | None]:
        result: list[Shape | None] = []
        for port in blocks[block_id].input_ports:
            source = links.get((block_id, port.name))
            if port.shape is not None:
                result.append(port.shape)  # 來源不符時由接線檢查回報，這裡以規格為準
            elif source is None:
                result.append(None if port.required else ())
            else:
                result.append(shapes.get(source))
        return result

    def store(block_id: str, result: tuple[Shape, ...]) -> bool:
        """寫入輸出維度，回傳是否有改變。"""
        new = {
            (block_id, port.name): shape
            for port, shape in zip(blocks[block_id].output_ports, result, strict=True)
        }
        changed = any(shapes.get(ref) != shape for ref, shape in new.items())
        shapes.update(new)
        return changed

    # 第一階段：輸入都已確定的模組。
    settled: set[str] = set()
    blocked: set[str] = set()
    queue = deque(blocks)
    while queue:
        block_id = queue.popleft()
        known = [shape for shape in inputs_of(block_id) if shape is not None]
        if block_id in settled or len(known) < len(blocks[block_id].input_ports):
            continue
        settled.add(block_id)
        try:
            store(block_id, _output_shapes(blocks[block_id], known))
        except LabControlError as error:
            report(block_id, error)
            blocked.add(block_id)
        queue.extend(consumers[block_id])

    # 找出受錯誤影響的模組：輸入未連接、來源埠不存在，或來源本身無法推導。
    for block_id in blocks.keys() - settled:
        for port, shape in zip(blocks[block_id].input_ports, inputs_of(block_id), strict=True):
            if shape is None and links.get((block_id, port.name)) not in existing:
                blocked.add(block_id)
    queue = deque(blocked)
    while queue:
        source_id = queue.popleft()
        for block_id in consumers[source_id]:
            if block_id in settled or block_id in blocked:
                continue
            for port, shape in zip(blocks[block_id].input_ports, inputs_of(block_id), strict=True):
                source = links.get((block_id, port.name))
                if shape is None and source is not None and source[0] == source_id:
                    blocked.add(block_id)
                    queue.append(block_id)
                    break

    # 第二階段：迴路與其下游。
    def assumed(block_id: str) -> list[Shape]:
        return [() if shape is None else shape for shape in inputs_of(block_id)]

    loops = [block_id for block_id in blocks if block_id not in settled | blocked]
    pending = set(loops)
    changes: Counter[str] = Counter()
    queue = deque(loops)
    while queue:
        block_id = queue.popleft()
        try:
            result = _output_shapes(blocks[block_id], assumed(block_id))
        except LabControlError:
            continue  # 可能只是假設不對；輸入改變後會重算，最後再確認一次
        if not store(block_id, result):
            continue
        changes[block_id] += 1
        if changes[block_id] > 2 * len(loops) + 2:
            error = SignalError(
                "回授使訊號維度每繞一圈就改變，無法決定",
                fix="檢查迴路中的合併與分解模組，讓回授訊號的維度固定",
                block=blocks[block_id].name,
            )
            report(block_id, error)
            return shapes
        queue.extend(x for x in consumers[block_id] if x in pending)
    for block_id in loops:
        try:
            _output_shapes(blocks[block_id], assumed(block_id))
        except LabControlError as error:
            report(block_id, error)

    for block_id, block in blocks.items():
        for port, shape in zip(block.input_ports, inputs_of(block_id), strict=True):
            if shape is not None:
                shapes[block_id, port.name] = shape
    return shapes


def _output_shapes(block: Block, inputs: list[Shape]) -> tuple[Shape, ...]:
    result = tuple(block.output_shapes(tuple(inputs)))
    ports = block.output_ports
    if len(result) != len(ports) or any(
        port.shape not in (None, shape) for port, shape in zip(ports, result, strict=False)
    ):
        raise SpecError(
            f"output_shapes 回傳的維度「{result}」與輸出埠的規格不符",
            fix=f"修正類別 {type(block).__name__} 的 output_shapes",
            block=block.name,
        )
    return result
