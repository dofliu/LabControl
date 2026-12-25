"""在各層子系統之間移動與編輯，以及把一組模組收成子系統。不依賴 Qt。

``Model.inner`` 取得的是複本，修改後必須逐層放回才生效；這裡負責保持兩者一致。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from labcontrol.apps.diagram import (
    GAP_X,
    GAP_Y,
    GRID,
    MIN_HEIGHT,
    WIDTH,
    block_height,
    dropped,
    free_spot,
    place_missing,
    port_offset,
)
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import SEPARATOR, Inport, Outport, Subsystem
from labcontrol.core.model import Model, ModelError, PortRef, unused_name
from labcontrol.core.signals import SignalKind

Path = tuple[str, ...]  # 由最上層開始，每一層子系統的識別碼；最上層是空的
type Moves = Mapping[str, str]  # 收成子系統等操作前後，模組的完整路徑


class Levels:
    """目前編輯的一層。``model`` 是這一層的內容，最上層時就是 ``root``。

    修改 ``model`` 之後呼叫 ``commit`` 放回 ``root``；``root`` 由復原改變後，以 ``open`` 重新取得。
    """

    def __init__(self, root: Model) -> None:
        self.root = self.model = root
        self.path: Path = ()
        self._spent: dict[Path, int] = {}  # 各層用過的編號，復原後也不重複使用

    def open(self, path: Path) -> None:
        """換到 ``path`` 這一層；不是可以進入的子系統時丟出錯誤，仍留在原本的一層。"""
        model = self._get(path)
        model.reserve_ids(self._spent.get(path, 0))
        self.model, self.path = model, path

    def commit(self) -> None:
        """把目前這一層的內容放回 ``root``；超過層數的上限時丟出錯誤，``root`` 不變。"""
        inner = self.model
        self._spent[self.path] = inner.spent_id
        for depth in range(len(self.path) - 1, -1, -1):
            outer = self._get(self.path[:depth])
            outer.set_inner(self.path[depth], inner)
            inner = outer

    def full_id(self, block_id: str) -> str:
        """目前這一層的模組，由最上層開始的路徑。"""
        return SEPARATOR.join((*self.path, block_id))

    @property
    def names(self) -> list[str]:
        """由外往內，目前所在的各層子系統的名稱。"""
        ends = range(1, len(self.path) + 1)
        return [self.root.find(SEPARATOR.join(self.path[:end])).name for end in ends]

    def _get(self, path: Path) -> Model:
        model = self.root
        for block_id in path:
            model = model.inner(block_id)
        return model


def common_level(paths: Collection[str]) -> tuple[Path, list[str]]:
    """能同時看見 ``paths`` 全部模組的最深一層，以及它們在這一層的識別碼。

    在更深處的模組以包含它的子系統代表。``paths`` 不可是空的。
    """
    split = [tuple(path.split(SEPARATOR)) for path in paths]
    level = split[0][:-1]
    for path in split:
        while path[:-1][: len(level)] != level:
            level = level[:-1]
    return level, list(dict.fromkeys(path[len(level)] for path in split))


def moves_into(level: Path, block_ids: Collection[str], system: str) -> dict[str, str]:
    """``level`` 這一層的 ``block_ids`` 收進子系統 ``system`` 前後的路徑。"""
    return {
        SEPARATOR.join((*level, block_id)): SEPARATOR.join((*level, system, block_id))
        for block_id in block_ids
    }


def reversed_moves(moves: Moves) -> dict[str, str]:
    return {new: old for old, new in moves.items()}


def relocate(path: str, moves: Moves) -> str:
    """``path`` 在 ``moves`` 之後的路徑；移動的是包含它的子系統時，內層的部分不變。"""
    parts = path.split(SEPARATOR)
    for end in range(len(parts), 0, -1):
        new = moves.get(SEPARATOR.join(parts[:end]))
        if new is not None:
            return SEPARATOR.join((new, *parts[end:]))
    return path


def can_enter(model: Model, block_id: str) -> bool:
    node = model.node(block_id)
    return node.inner is not None and node.problem is None


def group(model: Model, block_ids: Collection[str]) -> str:
    """把 ``block_ids`` 收成一個子系統並回傳它的識別碼；不能收成子系統時丟出錯誤，模型不變。

    跨越邊界的訊號各得到一個子系統輸入或輸出，同一個輸出只用一個，因此結果和收成之前相同。
    內層的模組保留識別碼、位置與參數。所有模組都要有位置。
    """
    inside = set(block_ids)
    chosen = [node for node in model.nodes if node.id in inside]
    if not chosen:
        raise ModelError("沒有選取模組", fix="先選取要收成子系統的模組")
    for node in chosen:
        if isinstance(node.block, (Inport, Outport)):
            raise ModelError(
                "子系統輸入與子系統輸出不能再收進另一層，否則外側的連線會失效",
                fix="取消選取它們，只選取其他模組",
                block=node.name,
            )
    entering: dict[PortRef, list[PortRef]] = {}  # 外側的輸出埠 → 內層的輸入埠
    leaving: dict[PortRef, list[PortRef]] = {}  # 內層的輸出埠 → 外側的輸入埠
    for source, target in model.connections:
        if (source.block_id in inside) != (target.block_id in inside):
            _check_crossing(model, source, target)
            crossing = entering if target.block_id in inside else leaving
            crossing.setdefault(source, []).append(target)

    inner = model.copy()  # 保留識別碼與位置，再刪除沒有選取的部分
    for node in model.nodes:
        if node.id not in inside:
            inner.remove(node.id)
    left = min(model.position(node.id).x for node in chosen)
    right = max(model.position(node.id).x for node in chosen) + WIDTH
    top = min(model.position(node.id).y for node in chosen)
    bottom = max(model.position(node.id).y + block_height(node.block) for node in chosen)
    # 埠對齊相連的模組，順序也依畫面由上往下，收成之後連線較少交叉。
    in_rows = {s: min(_row(model, t, output=False) for t in entering[s]) for s in entering}
    out_rows = {s: _row(model, s, output=True) for s in leaving}
    places: dict[str, tuple[int, int]] = {}
    ports = _add_ports(model, inner, Inport, in_rows, left - GAP_X - WIDTH, places)
    ports |= _add_ports(model, inner, Outport, out_rows, right + GAP_X, places)
    for source, targets in entering.items():
        for target in targets:
            inner.connect((ports[source], "y"), target)
    for source in leaving:
        inner.connect(source, (ports[source], "u"))
    try:
        inner.place(places)
    except LabControlError:  # 太靠近允許範圍的邊緣，放不下新增的埠
        inner.place({node.id: None for node in inner.nodes})
        place_missing(inner)

    system = model.add_subsystem(inner)  # 超過層數的上限時在這裡丟出錯誤，模型還沒有改變
    for block_id in inside:
        model.remove(block_id)
    for source in entering:
        model.connect(source, (system, ports[source]))
    for source, targets in leaving.items():
        for target in targets:
            model.connect((system, ports[source]), target)
    block = model.node(system).block
    wanted = dropped(block, (left + right) / 2, (top + bottom) / 2)
    model.place({system: free_spot(model, block, wanted)})
    return system


def _add_ports(
    model: Model,
    inner: Model,
    cls: type[Inport | Outport],
    rows: dict[PortRef, int],
    x: int,
    places: dict[str, tuple[int, int]],
) -> dict[PortRef, str]:
    """替每個跨越邊界的輸出加入一個子系統的埠；``rows`` 是希望的高度，位置記在 ``places``。"""
    result: dict[PortRef, str] = {}
    lowest = None
    for order, source in enumerate(sorted(rows, key=rows.__getitem__), 1):
        node, port = model.node(source.block_id), _output(model, source)
        # 內層已經有輸出端的模組，名稱加上埠才分得出來。
        plain = cls is Inport and len(node.block.output_ports) == 1
        name = node.name if plain and not isinstance(node.block, Subsystem) else ""
        name = unused_name(name or f"{node.name} {port.label}", {n.name for n in inner.nodes})
        params = {"kind": port.kind.value, "order": order}
        block_id = result[source] = inner.add(cls.spec.type_id, name, params)
        y = (rows[source] - MIN_HEIGHT // 2) // GRID * GRID
        y = y if lowest is None else max(y, lowest)
        lowest = y + MIN_HEIGHT + GAP_Y
        places[block_id] = (x, y)
    return result


def _row(model: Model, ref: PortRef, *, output: bool) -> int:
    block = model.node(ref.block_id).block
    return model.position(ref.block_id).y + port_offset(block, ref.port, output=output).y


def _output(model: Model, source: PortRef):
    ports = model.node(source.block_id).block.output_ports
    return next(port for port in ports if port.name == source.port)


def _check_crossing(model: Model, source: PortRef, target: PortRef) -> None:
    """跨越邊界的連線兩端都要存在，且型別可以經過子系統的埠。"""
    for ref, output in ((source, True), (target, False)):
        node = model.node(ref.block_id)
        ports = node.block.output_ports if output else node.block.input_ports
        if ref.port not in [port.name for port in ports]:
            raise ModelError(
                "有連線的埠已經不存在，無法判斷要建立哪一種子系統的埠",
                fix="先修正或刪除紅色虛線的連線，再建立子系統",
                block=node.name,
                port=ref.port,
            )
    kind = _output(model, source).kind
    accepted = model.node(target.block_id).block.input_ports
    wanted = next(port.kind for port in accepted if port.name == target.port)
    if kind is SignalKind.ENUM:
        reason, fix = "子系統的埠不能傳遞列舉", "把這條連線兩端的模組一起選取，或都不選取"
    elif wanted not in (None, kind):  # 修改參數後型別不符的連線
        reason, fix = "有連線兩端的型別不同", "先依訊息修正這條連線，再建立子系統"
    else:
        return
    raise ModelError(reason, fix=fix, block=model.node(target.block_id).name, port=target.port)
