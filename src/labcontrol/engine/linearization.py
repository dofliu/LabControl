"""由模型取得線性系統（A、B、C、D），並尋找平衡點。

各模組的斜率分別計算，再依連線組合，因此能指出是哪個模組在轉折點，狀態也保留原本的物理意義。
狀態、輸入與輸出都是離開工作點的變化量，單位和模型相同（SI）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType, TracebackType
from typing import Any, Self

import numpy as np

from labcontrol.analysis.systems import MAX_ORDER, LinearSystem
from labcontrol.blocks.linear import LinearBlock
from labcontrol.core.block import BlockState, OutputGroup
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.signals import SignalError, SignalKind, describe_shape
from labcontrol.engine.compiler import Plan, Step, compile_model
from labcontrol.engine.simulation import Simulation
from labcontrol.engine.slopes import EPSILON, Slope, slope

# 訊號以顯示名稱（例如「水位」，有多個輸出時是「模組：埠」）或（識別碼, 埠）指定
SignalKey = str | tuple[str, str]

MAX_UNKNOWNS = 500
_BALANCED = 1e-9  # 變化率相對於各項大小的比例，低於此值視為 0
_VANISHED = 1e-20  # 差距相對於求解過程中各項最大的大小，低於此值就不必再縮小
_ROUNDING = 1e-14  # 同上，低於此值是捨入誤差；平衡點剛好在 0 時，目前的大小沒有意義
_DRIFTING = 1e-6  # 線性化時，超過此值就提醒工作點不是平衡點
_ITERATIONS = 100
_ROUNDS = 20  # 記號（例如是否停在上限）最多重新決定的次數
_MAX_LISTED = 6


class LinearizationError(LabControlError):
    """不能線性化，或找不到平衡點。"""


@dataclass(frozen=True, eq=False)
class OperatingPoint:
    """某個時刻全部的狀態與訊號，由 ``operating_point`` 或 ``equilibrium`` 取得。

    ``fixed`` 是另外指定數值、不使用原本連線的訊號。``states`` 以模組的識別碼查詢。
    """

    time: float
    states: Mapping[str, BlockState]
    signals: Mapping[PortRef, Any]
    fixed: Mapping[PortRef, Any]
    notes: tuple[str, ...]
    labels: Mapping[PortRef, str] = field(repr=False)

    def value(self, signal: SignalKey) -> Any:
        """一個訊號在工作點的數值；指定數值的訊號是指定的值。"""
        ref = _find(self.labels, signal)
        return self.fixed.get(ref, self.signals[ref])


@dataclass(frozen=True, eq=False)
class Linearization:
    """``system`` 的狀態、輸入與輸出依 ``states``、``inputs``、``outputs`` 的順序排列。

    各 ``_values`` 是工作點的數值，實際的值等於它加上線性系統的變化量。
    """

    system: LinearSystem
    states: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    state_values: np.ndarray
    input_values: np.ndarray
    output_values: np.ndarray
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class SignalChoice:
    """可以選擇的數值訊號。``key`` 是指定它的方式；``start`` 是模型在時刻 0 的數值。"""

    key: SignalKey
    ref: PortRef
    label: str
    unit: str | None
    shape: tuple[int, ...]
    start: np.ndarray


@dataclass(frozen=True, eq=False)
class StateChoice:
    """有狀態的模組。``key`` 是指定它的方式；``start`` 是模組的初始值。"""

    key: str
    block_id: str
    name: str
    start: np.ndarray


# --- 使用者的函式 ---


def choices(model: Model) -> tuple[tuple[SignalChoice, ...], tuple[StateChoice, ...]]:
    """可以用於 ``equilibrium`` 與 ``linearize`` 的訊號，以及可以指定起始值的模組。"""
    plan = compile_model(model)
    with _Evaluator(plan, 0.0) as work:
        work.compute(work.entries)
        labels = [s.label for s in plan.signals]
        signals = tuple(
            SignalChoice(
                s.label if labels.count(s.label) == 1 else (s.ref.block_id, s.ref.port),
                s.ref,
                s.label,
                s.port.unit,
                s.shape,
                np.array(work.raw[i], dtype=np.float64),
            )
            for i, s in enumerate(plan.signals)
            if s.port.kind is SignalKind.NUMBER
        )
        every = [x for e in work.entries for x in (e.block.name, e.step.block_id)]
        states = tuple(
            StateChoice(
                e.block.name if every.count(e.block.name) == 1 else e.step.block_id,
                e.step.block_id,
                e.block.name,
                e.x.copy(),
            )
            for e in work.entries
            if e.size
        )
    return signals, states


def operating_point(
    model: Model,
    time: str | float,
    settings: SimulationSettings | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> OperatingPoint:
    """由時刻 0 模擬到 ``time``，取得當時的狀態。``time`` 須是步長的整數倍。

    ``settings`` 是模型檔中的模擬設定，不填時使用預設值；只使用其中的求解器、步長與容許誤差。
    ``cancelled`` 傳回 True 時中止並丟出錯誤，每個時間步檢查一次。
    """

    def check(_: Simulation) -> None:
        if cancelled is not None and cancelled():
            raise LinearizationError("已中止模擬", fix="需要工作點時，重新計算")

    settings = settings or SimulationSettings()
    plan = compile_model(model)
    options = {"rtol": settings.rtol, "atol": settings.atol}
    with Simulation(plan, settings.step, settings.solver, **options) as simulation:
        simulation.run(time, check)
        values = simulation.signals
        return OperatingPoint(
            simulation.time,
            MappingProxyType(simulation.states),
            MappingProxyType({s.ref: v for s, v in zip(plan.signals, values, strict=True)}),
            MappingProxyType({}),
            (),
            _labels(plan),
        )


def equilibrium(
    model: Model,
    *,
    inputs: Mapping[SignalKey, Any] | None = None,
    free: Mapping[SignalKey, Any] | None = None,
    outputs: Mapping[SignalKey, Any] | None = None,
    states: Mapping[str, Any] | None = None,
    time: float = 0.0,
) -> OperatingPoint:
    """尋找狀態不再改變的工作點。

    ``inputs`` 是固定為指定數值的訊號，``free`` 是由程式決定的訊號與起始值；兩者都取代原本的連線。
    ``outputs`` 是希望達到的訊號數值，填 None 表示不指定數值。有填 ``outputs`` 時，只處理會影響
    這些訊號的模組。``states`` 是各模組（名稱或識別碼）狀態的起始值，不填時使用模組的初始值。
    訊號源使用 ``time`` 時的數值。平衡點可能不只一個，找到的是起始值附近的一個。
    """
    plan = compile_model(model)
    with _Evaluator(plan, float(time)) as work:
        return _Search(work, inputs or {}, free or {}, outputs or {}, states or {}).run()


def linearize(
    model: Model,
    inputs: SignalKey | Sequence[SignalKey],
    outputs: SignalKey | Sequence[SignalKey],
    at: OperatingPoint,
    *,
    closed: bool = False,
) -> Linearization:
    """在工作點 ``at`` 求由 ``inputs`` 到 ``outputs`` 的線性系統。

    輸入取代原本的訊號，因此接在它前面的部分會斷開：選擇控制器的輸出時，得到的是受控體。
    ``closed`` 為 True 時不斷開，輸入是加在原本訊號上的變化，得到的是閉迴路。
    選擇同一個訊號當成輸入與輸出時，輸出是斷開處之前的值，也就是繞一圈的迴路增益。

    只包含會影響輸出的模組。全部是連續的動態時得到連續系統，全部以相同的時刻取樣時得到離散系統。
    """
    plan = compile_model(model)
    with _Evaluator(plan, at.time) as work:
        work.load(at)
        return _Linearizer(work, _listed(inputs), _listed(outputs), closed, at).run()


def _listed(signals: SignalKey | Sequence[SignalKey]) -> list[SignalKey]:
    """兩個文字的 tuple 一律視為（識別碼, 埠），多個名稱須使用 list。"""
    if isinstance(signals, str):
        return [signals]
    if isinstance(signals, tuple) and [type(x) for x in signals] == [str, str]:
        return [(str(signals[0]), str(signals[1]))]
    return list(signals)


def _labels(plan: Plan) -> Mapping[PortRef, str]:
    return MappingProxyType({s.ref: s.label for s in plan.signals})


def _find(labels: Mapping[PortRef, str], key: SignalKey) -> PortRef:
    if isinstance(key, str):
        found = [ref for ref, label in labels.items() if label == key]
    else:
        found = [ref for ref in labels if ref == tuple(key)]
    if len(found) == 1:
        return found[0]
    shown = key if isinstance(key, str) else "、".join(map(str, key))
    if found:
        raise LinearizationError(
            f"有 {len(found)} 個訊號的名稱都是「{shown}」", fix="改用（識別碼, 埠）指定"
        )
    names = "、".join(dict.fromkeys(labels.values()))
    raise LinearizationError(
        f"沒有訊號「{shown}」",
        fix=f"使用模組輸出的名稱，或（識別碼, 埠）。可用的訊號：{names or '（無）'}",
    )


# --- 計算模型在一個工作點的數值與斜率 ---


class _Entry:
    """一個模組與它的狀態。``part`` 是會改變的狀態在全部的變數中的範圍。"""

    def __init__(self, step: Step, state: BlockState) -> None:
        self.step = step
        self.block = step.block
        self.continuous = step.sample_time.mode != "discrete"
        self.xc, self.xd = state.continuous, state.discrete
        fixed = np.ones(self.xd.size, bool)
        if not self.continuous:
            fixed = np.asarray(step.block.fixed_states(self.xd.size), dtype=bool)
        self.fixed = fixed
        self.size = self.xc.size + int((~fixed).sum())
        self.live = np.ones(self.size, bool)  # 會改變的數值狀態；停在上限等情形不會改變
        self.part = slice(0, 0)

    @property
    def x(self) -> np.ndarray:
        return self.xc if self.continuous else self.xd[~self.fixed]

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """把數值狀態換回模組使用的兩種狀態。"""
        if self.continuous:
            return x, self.xd
        xd = self.xd.copy()
        xd[~self.fixed] = x
        return self.xc, xd

    @property
    def timed(self) -> bool:
        """輸入只在模組自行決定的時刻使用，例如每 20 ms 更新一次的伺服機。

        只要有一個輸入隨時影響輸出（例如步進馬達驅動器的電流），就可以用該輸入計算斜率。
        """
        ports = self.block.input_ports
        return bool(
            self.continuous
            and self.xd.size
            and not self.xc.size
            and ports
            and not any(port.feedthrough for port in ports)
        )

    def sources_of(self, i: int) -> tuple[int | None, ...]:
        """會影響輸出訊號 ``i`` 的輸入訊號；有狀態時，每個輸入都可能經由狀態影響輸出。"""
        groups = self.block.output_groups
        if len(groups) == 1 or self.xc.size or self.xd.size:
            return self.step.sources
        k = self.step.outputs.index(i)
        used = next(group.inputs for group in groups if k in group.outputs)
        return tuple(self.step.sources[n] for n in used)

    def names(self) -> list[str]:
        name = self.block.name
        return [name] if self.size == 1 else [f"{name}[{i}]" for i in range(self.size)]

    def live_names(self) -> list[str]:
        return [name for name, live in zip(self.names(), self.live, strict=True) if live]


class _Local:
    """一個模組在工作點的斜率。沒有確定斜率的位置，等到真的用到時才回報。"""

    def __init__(self, entry: _Entry, rows: int, columns: int) -> None:
        self.entry = entry
        self.values = np.zeros((rows, columns))
        self.problems: dict[tuple[int, int], str] = {}

    def put(self, column: int, found: Slope) -> None:
        self.values[:, column] = found.values
        self.problems.update({(row, column): text for row, text in found.problems.items()})

    def frozen(self) -> np.ndarray:
        """哪些列和全部的輸入與狀態無關。"""
        still = ~self.values.any(axis=1)
        still[[row for row, _ in self.problems]] = False
        return still

    def apply(self, moving: np.ndarray, strict: bool) -> np.ndarray:
        """``moving`` 的每一列是一個輸入或狀態隨各個變數的變化。"""
        used = moving.any(axis=1)
        if strict:
            for (_, column), text in self.problems.items():
                if used[column]:
                    raise LinearizationError(
                        text,
                        fix="改變輸入的數值或時刻，使工作點明確在其中一側；"
                        "只需要受控體時，輸入選在這個模組之後",
                        block=self.entry.block.name,
                    )
        return self.values[:, used] @ moving[used]


class _Evaluator:
    """以指定的狀態計算模型，不推進時間。結束時釋放模組。"""

    def __init__(self, plan: Plan, time: float) -> None:
        if not np.isfinite(time):
            raise LinearizationError("時刻不是有限的數值", fix="輸入秒數，例如 0")
        self.plan = plan
        self.time = time
        self.labels = _labels(plan)
        self.position = {s.ref: i for i, s in enumerate(plan.signals)}
        self.raw: list[Any] = [None] * len(plan.signals)  # 模組算出的值
        self.fixed: dict[int, Any] = {}  # 取代原本訊號的值
        self.entries: list[_Entry] = []
        self._opened: list[Step] = []
        try:
            for step in plan.steps:
                self._opened.append(step)
                self.entries.append(_Entry(step, step.block.initialize(step.context)))
        except BaseException:
            self.close()
            raise
        self.owner = {i: e for e in self.entries for i in e.step.outputs}
        # 計算輸出的順序；各輸出使用不同輸入的模組會出現不只一次。
        self.order = [
            (entry, entry.block.output_groups[k])
            for entry, k in ((self.entries[i], k) for i, k in plan.order)
        ]

    def close(self) -> None:
        opened, self._opened = self._opened, []
        for step in reversed(opened):
            step.block.terminate()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def load(self, point: OperatingPoint) -> None:
        sizes = {e.step.block_id: (e.xc.size, e.xd.size) for e in self.entries}
        given = {k: (s.continuous.size, s.discrete.size) for k, s in point.states.items()}
        if sizes != given or set(point.signals) != set(self.position):
            raise LinearizationError(
                "工作點和模型的模組或狀態個數不同", fix="修改模型後，重新取得工作點"
            )
        for entry in self.entries:
            state = point.states[entry.step.block_id]
            entry.xc, entry.xd = state.continuous, state.discrete
        for ref, value in point.signals.items():
            shape = self.plan.signals[self.position[ref]].shape
            if np.shape(value) != shape:
                raise LinearizationError(
                    "工作點和模型的訊號維度不同", fix="修改模型後，重新取得工作點"
                )
            self.raw[self.position[ref]] = value
        self.fixed = {self.position[ref]: value for ref, value in point.fixed.items()}

    def find(self, key: SignalKey) -> int:
        """數值訊號的位置。"""
        i = self.position[_find(self.labels, key)]
        signal = self.plan.signals[i]
        if signal.port.kind is not SignalKind.NUMBER:
            raise LinearizationError(
                f"訊號「{signal.label}」不是數值，沒有斜率", fix="選擇數值的訊號"
            )
        return i

    def value(self, i: int) -> Any:
        return self.fixed.get(i, self.raw[i])

    def inputs(self, entry: _Entry, group: OutputGroup | None = None) -> list[Any]:
        """有指定 ``group`` 時，計算這組輸出不使用的輸入是 None，和模擬時相同。"""
        step = entry.step
        return [
            None
            if group is not None and n not in group.inputs
            else default
            if i is None
            else self.value(i)
            for n, (i, default) in enumerate(zip(step.sources, step.defaults, strict=True))
        ]

    def ordered(self, entries: Iterable[_Entry]) -> list[tuple[_Entry, OutputGroup]]:
        """依執行順序，列出這些模組計算輸出的每一次。"""
        chosen = set(entries)
        return [item for item in self.order if item[0] in chosen]

    def compute(self, entries: Iterable[_Entry]) -> None:
        """依執行順序計算輸出。"""
        for entry, group in self.ordered(entries):
            u = self.inputs(entry, group)
            values = self._outputs(entry, u, entry.xc, entry.xd, group)
            for k, value in zip(group.outputs, values, strict=True):
                self.raw[entry.step.outputs[k]] = value

    def _outputs(
        self, entry: _Entry, u: list[Any], xc: np.ndarray, xd: np.ndarray, group: OutputGroup
    ) -> list[Any]:
        """``group`` 中各個輸出的值。"""
        with np.errstate(all="ignore"):
            values = entry.block.outputs(self.time, tuple(u), xc, xd)
        ports, outputs = entry.block.output_ports, entry.step.outputs
        if len(values) != len(ports):
            raise ValueError(f"{len(values)} outputs, expected {len(ports)}")
        return [
            ports[k].check(values[k], self.plan.signals[outputs[k]].shape, entry.block.name)
            for k in group.outputs
        ]

    def next(self, entry: _Entry, u: list[Any], x: np.ndarray) -> np.ndarray:
        """數值狀態的微分；以離散方式執行時是下一個取樣時刻的值。"""
        xc, xd = entry.split(x)
        with np.errstate(all="ignore"):
            if entry.continuous:
                value = entry.block.derivatives(self.time, tuple(u), xc, xd)
                return np.asarray(value, dtype=np.float64)
            return np.asarray(entry.block.update(self.time, tuple(u), xc, xd))[~entry.fixed]

    def change(self, entry: _Entry) -> np.ndarray:
        """數值狀態的變化，平衡時是 0。"""
        found = self.next(entry, self.inputs(entry), entry.x)
        return found if entry.continuous else found - entry.x

    def settle(self, entries: list[_Entry]) -> bool:
        """更新記號，並套用連續狀態的重設，和模擬在每個主要時間步所做的相同；傳回是否改變。"""
        found = []
        for entry in entries:
            u = tuple(self.inputs(entry))
            xc, xd = entry.xc, entry.xd
            with np.errstate(all="ignore"):
                if entry.continuous:
                    if xd.size:
                        xd = np.asarray(entry.block.update(self.time, u, xc, xd), dtype=float)
                    if xc.size:
                        xc = np.asarray(entry.block.reset(self.time, u, xc, entry.xd), dtype=float)
                elif entry.fixed.any():
                    # 例如已有的筆數，每次增加 1，直到取滿。
                    for _ in range(xd.size + 1):
                        after = np.asarray(entry.block.update(self.time, u, xc, xd))
                        if np.array_equal(after[entry.fixed], xd[entry.fixed]):
                            break
                        xd = np.where(entry.fixed, after, xd)
            found.append((entry, xc, xd))
        changed = False
        for entry, xc, xd in found:
            changed |= not (np.array_equal(xc, entry.xc) and np.array_equal(xd, entry.xd))
            entry.xc, entry.xd = xc, xd
        return changed

    # --- 斜率 ---

    def columns(self, entry: _Entry) -> list[slice | None]:
        """各個輸入在斜率矩陣中的行；後面接著狀態。不是數值的輸入沒有斜率，是 None。"""
        found: list[slice | None] = []
        start = 0
        shapes = entry.step.input_shapes
        for port, source, shape in zip(
            entry.block.input_ports, entry.step.sources, shapes, strict=True
        ):
            kind = port.kind if source is None else self.plan.signals[source].port.kind
            if kind is not SignalKind.NUMBER:
                found.append(None)
                continue
            size = int(np.prod(shape, dtype=int))
            found.append(slice(start, start + size))
            start += size
        found.append(slice(start, start + entry.size))
        return found

    def local(self, entry: _Entry, group: OutputGroup | None) -> _Local:
        """``group`` 中的輸出（None 時是狀態的變化）對各個輸入與狀態的斜率。

        不會改變的輸入也計算，才能知道差值是否只是捨入誤差。
        """
        columns = self.columns(entry)
        *_, last = columns
        assert last is not None
        rows = (
            entry.size
            if group is None
            else sum(
                int(np.prod(self.plan.signals[entry.step.outputs[k]].shape, dtype=int))
                for k in group.outputs
            )
        )
        result = _Local(entry, rows, last.stop)
        u, x = self.inputs(entry, group), entry.x
        if isinstance(entry.block, LinearBlock) and not entry.fixed.any():
            a, b, c, d = entry.block.matrices  # 已經是線性的，不需要數值方法
            result.values = np.hstack((b, a) if group is None else (d, c))
            return result

        def moved(column: int, value: float) -> tuple[list[Any], np.ndarray]:
            if column >= last.start:
                other = x.copy()
                other[column - last.start] = value
                return u, other
            k = next(k for k, c in enumerate(columns) if c is not None and column < c.stop)
            changed = np.array(u[k], dtype=np.float64)
            changed.reshape(-1)[column - columns[k].start] = value  # type: ignore[union-attr]
            return [*u[:k], changed[()], *u[k + 1 :]], x

        # 斜率在這些函數變號處改變；它們使用全部的輸入，包含計算這些輸出不會用到的。
        everything = self.inputs(entry)

        for column in range(last.stop):
            if column >= last.start:
                at = float(x[column - last.start])
            else:
                k = next(k for k, c in enumerate(columns) if c is not None and column < c.stop)
                if u[k] is None:
                    continue
                at = float(np.ravel(u[k])[column - columns[k].start])  # type: ignore[union-attr]

            def function(value: float, column: int = column) -> np.ndarray:
                other, state = moved(column, value)
                if group is None:
                    return self.next(entry, other, state)
                outputs = self._outputs(entry, other, *entry.split(state), group)
                return np.concatenate([np.zeros(0), *(np.ravel(y).astype(float) for y in outputs)])

            def sides(value: float, column: int = column) -> np.ndarray:
                if not entry.continuous:  # 只有連續的模組保證可以呼叫 zero_crossings
                    return np.zeros(0)
                other, state = moved(column, value)
                other = [b if a is None else a for a, b in zip(other, everything, strict=True)]
                return entry.block.zero_crossings(self.time, tuple(other), *entry.split(state))

            result.put(column, slope(function, sides, at))
        return result


@dataclass
class _Chain:
    """訊號與狀態的變化，隨各個變數（狀態在前，輸入在後）的斜率。

    ``sizes`` 是計算過程中各項大小的總和，用來判斷差值是否只是捨入誤差。
    """

    signals: dict[int, np.ndarray]  # 模組算出的值
    rates: dict[int, np.ndarray]  # 以 entries 的位置查詢
    sizes: dict[int, np.ndarray]
    rate_sizes: dict[int, np.ndarray]


def _chain(
    work: _Evaluator,
    entries: list[_Entry],
    inputs: list[int],
    strict: bool,
    keep: bool = False,
) -> tuple[_Chain, list[_Entry]]:
    """依連線組合各模組的斜率。回傳的第二項是參與的狀態，依 ``part`` 排列。

    變化率和任何變數都無關的狀態不會改變，視為常數，不列入。``keep`` 為 True 時輸入是加上去的變化，
    否則取代原本的訊號。
    """
    dynamic: dict[int, _Local] = {}
    moving = []
    size = 0
    for k, entry in enumerate(entries):
        entry.part = slice(0, 0)
        if entry.size:
            local = work.local(entry, None)
            dynamic[k] = local
            entry.live = ~local.frozen() if entry.continuous else np.ones(entry.size, bool)
            if entry.live.any():
                entry.part = slice(size, size + int(entry.live.sum()))
                size = entry.part.stop
                moving.append(entry)
    width = size
    starts = {}
    for i in inputs:
        starts[i] = width
        width += int(np.prod(work.plan.signals[i].shape, dtype=int))

    chain = _Chain({}, {}, {}, {})

    def signal(i: int | None, shape: tuple[int, ...], value: Any) -> tuple[np.ndarray, np.ndarray]:
        """一個訊號（取代之後）的變化與大小。"""
        count = int(np.prod(shape, dtype=int))
        change = np.zeros((count, width))
        if i is None or i in work.fixed or (i in starts and not keep):
            magnitude = np.abs(np.ravel(value).astype(float))
        elif i in chain.signals:
            change, magnitude = chain.signals[i].copy(), chain.sizes[i]
        else:
            magnitude = np.abs(np.ravel(value).astype(float))
        if i in starts:
            change[:, starts[i] : starts[i] + count] += np.eye(count)
        return change, magnitude

    def gathered(entry: _Entry, group: OutputGroup | None) -> tuple[np.ndarray, np.ndarray]:
        """模組的全部輸入與狀態的變化與大小，依 ``columns`` 排列；``group`` 不使用的輸入是 0。"""
        changes, magnitudes = [np.zeros((0, width))], [np.zeros(0)]
        step = entry.step
        items = zip(
            step.sources,
            step.input_shapes,
            work.inputs(entry),
            work.columns(entry)[:-1],
            strict=True,
        )
        for n, (i, shape, value, column) in enumerate(items):
            if column is None:
                continue
            if group is not None and n not in group.inputs:
                count = column.stop - column.start
                changes.append(np.zeros((count, width)))
                magnitudes.append(np.zeros(count))
                continue
            change, magnitude = signal(i, shape, value)
            changes.append(change)
            magnitudes.append(magnitude)
        own = np.zeros((entry.size, width))
        if entry.part.stop > entry.part.start:
            own[np.ix_(entry.live, range(entry.part.start, entry.part.stop))] = np.eye(
                int(entry.live.sum())
            )
        return np.vstack([*changes, own]), np.concatenate([*magnitudes, np.abs(entry.x)])

    for entry, group in work.ordered(entries):
        if not group.outputs:
            continue
        change, magnitude = gathered(entry, group)
        local = work.local(entry, group)
        found = local.apply(change, strict)
        weight = np.abs(local.values) @ magnitude
        start = 0
        for i in (entry.step.outputs[k] for k in group.outputs):
            stop = start + int(np.prod(work.plan.signals[i].shape, dtype=int))
            own = np.abs(np.ravel(work.raw[i]).astype(float))
            chain.signals[i], chain.sizes[i] = found[start:stop], weight[start:stop] + own
            start = stop
    for k, local in dynamic.items():
        entry = entries[k]
        change, magnitude = gathered(entry, None)
        chain.rates[k] = local.apply(change, strict)
        chain.rate_sizes[k] = np.abs(local.values) @ magnitude + np.abs(entry.x) * (
            not entry.continuous
        )
    return chain, moving


def _upstream(
    work: _Evaluator, targets: Iterable[int], cut: set[int]
) -> tuple[set[_Entry], set[int]]:
    """會影響 ``targets`` 的模組與它們使用的訊號，不越過 ``cut`` 中被取代的訊號。"""
    found: set[_Entry] = set()
    used: set[int] = set()
    waiting = list(targets)
    expanded = set(waiting)
    while waiting:
        i = waiting.pop()
        entry = work.owner[i]
        found.add(entry)
        sources = {x for x in entry.sources_of(i) if x is not None}
        used |= sources
        waiting += sources - cut - expanded
        expanded |= sources - cut
    return found, used


def _names(entries: Iterable[_Entry]) -> str:
    return _joined([f"「{e.block.name}」" for e in entries])


def _joined(texts: list[str]) -> str:
    more = f" 等 {len(texts)} 個" if len(texts) > _MAX_LISTED else ""
    return "、".join(texts[:_MAX_LISTED]) + more


# --- 線性化 ---


class _Linearizer:
    def __init__(
        self,
        work: _Evaluator,
        inputs: list[SignalKey],
        outputs: list[SignalKey],
        closed: bool,
        point: OperatingPoint,
    ) -> None:
        self.work, self.closed, self.point = work, closed, point
        self.inputs = [work.find(x) for x in inputs]
        self.outputs = [work.find(x) for x in outputs]
        for what, chosen in (("輸入", self.inputs), ("輸出", self.outputs)):
            if not chosen:
                raise LinearizationError(f"沒有選擇{what}", fix="至少選擇一個訊號")
            if len(set(chosen)) < len(chosen):
                raise LinearizationError(f"有重複的{what}", fix="每個訊號只選擇一次")
        if closed and (blocked := [i for i in self.inputs if i in work.fixed]):
            raise LinearizationError(
                f"訊號「{work.plan.signals[blocked[0]].label}」在工作點已指定數值，迴路是斷開的",
                fix="改成取代原本的訊號，或以沒有指定這個訊號的工作點線性化",
            )
        self.notes: list[str] = []

    def run(self) -> Linearization:
        work = self.work
        cut = set(work.fixed) if self.closed else {*work.fixed, *self.inputs}
        relevant, self.used = _upstream(work, self.outputs, cut)
        entries = [e for e in work.entries if e in relevant]
        reached = self._reached(entries, cut)
        entries, period = self._choose(entries, reached)

        # 選擇的時刻可能在取樣之間，或尚未更新記號。
        work.compute(entries)
        work.settle(entries)
        work.compute(entries)
        self._check_values(entries)

        inputs = self.inputs
        chain, moving = _chain(work, entries, inputs, strict=True, keep=self.closed)
        self._check_memory(entries, chain)
        n = sum(int(e.live.sum()) for e in moving)
        if n > MAX_ORDER:
            raise LinearizationError(
                f"有 {n} 個狀態，超過上限 {MAX_ORDER} 個",
                fix="把模型分成幾個部分，各自線性化；點數很多的統計或 FIR 改用低階的濾波器",
            )
        width = n + sum(int(np.prod(work.plan.signals[i].shape, dtype=int)) for i in inputs)
        index = {entry: k for k, entry in enumerate(entries)}
        rates = np.vstack([np.zeros((0, width)), *(chain.rates[index[e]][e.live] for e in moving)])
        rows = np.vstack([self._output(chain, i, width, n) for i in self.outputs])
        if not (np.isfinite(rates).all() and np.isfinite(rows).all()):
            raise LinearizationError(
                "斜率超出能計算的範圍", fix="檢查工作點的數值，以及參數是否相差太大"
            )
        parts = [rates[:, :n], rates[:, n:], rows[:, :n], rows[:, n:]]
        for part in parts:
            part += 0.0  # 不顯示 -0
            part.flags.writeable = False
        self._remarks(relevant, entries, moving, chain, parts)
        return Linearization(
            LinearSystem(*parts, period),
            tuple(name for e in moving for name in e.live_names()),
            self._signal_names(self.inputs),
            self._signal_names(self.outputs),
            _joined_values([e.x[e.live] for e in moving]),
            _joined_values([work.value(i) for i in self.inputs]),
            _joined_values([work.raw[i] for i in self.outputs]),
            tuple(self.notes),
        )

    def _output(self, chain: _Chain, i: int, width: int, n: int) -> np.ndarray:
        """斷開的訊號取斷開處之前的值；和工作點一起指定數值的訊號不會改變。"""
        found = chain.signals.get(i)
        if found is None:  # 產生它的模組已視為不變
            found = np.zeros((int(np.prod(self.work.plan.signals[i].shape, dtype=int)), width))
        if self.closed and i in self.inputs:
            found = found.copy()
            start = n + sum(
                int(np.prod(self.work.plan.signals[j].shape, dtype=int))
                for j in self.inputs[: self.inputs.index(i)]
            )
            found[:, start : start + len(found)] += np.eye(len(found))
        return found

    def _reached(self, entries: list[_Entry], cut: set[int]) -> set[_Entry]:
        """會受到輸入影響的模組。會改變的訊號記在 ``varied``，包含選擇的輸入。"""
        self.varied = varied = set(self.inputs)
        changed = True
        while changed:
            changed = False
            for entry in entries:
                for i in entry.step.outputs:
                    if (
                        i not in varied
                        and i not in cut
                        and varied.intersection(entry.sources_of(i))
                    ):
                        varied.add(i)
                        changed = True
        return {e for e in entries if varied.intersection(e.step.sources) & self.used}

    def _choose(
        self, entries: list[_Entry], reached: set[_Entry]
    ) -> tuple[list[_Entry], float | None]:
        """決定是連續或離散系統；不能合在一起的模組說明原因。傳回要計算的模組與取樣週期。"""
        if timed := [e for e in entries if e in reached and e.timed]:
            raise LinearizationError(
                "輸入只在模組自行決定的時刻使用，不是連續的變化，因此沒有對應的線性系統",
                fix="把輸入與輸出選在這個模組以外的部分；"
                "需要它的近似模型時，改用轉移函數表示速度與延遲",
                block=timed[0].block.name,
            )
        flexible = self._flexible(entries, reached)
        rates: dict[Any, list[_Entry]] = {}
        dynamic = []
        for group in (reached, set(entries)):
            chosen = [e for e in entries if e in group]
            dynamic = [e for e in chosen if e.continuous and e.xc.size]
            rates = {}
            for e in chosen:
                time = e.step.sample_time
                if not e.continuous and e not in flexible:
                    rates.setdefault((time.period, time.offset), []).append(e)
            if group is reached and (dynamic or rates):
                break
        else:
            # 輸入不經過任何動態：其餘部分混合時，以連續系統表示。
            if dynamic or len(rates) > 1:
                rates = {}
        if dynamic and rates:
            sampled = [e for group in rates.values() for e in group]
            raise LinearizationError(
                f"輸入到輸出之間同時有連續的動態（{_names(dynamic)}）"
                f"與取樣的模組（{_names(sampled)}），不能以一個線性系統表示",
                fix="分別線性化：輸入與輸出選在取樣模組與連續部分的交界，"
                "例如以取樣模組的輸出當成輸入，得到連續的受控體",
            )
        if len(rates) > 1:
            listed = "；".join(
                f"每 {float(period):g} 秒（偏移 {float(offset):g} 秒）：{_names(group)}"
                for (period, offset), group in rates.items()
            )
            raise LinearizationError(
                f"輸入到輸出之間有 {len(rates)} 種取樣時刻，不能以一個線性系統表示。{listed}",
                fix="分別線性化取樣時刻相同的部分，或把取樣週期與偏移改成相同",
            )
        rate = next(iter(rates), None)

        def included(e: _Entry) -> bool:
            if e in flexible:
                return True
            if e.continuous:
                return rate is None or not (e.xc.size or e.timed)
            return (e.step.sample_time.period, e.step.sample_time.offset) == rate

        kept = [e for e in entries if included(e) and not (e.timed and e not in reached)]
        if held := [e for e in entries if e not in kept]:
            self.notes.append(
                f"{_names(held)}不受輸入影響，而且取樣的方式不同，視為固定在工作點的數值"
            )
        return kept, None if rate is None else float(rate[0])

    def _flexible(self, entries: list[_Entry], reached: set[_Entry]) -> set[_Entry]:
        """只因為接到固定不變的取樣訊號，才以離散方式執行的運算；輸入改變時可以跟著改變。"""
        found: set[_Entry] = set()
        chosen = set(self.inputs)
        for entry in entries:  # 依執行順序，因此上游已經決定
            if entry.continuous or entry not in reached or entry.xd.size:
                continue
            if entry.block.sample_time.mode != "inherited":
                continue
            varied = [i for i in entry.step.sources if i in self.varied]
            if all(
                self.work.owner[i].step.sample_time.mode != "discrete"
                or (i not in chosen and self.work.owner[i] in found)
                for i in varied
            ):
                found.add(entry)
        return found

    def _check_values(self, entries: list[_Entry]) -> None:
        for entry in entries:
            for i in entry.step.outputs:
                if not np.isfinite(np.asarray(self.work.raw[i], dtype=float)).all():
                    raise LinearizationError(
                        "在工作點的輸出是無限大或 NaN",
                        fix="改用其他的工作點，或檢查輸入是否除以零、超出定義域",
                        block=entry.block.name,
                    )

    def _check_memory(self, entries: list[_Entry], chain: _Chain) -> None:
        """連續的模組若在每個時間步記住輸入，或依輸入重設狀態，線性系統無法表示。"""
        work = self.work
        for entry in entries:
            if not (entry.continuous and (entry.xd.size or entry.xc.size)):
                continue
            u = work.inputs(entry)
            for k, (i, value) in enumerate(zip(entry.step.sources, u, strict=True)):
                varied = i is not None and (
                    i in self.inputs or (i in chain.signals and chain.signals[i].any())
                )
                if not varied or work.plan.signals[i].port.kind is not SignalKind.NUMBER:
                    continue
                for direction in (1, -1):
                    near = value + direction * 2.0**-20 * np.maximum(1.0, np.abs(value))
                    other = (*u[:k], near, *u[k + 1 :])
                    with np.errstate(all="ignore"):
                        xd = entry.block.update(work.time, other, entry.xc, entry.xd)
                        xc = entry.block.reset(work.time, other, entry.xc, entry.xd)
                    jumped = entry.xc.size and np.any((xc != entry.xc) & entry.live)
                    if jumped or not np.array_equal(xd, entry.xd):
                        raise LinearizationError(
                            "輸入有極小的變化時，模組的內部狀態會立即改變，"
                            "例如正好在切換點，或會記住前一次的輸入",
                            fix="改變工作點，使它明確在切換點的一側；"
                            "或把輸入與輸出選在這個模組以外的部分",
                            block=entry.block.name,
                        )

    def _remarks(
        self,
        relevant: set[_Entry],
        entries: list[_Entry],
        moving: list[_Entry],
        chain: _Chain,
        parts: list[np.ndarray],
    ) -> None:
        work = self.work
        others = [e for e in work.entries if e.size and e not in relevant]
        if others:
            self.notes.append(f"{_names(others)}的狀態不影響選擇的輸出，沒有列入，穩定性也不包含它")
        still = [e for e in entries if e.size and e not in moving]
        if still:
            self.notes.append(f"{_names(still)}的狀態在工作點不會改變，視為常數")
        used = self.used.intersection(i for e in entries for i in e.step.sources)
        blocked = [i for i in work.fixed if i in used and i not in self.inputs]
        if blocked:
            listed = _joined([f"「{work.plan.signals[i].label}」" for i in blocked])
            self.notes.append(f"{listed}在工作點另外指定了數值，視為固定，經過它的迴路是斷開的")
        dead = [e for e in entries if self._insensitive(e, chain)]
        if dead:
            self.notes.append(
                f"{_names(dead)}的輸出在工作點附近不隨輸入改變，例如已經飽和或在死區內"
            )
        drifting = []
        for k, entry in enumerate(entries):
            if entry in moving:
                change = np.abs(work.change(entry))
                if np.any(change > _DRIFTING * chain.rate_sizes[k]):
                    drifting.append(entry)
        if drifting:
            self.notes.append(
                f"工作點不是平衡點，{_names(drifting)}的狀態仍在改變；"
                "線性系統只描述當時附近的短暫變化，不適合用來判斷長時間的穩定性"
            )
        reachable = parts[1].any(axis=0) | parts[3].any(axis=0)
        if not reachable.all():
            names = self._signal_names(self.inputs)
            listed = _joined([f"「{n}」" for n, ok in zip(names, reachable, strict=True) if not ok])
            self.notes.append(f"輸入{listed}在工作點附近不影響任何狀態與輸出")

    def _insensitive(self, entry: _Entry, chain: _Chain) -> bool:
        """輸入會改變，輸出卻完全不變的模組。"""
        if entry.size or not entry.step.outputs:
            return False
        varied = {
            i
            for i in entry.step.sources
            if i in self.inputs
            or (i not in self.work.fixed and i in chain.signals and chain.signals[i].any())
        }
        return any(
            varied.intersection(entry.sources_of(entry.step.outputs[group.outputs[0]]))
            and not any(chain.signals[entry.step.outputs[k]].any() for k in group.outputs)
            for group in entry.block.output_groups
        )

    def _signal_names(self, chosen: list[int]) -> tuple[str, ...]:
        names = []
        for i in chosen:
            signal = self.work.plan.signals[i]
            if signal.shape == ():
                names.append(signal.label)
            else:
                names += [
                    f"{signal.label}[{', '.join(map(str, at))}]" for at in np.ndindex(signal.shape)
                ]
        return tuple(names)


def _joined_values(values: list[Any]) -> np.ndarray:
    result = np.concatenate([np.zeros(0), *(np.ravel(v).astype(float) for v in values)])
    result.flags.writeable = False
    return result


# --- 平衡點 ---


class _Search:
    """以牛頓法求解，斜率由 ``_chain`` 提供；不能使差距縮小時逐步加上阻尼。"""

    def __init__(
        self,
        work: _Evaluator,
        inputs: Mapping[SignalKey, Any],
        free: Mapping[SignalKey, Any],
        outputs: Mapping[SignalKey, Any],
        states: Mapping[str, Any],
    ) -> None:
        self.work = work
        for key, value in [*inputs.items(), *free.items()]:
            i = work.find(key)
            if i in work.fixed:
                raise LinearizationError(
                    f"訊號「{work.plan.signals[i].label}」指定了兩次",
                    fix="「固定為」與「由程式決定」只能選擇一種",
                )
            work.fixed[i] = self._filled(i, value)
        self.free = [work.find(key) for key in free]
        self.targets = {
            work.find(key): None if value is None else self._filled(work.find(key), value)
            for key, value in outputs.items()
        }
        if wrong := [i for i, v in self.targets.items() if v is not None and i in work.fixed]:
            raise LinearizationError(
                f"訊號「{work.plan.signals[wrong[0]].label}」同時是取代的訊號與希望達到的訊號",
                fix="「希望達到」的訊號不能同時固定或由程式決定；要固定它時，只使用「固定為」",
            )
        if self.targets:
            chosen, _ = _upstream(work, self.targets, set(work.fixed))
        else:  # 輸出已被取代的模組不再有作用
            chosen = {
                e
                for e in work.entries
                if not e.step.outputs or not set(e.step.outputs) <= set(work.fixed)
            }
        self.entries = [e for e in work.entries if e in chosen]
        if timed := [e for e in self.entries if e.timed]:
            raise LinearizationError(
                "模組自行決定更新的時刻，無法直接計算平衡點",
                fix="改以模擬到穩定之後的時刻當成工作點",
                block=timed[0].block.name,
            )
        self._start(states)
        self.largest: Any = 0.0  # 求解過程中，計算各列差距時各項最大的大小
        count = sum(e.size for e in self.entries)
        if count > MAX_UNKNOWNS:
            raise LinearizationError(
                f"有 {count} 個狀態，超過上限 {MAX_UNKNOWNS} 個",
                fix="以「希望達到」或「只算相關部分」選擇需要的訊號，"
                "或改以模擬到穩定之後的時刻當成工作點",
            )

    def _filled(self, i: int, value: Any) -> Any:
        signal = self.work.plan.signals[i]
        try:
            array = np.asarray(value, dtype=np.float64)
            array = np.array(np.broadcast_to(array, signal.shape))
        except (TypeError, ValueError):
            array = np.array(np.nan)
        if array.shape != signal.shape or not np.isfinite(array).all():
            raise LinearizationError(
                f"訊號「{signal.label}」的數值 {value!r} 不合規定",
                fix=f"填入有限的數值；這個訊號是{describe_shape(signal.shape)}",
            )
        array.flags.writeable = False
        return array[()]

    def _start(self, states: Mapping[str, Any]) -> None:
        for key, value in states.items():
            found = [e for e in self.work.entries if key in (e.block.name, e.step.block_id)]
            if len(found) != 1 or not found[0].size:
                names = "、".join(e.block.name for e in self.work.entries if e.size)
                raise LinearizationError(
                    f"沒有名稱或識別碼是「{key}」、而且有狀態的模組",
                    fix=f"有狀態的模組：{names or '（無）'}",
                )
            entry = found[0]
            try:
                x = np.array(np.broadcast_to(np.asarray(value, float).ravel(), entry.size))
            except (TypeError, ValueError):
                x = np.array([np.nan])
            if not np.isfinite(x).all():
                raise LinearizationError(
                    f"狀態的起始值 {value!r} 不合規定",
                    fix=f"填入 {entry.size} 個有限的數值，或一個數值套用到全部",
                    block=entry.block.name,
                )
            entry.xc, entry.xd = entry.split(x)

    def run(self) -> OperatingPoint:
        work = self.work
        work.compute(work.entries)
        for _ in range(_ROUNDS):
            work.settle(self.entries)
            work.compute(work.entries)
            undetermined = self._solve()
            try:
                changed = work.settle(self.entries)
            except SignalError as error:  # 起始值可以使用，但計算過程離開了可用的範圍
                raise LinearizationError(
                    f"找不到平衡點：計算到的狀態不能使用，{error.reason}",
                    fix=f"改變起始值或輸入；{error.fix}",
                    block=error.block,
                ) from error
            if not changed:
                break
            work.compute(work.entries)
        else:
            raise LinearizationError(
                "找不到平衡點：模組在不同的狀態之間來回切換，例如遲滯開關或上下限",
                fix="改變起始值或輸入；持續振盪的系統改以模擬到某個時刻的狀態當成工作點",
            )
        self._confirm()
        return OperatingPoint(
            work.time,
            MappingProxyType({e.step.block_id: BlockState(e.xc, e.xd) for e in work.entries}),
            MappingProxyType({ref: work.raw[i] for ref, i in work.position.items()}),
            MappingProxyType({work.plan.signals[i].ref: v for i, v in work.fixed.items()}),
            tuple(self._notes(undetermined)),
            work.labels,
        )

    # --- 求解 ---

    def _unknowns(self, moving: list[_Entry]) -> np.ndarray:
        return _joined_values(
            [*(e.x[e.live] for e in moving), *(self.work.fixed[i] for i in self.free)]
        )

    def _place(self, moving: list[_Entry], z: np.ndarray) -> None:
        work = self.work
        start = 0
        for entry in moving:
            x = entry.x.copy()
            count = int(entry.live.sum())
            x[entry.live] = z[start : start + count]
            entry.xc, entry.xd = entry.split(x)
            start += count
        for i in self.free:
            shape = work.plan.signals[i].shape
            stop = start + int(np.prod(shape, dtype=int))
            work.fixed[i] = z[start:stop].copy().reshape(shape)[()]
            start = stop
        work.compute(self.entries)

    def _residual(self) -> np.ndarray:
        """全部狀態的變化，以及和希望達到的數值相差多少。"""
        work = self.work
        rates = [work.change(e) for e in self.entries if e.size]
        gaps = [np.ravel(work.raw[i]) - np.ravel(v) for i, v in self._wanted()]
        return np.concatenate([np.zeros(0), *rates, *gaps])

    def _wanted(self) -> list[tuple[int, Any]]:
        return [(i, v) for i, v in self.targets.items() if v is not None]

    def _slopes(self) -> tuple[np.ndarray, np.ndarray, list[_Entry]]:
        """差距對各個未知數的斜率，以及各列計算時的大小。"""
        chain, moving = _chain(self.work, self.entries, self.free, strict=False)
        n = sum(int(e.live.sum()) for e in moving)
        width = n + sum(np.size(self.work.fixed[i]) for i in self.free)
        rows, sizes = [np.zeros((0, width))], [np.zeros(0)]
        for k, entry in enumerate(self.entries):
            if not entry.size:
                continue
            row = chain.rates[k].copy()
            if entry in moving and not entry.continuous:
                row[:, entry.part] -= np.eye(entry.size)
            rows.append(row)
            sizes.append(chain.rate_sizes[k])
        for i, value in self._wanted():
            rows.append(chain.signals[i])
            sizes.append(chain.sizes[i] + np.abs(np.ravel(value)))
        return np.nan_to_num(np.vstack(rows)), np.nan_to_num(np.concatenate(sizes)), moving

    @np.errstate(all="ignore")
    def _solve(self) -> list[str]:
        """由目前的位置開始求解，傳回不能由條件決定的狀態。"""
        r = self._residual()
        if not np.isfinite(r).all():
            raise LinearizationError(
                "由起始值算出的變化率是無限大或 NaN",
                fix="指定合理的狀態起始值，並檢查輸入是否除以零或超出定義域",
            )
        seen = np.zeros(0)  # 求解過程中，各個未知數最大的大小
        for _ in range(_ITERATIONS):
            matrix, sizes, moving = self._slopes()
            self.largest = np.maximum(self.largest, sizes)
            z = self._unknowns(moving)
            seen = np.maximum(seen, np.abs(z)) if seen.size == z.size else np.abs(z)
            if not z.size or (np.abs(r) <= _VANISHED * self.largest).all():
                break
            damping = 0.0
            for _ in range(40):
                step, weight = _step(matrix, r, sizes, z, damping)
                self._place(moving, z + step)
                found = self._residual()
                if np.isfinite(found).all() and _length(found * weight) < _length(r * weight):
                    break
                damping = max(1e-8, damping * 10)
            else:
                self._place(moving, z)
                break
            r = found
        else:
            matrix, sizes, moving = self._slopes()
        self._clear(moving, r, seen)
        return self._undetermined(matrix, sizes, moving)

    def _clear(self, moving: list[_Entry], r: np.ndarray, seen: np.ndarray) -> None:
        """把只剩下捨入誤差的未知數改成 0；差距因此變大時保留原本的數值。"""
        z = self._unknowns(moving)
        if seen.size != z.size:
            return
        small = (z != 0) & (np.abs(z) <= _BALANCED * seen)
        if not small.any():
            return
        self._place(moving, np.where(small, 0.0, z))
        if not (np.abs(self._residual()) <= np.abs(r)).all():
            self._place(moving, z)

    def _undetermined(
        self, matrix: np.ndarray, sizes: np.ndarray, moving: list[_Entry]
    ) -> list[str]:
        if not matrix.shape[1]:
            return []
        scaled, _, columns = _scaled(matrix, np.zeros(len(matrix)))
        _, s, vh = np.linalg.svd(scaled)
        rank = int((s > 1e-9 * max(1.0, *s, 0.0)).sum()) if s.size else 0
        loose = np.abs(vh[rank:] * columns).max(axis=0, initial=0) > 1e-6 * columns
        names = [name for e in moving for name in e.live_names()]
        for i in self.free:
            names += [self.work.plan.signals[i].label] * np.size(self.work.fixed[i])
        return [n for n, free in zip(names, loose, strict=True) if free]

    def _confirm(self) -> None:
        r = self._residual()
        _, sizes, _ = self._slopes()
        # 例如 sin(π) 的捨入誤差是 1e-16，正弦本身也只有 1e-16，須和求解過程中的大小相比
        wrong = ~(np.abs(r) <= np.maximum(_BALANCED * sizes, _ROUNDING * self.largest))
        if not wrong.any():
            return
        names = [
            f"「{name}」" + ("的變化率" if e.continuous else "每次取樣的變化")
            for e in self.entries
            if e.size
            for name in e.names()
        ]
        for i, value in self._wanted():
            label = self.work.plan.signals[i].label
            names += [f"「{label}」和希望的數值相差"] * np.size(value)
        listed = _joined([f"{names[k]} {r[k]:.4g}" for k in np.flatnonzero(wrong)])
        raise LinearizationError(
            f"找不到平衡點，這些差距無法成為 0：{listed}",
            fix="確認在這些輸入下有可能平衡，例如沒有輸入一直固定的積分；"
            "指定較接近的狀態起始值，或把輸入改成「由程式決定」。"
            "只需要部分模組平衡時，把相關的訊號設為「希望達到」或「只算相關部分」",
        )

    def _notes(self, undetermined: list[str]) -> list[str]:
        notes = []
        if undetermined:
            listed = _joined([f"「{n}」" for n in undetermined])
            notes.append(f"平衡點不只一個：{listed}不能由條件決定，結果和起始值有關")
        left = [e for e in self.work.entries if e.size and e not in self.entries]
        if left:
            notes.append(f"沒有處理{_names(left)}：輸出已被取代，或不影響選擇的訊號")
        sources = [e for e in self.entries if self._varies(e)]
        if sources:
            notes.append(f"{_names(sources)}會隨時間改變，使用 {self.work.time:g} 秒時的數值")
        return notes

    def _varies(self, entry: _Entry) -> bool:
        """沒有輸入的模組，輸出是否隨時間改變。"""
        step = entry.step
        if step.sample_time.mode == "constant" or entry.xd.size or entry.xc.size:
            return False
        if entry.block.input_ports or all(i in self.work.fixed for i in step.outputs):
            return False
        now = self.work.time
        for t in (now + 0.137, now + 1.71, now + 23.9, now + 1e4):
            values = entry.block.outputs(t, (), entry.xc, entry.xd)
            for i, value in zip(step.outputs, values, strict=True):
                if not np.array_equal(value, self.work.raw[i]):
                    return True
        return False


def _length(values: np.ndarray) -> float:
    return float(np.sqrt(np.square(values).sum()))


def _scaled(matrix: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """調整各列與各行的大小，結果不受單位影響。"""
    rows = np.maximum(np.abs(matrix).max(axis=1, initial=0), 0.0)
    rows = np.where(rows > 0, rows, np.where(sizes > 0, sizes, 1.0))
    scaled = matrix / rows[:, None]
    columns = np.abs(scaled).max(axis=0, initial=0)
    columns = np.where(columns > 0, columns, 1.0)
    return scaled / columns, rows, columns


def _step(
    matrix: np.ndarray, r: np.ndarray, sizes: np.ndarray, z: np.ndarray, damping: float
) -> tuple[np.ndarray, np.ndarray]:
    """使差距縮小的一步，以及比較前後差距時各列的權重。不能由條件決定的方向不移動。"""
    scaled, rows, columns = _scaled(matrix, sizes)
    target = -r / rows
    if damping:
        scaled = np.vstack([scaled, np.sqrt(damping) * np.eye(z.size)])
        target = np.concatenate([target, np.zeros(z.size)])
    found = np.linalg.lstsq(scaled, target, rcond=1e-12)[0]
    step = found / columns
    # 最後一項是這一步在各列能造成的改變。少了它，原本剛好是 0 的列（例如位置的變化率，也就是速度）
    # 沒有可以比較的大小，只要略微離開 0 就會被當成變差，因此一步都不能前進
    reach = _length(found) * rows
    weight = sizes + np.abs(matrix) @ np.abs(step) + EPSILON * np.abs(r) + reach
    return step, 1 / np.where(weight > 0, weight, 1.0)
