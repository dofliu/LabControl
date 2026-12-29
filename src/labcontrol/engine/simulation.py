"""模擬主迴圈：依執行計畫計算輸出、更新狀態並推進時間。"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from math import ceil, inf, isfinite, nextafter
from operator import itemgetter
from types import MappingProxyType, TracebackType
from typing import Any, Self

import numpy as np

from labcontrol.core.block import Block, BlockState, OutputGroup, Signals
from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.spec import exact_seconds
from labcontrol.engine.compiler import Plan, Signal, Step, common_divisor
from labcontrol.engine.recording import Recorder, RecordReader, Result
from labcontrol.engine.solvers import FIXED_STEP_SOLVERS, VARIABLE_STEP_SOLVERS

# 變步長在一個主要時間步內的上限，避免無止盡地計算。
MAX_SUBSTEPS = 100_000
MAX_EVENTS = 1000
# 尋找事件時，在求解器的每一步中檢查的位置（占該步的比例）。
_SAMPLES = (0.25, 0.5, 0.75, 1.0)
# 剛發生事件或剛開始時，另外檢查很靠近起點的位置，才不會漏掉緊接著的下一個事件。
_FIRST_SAMPLES = (*(2.0**-k for k in range(20, 2, -1)), *_SAMPLES)

_NOTHING: Mapping[str, Any] = MappingProxyType({})


class SimulationError(LabControlError):
    """模擬設定不合規定，或在目前的狀態不能執行該動作。"""


class DivergenceError(SimulationError):
    """狀態變成無限大或 NaN。"""


def check_options(step: str | float | Fraction, solver: str, rtol: float, atol: float) -> Fraction:
    """檢查和模型無關的模擬設定，回傳精確的步長。"""
    if solver not in FIXED_STEP_SOLVERS and solver not in VARIABLE_STEP_SOLVERS:
        names = "、".join([*FIXED_STEP_SOLVERS, *VARIABLE_STEP_SOLVERS])
        raise SimulationError(f"沒有求解器「{solver}」", fix=f"可用的求解器：{names}")
    if not (1e-13 <= rtol < 1 and 0 < atol and isfinite(atol)):
        raise SimulationError(
            f"容許誤差不合規定（相對 {rtol:g}、絕對 {atol:g}）",
            fix="相對誤差輸入 1e-13 以上、小於 1 的值，絕對誤差輸入大於 0 的值",
        )
    step = _seconds(step, "步長")
    if step <= 0:
        raise SimulationError("步長必須大於 0", fix="輸入大於 0 的秒數，例如 0.001")
    if float(step) == 0:
        raise SimulationError("步長太小，無法計算", fix="加大步長")
    return step


def count_steps(stop_time: str | float | Fraction, step: Fraction) -> int:
    """由時刻 0 到 ``stop_time`` 的步數；不是步長的整數倍時丟出錯誤。"""
    stop = _seconds(stop_time, "結束時間")
    count = stop / step
    if count.denominator != 1:
        raise SimulationError(
            f"結束時間 {float(stop):g} 秒不是步長 {float(step):g} 秒的整數倍",
            fix="調整結束時間或步長，使兩者可以整除",
        )
    return count.numerator


def check_periods(plan: Plan, step: Fraction) -> None:
    """離散模組的取樣週期與偏移都須是步長的整數倍。"""
    times = [(s, s.sample_time) for s in plan.steps if s.sample_time.period is not None]
    for item, time in times:
        wrong = [
            f"{what} {_text(value)} 秒"
            for what, value in (("取樣週期", time.period), ("取樣偏移", time.offset))
            if (value / step).denominator != 1
        ]
        if wrong:
            # 不大於目前步長、又能整除所有取樣時間的最大步長。
            base = common_divisor(*(x for _, t in times for x in (t.period, t.offset)))
            raise SimulationError(
                f"{'與'.join(wrong)}不是步長 {_text(step)} 秒的整數倍",
                fix=f"步長改為 {_text(base / ceil(base / step))} 秒，或調整取樣時間",
                block=item.block.name,
            )


class _Runner:
    """一個模組的執行資料。``feed`` 與 ``inputs`` 是輸入在訊號表中的位置。"""

    def __init__(
        self, step: Step, feed: tuple[int, ...], inputs: tuple[int, ...], h: Fraction
    ) -> None:
        self.block = step.block
        self.context = step.context
        time = step.sample_time
        self.mode = time.mode
        # 離散模組的取樣週期與偏移，以主要時間步的步數表示。
        self.rate = None if time.period is None else (int(time.period / h), int(time.offset / h))
        self.connect(feed, inputs)
        self.outputs = step.outputs
        self.compute = step.block.outputs
        # 計算輸出的單位；各輸出使用不同的輸入時分成幾次計算，否則就是自己。
        groups = step.block.output_groups
        self.parts = [_Part(self, group) for group in groups] if len(groups) > 1 else [self]
        self.part = slice(0, 0)  # 在整體連續狀態中的範圍
        self.xc = self.xd = np.zeros(0)
        self.has_update = type(step.block).update is not Block.update
        self.has_reset = type(step.block).reset is not Block.reset
        self.has_crossings = type(step.block).zero_crossings is not Block.zero_crossings
        self.has_jumps = type(step.block).next_jump is not Block.next_jump

    def connect(self, feed: tuple[int, ...], inputs: tuple[int, ...]) -> None:
        self.feed = feed
        self.inputs = inputs
        # 執行時每次試算都要用到的資料先整理好，減少迴圈內的查詢。
        self.take_feed = _taker(feed)
        self.take_inputs = _taker(inputs)

    def replace_input(self, i: int, new: int) -> None:
        """第 ``i`` 個輸入改由訊號表的 ``new`` 取得；不是直接饋通的輸入，計算輸出時仍然沒有值。"""
        old = self.inputs[i]
        for part in self.parts:
            if part is not self and part.feed[i] == old:
                part.connect((*part.feed[:i], new, *part.feed[i + 1 :]))
        feed = tuple(new if n == i and x == old else x for n, x in enumerate(self.feed))
        self.connect(feed, (*self.inputs[:i], new, *self.inputs[i + 1 :]))


class _Part:
    """``runner`` 的一組輸出，和 ``_Runner`` 一樣用來計算輸出；狀態仍屬於 ``runner``。

    ``feed`` 中不屬於這一組的輸入固定取得 None，模組誤用時會立即出錯。
    """

    def __init__(self, runner: _Runner, group: OutputGroup) -> None:
        self.runner = runner
        self.block = runner.block
        self.group = group
        self.outputs = tuple(runner.outputs[k] for k in group.outputs)
        self.mode, self.rate = runner.mode, runner.rate

    def connect(self, feed: tuple[int, ...]) -> None:
        self.feed = feed
        self.take_feed = _taker(feed)

    @property
    def xc(self) -> np.ndarray:
        return self.runner.xc

    @property
    def xd(self) -> np.ndarray:
        return self.runner.xd

    def compute(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        values = self.block.outputs(t, u, xc, xd)
        if len(values) != len(self.block.output_ports):
            raise _wrong_count(self.block, len(values))
        return [values[k] for k in self.group.outputs]


class Simulation:
    """以定步長或變步長求解器執行一份計畫。

    ``start`` 計算時刻 0 的輸出，``advance`` 前進一個主要時間步，兩者完成後 ``time`` 與
    ``signals`` 都是同一時刻的值。離散模組只在自己的取樣時刻計算，其他時刻保持前一次的輸出；
    取樣週期與偏移都須是步長的整數倍。發生例外時會先釋放所有模組再丟出，之後須重新 ``start``。

    使用變步長求解器時，``step`` 是主要時間步的最大間隔，求解器在其中自行決定步長，使誤差符合
    ``rtol`` 與 ``atol``。模組的零交越發生在主要時間步之間時，會在該時刻多停一次，
    因此 ``advance`` 可能停在步長的整數倍以外。定步長求解器不使用這兩個容許誤差，也不尋找零交越。

    計畫中的模組實例由模擬使用，同一份計畫不可同時給兩個模擬執行。
    """

    def __init__(
        self,
        plan: Plan,
        step: str | float | Fraction,
        solver: str = "rk4",
        *,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> None:
        self.plan = plan
        self.step = check_options(step, solver, rtol, atol)
        self._h = float(self.step)
        check_periods(plan, self.step)
        self._solve = FIXED_STEP_SOLVERS.get(solver)
        self._adaptive = VARIABLE_STEP_SOLVERS.get(solver)
        self._tolerances = {"rtol": float(rtol), "atol": float(atol)}

        # 訊號表：所有輸出訊號、未連接輸入的預設值，最後一格固定是 None。
        table: list[Any] = [None] * len(plan.signals)
        layout = []
        for item in plan.steps:
            inputs = []
            for source, default in zip(item.sources, item.defaults, strict=True):
                if source is None:
                    source = len(table)
                    table.append(default)
                inputs.append(source)
            layout.append((item, tuple(inputs)))
        nothing = len(table)
        table.append(None)
        self._table = table
        self._runners = [
            _Runner(
                item,
                tuple(
                    i if port.feedthrough else nothing
                    for i, port in zip(inputs, item.block.input_ports, strict=True)
                ),
                inputs,
                self.step,
            )
            for item, inputs in layout
        ]
        for runner in self._runners:
            for part in runner.parts:
                if part is not runner:
                    used = part.group.inputs
                    part.connect(
                        tuple(i if n in used else nothing for n, i in enumerate(runner.inputs))
                    )
        # 計算輸出的順序。沒有分組的模組，_parts 中的就是 _runners 中的同一個物件。
        self._parts = [self._runners[i].parts[k] for i, k in plan.order]
        self._recorders = [
            Recorder(item, plan, runner.rate)
            for item, runner in zip(plan.steps, self._runners, strict=True)
            if item.block.define_recording() is not None
        ]
        self._record_lock = threading.Lock()  # 寫入與讀取紀錄時持有，計算時不持有
        self._producers = {i: r for r in self._parts for i in r.outputs}
        self._constant = [r for r in self._parts if r.mode == "constant"]
        self._continuous_parts = [r for r in self._parts if r.mode == "continuous"]
        self._continuous = [r for r in self._runners if r.mode == "continuous"]
        # 離散模組只在取樣時刻改變，不需要尋找它們的零交越。
        self._watched = [r for r in self._continuous if r.has_crossings]
        self._jumping = [r for r in self._continuous if r.has_jumps]
        self._rates = list(dict.fromkeys(r.rate for r in self._runners if r.rate is not None))
        self._due_cache: dict[tuple[bool, ...], tuple[list[_Runner], list[_Runner | _Part]]] = {}
        self._checks = [
            (_plain_type(s), s.port, s.shape, s.port.kind.dtype, s.port.enum is not None)
            for s in plan.signals
        ]
        self._x = np.zeros(0)
        self._dynamic: list[_Runner] = []
        self._inner: list[_Runner | _Part] = []  # 步長中間的試算要計算的模組
        self._opened: list[_Runner] = []
        self._current: _Runner | _Part | None = None
        self._count = 0
        self._restart()
        self.running = False

    # --- 狀態 ---

    @property
    def time(self) -> float:
        return self._time(self._count) if self._event is None else self._event

    @property
    def step_count(self) -> int:
        """已完成的主要時間步數；停在零交越時，還沒走完的那一步不算。"""
        return self._count

    @property
    def fixed_step(self) -> bool:
        """是否使用定步長求解器；此時每次 ``advance`` 都前進一個步長。"""
        return self._solve is not None

    @property
    def next_time(self) -> float:
        """下一個主要時間步的時刻。"""
        return self._time(self._count + 1)

    @property
    def signals(self) -> tuple[Any, ...]:
        """目前時刻的所有訊號，順序與 ``plan.signals`` 相同。陣列不可修改。"""
        self._require_running()
        return tuple(self._table[: len(self.plan.signals)])

    @property
    def states(self) -> dict[str, BlockState]:
        """目前時刻各模組的狀態，以識別碼查詢；到達取樣時刻的離散狀態還沒有更新。"""
        self._require_running()
        pairs = zip(self.plan.steps, self._runners, strict=True)
        return {step.block_id: BlockState(r.xc, r.xd) for step, r in pairs}

    @property
    def result(self) -> Result:
        """到目前時刻的紀錄。結束或發生例外後仍可取得，重新 ``start`` 時清除。

        可由其他執行緒讀取，但每次都複製全部資料，複製期間模擬會等待；即時顯示使用 ``reader``。
        """
        with self._record_lock:
            return Result(tuple(r.snapshot() for r in self._recorders))

    def reader(self, block_id: str) -> RecordReader:
        """逐次讀取一個記錄模組新增的資料，可由其他執行緒使用。"""
        recorder = next((r for r in self._recorders if r.block_id == block_id), None)
        if recorder is None:
            name = self._step(block_id).block.name
            raise SimulationError(
                "這個模組不記錄資料", fix="改用示波器資料或記錄到工作區模組", block=name
            )
        return RecordReader(recorder, self._record_lock)

    # --- 執行 ---

    def start(self) -> None:
        """由時刻 0 開始；執行中呼叫會先結束原本的模擬。"""
        self.close()
        self._count = 0
        self._restart()
        with self._record_lock:
            for recorder in self._recorders:
                recorder.clear()
        self._compute(self._start)
        self.running = True
        self._record()

    def advance(self) -> None:
        """前進一個主要時間步；變步長求解器遇到零交越時，先停在該時刻。"""
        self._require_running()
        self._compute(self._advance)
        self._record()

    def steps_until(self, stop_time: str | float | Fraction) -> int:
        """由時刻 0 到 ``stop_time`` 的主要時間步數；不是步長的整數倍時丟出錯誤。"""
        return count_steps(stop_time, self.step)

    def run(
        self,
        stop_time: str | float | Fraction,
        on_step: Callable[[Simulation], None] | None = None,
    ) -> None:
        """執行到 ``stop_time``；尚未開始時先開始。完成後可再呼叫以繼續往後執行。

        ``on_step`` 在每個主要時間步算完輸出後呼叫，包含開始的時刻與零交越的時刻；
        接續執行時，上次結束的時刻已經呼叫過，不再重複。
        """
        count = self.steps_until(stop_time)
        if count < (self._count if self.running else 0):
            raise SimulationError("結束時間早於目前時刻", fix="輸入較晚的時間，或重新開始模擬")

        def notify() -> None:
            if on_step is not None:
                self._guard(lambda: on_step(self))

        if not self.running:
            self.start()
            notify()
        while self.running and self._count < count:
            self.advance()
            notify()

    def block(self, block_id: str) -> Block:
        """執行用的模組；只供讀取規格與參數，調整請用 ``tune``。"""
        return self._step(block_id).block

    def supply(self, block_id: str, port: str) -> Callable[[Any], None]:
        """之後由外部提供這個輸入的值，不再使用原本的連線；回傳設定數值的函數。

        供硬體輸入使用，須在開始之前呼叫。模組在下一次計算時才使用新的值，因此要在 ``start``
        與 ``advance`` 之前設定。
        """
        block = self._step(block_id).block
        runner = next(r for r in self._runners if r.block is block)
        i = next(i for i, p in enumerate(block.input_ports) if p.name == port)
        new = len(self._table)
        self._table.append(None)
        runner.replace_input(i, new)

        def supply(value: Any) -> None:
            self._table[new] = value

        return supply

    def tune(self, block_id: str, changes: Mapping[str, Any]) -> None:
        """在主要時間步之間調整參數，並立即重算目前時刻的輸出。

        離散模組若不在取樣時刻，輸出維持不變，下一個取樣時刻才使用新的參數。
        不合格的調整會丟出錯誤，模擬不受影響。尚未開始時也可以調整，效果會保留到之後的執行。
        """
        self._step(block_id).block.tune(changes)
        if self.running:
            self._compute(self._retune)

    def check_tune(
        self, block_id: str, changes: Mapping[str, Any], pending: Mapping[str, Any] = _NOTHING
    ) -> dict[str, Any]:
        """檢查 ``tune`` 能否接受這些參數，不影響模擬；回傳換算成 SI 並複製過的值。

        ``pending`` 是已檢查過、但還沒有套用的參數。以另外建立的模組試算，因此可由其他執行緒呼叫。
        """
        block = self._step(block_id).block
        trial = type(block)(block.name, {**block.params, **pending})
        trial.tune(changes)
        return {name: trial.params[name] for name in changes}

    def close(self) -> None:
        """結束模擬並釋放所有模組；重複呼叫沒有影響。"""
        self.running = False
        opened, self._opened = self._opened, []
        errors = []
        for runner in reversed(opened):
            try:
                runner.block.terminate()
            except Exception as error:  # 一個模組失敗不可妨礙其他模組釋放資源
                error.add_note(f"發生在模組「{runner.block.name}」的 terminate")
                errors.append(error)
        if errors:
            raise errors[0] if len(errors) == 1 else ExceptionGroup("多個模組無法結束", errors)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    # --- 內部 ---

    def _step(self, block_id: str) -> Step:
        for step in self.plan.steps:
            if step.block_id == block_id:
                return step
        raise SimulationError(f"沒有識別碼為「{block_id}」的模組", fix="確認模組仍在模型中")

    def _time(self, count: int) -> float:
        # 整數相除只捨入一次，因此時刻不累積誤差。
        return count * self.step.numerator / self.step.denominator

    def _record(self) -> None:
        if not self._recorders:
            return
        time = self.time
        with self._record_lock:
            full = [
                r for r in self._recorders if r.write(self._count, self._event, time, self._table)
            ]
        for recorder in full:
            # 視為錯誤的警告也要先釋放模組，因此經過 _guard。
            self._guard(recorder.warn)

    def _restart(self) -> None:
        """清除變步長的紀錄；開始模擬時使用。"""
        self._event: float | None = None  # 停在零交越時的時刻，介於 _count 與下一個主要時間步之間
        self._events = 0  # 目前主要時間步內的事件數
        self._fresh = True  # 剛開始、剛發生事件或剛調整參數
        self._substep: float | None = None  # 求解器建議的下一步大小
        self._jump = -inf  # 下一次已知的跳變時刻；已經過去時重新查詢
        self._origin = ""  # 求解器試算中，訊號最先變成無限大或 NaN 的位置
        # 各零交越函數目前在哪一側（1、-1，未知為 0），以及各模組的函數個數。
        self._sides = np.zeros(0)
        self._crossing_sizes: list[int] = []
        self._resizable = False  # 剛調整參數，零交越函數的個數可以改變

    def _due_now(self) -> tuple[list[_Runner], list[_Runner | _Part]]:
        # 零交越的時刻不是取樣時刻，離散模組保持原本的輸出。
        if self._event is None:
            return self._due(self._count)
        return self._continuous, self._continuous_parts

    def _due(self, count: int) -> tuple[list[_Runner], list[_Runner | _Part]]:
        """這個主要時間步要計算的模組：所有連續模組與到達取樣時刻的離散模組。

        前者用於更新狀態，每個模組一次；後者用於計算輸出，依執行順序。
        """
        hits = tuple([count % period == offset for period, offset in self._rates])
        due = self._due_cache.get(hits)
        if due is None:  # 同樣的組合會反覆出現，只在第一次篩選
            rates = {rate for rate, hit in zip(self._rates, hits, strict=True) if hit}
            runners, parts = (
                [r for r in found if r.mode == "continuous" or r.rate in rates]
                for found in (self._runners, self._parts)
            )
            due = runners, parts
            self._due_cache[hits] = due
        return due

    def _require_running(self) -> None:
        if not self.running:
            raise SimulationError("模擬尚未開始或已經結束", fix="先開始模擬")

    def _compute(self, action: Callable[[], None]) -> None:
        # 發散由 _check_finite 說明，不需要 NumPy 另外警告。
        with np.errstate(all="ignore"):
            self._guard(action)

    def _guard(self, action: Callable[[], None]) -> None:
        """執行 ``action``；發生例外時註明模組、釋放所有模組，再丟出原本的例外。"""
        self._current = None
        try:
            action()
            self._current = None
        except BaseException as error:
            if self._current is not None and not isinstance(error, LabControlError):
                error.add_note(f"發生在模組「{self._current.block.name}」")
            try:
                self.close()
            except Exception as failure:
                error.add_note(f"結束模擬時另有錯誤：{failure!r}")
            raise

    def _start(self) -> None:
        parts = []
        size = 0
        for runner in self._runners:
            self._current = runner
            self._opened.append(runner)  # 先登記，初始化中途失敗也會釋放
            state = runner.block.initialize(runner.context)
            if runner.mode == "constant" and (state.continuous.size or state.discrete.size):
                raise SpecError(
                    "取樣時間是常值，但有狀態",
                    fix="取樣時間改用連續或離散",
                    block=runner.block.name,
                )
            if runner.mode == "discrete" and state.continuous.size:
                raise SpecError(
                    "以離散方式執行，但有連續狀態",
                    fix="取樣時間改用連續，或把狀態改成離散狀態",
                    block=runner.block.name,
                )
            runner.part = slice(size, size + state.continuous.size)
            size = runner.part.stop
            runner.xd = _frozen(state.discrete)
            parts.append(state.continuous)
        self._dynamic = [r for r in self._runners if r.part.stop > r.part.start]
        self._inner = self._needed_inside_step()
        self._set_state(np.concatenate([np.zeros(0), *parts]))
        # 所有模組都計算一次：偏移不為 0 的離散模組，以此作為第一個取樣時刻之前的輸出。
        self._outputs(self._parts, self._time(0))

    def _advance(self) -> None:
        t = self.time
        if self._apply_updates(self._due_now()[0], t):
            self._outputs(self._continuous_parts, t)
        following = self._time(self._count + 1)
        if self._adaptive is not None:
            reached = self._integrate(t, min(following, self._next_jump(t)))
            if reached < following:
                self._event = reached
                self._outputs(self._continuous_parts, reached)
                return
        elif self._dynamic:
            # 終點的試算屬於這一步，須使用終點跳變之前的輸入，因此取終點前一個浮點數。
            end = nextafter(following, t)
            initial = self._x
            x = self._solve(self._stage, t, end, self._h, initial, self._derivatives(t))
            if not np.isfinite(x).all():
                # 重算這一步以找出起因；平常不檢查每次試算，以免拖慢模擬。
                slope = self._traced_stage(t, initial.copy())
                self._solve(self._traced_stage, t, end, self._h, initial, slope)
                self._check_finite(x, following, origin=self._origin)
            self._set_state(x)
        self._event = None
        self._events = 0
        self._count += 1
        self._outputs(self._due(self._count)[1], following)

    def _retune(self) -> None:
        """重算目前時刻的輸出，包含平常不重算的常值模組；常值模組沒有輸入，可以先算。"""
        self._fresh, self._substep, self._jump = True, None, -inf
        self._resizable = True
        self._outputs(self._constant, self.time)
        self._outputs(self._due_now()[1], self.time)

    def _needed_inside_step(self) -> list[_Runner | _Part]:
        """算出微分與零交越函數所需的連續模組，依執行順序；其餘的到主要時間步才計算。"""
        watched = self._watched if self._adaptive is not None else []
        needed = {i for r in (*self._dynamic, *watched) for i in r.inputs}
        found = []
        for runner in reversed(self._continuous_parts):  # 由下游往上游，一次就能找齊
            if needed.intersection(runner.outputs):
                needed.update(runner.feed)
                found.append(runner)
        return found[::-1]

    # --- 變步長與零交越 ---

    def _next_jump(self, t: float) -> float:
        """``t`` 之後最早的已知跳變時刻。經過之前不必重新查詢。"""
        if self._jump <= t:
            self._jump = inf
            for runner in self._jumping:
                self._current = runner
                jump = runner.block.next_jump(t)
                if not jump > t:
                    raise SpecError(
                        f"next_jump 在 {t:g} 秒回傳 {jump:g}，沒有晚於目前時刻",
                        fix="回傳目前時刻之後的下一次跳變；沒有時回傳無限大",
                        block=runner.block.name,
                    )
                if jump < self._jump:
                    self._jump, self._jumper = float(jump), runner
        return self._jump

    def _integrate(self, t: float, end: float) -> float:
        """由 ``t`` 積分到 ``end`` 或第一個零交越，設定該時刻的狀態並回傳時刻。"""
        samples = _FIRST_SAMPLES if self._fresh else _SAMPLES
        self._fresh = False
        zero = self._arrange_sides(self._crossings(t)) if self._watched else None
        if zero is not None and not zero.size:
            zero = None  # 目前的參數不需要零交越，省去每一步的檢查
        for start, stop, state in self._substeps(t, end, inside=zero is not None):
            if zero is not None:
                event = self._find_event(start, stop, state, zero, samples)
                samples = _SAMPLES
                if event is not None:
                    self._set_state(state(event).copy())
                    return event
        self._set_state(state(end).copy())
        if end == self._jump:
            self._count_event(
                end, self._jumper, "縮小步長，或加長這個訊號的週期；也可以改用定步長求解器"
            )
        return end

    def _substeps(
        self, t: float, end: float, inside: bool
    ) -> Iterator[tuple[float, float, Callable[[float], np.ndarray]]]:
        """求解器走的每一步：起點、終點，以及其中任一時刻的狀態。

        ``inside`` 為 False 時，只能取終點的狀態。
        """
        initial = self._x
        if not self._dynamic:
            yield t, end, lambda _: initial
            return
        # 起點的微分不是有限值時，SciPy 無法決定步長。
        slope = self._derivatives(t)
        if not np.isfinite(slope).all():
            self._check_finite(slope, t, "狀態的微分", self._trace(slope))

        # 與定步長相同：終點的試算使用跳變之前的輸入。
        before_end = nextafter(end, t)

        def derivative(time: float, x: np.ndarray) -> np.ndarray:
            nonlocal slope
            slope = self._traced_stage(min(time, before_end), x.copy())
            self._current = None  # 之後的例外來自求解器，不是模組
            return slope

        self._current = None
        first = None if self._substep is None else min(self._substep, end - t)
        solver = None
        try:
            solver = self._adaptive(
                derivative, t, initial, end, first_step=first, **self._tolerances
            )
            for _ in range(MAX_SUBSTEPS):
                solver.step()
                if solver.status == "failed":
                    raise self._stuck(solver.t, slope)
                stop, x = solver.t, solver.y
                interpolate = solver.dense_output() if inside else None
                # 終點直接使用求解器的結果；內插值在終點會有捨入誤差。
                yield (
                    solver.t_old,
                    stop,
                    lambda time, stop=stop, x=x, at=interpolate: x if time == stop else at(time),
                )
                if solver.status == "finished":
                    self._substep = solver.h_abs
                    return
        except (ValueError, np.linalg.LinAlgError) as error:
            # 隱式求解器遇到無限大或 NaN 的雅可比矩陣時丟出；模組自己的例外照原樣丟出。
            if self._current is not None or isinstance(error, LabControlError):
                raise
            raise self._stuck(t if solver is None else solver.t, slope) from error
        raise SimulationError(
            f"計算到 {solver.t:g} 秒時，求解器在一個主要時間步內已走了 {MAX_SUBSTEPS} 步",
            fix="系統同時有很快與很慢的變化時改用 radau 求解器；也可以縮小步長或放寬容許誤差",
        )

    def _stuck(self, t: float, slope: np.ndarray) -> DivergenceError:
        size = np.where(np.isfinite(slope), np.abs(slope), np.inf)
        index = int(np.argmax(size))
        runner = next(r for r in self._dynamic if r.part.start <= index < r.part.stop)
        origin = "" if np.isfinite(slope).all() else self._origin
        return DivergenceError(
            f"計算到 {t:g} 秒時，求解器的步長已縮到最小，仍無法達到容許誤差；"
            f"此模組的狀態變化最快{origin}",
            fix="檢查參數、回授的正負號，以及輸入是否除以零；狀態可能在這個時刻趨近無限大",
            block=runner.block.name,
        )

    def _crossings(self, t: float) -> np.ndarray:
        """以目前的狀態與訊號計算所有零交越函數。"""
        values = []
        for runner in self._watched:
            self._current = runner
            value = runner.block.zero_crossings(t, self._inputs(runner), runner.xc, runner.xd)
            value = np.asarray(value, dtype=np.float64)
            if value.ndim != 1:
                raise SpecError(
                    f"zero_crossings 回傳的維度是 {value.shape}，應為一維",
                    fix="讓 zero_crossings 回傳一維陣列",
                    block=runner.block.name,
                )
            values.append(value)
        sizes = [v.size for v in values]
        if not self._crossing_sizes:
            self._crossing_sizes = sizes
            self._sides = np.zeros(sum(sizes))
        elif self._resizable and sizes != self._crossing_sizes:
            old = np.split(self._sides, np.cumsum(self._crossing_sizes)[:-1])
            kept = zip(old, sizes, strict=True)
            self._sides = np.concatenate([o if o.size == n else np.zeros(n) for o, n in kept])
            self._crossing_sizes = sizes
        self._resizable = False
        for runner, size, previous in zip(self._watched, sizes, self._crossing_sizes, strict=True):
            if size != previous:
                raise SpecError(
                    f"zero_crossings 回傳的個數在執行中由 {previous} 變成 {size}",
                    fix="固定回傳相同的個數；暫時不需要的函數回傳固定的非零值",
                    block=runner.block.name,
                )
        return np.concatenate(values)

    def _arrange_sides(self, values: np.ndarray) -> np.ndarray:
        """依目前的值更新 ``_sides``，回傳哪些值剛好為 0。

        為 0 的函數保留先前的紀錄：剛停在交越點時算在交越後的一側，退回原側才是新的事件。
        """
        known = (values != 0) & ~np.isnan(values)
        self._sides = np.where(known, np.sign(values), self._sides)
        return values == 0

    def _find_event(
        self,
        start: float,
        stop: float,
        state: Callable[[float], np.ndarray],
        zero: np.ndarray,
        samples: tuple[float, ...],
    ) -> float | None:
        """找出 ``start`` 之後第一次變號的時刻；沒有時回傳 None。

        回傳的時刻已經變號或剛好為 0，不會停在交越之前。``zero`` 標示從起點起一直為 0 的函數，
        它們停留在 0 不算事件；離開 0 後會就地更新。
        """
        sides = self._sides

        def changed(t: float) -> np.ndarray:
            self._set_state(state(t).copy())
            self._outputs(self._inner, t)
            values = self._crossings(t)
            hits = (values * sides < 0) | ((values == 0) & ~zero & (sides != 0))
            left = ~hits & (values != 0) & ~np.isnan(values)
            sides[left] = np.sign(values[left])
            zero[left] = False
            return hits

        before = start
        for ratio in samples:
            after = stop if ratio == 1 else start + ratio * (stop - start)
            if after <= before:
                continue
            hits = changed(after)
            if not hits.any():
                before = after
                continue
            width = 4 * np.spacing(after)
            if after == self._jump and (last := nextafter(after, before)) > before:
                # 變號多半由這次跳變引起；跳變前一刻還沒有變號時，不必再往回找。
                if (found := changed(last)).any():
                    after, hits = last, found
                else:
                    before = last
            while after - before > width:
                middle = before + (after - before) / 2
                if (found := changed(middle)).any():
                    after, hits = middle, found
                else:
                    before = middle
            owners = np.repeat(np.arange(len(self._watched)), self._crossing_sizes)
            self._count_event(
                after,
                self._watched[owners[np.argmax(hits)]],
                "加入遲滯模組或最短切換時間，讓系統不會來回切換；也可以改用定步長求解器",
            )
            sides[hits] *= -1
            return float(after)
        return None

    def _count_event(self, t: float, runner: _Runner, fix: str) -> None:
        """登記一次跳變或零交越；之後的積分重新決定步長。"""
        self._fresh, self._substep = True, None
        self._events += 1
        if self._events > MAX_EVENTS:
            raise SimulationError(
                f"{t:g} 秒附近，一個主要時間步內的切換超過 {MAX_EVENTS} 次",
                fix=fix,
                block=runner.block.name,
            )

    def _stage(self, t: float, x: np.ndarray) -> np.ndarray:
        """求解器在步長中間試算：由假設的狀態算出微分。"""
        self._set_state(x)
        self._outputs(self._inner, t)
        return self._derivatives(t)

    def _traced_stage(self, t: float, x: np.ndarray) -> np.ndarray:
        """與 ``_stage`` 相同，另外記下由有限的狀態算出無限大或 NaN 的起因。"""
        slope = self._stage(t, x)
        if not np.isfinite(slope).all() and np.isfinite(x).all():
            self._origin = self._trace(slope)
        return slope

    def _trace(self, slope: np.ndarray) -> str:
        """由第一個微分不是有限值的模組往上游找起因，回傳接在錯誤原因後面的說明。"""
        index = int(np.argmin(np.isfinite(slope)))
        runner = next(r for r in self._dynamic if r.part.start <= index < r.part.stop)
        return self._trace_inputs(runner)

    def _trace_inputs(self, runner: _Runner) -> str:
        """沿著不是有限值的訊號往上游走，直到輸入都是有限值的模組。"""

        def bad(positions: tuple[int, ...]) -> int | None:
            values = ((i, self._table[i]) for i in positions)
            return next((i for i, v in values if v is not None and not np.isfinite(v).all()), None)

        found, following = None, bad(runner.inputs)
        while following is not None:  # 直接饋通不會繞成一圈，因此一定會結束
            found = following
            following = bad(self._producers[found].feed)
        if found is None:
            return ""
        port = self.plan.signals[found].ref.port
        name = self._producers[found].block.name
        return f"。訊號最先在模組「{name}」的輸出「{port}」變成無限大或 NaN"

    def _set_state(self, x: np.ndarray) -> None:
        # 每次都是新的陣列，因此模組直接回傳狀態時，先前的訊號不會被改寫。
        self._x = _frozen(x)
        for runner in self._dynamic:
            runner.xc = x[runner.part]

    def _outputs(self, runners: list[_Runner | _Part], t: float) -> None:
        table, checks = self._table, self._checks
        for runner in runners:
            self._current = runner
            values = runner.compute(t, runner.take_feed(table), runner.xc, runner.xd)
            if len(values) != len(runner.outputs):
                raise _wrong_count(runner.block, len(values))
            for i, value in zip(runner.outputs, values, strict=True):
                plain, port, shape, dtype, enum = checks[i]
                # 大多數訊號是純量，只比較型別就能確認。
                if type(value) is not plain and (
                    enum
                    or getattr(value, "dtype", None) is not dtype
                    or value.shape != shape
                    or isinstance(value, np.ndarray) != bool(shape)
                ):
                    value = port.check(value, shape, runner.block.name)
                table[i] = value

    def _inputs(self, runner: _Runner) -> tuple[Any, ...]:
        return runner.take_inputs(self._table)

    def _derivatives(self, t: float) -> np.ndarray:
        result = np.empty(self._x.size)
        for runner in self._dynamic:
            self._current = runner
            value = runner.block.derivatives(t, self._inputs(runner), runner.xc, runner.xd)
            result[runner.part] = _checked_state(value, runner.xc.size, runner, "derivatives")
        return result

    def _apply_updates(self, due: list[_Runner], t: float) -> bool:
        """算出所有模組的新狀態後才一起寫入，結果不受執行順序影響。

        回傳連續模組的狀態是否改變。離散模組的新狀態到下一個取樣時刻才影響輸出。
        """
        discrete = []
        x = None
        for runner in due:
            if not (runner.has_update or runner.has_reset or runner.xd.size):
                continue
            self._current = runner
            block, u = runner.block, self._inputs(runner)
            if runner.has_update or runner.xd.size:
                value = block.update(t, u, runner.xc, runner.xd)
                if value is not runner.xd:
                    value = _checked_state(value, runner.xd.size, runner, "update").copy()
                    if not np.isfinite(value).all():
                        raise self._diverged(runner, t, "狀態", self._trace_inputs(runner))
                    discrete.append((runner, value))
            if runner.has_reset and runner.xc.size:
                value = block.reset(t, u, runner.xc, runner.xd)
                if value is not runner.xc:
                    value = _checked_state(value, runner.xc.size, runner, "reset")
                    if not np.isfinite(value).all():
                        raise self._diverged(runner, t, "狀態", self._trace_inputs(runner))
                    x = self._x.copy() if x is None else x
                    x[runner.part] = value
        for runner, value in discrete:
            runner.xd = _frozen(value)
        if x is not None:
            self._set_state(x)
        return x is not None or any(runner.mode == "continuous" for runner, _ in discrete)

    def _check_finite(self, x: np.ndarray, t: float, what: str = "狀態", origin: str = "") -> None:
        for runner in self._dynamic:
            if not np.isfinite(x[runner.part]).all():
                raise self._diverged(runner, t, what, origin)

    def _diverged(self, runner: _Runner, t: float, what: str, origin: str) -> DivergenceError:
        return DivergenceError(
            f"計算到 {t:g} 秒時，{what}變成無限大或 NaN{origin}",
            fix="先縮小步長；仍然發散時，檢查參數、回授的正負號，以及輸入是否除以零",
            block=runner.block.name,
        )


def _wrong_count(block: Block, count: int) -> SpecError:
    return SpecError(
        f"有 {len(block.output_ports)} 個輸出埠，但 outputs 回傳 {count} 個值",
        fix="每個輸出埠回傳一個值；只有一個輸出時也要用 tuple",
        block=block.name,
    )


def _taker(positions: tuple[int, ...]) -> Callable[[list[Any]], tuple[Any, ...]]:
    """由訊號表取出這些位置、組成 tuple 的函數。"""
    if not positions:
        return lambda table: ()
    if len(positions) == 1:
        (only,) = positions
        return lambda table: (table[only],)
    return itemgetter(*positions)


def _plain_type(signal: Signal) -> type | None:
    """數值與布林純量的型別；其他訊號還要檢查維度或成員，回傳 None。"""
    if signal.shape != () or signal.port.enum is not None:
        return None
    return signal.port.kind.dtype.type


def _seconds(value: str | float | Fraction, what: str) -> Fraction:
    try:
        return exact_seconds(value)
    except SpecError as error:
        raise SimulationError(f"{what}不合規定：{error.reason}", fix=error.fix) from None


def _text(seconds: Fraction) -> str:
    """能還原成同一個值的秒數文字；無法以小數精確表示時用分數。"""
    text = f"{float(seconds):.15g}"
    return text if Fraction(text) == seconds else str(seconds)


def _frozen(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _checked_state(value: Any, size: int, runner: _Runner, method: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise SpecError(
            f"{method} 回傳的維度是 {array.shape}，應為 {(size,)}",
            fix=f"讓 {method} 回傳與狀態大小相同的一維陣列",
            block=runner.block.name,
        )
    return array
