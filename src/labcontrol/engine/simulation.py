"""模擬主迴圈：依執行計畫計算輸出、更新狀態並推進時間。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from fractions import Fraction
from math import ceil
from types import TracebackType
from typing import Any, Self

import numpy as np

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.spec import exact_seconds
from labcontrol.engine.compiler import Plan, Step, common_divisor
from labcontrol.engine.solvers import FIXED_STEP_SOLVERS


class SimulationError(LabControlError):
    """模擬設定不合規定，或在目前的狀態不能執行該動作。"""


class DivergenceError(SimulationError):
    """狀態變成無限大或 NaN。"""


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
        self.feed = feed
        self.inputs = inputs
        self.outputs = step.outputs
        self.part = slice(0, 0)  # 在整體連續狀態中的範圍
        self.xc = self.xd = np.zeros(0)
        self.has_update = type(step.block).update is not Block.update
        self.has_reset = type(step.block).reset is not Block.reset


class Simulation:
    """以固定步長執行一份計畫。

    ``start`` 計算時刻 0 的輸出，``advance`` 前進一個主要時間步，兩者完成後 ``time`` 與
    ``signals`` 都是同一時刻的值。離散模組只在自己的取樣時刻計算，其他時刻保持前一次的輸出；
    取樣週期與偏移都須是步長的整數倍。發生例外時會先釋放所有模組再丟出，之後須重新 ``start``。

    計畫中的模組實例由模擬使用，同一份計畫不可同時給兩個模擬執行。
    """

    def __init__(self, plan: Plan, step: str | float | Fraction, solver: str = "rk4") -> None:
        if solver not in FIXED_STEP_SOLVERS:
            raise SimulationError(
                f"沒有求解器「{solver}」", fix=f"可用的求解器：{'、'.join(FIXED_STEP_SOLVERS)}"
            )
        self.plan = plan
        self.step = _seconds(step, "步長")
        if self.step <= 0:
            raise SimulationError("步長必須大於 0", fix="輸入大於 0 的秒數，例如 0.001")
        self._h = float(self.step)
        if self._h == 0:
            raise SimulationError("步長太小，無法計算", fix="加大步長")
        self._check_periods()
        self._solve = FIXED_STEP_SOLVERS[solver]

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
        self._constant = [r for r in self._runners if r.mode == "constant"]
        self._continuous = [r for r in self._runners if r.mode == "continuous"]
        self._rates = list(dict.fromkeys(r.rate for r in self._runners if r.rate is not None))
        self._due_cache: dict[tuple[bool, ...], list[_Runner]] = {}
        self._checks = [
            (s.port, s.shape, s.port.kind.dtype, s.port.enum is not None) for s in plan.signals
        ]
        self._x = np.zeros(0)
        self._dynamic: list[_Runner] = []
        self._opened: list[_Runner] = []
        self._current: _Runner | None = None
        self._count = 0
        self.running = False

    # --- 狀態 ---

    @property
    def time(self) -> float:
        return self._time(self._count)

    @property
    def signals(self) -> tuple[Any, ...]:
        """目前時刻的所有訊號，順序與 ``plan.signals`` 相同。陣列不可修改。"""
        self._require_running()
        return tuple(self._table[: len(self.plan.signals)])

    # --- 執行 ---

    def start(self) -> None:
        """由時刻 0 開始；執行中呼叫會先結束原本的模擬。"""
        self.close()
        self._count = 0
        self._compute(self._start)
        self.running = True

    def advance(self) -> None:
        """前進一個主要時間步。"""
        self._require_running()
        self._compute(self._advance)

    def run(
        self,
        stop_time: str | float | Fraction,
        on_step: Callable[[Simulation], None] | None = None,
    ) -> None:
        """執行到 ``stop_time``；尚未開始時先開始。完成後可再呼叫以繼續往後執行。

        ``on_step`` 在每個主要時間步算完輸出後呼叫，包含開始的時刻；接續執行時，
        上次結束的時刻已經呼叫過，不再重複。
        """
        stop = _seconds(stop_time, "結束時間")
        count = stop / self.step
        if count.denominator != 1:
            raise SimulationError(
                f"結束時間 {float(stop):g} 秒不是步長 {self._h:g} 秒的整數倍",
                fix="調整結束時間或步長，使兩者可以整除",
            )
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

    def tune(self, block_id: str, changes: Mapping[str, Any]) -> None:
        """在主要時間步之間調整參數，並立即重算目前時刻的輸出。

        離散模組若不在取樣時刻，輸出維持不變，下一個取樣時刻才使用新的參數。
        不合格的調整會丟出錯誤，模擬不受影響。尚未開始時也可以調整，效果會保留到之後的執行。
        """
        block = next((s.block for s in self.plan.steps if s.block_id == block_id), None)
        if block is None:
            raise SimulationError(f"沒有識別碼為「{block_id}」的模組", fix="確認模組仍在模型中")
        block.tune(changes)
        if self.running:
            self._compute(self._retune)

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

    def _time(self, count: int) -> float:
        # 整數相除只捨入一次，因此時刻不累積誤差。
        return count * self.step.numerator / self.step.denominator

    def _check_periods(self) -> None:
        times = [(s, s.sample_time) for s in self.plan.steps if s.sample_time.period is not None]
        for item, time in times:
            wrong = [
                f"{what} {_text(value)} 秒"
                for what, value in (("取樣週期", time.period), ("取樣偏移", time.offset))
                if (value / self.step).denominator != 1
            ]
            if wrong:
                # 不大於目前步長、又能整除所有取樣時間的最大步長。
                base = common_divisor(*(x for _, t in times for x in (t.period, t.offset)))
                raise SimulationError(
                    f"{'與'.join(wrong)}不是步長 {_text(self.step)} 秒的整數倍",
                    fix=f"步長改為 {_text(base / ceil(base / self.step))} 秒，或調整取樣時間",
                    block=item.block.name,
                )

    def _due(self, count: int) -> list[_Runner]:
        """這個主要時間步要計算的模組，依執行順序：所有連續模組與到達取樣時刻的離散模組。"""
        hits = tuple([count % period == offset for period, offset in self._rates])
        due = self._due_cache.get(hits)
        if due is None:  # 同樣的組合會反覆出現，只在第一次篩選
            rates = {rate for rate, hit in zip(self._rates, hits, strict=True) if hit}
            due = [r for r in self._runners if r.mode == "continuous" or r.rate in rates]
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
        self._set_state(np.concatenate([np.zeros(0), *parts]))
        # 所有模組都計算一次：偏移不為 0 的離散模組，以此作為第一個取樣時刻之前的輸出。
        self._outputs(self._runners, self._time(0))

    def _advance(self) -> None:
        t = self._time(self._count)
        if self._apply_updates(self._due(self._count), t):
            self._outputs(self._continuous, t)
        following = self._time(self._count + 1)
        if self._dynamic:
            x = self._solve(self._stage, t, following, self._h, self._x, self._derivatives(t))
            self._check_finite(x, following)
            self._set_state(x)
        self._count += 1
        self._outputs(self._due(self._count), following)

    def _retune(self) -> None:
        """重算目前時刻的輸出，包含平常不重算的常值模組；常值模組沒有輸入，可以先算。"""
        t = self._time(self._count)
        self._outputs(self._constant, t)
        self._outputs(self._due(self._count), t)

    def _stage(self, t: float, x: np.ndarray) -> np.ndarray:
        """求解器在步長中間試算：由假設的狀態算出微分。"""
        self._set_state(x)
        self._outputs(self._continuous, t)
        return self._derivatives(t)

    def _set_state(self, x: np.ndarray) -> None:
        # 每次都是新的陣列，因此模組直接回傳狀態時，先前的訊號不會被改寫。
        self._x = _frozen(x)
        for runner in self._dynamic:
            runner.xc = x[runner.part]

    def _outputs(self, runners: list[_Runner], t: float) -> None:
        table, checks = self._table, self._checks
        for runner in runners:
            self._current = runner
            values = runner.block.outputs(
                t, tuple([table[i] for i in runner.feed]), runner.xc, runner.xd
            )
            if len(values) != len(runner.outputs):
                raise SpecError(
                    f"有 {len(runner.outputs)} 個輸出埠，但 outputs 回傳 {len(values)} 個值",
                    fix="每個輸出埠回傳一個值；只有一個輸出時也要用 tuple",
                    block=runner.block.name,
                )
            for i, value in zip(runner.outputs, values, strict=True):
                port, shape, dtype, enum = checks[i]
                if (
                    enum
                    or getattr(value, "dtype", None) is not dtype
                    or value.shape != shape
                    or isinstance(value, np.ndarray) != bool(shape)
                ):
                    value = port.check(value, shape, runner.block.name)
                table[i] = value

    def _inputs(self, runner: _Runner) -> tuple[Any, ...]:
        return tuple([self._table[i] for i in runner.inputs])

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
                    self._require_finite(value, runner, t)
                    discrete.append((runner, value))
            if runner.has_reset and runner.xc.size:
                value = block.reset(t, u, runner.xc, runner.xd)
                if value is not runner.xc:
                    value = _checked_state(value, runner.xc.size, runner, "reset")
                    self._require_finite(value, runner, t)
                    x = self._x.copy() if x is None else x
                    x[runner.part] = value
        for runner, value in discrete:
            runner.xd = _frozen(value)
        if x is not None:
            self._set_state(x)
        return x is not None or any(runner.mode == "continuous" for runner, _ in discrete)

    def _check_finite(self, x: np.ndarray, t: float) -> None:
        if not np.isfinite(x).all():
            for runner in self._dynamic:
                self._require_finite(x[runner.part], runner, t)

    def _require_finite(self, value: np.ndarray, runner: _Runner, t: float) -> None:
        if not np.isfinite(value).all():
            raise DivergenceError(
                f"計算到 {t:g} 秒時，狀態變成無限大或 NaN",
                fix="先縮小步長；仍然發散時，檢查參數、回授的正負號，以及輸入是否除以零",
                block=runner.block.name,
            )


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
