"""執行控制：在獨立執行緒執行模擬，可開始、暫停、單步、停止、調整倍速與參數，並支援斷點。"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from math import isfinite
from time import perf_counter
from typing import Any, Self

from labcontrol.engine.breakpoints import Breakpoint, Watch
from labcontrol.engine.simulation import Simulation, SimulationError

# 落後在這個時間（秒）以內時會趕上；超過的部分放棄，避免長時間落後之後突然快轉。
MAX_LAG = 0.25
# 實際倍速取最近這段時間（秒）的平均。
_WINDOW = 1.0
_SAMPLE_INTERVAL = 0.05
# 單次等待的上限（秒）；作業系統不接受太長的等待，醒來後會重新計算。
_LONGEST_WAIT = 3600.0


class RunState(Enum):
    """執行狀態。暫停的要求在目前這一步算完後生效，在那之前仍是 ``RUNNING``。"""

    IDLE = "尚未開始"
    RUNNING = "執行中"
    PAUSED = "已暫停"
    STOPPED = "已停止"  # 由使用者停止
    FINISHED = "已完成"  # 到達結束時間
    FAILED = "發生錯誤"

    @property
    def active(self) -> bool:
        return self in (RunState.RUNNING, RunState.PAUSED)


@dataclass(frozen=True)
class RunStatus:
    """某一刻的執行情形。

    ``speed`` 是要求的倍速（模擬秒數／實際秒數），None 表示不限速。``actual_speed`` 是最近約
    1 秒的實際倍速，沒有在連續執行或還量不到時為 None。``behind`` 表示計算追不上要求的倍速。
    ``hits`` 是在這個時刻觸發的斷點，時間前進後清除。
    """

    state: RunState
    time: float
    speed: float | None
    actual_speed: float | None
    behind: bool
    error: BaseException | None
    hits: tuple[Hashable, ...] = ()


class Pacer:
    """決定下一步要等多久，並量測實際倍速。時刻由呼叫者提供，本身不讀時鐘也不等待。"""

    def __init__(self, speed: float | None) -> None:
        self.speed = speed
        self.restart()

    def restart(self) -> None:
        """重新對時；開始、繼續與改變倍速時使用，暫停的時間因此不算落後。"""
        self._origin: tuple[float, float] | None = None  # 對齊的實際時刻與模擬時刻
        self._samples: deque[tuple[float, float]] = deque()
        self._limited: float | None = None  # 最近一次放棄落後時間的時刻

    def delay(self, now: float, time: float, following: float) -> float:
        """模擬在 ``time``、下一步到 ``following`` 時，還要等幾秒才計算；不必等時小於等於 0。"""
        samples = self._samples
        if not samples or now - samples[-1][0] >= _SAMPLE_INTERVAL and time > samples[-1][1]:
            samples.append((now, time))
            # 保留一筆較舊的，步長很長時才有兩筆可以計算。
            while len(samples) > 2 and now - samples[1][0] >= _WINDOW:
                samples.popleft()
        if self.speed is None:
            return 0.0
        if self._origin is None:
            self._origin = (now, time)
        # 由對齊點計算，等待的誤差不會累積。
        wall, start = self._origin
        ahead = wall + (following - start) / self.speed - now
        if ahead < -MAX_LAG:
            self._origin = (wall - ahead - MAX_LAG, start)
            self._limited = now
            return -MAX_LAG
        return ahead

    @property
    def actual_speed(self) -> float | None:
        if len(self._samples) < 2:
            return None
        (wall, time), (last_wall, last_time) = self._samples[0], self._samples[-1]
        return (last_time - time) / (last_wall - wall)

    def behind(self, now: float) -> bool:
        return self._limited is not None and now - self._limited < _WINDOW


@dataclass
class _Stage:
    """同一個模組等待套用的一批參數。``kept`` 是套用後至少要維持一步的參數名稱。

    已套用而還在等這一步算完時，``changes`` 是空的。
    """

    changes: dict[str, Any] = field(default_factory=dict)
    kept: set[str] = field(default_factory=set)


class Execution:
    """在獨立執行緒執行一個模擬。各方法可由任何執行緒呼叫，除了 ``stop`` 與 ``wait`` 都不等待。

    要求在主要時間步之間生效。``stop_time`` 為 None 時一直執行到停止為止。到達結束時間、停止或
    發生例外後，執行緒結束且模組都已釋放，紀錄仍可由 ``simulation.result`` 取得；之後可再開始。

    執行中讀取訊號使用 ``latest``，讀取波形使用 ``simulation.reader`` 或 ``simulation.result``。
    ``simulation`` 的其他部分只有在暫停或結束時才可以從其他執行緒使用，否則會取得不一致的資料。
    """

    def __init__(
        self,
        simulation: Simulation,
        stop_time: str | float | Fraction | None = None,
        *,
        speed: float | None = 1.0,
    ) -> None:
        self.simulation = simulation
        self._last = self._steps_until(stop_time)
        self._pacer = Pacer(_checked_speed(speed))
        # 以下資料都在取得這個鎖之後才能讀寫；計算時不持有鎖，因此讀取狀態不會被計算拖住。
        self._changed = threading.Condition()
        self._thread: threading.Thread | None = None
        self._state = RunState.IDLE
        self._time = 0.0
        self._error: BaseException | None = None
        self._pause = False
        self._stop = False
        self._steps = 0  # 還沒計算的單步數
        self._latest: tuple[float, tuple[Any, ...]] = (0.0, ())
        # 「模組識別碼 → 已檢查的參數」：正在套用的，以及等待套用的各批（依序，每批之間至少隔一步）。
        self._applying: dict[str, dict[str, Any]] = {}
        self._waiting: dict[str, list[_Stage]] = {}
        self._watches: dict[Hashable, Watch] = {}  # 斷點
        self._hits: tuple[Hashable, ...] = ()  # 在目前時刻觸發的斷點
        # 檢查參數可能較久，因此不持有上面的鎖；另以這個鎖確保各次調整依序檢查。
        self._tuning = threading.Lock()

    @property
    def status(self) -> RunStatus:
        with self._changed:
            pacer = self._pacer
            running = self._state is RunState.RUNNING and not self._pause
            return RunStatus(
                self._state,
                self._time,
                pacer.speed,
                pacer.actual_speed if running else None,
                running and pacer.behind(perf_counter()),
                self._error,
                self._hits,
            )

    @property
    def latest(self) -> tuple[float, tuple[Any, ...]]:
        """最近算完的時刻與該時刻的所有訊號，順序與 ``simulation.plan.signals`` 相同。

        還沒有算完時刻 0 時，訊號是空的。結束或發生例外後，保留最後一次的值。
        """
        with self._changed:
            return self._latest

    def params(self, block_id: str) -> dict[str, Any]:
        """模組目前的參數（SI），包含已接受但還沒有套用的調整。"""
        with self._changed:
            waiting = self._merged(block_id)
        return {**self.simulation.block(block_id).params, **waiting}

    def tune(self, block_id: str, changes: Mapping[str, Any], *, keep: bool = False) -> None:
        """調整參數，在主要時間步之間套用；同一次的變更一起生效。

        參數不合格時立即丟出錯誤，模擬不受影響。還沒套用之前再次調整時，只套用合併後的結果，
        因此連續拖動滑桿不會累積。暫停中也會套用並重算目前時刻的輸出，完成前狀態是 ``RUNNING``；
        尚未開始或已結束時，在下次開始之前套用。還沒計算的單步在套用之後才計算。

        ``keep`` 為 True 時，這次的值至少維持一個主要時間步，之後對相同參數的調整延到下一步才套用。
        按鈕使用這個選項，兩步之間按下又放開時模擬仍看得到。沒有在執行時不需要維持。
        """
        with self._tuning:
            with self._changed:
                waiting = self._merged(block_id)
            checked = self.simulation.check_tune(block_id, changes, waiting)
            with self._changed:
                stages = self._waiting.setdefault(block_id, [])
                if not stages or not stages[-1].kept.isdisjoint(checked):
                    stages.append(_Stage())
                stages[-1].changes.update(checked)
                if keep and self._state.active:
                    stages[-1].kept.update(checked)
                if self._state is RunState.PAUSED:
                    self._state = RunState.RUNNING
                self._changed.notify_all()

    def set_breakpoints(self, breakpoints: Mapping[Hashable, Breakpoint]) -> None:
        """換成這些斷點，任何狀態都可以使用；鍵由呼叫者決定，觸發後列在 ``RunStatus.hits``。

        每個主要時間步算完後檢查，因此停在條件成立後的第一個時刻，不會停在兩步之間；時刻 0 與
        調整參數後也會檢查。觸發時暫停，並放棄還沒計算的單步。內容沒有改變的斷點不重新開始判斷。
        新的斷點由下一次檢查開始，條件當時已經成立也會觸發。條件不適用於訊號時丟出錯誤，原有的斷點不變。
        """
        signals = self.simulation.plan.signals
        for item in breakpoints.values():
            item.condition.check(signals[item.index].port)
        with self._changed:
            old = self._watches
            self._watches = {
                key: old[key] if key in old and old[key].breakpoint == item else Watch(item)
                for key, item in breakpoints.items()
            }
            # 已移除或條件已改變的斷點，不再算是在這個時刻觸發。
            self._hits = tuple(k for k in self._hits if self._watches.get(k) is old[k])

    def start(self, *, paused: bool = False) -> None:
        """由時刻 0 開始；``paused`` 為 True 時算完時刻 0 就暫停，供單步執行。"""
        with self._changed:
            if self._state.active:
                raise SimulationError("模擬已經在執行", fix="先停止，或在暫停時選擇繼續")
            if self._thread is not None:
                self._thread.join()  # 狀態已是結束，執行緒不再需要鎖，很快就會離開
            self._time, self._error, self._latest = 0.0, None, (0.0, ())
            self._pause, self._stop, self._steps = paused, False, 0
            self._hits = ()
            for watch in self._watches.values():
                watch.restart()
            self._pacer.restart()
            # 計算卡住時（例如自訂程式碼的無窮迴圈）仍能關閉程式。
            thread = threading.Thread(target=self._work, name="LabControl 模擬", daemon=True)
            thread.start()
            self._thread, self._state = thread, RunState.RUNNING

    def pause(self) -> None:
        """目前這一步算完後暫停。已暫停或已結束時沒有影響。"""
        with self._changed:
            self._pause = True
            self._changed.notify_all()

    def resume(self) -> None:
        """由暫停處繼續，並放棄還沒計算的單步。執行中或已結束時沒有影響。"""
        with self._changed:
            if self._state.active and self._pause:
                self._pause, self._steps, self._state = False, 0, RunState.RUNNING
                self._pacer.restart()
                self._changed.notify_all()

    def step(self) -> None:
        """暫停時前進一次（``Simulation.advance``），不受倍速限制；連續呼叫會逐一計算。

        已結束時沒有影響，因此連續按下單步不會在到達結束時間後重新開始。
        """
        with self._changed:
            if not self._state.active:
                return
            if not self._pause:
                raise SimulationError("執行中不能單步", fix="先暫停")
            self._steps += 1
            self._state = RunState.RUNNING
            self._changed.notify_all()

    def set_speed(self, speed: float | None) -> None:
        """改變倍速，由目前的時刻起算；None 表示不限速。"""
        speed = _checked_speed(speed)
        with self._changed:
            self._pacer.speed = speed
            self._pacer.restart()
            self._changed.notify_all()

    def set_stop_time(self, stop_time: str | float | Fraction | None) -> None:
        """改變結束時間；None 表示一直執行到停止為止。

        執行中也可以改變。目前時刻已到達或超過新的結束時間時，這一步算完後就完成。
        """
        last = self._steps_until(stop_time)
        with self._changed:
            self._last = last
            self._changed.notify_all()

    def _steps_until(self, stop_time: str | float | Fraction | None) -> int | None:
        return None if stop_time is None else self.simulation.steps_until(stop_time)

    def stop(self, timeout: float | None = None) -> bool:
        """停止並等待執行緒結束；回傳是否已結束。

        目前這一步算完才會停止。超過 ``timeout`` 秒仍未結束時回傳 False，停止的要求仍然有效。
        """
        with self._changed:
            self._stop = True
            thread = self._thread
            self._changed.notify_all()
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def wait(self, timeout: float | None = None) -> bool:
        """等到暫停或結束；超過 ``timeout`` 秒時回傳 False。"""
        with self._changed:
            return self._changed.wait_for(lambda: self._state is not RunState.RUNNING, timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def _merged(self, block_id: str) -> dict[str, Any]:
        """還沒有反映在模組上的參數；須持有鎖。"""
        merged = dict(self._applying.get(block_id, {}))
        for stage in self._waiting.get(block_id, ()):
            merged.update(stage.changes)
        return merged

    # --- 以下在模擬的執行緒執行 ---

    def _work(self) -> None:
        error = None
        try:
            self._apply()
            self.simulation.start()
            while not isinstance(action := self._next(), RunState):
                action()
            outcome = action
            self.simulation.close()
        except BaseException as caught:  # 任何例外都要交給使用者，不可只結束執行緒
            outcome, error = RunState.FAILED, caught
            try:
                self.simulation.close()  # 套用參數失敗時，模組還沒有釋放
            except Exception as failure:
                error.add_note(f"結束模擬時另有錯誤：{failure!r}")
        with self._changed:
            self._applying = {}
            # 不會再有下一步：等待中的調整合併，下次開始時一起套用，按過的按鈕才不會重演。
            merged = {block_id: self._merged(block_id) for block_id in self._waiting}
            self._waiting = {b: [_Stage(changes)] for b, changes in merged.items() if changes}
            self._time = self.simulation.time
            self._state, self._error = outcome, error
            self._changed.notify_all()

    def _apply(self) -> None:
        with self._changed:
            self._applying = {b: stages[0].changes for b, stages in self._waiting.items()}
            for stages in self._waiting.values():
                stages[0] = _Stage(kept=stages[0].kept)
            self._waiting = {b: s for b, s in self._waiting.items() if s[0].kept}
        for block_id, changes in self._applying.items():
            self.simulation.tune(block_id, changes)

    def _next(self) -> Callable[[], None] | RunState:
        """等到有事可做時回傳要執行的動作；應結束時回傳結束的狀態。"""
        simulation = self.simulation
        with self._changed:
            self._applying = {}
            self._time = simulation.time
            self._latest = (self._time, simulation.signals)
            self._check_breakpoints()
            while True:
                if self._last is not None and simulation.step_count >= self._last:
                    return RunState.FINISHED
                if self._stop:
                    return RunState.STOPPED
                if self._waiting and any(s[0].changes for s in self._waiting.values()):
                    return self._apply
                if self._steps:
                    self._steps -= 1
                    return self._advance()
                if self._pause:
                    self._state = RunState.PAUSED
                    self._changed.notify_all()
                    self._changed.wait()
                    continue
                delay = self._pacer.delay(perf_counter(), self._time, simulation.next_time)
                if delay <= 0:
                    return self._advance()
                self._changed.wait(min(delay, _LONGEST_WAIT))

    def _check_breakpoints(self) -> None:
        """有斷點觸發時要求暫停；須持有鎖。"""
        values = self._latest[1]
        # 每一個都要檢查，才能記住各自目前是否成立。
        found = [key for key, w in self._watches.items() if w.hit(values[w.breakpoint.index])]
        if found:
            self._hits = tuple(dict.fromkeys((*self._hits, *found)))
            self._pause, self._steps = True, 0

    def _advance(self) -> Callable[[], None]:
        """前進一步的動作。已套用的參數在這一步都會用到，因此接著可以套用下一批；須持有鎖。"""
        if self._waiting:
            self._waiting = {b: stages[1:] for b, stages in self._waiting.items() if stages[1:]}
        self._hits = ()
        return self.simulation.advance


def _checked_speed(speed: float | None) -> float | None:
    if speed is None:
        return None
    if (
        isinstance(speed, bool)
        or not isinstance(speed, (int, float))
        or not (isfinite(speed) and speed > 0)
    ):
        raise SimulationError(
            f"倍速不合規定（{speed!r}）", fix="輸入大於 0 的數值，例如 1 或 0.5；不限速時用 None"
        )
    return float(speed)
