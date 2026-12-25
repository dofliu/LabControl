"""執行的時間安排：依倍速等待，或依固定的週期即時執行並量測。都不讀時鐘，也不等待。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import floor, inf, sqrt

# 落後在這個時間（秒）以內時會趕上；超過的部分放棄，避免長時間落後之後突然快轉。
MAX_LAG = 0.25
# 實際倍速取最近這段時間（秒）的平均。
_WINDOW = 1.0
_SAMPLE_INTERVAL = 0.05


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
        self._sample(now, time)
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

    def _sample(self, now: float, time: float) -> None:
        samples = self._samples
        if not samples or now - samples[-1][0] >= _SAMPLE_INTERVAL and time > samples[-1][1]:
            samples.append((now, time))
            # 保留一筆較舊的，步長很長時才有兩筆可以計算。
            while len(samples) > 2 and now - samples[1][0] >= _WINDOW:
                samples.popleft()

    @property
    def actual_speed(self) -> float | None:
        if len(self._samples) < 2:
            return None
        (wall, time), (last_wall, last_time) = self._samples[0], self._samples[-1]
        return (last_time - time) / (last_wall - wall)

    def behind(self, now: float) -> bool:
        return self._limited is not None and now - self._limited < _WINDOW


@dataclass(frozen=True)
class CycleStats:
    """即時執行的量測，時間單位都是秒；資料不足時為 None。

    週期是相鄰兩次開始的間隔，``jitter`` 是它的標準差；跨越暫停的間隔不算。``mean_work`` 與
    ``max_work`` 是每個週期讀取、送出命令與計算到下一個週期之前所花的時間。

    ``overruns`` 是逾時次數：到了下一次該開始的時刻還沒有完成。``skipped`` 是因此略過、沒有
    計算的週期數；模擬時間比實際時間慢 ``lag`` 秒。
    """

    period: float
    cycles: int = 0
    mean_period: float | None = None
    min_period: float | None = None
    max_period: float | None = None
    jitter: float | None = None
    mean_work: float | None = None
    max_work: float | None = None
    overruns: int = 0
    skipped: int = 0

    @property
    def lag(self) -> float:
        return self.skipped * self.period


class _Spread:
    """逐筆累計平均、標準差與範圍（Welford 演算法），不保留資料。"""

    def __init__(self) -> None:
        self.count = 0
        self.mean = self._squares = 0.0
        self.low, self.high = inf, -inf

    def add(self, value: float) -> None:
        self.count += 1
        change = value - self.mean
        self.mean += change / self.count
        self._squares += change * (value - self.mean)
        self.low, self.high = min(self.low, value), max(self.high, value)

    @property
    def deviation(self) -> float:
        return sqrt(self._squares / self.count)


class CycleTimer(Pacer):
    """依固定週期執行。預定的時刻是「起點 + 整數 × 週期」，等待的誤差不累積。

    落後時略過已經過去的時刻，不連續補算；相鄰兩次開始至少相隔半個週期，因此輸出不會突然
    連續改變。每個週期先後呼叫 ``begin`` 與 ``end``，``restart`` 之後以新的起點重新對時。
    中途重新對時的週期不列入工作時間與逾時，因為其中可能包含暫停。
    """

    def __init__(self, period: float) -> None:
        self.period = period
        self._cycles = self._overruns = self._skipped = 0
        self._periods, self._work = _Spread(), _Spread()
        self._begun: float | None = None  # 最近一次開始的時刻
        super().__init__(1.0)

    def restart(self) -> None:
        super().restart()
        self._start: float | None = None  # 起點
        self._next = 0  # 下一次預定的時刻，以週期數表示
        self._deadline: float | None = None  # 這一次應完成的時刻；重新對時後還沒開始時為 None

    def delay(self, now: float, time: float, following: float) -> float:
        self._sample(now, time)
        if self._start is not None:
            return self._start + self._next * self.period - now
        # 重新對時後立即開始，但仍和前一次相隔一個週期，避免很快暫停又繼續時太密。
        return 0.0 if self._begun is None else self._begun + self.period - now

    def begin(self, now: float) -> None:
        if self._start is None:
            self._start = now
        else:
            self._periods.add(now - self._begun)
        planned = self._next
        current = max(planned, floor((now - self._start) / self.period))
        self._deadline = self._start + (current + 1) * self.period
        self._next = current + 1
        if self._deadline - now < self.period / 2:
            self._next += 1
        skipped = self._next - planned - 1
        if skipped:
            self._skipped += skipped
            self._limited = now
        self._begun = now
        self._cycles += 1

    def end(self, now: float) -> None:
        if self._deadline is None:
            return
        self._work.add(now - self._begun)
        if now > self._deadline:
            self._overruns += 1

    @property
    def stats(self) -> CycleStats:
        periods, work = self._periods, self._work
        return CycleStats(
            self.period,
            self._cycles,
            *(
                (periods.mean, periods.low, periods.high, periods.deviation)
                if periods.count
                else (None,) * 4
            ),
            *((work.mean, work.high) if work.count else (None, None)),
            self._overruns,
            self._skipped,
        )
