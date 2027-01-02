"""連續擷取：裝置以自己的時脈取樣，電腦分批取回並接成一段完整的資料。

取樣點的時刻由裝置實際的取樣率與編號計算，不是電腦收到的時刻，因此不受電腦的延遲影響。
資料遺失、不正確或裝置沒有回應時停止，並保留發生之前連續而正確的部分；不填補，也不跳過。

觸發由電腦在取回的資料中尋找，因此時刻準確到一個取樣點，也不需要裝置支援。
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import numpy as np

from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceStateError,
    DeviceTimeoutError,
    is_integer,
    is_number,
)

MAX_VALUES = 20_000_000
"""一次擷取最多的數值個數，所有通道合計；資料放在記憶體，這個數量約占 160 MB。"""

_POLL = 0.05  # 取回的間隔（秒）


class Edge(Enum):
    RISING = "上升"
    FALLING = "下降"


@dataclass(frozen=True)
class Trigger:
    """由一個通道越過 ``level`` 的時刻決定要保留哪一段資料。

    上升是由低於 ``level - hysteresis`` 變成不低於 ``level``，下降相反；開始時已經越過的不算。
    ``hysteresis`` 須大於雜訊的峰對峰值，否則雜訊會造成錯誤的觸發。數位通道不使用這兩項。

    ``before`` 是觸發之前保留的筆數，包含在總筆數中；取得這麼多筆之前的觸發不算。``wait`` 是
    最多等待幾秒，以裝置的取樣時脈計算，None 表示一直等到停止。
    """

    channel: str
    edge: Edge = Edge.RISING
    level: float = 0.0
    hysteresis: float = 0.0
    before: int = 0
    wait: float | None = None


@dataclass(frozen=True)
class Samples:
    """擷取到的資料。每個通道的筆數相同，中間沒有缺少；``values`` 是唯讀的。

    ``rate`` 是裝置實際的取樣率，可能和要求的 ``requested_rate`` 不同，因為裝置由自己的時脈分頻。
    ``problem`` 是提早結束的原因；使用者自行停止時是 None，但 ``complete`` 也是 False。
    使用觸發時，``before`` 是觸發那一筆的編號；還沒有觸發時是 None，也沒有資料。
    """

    device: str
    verification: str
    channels: tuple[ChannelSpec, ...]
    rate: float
    requested_rate: float
    requested_count: int
    values: Mapping[str, np.ndarray]
    problem: DeviceError | None = None
    trigger: Trigger | None = None
    before: int | None = 0

    def __len__(self) -> int:
        return len(self.values[self.channels[0].name])

    @property
    def complete(self) -> bool:
        return len(self) == self.requested_count

    @property
    def time(self) -> np.ndarray:
        """各筆的時刻（秒），第一筆是 0；使用觸發時，觸發的那一筆是 0，之前的是負值。"""
        return (np.arange(len(self)) - (self.before or 0)) / self.rate

    @property
    def notes(self) -> tuple[str, ...]:
        """使用資料前要知道的事。"""
        found = []
        if not math.isclose(self.rate, self.requested_rate, rel_tol=1e-9):
            found.append(f"要求 {self.requested_rate:.9g} Hz，裝置實際使用 {self.rate:.9g} Hz")
        if not self.complete:
            stopped = "提早停止" if self.before is not None else "還沒有觸發就停止"
            why = stopped if self.problem is None else self.problem.reason
            found.append(f"只有 {len(self)} 筆，要求 {self.requested_count} 筆：{why}")
        for channel in self.channels:
            if not channel.overrange:
                continue
            values = self.values[channel.name]
            beyond = np.count_nonzero((values < channel.minimum) | (values > channel.maximum))
            if beyond:
                found.append(
                    f"{channel.name} 有 {beyond} 筆超出標稱的範圍 {channel.minimum:g} 到"
                    f" {channel.maximum:g} {channel.unit}，可能已經飽和而不是實際的值"
                )
        return tuple(found)


class Acquisition:
    """一次擷取：取得 ``count`` 筆後自動停止。

    省略通道時使用裝置選用的全部輸入。反覆呼叫 ``poll`` 取回新的資料，或以 ``run`` 等到結束。
    呼叫的間隔須比裝置的緩衝區短，否則資料會遺失。``samples`` 與 ``stop`` 可以在其他執行緒
    使用。發生錯誤時 ``poll`` 與 ``run`` 都會丟出，之前的資料仍在 ``samples``。每個物件使用一次。

    指定 ``trigger`` 時，觸發之前的資料只保留需要的筆數；``examined`` 是已經檢查過幾筆。
    """

    def __init__(
        self,
        device: Device,
        rate: float,
        count: int,
        *names: str,
        trigger: Trigger | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        _check_count(device, count)
        self._device = device
        self._requested = rate
        self._count = int(count)
        self._names = names
        self._trigger = trigger
        self._search: _Search | None = None  # 等待觸發時才有
        self._before: int | None = 0 if trigger is None else None
        self.examined = 0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.RLock()
        self._channels: tuple[ChannelSpec, ...] = ()
        self._values: dict[str, np.ndarray] = {}
        self._rate = 0.0
        self._received = 0
        self._arrived = 0.0
        self._started = self._running = False
        self._problem: DeviceError | None = None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def samples(self) -> Samples:
        """目前為止的資料；之後再取回的不會改變它。"""
        with self._lock:
            if not self._started:
                raise self._state_error("還沒有開始擷取", "先呼叫 start")
            values = {}
            for name, array in self._values.items():
                part = array[: self._received]
                part.flags.writeable = False
                values[name] = part
            return Samples(
                self._device.name,
                self._device.verification_label(),
                self._channels,
                self._rate,
                float(self._requested),
                self._count,
                MappingProxyType(values),
                self._problem,
                self._trigger,
                self._before,
            )

    @property
    def span(self) -> tuple[float, float] | None:
        """等待觸發時，觸發的通道到目前為止的最小與最大值，用來選擇合適的準位。"""
        with self._lock:
            return None if self._search is None else self._search.span

    def start(self) -> None:
        with self._lock:
            if self._started:
                raise self._state_error("這次擷取已經開始過", "建立新的 Acquisition")
            channels = self._device.acquisition_channels(*self._names)
            self._search = _prepare(
                self._device, self._requested, self._count, channels, self._trigger
            )
            self._values = {c.name: np.empty(self._count, _dtype(c)) for c in channels}
            self._rate = self._device.start_acquisition(
                self._requested, *(c.name for c in channels)
            )
            self._channels = channels
            self._arrived = self._clock()
            self._started = self._running = True

    def poll(self) -> int:
        """取回目前已有的資料，傳回新增的筆數；不等待。已經結束時是 0。"""
        with self._lock:
            if not self._started:
                raise self._state_error("還沒有開始擷取", "先呼叫 start")
            if not self._running:
                return 0
            try:
                added = self._receive()
            except BaseException as error:
                self._problem = (
                    error
                    if isinstance(error, DeviceError)
                    else DeviceError(
                        f"取回資料時發生未預期的錯誤（{type(error).__name__}）",
                        fix="回報驅動的問題",
                        device=self._device.name,
                    )
                )
                # 停止時的錯誤不蓋掉真正的原因。
                with contextlib.suppress(Exception):
                    self._finish()
                raise
            if self._received == self._count:
                self._finish()
            return added

    def stop(self) -> None:
        """提早停止，保留已取得的資料；已經結束時沒有作用。"""
        with self._lock:
            if self._running:
                self._finish()

    def run(self, progress: Callable[[int], None] | None = None) -> Samples:
        """取回資料直到結束；還沒開始時先開始。``progress`` 收到目前的筆數。"""
        if not self._started:
            self.start()
        try:
            while self._running:
                if self.poll() and progress is not None:
                    progress(self._received)
                if self._running:
                    self._sleep(_POLL)
        finally:
            self.stop()  # 例如按下 Ctrl+C，或 progress 發生錯誤
        return self.samples

    def _receive(self) -> int:
        batch = self._device.fetch()
        values, fresh = batch.values, len(batch)
        self.examined += fresh
        if self._search is not None:
            values = self._search.look(values)
            if values is not None:
                self._before, self._search = self._trigger.before, None
        added = 0
        if values is not None:
            added = min(len(next(iter(values.values()))), self._count - self._received)
        end = self._received + added
        for name, array in self._values.items():
            if added:
                array[self._received : end] = values[name][:added]
        self._received = end
        now = self._clock()
        if fresh:
            self._arrived = now
        if end == self._count:
            return added  # 需要的都有了，之後的問題不影響
        if batch.problem is not None:
            raise batch.problem
        if self._search is not None:
            self._check_wait()
        limit = self._device.timeout + 1 / self._rate
        if now - self._arrived > limit:
            raise DeviceTimeoutError(
                f"擷取中超過 {limit:.3g} 秒沒有新的資料",
                fix="確認裝置已通電並接好；使用外部時脈時，確認它有訊號",
                device=self._device.name,
            )
        return added

    def _check_wait(self) -> None:
        wait = self._trigger.wait
        if wait is None or self.examined <= wait * self._rate:
            return
        low, high = self._search.span
        raise DeviceTimeoutError(
            f"等待 {wait:g} 秒仍沒有觸發，期間的值在 {low:.6g} 到 {high:.6g} 之間",
            fix="調整觸發的準位、方向或遲滯，或加長等待的時間",
            device=self._device.name,
            channel=self._trigger.channel,
        )

    def _finish(self) -> None:
        self._running = False
        self._device.stop_acquisition()

    def _state_error(self, reason: str, fix: str) -> DeviceStateError:
        return DeviceStateError(reason, fix=fix, device=self._device.name)


def check_request(
    device: Device,
    rate: float,
    count: int,
    channels: Sequence[ChannelSpec],
    trigger: Trigger | None = None,
) -> None:
    """這樣的擷取不合規定時丟出說明原因的錯誤；不需要連線，用來在開始之前檢查。"""
    _check_count(device, count)
    _prepare(device, rate, count, channels, trigger)


def _check_count(device: Device, count: int) -> None:
    if not (is_integer(count) and count >= 1):
        raise DeviceError(
            f"擷取的筆數「{count}」不合規定", fix="使用 1 以上的整數", device=device.name
        )


def _prepare(
    device: Device,
    rate: float,
    count: int,
    channels: Sequence[ChannelSpec],
    trigger: Trigger | None,
) -> _Search | None:
    device.check_rate(rate, len(channels))
    if count * len(channels) > MAX_VALUES:
        raise ChannelError(
            f"{len(channels)} 個通道各 {count} 筆，超過一次擷取的上限",
            fix=f"減少筆數或通道，合計不超過 {MAX_VALUES} 個數值",
            device=device.name,
        )
    return None if trigger is None else _search_for(device, count, channels, trigger)


def _search_for(
    device: Device, count: int, channels: Sequence[ChannelSpec], trigger: Trigger
) -> _Search:
    def refuse(reason: str, fix: str) -> ChannelError:
        return ChannelError(reason, fix=fix, device=device.name, channel=trigger.channel)

    channel = next((c for c in channels if c.name == trigger.channel), None)
    if channel is None:
        raise refuse("沒有在擷取，不能用來觸發", "一起擷取這個通道，或改用其他通道觸發")
    if not (is_integer(trigger.before) and 0 <= trigger.before < count):
        raise refuse(
            f"觸發之前保留「{trigger.before}」筆不合規定",
            f"使用 0 到 {count - 1} 的整數",
        )
    wait = trigger.wait
    if wait is not None and not (is_number(wait) and math.isfinite(wait) and wait > 0):
        raise refuse(f"等待觸發的時間「{wait}」不合規定", "使用大於 0 的秒數")
    if channel.kind is ChannelKind.DIGITAL:
        return _Search(trigger, 0.5, 0.5)
    level, gap = trigger.level, trigger.hysteresis
    if not (is_number(gap) and math.isfinite(gap) and gap >= 0):
        raise refuse(f"觸發的遲滯「{gap}」不合規定", "使用 0 以上的數值")
    if not (is_number(level) and math.isfinite(level)):
        raise refuse(f"觸發的準位「{level}」不合規定", "使用有限的數值")
    low, high = channel.minimum, channel.maximum
    # 必須能先到另一側再越過，否則永遠不會觸發。
    if trigger.edge is Edge.RISING:
        ready = level - gap
        possible = low < ready and level <= high
    else:
        ready = level + gap
        possible = ready < high and low <= level
    if not possible:
        extra = f"、遲滯 {gap:g}" if gap else ""
        raise refuse(
            f"的範圍是 {low:g} 到 {high:g}，以準位 {level:g}{extra}不可能{trigger.edge.value}觸發",
            "使用範圍之內的準位，並確認遲滯沒有太大",
        )
    return _Search(trigger, float(level), float(ready))


def _dtype(channel: ChannelSpec) -> type:
    return {ChannelKind.DIGITAL: np.bool_, ChannelKind.COUNTER: np.int64}.get(
        channel.kind, np.float64
    )


class _Search:
    """逐批尋找觸發。``level`` 是越過的準位，``ready`` 是必須先到過的另一側。"""

    def __init__(self, trigger: Trigger, level: float, ready: float) -> None:
        self._trigger, self._level, self._ready = trigger, level, ready
        self._side = 0  # 最近一次明確在哪一側：-1 是準備好，1 是已越過，0 是還不知道
        self._kept: dict[str, np.ndarray] = {}  # 觸發之前需要的最後幾筆
        self.span: tuple[float, float] | None = None

    def look(self, values: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray] | None:
        """找到時傳回由觸發之前 ``before`` 筆開始的資料，否則是 None。"""
        watched = values[self._trigger.channel]
        if not len(watched):
            return None
        watched = watched.astype(np.float64)
        low, high = float(watched.min()), float(watched.max())
        if self.span is not None:
            low, high = min(low, self.span[0]), max(high, self.span[1])
        self.span = low, high
        before = self._trigger.before
        held = len(next(iter(self._kept.values()))) if self._kept else 0
        found = self._find(watched, before - held)
        joined = {
            name: np.concatenate([self._kept[name], new]) if held else new
            for name, new in values.items()
        }
        if found is not None:
            return {name: array[held + found - before :] for name, array in joined.items()}
        start = max(0, held + len(watched) - before)
        self._kept = {name: array[start:].copy() for name, array in joined.items()}
        return None

    def _find(self, watched: np.ndarray, earliest: int) -> int | None:
        """第一次由準備好的一側越過準位的編號，不早於 ``earliest``。"""
        if self._trigger.edge is Edge.RISING:
            crossed, ready = watched >= self._level, watched < self._ready
        else:
            crossed, ready = watched <= self._level, watched > self._ready
        # 兩側之間的值不改變狀態，因此只比較相鄰的兩個明確的值。
        places = np.flatnonzero(crossed | ready)
        if not len(places):
            return None
        sides = np.where(crossed[places], 1, -1)
        previous = np.concatenate([[self._side], sides[:-1]])
        self._side = int(sides[-1])
        found = places[(sides == 1) & (previous == -1) & (places >= earliest)]
        return int(found[0]) if len(found) else None
