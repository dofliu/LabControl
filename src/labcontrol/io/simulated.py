"""模擬裝置：所有驅動共同的測試基準，可注入斷線、逾時與雜訊。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from labcontrol.io.device import (
    AcquisitionSpec,
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    Direction,
    Fallback,
    Reading,
    SampleBatch,
    is_integer,
    is_number,
)

Source = float | bool | Callable[[float], float | bool]


def _generic_channels() -> tuple[ChannelSpec, ...]:
    analog, digital, pwm = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.PWM
    read, write = Direction.INPUT, Direction.OUTPUT
    return (
        *(ChannelSpec(f"AI{n}", analog, read, 0.0, 5.0, "V") for n in range(4)),
        *(ChannelSpec(f"AO{n}", analog, write, 0.0, 5.0, "V") for n in range(2)),
        *(ChannelSpec(f"DI{n}", digital, read) for n in range(4)),
        *(ChannelSpec(f"DO{n}", digital, write) for n in range(4)),
        *(ChannelSpec(f"PWM{n}", pwm, write) for n in range(2)),
        *(ChannelSpec(f"SERVO{n}", ChannelKind.SERVO, write, 0.0005, 0.0025) for n in range(2)),
    )


# 通用的通道，不代表任何實際的板子。
GENERIC_CHANNELS = _generic_channels()

TIMEBASE = 10_000_000
"""模擬的取樣時脈（Hz）。取樣率由它除以整數得到，因此和實際的裝置一樣，不一定等於要求的值。"""


class Operation(Enum):
    CONNECT = "connect"
    READ = "read"
    WRITE = "write"
    START = "start"
    FETCH = "fetch"


class FaultKind(Enum):
    TIMEOUT = "timeout"
    DISCONNECT = "disconnect"


@dataclass
class _Fault:
    kind: FaultKind
    operation: Operation
    skip: int
    count: int
    applied: bool


class SimulatedDevice(Device):
    """沒有硬體的裝置。

    - 輸入由 ``set_input`` 設定固定值或時間的函數；超出通道範圍時，讀值停在上下限，
      和實際的類比輸入相同。計數填入累計的整數，超出範圍時由另一端繼續，和實際的計數器相同。
    - ``output`` 是裝置目前的輸出，還沒寫入過時為 None。重新連線會清除，和重置的板子相同；
      關閉或斷線不會清除，因此可以確認裝置最後收到的值。這裡沒有看門狗。
    - 連續擷取由 ``clock`` 決定已經取得幾筆，輸入的函數以各取樣點的時刻計算。每個通道的緩衝區有
      ``buffer`` 筆，太久沒有取回時最舊的會被蓋掉；``lose_samples`` 可以模擬傳輸時遺失。
    - ``latency`` 是每次讀寫所花的時間，達到 ``timeout`` 就逾時。
    - ``clock`` 與 ``sleep`` 可以換成測試用的時鐘，不必真的等待。
    """

    simulated = True
    acquisition = AcquisitionSpec(
        0.01,
        100_000.0,
        total_rate=200_000.0,
        kinds=frozenset({ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.COUNTER}),
    )

    def __init__(
        self,
        name: str = "模擬裝置",
        channels: Iterable[ChannelSpec] = GENERIC_CHANNELS,
        *,
        timeout: float = 1.0,
        latency: float = 0.0,
        buffer: int = 200_000,
        seed: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(name, channels, timeout=timeout)
        self.latency = self._non_negative(latency, "回應時間")
        if not (is_integer(buffer) and buffer >= 1):
            raise self._error(DeviceError, f"緩衝區「{buffer}」筆不合規定", "使用 1 以上的整數")
        self._buffer = int(buffer)
        self._clock = clock
        self._sleep = sleep
        self._random = np.random.default_rng(seed)
        self._sources: dict[str, Source] = {}
        self._noise: dict[str, float] = {}
        self._outputs: dict[str, float | bool] = {}
        self._faults: list[_Fault] = []
        self._plugged = True
        self._link = False
        self._start = 0.0
        self._rate = 0.0
        self._begin = 0.0
        self._fetched = 0
        self._to_lose = 0

    # 設定模擬的情形

    def set_input(self, name: str, source: Source) -> None:
        """設定輸入通道的實際值：固定值，或以連線後的秒數為引數的函數。"""
        with self._lock:
            channel = self._available_channel(name, Direction.INPUT)
            if not callable(source):
                source = self._physical(channel, source)
            self._sources[name] = source

    def set_noise(self, name: str, deviation: float) -> None:
        """在類比輸入加上平均為 0 的常態分布雜訊；``deviation`` 是標準差。"""
        with self._lock:
            channel = self._available_channel(name, Direction.INPUT)
            if channel.kind is not ChannelKind.ANALOG:
                raise self._error(
                    ChannelError, f"是{channel.label}，不能加入雜訊", "改用類比輸入", channel=name
                )
            self._noise[name] = self._non_negative(deviation, "雜訊的標準差")

    def output(self, name: str) -> float | bool | None:
        """裝置端目前的輸出，不經過連線，因此斷線或關閉後仍可查看。"""
        with self._lock:
            self._available_channel(name, Direction.OUTPUT)
            return self._outputs.get(name)

    def inject(
        self,
        kind: FaultKind,
        operation: Operation,
        *,
        skip: int = 0,
        count: int = 1,
        applied: bool = False,
    ) -> None:
        """安排故障：先正常執行 ``skip`` 次，接著 ``count`` 次發生故障。

        ``applied`` 只用於寫入：裝置已套用新的輸出，只有回應遺失。安排多個故障時各自計次，
        同一次有多個成立就採用最先安排的。斷線後須呼叫 ``plug`` 才能重新連線。
        """
        if not (isinstance(skip, int) and isinstance(count, int) and skip >= 0 and count >= 1):
            raise self._error(DeviceError, "故障的次數不合規定", "skip 至少為 0，count 至少為 1")
        if applied and operation is not Operation.WRITE:
            raise self._error(DeviceError, "applied 只能用於寫入", "移除 applied")
        with self._lock:
            self._faults.append(_Fault(kind, operation, skip, count, applied))

    def lose_samples(self, count: int) -> None:
        """下一次取回時，最前面的 ``count`` 筆在傳輸中遺失；還沒有那麼多筆時繼續遺失。"""
        if not (is_integer(count) and count >= 1):
            raise self._error(DeviceError, f"遺失「{count}」筆不合規定", "使用 1 以上的整數")
        with self._lock:
            self._to_lose += int(count)

    def unplug(self) -> None:
        """拔除裝置；下一次讀寫時才會發現。"""
        with self._lock:
            self._plugged = self._link = False

    def plug(self) -> None:
        """接回裝置；先前的連線不會恢復，須關閉後重新連線。"""
        with self._lock:
            self._plugged = True

    # 驅動

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        if not self._plugged:
            raise ConnectionError("找不到裝置")
        self._link = True
        self._exchange(Operation.CONNECT)
        self._outputs.clear()
        self._start = self._clock()

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        self._exchange(Operation.READ)
        now = self._clock() - self._start
        return Reading({c.name: self._measure(c, now) for c in channels}, now)

    def _write(self, values: Mapping[str, float | bool]) -> None:
        self._exchange(Operation.WRITE, lambda: self._outputs.update(values))

    def _close(self) -> None:
        self._link = False

    def _start_acquisition(self, channels: tuple[ChannelSpec, ...], rate: float) -> float:
        self._exchange(Operation.START)
        self._rate = TIMEBASE / round(TIMEBASE / rate)
        self._begin = self._clock()
        self._fetched = self._to_lose = 0
        return self._rate

    def _fetch(self, channels: tuple[ChannelSpec, ...]) -> SampleBatch:
        self._exchange(Operation.FETCH)
        # 加上很小的量，時刻剛好是取樣點時不會因為捨入而少算一筆。
        ready = math.floor((self._clock() - self._begin) * self._rate + 1e-6) + 1
        first = max(self._fetched, ready - self._buffer)
        lost = min(self._to_lose, ready - first)
        self._to_lose -= lost
        first += lost
        self._fetched = ready
        times = self._begin - self._start + np.arange(first, ready) / self._rate
        return SampleBatch(first, {c.name: self._record(c, times) for c in channels})

    def _stop_acquisition(self) -> None:
        self._rate = 0.0

    def _exchange(self, operation: Operation, apply: Callable[[], None] = lambda: None) -> None:
        fault = self._next_fault(operation)
        if not self._link:
            raise ConnectionError("裝置已拔除")
        if fault is not None:
            if fault.applied:
                apply()
            if fault.kind is FaultKind.DISCONNECT:
                self._plugged = self._link = False
                raise ConnectionError("裝置已拔除")
            self._sleep(self.timeout)
            raise TimeoutError
        if self.latency >= self.timeout:
            apply()  # 裝置有收到，只是回應太慢
            self._sleep(self.timeout)
            raise TimeoutError
        if self.latency > 0:
            self._sleep(self.latency)
        apply()

    def _next_fault(self, operation: Operation) -> _Fault | None:
        found = None
        for fault in self._faults:
            if fault.operation is not operation:
                continue
            if fault.skip > 0:
                fault.skip -= 1
                continue
            fault.count -= 1
            found = found or fault
        self._faults = [fault for fault in self._faults if fault.count > 0]
        return found

    def _measure(self, channel: ChannelSpec, now: float) -> float | bool:
        source = self._sources.get(channel.name)
        if source is None:
            # 沒有設定時是 0；範圍不含 0 時是最接近的端點。
            source = False if channel.kind is ChannelKind.DIGITAL else 0.0
        elif callable(source):
            source = self._physical(channel, source(now))
        if channel.kind is ChannelKind.DIGITAL:
            return source
        if channel.kind is ChannelKind.COUNTER:
            return channel.wrap(int(source))
        deviation = self._noise.get(channel.name, 0.0)
        if deviation > 0:
            source += self._random.normal(0.0, deviation)
        return min(max(source, channel.minimum), channel.maximum)

    def _record(self, channel: ChannelSpec, times: np.ndarray) -> np.ndarray:
        """各時刻的讀值，規則和 ``_measure`` 相同。"""
        source = self._sources.get(channel.name)
        if channel.kind is not ChannelKind.ANALOG:
            kind = np.bool_ if channel.kind is ChannelKind.DIGITAL else np.int64
            return np.array([self._measure(channel, t) for t in times.tolist()], dtype=kind)
        if callable(source):
            found = [self._physical(channel, source(t)) for t in times.tolist()]
            values = np.array(found, dtype=np.float64)
        else:
            values = np.full(len(times), 0.0 if source is None else source)
        deviation = self._noise.get(channel.name, 0.0)
        if deviation > 0:
            values += self._random.normal(0.0, deviation, len(times))
        return np.clip(values, channel.minimum, channel.maximum)

    def _physical(self, channel: ChannelSpec, value: Any) -> float | bool:
        """實際的物理量可以超出量測範圍，但型別必須正確且為有限的數值；計數須是整數。"""
        problem = channel.problem(value)
        beyond = channel.kind is ChannelKind.ANALOG and is_number(value) and math.isfinite(value)
        beyond = beyond or channel.kind is ChannelKind.COUNTER and is_integer(value)
        if problem is not None and not beyond:
            raise self._error(ChannelError, *problem, channel=channel.name)
        return channel.convert(value)

    def _available_channel(self, name: str, direction: Direction) -> ChannelSpec:
        channel = self._find(name, self._available)
        if channel.direction is not direction:
            raise self._error(
                ChannelError, f"是{channel.label}", f"改用{direction.label}通道", channel=name
            )
        return channel

    def _non_negative(self, value: float, what: str) -> float:
        if not (is_number(value) and math.isfinite(value) and value >= 0):
            raise self._error(DeviceError, f"{what}「{value}」不合規定", "使用不小於 0 的有限數值")
        return float(value)
