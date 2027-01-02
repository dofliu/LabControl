"""連續擷取：裝置以自己的時脈取樣，電腦分批取回並接成一段完整的資料。

取樣點的時刻由裝置實際的取樣率與編號計算，不是電腦收到的時刻，因此不受電腦的延遲影響。
資料遺失、不正確或裝置沒有回應時停止，並保留發生之前連續而正確的部分；不填補，也不跳過。
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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
)

MAX_VALUES = 20_000_000
"""一次擷取最多的數值個數，所有通道合計；資料放在記憶體，這個數量約占 160 MB。"""

_POLL = 0.05  # 取回的間隔（秒）


@dataclass(frozen=True)
class Samples:
    """擷取到的資料。每個通道的筆數相同，中間沒有缺少；``values`` 是唯讀的。

    ``rate`` 是裝置實際的取樣率，可能和要求的 ``requested_rate`` 不同，因為裝置由自己的時脈分頻。
    ``problem`` 是提早結束的原因；使用者自行停止時是 None，但 ``complete`` 也是 False。
    """

    device: str
    verification: str
    channels: tuple[ChannelSpec, ...]
    rate: float
    requested_rate: float
    requested_count: int
    values: Mapping[str, np.ndarray]
    problem: DeviceError | None = None

    def __len__(self) -> int:
        return len(self.values[self.channels[0].name])

    @property
    def complete(self) -> bool:
        return len(self) == self.requested_count

    @property
    def time(self) -> np.ndarray:
        """各筆的時刻（秒），第一筆是 0。"""
        return np.arange(len(self)) / self.rate

    @property
    def notes(self) -> tuple[str, ...]:
        """使用資料前要知道的事。"""
        found = []
        if not math.isclose(self.rate, self.requested_rate, rel_tol=1e-9):
            found.append(f"要求 {self.requested_rate:.9g} Hz，裝置實際使用 {self.rate:.9g} Hz")
        if not self.complete:
            why = "提早停止" if self.problem is None else self.problem.reason
            found.append(f"只有 {len(self)} 筆，要求 {self.requested_count} 筆：{why}")
        return tuple(found)


class Acquisition:
    """一次擷取：取得 ``count`` 筆後自動停止。

    省略通道時使用裝置選用的全部輸入。反覆呼叫 ``poll`` 取回新的資料，或以 ``run`` 等到結束。
    呼叫的間隔須比裝置的緩衝區短，否則資料會遺失。``samples`` 與 ``stop`` 可以在其他執行緒
    使用。發生錯誤時 ``poll`` 與 ``run`` 都會丟出，之前的資料仍在 ``samples``。每個物件使用一次。
    """

    def __init__(
        self,
        device: Device,
        rate: float,
        count: int,
        *names: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (is_integer(count) and count >= 1):
            raise DeviceError(
                f"擷取的筆數「{count}」不合規定", fix="使用 1 以上的整數", device=device.name
            )
        self._device = device
        self._requested = rate
        self._count = int(count)
        self._names = names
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
            )

    def start(self) -> None:
        with self._lock:
            if self._started:
                raise self._state_error("這次擷取已經開始過", "建立新的 Acquisition")
            channels = self._device.acquisition_channels(*self._names)
            if self._count * len(channels) > MAX_VALUES:
                raise ChannelError(
                    f"{len(channels)} 個通道各 {self._count} 筆，超過一次擷取的上限",
                    fix=f"減少筆數或通道，合計不超過 {MAX_VALUES} 個數值",
                    device=self._device.name,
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
        added = min(len(batch), self._count - self._received)
        end = self._received + added
        for name, array in self._values.items():
            array[self._received : end] = batch.values[name][:added]
        self._received = end
        now = self._clock()
        if added:
            self._arrived = now
        if end == self._count:
            return added  # 需要的都有了，之後的問題不影響
        if batch.problem is not None:
            raise batch.problem
        limit = self._device.timeout + 1 / self._rate
        if now - self._arrived > limit:
            raise DeviceTimeoutError(
                f"擷取中超過 {limit:.3g} 秒沒有新的資料",
                fix="確認裝置已通電並接好；使用外部時脈時，確認它有訊號",
                device=self._device.name,
            )
        return added

    def _finish(self) -> None:
        self._running = False
        self._device.stop_acquisition()

    def _state_error(self, reason: str, fix: str) -> DeviceStateError:
        return DeviceStateError(reason, fix=fix, device=self._device.name)


def _dtype(channel: ChannelSpec) -> type:
    return {ChannelKind.DIGITAL: np.bool_, ChannelKind.COUNTER: np.int64}.get(
        channel.kind, np.float64
    )
