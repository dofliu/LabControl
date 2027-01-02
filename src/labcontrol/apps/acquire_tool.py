"""擷取精靈的操作：在背景連線並連續擷取，以及模擬裝置的練習訊號。不含畫面。"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence

from labcontrol.apps.background import Lookup
from labcontrol.apps.workbench import Chart, Trace
from labcontrol.core.errors import visible
from labcontrol.io.acquisition import Acquisition, Samples, Trigger
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction
from labcontrol.io.simulated import SimulatedDevice

_POLL = 0.05  # 取回的間隔（秒）
_SWING = 0.4  # 練習訊號的振幅，以通道範圍的倍數表示


def acquirable(device: Device) -> tuple[ChannelSpec, ...]:
    """可以連續擷取的輸入通道；裝置沒有這項功能時是空的。"""
    if device.acquisition is None:
        return ()
    kinds = device.acquisition.kinds
    return tuple(c for c in device.channels if c.direction is Direction.INPUT and c.kind in kinds)


class Capture:
    """在背景連線、擷取並關閉連線，只選用指定的輸入，因此不會輸出。

    介面由定時器查看 ``samples``、``examined``、``span`` 與 ``done``；這些都不等待裝置，因此裝置
    沒有回應時畫面也不會停住。``error`` 是開始、擷取或關閉時的錯誤，已取得的資料仍在 ``samples``。
    """

    def __init__(
        self,
        device: Device,
        rate: float,
        count: int,
        names: Sequence[str],
        trigger: Trigger | None = None,
    ) -> None:
        self.samples: Samples | None = None
        self.examined = 0
        self.span: tuple[float, float] | None = None
        self._stopped = threading.Event()
        self._acquisition = Acquisition(device, rate, count, *names, trigger=trigger)
        self._device, self._names = device, tuple(names)
        self._work = Lookup(self._run)

    @property
    def done(self) -> bool:
        """已經結束，而且連線已關閉。"""
        return self._work.done

    @property
    def error(self) -> Exception | None:
        return self._work.error

    def stop(self) -> None:
        """要求停止，不等待；已取得的資料保留。"""
        self._stopped.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._work.wait(timeout)

    def _run(self) -> None:
        acquisition = self._acquisition
        with self._device.connect(*self._names):
            acquisition.start()
            try:
                while acquisition.running and not self._stopped.is_set():
                    acquisition.poll()
                    self._publish()
                    if acquisition.running:
                        self._stopped.wait(_POLL)
            finally:
                try:
                    acquisition.stop()
                finally:
                    self._publish()

    def _publish(self) -> None:
        self.examined, self.span = self._acquisition.examined, self._acquisition.span
        self.samples = self._acquisition.samples


def chart_of(samples: Samples) -> Chart:
    """各通道對時間的圖；單位不同時標在圖例。"""
    units = {channel.unit for channel in samples.channels}
    unit = next(iter(units)) if len(units) == 1 else None
    time = samples.time
    traces = []
    for channel in samples.channels:
        mixed = len(units) > 1 and channel.unit not in (None, "1")
        name = f"{channel.name} ({channel.unit})" if mixed else channel.name
        traces.append(Trace(name, time, samples.values[channel.name].astype(float)))
    label = "數值（單位見圖例）" if len(units) > 1 else "數值"
    label = label if unit in (None, "1") else f"{label} ({visible(unit)})"
    return Chart(tuple(traces), "時間 (s)", label)


def practise(device: SimulatedDevice, names: Sequence[str], frequency: float, noise: float) -> None:
    """設定模擬裝置的練習訊號，不是實測資料。

    類比輸入是以範圍的中央為中心的弦波，``noise`` 是雜訊的標準差占範圍的比例；數位是方波，
    計數每個週期加 1。
    """

    def source(channel: ChannelSpec) -> Callable[[float], float | bool]:
        if channel.kind is ChannelKind.DIGITAL:
            return lambda t: math.fmod(frequency * t, 1.0) >= 0.5
        if channel.kind is ChannelKind.COUNTER:
            return lambda t: int(frequency * t)
        middle = (channel.minimum + channel.maximum) / 2
        size = _SWING * (channel.maximum - channel.minimum)
        return lambda t: middle + size * math.sin(2 * math.pi * frequency * t)

    for channel in device.channels:
        if channel.name in names:
            device.set_input(channel.name, source(channel))
            if channel.kind is ChannelKind.ANALOG:
                device.set_noise(channel.name, noise * (channel.maximum - channel.minimum))
