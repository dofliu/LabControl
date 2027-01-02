"""使用 LabControl 通訊協定的控制板：序列埠與網路的驅動共用的部分。

傳輸方式由各驅動提供，這裡負責讀取通道、選用通道、讀寫，以及設定控制板的看門狗。
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from labcontrol.core.errors import SpecError
from labcontrol.io.client import Client, Transport
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    Direction,
    Fallback,
    Reading,
    Watchdog,
)
from labcontrol.io.protocol import NODE, ControllerInfo, Welcome

WATCHDOG_MARGIN = 0.25
"""看門狗比電腦端的命令時限多幾秒，讓電腦先處理。"""

MAX_COMMAND_TIMEOUT = 65.0
"""協定以 16 位元的毫秒數設定看門狗，最長約 65.5 秒，須包含上面多出的時間。"""

MAX_CHANNELS = 25
"""一個封包能設定的通道數，見 ``docs/PROTOCOL.md``。"""


class ClosableTransport(Transport, Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class Link:
    """一次連線，以及連線時控制板回報的內容。"""

    transport: ClosableTransport
    client: Client
    welcome: Welcome
    channels: tuple[ChannelSpec, ...]


class BoardDevice(Device):
    """一塊控制板。驅動的子類別實作 ``_connect``。

    通道以先前讀到的為準。重新連線時若控制板不同就拒絕，否則限制與安全值可能用在別的腳位。
    """

    # 看門狗是通訊協定的一部分，使用這個協定的韌體都有。
    watchdog = Watchdog("控制板的韌體", MAX_COMMAND_TIMEOUT, WATCHDOG_MARGIN)

    def __init__(
        self,
        address: str,
        welcome: Welcome,
        channels: tuple[ChannelSpec, ...],
        *,
        timeout: float = 1.0,
    ) -> None:
        super().__init__(f"{welcome.board}（{address}）", channels, timeout=timeout)
        self.welcome = welcome
        if welcome.firmware.startswith(NODE):
            self.watchdog = Watchdog("遠端節點", MAX_COMMAND_TIMEOUT, WATCHDOG_MARGIN)
        self._indices = {channel.name: index for index, channel in enumerate(self.channels)}
        self._counters = {
            self._indices[c.name]: c.minimum for c in self.channels if c.kind is ChannelKind.COUNTER
        }
        self._link: Link | None = None

    @abstractmethod
    def _connect(self) -> Link:
        """建立連線並讀取控制板的通道，不改變輸出；失敗時須自行關閉。"""

    def _set_up(self, link: Link, action: Callable[[], None]) -> None:
        """選用通道。此時還沒有寫入任何輸出，因此傳輸方式會遺失資料時可以重送。"""
        action()

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        if len(channels) > MAX_CHANNELS:
            raise DeviceError(
                f"選用了 {len(channels)} 個通道", fix=f"一次最多選用 {MAX_CHANNELS} 個"
            )
        if fallback is None:
            for channel in channels:
                if channel.direction is Direction.OUTPUT:
                    raise ChannelError(
                        "是輸出，但沒有安全值", fix="經由 SafeOutputs 連線", channel=channel.name
                    )
            fallback = Fallback({}, 1.0)  # 只有輸入時，看門狗不會動作
        self._link = link = self._connect()
        if (link.welcome, link.channels) != (self.welcome, self.channels):
            raise DeviceError(
                "控制板或它的韌體和先前讀取時不同", fix="重新讀取通道，並重新確認限制與接線"
            )
        watchdog = fallback.command_timeout + WATCHDOG_MARGIN
        selected = {self._indices[c.name]: fallback.values.get(c.name, 0.0) for c in channels}
        self._set_up(link, lambda: link.client.setup(watchdog, selected))

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        time, values = self._link.client.read(
            (self._indices[c.name] for c in channels), self._counters
        )
        return Reading(
            {c.name: _value(c, value) for c, value in zip(channels, values, strict=True)}, time
        )

    def _write(self, values: Mapping[str, float | bool]) -> None:
        self._link.client.write({self._indices[name]: value for name, value in values.items()})

    def _controller(self) -> ControllerInfo | None:
        return self._link.client.controller()

    def _reset_controller(self, id: int) -> None:
        self._link.client.reset_controller(id)

    def _step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        return self._link.client.step_controller(number, inputs, outputs)

    def _close(self) -> None:
        link, self._link = self._link, None
        if link is not None:
            link.transport.close()


def refuse_bad_channels(where: str, error: SpecError) -> DeviceDataError:
    """控制板回報的通道不能組成裝置。"""
    return DeviceDataError(
        f"{where}的控制板傳回的通道不合規定：{error.reason}",
        fix="確認韌體和軟體的版本相符；仍發生時回報問題",
    )


def _value(channel: ChannelSpec, value: float) -> float | bool:
    if channel.kind is not ChannelKind.DIGITAL:
        return value
    if value not in (0.0, 1.0):
        raise DeviceDataError(
            f"傳回的值是 {value:g}，但數位只能是 0 或 1",
            fix="確認韌體和軟體的版本相符；仍發生時回報問題",
            channel=channel.name,
        )
    return value == 1.0
