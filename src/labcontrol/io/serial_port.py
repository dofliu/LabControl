"""序列埠驅動：以 USB 或序列埠連接使用 LabControl 通訊協定的控制板。

只以虛擬序列埠和模擬的韌體測試過，尚未實機驗證。需要選用套件 pyserial。
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from labcontrol.core.errors import MissingDependencyError, SpecError
from labcontrol.io.client import Client
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
    Watchdog,
)
from labcontrol.io.drivers import Driver, Target
from labcontrol.io.protocol import ControllerInfo, Welcome

try:
    from serial import Serial, SerialException, SerialTimeoutException
    from serial.tools.list_ports import comports
except ImportError as error:  # 也包含裝到名稱相近、內容無關的套件「serial」
    raise MissingDependencyError(
        f"序列埠需要的套件 pyserial 無法使用（{error}）",
        fix="執行 pip install pyserial；曾經安裝名為 serial 的套件時，先執行 pip uninstall serial",
    ) from error

BAUD_RATE = 115200
"""須和控制板的韌體相同。"""

CONNECT_TIMEOUT = 5.0
"""有些控制板在開啟序列埠時會重置，須等待它開機。"""

WATCHDOG_MARGIN = 0.25
"""看門狗比電腦端的命令時限多幾秒，讓電腦先處理。"""

MAX_COMMAND_TIMEOUT = 65.0
"""協定以 16 位元的毫秒數設定看門狗，最長約 65.5 秒，須包含上面多出的時間。"""

MAX_CHANNELS = 25
"""一個封包能設定的通道數，見 ``docs/PROTOCOL.md``。"""

_POLL = 0.01


class SerialTransport:
    """以 pyserial 傳送位元組。``timeout`` 是送出一個要求最長等待的秒數。"""

    def __init__(self, port: str, timeout: float) -> None:
        # exclusive：避免兩個程式同時使用同一個連接埠。
        # 讀取的等待時間固定，因為 pyserial 每次改變它都會重新設定連接埠。
        self._port = Serial(port, BAUD_RATE, timeout=_POLL, write_timeout=timeout, exclusive=True)

    def send(self, data: bytes) -> None:
        try:
            self._port.write(data)
        except SerialTimeoutException as error:  # 它不是 TimeoutError，會被當成連線中斷
            raise TimeoutError from error

    def receive(self, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        while True:
            data = self._port.read(max(1, self._port.in_waiting))
            if data or time.monotonic() >= deadline:
                return data

    def close(self) -> None:
        self._port.close()


@dataclass(frozen=True)
class _Link:
    transport: SerialTransport
    client: Client
    welcome: Welcome
    channels: tuple[ChannelSpec, ...]


def _connect(port: str, timeout: float) -> _Link:
    """開啟連接埠並讀取控制板的通道，不改變輸出。"""
    try:
        transport = SerialTransport(port, timeout)
    except SerialException as error:
        raise DeviceError(
            f"無法開啟連接埠「{port}」（{error}）",
            fix="確認裝置已接上、名稱正確，並關閉使用它的其他程式，例如 Arduino IDE 的序列埠監控；"
            "Linux 還須有權限，通常是加入 dialout 群組後重新登入",
        ) from error
    client = Client(transport, timeout=timeout)
    try:
        try:
            welcome = client.open(CONNECT_TIMEOUT)
        except TimeoutError as error:
            raise DeviceTimeoutError(
                f"連接埠「{port}」在 {CONNECT_TIMEOUT:g} 秒內沒有回應",
                fix="確認選對連接埠，且控制板已燒錄 LabControl 的韌體",
            ) from error
        channels = tuple(client.describe(index) for index in range(welcome.channels))
    except BaseException:
        transport.close()
        raise
    return _Link(transport, client, welcome, channels)


class SerialDevice(Device):
    """以序列埠連接的控制板；由 ``SerialDriver.identify`` 產生。

    通道以先前讀到的為準。重新連線時若控制板不同就拒絕，否則限制與安全值可能用在別的腳位。
    """

    # 看門狗是通訊協定的一部分，使用這個協定的韌體都有。
    watchdog = Watchdog("控制板的韌體", MAX_COMMAND_TIMEOUT, WATCHDOG_MARGIN)

    def __init__(
        self,
        port: str,
        welcome: Welcome,
        channels: tuple[ChannelSpec, ...],
        *,
        timeout: float = 1.0,
    ) -> None:
        super().__init__(f"{welcome.board}（{port}）", channels, timeout=timeout)
        self.port = port
        self.welcome = welcome
        self._indices = {channel.name: index for index, channel in enumerate(self.channels)}
        self._counters = {
            self._indices[c.name]: c.minimum for c in self.channels if c.kind is ChannelKind.COUNTER
        }
        self._link: _Link | None = None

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
        self._link = link = _connect(self.port, self.timeout)
        if (link.welcome, link.channels) != (self.welcome, self.channels):
            raise DeviceError(
                "控制板或它的韌體和先前讀取時不同", fix="重新讀取通道，並重新確認限制與接線"
            )
        link.client.setup(
            fallback.command_timeout + WATCHDOG_MARGIN,
            {self._indices[c.name]: fallback.values.get(c.name, 0.0) for c in channels},
        )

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


class SerialDriver(Driver):
    type_id = "labcontrol.serial"
    name = "序列埠控制板"
    device = SerialDevice

    def targets(self) -> tuple[Target, ...]:
        """所有連接埠，包含不是控制板的；pyserial 不列出虛擬序列埠。"""
        found = []
        for port in comports():
            description = port.description if port.description not in (None, "n/a") else ""
            found.append(Target(port.device, description))
        return tuple(sorted(found, key=lambda target: target.address))

    def _identify(self, address: str, timeout: float) -> SerialDevice:
        try:
            link = _connect(address, timeout)
            link.transport.close()
        except TimeoutError as error:
            raise DeviceTimeoutError(
                f"讀取連接埠「{address}」的通道時，{timeout:g} 秒內沒有回應",
                fix="檢查接線，並關閉使用同一個連接埠的其他程式；仍發生時加長逾時時間",
            ) from error
        except OSError as error:
            raise DeviceLostError(
                f"讀取連接埠「{address}」的通道時連線中斷（{error}）",
                fix="檢查接線與電源後再試一次",
            ) from error
        try:
            return SerialDevice(address, link.welcome, link.channels, timeout=timeout)
        except SpecError as error:
            raise DeviceDataError(
                f"連接埠「{address}」的控制板傳回的通道不合規定：{error.reason}",
                fix="確認韌體和軟體的版本相符；仍發生時回報問題",
            ) from error
