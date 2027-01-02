"""序列埠驅動：以 USB 或序列埠連接使用 LabControl 通訊協定的控制板。

只以虛擬序列埠和模擬的韌體測試過，尚未實機驗證。需要選用套件 pyserial。
"""

from __future__ import annotations

import time

from labcontrol.core.errors import MissingDependencyError, SpecError
from labcontrol.io.board import BoardDevice, Link, refuse_bad_channels
from labcontrol.io.client import Client
from labcontrol.io.device import ChannelSpec, DeviceError, DeviceLostError, DeviceTimeoutError
from labcontrol.io.drivers import Driver, Target
from labcontrol.io.protocol import Welcome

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


def _connect(port: str, timeout: float) -> Link:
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
    return Link(transport, client, welcome, channels)


class SerialDevice(BoardDevice):
    """以序列埠連接的控制板；由 ``SerialDriver.identify`` 產生。"""

    def __init__(
        self,
        port: str,
        welcome: Welcome,
        channels: tuple[ChannelSpec, ...],
        *,
        timeout: float = 1.0,
    ) -> None:
        super().__init__(port, welcome, channels, timeout=timeout)
        self.port = port

    def _connect(self) -> Link:
        return _connect(self.port, self.timeout)


class SerialDriver(Driver):
    type_id = "labcontrol.serial"
    name = "序列埠控制板"
    device = SerialDevice
    place = "連接埠"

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
            raise refuse_bad_channels(f"連接埠「{address}」", error) from error
