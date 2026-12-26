"""驅動的清單：由 ``labcontrol.drivers`` 群組載入，缺少套件時只停用該驅動並說明原因。

驅動（``Driver``）負責找出可以連線的裝置；連線、讀寫與關閉由它產生的 ``Device`` 負責。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.registry import PluginProblem, load_entry_points
from labcontrol.io.device import Device, DeviceDataError

DRIVER_GROUP = "labcontrol.drivers"


class UnknownDriverError(LabControlError):
    """找不到這個驅動。"""


@dataclass(frozen=True)
class Target:
    """一個可以嘗試連線的位置，例如連接埠。列出時不連線，因此不保證是支援的裝置。"""

    address: str
    description: str = ""


class Driver(ABC):
    """一種連線方式。``device`` 是產生的裝置類別，實機驗證的情形以它的紀錄為準。"""

    type_id: ClassVar[str]
    name: ClassVar[str]
    device: ClassVar[type[Device]]

    @abstractmethod
    def targets(self) -> tuple[Target, ...]:
        """目前可以嘗試連線的位置；不可連線，也不可改變任何輸出。"""

    @abstractmethod
    def _identify(self, address: str, timeout: float) -> Device:
        """讀取裝置的通道後關閉，傳回還沒有連線的裝置；不可改變輸出。"""

    def identify(self, address: str, *, timeout: float = 1.0) -> Device:
        """讀取這個位置的裝置有哪些通道；傳回的裝置還沒有連線。

        ``timeout`` 是之後每次讀寫最長等待的秒數。
        """
        device = self._identify(address, timeout)
        for channel in device.channels:
            try:
                channel.check_units()
            except LabControlError as error:
                raise DeviceDataError(
                    f"的單位不能使用：{error.reason}",
                    fix="改正韌體或驅動，使用 SI 單位；仍發生時回報問題",
                    device=device.name,
                    channel=channel.name,
                ) from error
        return device


class DriverRegistry:
    """代號 → 驅動，依載入的順序列出。"""

    def __init__(self) -> None:
        self._drivers: dict[str, Driver] = {}
        self.problems: tuple[PluginProblem, ...] = ()

    def __len__(self) -> int:
        return len(self._drivers)

    def __iter__(self) -> Iterator[Driver]:
        return iter(self._drivers.values())

    def register(self, cls: object) -> None:
        if not (isinstance(cls, type) and issubclass(cls, Driver)):
            raise SpecError(
                f"「{cls!r}」不是驅動類別", fix="提供繼承 Driver 的類別，不是實例或函式"
            )
        for field in ("type_id", "name"):
            value = getattr(cls, field, None)
            if not (isinstance(value, str) and value.strip()):
                raise SpecError(f"驅動 {cls.__name__} 沒有 {field}", fix=f"在類別中定義 {field}")
        device = getattr(cls, "device", None)
        if not (isinstance(device, type) and issubclass(device, Device)):
            raise SpecError(
                f"驅動 {cls.__name__} 沒有裝置類別", fix="在類別中以 device 指定 Device 的子類別"
            )
        if cls.type_id in self._drivers:
            raise SpecError(f"驅動代號「{cls.type_id}」重複", fix="改用不同的代號")
        self._drivers[cls.type_id] = cls()

    def get(self, type_id: str) -> Driver:
        try:
            return self._drivers[type_id]
        except KeyError:
            raise UnknownDriverError(
                f"找不到驅動「{type_id}」",
                fix="安裝提供這個驅動的套件；已安裝時執行 labcontrol info 查看停用原因",
            ) from None

    def load(self) -> None:
        """載入已安裝的驅動。"""
        self.problems += load_entry_points(DRIVER_GROUP, lambda loaded, _: self.register(loaded))


def load_drivers() -> DriverRegistry:
    registry = DriverRegistry()
    registry.load()
    return registry
