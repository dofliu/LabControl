"""驅動的清單：由 ``labcontrol.drivers`` 群組載入，缺少套件時只停用該驅動並說明原因。

驅動（``Driver``）負責找出可以連線的裝置；連線、讀寫與關閉由它產生的 ``Device`` 負責。

通道可以由裝置查得時，驅動只需要實作 ``_identify``。通道須由使用者列出（例如 Modbus 的暫存器），
或需要其他設定與密碼時，以 ``settings``、``channel_settings`` 與 ``secrets`` 說明，並實作
``_create``。使用者填寫的內容與檔案在 ``io/deviceconfig.py``。
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.registry import PluginProblem, load_entry_points
from labcontrol.core.spec import ParamKind, ParamSpec, check_si_units
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    Direction,
)
from labcontrol.io.simulated import SimulatedDevice

DRIVER_GROUP = "labcontrol.drivers"


class UnknownDriverError(LabControlError):
    """找不到這個驅動。"""


class SecretError(LabControlError):
    """沒有提供需要的密碼，或提供了驅動不使用的項目。"""


@dataclass(frozen=True)
class Target:
    """一個可以嘗試連線的位置，例如連接埠。列出時不連線，因此不保證是支援的裝置。"""

    address: str
    description: str = ""


_SECRET_PARTS = ("password", "passwd", "passphrase", "secret", "apikey", "credential")
_SECRET_WORDS = {"pwd", "psk", "token", "tokens", "key", "keys"}
_SECRET_TEXT = ("密碼", "金鑰", "權杖", "密鑰", "口令")


def names_a_secret(name: str) -> bool:
    """欄位的名稱看起來是不是密碼、金鑰或權杖。"""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    words = [word for word in re.split(r"[^a-z0-9]+", words.casefold()) if word]
    joined = "".join(words)
    return (
        any(part in joined for part in _SECRET_PARTS)
        or not _SECRET_WORDS.isdisjoint(words)
        or any(text in name for text in _SECRET_TEXT)
    )


@dataclass(frozen=True)
class Setting:
    """驅動的一項設定。``required`` 表示沒有合理的預設值，使用者必須填寫，例如暫存器的位址。"""

    spec: ParamSpec
    required: bool = False


@dataclass(frozen=True)
class Secret:
    """連線時才取得的密碼、金鑰或權杖，不存入任何檔案。"""

    name: str
    label: str
    required: bool = True

    def variable(self, driver: str) -> str:
        """提供它的環境變數，例如 ``LABCONTROL_MQTT_PASSWORD``。"""
        return re.sub(r"[^A-Z0-9]+", "_", f"{driver}_{self.name}".upper())


@dataclass(frozen=True)
class ListedChannel:
    """使用者列出的一個通道。``settings`` 說明它對應到裝置的哪裡，內容由驅動決定。"""

    spec: ChannelSpec
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))


@dataclass(frozen=True)
class DeviceSetup:
    """交給驅動的設定：已經檢查、換成 SI，並填入沒有填寫的預設值。"""

    name: str
    address: str
    timeout: float
    settings: Mapping[str, Any] = field(default_factory=dict)
    channels: tuple[ListedChannel, ...] = ()
    secrets: Mapping[str, str] = field(default_factory=dict, repr=False)


class Driver(ABC):
    """一種連線方式。``device`` 是產生的裝置類別，實機驗證的情形以它的紀錄為準。

    ``settings`` 是整個裝置的設定，例如站號。``channel_settings`` 是每個通道的設定，例如暫存器的
    位址與資料型別；None 代表通道由裝置查得，使用者不能列出。``secrets`` 在連線時才取得，驅動不可
    把它寫入檔案、裝置的名稱或錯誤訊息。

    ``place`` 是介面上位置的名稱，``example`` 是填寫的例子。``searchable`` 是 False 代表無法列出
    可以連線的位置，須由使用者輸入。``place_settings`` 是和位址一起決定是哪一個裝置的設定，例如同一個
    代理伺服器的不同主題。
    """

    type_id: ClassVar[str]
    name: ClassVar[str]
    device: ClassVar[type[Device]]
    settings: ClassVar[tuple[Setting, ...]] = ()
    channel_settings: ClassVar[tuple[Setting, ...] | None] = None
    secrets: ClassVar[tuple[Secret, ...]] = ()
    place: ClassVar[str] = "位址"
    example: ClassVar[str] = ""
    searchable: ClassVar[bool] = True
    place_settings: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def targets(self) -> tuple[Target, ...]:
        """目前可以嘗試連線的位置；不可連線，也不可改變任何輸出。"""

    def check_address(self, address: str) -> None:
        """位置的寫法不正確時丟出 ``DeviceError``；不通訊。"""

    def check_settings(self, settings: Mapping[str, Any]) -> None:
        """整個裝置的設定不能使用時丟出 ``DeviceError``；不通訊。已經各自檢查並補上預設值。"""

    def check_channel(self, channel: ListedChannel) -> None:
        """使用者列出的通道不能使用時丟出 ``DeviceError``；不通訊。

        ``channel`` 的設定已經各自檢查並補上預設值，這裡檢查它們的內容與互相的關係。
        """

    def _identify(self, address: str, timeout: float) -> Device:
        """讀取裝置的通道後關閉，傳回還沒有連線的裝置；不可改變輸出。"""
        raise NotImplementedError

    def _create(self, setup: DeviceSetup) -> Device:
        """依設定產生還沒有連線的裝置；不可改變輸出。

        有列出通道時，裝置的通道須和列出的相同；對應有問題時以 ``ChannelError`` 指出通道。
        """
        return self._identify(setup.address, setup.timeout)

    @property
    def needs_config(self) -> bool:
        """是否只有位址還不夠，須先建立裝置設定。"""
        required = any(setting.required for setting in self.settings)
        return required or self.channel_settings is not None

    def identify(
        self, address: str, *, timeout: float = 1.0, secrets: Mapping[str, str] | None = None
    ) -> Device:
        """讀取這個位置的裝置有哪些通道；傳回的裝置還沒有連線。

        ``timeout`` 是之後每次讀寫最長等待的秒數。``secrets`` 是密碼等內容，沒有提供的由環境變數取得。
        """
        if self.needs_config:
            raise DeviceError(
                f"「{self.name}」不能只由位址得知通道", fix="先建立裝置設定，再由它產生裝置"
            )
        defaults = {setting.spec.name: setting.spec.default for setting in self.settings}
        return self.create(
            DeviceSetup(address, address, timeout, defaults, secrets=gather_secrets(self, secrets))
        )

    def create(self, setup: DeviceSetup) -> Device:
        """由檢查過的設定產生裝置，並檢查它的通道。使用者的設定請經由 ``create_device``。"""
        device = self._create(setup)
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
        if self.channel_settings is not None:
            listed = {channel.spec.name: channel.spec for channel in setup.channels}
            if {channel.name: channel for channel in device.channels} != listed:
                raise DeviceDataError(
                    "的通道和設定列出的不同", fix="驅動有缺陷，請回報問題", device=device.name
                )
        return device


class SimulatedDriver(Driver):
    """由使用者列出通道的模擬裝置，用來在沒有硬體時練習設定與測試模型。"""

    type_id = "labcontrol.simulated"
    name = "模擬裝置"
    device = SimulatedDevice
    settings = (
        Setting(
            ParamSpec(
                "latency", "回應時間", 0.0, unit="s", minimum=0.0, description="每次讀寫的時間"
            )
        ),
    )
    channel_settings = (
        Setting(
            ParamSpec(
                "value",
                "讀值",
                0.0,
                unit="1",
                description="輸入傳回的值，使用通道的單位；數位填 0 或 1，計數填累計的整數",
            )
        ),
        Setting(
            ParamSpec(
                "noise", "雜訊", 0.0, unit="1", minimum=0.0, description="類比輸入的雜訊的標準差"
            )
        ),
    )

    def targets(self) -> tuple[Target, ...]:
        return (Target("simulated", "不連接硬體"),)

    def _create(self, setup: DeviceSetup) -> SimulatedDevice:
        device = SimulatedDevice(
            setup.name,
            (channel.spec for channel in setup.channels),
            timeout=setup.timeout,
            latency=setup.settings["latency"],
        )
        for channel in setup.channels:
            spec, value, noise = channel.spec, channel.settings["value"], channel.settings["noise"]
            if spec.direction is Direction.OUTPUT:
                if value or noise:
                    raise ChannelError(
                        "是輸出，不能設定讀值或雜訊", fix="把兩者改為 0", channel=spec.name
                    )
                continue
            if spec.kind is ChannelKind.DIGITAL:
                if value not in (0.0, 1.0):
                    raise ChannelError(
                        f"是數位輸入，讀值不能是 {value:g}", fix="填入 0 或 1", channel=spec.name
                    )
                value = bool(value)
            if value or channel.spec.kind is ChannelKind.DIGITAL:
                device.set_input(spec.name, value)
            if noise:
                device.set_noise(spec.name, noise)
        return device


def gather_secrets(
    driver: Driver,
    given: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """驅動需要的密碼；沒有提供的由環境變數取得。訊息只提到名稱，不含內容。"""
    given, environ = given or {}, os.environ if environ is None else environ
    found = {}
    for secret in driver.secrets:
        variable = secret.variable(driver.type_id)
        value = given.get(secret.name) or environ.get(variable, "")
        if value:
            found[secret.name] = value
        elif secret.required:
            raise SecretError(
                f"「{driver.name}」需要{secret.label}",
                fix=f"在連線時輸入，或設定環境變數 {variable}；不要寫入設定檔",
            )
    unknown = given.keys() - {secret.name for secret in driver.secrets}
    if unknown:
        raise SecretError(f"「{driver.name}」不使用「{min(unknown)}」", fix="不要提供這一項")
    return MappingProxyType(found)


def _check_settings(cls: type[Driver]) -> None:
    """確認驅動對設定的說明正確；設定會存檔，因此不能是密碼。"""
    where = f"驅動 {cls.__name__} 的"
    for group in ("settings", "channel_settings"):
        items = getattr(cls, group)
        if items is None and group == "channel_settings":
            continue
        if not isinstance(items, tuple) or not all(isinstance(x, Setting) for x in items):
            raise SpecError(f"{where} {group} 不合規定", fix="使用由 Setting 組成的 tuple")
        names = [item.spec.name for item in items]
        for name in names:
            if names.count(name) > 1:
                raise SpecError(f"{where} {group} 有兩個「{name}」", fix="改用不同的名稱")
            if names_a_secret(name):
                raise SpecError(f"{where}設定「{name}」會存入檔案", fix="密碼與金鑰改列在 secrets")
        if any(item.spec.kind is ParamKind.ARRAY for item in items):
            raise SpecError(f"{where} {group} 含有陣列", fix="每項設定使用單一的值")
        check_si_units((item.spec for item in items), cls.type_id)
    secrets = cls.secrets
    if not isinstance(secrets, tuple) or not all(isinstance(x, Secret) for x in secrets):
        raise SpecError(f"{where} secrets 不合規定", fix="使用由 Secret 組成的 tuple")
    if len({secret.variable(cls.type_id) for secret in secrets}) != len(secrets):
        raise SpecError(f"{where} secrets 的名稱重複", fix="改用不同的名稱")
    made = cls._create is not Driver._create
    if not made and (cls._identify is Driver._identify):
        raise SpecError(f"{where} _identify 沒有實作", fix="實作 _identify 或 _create")
    if not made and (cls.settings or secrets or cls.channel_settings is not None):
        raise SpecError(f"{where}設定沒有使用", fix="實作 _create，由它使用這些設定")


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
        for required in ("type_id", "name"):
            value = getattr(cls, required, None)
            if not (isinstance(value, str) and value.strip()):
                raise SpecError(
                    f"驅動 {cls.__name__} 沒有 {required}", fix=f"在類別中定義 {required}"
                )
        device = getattr(cls, "device", None)
        if not (isinstance(device, type) and issubclass(device, Device)):
            raise SpecError(
                f"驅動 {cls.__name__} 沒有裝置類別", fix="在類別中以 device 指定 Device 的子類別"
            )
        _check_settings(cls)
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


def load_drivers(*, simulated: bool = False) -> DriverRegistry:
    """已安裝的驅動。``simulated`` 另外加入由設定產生的模擬裝置。"""
    registry = DriverRegistry()
    if simulated:
        registry.register(SimulatedDriver)
    registry.load()
    return registry
