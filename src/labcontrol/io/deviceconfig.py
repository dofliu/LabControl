"""裝置設定：使用哪個驅動、位址、通道的對應與校正，並存成文字檔（``.lcdevice``）。

設定檔和模型檔分開，換裝置或感測器時不必修改模型。密碼、金鑰與權杖不存入檔案，由 ``create_device``
的 ``secrets`` 或環境變數提供。輸出的安全值與限制也不在檔案中，每次連線前由操作者填寫。
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from labcontrol.core.documents import DocumentFormat, render
from labcontrol.core.errors import LabControlError
from labcontrol.io.calibration import CalibratedDevice, Calibration
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction, is_number
from labcontrol.io.drivers import DeviceSetup, Driver, ListedChannel, Setting, names_a_secret
from labcontrol.io.simulated import SimulatedDevice

SUFFIX = ".lcdevice"


@dataclass(frozen=True)
class ConfigIssue:
    """設定的一個問題。``channel`` 與 ``item`` 指出是哪個通道的哪一項，和它們無關時是 None。"""

    reason: str
    fix: str
    channel: str | None = None
    item: str | None = None

    @property
    def where(self) -> str:
        return "" if self.channel is None else f"通道「{self.channel}」："

    def __str__(self) -> str:
        return f"{self.where}{self.reason}\n修正方式：{self.fix}"


class DeviceConfigError(LabControlError):
    """裝置設定不合規定，或檔案無法讀寫；``issues`` 是設定的全部問題。"""

    def __init__(self, reason: str, *, fix: str, **extra: Any) -> None:
        super().__init__(reason, fix=fix, **extra)
        self.issues: tuple[ConfigIssue, ...] = ()

    @classmethod
    def of(cls, issues: tuple[ConfigIssue, ...]) -> DeviceConfigError:
        reason, _, fix = "\n\n".join(map(str, issues)).partition("\n修正方式：")
        error = cls(reason, fix=fix)
        error.issues = issues
        return error


_FORMAT = DocumentFormat(
    "labcontrol-device", 1, SUFFIX, "裝置設定檔", DeviceConfigError, MappingProxyType({})
)


@dataclass(frozen=True)
class DeviceConfig:
    """一個裝置的設定。

    ``driver`` 是驅動的代號。``settings`` 與各通道的設定只列出使用者填寫的項目，可以使用
    ``Quantity``；其餘使用驅動的預設值。``channels`` 只用於須由使用者列出通道的驅動。
    ``calibrations`` 的鍵是通道名稱。
    """

    name: str
    driver: str
    address: str
    timeout: float = 1.0
    settings: Mapping[str, Any] = field(default_factory=dict)
    channels: tuple[ListedChannel, ...] = ()
    calibrations: Mapping[str, Calibration] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("settings", "calibrations"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "channels", tuple(self.channels))


# --- 檢查 ---


def find_problems(config: DeviceConfig, driver: Driver) -> tuple[ConfigIssue, ...]:
    """列出全部的問題；空的代表可以交給驅動。不和裝置通訊。

    通道由裝置查得時，校正是否適用要到 ``create_device`` 才知道。
    """
    issues = [*_general(config)]
    if config.driver != driver.type_id:
        issues.append(ConfigIssue(f"設定使用驅動「{config.driver}」", f"不可交給「{driver.name}」"))
    issues += _check_values(config.settings, driver.settings, driver, None)[1]
    if driver.channel_settings is None:
        if config.channels:
            issues.append(
                ConfigIssue(f"「{driver.name}」的通道由裝置查得，不能自行列出", "移除列出的通道")
            )
        return tuple(issues)
    if not config.channels:
        issues.append(ConfigIssue("沒有列出通道", "至少加入一個通道"))
    for channel in config.channels:
        name = channel.spec.name
        issues += _check_values(channel.settings, driver.channel_settings, driver, name)[1]
    specs = {channel.spec.name: channel.spec for channel in config.channels}
    for name, calibration in config.calibrations.items():
        if name not in specs:
            issues.append(ConfigIssue("有校正，但沒有列出這個通道", "移除校正，或加入通道", name))
            continue
        try:
            CalibratedDevice(SimulatedDevice(channels=[specs[name]]), {name: calibration})
        except LabControlError as error:
            issues.append(ConfigIssue(f"校正不能使用：{error.reason}", error.fix, name, "校正"))
    return tuple(issues)


def _general(config: DeviceConfig) -> Iterator[ConfigIssue]:
    """和驅動無關的檢查，存檔與載入時也使用。"""
    for item, value in (("名稱", config.name), ("驅動", config.driver), ("位址", config.address)):
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            yield ConfigIssue(f"{item}不合規定", "填入一行文字，不可空白", item=item)
    if not _positive(config.timeout):
        yield ConfigIssue("逾時時間不合規定", "使用大於 0 的秒數", item="逾時時間")
    names = [channel.spec.name for channel in config.channels]
    for name in dict.fromkeys(names):
        if names.count(name) > 1:
            yield ConfigIssue("名稱重複", "每個通道使用不同的名稱", name, "名稱")
    for channel in config.channels:
        try:
            channel.spec.check_units()
        except LabControlError as error:
            yield ConfigIssue(f"單位不能使用：{error.reason}", error.fix, channel.spec.name, "單位")


def _positive(value: object) -> bool:
    try:
        return is_number(value) and math.isfinite(value) and value > 0
    except OverflowError:  # 太大的整數
        return False


def _check_values(
    values: Mapping[str, Any],
    settings: tuple[Setting, ...],
    driver: Driver,
    channel: str | None,
) -> tuple[dict[str, Any], list[ConfigIssue]]:
    """傳回換成 SI 並補上預設值的設定，以及全部的問題。"""
    found: dict[str, Any] = {}
    issues = []
    for setting in settings:
        spec = setting.spec
        value = values.get(spec.name)
        blank = isinstance(value, str) and not value.strip()
        if spec.name not in values or setting.required and blank:
            found[spec.name] = spec.default
            if setting.required:
                fix = f"填入{spec.description or spec.label}"
                issues.append(ConfigIssue(f"沒有填寫「{spec.label}」", fix, channel, spec.name))
            continue
        try:
            found[spec.name] = spec.check(value)
        except LabControlError as error:
            issues.append(ConfigIssue(error.reason, error.fix, channel, spec.name))
    names = [setting.spec.name for setting in settings]
    for name in (name for name in values if name not in names):
        if name in {secret.name for secret in driver.secrets}:
            issues.append(
                ConfigIssue(f"「{name}」不可存入設定", "移除它，在連線時提供", channel, name)
            )
            continue
        known = "、".join(names)
        fix = f"改用其中一項：{known}" if known else "移除這項設定"
        issues.append(ConfigIssue(f"「{driver.name}」沒有設定「{name}」", fix, channel, name))
    return found, issues


# --- 產生裝置 ---


def create_device(
    config: DeviceConfig,
    driver: Driver,
    secrets: Mapping[str, str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Device:
    """檢查設定並產生還沒有連線的裝置，已套用校正。通道由裝置查得的驅動會在此時讀取通道。

    ``secrets`` 是密碼等內容；沒有提供的由環境變數取得，名稱見 ``Secret.variable``。
    """
    issues = find_problems(config, driver)
    if issues:
        raise DeviceConfigError.of(issues)
    channels = tuple(
        ListedChannel(
            c.spec, _check_values(c.settings, driver.channel_settings or (), driver, None)[0]
        )
        for c in config.channels
    )
    device = driver.create(
        DeviceSetup(
            config.name,
            config.address,
            float(config.timeout),
            _check_values(config.settings, driver.settings, driver, None)[0],
            channels,
            _gather_secrets(driver, secrets or {}, os.environ if environ is None else environ),
        )
    )
    device.name = config.name  # 通道由裝置查得的驅動不知道使用者取的名稱；同時使用多個時以它分辨
    return CalibratedDevice(device, config.calibrations) if config.calibrations else device


def _gather_secrets(
    driver: Driver, given: Mapping[str, str], environ: Mapping[str, str]
) -> Mapping[str, str]:
    """訊息只提到名稱，不含內容。"""
    found = {}
    for secret in driver.secrets:
        variable = secret.variable(driver.type_id)
        value = given.get(secret.name) or environ.get(variable, "")
        if value:
            found[secret.name] = value
        elif secret.required:
            raise DeviceConfigError(
                f"「{driver.name}」需要{secret.label}",
                fix=f"在連線時輸入，或設定環境變數 {variable}；不要寫入設定檔",
            )
    unknown = given.keys() - {secret.name for secret in driver.secrets}
    if unknown:
        raise DeviceConfigError(f"「{driver.name}」不使用「{min(unknown)}」", fix="不要提供這一項")
    return MappingProxyType(found)


# --- 存檔與載入 ---


def dump_config(config: DeviceConfig) -> str:
    """存檔的文字。不需要安裝驅動。"""
    _refuse(tuple(_general(config)))
    data = {
        "name": config.name,
        "driver": config.driver,
        "address": config.address,
        "timeout": float(config.timeout),
        "settings": _encode_settings(config.settings, "裝置"),
        "channels": [_encode_channel(channel) for channel in config.channels],
        "calibrations": {name: c.to_dict() for name, c in config.calibrations.items()},
    }
    _refuse_secrets(data)
    return render({**_FORMAT.header, **data}) + "\n"


def parse_config(text: str) -> DeviceConfig:
    """還原 ``dump_config`` 的內容；沒有安裝驅動時也能載入，驅動的設定由 ``find_problems`` 檢查。"""
    data, _ = _FORMAT.parse(text)
    _refuse_secrets(data)
    _FORMAT.fields(
        data,
        "檔案",
        format=str,
        format_version=int,
        app_version=str,
        name=str,
        driver=str,
        address=str,
        timeout=(int, float),
        settings=dict,
        channels=list,
        calibrations=dict,
    )
    config = DeviceConfig(
        data["name"],
        data["driver"],
        data["address"],
        _number(data["timeout"], "檔案的逾時時間"),
        _decode_settings(data["settings"], "裝置"),
        tuple(_decode_channel(item, n) for n, item in enumerate(data["channels"], 1)),
        {name: _decode_calibration(name, item) for name, item in data["calibrations"].items()},
    )
    _refuse(tuple(_general(config)))
    return config


def save_config(config: DeviceConfig, path: str | os.PathLike[str]) -> None:
    _FORMAT.write(path, dump_config(config))


def load_config(path: str | os.PathLike[str]) -> DeviceConfig:
    return _FORMAT.read(path, parse_config)


def _refuse(issues: tuple[ConfigIssue, ...]) -> None:
    if issues:
        raise DeviceConfigError.of(issues)


def _encode_settings(settings: Mapping[str, Any], where: str) -> dict[str, Any]:
    found = {}
    for name, value in settings.items():
        text = f"{where}的設定「{name}」"
        encoded = _FORMAT.encode(value, text)
        _decode_value(encoded, name, text)  # 存得進去就一定要能載入
        found[name] = encoded
    return found


def _decode_settings(settings: Mapping[str, Any], where: str) -> dict[str, Any]:
    return {n: _decode_value(x, n, f"{where}的設定「{n}」") for n, x in settings.items()}


def _decode_value(value: Any, name: str, where: str) -> Any:
    number = value.get("value") if isinstance(value, dict) else value
    if isinstance(number, (list, dict)):
        raise DeviceConfigError(f"{where}不是單一的值", fix="填入一個數值、文字或布林值")
    return _FORMAT.decode(value, name, where)


def _encode_channel(channel: ListedChannel) -> dict[str, Any]:
    spec = channel.spec
    where = f"通道「{spec.name}」"
    found: dict[str, Any] = {
        "name": spec.name,
        "kind": spec.kind.value,
        "direction": spec.direction.value,
    }
    if spec.kind.ranged:  # 其他種類的範圍是固定的
        number = int if spec.kind is ChannelKind.COUNTER else float
        found["minimum"] = number(spec.minimum)
        found["maximum"] = number(spec.maximum)
        found["unit"] = spec.unit
    if spec.pin != spec.name:
        found["pin"] = spec.pin
    found["settings"] = _encode_settings(channel.settings, where)
    return found


def _decode_channel(item: Any, number: int) -> ListedChannel:
    name = item.get("name") if isinstance(item, dict) else None
    where = f"通道「{name}」" if isinstance(name, str) else f"第 {number} 個通道"
    fields: dict[str, Any] = {"name": str, "kind": str, "direction": str, "settings": dict}
    optional = {"minimum": (int, float), "maximum": (int, float), "unit": str, "pin": str}
    if isinstance(item, dict):
        fields |= {key: kind for key, kind in optional.items() if key in item}
    _FORMAT.fields(item, where, **fields)
    for key, kinds, text in (("kind", ChannelKind, "種類"), ("direction", Direction, "方向")):
        if item[key] not in {kind.value for kind in kinds}:
            options = "、".join(f"{kind.value}（{kind.label}）" for kind in kinds)
            raise DeviceConfigError(
                f"{where}的{text}「{item[key]}」不合規定", fix=f"改用其中一項：{options}"
            )
    limits = {
        key: _number(item[key], f"{where}的{text}")
        for key, text in (("minimum", "下限"), ("maximum", "上限"))
        if key in item
    }
    return ListedChannel(
        ChannelSpec(
            name,
            ChannelKind(item["kind"]),
            Direction(item["direction"]),
            unit=item.get("unit"),
            pin=item.get("pin", ""),
            **limits,
        ),
        _decode_settings(item["settings"], where),
    )


def _decode_calibration(name: str, item: Any) -> Calibration:
    try:
        return Calibration.from_dict(item)
    except LabControlError as error:
        raise DeviceConfigError(f"通道「{name}」的校正：{error.reason}", fix=error.fix) from error


def _number(value: float, where: str) -> float:
    try:
        return float(value)
    except OverflowError:  # 太大的整數
        raise DeviceConfigError(f"{where}超出可以使用的範圍", fix="改用較小的數值") from None


# 帳號與密碼可能寫在位址中，例如 mqtt://user:password@host 或 user:password@host。
_LOGIN = re.compile(r"//[^/?#\s]*@")
_BARE_LOGIN = re.compile(r"[^/?#\s@]+:[^/?#\s@]*@")


def _refuse_secrets(data: Mapping[str, Any]) -> None:
    """拒絕看起來是密碼的欄位。訊息不含內容，因為訊息可能被複製或記錄。"""
    fix = "刪除它，改在連線時提供或使用環境變數；檔案若曾經分享，請更換密碼"

    def search(value: Any, where: str, names_are_free: bool = False) -> None:
        if isinstance(value, str) and _LOGIN.search(value):
            raise DeviceConfigError(f"{where}含有帳號或密碼，設定檔不可保存", fix=fix)
        if isinstance(value, Mapping):
            for name, item in value.items():
                if not names_are_free and names_a_secret(name):
                    raise DeviceConfigError(
                        f"檔案含有密碼、金鑰或權杖的欄位「{name}」，設定檔不可保存", fix=fix
                    )
                search(item, f"欄位「{name}」")
        elif isinstance(value, list):
            for item in value:
                search(item, where)

    if isinstance(data.get("address"), str) and _BARE_LOGIN.match(data["address"]):
        raise DeviceConfigError("位址含有帳號或密碼，設定檔不可保存", fix=fix)
    for name, item in data.items():
        search({name: item} if name != "calibrations" else item, "檔案", name == "calibrations")
