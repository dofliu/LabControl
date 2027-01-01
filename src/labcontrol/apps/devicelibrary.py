"""裝置設定的資料夾：列出、新增、修改、複製與刪除 ``.lcdevice``。不依賴 Qt，也不和裝置通訊。"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from labcontrol.apps.userlibrary import unused_path
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import fingerprint
from labcontrol.io.deviceconfig import (
    SUFFIX,
    DeviceConfig,
    DeviceConfigError,
    create_device,
    find_problems,
    load_config,
    save_config,
)
from labcontrol.io.drivers import Driver, DriverRegistry, SimulatedDriver, UnknownDriverError

FOLDER_VARIABLE = "LABCONTROL_DEVICES"


def default_folder() -> Path:
    """裝置設定的資料夾；可用環境變數 ``LABCONTROL_DEVICES`` 指定。"""
    chosen = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(chosen).expanduser() if chosen else Path.home() / "LabControl" / "devices"


@dataclass(frozen=True)
class SavedDevice:
    """一個設定檔。``digest`` 是讀取時的內容，用來發現之後被其他程式改過。"""

    path: Path
    config: DeviceConfig
    digest: str | None


class DeviceLibrary:
    """一個資料夾中的全部裝置設定（不含子資料夾），依名稱排列。

    無法使用的檔案列在 ``problems``，不影響其他設定。名稱重複時兩個都列出，由 ``title`` 加上
    檔名分辨。
    """

    def __init__(self, folder: str | os.PathLike[str] | None = None) -> None:
        self.folder = default_folder() if folder is None else Path(folder)
        self.devices: tuple[SavedDevice, ...] = ()
        self.problems: tuple[LabControlError, ...] = ()
        self.reload()

    def reload(self) -> None:
        found, problems = [], []
        for path in self._files(problems):
            try:
                found.append(_read(path))
            except LabControlError as error:
                problems.append(error)
        self._order(found)
        self.problems = tuple(problems)

    def _files(self, problems: list[LabControlError]) -> list[Path]:
        try:
            return sorted(p for p in self.folder.iterdir() if p.suffix.lower() == SUFFIX)
        except FileNotFoundError:
            return []  # 還沒有存過任何裝置
        except OSError as error:
            problems.append(
                DeviceConfigError(
                    f"無法讀取資料夾「{self.folder}」：{error.strerror or error}",
                    fix="確認它是資料夾且有讀取權限",
                )
            )
            return []

    def _order(self, devices: Iterable[SavedDevice]) -> None:
        self.devices = tuple(sorted(devices, key=lambda d: (d.config.name, d.path.name)))

    def find(self, path: Path | None) -> SavedDevice | None:
        return next((device for device in self.devices if device.path == path), None)

    def title(self, device: SavedDevice) -> str:
        """清單中的文字。"""
        names = [_plain(other.config.name) for other in self.devices]
        repeated = names.count(_plain(device.config.name)) > 1
        return device.config.name + (f"（{device.path.name}）" if repeated else "")

    def add(self, config: DeviceConfig) -> SavedDevice:
        """存成新的檔案，檔名由名稱決定。"""
        self._check_name(config)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DeviceConfigError(
                f"無法建立資料夾「{self.folder}」：{error.strerror or error}",
                fix=f"確認有寫入權限，或以環境變數 {FOLDER_VARIABLE} 指定其他資料夾",
            ) from error
        return self._write(unused_path(self.folder, config.name, SUFFIX), config)

    def update(self, device: SavedDevice, config: DeviceConfig) -> SavedDevice:
        """取代原本的檔案；改名時檔名不變。檔案在讀取後被改過時拒絕，避免蓋掉別人的修改。"""
        self._check_name(config, device)
        _check_unchanged(device)
        return self._write(device.path, config)

    def copy(self, device: SavedDevice) -> SavedDevice:
        """以新的名稱複製；校正屬於原本的感測器，是否適用由使用者確認。"""
        taken = {_plain(other.config.name) for other in self.devices}
        name, number = f"{device.config.name} 複本", 2
        while _plain(name) in taken:
            name, number = f"{device.config.name} 複本 {number}", number + 1
        return self.add(replace(device.config, name=name))

    def delete(self, device: SavedDevice) -> None:
        _check_unchanged(device)
        try:
            device.path.unlink(missing_ok=True)
        except OSError as error:
            raise DeviceConfigError(
                f"無法刪除「{device.path}」：{error.strerror or error}", fix="確認有寫入權限"
            ) from error
        self._order(other for other in self.devices if other.path != device.path)

    def _check_name(self, config: DeviceConfig, own: SavedDevice | None = None) -> None:
        for other in self.devices:
            same = _plain(other.config.name) == _plain(config.name)
            if same and (own is None or other.path != own.path):
                raise DeviceConfigError(
                    f"已經有名稱是「{other.config.name}」的裝置", fix="改用其他名稱"
                )

    def _write(self, path: Path, config: DeviceConfig) -> SavedDevice:
        save_config(config, path)
        saved = _read(path)
        self._order([*(other for other in self.devices if other.path != path), saved])
        return saved


def _read(path: Path) -> SavedDevice:
    digest = fingerprint(path)  # 先取得，讀取期間被改過時之後才會發現
    return SavedDevice(path, load_config(path), digest)


def _plain(name: str) -> str:
    return name.strip().casefold()


def _check_unchanged(device: SavedDevice) -> None:
    now = fingerprint(device.path)
    if now is not None and now != device.digest:
        raise DeviceConfigError(
            f"「{device.path.name}」在讀取之後，已被其他程式改過",
            fix="重新讀取後再修改或刪除",
        )


# --- 驅動 ---


def driver_of(config: DeviceConfig, drivers: DriverRegistry) -> Driver:
    """設定使用的驅動；沒有時說明原因，包含已停用的驅動。"""
    if config.driver == SimulatedDriver.type_id:
        return SimulatedDriver()
    try:
        return drivers.get(config.driver)
    except UnknownDriverError as error:
        if not drivers.problems:
            raise DeviceConfigError(error.reason, fix="安裝提供這個驅動的套件後重新啟動") from None
        # 停用的驅動沒有載入，只知道外掛的名稱，因此全部列出。
        reasons = "；".join(f"{p.plugin}（{p.error.reason}）" for p in drivers.problems)
        fixes = "；".join(dict.fromkeys(p.error.fix for p in drivers.problems if p.error.fix))
        raise DeviceConfigError(
            f"{error.reason}。已停用的驅動：{reasons}", fix=fixes or error.fix
        ) from None


def check_config(config: DeviceConfig, driver: Driver) -> None:
    """設定有問題時，丟出列有全部問題的錯誤；不通訊。"""
    issues = find_problems(config, driver)
    if issues:
        raise DeviceConfigError.of(issues)
    if isinstance(driver, SimulatedDriver):  # 只在這台電腦中，可以直接試著產生
        create_device(config, driver)
