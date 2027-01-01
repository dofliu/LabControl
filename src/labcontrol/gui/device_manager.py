"""裝置管理：列出裝置設定與驅動的驗證情形。不會連線。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QMessageBox,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.devicelibrary import DeviceLibrary, SavedDevice, check_config, driver_of
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.device_editor import DeviceEditor, button_line, device_tree, selected_row
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.deviceconfig import DeviceConfig
from labcontrol.io.drivers import DriverRegistry, SimulatedDriver, load_drivers

_ABOUT = (
    "一個裝置記錄驅動、位址、通道的對應與校正，存成一個檔案，在「連接裝置」中選用。這裡只編輯設定，"
    "不會連線。輸出的安全值與限制不在設定中，每次連線前填寫。"
)


class DeviceManager(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        library: DeviceLibrary | None = None,
        drivers: DriverRegistry | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("裝置管理")
        self.resize(860, 640)
        self._library = DeviceLibrary() if library is None else library
        self._drivers = load_drivers() if drivers is None else drivers
        self.devices = device_tree("裝置", ["名稱", "驅動", "位址", "設定"])
        line, buttons = button_line("新增…", "修改…", "複製", "刪除", "重新讀取")
        (self.add_button, self.edit_button, self.copy_button, self.delete_button,
         self.reload_button) = buttons
        self.detail = Hint()
        self.detail.setMinimumHeight(70)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.problems = Hint()
        self.drivers = device_tree("驅動", ["驅動", "情形", "說明"])
        self.drivers.setWordWrap(True)
        self.drivers.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        close = QDialogButtonBox()
        close.addButton("關閉", QDialogButtonBox.ButtonRole.RejectRole)
        close.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(plain_label(_ABOUT))
        layout.addWidget(self.devices, 3)
        layout.addLayout(line)
        layout.addWidget(self.detail)
        layout.addWidget(self.problems)
        layout.addWidget(QLabel("驅動"))
        layout.addWidget(self.drivers, 2)
        layout.addWidget(plain_label(f"資料夾：{self._library.folder}"))
        layout.addWidget(close)

        self.devices.currentItemChanged.connect(self._explain)
        self.devices.itemDoubleClicked.connect(self._edit)
        self.add_button.clicked.connect(self._add)
        self.edit_button.clicked.connect(self._edit)
        self.copy_button.clicked.connect(self._copy)
        self.delete_button.clicked.connect(self._delete)
        self.reload_button.clicked.connect(self._reload)
        self._show_drivers()
        self._show()

    def _show_drivers(self) -> None:
        for driver in (SimulatedDriver(), *self._drivers):
            simulated = driver.device.simulated
            texts = [
                driver.name,
                "可以使用",
                "不會輸出到任何硬體" if simulated else driver.device.verification_label(),
            ]
            self._add_driver(texts)
        for problem in self._drivers.problems:
            error = problem.error
            fix = f"\n修正方式：{error.fix}" if error.fix else ""
            self._add_driver([problem.plugin, "已停用", f"{error.reason}{fix}"])

    def _add_driver(self, texts: list[str]) -> None:
        texts = [visible(text) for text in texts]
        item = QTreeWidgetItem(self.drivers, texts)
        item.setToolTip(2, texts[2].replace("&", "&amp;").replace("<", "&lt;"))

    # --- 清單 ---

    @property
    def selected(self) -> SavedDevice | None:
        row = selected_row(self.devices)
        return self._library.devices[row] if row >= 0 else None

    def _problem(self, device: SavedDevice) -> LabControlError | None:
        try:
            check_config(device.config, driver_of(device.config, self._drivers))
        except LabControlError as error:
            return error
        return None

    def _show(self, chosen: SavedDevice | None = None) -> None:
        """重新列出；選取 ``chosen``，沒有時選取第一個。"""
        self.devices.clear()
        for device in self._library.devices:
            config = device.config
            try:
                driver = driver_of(config, self._drivers)
                name, simulated = driver.name, driver.device.simulated
            except LabControlError:
                name, simulated = config.driver, False
            state = "沒有問題" if self._problem(device) is None else "有問題"
            address = "—" if simulated else config.address
            texts = [self._library.title(device), name, address, state]
            QTreeWidgetItem(self.devices, [visible(text) for text in texts])
        if self._library.devices:
            paths = [device.path for device in self._library.devices]
            row = paths.index(chosen.path) if chosen and chosen.path in paths else 0
            self.devices.setCurrentItem(self.devices.topLevelItem(row))
        self.problems.show_text("\n".join(map(str, self._library.problems)), problem=True)
        self._explain()

    def _explain(self, *_: object) -> None:
        device = self.selected
        usable = device is not None
        self.copy_button.setEnabled(usable)
        self.delete_button.setEnabled(usable)
        self.edit_button.setToolTip("")
        if device is None:
            self.edit_button.setEnabled(False)
            self.detail.show_text("還沒有裝置。按「新增…」建立，沒有硬體時可以先用模擬裝置。")
            return
        try:
            driver_of(device.config, self._drivers)
            self.edit_button.setEnabled(True)
        except LabControlError:
            self.edit_button.setEnabled(False)
            self.edit_button.setToolTip("沒有可以使用的驅動，因此不能修改")
        problem = self._problem(device)
        if problem is not None:
            self.detail.show_text(str(problem), problem=True)
            return
        config = device.config
        names = "、".join(channel.spec.name for channel in config.channels)
        lines = [f"通道：{names or '連接時由裝置查得'}"]
        if config.calibrations:
            lines.append(f"已校正：{'、'.join(config.calibrations)}")
        lines.append(f"檔案：{device.path.name}")
        self.detail.show_text("\n".join(lines))

    # --- 操作 ---

    def _add(self) -> None:
        self._open_editor(None)

    def _edit(self) -> None:
        if self.edit_button.isEnabled():
            self._open_editor(self.selected)

    def _open_editor(self, device: SavedDevice | None) -> None:
        saved: list[SavedDevice] = []

        def save(config: DeviceConfig) -> None:
            library = self._library
            saved.append(library.add(config) if device is None else library.update(device, config))

        config = None if device is None else device.config
        dialog = DeviceEditor(config, self._drivers, save, self)
        dialog.exec()
        dialog.deleteLater()
        if saved:
            self._show(saved[-1])

    def _copy(self) -> None:
        self._attempt("無法複製", lambda: self._library.copy(self.selected))

    def _delete(self) -> None:
        device = self.selected
        if self._agreed(device):
            self._attempt("無法刪除", lambda: self._library.delete(device))

    def _agreed(self, device: SavedDevice) -> bool:
        name = self._library.title(device)
        text = f"刪除「{name}」？檔案「{device.path.name}」會刪除，不能復原。"
        box = QMessageBox(QMessageBox.Icon.Question, "刪除裝置", visible(text), parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        accept = box.addButton("刪除", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        agreed = box.clickedButton() is accept
        box.deleteLater()
        return agreed

    def _attempt(self, title: str, action: Callable[[], SavedDevice | None]) -> None:
        try:
            result = action()
        except LabControlError as error:
            box = QMessageBox(QMessageBox.Icon.Warning, title, visible(str(error)), parent=self)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.exec()
            box.deleteLater()
            return
        self._show(result)

    def _reload(self) -> None:
        chosen = self.selected
        self._library.reload()
        self._show(chosen)
