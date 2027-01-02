"""新增或修改一個裝置設定，以及其中的通道。表單由驅動的說明產生；不和裝置通訊。"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.background import Lookup
from labcontrol.apps.devicelibrary import check_config
from labcontrol.apps.paramtext import exact_number, normalized, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import Quantity
from labcontrol.gui.address_box import AddressBox
from labcontrol.gui.block_dialog import ParamForm
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.calibration import Calibration
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    DeviceConfigError,
    create_device,
    find_problems,
)
from labcontrol.io.drivers import Driver, DriverRegistry, ListedChannel, Setting, SimulatedDriver

_POLL_MS = 50
_MESSAGE_HEIGHT = 90
_KINDS = (
    (ChannelKind.ANALOG, Direction.INPUT),
    (ChannelKind.ANALOG, Direction.OUTPUT),
    (ChannelKind.DIGITAL, Direction.INPUT),
    (ChannelKind.DIGITAL, Direction.OUTPUT),
    (ChannelKind.PWM, Direction.OUTPUT),
    (ChannelKind.SERVO, Direction.OUTPUT),
    (ChannelKind.COUNTER, Direction.INPUT),
)
_UNIT_FIX = "使用 SI 單位，例如 V、Pa、K、rad/s；沒有單位時填 1"


class SettingForm(ParamForm):
    """驅動的設定。必填的項目在填寫之前是空白，不顯示預設值，避免被當成已經填好。"""

    def __init__(self, settings: tuple[Setting, ...], given: Mapping[str, Any]) -> None:
        self._needed = {s.spec.name for s in settings if s.required and s.spec.name not in given}
        super().__init__(tuple(setting.spec for setting in settings), given, {})
        for name, spec in self._specs.items():
            if name in self.units and spec.unit in (None, "1"):
                self.units[name].setVisible(isinstance(given.get(name), Quantity))
            if name not in self._needed:
                continue
            field = self.fields[name]
            if isinstance(field, QComboBox):
                field.setCurrentIndex(-1)
            elif not isinstance(field, QCheckBox):
                field.clear()
            # 核取方塊沒有空白的狀態，因此畫面上的樣子就是使用者的選擇。
            self._start[name] = None if isinstance(field, QCheckBox) else self._entered(name)
            self._explain(name)

    def _explain(self, name: str) -> None:
        if name in self._needed and self._start[name] == self._entered(name):
            self.hints[name].show_text(f"必填。{self._specs[name].description}")
            return
        super()._explain(name)

    def collect(self) -> dict[str, Any]:
        """和 ``params`` 相同，但有錯誤時不移動游標，可以在輸入時呼叫。"""
        return {
            name: self._value(name)
            for name in self._specs
            if name in self._given or self._start[name] != self._entered(name)
        }


def device_tree(label: str, headers: list[str]) -> QTreeWidget:
    tree = QTreeWidget()
    tree.setRootIsDecorated(False)
    tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    tree.setAccessibleName(label)
    tree.setHeaderLabels(headers)
    tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return tree


def selected_row(tree: QTreeWidget) -> int:
    return tree.indexOfTopLevelItem(tree.currentItem()) if tree.currentItem() else -1


def button_line(*names: str) -> tuple[QHBoxLayout, list[QPushButton]]:
    line, found = QHBoxLayout(), []
    for name in names:
        button = QPushButton(name)
        button.setAutoDefault(False)
        line.addWidget(button)
        found.append(button)
    line.addStretch(1)
    return line, found


def describe_range(spec: ChannelSpec) -> str:
    if spec.kind is ChannelKind.DIGITAL:
        return "真或假"
    unit = "" if spec.unit == "1" else f" {spec.unit}"
    return f"{exact_number(spec.minimum)} 到 {exact_number(spec.maximum)}{unit}"


class ChannelDialog(QDialog):
    """按「確定」後，結果在 ``channel``。``taken`` 是其他通道的名稱。"""

    def __init__(
        self,
        driver: Driver,
        channel: ListedChannel | None,
        taken: frozenset[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("新增通道" if channel is None else "修改通道")
        self.resize(600, 680 if driver.channel_settings else 480)
        self.channel = channel
        self._driver, self._taken = driver, taken
        self.name = QLineEdit()
        self.name.setPlaceholderText("例如 AI0；以英文字母開頭，只含英文字母、數字與底線")
        self.kind = QComboBox()
        for kind, direction in _KINDS:
            self.kind.addItem(f"{kind.label}{direction.label}", (kind, direction))
        self.unit = QLineEdit("V")
        self.unit.setToolTip(_UNIT_FIX)
        self.low, self.high = QLineEdit(), QLineEdit()
        for box, label in ((self.name, "通道的名稱"), (self.kind, "通道的種類"),
                           (self.unit, "通道的單位"), (self.low, "下限"), (self.high, "上限")):
            box.setAccessibleName(label)
        self._pin = ""
        if channel is not None:
            spec = channel.spec
            self.name.setText(spec.name)
            self._pin = "" if spec.pin == spec.name else spec.pin
            self.kind.setCurrentIndex(_KINDS.index((spec.kind, spec.direction)))
            if spec.kind.ranged:
                self.low.setText(exact_number(float(spec.minimum)))
                self.high.setText(exact_number(float(spec.maximum)))
            if spec.kind is ChannelKind.ANALOG:
                self.unit.setText(spec.unit)
        self.pin = QLineEdit(self._pin)
        self.pin.setAccessibleName("腳位")
        self.pin.setPlaceholderText("可以留白；多個通道使用同一支腳位時填相同的名稱，兩支以加號分開")
        self.form = SettingForm(
            self._driver.channel_settings or (), {} if channel is None else channel.settings
        )
        self._rows = rows = QFormLayout()
        rows.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        rows.addRow("名稱", self.name)
        rows.addRow("種類", self.kind)
        rows.addRow("單位", self.unit)
        self._range = QWidget()
        line = QHBoxLayout(self._range)
        line.setContentsMargins(0, 0, 0, 0)
        for widget in (self.low, QLabel("到"), self.high):
            line.addWidget(widget, 1 if isinstance(widget, QLineEdit) else 0)
        rows.addRow("範圍", self._range)
        rows.addRow("腳位", self.pin)
        self.message = Hint()
        buttons = QDialogButtonBox()
        self.ok_button = buttons.addButton("確定", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addLayout(rows)
        inner.addWidget(self.form)
        inner.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(_scrolled(content), 1)  # 設定較多的驅動，說明換行後會超過視窗的高度
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        for box in (self.name, self.unit, self.low, self.high, self.pin):
            box.textChanged.connect(self._explain)
        self.kind.currentIndexChanged.connect(self._explain)
        self.form.edited.connect(self._explain)
        self._explain()
        self.name.setFocus()

    def _built(self) -> ListedChannel:
        name, (kind, direction) = self.name.text().strip(), self.kind.currentData()
        if not name:
            raise LabControlError("沒有填寫名稱", fix="填入裝置的通道名稱，例如 AI0")
        if name in self._taken:
            raise LabControlError(f"已經有通道「{name}」", fix="改用其他名稱")
        limits: dict[str, Any] = {}
        if kind.ranged:
            for key, box, label in (("minimum", self.low, "下限"), ("maximum", self.high, "上限")):
                if not normalized(box.text()):
                    raise LabControlError(f"沒有填寫{label}", fix="填入裝置可以使用的範圍")
                limits[key] = parse_number(box.text(), label)
            if limits["minimum"] >= limits["maximum"]:
                raise LabControlError("下限須小於上限", fix="改正範圍")
        if kind is ChannelKind.ANALOG:
            limits["unit"] = self.unit.text().strip()
        spec = ChannelSpec(name, kind, direction, pin=self.pin.text().strip(), **limits)
        try:
            spec.check_units()
        except LabControlError as error:
            raise LabControlError(error.reason, fix=_UNIT_FIX) from error
        found = ListedChannel(spec, self.form.collect())
        sample = DeviceConfig("檢查", self._driver.type_id, "檢查", channels=(found,))
        issues = [x for x in find_problems(sample, self._driver) if x.channel is not None]
        if issues:
            raise DeviceConfigError.of(tuple(issues))
        if isinstance(self._driver, SimulatedDriver):
            create_device(sample, self._driver)
        return found

    def _explain(self, *_: object) -> None:
        kind = self.kind.currentData()[0]
        self._rows.setRowVisible(self.unit, kind is ChannelKind.ANALOG)
        self._rows.setRowVisible(self._range, kind.ranged)
        unit = {ChannelKind.SERVO: "s", ChannelKind.COUNTER: "1"}.get(
            kind, self.unit.text().strip()
        )
        label = self._rows.labelForField(self._range)
        label.setText(f"範圍（{visible(unit)}）" if unit not in ("", "1") else "範圍")
        try:
            self._built()
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            self.ok_button.setEnabled(False)
        else:
            self.message.show_text("")
            self.ok_button.setEnabled(True)

    def accept(self) -> None:
        try:
            self.channel = self._built()
        except LabControlError:  # 按 Enter 也不可略過
            self._explain()
            return
        super().accept()


class DeviceEditor(QDialog):
    """按「儲存」時呼叫 ``save``；它丟出錯誤時顯示原因，對話框保持開啟。

    ``config`` 是 None 時新增。已有的設定不能改用其他驅動，因為通道與設定的意義都不同。
    """

    def __init__(
        self,
        config: DeviceConfig | None,
        drivers: DriverRegistry,
        save: Callable[[DeviceConfig], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("新增裝置" if config is None else "修改裝置")
        self.resize(760, 680)
        self._save = save
        self._known = {driver.type_id: driver for driver in (SimulatedDriver(), *drivers)}
        self._listed: dict[str, list[ListedChannel]] = {}  # 各驅動列出的通道
        self._calibrations: dict[str, Calibration] = {}
        self._given: Mapping[str, Any] = {}
        self._listing: tuple[str, Lookup] | None = None

        self.name = QLineEdit()
        self.name.setPlaceholderText("例如 水槽的感測器")
        self.name.setAccessibleName("裝置的名稱")
        self.kind = QComboBox()
        self.kind.setAccessibleName("驅動")
        for driver in self._known.values():
            label = driver.device.verification_label()
            text = driver.name if driver.device.simulated else f"{driver.name}（{label}）"
            self.kind.addItem(visible(text), driver.type_id)
        self.address = AddressBox("位址")
        self.list_button = QPushButton("重新列出")
        self.list_button.setAutoDefault(False)
        self.list_button.setToolTip("列出可以嘗試連線的位置，不會連線")
        self.timeout = QLineEdit("1")
        self.timeout.setAccessibleName("逾時時間")
        self.timeout.setToolTip("每次讀寫最長等待的時間")
        if config is not None:
            self.name.setText(config.name)
            self.kind.setCurrentIndex(self.kind.findData(config.driver))
            self.kind.setEnabled(False)
            self.kind.setToolTip("要改用其他驅動時，新增另一個裝置")
            self.address.setEditText(config.address)
            self.timeout.setText(exact_number(float(config.timeout)))
            self._listed[config.driver] = list(config.channels)
            self._calibrations = dict(config.calibrations)
            self._given = config.settings

        self.form: SettingForm | None = None
        self._form_place = QVBoxLayout()
        self.channels = device_tree("通道", ["名稱", "種類", "範圍", "設定", "校正"])
        self.channels.setMinimumHeight(150)
        line, buttons = button_line("新增…", "修改…", "複製", "刪除")
        self.add_button, self.edit_button, self.copy_button, self.remove_button = buttons
        self._channel_part = QWidget()
        part = QVBoxLayout(self._channel_part)
        part.setContentsMargins(0, 0, 0, 0)
        part.addWidget(QLabel("通道"))
        part.addWidget(self.channels, 1)
        part.addLayout(line)
        self.discovered = plain_label("通道在連接時由裝置查得，不必列出。")
        self.calibrations = device_tree("校正", ["通道", "方法", "換算", "日期", "依據"])
        self.calibrations.setMinimumHeight(80)
        line, (self.drop_button,) = button_line("移除校正")
        self._calibration_part = QWidget()
        part = QVBoxLayout(self._calibration_part)
        part.setContentsMargins(0, 0, 0, 0)
        part.addWidget(QLabel("校正"))
        part.addWidget(self.calibrations)
        part.addLayout(line)
        about = plain_label("校正在「連接裝置」中進行，再存回裝置設定；換感測器後須重新校正。")
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("儲存", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._rows = rows = QFormLayout()
        rows.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        rows.addRow("名稱", self.name)
        rows.addRow("驅動", self.kind)
        self._place = QWidget()
        place = QHBoxLayout(self._place)
        place.setContentsMargins(0, 0, 0, 0)
        place.addWidget(self.address, 1)
        place.addWidget(self.list_button)
        rows.addRow("位址", self._place)
        rows.addRow("逾時時間（s）", self.timeout)
        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addLayout(rows)
        inner.addLayout(self._form_place)
        inner.addWidget(self._channel_part, 1)
        inner.addWidget(self.discovered)
        inner.addWidget(self._calibration_part)
        inner.addWidget(about)
        inner.addStretch(0)
        layout = QVBoxLayout(self)
        messages = _scrolled(self.message)
        messages.setFixedHeight(_MESSAGE_HEIGHT)
        layout.addWidget(_scrolled(content), 1)
        layout.addWidget(messages)
        layout.addWidget(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self.kind.currentIndexChanged.connect(self._driver_changed)
        for box in (self.name, self.timeout):
            box.textChanged.connect(self._explain)
        self.address.editTextChanged.connect(self._explain)
        self.list_button.clicked.connect(self._list)
        self.add_button.clicked.connect(lambda: self._edit_channel(-1))
        for signal in (self.edit_button.clicked, self.channels.itemDoubleClicked):
            signal.connect(lambda: self._edit_channel(selected_row(self.channels)))
        self.copy_button.clicked.connect(self._copy_channel)
        self.remove_button.clicked.connect(self._remove_channel)
        self.drop_button.clicked.connect(self._drop_calibration)
        self.channels.currentItemChanged.connect(self._show_buttons)
        self.calibrations.currentItemChanged.connect(self._show_buttons)
        self._show_driver()
        self.name.setFocus()

    # --- 驅動與位址 ---

    @property
    def driver(self) -> Driver:
        return self._known[self.kind.currentData()]

    @property
    def _channels(self) -> list[ListedChannel]:
        return self._listed.setdefault(self.driver.type_id, [])

    def _driver_changed(self) -> None:
        self.address.clear()
        self.address.setEditText("")
        self._show_driver()

    def _show_driver(self) -> None:
        driver = self.driver
        if self.form is not None:
            self._form_place.removeWidget(self.form)
            self.form.hide()
            self.form.deleteLater()
        self.form = SettingForm(driver.settings, self._given)
        self.form.edited.connect(self._explain)
        self._form_place.addWidget(self.form)
        self.form.setVisible(bool(driver.settings))
        simulated = isinstance(driver, SimulatedDriver)
        self._rows.setRowVisible(self._place, not simulated)
        self.address.describe(driver.place, driver.example, listed=driver.searchable)
        self.list_button.setVisible(driver.searchable)
        if simulated and not self.address.place:
            self.address.setEditText(driver.targets()[0].address)
        self._channel_part.setVisible(driver.channel_settings is not None)
        self.discovered.setVisible(driver.channel_settings is None)
        self._show_channels()
        if not simulated and driver.searchable:
            self._list()

    def _list(self) -> None:
        driver = self.driver
        self._listing = driver.type_id, Lookup(driver.targets)
        self.list_button.setEnabled(False)
        self._timer.start()

    def _poll(self) -> None:
        if self._listing is None or not self._listing[1].done:
            return
        (type_id, lookup), self._listing = self._listing, None
        self._timer.stop()
        self.list_button.setEnabled(True)
        if type_id == self.driver.type_id:  # 無法列出時仍可直接輸入
            self.address.show_targets(lookup.result or ())
            self._explain()

    # --- 通道與校正 ---

    def _show_channels(self, selected: int = -1) -> None:
        self.channels.clear()
        labels = {s.spec.name: s.spec.label for s in self.driver.channel_settings or ()}
        for channel in self._channels:
            spec = channel.spec
            settings = "，".join(
                f"{labels.get(name, name)} {_shown(value)}"
                for name, value in channel.settings.items()
            )
            calibrated = "已校正" if spec.name in self._calibrations else ""
            texts = [spec.name, spec.label, describe_range(spec), settings, calibrated]
            QTreeWidgetItem(self.channels, [visible(text) for text in texts])
        if 0 <= selected < len(self._channels):
            self.channels.setCurrentItem(self.channels.topLevelItem(selected))
        self.calibrations.clear()
        for name, found in self._calibrations.items():
            texts = [
                name,
                found.method.label,
                f"{found.raw_unit} → {found.unit}",
                found.day.isoformat(),
                found.basis,
            ]
            QTreeWidgetItem(self.calibrations, [visible(text) for text in texts])
        self._calibration_part.setVisible(bool(self._calibrations))
        self._show_buttons()
        self._explain()

    def _show_buttons(self, *_: object) -> None:
        for button in (self.edit_button, self.copy_button, self.remove_button):
            button.setEnabled(selected_row(self.channels) >= 0)
        self.drop_button.setEnabled(selected_row(self.calibrations) >= 0)

    def _edit_channel(self, row: int) -> None:
        """``row`` 是 -1 時新增。"""
        channels = self._channels
        old = channels[row] if row >= 0 else None
        taken = frozenset(c.spec.name for c in channels if c is not old)
        dialog = ChannelDialog(self.driver, old, taken, self)
        accepted, new = dialog.exec() == QDialog.DialogCode.Accepted, dialog.channel
        dialog.deleteLater()
        if not accepted:
            return
        if old is None:
            channels.append(new)
            row = len(channels) - 1
        else:
            channels[row] = new
            if old.spec.name in self._calibrations and new.spec.name != old.spec.name:
                self._calibrations[new.spec.name] = self._calibrations.pop(old.spec.name)
        self._show_channels(row)

    def _copy_channel(self) -> None:
        """複本放在後面，名稱的編號加 1；校正屬於原本的感測器，不複製。"""
        row, channels = selected_row(self.channels), self._channels
        channel = channels[row]
        taken = {c.spec.name for c in channels}
        name = channel.spec.name
        while name in taken:
            name = _next_name(name)
        pin = "" if channel.spec.pin == channel.spec.name else channel.spec.pin
        spec = _renamed(channel.spec, name, pin)
        channels.insert(row + 1, ListedChannel(spec, channel.settings))
        self._show_channels(row + 1)

    def _remove_channel(self) -> None:
        row = selected_row(self.channels)
        self._calibrations.pop(self._channels.pop(row).spec.name, None)
        self._show_channels(min(row, len(self._channels) - 1))

    def _drop_calibration(self) -> None:
        del self._calibrations[tuple(self._calibrations)[selected_row(self.calibrations)]]
        self._show_channels(selected_row(self.channels))

    # --- 檢查與儲存 ---

    def _built(self) -> DeviceConfig:
        if not self.name.text().strip():
            raise LabControlError("沒有填寫名稱", fix="填入容易分辨的名稱")
        if not self.address.place:
            raise LabControlError("沒有填寫位址", fix="選擇或輸入裝置的位址")
        config = DeviceConfig(
            self.name.text().strip(),
            self.driver.type_id,
            self.address.place,
            parse_number(self.timeout.text(), "逾時時間"),
            self.form.collect(),
            tuple(self._channels) if self.driver.channel_settings is not None else (),
            self._calibrations,
        )
        check_config(config, self.driver)
        return config

    def _explain(self, *_: object) -> None:
        try:
            self._built()
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            self.save_button.setEnabled(False)
        else:
            self.message.show_text("可以儲存。沒有連線，不代表裝置可以使用。")
            self.save_button.setEnabled(True)

    def accept(self) -> None:
        try:
            self._save(self._built())
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()


def _scrolled(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidget(content)
    return area


def _shown(value: Any) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    return f"{value.value} {value.unit}" if isinstance(value, Quantity) else str(value)


def _next_name(name: str) -> str:
    """AI0 → AI1；沒有編號時加上 2。"""
    found = re.search(r"\d+$", name)
    if found is None:
        return f"{name}2"
    return f"{name[: found.start()]}{int(found[0]) + 1:0{len(found[0])}d}"


def _renamed(spec: ChannelSpec, name: str, pin: str) -> ChannelSpec:
    # 數位與 PWM 的範圍由種類決定，不可再指定。
    limits = {}
    if spec.kind.ranged:
        limits = {"minimum": spec.minimum, "maximum": spec.maximum, "unit": spec.unit}
    return ChannelSpec(name, spec.kind, spec.direction, pin=pin, **limits)
