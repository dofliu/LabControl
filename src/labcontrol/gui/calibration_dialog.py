"""校正一個通道：讀取目前的值、填入參考值，預覽換算與殘差後套用。

只有讀取時才連線，而且只選用這個輸入通道，因此校正期間不會輸出。
"""

from __future__ import annotations

import threading
from datetime import date

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.background import Lookup
from labcontrol.apps.calibration_tool import (
    Measured,
    build,
    describe_measured,
    measure,
    residuals,
)
from labcontrol.apps.paramtext import exact_number, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import same_unit
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.calibration import CalibratedDevice, Calibration, Method
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction
from labcontrol.io.simulated import SimulatedDevice

_POLL_MS = 30
_RAW, _REFERENCE, _RESIDUAL = range(3)
_ABOUT_INPUT = (
    "在幾個已知的物理量下，按「讀取目前的值」，再填入標準器量得的參考值。讀取時只使用這個輸入"
    "通道，不會輸出。"
)
_ABOUT_REAL = "每次讀取都會重新連線，控制板可能重新開機。"
_ABOUT_OUTPUT = (
    "校正期間不會輸出。填入先前送出的命令（原始值），以及當時以標準器量得的物理量（參考值）。"
)


class CalibrationDialog(QDialog):
    """按「套用」或「移除校正」後，結果在 ``calibration``；移除時是 None。

    ``unit`` 是模型使用的單位。``calibration`` 是目前的校正，用來填入各欄；它只保存 SI 的數值，
    因此以 °C 填寫的參考值再次開啟時是 K。
    """

    def __init__(
        self,
        device: Device,
        channel: ChannelSpec,
        unit: str,
        calibration: Calibration | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(visible(f"校正通道「{channel.name}」"))
        self.resize(720, 680)
        self.calibration = calibration
        self._device, self._channel, self._unit = device, channel, unit
        self._reading: Lookup[Measured | None] | None = None
        self._target = 0  # 讀值要填入的列
        self._cancelled = threading.Event()
        self._closing = False
        self._previous: Calibration | None = None  # 開始讀取時可以使用的校正

        reads = channel.direction is Direction.INPUT
        about = _ABOUT_INPUT if reads else _ABOUT_OUTPUT
        if reads and not device.simulated:
            about += _ABOUT_REAL
        self.method = QComboBox()
        for method in (Method.LINEAR, Method.TWO_POINT, Method.TABLE):
            self.method.addItem(method.label, method)
        self.method.setToolTip(
            "多點最小平方：直線，至少 3 點。兩點：直線，剛好 2 點。查表：相鄰兩點之間以直線內插"
        )
        self.unit = QLineEdit(unit)
        self.unit.setPlaceholderText("例如 degC、bar、rpm；沒有單位時填 1")
        self.source = QLineEdit("0")
        self.source.setToolTip("只用於模擬裝置：設定這個通道的原始值，再按「讀取目前的值」")
        raw = "占空比" if channel.kind is ChannelKind.PWM else f"原始值{_bracketed(channel.unit)}"
        self.table = QTableWidget(0, 3)
        self._raw_title = raw
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(170)
        self.read_button = QPushButton("讀取目前的值")
        self.add_button = QPushButton("新增一點")
        self.remove_button = QPushButton("刪除選取的點")
        self.reading = Hint()
        self.low, self.high = QLineEdit(), QLineEdit()
        for box, name in ((self.low, "最小"), (self.high, "最大")):
            box.setPlaceholderText(f"{name}，留白時是校正點的範圍")
            box.setToolTip("直線確實適用於較大的範圍時才填寫；校正點之外是外插，沒有量測的依據")
        self.day = QLineEdit()
        self.day.setPlaceholderText("年-月-日，例如 2027-01-31")
        today = QPushButton("今天")
        today.setAutoDefault(False)
        self.today_button = today
        self.basis = QLineEdit()
        self.basis.setPlaceholderText("標準器的名稱、型號或文件")
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        for box, name in (
            (self.method, "校正方法"),
            (self.unit, "參考值的單位"),
            (self.source, "模擬的原始值"),
            (self.table, "校正點"),
            (self.low, "可以使用的最小原始值"),
            (self.high, "可以使用的最大原始值"),
            (self.day, "校正日期"),
            (self.basis, "校正依據"),
        ):
            box.setAccessibleName(name)

        top = QFormLayout()
        top.addRow("方法", self.method)
        top.addRow("參考值的單位", self.unit)
        simulated = reads and isinstance(device, SimulatedDevice)
        if simulated:
            top.addRow(f"模擬的原始值{_bracketed(channel.unit)}", self.source)
        actions = QHBoxLayout()
        for button in (self.read_button, self.add_button, self.remove_button):
            button.setAutoDefault(False)
            actions.addWidget(button)
        actions.addStretch(1)
        self.read_button.setVisible(reads)
        bottom = QFormLayout()
        bottom.addRow(f"可以使用的{raw}", _line(self.low, QLabel("到"), self.high))
        bottom.addRow("日期", _line(self.day, today))
        bottom.addRow("依據", self.basis)
        buttons = QDialogButtonBox()
        self.apply_button = buttons.addButton("套用", QDialogButtonBox.ButtonRole.AcceptRole)
        self.clear_button = buttons.addButton(
            "移除校正", QDialogButtonBox.ButtonRole.DestructiveRole
        )
        self.clear_button.setVisible(calibration is not None)
        self.clear_button.setAutoDefault(False)
        self.cancel_button = buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.clear_button.clicked.connect(self._clear)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(self.message)
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.addLayout(top)
        body.addWidget(self.table, 2)
        body.addLayout(actions)
        layout = QVBoxLayout(self)
        layout.addWidget(plain_label(about))
        layout.addWidget(self._body, 2)
        layout.addWidget(self.reading)
        layout.addLayout(bottom)
        layout.addWidget(area, 1)
        layout.addWidget(buttons)
        self.reading.show_text("")

        self._fill(calibration)
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self.method.currentIndexChanged.connect(self._explain)
        for box in (self.unit, self.low, self.high, self.day, self.basis):
            box.textChanged.connect(self._explain)
        self.table.itemChanged.connect(self._explain)
        self.read_button.clicked.connect(self._read)
        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        today.clicked.connect(lambda: self.day.setText(date.today().isoformat()))
        self._explain()

    # --- 校正點 ---

    def _fill(self, calibration: Calibration | None) -> None:
        if calibration is None:
            return
        self.method.setCurrentIndex(self.method.findData(calibration.method))
        self.unit.setText(calibration.unit)
        for pair in zip(calibration.raw, calibration.reference, strict=True):
            self._append(*map(exact_number, pair))
        if calibration.usable is not None:
            self.low.setText(exact_number(calibration.usable[0]))
            self.high.setText(exact_number(calibration.usable[1]))
        self.day.setText(calibration.day.isoformat())
        self.basis.setText(calibration.basis)

    def _append(self, raw: str = "", reference: str = "") -> int:
        row = self.table.rowCount()
        with QSignalBlocker(self.table):
            self.table.insertRow(row)
            for column, text in ((_RAW, raw), (_REFERENCE, reference), (_RESIDUAL, "")):
                item = QTableWidgetItem(text)
                if column == _RESIDUAL:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, column, item)
        return row

    def _points(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (self.table.item(row, _RAW).text(), self.table.item(row, _REFERENCE).text())
            for row in range(self.table.rowCount())
        )

    def _add(self) -> None:
        row = self._append()
        self._explain()
        self.table.setCurrentCell(row, _RAW)
        self.table.editItem(self.table.item(row, _RAW))

    def _remove(self) -> None:
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
        self._explain()

    # --- 讀取 ---

    def _read(self) -> None:
        """把平均值填入還沒有原始值的選取列，沒有時加在最後。"""
        if isinstance(self._device, SimulatedDevice):
            try:
                value = parse_number(self.source.text(), "模擬的原始值")
                self._device.set_input(self._channel.name, value)
            except LabControlError as error:
                self.reading.show_text(str(error), problem=True)
                return
        row = self.table.currentRow()
        empty = 0 <= row < self.table.rowCount() and not self.table.item(row, _RAW).text().strip()
        self._target = row if empty else -1
        try:
            self._previous = self._built()
        except LabControlError:
            self._previous = None
        device, name = self._device, self._channel.name
        self._reading = Lookup(lambda: measure(device, name, cancelled=self._cancelled.is_set))
        self._body.setEnabled(False)
        self.reading.show_text("讀取中…")
        self._timer.start()
        self._explain()

    def _poll(self) -> None:
        if self._reading is None or not self._reading.done:
            return
        self._timer.stop()
        lookup, self._reading = self._reading, None
        if self._closing:
            super().reject()
            return
        self._body.setEnabled(True)
        if lookup.error is not None:
            error = lookup.error
            text = (
                str(error)
                if isinstance(error, LabControlError)
                else f"發生未預期的錯誤：{type(error).__name__}：{error}"
            )
            self.reading.show_text(text, problem=True)
        elif lookup.result is not None:
            measured = lookup.result
            self.reading.show_text(
                describe_measured(measured, self._channel, self._previous),
                problem=measured.clipped,
            )
            row = self._target if self._target >= 0 else self._append()
            with QSignalBlocker(self.table):
                self.table.item(row, _RAW).setText(f"{measured.mean:.9g}")
            self.table.setCurrentCell(row, _REFERENCE)
            self.table.setFocus()
            self.table.editItem(self.table.item(row, _REFERENCE))
        self._explain()

    # --- 預覽 ---

    def _built(self) -> Calibration:
        found = build(
            self.method.currentData(),
            self._points(),
            raw_unit=self._channel.unit,
            unit=self.unit.text(),
            day=self.day.text(),
            basis=self.basis.text(),
            usable=(self.low.text(), self.high.text()),
        )
        CalibratedDevice(self._device, {self._channel.name: found})  # 和通道合不合
        return found

    def _explain(self) -> None:
        points = self._points()
        try:
            found = self._built()
        except LabControlError as error:
            found, shown = None, (None,) * len(points)
            self.message.show_text(str(error), problem=True)
        else:
            shown = residuals(found, points)
            lines = list(found.describe())
            if not same_unit(found.unit, self._unit):
                lines.append(
                    f"注意：模型的通道使用 {self._unit}，這個校正的結果是 {found.unit}，"
                    "套用後仍不能連線"
                )
            self.message.show_text("\n".join(lines))
        unit = "" if found is None else _bracketed(found.unit)
        given = self.unit.text().strip()
        reference = f"參考值{_bracketed(given)}"
        with QSignalBlocker(self.table):
            self.table.setHorizontalHeaderLabels(
                [self._raw_title, visible(reference), f"殘差{unit}"]
            )
            for row, value in enumerate(shown):
                self.table.item(row, _RESIDUAL).setText("—" if value is None else f"{value:.4g}")
        self.apply_button.setEnabled(found is not None and self._reading is None)
        self.clear_button.setEnabled(self._reading is None)

    # --- 結束 ---

    def accept(self) -> None:
        if self._reading is not None:
            return
        try:
            self.calibration = self._built()
        except LabControlError:  # 按 Enter 也不可略過
            self._explain()
            return
        super().accept()

    def _clear(self) -> None:
        self.calibration = None
        super().accept()

    def reject(self) -> None:
        """讀取還沒結束時，等連線關閉後才離開，否則接著的連線會失敗。"""
        if self._reading is None:
            super().reject()
            return
        self._cancelled.set()
        self._closing = True
        self.cancel_button.setEnabled(False)
        self.reading.show_text("正在結束讀取並關閉連線…")


def _bracketed(unit: str | None) -> str:
    return "" if unit in (None, "", "1") else f"（{unit}）"


def _line(*widgets: QWidget) -> QWidget:
    line = QWidget()
    layout = QHBoxLayout(line)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget, 1 if isinstance(widget, QLineEdit) else 0)
    return line
