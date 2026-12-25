"""選擇一組訊號的表格：每列是算式中的名稱、輸出、元素與換算單位。"""

from __future__ import annotations

import re

from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.binding import BindingError, SignalBinding, SignalsBinding
from labcontrol.core.errors import visible
from labcontrol.core.expression import normalize
from labcontrol.core.model import Model
from labcontrol.core.signals import SignalKind
from labcontrol.engine.compiler import Plan, Signal

_HEADS = ("名稱", "輸出", "元素", "換算單位")


class _Row:
    """一列的欄位；輸出是純量時不需要元素，不是數值時不能換算單位。"""

    def __init__(self, rows: SignalRows) -> None:
        self._rows = rows
        self.name, self.box, self.element, self.unit = (
            QLineEdit(),
            QComboBox(),
            QLineEdit(),
            QLineEdit(),
        )
        self.remove = QPushButton("移除")
        for field, label in zip(self.fields, (*_HEADS, "移除這個訊號"), strict=True):
            field.setAccessibleName(label)
        self.box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.box.setMinimumContentsLength(10)
        for label, ref in rows.options:
            self.box.addItem(label, ref)
        self.box.setCurrentIndex(-1)
        self.box.currentIndexChanged.connect(self.show_output)
        self.show_output()

    @property
    def fields(self) -> tuple[QWidget, ...]:
        return self.name, self.box, self.element, self.unit, self.remove

    @property
    def output(self) -> Signal | None:
        return self._rows.signals.get(self.box.currentData())

    def show_output(self) -> None:
        """依選擇的輸出，決定哪些欄位可以填寫。"""
        output = self.output
        shape = output.shape if output else ()
        self.element.setEnabled(bool(shape))
        self.element.clear()
        self.element.setPlaceholderText("×".join(map(str, shape)))
        self.element.setToolTip(
            f"第幾{'列、第幾欄，例如 1, 2' if len(shape) == 2 else '個，例如 1'}" if shape else ""
        )
        number = output is not None and output.port.kind is SignalKind.NUMBER
        self.unit.setEnabled(number)
        self.unit.clear()
        self.unit.setPlaceholderText((output.port.unit or "未指定") if number else "")

    def load(self, name: str, binding: SignalBinding) -> None:
        """填入先前的設定；模型中已經沒有的輸出留白。"""
        self.name.setText(name)
        ref = (binding.block_id, binding.port)
        self.box.setCurrentIndex(
            next((i for i, x in enumerate(self._rows.options) if x[1] == ref), -1)
        )
        self.show_output()
        if self.element.isEnabled():
            self.element.setText(", ".join(map(str, binding.element)))
        if self.unit.isEnabled():
            self.unit.setText(binding.unit or "")

    def value(self) -> tuple[str, SignalBinding]:
        name, output = normalize(self.name.text()), self.output
        if output is None:
            raise BindingError(f"訊號 {name} 還沒有選擇輸出", fix="選擇輸出，或移除這一列")
        parts = [x for x in re.split(r"[,、\s]+", normalize(self.element.text())) if x]
        if not all(re.fullmatch("[0-9]{1,9}", x) for x in parts):
            raise BindingError(
                f"訊號 {name} 的元素「{self.element.text()}」不是編號",
                fix="填入編號，例如 2 或 1, 3",
            )
        unit = self.unit.text().strip() or None
        return name, SignalBinding(*output.ref, unit, tuple(map(int, parts)))


class SignalRows(QWidget):
    """使用者可以增減的訊號。"""

    def __init__(self, plan: Plan, model: Model, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.signals = {signal.ref: signal for signal in plan.signals}
        # 依加入模型的順序；不列出算式不能使用的列舉。
        self.options = [
            (visible(f"{name} {signal.port.label}"), ref)
            for path, name, _ in model.walk()
            for ref, signal in self.signals.items()
            if ref[0] == path and signal.port.kind is not SignalKind.ENUM
        ]
        self.rows: list[_Row] = []
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._heads = [QLabel(text) for text in _HEADS]
        for column, (head, stretch) in enumerate(zip(self._heads, (2, 6, 2, 3), strict=True)):
            self._grid.addWidget(head, 0, column)
            self._grid.setColumnStretch(column, stretch)
        self.add_button = QPushButton("加入訊號")
        self.add_button.clicked.connect(lambda: self.add())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._grid)
        layout.addWidget(self.add_button)
        self._show()

    def add(self, name: str = "", binding: SignalBinding | None = None) -> _Row:
        row = _Row(self)
        self.rows.append(row)
        if binding is not None:
            row.load(name, binding)
        else:
            row.name.setText(name or self._free_name())
            row.box.setCurrentIndex(0 if self.options else -1)
        row.remove.clicked.connect(lambda: self._remove(row))
        self._show()
        return row

    def _free_name(self) -> str:
        used = {row.name.text() for row in self.rows}
        names = ["x", "y", "z", *(f"x{i}" for i in range(1, len(used) + 2))]
        return next(name for name in names if name not in used)

    def _remove(self, row: _Row) -> None:
        self.rows.remove(row)
        for field in row.fields:
            self._grid.removeWidget(field)
            field.hide()
            field.deleteLater()
        self._show()

    def _show(self) -> None:
        for number, row in enumerate(self.rows, 1):
            for column, field in enumerate(row.fields):
                self._grid.addWidget(field, number, column)
        for head in self._heads:
            head.setVisible(bool(self.rows))

    def binding(self) -> SignalsBinding:
        """目前的選擇；沒有填完時丟出說明原因的錯誤。"""
        return SignalsBinding(tuple(row.value() for row in self.rows))
