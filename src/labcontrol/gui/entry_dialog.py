"""直接輸入數值的對話框：矩陣、向量或一個數字，也可以由試算表貼上。"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.workspace import Variable, WorkspaceError
from labcontrol.apps.entry import parse_values
from labcontrol.core.errors import LabControlError
from labcontrol.gui.console_text import fixed_font
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.gui.variable_dialog import UNIT_EXAMPLE, may_be_temperature, temperature_box


class EntryDialog(QDialog):
    """按「加入工作區」後，結果在 ``variables``。"""

    def __init__(self, name: str = "A", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("輸入數值")
        self.resize(560, 460)
        self.variables: tuple[Variable, ...] = ()
        self.name = QLineEdit(name)
        self.values = QPlainTextEdit()
        self.values.setFont(fixed_font())
        self.values.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.values.setTabChangesFocus(True)
        self.values.setPlaceholderText("3  -2\n-2  5")
        self.matrix = QCheckBox("只有一列或一欄時也當成矩陣")
        self.matrix.setToolTip("沒有勾選時是向量，只有一個數字時是純量")
        self.unit = QLineEdit()
        self.unit.setPlaceholderText(UNIT_EXAMPLE)
        self.temperature = temperature_box(None)
        self.note = QLineEdit()
        self.message = Hint()
        self._form = form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("名稱", self.name)
        form.addRow(
            plain_label("一行是一列，數字之間以空白、逗號或 Tab 分隔；也可以由試算表複製後貼上。")
        )
        form.addRow("數值", self.values)
        form.addRow("", self.matrix)
        form.addRow("單位", self.unit)
        form.addRow("溫度的種類", self.temperature)
        form.addRow("說明", self.note)
        buttons = QDialogButtonBox()
        self.add_button = buttons.addButton("加入工作區", QDialogButtonBox.ButtonRole.AcceptRole)
        self.add_button.setDefault(True)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form, 1)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        for line in (self.name, self.unit):
            line.textChanged.connect(self._edited)
        self.values.textChanged.connect(self._edited)
        self.matrix.toggled.connect(self._edited)
        self.temperature.activated.connect(self._edited)
        self._edited()
        self.values.setFocus()

    def variable(self) -> Variable:
        """目前輸入的變數；不合規定時丟出說明原因的錯誤。"""
        values = parse_values(self.values.toPlainText(), matrix=self.matrix.isChecked())
        unit = self.unit.text().strip() or None
        temperature = None
        if may_be_temperature(unit):
            temperature = self.temperature.currentData()
            if temperature is None:
                raise WorkspaceError(f"單位「{unit}」可能是溫度或溫差", fix="選擇溫度的種類")
        return Variable(
            self.name.text().strip(), values, unit, temperature=temperature, note=self.note.text()
        )

    def _edited(self) -> None:
        """輸入時就顯示大小與問題，加入之前可以確認列數與欄數。"""
        unit = self.unit.text().strip() or None
        self._form.setRowVisible(self.temperature, may_be_temperature(unit))
        try:
            variable = self.variable()
        except LabControlError as error:
            self.add_button.setEnabled(False)
            empty = not self.values.toPlainText().strip()
            self.message.show_text("" if empty else str(error), problem=True)
            return
        self.add_button.setEnabled(True)
        self.message.show_text(f"內容：{variable.describe()}")

    def accept(self) -> None:
        try:
            self.variables = (self.variable(),)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()
