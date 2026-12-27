"""修改變數的名稱、單位與說明。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.workspace import Variable, WorkspaceError
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature, UnitError, is_temperature
from labcontrol.gui.labels import Hint, plain_label

_CONVERT, _RELABEL = "convert", "relabel"
UNIT_EXAMPLE = "例如 V、rad/s；空白表示未指定，無單位填 1"


def temperature_box(chosen: Temperature | None) -> QComboBox:
    box = QComboBox()
    box.addItem("還沒有選擇", None)
    box.addItem("溫度", Temperature.ABSOLUTE)
    box.addItem("溫差", Temperature.DIFFERENCE)
    box.setCurrentIndex(box.findData(chosen))
    return box


def may_be_temperature(unit: str | None) -> bool:
    """是否必須選擇溫度或溫差；單位還沒輸入完時是 False。"""
    try:
        return unit is not None and is_temperature(unit)
    except UnitError:
        return False


class VariableDialog(QDialog):
    """按「套用」時才修改；``apply`` 接受新的變數，不能使用時丟出錯誤。"""

    def __init__(
        self,
        variable: Variable,
        apply: Callable[[Variable], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("修改變數")
        self.resize(460, 300)
        self._old, self._apply = variable, apply
        self._numeric = variable.enum is None and variable.values.dtype != np.bool_
        self.name = QLineEdit(variable.name)
        self.unit = QLineEdit(variable.unit or "")
        self.unit.setPlaceholderText(UNIT_EXAMPLE)
        self.unit.setEnabled(self._numeric)
        self.temperature = temperature_box(variable.temperature)
        self.how = QComboBox()
        self.how.addItem("還沒有選擇", None)
        self.how.addItem("換算數值，代表相同的量", _CONVERT)
        self.how.addItem("數值不變，只更正單位的標示", _RELABEL)
        self.note = QLineEdit(variable.note)
        self.note.setMaxLength(1_000_000)
        self.message = Hint()
        buttons = QDialogButtonBox()
        self.apply_button = buttons.addButton("套用", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.setDefault(True)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        self._form = form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("內容", plain_label(variable.describe()))
        form.addRow("名稱", self.name)
        form.addRow("單位", self.unit)
        form.addRow("溫度的種類", self.temperature)
        form.addRow("改變單位時", self.how)
        form.addRow("說明", self.note)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.message)
        layout.addStretch(1)
        layout.addWidget(buttons)
        self.unit.textEdited.connect(self._unit_edited)
        self.temperature.activated.connect(lambda: self.message.show_text(""))
        self.how.activated.connect(lambda: self.message.show_text(""))
        self._unit_edited()

    @property
    def _unit(self) -> str | None:
        return self.unit.text().strip() or None

    def _unit_edited(self) -> None:
        """只顯示需要回答的項目。"""
        self.message.show_text("")
        self._form.setRowVisible(self.temperature, self._thermal())
        self._form.setRowVisible(self.how, self._must_choose())

    def _thermal(self) -> bool:
        return may_be_temperature(self._unit)

    def _must_choose(self) -> bool:
        """原本有單位而改成另一個時，不猜測是換算還是更正。"""
        return None not in (self._old.unit, self._unit) and self._unit != self._old.unit

    def variable(self) -> Variable:
        """修改後的變數；不合規定時丟出說明原因的錯誤。"""
        old, unit = self._old, self._unit
        result = replace(old, name=self.name.text().strip(), note=self.note.text())
        temperature = self.temperature.currentData() if self._thermal() else None
        if self._thermal() and temperature is None:
            raise WorkspaceError(f"單位「{unit}」可能是溫度或溫差", fix="選擇溫度的種類")
        if self._must_choose():
            how = self.how.currentData()
            if how is None:
                raise WorkspaceError(
                    f"單位由「{old.unit}」改成「{unit}」，還沒有選擇數值是否換算",
                    fix="選擇「換算數值」或「只更正單位的標示」",
                )
            if how == _CONVERT:
                if temperature is not old.temperature:
                    raise WorkspaceError(
                        "溫度與溫差不能互相換算", fix="先只更正單位的標示，或選擇相同的種類"
                    )
                return result.to(unit)
        return result.with_unit(unit, temperature)

    def accept(self) -> None:
        try:
            self._apply(self.variable())
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()
