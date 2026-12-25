"""設定斷點：選擇訊號與條件。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.paramtext import exact_number, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import PortRef
from labcontrol.core.spec import PortSpec
from labcontrol.engine.breakpoints import Condition, Trigger, choices_for, triggers_for
from labcontrol.gui.labels import Hint, plain_label

_ABOUT = (
    "每一步算完後檢查，條件由不成立變成成立時暫停；向量與矩陣只要有一個元素符合就算成立。"
    "停在條件成立後的第一步，不會停在兩步之間。"
)
_EXACT = "計算結果很少剛好等於某個數值，建議改用「大於」或「小於」。"


@dataclass(frozen=True)
class Target:
    """可以設定斷點的一個輸出。``port`` 是真正產生訊號的埠，``condition`` 是原有的斷點。"""

    ref: PortRef
    name: str
    port: PortSpec
    condition: Condition | None


class BreakpointDialog(QDialog):
    """``apply`` 接受輸出與新的條件；條件為 None 表示移除。"""

    def __init__(
        self,
        targets: Sequence[Target],
        apply: Callable[[PortRef, Condition | None], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("斷點")
        self.resize(440, 260)
        self._targets, self._apply = targets, apply
        self.signal_box, self.trigger_box, self.choice_box = QComboBox(), QComboBox(), QComboBox()
        for box in (self.signal_box, self.trigger_box, self.choice_box):
            # 名稱再長也不撐大視窗。
            box.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            box.setMinimumContentsLength(16)
        self.signal_box.addItems([visible(target.name) for target in targets])
        self.value_edit = QLineEdit()
        self.value_box = QStackedWidget()
        self.value_box.addWidget(self.value_edit)
        self.value_box.addWidget(self.choice_box)
        self.value_label = QLabel()
        form = QFormLayout()
        form.addRow("訊號", self.signal_box)
        form.addRow("條件", self.trigger_box)
        form.addRow(self.value_label, self.value_box)
        self.value_box.setSizePolicy(self.value_edit.sizePolicy())
        self.message = Hint()
        buttons = QDialogButtonBox()
        self.apply_button = buttons.addButton("設定", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.setDefault(True)
        self.remove_button = buttons.addButton("移除", QDialogButtonBox.ButtonRole.DestructiveRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.remove_button.clicked.connect(self._remove)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(plain_label(_ABOUT))
        layout.addWidget(self.message)
        layout.addStretch(1)
        layout.addWidget(buttons)
        self.signal_box.currentIndexChanged.connect(self._show_target)
        self.trigger_box.currentIndexChanged.connect(self._show_trigger)
        self._show_target()

    @property
    def target(self) -> Target:
        return self._targets[self.signal_box.currentIndex()]

    def condition(self) -> Condition:
        """欄位的內容；不合規定時丟出說明原因的錯誤。"""
        trigger = self._trigger
        value = None
        if trigger.needs_value and choices_for(self.target.port):
            value = self.choice_box.currentData()
        elif trigger.needs_value:
            value = parse_number(self.value_edit.text(), "值")
        condition = Condition(trigger, value)
        condition.check(self.target.port)
        return condition

    @property
    def _trigger(self) -> Trigger:
        # 以位置取得：Qt 不一定原樣交回列舉的成員。
        return triggers_for(self.target.port)[self.trigger_box.currentIndex()]

    def _show_target(self) -> None:
        """列出這個訊號可以使用的條件，並填入原有的斷點。"""
        port, old = self.target.port, self.target.condition
        self.remove_button.setEnabled(old is not None)
        triggers, choices = triggers_for(port), choices_for(port)
        self.trigger_box.blockSignals(True)
        self.trigger_box.clear()
        self.trigger_box.addItems([trigger.value for trigger in triggers])
        self.choice_box.clear()
        for value, name in choices.items():
            self.choice_box.addItem(visible(name), value)
        if old is not None and old.trigger in triggers:  # 訊號的型別可能已經改變
            self.trigger_box.setCurrentIndex(triggers.index(old.trigger))
            if old.value is not None and choices:
                self.choice_box.setCurrentIndex(max(self.choice_box.findData(old.value), 0))
            elif old.value is not None:
                self.value_edit.setText(exact_number(old.value))
        self.trigger_box.blockSignals(False)
        self.value_box.setCurrentIndex(1 if choices else 0)
        unit = f"（{port.unit}）" if port.unit not in (None, "1") else ""
        self.value_label.setText(f"值{unit}")
        self._show_trigger()

    def _show_trigger(self) -> None:
        trigger = self._trigger
        self.value_label.setEnabled(trigger.needs_value)
        self.value_box.setEnabled(trigger.needs_value)
        inexact = trigger in (Trigger.EQUAL, Trigger.NOT_EQUAL)
        self.message.show_text(_EXACT if inexact and not choices_for(self.target.port) else "")

    def _remove(self) -> None:
        self._apply(self.target.ref, None)
        super().accept()

    def accept(self) -> None:
        try:
            condition = self.condition()
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        self._apply(self.target.ref, condition)
        super().accept()
