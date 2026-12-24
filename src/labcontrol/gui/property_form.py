"""由 ``ParamSpec`` 產生的屬性表單。"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.gui.panel_item import exact_number

_LINES = (3, 9)  # 多行文字欄位顯示的行數：最少與最多，依預設值的行數決定


def parse_number(text: str, label: str) -> float:
    """使用者輸入的數值；接受全形數字。"""
    try:
        return float(unicodedata.normalize("NFKC", text).strip().replace("−", "-"))
    except ValueError:
        raise ParameterError(
            f"「{label}」的值「{text}」不是數值", fix="輸入數值，例如 1.5 或 2e-3"
        ) from None


class PropertyForm(QWidget):
    """每個屬性一列。可用於數值、整數、布林、文字與選項，不支援陣列。

    ``touched`` 是使用者決定的屬性，建議值不會取代；由程式填入的建議值不算。``loaded`` 是其中
    由 ``load`` 填入、使用者這次還沒有改過的屬性。
    """

    edited = Signal(str)

    def __init__(self, specs: Iterable[ParamSpec], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._specs = {spec.name: spec for spec in specs}
        self.fields: dict[str, QWidget] = {}
        self.touched: set[str] = set()
        self.loaded: set[str] = set()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.layout_rows = layout = QFormLayout()
        outer.addLayout(layout)
        outer.addStretch(1)  # 空間較大時各列不分散
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for spec in self._specs.values():
            field = self._field(spec)
            field.setToolTip(spec.description)
            field.setAccessibleName(spec.label)
            unit = f"（{spec.unit}）" if spec.unit not in (None, "1") else ""
            layout.addRow(f"{spec.label}{unit}", field)
            self.fields[spec.name] = field
        self.fill({spec.name: spec.default for spec in self._specs.values()})

    def _field(self, spec: ParamSpec) -> QWidget:
        def edit(*_: object) -> None:
            self.touched.add(spec.name)
            self.loaded.discard(spec.name)
            self.edited.emit(spec.name)

        if spec.kind is ParamKind.BOOLEAN:
            field = QCheckBox()
            field.clicked.connect(edit)
        elif spec.kind is ParamKind.CHOICE:
            field = QComboBox()
            for value, label in spec.choices.items():
                field.addItem(label, value)
            field.activated.connect(edit)
        elif spec.multiline:
            field = QPlainTextEdit()
            field.setTabChangesFocus(True)
            field.setPlaceholderText(spec.description)
            lines = min(max(spec.default.count("\n") + 2, _LINES[0]), _LINES[1])
            field.setFixedHeight(field.fontMetrics().lineSpacing() * lines + 14)
            field.textChanged.connect(edit)
        else:
            field = QLineEdit()
            field.setPlaceholderText(spec.description)
            field.textEdited.connect(edit)
        return field

    def fill(self, values: Mapping[str, Any]) -> None:
        """由程式填入；使用者改過的屬性與表單沒有的屬性略過。"""
        for name, value in values.items():
            if name not in self.fields or name in self.touched:
                continue
            field = self.fields[name]
            if isinstance(field, QCheckBox):
                field.setChecked(value)
            elif isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(value))
            elif isinstance(field, QPlainTextEdit):
                blocked = field.blockSignals(True)
                field.setPlainText(value)
                field.blockSignals(blocked)
            else:
                field.setText(value if isinstance(value, str) else exact_number(value))

    def load(self, values: Mapping[str, Any]) -> None:
        """填入先前的設定；和目前的建議值不同的，視為使用者決定的屬性。"""
        for name in values.keys() & self.fields.keys():
            suggested = self.raw(name)
            self.fill({name: values[name]})
            if self.raw(name) != suggested:
                self.touched.add(name)
                self.loaded.add(name)

    def release(self, names: Iterable[str]) -> None:
        """``load`` 填入、使用者這次沒有改過的屬性，改回可由建議值取代。"""
        for name in self.loaded & set(names):
            self.loaded.discard(name)
            self.touched.discard(name)

    def raw(self, name: str) -> Any:
        """欄位目前的內容；數值仍是文字。"""
        field = self.fields[name]
        if isinstance(field, QCheckBox):
            return field.isChecked()
        if isinstance(field, QComboBox):
            return field.currentData()
        return field.toPlainText() if isinstance(field, QPlainTextEdit) else field.text()

    def adopt(self, other: PropertyForm) -> None:
        """沿用另一個表單中使用者改過、且兩者都有的屬性。"""
        for name in other.touched & set(self.fields):
            if self._specs[name].kind is other._specs[name].kind:
                self.fill({name: other.raw(name)})
                self.touched.add(name)
                if name in other.loaded:
                    self.loaded.add(name)

    def values(self) -> dict[str, Any]:
        """檢查並回傳所有屬性；不合規格時丟出說明原因的錯誤。"""
        values = {}
        for name, spec in self._specs.items():
            value = self.raw(name)
            if spec.kind in (ParamKind.REAL, ParamKind.INTEGER):
                value = parse_number(value, spec.label)
                if spec.kind is ParamKind.INTEGER and value.is_integer():
                    value = int(value)
            values[name] = spec.check(value)
        return values
