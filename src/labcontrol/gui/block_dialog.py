"""修改方塊圖中一個模組的名稱與參數。表單完全由模組的規格產生。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.paramtext import describe_param, describe_range, parse_param, value_text
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.core.units import Quantity
from labcontrol.gui.display_base import themed_color
from labcontrol.gui.property_form import PropertyForm

_READ_ONLY = "執行中不能修改模型，須先停止。"


def _plain(text: str = "") -> QLabel:
    """會換行的純文字；內容可能來自別人的檔案，不可被當成 HTML。"""
    label = QLabel(visible(text))
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _set_color(label: QLabel, *, problem: bool) -> None:
    palette = label.parentWidget().palette() if label.parentWidget() else label.palette()
    text = palette.color(QPalette.ColorRole.WindowText)
    palette.setColor(
        QPalette.ColorRole.WindowText, themed_color("red", palette) if problem else text
    )
    label.setPalette(palette)


class _Hint(QLabel):
    """欄位下方的說明或錯誤；沒有內容時不占空間。"""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)

    def show_text(self, text: str, *, problem: bool = False) -> None:
        self.setText(visible(text))
        _set_color(self, problem=problem)
        self.setVisible(bool(text))


class ParamForm(PropertyForm):
    """模組的參數。數值可以另外填寫單位，下方說明換算結果、範圍與錯誤。

    ``given`` 是模型中的原值。沒有改過的參數保留原值，沒有列出的仍不列出，存檔的文字才不會
    因為開啟表單而改變。``adjusted`` 是操作面板目前調整成的值，只用來提示。
    """

    def __init__(
        self,
        specs: tuple[ParamSpec, ...],
        given: Mapping[str, Any],
        adjusted: Mapping[str, Any],
    ) -> None:
        self.units: dict[str, QLineEdit] = {}
        self.hints: dict[str, _Hint] = {}
        self._given = {spec.name: given[spec.name] for spec in specs if spec.name in given}
        self._adjusted = adjusted
        # QFormLayout 在說明變成兩行時會沿用先前的高度而截掉文字，因此改用格線排列。
        self._grid = QGridLayout()
        super().__init__(specs)
        self.layout().insertLayout(0, self._grid)
        self._start = {}
        for name in self._specs:
            fits = name not in self._given or self._show(name, self._given[name])
            # 欄位無法表示檔案中的內容時，視為已經修改，套用後才會換成畫面上的值。
            self._start[name] = self._entered(name) if fits else None
        self.edited.connect(self._explain)
        for name in self._specs:
            self._explain(name)

    def _add_row(self, spec: ParamSpec, field: QWidget) -> None:
        row = self._grid.rowCount()
        line = QHBoxLayout()
        line.addWidget(field, 1)
        if isinstance(field, QPlainTextEdit):
            field.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            field.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        if spec.kind in (ParamKind.REAL, ParamKind.ARRAY) or isinstance(
            self._given.get(spec.name), Quantity
        ):
            unit = self.units[spec.name] = QLineEdit()
            unit.setAccessibleName(f"{spec.label}的單位")
            fixed = spec.unit not in (None, "1")
            unit.setPlaceholderText(spec.unit if fixed else "單位")
            blank = f"空白時是 {spec.unit}" if fixed else "空白時直接使用左側的數值"
            unit.setToolTip(f"{blank}；填寫其他單位時會自動換算為 SI，例如 ms、rpm")
            unit.setFixedWidth(80)
            unit.textEdited.connect(lambda _: self.edited.emit(spec.name))
            line.addWidget(unit)
        hint = self.hints[spec.name] = _Hint()
        label = _plain(spec.label)
        label.setWordWrap(False)
        label.setBuddy(field)
        self._grid.addWidget(label, row, 0)
        self._grid.addLayout(line, row, 1)
        self._grid.addWidget(hint, row + 1, 1)

    def _show(self, name: str, value: Any) -> bool:
        """顯示原值；欄位無法表示時回傳 False，並維持預設值或留白。"""
        field = self.fields[name]
        if isinstance(value, Quantity):
            self.units[name].setText(value.unit)
            value = value.value
        if isinstance(field, QCheckBox):
            if isinstance(value, bool):
                field.setChecked(value)
            return isinstance(value, bool)
        if isinstance(field, QComboBox):
            field.setCurrentIndex(field.findData(value) if isinstance(value, str) else -1)
            return field.currentIndex() >= 0
        self.fill({name: value_text(value)})
        return isinstance(value, str) or self._specs[name].kind is not ParamKind.TEXT

    def _entered(self, name: str) -> tuple[Any, str]:
        unit = self.units.get(name)
        return self.raw(name), "" if unit is None else unit.text().strip()

    def _value(self, name: str) -> Any:
        """準備存入模型的原值；和規格不符時丟出說明原因的錯誤。"""
        spec, (raw, unit) = self._specs[name], self._entered(name)
        if self._start[name] == (raw, unit):
            value = self._given.get(name, spec.default)
        elif raw is None:
            raise ParameterError(f"參數「{spec.label}」還沒有選擇", fix="選擇其中一項")
        else:
            value = parse_param(spec, raw, unit) if isinstance(raw, str) else raw
        spec.check(value)
        return value

    def params(self) -> dict[str, Any]:
        """要存入模型的參數：原本列出的，以及使用者改過的。"""
        changed = {}
        for name in self._specs:
            try:
                value = self._value(name)
            except LabControlError:
                self.fields[name].setFocus()
                raise
            if name in self._given or self._start[name] != self._entered(name):
                changed[name] = value
        return changed

    def _explain(self, name: str) -> None:
        spec, hint = self._specs[name], self.hints[name]
        try:
            value = self._value(name)
        except LabControlError as error:
            hint.show_text(str(error), problem=True)
            return
        unit = self.units.get(name)
        parts = []
        if unit is not None and unit.text().strip():
            suffix = "" if spec.unit is not None else "（SI 單位）"
            parts.append(f"等於 {describe_param(spec, spec.check(value))}{suffix}")
        if name in self._adjusted:
            parts.append(
                f"操作面板目前調整為 {describe_param(spec, self._adjusted[name])}，"
                "修改這裡之後以這裡的值為準"
            )
        parts += [text for text in (describe_range(spec), spec.description) if text]
        hint.show_text("；".join(parts))


class BlockDialog(QDialog):
    """按「套用」時才修改模型。

    ``apply`` 接受名稱與參數並修改模型；丟出錯誤時顯示原因，對話框保持開啟。省略時只能檢視。
    """

    def __init__(
        self,
        model: Model,
        block_id: str,
        apply: Callable[[str, Mapping[str, Any]], object] | None,
        adjusted: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("修改模組" if apply else "檢視模組")
        self.resize(520, 560)
        self._apply, self._node = apply, model.node(block_id)
        given, problems = dict(self._node.params), []
        try:
            spec = model.block_class(block_id).spec
            title, specs = f"{spec.label}：{spec.description}", spec.params
        except LabControlError as error:  # 沒有這種模組，只能改名；參數保留
            title, specs = self._node.type_id, ()
            problems.append(f"不能修改參數。{error.reason}\n修正方式：{error.fix}")
        else:
            unknown = [name for name in given if name not in {p.name for p in specs}]
            if unknown:
                problems.append(f"模組沒有參數「{'、'.join(unknown)}」，套用後會移除")
        self._editable = bool(specs) or not problems
        if apply is None:
            problems.append(_READ_ONLY)

        self.name_edit = QLineEdit(self._node.name)
        self.name_edit.setAccessibleName("名稱")
        self.name_edit.setReadOnly(apply is None)
        names = QFormLayout()
        names.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        names.addRow("名稱", self.name_edit)
        self.form = ParamForm(specs, given, adjusted or {})
        self.form.setEnabled(apply is not None)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self.form)
        self.message = _plain("\n".join(problems))
        _set_color(self.message, problem=True)

        buttons = QDialogButtonBox()
        self.apply_button = None
        if apply is not None:
            self.apply_button = buttons.addButton("套用", QDialogButtonBox.ButtonRole.AcceptRole)
            self.apply_button.setDefault(True)
        self.close_button = buttons.addButton(
            "取消" if apply else "關閉", QDialogButtonBox.ButtonRole.RejectRole
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(_plain(title))
        layout.addLayout(names)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        first = next(iter(self.form.fields.values()), self.name_edit)
        first.setFocus()  # 較常修改的是參數，不是名稱

    def accept(self) -> None:
        if self._apply is None:
            return
        try:
            params = self.form.params() if self._editable else self._node.params
            self._apply(self.name_edit.text(), params)
        except LabControlError as error:
            self.message.setText(visible(str(error)))
            return
        super().accept()
