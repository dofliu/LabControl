"""建立與修改線性系統的對話框。"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit, QPlainTextEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import Form
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.system_tool import (
    SystemSettings,
    analyse,
    program,
    same_content,
    settings_of,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, options
from labcontrol.gui.console_text import fixed_font

_HIGHEST_FIRST = "由最高次到常數項，以空白分隔；中間沒有的次方填 0"
_ROOTS = "以空白分隔，複數寫成 -1+2j 並成對填入，正負號前後不可空白；沒有時空白"
# 名稱、標題、範例與說明；每一種寫法各自的欄位。
_LINES = {
    Form.POLYNOMIALS: (
        ("numerator", "分子", "例如 2", _HIGHEST_FIRST),
        ("denominator", "分母", "s² + 3s + 2 填 1 3 2", _HIGHEST_FIRST),
    ),
    Form.ROOTS: (
        ("zeros", "零點", "沒有時空白", _ROOTS),
        ("poles", "極點", "例如 -1+2j -1-2j", _ROOTS),
        ("gain", "倍率", "例如 1", "最高次係數的比值，不是穩態增益"),
    ),
}
_MATRICES = (
    ("a", "A", "0  1\n-2  -3", "每個狀態一列、每個狀態一行"),
    ("b", "B", "0\n1", "每個狀態一列、每個輸入一行；只有一個輸入時，一行填一個數字"),
    ("c", "C", "1  0", "每個輸出一列、每個狀態一行"),
    ("d", "D", "0", "每個輸出一列、每個輸入一行；沒有直接饋通時填 0。只有倍率時 A、B、C 空白"),
)


class SystemDialog(AnalysisDialog):
    """不需要選擇資料。``old`` 是要修改的系統，沒有改變係數時沿用原本的系統。"""

    settings_width = 380

    def __init__(
        self, name: str = "G", old: NamedSystem | None = None, parent: QWidget | None = None
    ) -> None:
        self._old = old
        self._before = SystemSettings(name) if old is None else settings_of(old)
        super().__init__("建立系統" if old is None else "修改系統", (), None, parent)
        if old is not None:
            self.add_button.setText("套用")
        first = {Form.POLYNOMIALS: "numerator", Form.ROOTS: "poles", Form.MATRICES: "a"}
        self.fields[first[self._before.form]].setFocus()

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._before
        self.name = QLineEdit(before.name)
        self.kind = options(Form, before.form)
        self.time = QComboBox()
        self.time.addItem("連續（s）", False)
        self.time.addItem("離散（z）", True)
        self.time.setCurrentIndex(int(before.discrete))
        self.period = QLineEdit(before.sample_time)
        self.period.setPlaceholderText("例如 0.01")
        self.note = QLineEdit(before.note)
        self.note.setPlaceholderText("可以空白，例如 馬達的轉速對電壓")
        form.addRow("名稱", self.name)
        form.addRow("寫法", self.kind)
        form.addRow("時間", self.time)
        form.addRow("取樣週期 (s)", self.period)
        self.fields: dict[str, QLineEdit | QPlainTextEdit] = {}
        for rows in _LINES.values():
            for key, title, example, tip in rows:
                line = QLineEdit(getattr(before, key))
                line.setMaxLength(1_000_000)
                self._add_field(key, title, line, example, tip)
        for key, title, example, tip in _MATRICES:
            box = QPlainTextEdit(getattr(before, key))
            box.setFont(fixed_font())
            box.setTabChangesFocus(True)
            box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            box.setFixedHeight(90 if key == "a" else 62)
            self._add_field(key, title, box, example, tip)
        form.addRow("說明", self.note)
        self._watch(self.name, self.kind, self.time, self.period, self.note, *self.fields.values())

    def _add_field(
        self, key: str, title: str, field: QLineEdit | QPlainTextEdit, example: str, tip: str
    ) -> None:
        field.setPlaceholderText(example)
        field.setToolTip(tip)
        self.fields[key] = field
        self.form.addRow(title, field)

    def _show_fields(self) -> None:
        chosen = self.kind.currentData()
        for kind, rows in (*_LINES.items(), (Form.MATRICES, _MATRICES)):
            for key, *_ in rows:
                self.form.setRowVisible(self.fields[key], kind is chosen)
        self.form.setRowVisible(self.period, self.time.currentData())

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    def settings(self) -> SystemSettings:
        texts = {
            key: field.text() if isinstance(field, QLineEdit) else field.toPlainText()
            for key, field in self.fields.items()
        }
        return SystemSettings(
            self.name.text(),
            self.kind.currentData(),
            discrete=self.time.currentData(),
            sample_time=self.period.text(),
            note=self.note.text(),
            **texts,
        )

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        same = self._old is not None and same_content(settings, self._before)
        known = self._old.system if self._old is not None and same else None
        return partial(analyse, settings, known), program(settings)
