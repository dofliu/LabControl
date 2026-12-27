"""曲線擬合的對話框。"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from functools import partial

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHeaderView,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from labcontrol.analysis.expression_fitting import Start
from labcontrol.analysis.fitting import MAX_DEGREE
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.fit_tool import FitSettings, Kind, analyse, names_in, program
from labcontrol.apps.workbench import Outcome, Pick, SettingsError, picks, places
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import Temperature, UnitError, is_temperature
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole

_COEFFICIENT = "係數"  # 「用途」選單的第一項；其他項目是 Pick 或 None（時間）
_TITLES = ("名稱", "用途", "起始值", "單位", "下限", "上限", "溫度的種類")
_NAME, _ROLE, _VALUE, _UNIT, _LOW, _HIGH, _KIND = range(len(_TITLES))
# 各欄的寬度；顯示溫度的種類時縮小其他欄，全部的欄都看得到。
_WIDTHS = {False: (60, 100, 70, 70, 60, 60, 0), True: (45, 85, 55, 60, 50, 50, 85)}
_USUAL = {_VALUE: "1", _UNIT: "", _LOW: "", _HIGH: ""}


class FitDialog(AnalysisDialog):
    settings_width = 450
    source_title = "y"
    element_title = "y 的元素"
    element_tip = "向量與矩陣一次擬合一個元素"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._picks = picks(every)
        self._typed: dict[str, dict[int, str]] = {}  # 名稱暫時從算式消失時，保留填過的內容
        super().__init__("曲線擬合", every, chosen, parent)
        self.resize(1240, 700)

    def _build_settings(self, form: QFormLayout) -> None:
        default = FitSettings()
        self.kind = options(Kind, default.kind)
        self.degree = whole(0, MAX_DEGREE, default.degree)
        self.degree.setToolTip("由低的次數開始；次數太高時，曲線會在資料點之間擺動")
        self.x = QComboBox()
        self._add_sources(self.x)
        self.expression = QLineEdit()
        self.expression.setPlaceholderText("例如 a * exp(-t / tau) + c")
        self.expression.setToolTip("只寫等號右邊；三角函數的引數是弧度")
        self.terms = _Terms()
        self.terms.itemChanged.connect(self._term_edited)
        self.confidence = QLineEdit()
        self.confidence.setPlaceholderText(f"{100 * default.confidence:g}")
        self.reading = QComboBox()
        self.reading.setToolTip("以擬合的結果把讀值換算成 y，並列出區間；讀值和 x 是同一種量")
        self.reading.addItem("不換算", None)
        self._add_picks(self.reading)
        form.addRow("算式的種類", self.kind)
        form.addRow("次數", self.degree)
        form.addRow("x", self.x)
        form.addRow("y =", self.expression)
        form.addRow(self.terms)
        form.addRow("信賴水準 (%)", self.confidence)
        form.addRow("換算讀值", self.reading)
        self._watch(self.kind, self.degree, self.x, self.expression, self.confidence, self.reading)

    def _show_fields(self) -> None:
        polynomial = self.kind.currentData() is Kind.POLYNOMIAL
        for field, used in {
            self.degree: polynomial,
            self.x: polynomial,
            self.expression: not polynomial,
            self.terms: not polynomial and self.terms.rowCount() > 0,
        }.items():
            self.form.setRowVisible(field, used)

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        return places(variable)

    # --- 選擇資料 ---

    def _add_sources(self, box: QComboBox) -> None:
        box.addItem("時間", None)
        self._add_picks(box)

    def _add_picks(self, box: QComboBox) -> None:
        for pick in self._picks:
            box.addItem(visible(pick.value.name), pick)

    def _source_changed(self) -> None:
        # y 改變後，原本的 x 可能是 y 自己、沒有時間，或筆數不同。
        for box in (self.x, *self.terms.roles()):
            if box.currentData() != _COEFFICIENT and not self._matches(box.currentData()):
                box.blockSignals(True)
                box.setCurrentIndex(self._usual_source(box))
                box.blockSignals(False)
        self._fill_rows(range(self.terms.rowCount()))  # 資料的單位也可能改變
        super()._source_changed()

    def _matches(self, pick: Pick | None) -> bool:
        y = self.source.currentData()
        if pick is None:
            return y.time is not None
        x = pick.variable
        if x is y or (x.time is None) != (y.time is None):
            return False
        if x.time is None:
            return len(x.values) == len(y.values)
        return np.array_equal(x.time, y.time)

    def _usual_source(self, box: QComboBox) -> int:
        """最先出現的適合的資料；都不適合時是第一項，計算時會說明原因。"""
        if self._matches(None):
            return box.findText("時間")
        return next(
            (
                i
                for i in range(box.count())
                if isinstance(box.itemData(i), Pick) and self._matches(box.itemData(i))
            ),
            box.findText("時間"),
        )

    # --- 算式中的名稱 ---

    def refresh(self) -> None:
        if self.kind.currentData() is Kind.EXPRESSION:
            try:
                names = names_in(self.expression.text())
            except LabControlError:  # 保留原本的表格；計算時會說明原因
                pass
            else:
                self._list_terms(names)
        super().refresh()

    def _list_terms(self, names: tuple[str, ...]) -> None:
        terms = self.terms
        if names == terms.names():
            return
        chosen = {
            name: box.currentIndex() for name, box in zip(terms.names(), terms.roles(), strict=True)
        }
        terms.blockSignals(True)
        terms.setRowCount(0)
        for row, name in enumerate(names):
            terms.insertRow(row)
            role = QComboBox()
            role.addItem(_COEFFICIENT, _COEFFICIENT)
            self._add_sources(role)
            role.setCurrentIndex(chosen.get(name, self._usual_role(name, role)))
            role.currentIndexChanged.connect(partial(self._role_changed, name))
            title = QTableWidgetItem(name)
            title.setFlags(Qt.ItemFlag.ItemIsEnabled)
            terms.setItem(row, _NAME, title)
            terms.setCellWidget(row, _ROLE, role)
            kind = QComboBox()
            for text, value in (
                ("請選擇", None),
                ("溫度", Temperature.ABSOLUTE),
                ("溫差", Temperature.DIFFERENCE),
            ):
                kind.addItem(text, value)
            kind.currentIndexChanged.connect(self._edited)
            terms.setCellWidget(row, _KIND, kind)
            self._fill_row(row)
        terms.blockSignals(False)
        self._terms_changed()

    def _usual_role(self, name: str, box: QComboBox) -> int:
        """和變數同名時就是它；t 與 x 通常是資料，其他的是係數。"""
        for i in range(box.count()):
            pick = box.itemData(i)
            if isinstance(pick, Pick) and pick.value.name == name:
                return i
        return self._usual_source(box) if name in ("t", "x", "時間") else 0

    def _fill_rows(self, rows: Iterable[int]) -> None:
        self.terms.blockSignals(True)
        for row in rows:
            self._fill_row(row)
        self.terms.blockSignals(False)

    def _fill_row(self, row: int) -> None:
        """係數可以填寫；資料只顯示單位。"""
        terms = self.terms
        role = terms.cellWidget(row, _ROLE).currentData()
        typed = self._typed.get(terms.item(row, _NAME).text(), {})
        for column, usual in _USUAL.items():
            item = QTableWidgetItem(typed.get(column, usual))
            if role != _COEFFICIENT:
                unit = "s" if role is None else role.variable.unit or ""
                item = QTableWidgetItem(unit if column == _UNIT else "")
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            terms.setItem(row, column, item)

    def _role_changed(self, name: str, *_: object) -> None:
        self._fill_rows([self.terms.names().index(name)])
        self._terms_changed()
        self.refresh()

    def _term_edited(self, item: QTableWidgetItem) -> None:
        name = self.terms.item(item.row(), _NAME).text()
        self._typed.setdefault(name, {})[item.column()] = item.text()
        self._terms_changed()
        self.refresh()

    def _terms_changed(self) -> None:
        """只有用到溫度的單位時，才需要指明種類。"""
        thermal = [self._thermal(row) for row in range(self.terms.rowCount())]
        for row, needed in enumerate(thermal):
            self.terms.cellWidget(row, _KIND).setEnabled(needed)
        self.terms.show_kind(any(thermal))
        self._show_fields()

    def _thermal(self, row: int) -> bool:
        if self.terms.cellWidget(row, _ROLE).currentData() != _COEFFICIENT:
            return False
        try:
            return is_temperature(self.terms.item(row, _UNIT).text().strip() or "1")
        except UnitError:  # 計算時會說明原因
            return False

    def _start(self, row: int) -> Start:
        name = self.terms.item(row, _NAME).text()

        def entry(column: int, usual: float) -> float:
            text = self.terms.item(row, column).text()
            title = _TITLES[column]
            try:
                value = number(title, text)
            except SettingsError:
                raise SettingsError(
                    f"係數「{name}」的{title}「{text}」不是數字", fix="填入數字，例如 0.05 或 5e-2"
                ) from None
            return usual if value is None else value

        value = entry(_VALUE, math.nan)
        if math.isnan(value):
            raise SettingsError(f"係數「{name}」沒有起始值", fix="填入大小接近答案的數字")
        unit = self.terms.item(row, _UNIT).text().strip() or None
        temperature = None
        if unit is not None and is_temperature(unit):
            temperature = self.terms.cellWidget(row, _KIND).currentData()
            if temperature is None:
                raise SettingsError(
                    f"係數「{name}」的單位「{unit}」可能是溫度或溫差", fix="選擇溫度的種類"
                )
        return Start(value, unit, entry(_LOW, -math.inf), entry(_HIGH, math.inf), temperature)

    # --- 計算 ---

    def settings(self) -> FitSettings:
        kind = self.kind.currentData()
        percent = number("信賴水準", self.confidence.text(), "%")
        confidence = FitSettings.confidence if percent is None else round(percent / 100, 12)
        if not 0 < confidence < 1:
            raise SettingsError(
                f"信賴水準「{self.confidence.text()}」不合規定",
                fix="填入 0 與 100 之間的數，例如 95",
            )
        common = {
            "kind": kind,
            "element": self.element.currentData(),
            "confidence": confidence,
            "reading": self.reading.currentData(),
        }
        if kind is Kind.POLYNOMIAL:
            return FitSettings(**common, degree=self.degree.value(), x=self.x.currentData())
        text = self.expression.text()
        names_in(text)  # 算式有錯誤時，表格仍是先前的內容
        rows = list(enumerate(zip(self.terms.names(), self.terms.roles(), strict=True)))
        return FitSettings(
            **common,
            expression=text,
            variables=tuple(
                (name, box.currentData())
                for _, (name, box) in rows
                if box.currentData() != _COEFFICIENT
            ),
            starts=tuple(
                (name, self._start(row))
                for row, (name, box) in rows
                if box.currentData() == _COEFFICIENT
            ),
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)


class _Terms(QTableWidget):
    """算式中的每個名稱一列：是資料或係數，以及係數的起始值、單位與範圍。"""

    def __init__(self) -> None:
        super().__init__(0, len(_TITLES))
        self._kind_shown: bool | None = None
        self.setHorizontalHeaderLabels(_TITLES)
        self.verticalHeader().hide()
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self.setMinimumHeight(190)
        self.itemClicked.connect(self._edit_again)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.show_kind(False)

    def _edit_again(self, item: QTableWidgetItem) -> None:
        """目前的格再按一次時，Qt 不會自動開始編輯。"""
        editable = item.flags() & Qt.ItemFlag.ItemIsEditable
        if editable and self.state() != QAbstractItemView.State.EditingState:
            self.editItem(item)

    def show_kind(self, shown: bool) -> None:
        if shown is self._kind_shown:  # 保留使用者調整過的寬度
            return
        self._kind_shown = shown
        self.setColumnHidden(_KIND, not shown)
        for column, width in enumerate(_WIDTHS[shown]):
            if width:
                self.setColumnWidth(column, width)

    def names(self) -> tuple[str, ...]:
        return tuple(self.item(row, _NAME).text() for row in range(self.rowCount()))

    def roles(self) -> list[QComboBox]:
        return [self.cellWidget(row, _ROLE) for row in range(self.rowCount())]
