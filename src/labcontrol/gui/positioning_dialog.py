"""由位置與命令估計速度、延遲與死區的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit, QWidget

from labcontrol.analysis.positioning import Change, PositioningError, command_times
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.entry import parse_values
from labcontrol.apps.positioning_tool import (
    Kind,
    PositioningSettings,
    analyse,
    commands_for,
    program,
    usual_command,
)
from labcontrol.apps.workbench import (
    Outcome,
    Pick,
    SettingsError,
    element,
    error_of,
    picks,
    places,
    usable,
)
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options


class PositioningDialog(AnalysisDialog):
    """``others`` 是工作區全部的變數，包含指示燈；``together`` 是在工作區選取的變數。"""

    settings_width = 340
    source_title = "位置"
    element_title = "位置的元素"
    element_tip = "向量與矩陣一次使用一個元素"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        others: Sequence[Variable] = (),
        together: Sequence[Variable] = (),
    ) -> None:
        others = tuple(others) or tuple(every)
        self._others = picks(others)
        self._limits = picks([v for v in others if usable(v)])
        self._together = tuple(together)
        first = chosen if chosen is not None else every[0]
        # 沒有時間的讀值只能用來估計死區。
        self._first = Kind.MOTION if first.time is not None else Kind.DEAD_BAND
        self._last: tuple[Pick, Change] | None = None  # 改為填入時刻時，由先前的命令開始
        super().__init__("速度、延遲與死區", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        self.kind = options(Kind, self._first)
        self.kind.setToolTip("速度與延遲使用大的移動；死區使用小的間隔逐步增加、再逐步減少的命令")
        self.command = QComboBox()
        self.command.setToolTip("指示燈或命令的紀錄，須和位置使用相同的時間起點")
        self.change = options(Change, Change.ANY)
        self.change.setToolTip("指示燈閃一下代表一次命令時，選擇只有亮起")
        self.times, self.late, self.noise = QLineEdit(), QLineEdit(), QLineEdit()
        self.times.setPlaceholderText("0.3, 0.8, 1.3")
        self.times.setToolTip("每次送出命令的時刻，由早到晚，以逗號或空白分隔")
        self.late.setPlaceholderText("0")
        self.late.setToolTip("時刻的最大誤差，例如影片一格的一半")
        self.noise.setToolTip("同一個位置重複讀取時，約 95% 的讀值不會超過的誤差")
        self.uncertainty = QComboBox()
        self.uncertainty.setToolTip("位置的誤差範圍，會計入不確定度")
        self.uncertainty.addItem("沒有", None)
        for pick in self._limits:
            self.uncertainty.addItem(visible(pick.value.name), pick)
        form.addRow("估計", self.kind)
        form.addRow("命令", self.command)
        form.addRow("命令的時刻", self.change)
        form.addRow("時刻 (s)", self.times)
        form.addRow("時刻的誤差 (s)", self.late)
        form.addRow("位置的誤差範圍", self.uncertainty)
        form.addRow("讀值的誤差", self.noise)
        self._watch(
            self.kind, self.command, self.change, self.times, self.late, self.uncertainty,
            self.noise,
        )  # fmt: skip

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        return places(variable)

    def _show_fields(self) -> None:
        motion = self.kind.currentData() is Kind.MOTION
        typed = motion and self.command.currentData() is None
        self.form.setRowVisible(self.change, motion and not typed)
        for field in (self.times, self.late):
            self.form.setRowVisible(field, typed)
        self.form.setRowVisible(self.uncertainty, motion)
        self.form.setRowVisible(self.noise, not motion)

    def _source_changed(self) -> None:
        source = self.source.currentData()
        found = error_of(source, self._limits)
        self.uncertainty.blockSignals(True)
        self.uncertainty.setCurrentIndex(0 if found is None else found + 1)
        self.uncertainty.blockSignals(False)
        timed = source.time is not None
        self.noise.setPlaceholderText("由沒有移動時的偏差與起伏估計" if timed else "")
        self._list_commands()
        super()._source_changed()

    def _edited(self) -> None:
        if self.sender() is self.kind:
            self._list_commands()
        elif self.sender() is self.command:
            self._start_times()
        super()._edited()

    def _list_commands(self) -> None:
        """依位置與用途列出命令。目前的選擇仍可使用時保留。"""
        source, kind = self.source.currentData(), self.kind.currentData()
        before: Pick | None = self.command.currentData()
        found = commands_for(source, kind, self._others)
        self.command.blockSignals(True)
        self.command.clear()
        for pick in found:
            self.command.addItem(visible(pick.value.name), pick)
        if kind is Kind.MOTION:
            self.command.addItem("直接填入時刻", None)
        if before is not None and any(pick is before for pick in found):
            index = [pick is before for pick in found].index(True)
        else:
            usual = usual_command(source, found, self._together)
            index = self.command.count() - 1 if usual is None else usual
        self.command.setCurrentIndex(index)
        self.command.blockSignals(False)
        self._show_fields()

    def _start_times(self) -> None:
        """第一次改為填入時刻時，由先前的命令取得，方便移除其中幾次。"""
        if self.command.currentData() is not None or self._last is None or self.times.text():
            return
        pick, change = self._last
        try:
            times, late = command_times(pick.value, change)
        except PositioningError:
            return
        self.times.setText(", ".join(f"{t:.9g}" for t in times))
        self.times.setCursorPosition(0)  # 放不下時由第一次開始顯示
        self.late.setText(f"{late:.6g}")
        self._texts = [line.text() for line in self._lines]

    def settings(self) -> PositioningSettings:
        kind = self.kind.currentData()
        place, command = self.element.currentData(), self.command.currentData()
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        if kind is Kind.DEAD_BAND:
            unit = self.source.currentData().unit or "位置的單位"
            noise = number("讀值的誤差", self.noise.text(), unit)
            return PositioningSettings(kind, place, command, noise=noise)
        limits = self.uncertainty.currentData()
        if command is not None:
            change = self.change.currentData()
            self._last = command, change
            return PositioningSettings(kind, place, command, change, uncertainty=limits)
        if not self.times.text().strip():
            raise SettingsError(
                "還沒有命令的時刻", fix="填入每次送出命令的時刻，或選擇命令或指示燈的變數"
            )
        given = np.atleast_1d(parse_values(self.times.text()))
        if np.iscomplexobj(given):
            raise SettingsError("命令的時刻不是實數", fix="以秒為單位填入各個時刻")
        late = number("時刻的誤差", self.late.text(), "秒") or 0.0
        return PositioningSettings(
            kind, place, times=tuple(given.tolist()), late=late, uncertainty=limits
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        if settings.command is not None:
            source, given = element(variable, settings.element), settings.command
            if given.variable is variable and given.value.name == source.name:
                raise SettingsError(f"位置與命令都是「{source.name}」", fix="選擇另一個變數")
        return partial(analyse, variable, settings), program(variable, settings)
