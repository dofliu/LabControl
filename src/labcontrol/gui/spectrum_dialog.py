"""頻譜分析的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QFormLayout, QLineEdit, QWidget

from labcontrol.analysis.spectrum import MAX_TONES, Trend, Window
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.spectrum_tool import Kind, SpectrumSettings, analyse, program
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole

_MAX_SEGMENTS = 10_000


class SpectrumDialog(AnalysisDialog):
    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("頻譜分析", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        default = SpectrumSettings()
        self.kind = options(Kind, default.kind)
        self.remove = options(Trend, default.remove)
        self.remove.setToolTip("計算前先移除，否則會蓋住低頻的成分；數值緩慢漂移時選擇直線的趨勢")
        self.count = whole(1, MAX_TONES, default.count)
        self.window = options(Window, default.window)
        self.window.setToolTip("一般使用 Hann；由圖上讀取振幅時，平頂最準確")
        self.segments = whole(1, _MAX_SEGMENTS, default.segments)
        self.segments.setToolTip("愈多則雜訊的起伏愈小，但頻率的間隔愈大")
        self.low, self.high = QLineEdit(), QLineEdit()
        self.low.setPlaceholderText("0")
        self.high.setPlaceholderText("取樣率的一半")
        form.addRow("分析", self.kind)
        form.addRow("先移除", self.remove)
        form.addRow("最多幾個弦波", self.count)
        form.addRow("窗", self.window)
        form.addRow("分成幾段平均", self.segments)
        form.addRow("RMS 的下限 (Hz)", self.low)
        form.addRow("RMS 的上限 (Hz)", self.high)
        self._used_by = {
            self.remove: {Kind.TONES, Kind.AMPLITUDE, Kind.DENSITY},
            self.count: {Kind.TONES},
            self.window: {Kind.AMPLITUDE, Kind.DENSITY},
            self.segments: {Kind.DENSITY},
            self.low: {Kind.DENSITY},
            self.high: {Kind.DENSITY},
        }
        self._watch(self.kind, *self._used_by)

    def _show_fields(self) -> None:
        """只顯示和目前的分析有關的設定。"""
        for field, kinds in self._used_by.items():
            self.form.setRowVisible(field, self.kind.currentData() in kinds)

    def settings(self) -> SpectrumSettings:
        kind = self.kind.currentData()
        # 沒有顯示的欄位即使填錯，也不影響目前的分析。
        band = kind is Kind.DENSITY
        low = number("下限", self.low.text()) if band else None
        return SpectrumSettings(
            kind=kind,
            element=self.element.currentData(),
            remove=self.remove.currentData(),
            count=self.count.value(),
            window=self.window.currentData(),
            segments=self.segments.value(),
            low=0.0 if low is None else low,
            high=number("上限", self.high.text()) if band else None,
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)
