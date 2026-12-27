"""頻譜分析的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from functools import partial

from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit, QSpinBox, QWidget

from labcontrol.analysis.spectrum import MAX_TONES, SpectrumError, Trend, Window
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.spectrum_tool import Kind, SpectrumSettings, analyse, program
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog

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
        self.kind = _options(Kind, default.kind)
        self.remove = _options(Trend, default.remove)
        self.remove.setToolTip("計算前先移除，否則會蓋住低頻的成分；數值緩慢漂移時選擇直線的趨勢")
        self.count = _whole(1, MAX_TONES, default.count)
        self.window = _options(Window, default.window)
        self.window.setToolTip("一般使用 Hann；由圖上讀取振幅時，平頂最準確")
        self.segments = _whole(1, _MAX_SEGMENTS, default.segments)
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
        self._show_fields()
        self.kind.currentIndexChanged.connect(self._kind_changed)
        for box in (self.remove, self.window):
            box.currentIndexChanged.connect(self.refresh)
        for box in (self.count, self.segments):
            box.valueChanged.connect(self.refresh)
        for line in (self.low, self.high):
            line.editingFinished.connect(self._limits_edited)
        self._limits = "", ""

    def _kind_changed(self) -> None:
        self._show_fields()
        self.refresh()

    def _show_fields(self) -> None:
        """只顯示和目前的分析有關的設定。"""
        for field, kinds in self._used_by.items():
            self.form.setRowVisible(field, self.kind.currentData() in kinds)

    def _limits_edited(self) -> None:
        """離開欄位時也會呼叫；內容沒有改變就不重新計算。"""
        limits = self.low.text(), self.high.text()
        if limits != self._limits:
            self._limits = limits
            self.refresh()

    def settings(self) -> SpectrumSettings:
        kind = self.kind.currentData()
        # 沒有顯示的欄位即使填錯，也不影響目前的分析。
        band = kind is Kind.DENSITY
        low = _frequency("下限", self.low.text()) if band else None
        return SpectrumSettings(
            kind=kind,
            element=self.element.currentData(),
            remove=self.remove.currentData(),
            count=self.count.value(),
            window=self.window.currentData(),
            segments=self.segments.value(),
            low=0.0 if low is None else low,
            high=_frequency("上限", self.high.text()) if band else None,
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)


def _options(kind: type[Enum], default: Enum) -> QComboBox:
    box = QComboBox()
    for member in kind:
        box.addItem(member.value, member)
    box.setCurrentIndex(list(kind).index(default))
    return box


def _whole(low: int, high: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setKeyboardTracking(False)  # 輸入到一半時不計算
    return box


def _frequency(name: str, text: str) -> float | None:
    if not text.strip():
        return None
    try:
        return float(text)
    except ValueError:
        raise SpectrumError(f"{name}「{text}」不是數字", fix="填入以 Hz 為單位的數字") from None
