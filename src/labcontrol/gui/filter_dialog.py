"""濾波器設計的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from PySide6.QtWidgets import QDialogButtonBox, QFormLayout, QLineEdit, QWidget

from labcontrol.analysis.filters import MAX_ORDER, MAX_TAPS, Band
from labcontrol.analysis.sampling import SamplingError, sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.filter_tool import (
    FilterSettings,
    Method,
    Run,
    Sizing,
    analyse,
    default_cutoff,
    program,
)
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import LabControlError
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole

_DEFAULT = FilterSettings(Band.LOWPASS, (1.0,))


class FilterDialog(AnalysisDialog):
    """``place`` 把模組加入方塊圖並回傳要顯示的說明，無法加入時丟出錯誤；省略時沒有這個按鈕。"""

    element_title = "圖中的元素"
    element_tip = "只決定圖中顯示哪一個元素；全部的元素都會濾波"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self._place = place
        super().__init__("濾波器設計", every, chosen, parent)

    def _build(self, every: Sequence[Variable]) -> None:
        super()._build(every)
        self.place_button = self.buttons.addButton(
            "加入方塊圖", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.place_button.setToolTip("在主視窗的方塊圖加入相同設定的模組，須自行連接")
        self.place_button.setAutoDefault(False)
        self.place_button.setVisible(self._place is not None)
        self.place_button.clicked.connect(self.place_block)

    def _build_settings(self, form: QFormLayout) -> None:
        self.band = options(Band, _DEFAULT.band)
        self.method = options(Method, _DEFAULT.method)
        self.cutoff, self.upper = QLineEdit(), QLineEdit()
        self.sizing = options(Sizing, _DEFAULT.sizing)
        self.order = whole(1, MAX_ORDER, _DEFAULT.order)
        self.order.setToolTip("愈高則衰減愈快，但延遲也愈長")
        self.taps = whole(3, MAX_TAPS, _DEFAULT.taps)
        self.taps.setSingleStep(2)
        self.taps.setToolTip("必須是奇數；愈多則過渡帶愈窄，但延遲也愈長")
        self.stop, self.stop_upper = QLineEdit(), QLineEdit()
        self.transition = QLineEdit()
        self.transition.setToolTip("保留與移除的頻率之間的寬度，截止頻率在它的中央")
        self.attenuation = QLineEdit()
        self.attenuation.setPlaceholderText(f"{_DEFAULT.attenuation:g}")
        self.ripple = QLineEdit()
        self.ripple.setPlaceholderText(f"{_DEFAULT.ripple:g}")
        self.run = options(Run, _DEFAULT.run)
        self.run.setToolTip("往返各一次會用到之後的資料，因此不能用於即時執行的濾波器")
        form.addRow("保留的頻率", self.band)
        form.addRow("種類", self.method)
        form.addRow("截止頻率 (Hz)", self.cutoff)
        form.addRow("上截止頻率 (Hz)", self.upper)
        form.addRow("階數或點數", self.sizing)
        form.addRow("階數", self.order)
        form.addRow("點數", self.taps)
        form.addRow("阻帶的頻率 (Hz)", self.stop)
        form.addRow("上阻帶的頻率 (Hz)", self.stop_upper)
        form.addRow("過渡帶的寬度 (Hz)", self.transition)
        form.addRow("至少衰減 (dB)", self.attenuation)
        form.addRow("漣波 (dB)", self.ripple)
        form.addRow("起始與方向", self.run)
        self._watch(
            self.band, self.method, self.cutoff, self.upper, self.sizing, self.order, self.taps,
            self.stop, self.stop_upper, self.transition, self.attenuation, self.ripple, self.run,
        )  # fmt: skip

    def _show_fields(self) -> None:
        two, fir = self._two, self.method.currentData() is Method.FIR
        needed = self.sizing.currentData() is Sizing.NEEDED
        for field, used in {
            self.upper: two,
            self.order: not fir and not needed,
            self.taps: fir and not needed,
            self.stop: not fir and needed,
            self.stop_upper: not fir and needed and two,
            self.transition: fir and needed,
            self.attenuation: fir or needed,
            self.ripple: self.method.currentData() is Method.CHEBYSHEV,
        }.items():
            self.form.setRowVisible(field, used)

    @property
    def _two(self) -> bool:
        return self.band.currentData() in (Band.BANDPASS, Band.BANDSTOP)

    def _source_changed(self) -> None:
        # 沒有填入時使用的截止頻率隨資料的取樣率改變，因此顯示在欄位中。
        try:
            self._usual = default_cutoff(sampling_rate(self.source.currentData()))
            texts = [f"{f:g}" for f in self._usual]
        except SamplingError:  # 計算時會說明原因
            self._usual, texts = (0.0, 0.0), ["", ""]
        for field, text in zip((self.cutoff, self.upper), texts, strict=True):
            field.setPlaceholderText(text)
        super()._source_changed()

    def settings(self) -> FilterSettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的設計。
        method, sizing = self.method.currentData(), self.sizing.currentData()
        fir, needed = method is Method.FIR, sizing is Sizing.NEEDED
        cutoff = [_or(number("截止頻率", self.cutoff.text()), self._usual[0])]
        stops = [number("阻帶的頻率", self.stop.text())] if needed and not fir else []
        if self._two:
            cutoff.append(_or(number("上截止頻率", self.upper.text()), self._usual[1]))
            if stops:
                stops.append(number("上阻帶的頻率", self.stop_upper.text()))
        if any(f is None for f in stops):
            raise SettingsError("沒有填入阻帶的頻率", fix="填入需要達到指定衰減的頻率")
        ripple = self.ripple.text() if method is Method.CHEBYSHEV else ""
        return FilterSettings(
            band=self.band.currentData(),
            cutoff=tuple(cutoff),
            method=method,
            sizing=sizing,
            order=self.order.value(),
            taps=self.taps.value(),
            ripple=_or(number("漣波", ripple, "dB"), _DEFAULT.ripple),
            attenuation=_or(
                number("衰減", self.attenuation.text() if fir or needed else "", "dB"),
                _DEFAULT.attenuation,
            ),
            stopband=tuple(f for f in stops if f is not None),
            transition=number("過渡帶的寬度", self.transition.text()) if fir and needed else None,
            run=self.run.currentData(),
            element=self.element.currentData(),
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        sampling_rate(variable)  # 間隔不固定時先說明，否則會被當成截止頻率不合規定
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)

    # --- 加入方塊圖 ---

    def refresh(self) -> None:
        self.place_button.setEnabled(False)
        super().refresh()

    def _show(self, outcome: Outcome) -> None:
        super()._show(outcome)
        self.place_button.setEnabled(True)

    def place_block(self) -> None:
        if self._outcome is None or self._outcome.block is None or self._place is None:
            return
        try:
            text = self._place(*self._outcome.block)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        if self.run.currentData() is Run.BOTH_WAYS:
            text += "\n模組只能由前往後濾波，因此有延遲，和這裡的結果不同"
        self.message.show_text(text)


def _or(value: float | None, default: float) -> float:
    return default if value is None else value
