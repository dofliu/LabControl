"""頻域分析的對話框：波德圖、奈奎斯特圖、裕度與頻寬。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QFormLayout, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.apps.frequency_tool import (
    FrequencySettings,
    FrequencyUnit,
    Role,
    analyse,
    place_label,
    places,
    program,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, options


class FrequencyDialog(AnalysisDialog):
    source_title = "系統"
    element_title = "路徑"
    element_tip = "有多個輸入或輸出時，一次分析一組"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("頻域分析", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        default = FrequencySettings()
        self.role = options(Role, default.role)
        self.role.setToolTip(
            "開迴路：控制器與受控體串聯，還沒有接回，檢查裕度與閉迴路是否穩定\n"
            "整個系統：已經包含回授，或本來就沒有回授，檢查頻寬與共振"
        )
        self.unit = options(FrequencyUnit, default.unit)
        form.addRow("這個系統是", self.role)
        form.addRow("頻率的單位", self.unit)
        self._watch(self.role, self.unit)

    def _places(self, item: NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        return place_label(place)

    def settings(self) -> FrequencySettings:
        return FrequencySettings(
            self.role.currentData(), self.unit.currentData(), self.element.currentData()
        )

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
