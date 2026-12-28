"""轉換寫法的對話框：在轉移函數、零點與極點及狀態空間之間轉換。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QFormLayout, QHeaderView, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import Form
from labcontrol.apps.convert_tool import ConvertSettings, analyse, other_form, program
from labcontrol.apps.frequency_tool import place_label, places
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, options


class ConvertDialog(AnalysisDialog):
    source_title = "系統"
    element_title = "路徑"
    element_tip = "轉移函數與零點、極點只能表示一個輸入與一個輸出"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("轉換寫法", every, chosen, parent)
        header = self.table.horizontalHeader()  # 矩陣的一列比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.target = options(Form, Form.POLYNOMIALS)
        self.target.setToolTip(
            "轉移函數：分子與分母的係數，加入方塊圖後容易看懂與修改\n"
            "零點與極點：直接看到各個根，重複的根合併成相同的值\n"
            "狀態空間：A、B、C、D 四個矩陣，用於狀態回授與狀態估計"
        )
        form.addRow("換成", self.target)
        self._watch(self.target)

    def _source_changed(self) -> None:
        now = self.source.currentData().system.form
        if self.target.currentData() is now:  # 換成相同的寫法沒有意義
            self.target.blockSignals(True)
            self.target.setCurrentIndex(self.target.findText(other_form(now).value))
            self.target.blockSignals(False)
        super()._source_changed()

    def _places(self, item: NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        return place_label(place)

    def settings(self) -> ConvertSettings:
        return ConvertSettings(self.target.currentData(), self.element.currentData())

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
