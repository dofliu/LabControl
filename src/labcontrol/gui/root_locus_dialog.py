"""根軌跡的對話框：填入增益，或在圖上點選極點的位置，查看閉迴路的極點。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QFormLayout, QHeaderView, QLineEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.apps.frequency_tool import place_label, places
from labcontrol.apps.root_locus_tool import (
    Choice,
    RootLocusSettings,
    analyse,
    point_text,
    program,
    read_gain,
    read_point,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, options
from labcontrol.gui.labels import Hint


class RootLocusDialog(AnalysisDialog):
    source_title = "開迴路"
    element_title = "路徑"
    element_tip = "有多個輸入或輸出時，一次分析一組"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("根軌跡", every, chosen, parent)
        self.source.setToolTip("控制器、受控體與感測器串聯，還沒有接回；以負回授接回時的極點")
        self.chart.picked.connect(self._pick)
        header = self.table.horizontalHeader()  # 複數比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.choice = options(Choice, Choice.GAIN)
        self.choice.setToolTip("填入位置時，使用軌跡上最接近的位置")
        self.gain = QLineEdit("1")
        self.gain.setToolTip("開迴路再乘上的倍率，0 以上")
        self.point = QLineEdit()
        self.point.setPlaceholderText("例如 -1+2j")
        self.point.setToolTip("希望的閉迴路極點；共軛的一對只填一個")
        form.addRow("選擇增益", self.choice)
        form.addRow("增益", self.gain)
        form.addRow("位置", self.point)
        hint = Hint()
        hint.show_text("也可以在圖上按一下，選擇最接近的極點")
        form.addRow(hint)
        self._watch(self.choice, self.gain, self.point)

    def _show_fields(self) -> None:
        by_gain = self.choice.currentData() is Choice.GAIN
        self.form.setRowVisible(self.gain, by_gain)
        self.form.setRowVisible(self.point, not by_gain)

    def _pick(self, x: float, y: float, pixel: float) -> None:
        self.choice.blockSignals(True)
        self.choice.setCurrentIndex(self.choice.findData(Choice.POINT))
        self.choice.blockSignals(False)
        self.point.setText(point_text(x, y, pixel))
        self._edited()

    def _places(self, item: NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        return place_label(place)

    def settings(self) -> RootLocusSettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        place = self.element.currentData()
        if self.choice.currentData() is Choice.GAIN:
            return RootLocusSettings(read_gain(self.gain.text()), None, place)
        return RootLocusSettings(point=read_point(self.point.text()), place=place)

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
