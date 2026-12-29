"""狀態估計的對話框：以極點位置或雜訊求增益，和狀態回授組合，並可把狀態估計模組加入方塊圖。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QHeaderView, QLineEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.estimation_tool import (
    Design,
    Entry,
    EstimationSettings,
    analyse,
    feedback_choices,
    integral_choices,
    measured_choices,
    measured_label,
    program,
    tracked_choices,
    usual_feedback,
    usual_integral,
)
from labcontrol.apps.state_feedback_tool import Plane, output_label, read_poles, read_weight
from labcontrol.apps.workbench import Outcome
from labcontrol.blocks.control import StateEstimator
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import options
from labcontrol.gui.placing_dialog import ExistingBlocks, PlacingDialog

_DEFAULT = EstimationSettings()
_SIZE_TIP = "一個數字表示全部相同；不同時依序填入，以逗號分開，矩陣的各列以分號分開"


class EstimationDialog(PlacingDialog):
    """``variables`` 是工作區的變數，從中選擇狀態回授的增益。"""

    updates = StateEstimator.spec.type_id, StateEstimator.spec.label
    source_title = "受控體"
    element_title = "量測的輸出"
    element_tip = "有感測器的輸出"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
        existing: ExistingBlocks | None = None,
        variables: Sequence[Variable] = (),
    ) -> None:
        self._gains = tuple(variables)
        super().__init__("狀態估計", every, chosen, parent, place, existing)
        header = self.table.horizontalHeader()  # 說明比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.design = options(Design, _DEFAULT.design)
        self.design.setToolTip(
            "雜訊：由干擾與量測雜訊的大小，求出估計誤差最小的增益\n"
            "極點的位置：直接指定估計誤差消失的快慢"
        )
        self.entry = options(Entry, _DEFAULT.entry)
        self.entry.setToolTip(
            "和輸入相同：干擾加在受控體的輸入端，例如力或電壓的變化\n"
            "每個狀態：干擾直接加在每個狀態的變化上"
        )
        self.process_noise, self.measurement_noise = QLineEdit(), QLineEdit()
        for field in (self.process_noise, self.measurement_noise):
            field.setPlaceholderText("1")
        self.plane = options(Plane, Plane.S)
        self.plane.setToolTip("離散系統的極點在 z 平面；填 s 平面的位置時，依取樣週期自動換算")
        self.poles = QLineEdit()
        self.current = QCheckBox("使用這一次的量測")
        self.current.setChecked(_DEFAULT.current)
        self.current.setToolTip(
            "不勾選時只使用之前的量測，適合讀取與計算需要的時間接近一個取樣週期時"
        )
        self.feedback, self.integral, self.tracked = QComboBox(), QComboBox(), QComboBox()
        self.feedback.setToolTip(
            "選擇工作區中狀態回授的增益，檢查以估計的狀態控制時的裕度\n"
            "增益的大小須是輸入的個數乘上狀態的個數，可以由「狀態回授」取得"
        )
        self.integral.setToolTip("狀態回授使用誤差的積分時選擇；命令的倍率不影響裕度，不必選擇")
        self.tracked.setToolTip("積分消除誤差的輸出，須和設計狀態回授時相同，見積分增益的說明")
        form.addRow("設計的方式", self.design)
        form.addRow("干擾的位置", self.entry)
        form.addRow("干擾的變異數 Q", self.process_noise)
        form.addRow("量測雜訊的變異數 R", self.measurement_noise)
        form.addRow("極點的平面", self.plane)
        form.addRow("極點", self.poles)
        form.addRow("", self.current)
        form.addRow("組合的狀態回授", self.feedback)
        form.addRow("積分的增益", self.integral)
        form.addRow("積分的輸出", self.tracked)
        self._watch(
            self.design, self.entry, self.process_noise, self.measurement_noise, self.plane,
            self.poles, self.current, self.tracked,
        )  # fmt: skip
        self.feedback.currentIndexChanged.connect(self._feedback_changed)
        self.integral.currentIndexChanged.connect(self._integral_changed)

    # --- 欄位 ---

    def _show_fields(self) -> None:
        system = self.source.currentData().system
        noise = self.design.currentData() is Design.NOISE
        self.form.setRowVisible(self.entry, noise)
        self.form.setRowVisible(self.process_noise, noise)
        self.form.setRowVisible(self.measurement_noise, noise)
        self.form.setRowVisible(self.plane, not noise and not system.continuous)
        self.form.setRowVisible(self.poles, not noise)
        self.form.setRowVisible(self.current, not system.continuous)
        self.form.setRowVisible(self.feedback, self.feedback.count() > 1)
        combined = self.feedback.currentData() is not None
        self.form.setRowVisible(self.integral, combined and self.integral.count() > 1)
        summed = combined and self.integral.currentData() is not None
        self.form.setRowVisible(self.tracked, summed and self.tracked.count() > 1)
        kind = "每次取樣的變異數，也就是標準差的平方"
        if system.continuous:
            kind = "雙邊的功率頻譜密度，單位是原本的單位平方乘上秒"
        self.process_noise.setToolTip(
            f"{kind}\n愈大愈相信量測，估計較快但雜訊較多；愈小愈相信模型\n{_SIZE_TIP}"
        )
        self.measurement_noise.setToolTip(f"{kind}，須大於 0，每個量測一個\n{_SIZE_TIP}")
        unit = "" if self._in_z() else "，單位是 rad/s"
        self.poles.setPlaceholderText(f"共 {system.order} 個")
        self.poles.setToolTip(
            f"共 {system.order} 個，以逗號分開；共軛的一對可以寫成 -1±2j{unit}\n"
            "常見的起點是比狀態回授的極點快 2 到 6 倍；愈快愈容易放大量測的雜訊"
        )

    def _in_z(self) -> bool:
        discrete = not self.source.currentData().system.continuous
        return discrete and self.plane.currentData() is Plane.Z

    def _source_changed(self) -> None:
        item = self.source.currentData()
        found = feedback_choices(item.system, self._gains)
        _fill(self.feedback, found, "不組合", usual_feedback(item.name, found))
        self._list_integrals()
        self._show_fields()
        super()._source_changed()

    def _feedback_changed(self) -> None:
        self._list_integrals()
        self._edited()

    def _integral_changed(self) -> None:
        self._list_tracked()
        self._edited()

    def _list_integrals(self) -> None:
        found = integral_choices(self.source.currentData().system, self._gains)
        usual = usual_integral(self.feedback.currentData(), found)
        _fill(self.integral, found, "沒有積分", usual)
        self._list_tracked()

    def _list_tracked(self) -> None:
        system, integral = self.source.currentData().system, self.integral.currentData()
        self.tracked.blockSignals(True)
        self.tracked.clear()
        for chosen in () if integral is None else tracked_choices(system, integral):
            self.tracked.addItem(output_label(system, chosen), chosen)
        self.tracked.blockSignals(False)

    def _places(self, item: NamedSystem) -> Any:
        return measured_choices(item.system)

    def _place_text(self, place: Any) -> str:
        return measured_label(place)

    # --- 計算 ---

    def settings(self) -> EstimationSettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        system = self.source.currentData().system
        given: dict[str, Any] = {
            "measured": self.element.currentData(),
            "current": self.current.isChecked(),
            "feedback": self.feedback.currentData(),
        }
        if given["feedback"] is not None and self.integral.currentData() is not None:
            given["integral"] = self.integral.currentData()
            given["tracked"] = self.tracked.currentData()
        if self.design.currentData() is Design.POLES:
            plane = self.plane.currentData()
            given["poles"] = read_poles(self.poles.text(), system.order, system.sample_time, plane)
            return EstimationSettings(Design.POLES, **given)
        return EstimationSettings(
            entry=self.entry.currentData(),
            process_noise=read_weight("干擾的變異數 Q", self.process_noise.text()),
            measurement_noise=read_weight("量測雜訊的變異數 R", self.measurement_noise.text()),
            **given,
        )

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)

    def _placed_note(self) -> str:
        chosen = self.element.currentData()
        measured = "y 接受控體的輸出"
        if chosen is not None:
            measured = f"y 只接{measured_label(chosen)}，須先以「分解」取出"
            if len(chosen) > 1:
                measured += "，再依序「合併」"
        return (
            f"{measured}；u 接實際送到受控體的值，也就是限制之後的控制器輸出；"
            "x 是估計的狀態，可以接到「狀態回授」的 x"
        )


def _fill(
    box: QComboBox, choices: Sequence[Variable], nothing: str, usual: Variable | None
) -> None:
    """列出變數，最前面是不使用；不送出訊號。"""
    box.blockSignals(True)
    box.clear()
    box.addItem(nothing, None)
    for variable in choices:
        box.addItem(visible(variable.name), variable)
    if usual is not None:
        box.setCurrentIndex(1 + next(i for i, v in enumerate(choices) if v is usual))
    box.blockSignals(False)
