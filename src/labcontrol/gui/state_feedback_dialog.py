"""狀態回授的對話框：以極點位置或權重求增益，並可把狀態回授模組加入方塊圖。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from PySide6.QtWidgets import QFormLayout, QHeaderView, QLineEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.apps.state_feedback_tool import (
    Command,
    Design,
    FeedbackSettings,
    Plane,
    analyse,
    output_choices,
    output_label,
    pole_count,
    program,
    read_poles,
    read_weight,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.blocks.control import StateFeedback
from labcontrol.gui.analysis_dialog import options
from labcontrol.gui.placing_dialog import ExistingBlocks, PlacingDialog

_DEFAULT = FeedbackSettings()
_WEIGHT_TIP = "一個數字表示全部相同；不同時依序填入，以逗號分開，矩陣的各列以分號分開"


class StateFeedbackDialog(PlacingDialog):
    updates = StateFeedback.spec.type_id, StateFeedback.spec.label
    source_title = "受控體"
    element_title = "跟隨命令的輸出"
    element_tip = "個數不能多於受控體的輸入"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
        existing: ExistingBlocks | None = None,
    ) -> None:
        super().__init__("狀態回授", every, chosen, parent, place, existing)
        header = self.table.horizontalHeader()  # 說明比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.design = options(Design, _DEFAULT.design)
        self.design.setToolTip(
            "權重：在誤差與控制器的輸出之間取捨，裕度通常比較大\n"
            "極點的位置：直接指定反應的快慢與阻尼"
        )
        self.plane = options(Plane, Plane.S)
        self.plane.setToolTip("離散系統的極點在 z 平面；填 s 平面的位置時，依取樣週期自動換算")
        self.poles = QLineEdit()
        self.state_weight, self.input_weight, self.integral_weight = (
            QLineEdit(),
            QLineEdit(),
            QLineEdit(),
        )
        self.state_weight.setToolTip(
            f"每個狀態一個，愈大該狀態愈快回到 0；常見的起點是 1 / 可以接受的最大值²\n{_WEIGHT_TIP}"
        )
        self.input_weight.setToolTip(f"每個輸入一個，愈大控制器的輸出愈小、反應愈慢\n{_WEIGHT_TIP}")
        self.integral_weight.setToolTip(f"每個跟隨命令的輸出一個，愈大誤差愈快消除\n{_WEIGHT_TIP}")
        for field in (self.state_weight, self.input_weight, self.integral_weight):
            field.setPlaceholderText("1")
        self.command = options(Command, _DEFAULT.command)
        self.command.setToolTip(
            "命令的倍率：反應直接，但有干擾或模型不準確時有誤差\n"
            "誤差的積分：固定的干擾造成的誤差最後會消除，需要量測該輸出"
        )
        form.addRow("設計的方式", self.design)
        form.addRow("極點的平面", self.plane)
        form.addRow("極點", self.poles)
        form.addRow("狀態的權重 Q", self.state_weight)
        form.addRow("輸入的權重 R", self.input_weight)
        form.addRow("跟隨命令的方式", self.command)
        form.addRow("積分的權重 Qi", self.integral_weight)
        self._watch(
            self.design, self.plane, self.poles, self.state_weight, self.input_weight,
            self.command, self.integral_weight,
        )  # fmt: skip

    def _show_fields(self) -> None:
        system = self.source.currentData().system
        weights = self.design.currentData() is Design.WEIGHTS
        integral = self.command.currentData() is Command.INTEGRAL
        self.form.setRowVisible(self.plane, not weights and not system.continuous)
        self.form.setRowVisible(self.poles, not weights)
        self.form.setRowVisible(self.state_weight, weights)
        self.form.setRowVisible(self.input_weight, weights)
        self.form.setRowVisible(self.integral_weight, weights and integral)

    def refresh(self) -> None:
        # 需要的個數也隨跟隨命令的輸出改變，因此每次計算之前更新
        count = pole_count(self.source.currentData().system, self._command_settings())
        unit = "" if self._in_z() else "，單位是 rad/s"
        self.poles.setPlaceholderText(f"共 {count} 個")
        self.poles.setToolTip(
            f"共 {count} 個，以逗號分開；共軛的一對可以寫成 -1±2j{unit}\n"
            "離原本的位置愈遠，控制器的輸出愈大"
        )
        super().refresh()

    def _source_changed(self) -> None:
        self._show_fields()
        super()._source_changed()

    def _places(self, item: NamedSystem) -> Any:
        return output_choices(item.system)

    def _place_text(self, place: Any) -> str:
        return output_label(self.source.currentData().system, place)

    def _in_z(self) -> bool:
        discrete = not self.source.currentData().system.continuous
        return discrete and self.plane.currentData() is Plane.Z

    def _command_settings(self) -> FeedbackSettings:
        """只有跟隨命令的方式。"""
        return FeedbackSettings(
            command=self.command.currentData(), tracked=self.element.currentData()
        )

    def settings(self) -> FeedbackSettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        system, basic = self.source.currentData().system, self._command_settings()
        given: dict[str, Any] = {"command": basic.command, "tracked": basic.tracked}
        if self.design.currentData() is Design.POLES:
            count = pole_count(system, basic)
            plane = self.plane.currentData()
            given["poles"] = read_poles(self.poles.text(), count, system.sample_time, plane)
            return FeedbackSettings(Design.POLES, **given)
        given["state_weight"] = read_weight("狀態的權重 Q", self.state_weight.text())
        given["input_weight"] = read_weight("輸入的權重 R", self.input_weight.text())
        if basic.command is Command.INTEGRAL:
            given["integral_weight"] = read_weight("積分的權重 Qi", self.integral_weight.text())
        return FeedbackSettings(**given)

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)

    def _placed_note(self) -> str:
        assert self._outcome is not None and self._outcome.block is not None
        ports = "x 接受控體全部的狀態"
        if self._outcome.block[1].get("command") == "integral":
            item = self.source.currentData()
            tracked = self.element.currentData() or tuple(range(item.system.outputs))
            ports += f"，y 接輸出 {'、'.join(str(i + 1) for i in tracked)}"
        return f"{ports}。模組沒有設定輸出的上下限，須依致動器的範圍填入"
