"""PID 整定的對話框：由系統或步階響應的紀錄求增益，並可把 PID 模組加入方塊圖。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from PySide6.QtWidgets import QFormLayout, QHeaderView, QLabel, QLineEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.tuning import ControllerKind
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.discretize_tool import read_number
from labcontrol.apps.frequency_tool import place_label, places
from labcontrol.apps.tuning_tool import (
    Goal,
    RecordSettings,
    TuningSettings,
    analyse,
    analyse_record,
    program,
    record_program,
    uses_filter,
    uses_margin,
)
from labcontrol.apps.workbench import Outcome, element_label, elements
from labcontrol.blocks.control import PID
from labcontrol.gui.analysis_dialog import number, options
from labcontrol.gui.command_box import CommandBox
from labcontrol.gui.placing_dialog import ExistingBlocks, PlacingDialog

_DEFAULT = TuningSettings()


class TuningDialog(PlacingDialog):
    """``every`` 包含系統與時間序列，欄位依選取的種類改變。``together`` 是在工作區選取的變數。"""

    updates = PID.spec.type_id, PID.spec.label
    source_title = "受控體或紀錄"
    element_title = "控制的路徑"
    element_tip = "有多個輸入或輸出時，PID 只使用其中一組"

    def __init__(
        self,
        every: Sequence[Variable | NamedSystem],
        chosen: Variable | NamedSystem | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
        existing: ExistingBlocks | None = None,
        together: Sequence[Variable] = (),
    ) -> None:
        self.command = CommandBox(every, together, "輸入", "還沒有選擇")
        super().__init__("PID 整定", every, chosen, parent, place, existing)
        header = self.table.horizontalHeader()  # 說明比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.command.setToolTip(
            "和輸出一起記錄的受控體輸入，例如加熱器的功率或馬達的電壓\n"
            "記錄時控制器須切到手動；設定值不是受控體的輸入"
        )
        self.at, self.stop = QLineEdit(), QLineEdit()
        self.at.setPlaceholderText("輸入改變的時刻")
        self.at.setToolTip("輸入只改變一次時可以不填")
        self.stop.setPlaceholderText("到輸入下一次改變或資料結束")
        self.stop.setToolTip("只使用到這個時刻")
        self.kind = options(ControllerKind, _DEFAULT.kind)
        self.kind.setToolTip(
            "P：最簡單，通常有穩態誤差\n"
            "PI：消除穩態誤差，適合溫度、液位與轉速\n"
            "PD：受控體已經有積分，例如馬達的位置\n"
            "PID：需要較快的反應，也要消除穩態誤差"
        )
        self.goal = options(Goal, _DEFAULT.goal)
        self.goal.setToolTip("決定反應的快慢；自動選擇是保守的起點，由受控體的相位決定")
        self.frequency = QLineEdit()
        self.frequency.setToolTip("愈高反應愈快，但控制器的輸出愈大，也愈容易受雜訊影響")
        self.margin = QLineEdit()
        self.margin.setPlaceholderText(f"{_DEFAULT.phase_margin:g}")
        self.margin.setToolTip("愈大愈穩定，超越量通常愈小；一般是 45 到 70 度")
        self.delay = QLineEdit()
        self.delay.setPlaceholderText("0")
        self.delay.setToolTip("受控體的系統沒有包含的延遲，例如輸送、計算與通訊的時間")
        self.period = QLineEdit()
        self.period.setPlaceholderText("空白時連續執行")
        self.period.setToolTip("控制器以程式執行時，每隔多久計算一次")
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("微分時間的十分之一")
        self.filter.setToolTip("微分前先濾波的時間常數；愈長愈不受雜訊影響，但相位愈落後")
        form.addRow("受控體的輸入", self.command)
        form.addRow("步階的時刻 (s)", self.at)
        form.addRow("結束的時刻 (s)", self.stop)
        form.addRow("控制器", self.kind)
        form.addRow("速度", self.goal)
        form.addRow("頻率 (rad/s)", self.frequency)
        form.addRow("相位裕度 (度)", self.margin)
        form.addRow("延遲 (s)", self.delay)
        form.addRow("取樣週期 (s)", self.period)
        form.addRow("微分濾波時間 (s)", self.filter)
        self._watch(
            self.command, self.at, self.stop, self.kind, self.goal, self.frequency, self.margin,
            self.delay, self.period, self.filter,
        )  # fmt: skip

    def _show_fields(self) -> None:
        system = self._system()
        for field in (self.command, self.at, self.stop):
            self.form.setRowVisible(field, system is None)
        self.form.setRowVisible(self.delay, system is not None)  # 由紀錄估計的模型已經包含延遲
        kind, goal = self.kind.currentData(), self.goal.currentData()
        self.form.setRowVisible(self.frequency, goal is not Goal.AUTOMATIC)
        self.form.setRowVisible(self.margin, uses_margin(kind, goal))
        self.form.setRowVisible(self.filter, uses_filter(kind))
        # 離散的受控體已經有取樣週期
        self.form.setRowVisible(self.period, system is None or system.system.continuous)

    def _system(self) -> NamedSystem | None:
        """選取的系統；選取紀錄時是 None。"""
        source = self.source.currentData()
        return source if isinstance(source, NamedSystem) else None

    def _source_changed(self) -> None:
        source = self.source.currentData()
        label = self.form.labelForField(self.element)
        assert isinstance(label, QLabel)
        label.setText("元素" if isinstance(source, Variable) else self.element_title)
        if isinstance(source, Variable):
            self.command.list_for(source)
        self._show_fields()
        super()._source_changed()

    def _places(self, item: Variable | NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item) if isinstance(item, NamedSystem) else elements(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        return element_label(place) if self._system() is None else place_label(place)

    def settings(self) -> TuningSettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        system = self._system()
        kind, goal = self.kind.currentData(), self.goal.currentData()
        frequency = margin = period = lag = None
        if goal is not Goal.AUTOMATIC:
            frequency = read_number(goal.value, self.frequency.text(), "rad/s", "6")
        if uses_margin(kind, goal):
            margin = read_number("相位裕度", self.margin.text(), "度", "60")
        if system is None or system.system.continuous:
            period = read_number("取樣週期", self.period.text(), "秒", "0.01")
        if uses_filter(kind):
            lag = number("微分濾波時間", self.filter.text(), "秒")
        return TuningSettings(
            kind,
            goal,
            frequency,
            _DEFAULT.phase_margin if margin is None else margin,
            0.0 if system is None else number("延遲", self.delay.text(), "秒") or 0.0,
            period,
            lag,
            _DEFAULT.place if system is None else self.element.currentData(),
        )

    def record(self) -> RecordSettings:
        """選取紀錄時，如何由它估計受控體。"""
        place = self.element.currentData()
        return RecordSettings(
            place,
            self.command.chosen(self.source.currentData(), place),
            number("步階的時刻", self.at.text(), "秒"),
            number("結束的時刻", self.stop.text(), "秒"),
        )

    def _task(self, item: Variable | NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        if isinstance(item, Variable):
            record = self.record()
            calculate = partial(analyse_record, item, record, settings)
            return calculate, record_program(item, record, settings)
        return partial(analyse, item, settings), program(item, settings)

    def _placed_note(self) -> str:
        return "模組沒有設定輸出的上下限，須依致動器的範圍填入"
