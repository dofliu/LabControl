"""系統識別的對話框：由輸入與輸出的紀錄估計系統，並以另一組資料檢查。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QHeaderView, QLineEdit, QWidget

from labcontrol.analysis.identification import MAX_STATES
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.identify_tool import (
    Check,
    IdentifySettings,
    Shape,
    analyse,
    program,
    usual_check,
    usual_input,
)
from labcontrol.apps.time_response_tool import commands_for
from labcontrol.apps.workbench import Outcome, Pick, picks
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole
from labcontrol.gui.command_box import CommandBox

_DEFAULT = IdentifySettings()
_USUAL_ZEROS = -1  # 「比極點少一個」在欄位中的值


class IdentifyDialog(AnalysisDialog):
    """``every`` 是工作區的時間序列，``together`` 是在工作區選取的變數。"""

    source_title = "輸出"
    element_tip = "向量與矩陣一次使用一個元素"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        together: Sequence[Variable] = (),
    ) -> None:
        self.command = CommandBox(every, together, "輸入", "還沒有選擇", usual_input)
        self._records, self._together = picks(every), tuple(together)
        super().__init__("系統識別", every, chosen, parent)
        header = self.table.horizontalHeader()  # 說明比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.command.setToolTip(
            "和輸出一起記錄的輸入，例如馬達的電壓；兩者的時刻須相同\n"
            "輸入要有足夠的變化，例如隨機的方波、多次步階或掃頻"
        )
        self.shape = options(Shape, _DEFAULT.shape)
        self.shape.setToolTip(
            "轉移函數：可以指定零點的個數與延遲，並列出係數的標準差\n"
            "狀態空間：取樣比系統的變化快很多時較準確；狀態沒有物理意義"
        )
        self.order = whole(1, MAX_STATES, _DEFAULT.order)
        self.order.setToolTip(
            "極點的個數。由 1 開始增加，直到殘差不再明顯降低；較低的階數會一起列出比較\n"
            "階數高而資料多時，計算需要較久"
        )
        self.zeros = whole(_USUAL_ZEROS, MAX_STATES, _USUAL_ZEROS)
        self.zeros.setSpecialValueText("比極點少一個")
        self.zeros.setToolTip("分子的次數；和階數相同時，表示輸入會立刻影響輸出")
        self.delay = QLineEdit()
        self.delay.setPlaceholderText("0")
        self.delay.setToolTip(
            "輸入改變後，輸出經過多久才開始反應；須是取樣間隔的整數倍\n"
            "不確定時填入不同的值，比較 BIC"
        )
        self.feedthrough = QCheckBox("輸入立刻影響輸出")
        self.feedthrough.setChecked(_DEFAULT.feedthrough)
        self.offset = QCheckBox("估計輸出固定的偏移")
        self.offset.setChecked(_DEFAULT.offset)
        self.offset.setToolTip("輸入是 0 時輸出不是 0，例如室溫或感測器的零點")
        self.check = options(Check, _DEFAULT.check)
        self.check.setToolTip(
            "以沒有參與識別的資料檢查，才能發現階數太高\n"
            "另一份紀錄：另外一次記錄的輸出與輸入，取樣間隔須相同"
        )
        self.until = QLineEdit()
        self.until.setPlaceholderText("前面的三分之二")
        self.until.setToolTip("這個時刻之前的資料用於識別，之後的用於檢查")
        self.other_output, self.other_input = QComboBox(), QComboBox()
        self.other_output.setToolTip("另外一次記錄的輸出；單位不同時自動換算")
        self.other_input.setToolTip("和檢查的輸出一起記錄的輸入")
        form.addRow("輸入", self.command)
        form.addRow("模型", self.shape)
        form.addRow("階數", self.order)
        form.addRow("零點的個數", self.zeros)
        form.addRow("延遲 (s)", self.delay)
        form.addRow("", self.feedthrough)
        form.addRow("", self.offset)
        form.addRow("檢查的資料", self.check)
        form.addRow("識別使用到 (s)", self.until)
        form.addRow("檢查的輸出", self.other_output)
        form.addRow("檢查的輸入", self.other_input)
        # 須在重新計算之前：另一份紀錄的輸入依單位選擇
        self.command.currentIndexChanged.connect(
            lambda: self._list_checks(self.source.currentData())
        )
        self._watch(
            self.command, self.shape, self.order, self.zeros, self.delay, self.feedthrough,
            self.offset, self.check, self.until, self.other_output, self.other_input,
        )  # fmt: skip

    # --- 欄位 ---

    def _show_fields(self) -> None:
        transfer = self.shape.currentData() is Shape.TRANSFER
        self.form.setRowVisible(self.zeros, transfer)
        self.form.setRowVisible(self.delay, transfer)
        self.form.setRowVisible(self.feedthrough, not transfer)
        check = self.check.currentData()
        self.form.setRowVisible(self.until, check is Check.LATER)
        self.form.setRowVisible(self.other_output, check is Check.OTHER)
        self.form.setRowVisible(self.other_input, check is Check.OTHER)

    def _source_changed(self) -> None:
        output = self.source.currentData()
        self.command.list_for(output)
        self._list_checks(output)
        super()._source_changed()

    def _list_checks(self, output: Variable) -> None:
        """另一份紀錄的選單；目前的選擇仍可使用時保留。"""
        command: Pick | None = self.command.currentData()
        given = None if command is None else command.variable
        found = commands_for(output, self._records)
        usual = usual_check(output, given, found, self._together) or (None, None)
        for box, pick in zip((self.other_output, self.other_input), usual, strict=True):
            before = box.currentData()
            box.blockSignals(True)
            box.clear()
            for one in found:
                box.addItem(visible(one.value.name), one)
            box.addItem("還沒有選擇", None)
            wanted = before if any(one is before for one in found) else pick
            index = next((i for i, one in enumerate(found) if one is wanted), len(found))
            box.setCurrentIndex(index)
            box.blockSignals(False)

    # --- 計算 ---

    def settings(self) -> IdentifySettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        output, place = self.source.currentData(), self.element.currentData()
        shape, check = self.shape.currentData(), self.check.currentData()
        transfer, zeros = shape is Shape.TRANSFER, self.zeros.value()
        other = check is Check.OTHER
        return IdentifySettings(
            element=place,
            command=self.command.chosen(output, place),
            shape=shape,
            order=self.order.value(),
            zeros=zeros if transfer and zeros != _USUAL_ZEROS else None,
            delay=(number("延遲", self.delay.text(), "秒") or 0.0) if transfer else 0.0,
            feedthrough=not transfer and self.feedthrough.isChecked(),
            offset=self.offset.isChecked(),
            check=check,
            until=(number("識別使用到", self.until.text(), "秒") if check is Check.LATER else None),
            other_output=self.other_output.currentData() if other else None,
            other_input=self.other_input.currentData() if other else None,
        )

    def _task(self, item: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
