"""系統識別的對話框：由輸入與輸出的紀錄估計系統，並以另一組資料檢查。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from labcontrol.analysis.identification import MAX_STATES
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.identify_tool import (
    Check,
    IdentifySettings,
    Shape,
    analyse,
    program,
    recorded_with,
    usual_checks,
    usual_input,
)
from labcontrol.apps.time_response_tool import commands_for, looks_like_command
from labcontrol.apps.workbench import Outcome, Pick, picks
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole
from labcontrol.gui.command_box import CommandBox

_DEFAULT = IdentifySettings()
_USUAL_ZEROS = -1  # 「比極點少一個」在欄位中的值
_NOTHING = "還沒有選擇"
_PICK = Qt.ItemDataRole.UserRole

type _Key = tuple[int, tuple[int, ...]]


def _key(pick: Pick | None) -> _Key | None:
    """分辨是否為同一個變數的同一個元素。"""
    return None if pick is None else (id(pick.variable), pick.index)


class _MoreList(QListWidget):
    """勾選其他的輸入或輸出。"""

    def list_for(self, found: Sequence[Pick], checked: set[_Key | None]) -> None:
        """不送出訊號。"""
        self.blockSignals(True)
        self.clear()
        for pick in found:
            item = QListWidgetItem(visible(pick.value.name), self)
            item.setData(_PICK, pick)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            on = _key(pick) in checked
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        rows = min(self.count(), 4) * max(self.sizeHintForRow(0), 0)  # 更多時捲動
        self.setFixedHeight(rows + 2 * self.frameWidth() + 4)
        self.blockSignals(False)

    def chosen(self) -> tuple[Pick, ...]:
        items = [self.item(row) for row in range(self.count())]
        return tuple(i.data(_PICK) for i in items if i.checkState() is Qt.CheckState.Checked)


class _CheckTable(QTableWidget):
    """其他的輸入與輸出在另一份紀錄中的對應，每列一個選單。"""

    def __init__(self) -> None:
        super().__init__(0, 2)
        self.setHorizontalHeaderLabels(["識別", "檢查"])
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.setFixedHeight(120)

    def list_for(self, names: Sequence[str]) -> list[QComboBox]:
        self.setRowCount(0)
        self.setRowCount(len(names))
        boxes = []
        for row, name in enumerate(names):
            item = QTableWidgetItem(visible(name))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip(visible(name))
            self.setItem(row, 0, item)
            boxes.append(QComboBox())
            self.setCellWidget(row, 1, boxes[-1])
        return boxes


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
        self.command = CommandBox(every, together, "輸入", _NOTHING, usual_input)
        self._records, self._together = picks(every), tuple(together)
        self._main: tuple[_Key | None, ...] | None = None  # 兩個清單目前對應的輸出與輸入
        self._matched: tuple[_Key | None, ...] | None = None  # 檢查的選單目前對應的輸出與輸入
        self._by_hand: dict[object, Pick] = {}  # 使用者選擇的檢查資料，重新列出時保留
        self._check_boxes: list[QComboBox] = []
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
        self.more_outputs, self.more_inputs = _MoreList(), _MoreList()
        tip = "只列出時刻和輸出相同的資料\n全部的輸出共用相同的極點；多個輸入須各自獨立改變"
        for more in (self.more_outputs, self.more_inputs):
            more.setToolTip(tip)
            more.itemChanged.connect(self._edited)
        self.more_checks = _CheckTable()
        self.more_checks.setToolTip("單位相同的有好幾個時，依工作區的順序對應；須確認沒有對調")
        form.addRow("輸入", self.command)
        form.addRow("模型", self.shape)
        form.addRow("其他的輸出", self.more_outputs)
        form.addRow("其他的輸入", self.more_inputs)
        form.addRow("階數", self.order)
        form.addRow("零點的個數", self.zeros)
        form.addRow("延遲 (s)", self.delay)
        form.addRow("", self.feedthrough)
        form.addRow("", self.offset)
        form.addRow("檢查的資料", self.check)
        form.addRow("識別使用到 (s)", self.until)
        form.addRow("檢查的輸出", self.other_output)
        form.addRow("檢查的輸入", self.other_input)
        form.addRow("其他的檢查", self.more_checks)
        for box in (self.other_output, self.other_input):  # 須在重新計算之前
            box.currentIndexChanged.connect(partial(self._chosen_by_hand, box, box))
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
        for more in (self.more_outputs, self.more_inputs):
            self.form.setRowVisible(more, not transfer and more.count() > 0)
        check = self.check.currentData()
        self.form.setRowVisible(self.until, check is Check.LATER)
        other = check is Check.OTHER
        self.form.setRowVisible(self.other_output, other)
        self.form.setRowVisible(self.other_input, other)
        self.form.setRowVisible(self.more_checks, other and bool(self._check_boxes))

    def _source_changed(self) -> None:
        self.command.list_for(self.source.currentData())
        super()._source_changed()

    def refresh(self) -> None:
        """清單隨輸出與輸入改變，須在計算之前更新。"""
        self._list_more()
        self._list_checks()
        self._show_fields()
        super().refresh()

    def _list_more(self) -> None:
        """其他的輸出與輸入；已經勾選的仍可使用時保留。"""
        output = self.source.currentData()
        main = _key(Pick(output, self.element.currentData())), _key(self.command.currentData())
        if main == self._main:
            return
        first, self._main = self._main is None, main
        found = [p for p in recorded_with(output, self._records) if _key(p) not in main]
        ticked = [{_key(p) for p in m.chosen()} for m in (self.more_outputs, self.more_inputs)]
        if first:  # 一起選取的先勾選，像命令的是輸入
            for pick in found:
                if any(pick.variable is v for v in self._together):
                    ticked[looks_like_command(pick.value)].add(_key(pick))
        for more, checked in zip((self.more_outputs, self.more_inputs), ticked, strict=True):
            more.list_for(found, checked)

    def _more(self) -> tuple[tuple[Pick, ...], tuple[Pick, ...]]:
        if self.shape.currentData() is Shape.TRANSFER:
            return (), ()
        return self.more_outputs.chosen(), self.more_inputs.chosen()

    def _list_checks(self) -> None:
        """另一份紀錄的選單；使用者選擇的仍可使用時保留，其餘依單位與順序對應。"""
        output = Pick(self.source.currentData(), self.element.currentData())
        command: Pick | None = self.command.currentData()
        outs, ins = self._more()
        matched = (_key(output), _key(command), *map(_key, outs), None, *map(_key, ins))
        if matched == self._matched:
            return
        self._matched = matched
        found = commands_for(output.variable, self._records)
        inputs = () if command is None else (command, *ins)
        usual = usual_checks((output, *outs), inputs, found, self._together)
        extra = [*outs, *ins]
        self._check_boxes = self.more_checks.list_for([p.value.name for p in extra])
        boxes = [self.other_output, *self._check_boxes[: len(outs)]]
        boxes += [self.other_input, *self._check_boxes[len(outs) :]]
        roles: list[object] = [self.other_output, *map(_key, outs)]
        roles += [self.other_input, *map(_key, ins)]
        for box, role, pick in zip(boxes, roles, usual or [None] * len(boxes), strict=True):
            box.blockSignals(True)
            box.clear()
            for one in found:
                box.addItem(visible(one.value.name), one)
            box.addItem(_NOTHING, None)
            wanted = _key(self._by_hand.get(role))
            if not any(_key(one) == wanted for one in found):
                wanted = _key(pick)
            index = next((i for i, one in enumerate(found) if _key(one) == wanted), len(found))
            box.setCurrentIndex(index)
            box.blockSignals(False)
        for box, pick in zip(self._check_boxes, extra, strict=True):
            box.currentIndexChanged.connect(partial(self._chosen_by_hand, box, _key(pick)))
            box.currentIndexChanged.connect(self._edited)

    def _chosen_by_hand(self, box: QComboBox, role: object, _index: int = 0) -> None:
        pick = box.currentData()
        if pick is None:
            self._by_hand.pop(role, None)
        else:
            self._by_hand[role] = pick

    # --- 計算 ---

    def settings(self) -> IdentifySettings:
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        output, place = self.source.currentData(), self.element.currentData()
        shape, check = self.shape.currentData(), self.check.currentData()
        transfer, zeros = shape is Shape.TRANSFER, self.zeros.value()
        other = check is Check.OTHER
        more_outputs, more_inputs = self._more()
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
            more_outputs=more_outputs,
            more_inputs=more_inputs,
            more_checks=tuple(box.currentData() for box in self._check_boxes) if other else (),
        )

    def _task(self, item: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
