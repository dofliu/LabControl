"""由模型線性化的對話框：選擇輸入與輸出、工作點，並顯示得到的線性系統。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from threading import Event

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLineEdit,
    QTableWidgetItem,
    QWidget,
)

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.linearize_tool import (
    LinearizeSettings,
    ModelSource,
    PointKind,
    Role,
    analyse,
    check_time,
    parse_text,
    program,
    value_text,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.core.errors import visible
from labcontrol.core.signals import describe_shape
from labcontrol.engine.linearization import SignalChoice, SignalKey, StateChoice
from labcontrol.gui.analysis_dialog import AnalysisDialog, options
from labcontrol.gui.term_table import EditTable

_TITLES = ("訊號", "輸入", "輸出", "平衡條件", "數值", "單位")
_NAME, _INPUT, _OUTPUT, _ROLE, _VALUE, _UNIT = range(len(_TITLES))
_WIDTHS = (165, 42, 42, 122, 80, 60)
_STATE_TITLES = ("模組的狀態", "初始值", "改用")
_TIPS = {
    Role.MODEL: "由原本的連線決定",
    Role.FIXED: "取代原本的連線，固定在填入的數值",
    Role.FREE: "取代原本的連線，由程式找出使系統平衡的數值；填入的是起始值",
    Role.WANTED: "平衡時須等於填入的數值；通常另外需要一個「由程式決定」的訊號",
    Role.PART: "只要求影響這個訊號的模組平衡，例如另一個積分會一直增加時",
}


@dataclass(frozen=True)
class SignalRow:
    """一個訊號填寫的內容。"""

    input: bool = False
    output: bool = False
    role: Role = Role.MODEL
    text: str = ""


@dataclass(frozen=True)
class LinearizeEntries:
    """填寫的內容，修改模型後再次開啟時恢復；以識別碼與名稱對應，其他模型不會誤用。"""

    title: str = ""
    closed: bool = False
    point: PointKind = PointKind.BALANCED
    moment: str = ""
    until: str = ""
    signals: Mapping[object, SignalRow] = field(default_factory=dict)
    states: Mapping[object, str] = field(default_factory=dict)


class LinearizeDialog(AnalysisDialog):
    """不需要選擇工作區的資料。``entries`` 是上次填寫的內容。"""

    settings_width = 560

    def __init__(
        self,
        source: ModelSource,
        name: str = "P",
        entries: LinearizeEntries | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self.model = source
        same = entries is not None and entries.title == source.title
        self._before = entries if same else LinearizeEntries()
        self._name = name
        self._cancel = Event()  # 目前的計算不再需要
        super().__init__(f"模型線性化：{visible(source.title)}", (), None, parent)
        self.resize(1280, 760)

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._before
        self.name = QLineEdit(self._name)
        self.name.setToolTip("加入工作區時使用的名稱")
        self.signals = SignalTable(self.model.signals, before.signals)
        self.closed = QComboBox()
        self.closed.addItem("取代原本的訊號，前面的部分斷開", False)
        self.closed.addItem("加在原本的訊號上，迴路保持連接", True)
        self.closed.setCurrentIndex(int(before.closed))
        self.closed.setToolTip(
            "取代：選擇控制器的輸出當成輸入時，得到受控體\n"
            "加上：例如干擾，得到的是包含回授的整個系統"
        )
        self.point = options(PointKind, before.point)
        self.point.setToolTip(
            "平衡點：全部的狀態不再改變\n模擬：以模型的模擬設定由 0 秒算到這個時刻，不使用實機"
        )
        self.moment = QLineEdit(before.moment)
        self.moment.setPlaceholderText("0")
        self.moment.setToolTip("步階等訊號源使用這個時刻的數值；步階改變之前是起始值")
        self.until = QLineEdit(before.until or self.model.settings.stop_time)
        self.until.setToolTip("須是模擬步長的整數倍；時間很長時需要等待")
        self.states = StateTable(self.model.states, before.states)
        form.addRow("名稱", self.name)
        form.addRow("輸入的接法", self.closed)
        form.addRow("工作點", self.point)
        form.addRow("訊號源的時刻 (s)", self.moment)
        form.addRow("模擬到 (s)", self.until)
        form.addRow(self.signals)
        form.addRow(self.states)
        self._watch(self.name, self.closed, self.point, self.moment, self.until)
        self.signals.edited.connect(self.refresh)
        self.states.edited.connect(self.refresh)

    def _show_fields(self) -> None:
        balanced = self.point.currentData() is PointKind.BALANCED
        self.form.setRowVisible(self.moment, balanced)
        self.form.setRowVisible(self.until, not balanced)
        self.form.setRowVisible(self.states, balanced and self.states.rowCount() > 0)
        self.signals.show_conditions(balanced)

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    @property
    def entries(self) -> LinearizeEntries:
        return LinearizeEntries(
            self.model.title,
            self.closed.currentData(),
            self.point.currentData(),
            self.moment.text(),
            self.until.text(),
            self.signals.entries(),
            self.states.entries(),
        )

    def settings(self) -> LinearizeSettings:
        kind = self.point.currentData()
        balanced = kind is PointKind.BALANCED
        common = {
            "name": self.name.text(),
            "inputs": self.signals.marked(_INPUT),
            "outputs": self.signals.marked(_OUTPUT),
            "closed": self.closed.currentData(),
            "point": kind,
            "time": check_time((self.moment if balanced else self.until).text()),
        }
        if not balanced:  # 沒有顯示的欄位即使填錯，也不影響結果
            return LinearizeSettings(**common)
        given = self.signals.conditions()
        return LinearizeSettings(
            **common,
            fixed=given[Role.FIXED],
            free=given[Role.FREE],
            wanted=given[Role.WANTED] | given[Role.PART],
            states=self.states.given(),
        )

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        self._cancel.set()  # 模擬可能很久；設定改變後不必等它完成
        self._cancel = Event()
        settings = self.settings()
        action = partial(analyse, self.model, settings, self._cancel.is_set)
        return action, program(self.model, settings)

    def done(self, result: int) -> None:
        self._cancel.set()
        super().done(result)


class _Table(EditTable):
    """第一欄是名稱、不能修改；內容改變時發出 ``edited``。"""

    edited = Signal()

    def __init__(self, titles: Sequence[str], widths: Sequence[int], height: int) -> None:
        super().__init__(titles, height)
        self.verticalHeader().setDefaultSectionSize(26)
        self.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate(widths):
            self.setColumnWidth(column, width)

    def put(self, row: int, column: int, text: str, *, editable: bool = False) -> None:
        item = QTableWidgetItem(text if editable else visible(text))
        flags = Qt.ItemFlag.ItemIsEnabled
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable
        item.setFlags(flags)
        if text and not editable:  # 提示會被當成 HTML；名稱可能來自別人的檔案
            safe = visible(text).replace("&", "&amp;").replace("<", "&lt;")
            item.setToolTip(f"<span>{safe}</span>")
        self.setItem(row, column, item)


class SignalTable(_Table):
    """每個訊號一列：是否當成輸入或輸出，以及尋找平衡點時的條件。"""

    def __init__(self, signals: Sequence[SignalChoice], before: Mapping[object, SignalRow]) -> None:
        super().__init__(_TITLES, _WIDTHS, 230)
        self._signals = signals
        self._roles: list[QComboBox] = []
        self.setRowCount(len(signals))
        for row, signal in enumerate(signals):
            old = before.get(_identity(signal), SignalRow())
            size = f"（{describe_shape(signal.shape)}）" if signal.shape else ""
            self.put(row, _NAME, signal.label + size)
            for column, checked in ((_INPUT, old.input), (_OUTPUT, old.output)):
                item = QTableWidgetItem()
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsSelectable
                )
                state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                item.setCheckState(state)
                item.setToolTip(f"當成線性系統的{_TITLES[column]}")
                self.setItem(row, column, item)
            box = options(Role, old.role)
            for i, role in enumerate(Role):
                box.setItemData(i, _TIPS[role], Qt.ItemDataRole.ToolTipRole)
            box.setToolTip(_TIPS[old.role])
            box.currentIndexChanged.connect(partial(self._role_chosen, row))
            self._roles.append(box)
            self.setCellWidget(row, _ROLE, box)
            self.put(row, _VALUE, old.text, editable=old.role.valued)
            self.put(row, _UNIT, signal.unit or "")
        self.itemChanged.connect(lambda _: self.edited.emit())

    def show_conditions(self, shown: bool) -> None:
        for column in (_ROLE, _VALUE):
            self.setColumnHidden(column, not shown)

    def _role_chosen(self, row: int, *_: object) -> None:
        role = self._role(row)
        text = self.item(row, _VALUE).text()
        self.blockSignals(True)
        if role.valued and not text:  # 由模型目前的數值開始修改
            text = value_text(self._signals[row].start)
        self.put(row, _VALUE, text if role.valued else "", editable=role.valued)
        self.blockSignals(False)
        self._roles[row].setToolTip(_TIPS[role])
        self.edited.emit()

    def _role(self, row: int) -> Role:
        return self._roles[row].currentData()

    def _checked(self, row: int, column: int) -> bool:
        return self.item(row, column).checkState() is Qt.CheckState.Checked

    def marked(self, column: int) -> tuple[SignalKey, ...]:
        """依表格的順序。"""
        return tuple(s.key for row, s in enumerate(self._signals) if self._checked(row, column))

    def conditions(self) -> dict[Role, dict[SignalKey, object]]:
        found: dict[Role, dict[SignalKey, object]] = {role: {} for role in Role}
        for row, signal in enumerate(self._signals):
            role = self._role(row)
            value = None
            if role.valued:
                text = self.item(row, _VALUE).text()
                value = parse_text(signal.label, text, signal.shape)
            found[role][signal.key] = value
        return found

    def entries(self) -> dict[object, SignalRow]:
        return {
            _identity(signal): SignalRow(
                self._checked(row, _INPUT),
                self._checked(row, _OUTPUT),
                self._role(row),
                self.item(row, _VALUE).text(),
            )
            for row, signal in enumerate(self._signals)
        }


class StateTable(_Table):
    """尋找平衡點時，各模組狀態的起始值；空白表示使用模組的初始值。"""

    def __init__(self, states: Sequence[StateChoice], before: Mapping[object, str]) -> None:
        super().__init__(_STATE_TITLES, (220, 120, 120), 110)
        self._states = states
        self.setToolTip("平衡點不只一個時，由這裡的數值開始尋找，例如單擺的上方與下方")
        self.setRowCount(len(states))
        for row, state in enumerate(states):
            self.put(row, 0, state.name)
            self.put(row, 1, value_text(state.start))
            text = before.get((state.block_id, state.name), "")
            self.put(row, 2, text, editable=True)
        self.itemChanged.connect(lambda _: self.edited.emit())

    def given(self) -> dict[str, object]:
        found = {}
        for row, state in enumerate(self._states):
            text = self.item(row, 2).text()
            if text.strip():
                found[state.key] = parse_text(state.name, text, state.start.shape)
        return found

    def entries(self) -> dict[object, str]:
        return {
            (state.block_id, state.name): self.item(row, 2).text()
            for row, state in enumerate(self._states)
        }


def _identity(signal: SignalChoice) -> object:
    return signal.ref, signal.label
