"""時域分析的對話框：系統的步階與脈衝響應，以及時間序列的響應指標。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QLineEdit, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import Role, place_label, places
from labcontrol.apps.time_response_tool import (
    RecordSettings,
    Response,
    Rise,
    SystemSettings,
    analyse_record,
    analyse_system,
    commands_for,
    record_program,
    system_program,
    usual_command,
)
from labcontrol.apps.workbench import (
    Outcome,
    Pick,
    SettingsError,
    element,
    element_label,
    elements,
    picks,
)
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options


class TimeResponseDialog(AnalysisDialog):
    """``every`` 包含系統與時間序列，欄位依選取的種類改變。``together`` 是在工作區選取的變數。"""

    source_title = "系統或資料"
    element_tip = "系統一次分析一組輸入與輸出，向量與矩陣一次分析一個元素"

    def __init__(
        self,
        every: Sequence[Variable | NamedSystem],
        chosen: Variable | NamedSystem | None = None,
        parent: QWidget | None = None,
        together: Sequence[Variable] = (),
    ) -> None:
        self._commands = picks([v for v in every if isinstance(v, Variable)])
        self._together = tuple(together)
        super().__init__("時域分析", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        self.role = options(Role, SystemSettings().role)
        self.role.setToolTip(
            "開迴路：控制器與受控體串聯，還沒有接回；分析接回後的響應與穩態誤差\n"
            "整個系統：已經包含回授，或本來就沒有回授"
        )
        self.response = options(Response, Response.STEP)
        self.length = QLineEdit()
        self.length.setPlaceholderText("自動")
        self.length.setToolTip("曲線畫到幾秒；響應指標不受影響")
        self.command = QComboBox()
        self.command.setToolTip("用來找出步階的時刻與穩態誤差，須和資料使用相同的時間起點")
        self.at, self.stop = QLineEdit(), QLineEdit()
        self.at.setPlaceholderText("命令改變的時刻")
        self.at.setToolTip("命令只改變一次時可以不填")
        self.stop.setPlaceholderText("到命令下一次改變或資料結束")
        self.stop.setToolTip("只分析到這個時刻")
        self.initial, self.final = QLineEdit(), QLineEdit()
        self.initial.setPlaceholderText("步階之前的平均")
        self.final.setPlaceholderText("最後 10% 時間的平均")
        self.band = QLineEdit("2")
        self.band.setToolTip("最後一次進入最終值附近的這個範圍時，就是安定時間；和變化量的比")
        self.rise = options(Rise, Rise.USUAL)
        self.rise.setToolTip("由變化量的百分之幾算到百分之幾")
        form.addRow("這個系統是", self.role)
        form.addRow("響應", self.response)
        form.addRow("畫到 (s)", self.length)
        form.addRow("命令", self.command)
        form.addRow("步階的時刻 (s)", self.at)
        form.addRow("結束的時刻 (s)", self.stop)
        form.addRow("起始值", self.initial)
        form.addRow("最終值", self.final)
        form.addRow("安定的範圍 ±(%)", self.band)
        form.addRow("上升時間", self.rise)
        self._watch(
            self.role, self.response, self.length, self.command, self.at, self.stop,
            self.initial, self.final, self.band, self.rise,
        )  # fmt: skip

    def _show_fields(self) -> None:
        system = isinstance(self.source.currentData(), NamedSystem)
        for field in (self.role, self.response, self.length):
            self.form.setRowVisible(field, system)
        for field in (self.command, self.at, self.stop, self.initial, self.final):
            self.form.setRowVisible(field, not system)
        step = not system or self.response.currentData() is Response.STEP
        for field in (self.band, self.rise):
            self.form.setRowVisible(field, step)

    def _source_changed(self) -> None:
        source = self.source.currentData()
        label = self.form.labelForField(self.element)
        assert isinstance(label, QLabel)
        label.setText("路徑" if isinstance(source, NamedSystem) else "元素")
        if isinstance(source, Variable):
            self._list_commands(source)
        self._show_fields()
        super()._source_changed()

    def _list_commands(self, source: Variable) -> None:
        """目前的選擇仍可使用時保留。"""
        before: Pick | None = self.command.currentData()
        found = commands_for(source, self._commands)
        self.command.blockSignals(True)
        self.command.clear()
        for pick in found:
            self.command.addItem(visible(pick.value.name), pick)
        self.command.addItem("沒有，直接填入時刻", None)
        kept = [i for i, pick in enumerate(found) if pick is before]
        index = kept[0] if kept else usual_command(source, found, self._together)
        self.command.setCurrentIndex(len(found) if index is None else index)
        self.command.blockSignals(False)

    def _places(self, item: Variable | NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item) if isinstance(item, NamedSystem) else elements(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        if isinstance(self.source.currentData(), NamedSystem):
            return place_label(place)
        return element_label(place)

    def settings(self) -> SystemSettings | RecordSettings:
        source, place = self.source.currentData(), self.element.currentData()
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        if isinstance(source, NamedSystem):
            role, response = self.role.currentData(), self.response.currentData()
            length = number("畫到幾秒", self.length.text(), "秒")
            if response is Response.IMPULSE:
                return SystemSettings(role, response, place, length)
            return SystemSettings(role, response, place, length, self._band(), self._rise())
        command = self.command.currentData()
        if command is not None and command.variable is source and command.index == place:
            name = element(source, place).name
            raise SettingsError(f"輸出與命令都是「{name}」", fix="選擇另一個命令")
        unit = source.unit or "資料的單位"
        return RecordSettings(
            place,
            command,
            number("步階的時刻", self.at.text(), "秒"),
            number("結束的時刻", self.stop.text(), "秒"),
            number("起始值", self.initial.text(), unit),
            number("最終值", self.final.text(), unit),
            self._band(),
            self._rise(),
        )

    def _band(self) -> float:
        value = number("安定的範圍", self.band.text(), "%")
        if value is None or not 0 < value < 100:
            text = self.band.text().strip()
            raise SettingsError(
                f"安定的範圍「{text}」不合規定", fix="填入大於 0 且小於 100 的百分比，例如 2"
            )
        return value / 100

    def _rise(self) -> Rise:
        return self.rise.currentData()

    def _task(self, item: Variable | NamedSystem) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        if isinstance(settings, SystemSettings):
            return partial(analyse_system, item, settings), system_program(item, settings)
        return partial(analyse_record, item, settings), record_program(item, settings)
