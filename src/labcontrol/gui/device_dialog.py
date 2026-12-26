"""連接裝置之前的設定：模型的每個通道使用裝置的哪個通道，以及輸出的安全值與限制。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.hardware import (
    Choice,
    Connection,
    Issue,
    Need,
    check,
    propose,
    suggested_timeout,
)
from labcontrol.apps.paramtext import exact_number, normalized, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.device import ChannelKind, ChannelSpec
from labcontrol.io.safety import OutputLimit
from labcontrol.io.simulated import SimulatedDevice

UNLIMITED = "不限制"
_ABOUT = (
    "模擬裝置在這台電腦中執行，不會輸出到任何硬體，用來在接上實機之前確認設定與操作。\n"
    "連線後輸出保持關閉，按「啟用輸出」才會送出命令。軟體的緊急停止不能取代實體急停。"
)
_HEADERS = ("模型的通道", "裝置的通道", "安全值", "下限", "上限", "每秒最多改變")
_TIMEOUT = "命令時限"


@dataclass(frozen=True)
class Setup:
    """使用者填寫的內容（欄位的文字），下次開啟時填回。鍵是模型的通道名稱與欄位。"""

    channels: Mapping[str, str] = field(default_factory=dict)
    fields: Mapping[tuple[str, str], str] = field(default_factory=dict)
    timeout: str | None = None  # 使用者沒有改過時是 None，改用建議值


class _Row:
    """模型的一個通道。輸入沒有限制，改為設定模擬裝置的讀值。"""

    def __init__(self, need: Need, channels: tuple[ChannelSpec, ...]) -> None:
        self.need = need
        wanted = need.points[0].wanted
        self.digital = wanted.kind is ChannelKind.DIGITAL
        unit = "" if wanted.unit in (None, "1") else f"，{wanted.unit}"
        self.label = plain_label(f"{need.name}（{need.label}{unit}）")
        self.label.setWordWrap(False)
        names = "、".join(dict.fromkeys(point.name for point in need.points))
        self.label.setToolTip(visible(f"模組：{names}").replace("&", "&amp;").replace("<", "&lt;"))
        self.channel = QComboBox()
        self.channel.addItem("請選擇", None)
        # 種類相同但範圍不合的也列出，選擇後會說明原因。
        self.channels = {
            c.name: c for c in channels if (c.kind, c.direction) == (wanted.kind, wanted.direction)
        }
        for name in self.channels:
            self.channel.addItem(name, name)
        self.channel.setAccessibleName(f"{need.name} 的裝置通道")
        self.fields: dict[str, QWidget] = {}
        if self.digital:
            box = QComboBox()
            if need.writes:
                box.addItem("請選擇", "")
            box.addItem("假", "false")
            box.addItem("真", "true")
            self.fields["safe" if need.writes else "reading"] = box
        elif need.writes:
            for name in ("safe", "minimum", "maximum", "rate"):
                self.fields[name] = QLineEdit()
            self.fields["rate"].setPlaceholderText(f"數值或「{UNLIMITED}」")
            self.fields["safe"].setPlaceholderText("必填")
        else:
            self.fields["reading"] = QLineEdit("0")
        titles = {
            "safe": "安全值",
            "minimum": "下限",
            "maximum": "上限",
            "rate": "每秒最多改變",
            "reading": "模擬的讀值",
        }
        self.titles = titles
        for name, box in self.fields.items():
            box.setAccessibleName(f"{need.name} 的{titles[name]}")

    @property
    def chosen(self) -> ChannelSpec | None:
        return self.channels.get(self.channel.currentData())

    def text(self, name: str) -> str:
        box = self.fields[name]
        return box.currentData() if isinstance(box, QComboBox) else box.text()

    def fill(self, name: str, text: str) -> None:
        box = self.fields[name]
        if isinstance(box, QComboBox):
            box.setCurrentIndex(max(box.findData(text), 0))
        else:
            box.setText(text)

    def show_range(self) -> None:
        """上下限留白時使用裝置的範圍，因此以淡色顯示它。"""
        channel = self.chosen
        for name in ("minimum", "maximum"):
            if name in self.fields:
                text = "" if channel is None else exact_number(float(getattr(channel, name)))
                self.fields[name].setPlaceholderText(text)

    def limit(self, problems: list[Issue]) -> OutputLimit:
        """輸出的限制；填寫有問題時加入 ``problems``，並以可通過檢查的值代替。"""

        def number(name: str) -> float | None:
            text = normalized(self.text(name))
            if name == "rate" and text == UNLIMITED:
                return math.inf
            if not text:
                if name in ("safe", "rate"):
                    fix = "填入數值" + (
                        f"；確定不需要時填「{UNLIMITED}」" if name == "rate" else ""
                    )
                    problems.append(Issue(f"沒有填入{self.titles[name]}", fix, self.need))
                return None
            try:
                return parse_number(text, self.titles[name])
            except LabControlError as error:
                problems.append(Issue(error.reason, error.fix, self.need))
                return None

        before = len(problems)
        if self.digital:
            text = self.text("safe")
            if not text:
                problems.append(Issue("沒有選擇安全值", "選擇真或假", self.need))
            return OutputLimit(safe=text == "true")
        limit = OutputLimit(*(number(name) for name in ("safe", "minimum", "maximum", "rate")))
        if len(problems) > before:
            channel = self.chosen
            return OutputLimit(0.0 if channel is None else channel.minimum, rate=math.inf)
        return limit

    def reading(self) -> float | bool:
        text = self.text("reading")
        return text == "true" if self.digital else parse_number(text, self.titles["reading"])


class DeviceDialog(QDialog):
    """選擇通道與限制；按「連線」後由 ``connection`` 取得還沒連線的 ``Connection``。

    只有模擬裝置。全部的問題都列出，沒有問題時才能連線。
    """

    def __init__(
        self, found: tuple[Need, ...], setup: Setup | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("連接模擬裝置")
        self.resize(820, 520)
        self._found = found
        self._device = SimulatedDevice()
        self.connection: Connection | None = None
        self.rows = {need.name: _Row(need, self._device.channels) for need in found}
        self._suggested = exact_number(suggested_timeout(found))
        self.timeout = QLineEdit(self._suggested)
        self.timeout.setMaximumWidth(120)
        self.timeout.setAccessibleName(_TIMEOUT)
        self.timeout.setToolTip("啟用輸出後，超過這個時間沒有新的命令，就送出安全值並關閉輸出")
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._restore(setup or Setup())

        buttons = QDialogButtonBox()
        self.connect_button = buttons.addButton("連線", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        times = QFormLayout()
        times.addRow(f"{_TIMEOUT}（秒）", self.timeout)
        layout = QVBoxLayout(self)
        layout.addWidget(plain_label(_ABOUT))
        layout.addWidget(self._scrolled(self._table()), 3)
        layout.addLayout(times)
        layout.addWidget(self._scrolled(self.message), 2)
        layout.addWidget(buttons)

        self.timeout.textEdited.connect(self._explain)
        for row in self.rows.values():
            for box in (row.channel, *row.fields.values()):
                signal = box.activated if isinstance(box, QComboBox) else box.textEdited
                signal.connect(self._explain)
        self._explain()

    def _scrolled(self, content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(content)
        return area

    def _table(self) -> QWidget:
        table = QWidget()
        grid = QGridLayout(table)
        for column, title in enumerate(_HEADERS):
            grid.addWidget(QLabel(title), 0, column)
        for number, row in enumerate(self.rows.values(), 1):
            grid.addWidget(row.label, number, 0)
            grid.addWidget(row.channel, number, 1)
            if "reading" in row.fields:
                line = QHBoxLayout()
                line.addWidget(QLabel("模擬裝置固定傳回"))
                line.addWidget(row.fields["reading"])
                line.addStretch(1)
                grid.addLayout(line, number, 2, 1, len(_HEADERS) - 2)
            for column, name in enumerate(("safe", "minimum", "maximum", "rate"), 2):
                if name in row.fields:
                    grid.addWidget(row.fields[name], number, column)
        grid.setRowStretch(len(self.rows) + 1, 1)
        grid.setColumnStretch(len(_HEADERS) - 1, 1)
        return table

    def _restore(self, setup: Setup) -> None:
        proposed = {
            name: choice.channel
            for name, choice in propose(self._found, self._device.channels).items()
        }
        for name, row in self.rows.items():
            channel = setup.channels.get(name, proposed.get(name))
            row.channel.setCurrentIndex(max(row.channel.findData(channel), 0))
            for field_name in row.fields:
                if (name, field_name) in setup.fields:
                    row.fill(field_name, setup.fields[name, field_name])
        if setup.timeout is not None:
            self.timeout.setText(setup.timeout)

    @property
    def setup(self) -> Setup:
        timeout = self.timeout.text()
        return Setup(
            {name: row.chosen.name for name, row in self.rows.items() if row.chosen is not None},
            {(name, f): row.text(f) for name, row in self.rows.items() for f in row.fields},
            None if timeout == self._suggested else timeout,
        )

    def _examine(self) -> tuple[dict[str, Choice], float, list[Issue]]:
        """選擇、命令時限與全部的問題。"""
        problems: list[Issue] = []
        choices = {}
        for name, row in self.rows.items():
            limit = row.limit(problems) if row.need.writes else None
            if not row.need.writes:
                try:
                    if row.chosen is not None:
                        self._device.set_input(row.chosen.name, row.reading())
                except LabControlError as error:
                    problems.append(
                        Issue(f"模擬的讀值不合規定：{error.reason}", error.fix, row.need)
                    )
            if row.chosen is not None:
                choices[name] = Choice(row.chosen.name, limit)
        try:
            timeout = parse_number(self.timeout.text(), _TIMEOUT)
        except LabControlError as error:
            problems.append(Issue(error.reason, error.fix))
            timeout = suggested_timeout(self._found)
        problems = [*check(self._found, self._device, choices, timeout), *problems]
        order = {name: number for number, name in enumerate(self.rows)}
        problems.sort(key=lambda issue: -1 if issue.need is None else order[issue.need.name])
        return choices, timeout, problems

    def _explain(self) -> None:
        for row in self.rows.values():
            row.show_range()
        problems = self._examine()[2]
        self.connect_button.setEnabled(not problems)
        self.message.show_text(
            "\n\n".join(map(str, problems)) or "設定沒有問題，可以連線。", problem=bool(problems)
        )

    def accept(self) -> None:
        choices, timeout, problems = self._examine()
        if problems:  # 按 Enter 也不可略過
            self._explain()
            return
        self.connection = Connection(self._device, self._found, choices, command_timeout=timeout)
        super().accept()
