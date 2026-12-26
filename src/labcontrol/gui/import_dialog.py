"""匯入精靈：預覽文字檔、設定格式與各欄、選擇時間，並指出有問題的行。

讀取與換算都在背景執行。每次改變設定就重新檢查，``匯入`` 使用檢查過的結果，因此看到的說明
就是實際匯入的內容。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.importing import (
    BadData,
    Backward,
    Field,
    FieldKind,
    Imported,
    Repeated,
    TimeAxis,
    fields,
    import_table,
    time_title,
)
from labcontrol.analysis.textfile import (
    DELIMITERS,
    ENCODINGS,
    MISSING,
    ImportDataError,
    RowProblem,
    Table,
    TextFormat,
    detect_format,
    known_unit,
    parse_table,
    read_data,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.background import Lookup
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.import_tables import (
    FieldModel,
    PreviewModel,
    field_view,
    preview_view,
    thermal,
)
from labcontrol.gui.labels import Hint, plain_label

_POLL_MS = 30
_LISTED = 1000  # 最多逐一列出的問題
_LAST_LINE = 2**31 - 1
_LINE = Qt.ItemDataRole.UserRole


class _Read(NamedTuple):
    """讀取的結果。知道格式但不能切開時，``table`` 是 None，``error`` 說明原因。"""

    format: TextFormat
    table: Table | None
    fields: tuple[Field, ...]
    error: ImportDataError | None


class ImportDialog(QDialog):
    """接受後，匯入的變數在 ``variables``。``path`` 在開啟後於背景讀取。"""

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"匯入資料 - {visible(path.name)}")
        self.resize(1080, 700)
        self.variables: tuple[Variable, ...] = ()
        self._path = path
        self._data: bytes | None = None
        self._table: Table | None = None
        self._detected: tuple[Field, ...] = ()  # 還沒修改過的各欄
        self._imported: Imported | None = None
        # 同一時間只有一件工作；進行中又改變設定時，只留最後一次的要求。
        self._job: tuple[Lookup, Callable[[Any], None]] | None = None
        self._next: tuple[Callable[[], Any], Callable[[Any], None]] | None = None
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self._start("正在讀取檔案…", lambda: read_data(path), self._loaded)

    # --- 建立畫面 ---

    def _build(self) -> None:
        self.format_row = QWidget()
        self.encoding = _choices(ENCODINGS)
        self.delimiter = _choices(DELIMITERS)
        self.decimal = _choices({".": ".", ",": ","})
        self.header_line, self.unit_line = _line_number(0), _line_number(0)
        self.data_line = _line_number(1)
        self.detect_button = QPushButton("重新推測")
        self.detect_button.setToolTip("由檔案的內容推測全部的格式")
        self.detect_button.setAutoDefault(False)
        row = _row(self.format_row)
        for text, widget in (
            ("編碼", self.encoding),
            ("分隔", self.delimiter),
            ("小數點", self.decimal),
            ("標題在第幾行", self.header_line),
            ("單位在第幾行", self.unit_line),
            ("資料由第幾行開始", self.data_line),
        ):
            row.addWidget(QLabel(text))
            row.addWidget(widget)
        row.addWidget(self.detect_button)
        row.addStretch(1)

        self.preview, self.columns = PreviewModel(), FieldModel()
        self.preview_view = preview_view(self.preview)
        self.column_view = field_view(self.columns)
        self.tables = QSplitter(Qt.Orientation.Horizontal)
        self.tables.addWidget(_titled("檔案的內容（左側是行號）", self.preview_view))
        self.tables.addWidget(_titled("要匯入的欄（按一下修改）", self.column_view))
        self.tables.setSizes([460, 600])
        self.tables.setChildrenCollapsible(False)

        self.time = QComboBox()
        self.time.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.time_unit = QLineEdit()
        self.time_unit.setPlaceholderText("例如 s、ms")
        self.time_unit.setMaximumWidth(100)
        self.from_zero = QCheckBox("由第一筆起算")
        self.repeated, self.backward = _options(Repeated), _options(Backward)
        self.bad = _options(BadData)
        self.missing = QLineEdit(" ".join(filter(None, MISSING)))
        self.missing.setToolTip("以空白分開，不分大小寫；空白的內容一律是缺值")
        self.choices = QWidget()
        form = QFormLayout(self.choices)
        form.setContentsMargins(0, 0, 0, 0)
        when, order = QWidget(), QWidget()
        row = _row(when)
        for widget in (self.time, QLabel("單位"), self.time_unit, self.from_zero):
            row.addWidget(widget)
        row.addStretch(1)
        row = _row(order)
        for widget in (self.repeated, QLabel("時間倒退時"), self.backward):
            row.addWidget(widget)
        row.addStretch(1)
        form.addRow("時間欄", when)
        form.addRow("時間相同時", order)
        form.addRow("不能解讀的內容", self.bad)
        form.addRow("代表缺值的文字", self.missing)

        self.message = Hint()
        self.details = QListWidget()
        self.details.setMaximumHeight(110)
        self.details.setWordWrap(True)
        buttons = QDialogButtonBox()
        self.import_button = buttons.addButton("匯入", QDialogButtonBox.ButtonRole.AcceptRole)
        self.import_button.setDefault(True)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(plain_label(f"檔案：{self._path}"))
        layout.addWidget(self.format_row)
        layout.addWidget(self.tables, 1)
        layout.addWidget(self.choices)
        layout.addWidget(self.message)
        layout.addWidget(self.details)
        layout.addWidget(buttons)

        for box in (self.encoding, self.delimiter, self.decimal):
            box.activated.connect(self._detect_lines)
        for number in (self.header_line, self.unit_line, self.data_line):
            number.valueChanged.connect(self._read_as_written)
        self.detect_button.clicked.connect(self._detect_all)
        self.columns.edited.connect(self._check)
        self.time.activated.connect(self._time_changed)
        self.from_zero.toggled.connect(self._check)
        for box in (self.repeated, self.backward, self.bad):
            box.activated.connect(self._check)
        for line in (self.time_unit, self.missing):
            line.editingFinished.connect(self._check_if_changed)
        self._checked_text = self._texts()
        self.details.itemActivated.connect(self._go_to)
        self.details.itemClicked.connect(self._go_to)

    # --- 背景工作 ---

    def _start(self, text: str, action: Callable[[], Any], done: Callable[[Any], None]) -> None:
        self._imported = None
        self.import_button.setEnabled(False)
        self._tell(text)
        if self._job is None:
            self._job = Lookup(action), done
            self._timer.start()
        else:
            self._next = action, done

    def _poll(self) -> None:
        if self._job is None or not self._job[0].done:
            return
        (lookup, done), self._job = self._job, None
        if self._next is not None:
            (action, done), self._next = self._next, None
            self._job = Lookup(action), done
            return
        self._timer.stop()
        if lookup.error is None:
            done(lookup.result)
        else:
            self._failed(lookup.error)

    def _failed(self, error: Exception) -> None:
        if isinstance(error, ImportDataError):
            self._tell(str(error), problem=True, problems=error.problems)
        elif isinstance(error, LabControlError):
            self._tell(str(error), problem=True)
        elif isinstance(error, MemoryError):
            self._tell("記憶體不足\n修正方式：把檔案分成較小的部分再匯入", problem=True)
        else:
            text = f"發生未預期的錯誤：{type(error).__name__}：{error}"
            self._tell(f"{text}\n修正方式：把這段訊息回報給開發者", problem=True)

    # --- 讀取 ---

    def _loaded(self, data: bytes) -> None:
        self._data = data
        self._detect_all()

    def _detect_all(self) -> None:
        self._read(None)

    def _detect_lines(self) -> None:
        """編碼、分隔或小數點改變時，行號依新的寫法重新推測。"""
        self._read(
            None,
            encoding=self.encoding.currentData(),
            delimiter=self.delimiter.currentData(),
            decimal=self.decimal.currentData(),
        )

    def _read_as_written(self) -> None:
        try:
            written = TextFormat(
                self.encoding.currentData(),
                self.delimiter.currentData(),
                self.decimal.currentData(),
                self.header_line.value() or None,
                self.unit_line.value() or None,
                self.data_line.value(),
            )
        except ImportDataError as error:
            self._use(None)
            # 進行中的工作完成後不可蓋掉這個錯誤。
            self._start("", lambda error=error: error, self._failed)
            return
        self._read(written)

    def _read(self, format: TextFormat | None, **known: str) -> None:
        data, name = self._data, self._path.name
        if data is None:  # 檔案還沒讀完，或讀取失敗
            return
        self._use(None)

        def read() -> _Read:
            found, notes = (format, []) if format else detect_format(data, **known)
            try:
                table = parse_table(data, found, name)
            except ImportDataError as error:
                return _Read(found, None, (), error)
            table = replace(table, notes=(*notes, *table.notes))
            return _Read(found, table, fields(table), None)

        self._start("正在讀取…", read, self._show_read)

    def _show_read(self, read: _Read) -> None:
        self._show_format(read.format)
        if read.error is not None:
            self._failed(read.error)
            return
        self._use(read.table)
        # 格式只有小幅改變時，保留同一欄已經做過的修改。
        kept = {
            old: (new, used)
            for old, new, used in zip(
                self._detected, self.columns.fields, self.columns.used, strict=True
            )
        }
        before = self._time_field()
        same = [f.title for f in self._detected] == [f.title for f in read.fields]
        self._detected = read.fields
        self.columns.show(read.fields)
        initial = zip(read.fields, self.columns.used, strict=True)
        found = [kept.get(f, (f, used)) for f, used in initial]
        self.columns.show([f for f, _ in found], [used for _, used in found])
        self._show_times(before, keep=same)
        self._check()

    def _show_format(self, format: TextFormat) -> None:
        for box, value in (
            (self.encoding, format.encoding),
            (self.delimiter, format.delimiter),
            (self.decimal, format.decimal),
        ):
            box.setCurrentIndex(box.findData(value))
        for number, value in (
            (self.header_line, format.header_line),
            (self.unit_line, format.unit_line),
            (self.data_line, format.data_line),
        ):
            with QSignalBlocker(number):
                number.setValue(value or 0)

    def _use(self, table: Table | None) -> None:
        """換成新的表格；讀取期間不能修改各欄，避免修改後又被換掉。"""
        self._table = table
        self.preview.show(table)
        for widget in (self.column_view, self.choices):
            widget.setEnabled(table is not None)

    # --- 時間 ---

    def _show_times(self, before: Field | None, *, keep: bool) -> None:
        """可以當成時間的欄；``keep`` 表示各欄的標題沒有改變，保留原本的選擇。"""
        title = time_title(self._table)
        self.time.clear()
        self.time.addItem("沒有，各欄成為一般的陣列", None)
        for row, field in enumerate(self._detected):
            if field.kind in (FieldKind.NUMBER, FieldKind.CLOCK) and not field.shape:
                self.time.addItem(visible(field.title), row)
                if keep:
                    wanted = before is not None and field.columns == before.columns
                else:
                    wanted = field.title == title and self.time.currentIndex() == 0
                if wanted:
                    self.time.setCurrentIndex(self.time.count() - 1)
        now = self._time_field()
        changed = (now and (now.unit, now.kind)) != (before and (before.unit, before.kind))
        self._use_time(reset=not keep or changed)

    def _time_field(self) -> Field | None:
        """時間欄，以檔案原本的內容為準。"""
        row = self.time.currentData()
        return None if row is None else self._detected[row]

    def _use_time(self, *, reset: bool) -> None:
        field = self._time_field()
        numeric = field is not None and field.kind is FieldKind.NUMBER
        if reset:
            self.time_unit.setText(field.unit or "" if numeric else "")
            with QSignalBlocker(self.from_zero):
                # 日期與時刻一律由第一筆起算。
                self.from_zero.setChecked(field is not None and not numeric)
        self.time_unit.setEnabled(numeric)
        self.from_zero.setEnabled(numeric)
        self.repeated.setEnabled(field is not None)
        self.backward.setEnabled(field is not None)
        self.columns.set_time(self.time.currentData())

    def _time_changed(self) -> None:
        self._use_time(reset=True)
        self._check()

    def _axis(self) -> TimeAxis | None:
        field = self._time_field()
        if field is None:
            return None
        unit = self.time_unit.text().strip()
        return TimeAxis(
            field.title,
            (known_unit(unit) or unit) if unit else None,
            self.from_zero.isChecked(),
            self.repeated.currentData(),
            self.backward.currentData(),
            field.columns[0],
        )

    # --- 檢查 ---

    def _texts(self) -> tuple[str, str]:
        return self.time_unit.text(), self.missing.text()

    def _check_if_changed(self) -> None:
        """只是離開欄位時不必重新檢查。"""
        if self._texts() != self._checked_text:
            self._check()

    def _check(self) -> None:
        table = self._table
        if table is None:
            return
        self._checked_text = self._texts()
        axis, chosen = self._axis(), self.columns.selected
        bad, missing = self.bad.currentData(), self.missing.text().split()
        undecided = "、".join(f.title for f in chosen if thermal(f) and f.temperature is None)

        def work() -> Imported:
            if not chosen:
                raise ImportDataError("沒有選擇要匯入的欄", fix="至少勾選時間以外的一欄")
            if undecided:
                raise ImportDataError(
                    f"「{undecided}」的單位可能是溫度或溫差",
                    fix="在該欄的「溫度的種類」選擇溫度或溫差",
                )
            return import_table(table, axis, chosen, bad=bad, missing=missing)

        self._start("正在檢查…", work, self._show_checked)

    def _show_checked(self, imported: Imported) -> None:
        self._imported = imported
        self.import_button.setEnabled(True)
        timing = imported.timing
        lines = [f"可以匯入 {len(imported.variables)} 個變數"]
        if timing is None:
            lines[0] += f"，各 {len(imported.variables[0].values)} 筆，沒有時間"
        else:
            lines.append(f"時間：{timing.describe()}")
        self._tell("\n".join(lines), notes=imported.notes)

    def _tell(
        self,
        text: str,
        *,
        problem: bool = False,
        problems: tuple[RowProblem, ...] = (),
        notes: tuple[str, ...] = (),
    ) -> None:
        self.message.show_text(text, problem=problem)
        self.details.clear()
        for found in problems[:_LISTED]:
            content = f"：{found.content}" if found.content else ""
            item = QListWidgetItem(visible(f"{found}{content}"))
            item.setData(_LINE, found.line)
            item.setToolTip("按一下，在上方的內容中顯示這一行")
            self.details.addItem(item)
        if len(problems) > _LISTED:
            self.details.addItem(f"另有 {len(problems) - _LISTED} 處沒有列出")
        for note in notes:
            self.details.addItem(visible(f"注意：{note}"))
        self.details.setVisible(self.details.count() > 0)
        self.preview.mark(p.line for p in problems)

    def _go_to(self, item: QListWidgetItem) -> None:
        line = item.data(_LINE)
        row = -1 if line is None else self.preview.row_of(line)
        if row >= 0:
            self.preview_view.selectRow(row)
            index = self.preview.index(row, 0)
            self.preview_view.scrollTo(index, self.preview_view.ScrollHint.PositionAtCenter)

    def done(self, result: int) -> None:
        # 進行中的工作不能中斷，完成後結果直接丟棄。
        self._timer.stop()
        super().done(result)

    def accept(self) -> None:
        if self._imported is None:
            return
        self.variables = self._imported.variables
        super().accept()


def _choices(items: dict[str, str]) -> QComboBox:
    box = QComboBox()
    for value, text in items.items():
        box.addItem(text, value)
    return box


def _options(kind: type[Enum]) -> QComboBox:
    box = QComboBox()
    for option in kind:
        box.addItem(option.value, option)
    return box


def _line_number(least: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(least, _LAST_LINE)
    box.setMaximumWidth(80)
    box.setKeyboardTracking(False)
    if least == 0:
        box.setSpecialValueText("沒有")
    return box


def _row(widget: QWidget) -> QHBoxLayout:
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    return layout


def _titled(title: str, view: QWidget) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel(title))
    layout.addWidget(view, 1)
    return widget
