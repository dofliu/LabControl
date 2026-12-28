"""主控台面板：輸入與輸出、腳本，以及和工作區交換變數。放在工作區視窗中。"""

from __future__ import annotations

import os
import time
import tokenize
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.console import Console, Ended, Failure, Finished, NamedValue, Output
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.console_text import ConsoleInput, ConsoleOutput, fixed_font
from labcontrol.gui.file_prompts import FilePrompts

_POLL_MS = 50
_MAX_SHOWN = 20_000  # 每次更新最多顯示的字數；輸出更快時省略較舊的部分，畫面才不會停頓
_SLOW_SECONDS = 2.0  # 中斷後超過這個時間仍在執行時，說明可以強制結束
_MAX_SCRIPT = 2_000_000  # 位元組
_SCRIPT_FILTER = "Python 腳本 (*.py);;所有檔案 (*)"
_NAME = Qt.ItemDataRole.UserRole
_WELCOME = (
    "在下方輸入 Python 程式，按 Enter 執行。np（NumPy）與 Variable 已經可以使用。\n"
    "由工作區送入的變數以 .values、.time、.unit 取用，例如 speed.values.max()。\n"
    "程式的權限和本軟體相同，只執行你信任的內容。"
)


class ScriptError(LabControlError):
    """腳本檔不能開啟。"""


def read_script(path: Path) -> str:
    """依檔案宣告的編碼讀取，不執行任何內容。"""
    fix = "確認選擇的是 Python 腳本，並以 UTF-8 儲存"
    try:
        if (size := path.stat().st_size) > _MAX_SCRIPT:
            raise ScriptError(f"「{path.name}」有 {size / 1e6:.0f} MB，不像是腳本", fix=fix)
        with tokenize.open(path) as file:
            return file.read()
    except OSError as error:
        reason = error.strerror or str(error)
        raise ScriptError(
            f"無法讀取「{path.name}」：{reason}", fix="確認檔案存在且可以讀取"
        ) from error
    except (SyntaxError, UnicodeDecodeError, LookupError) as error:
        raise ScriptError(f"無法辨識「{path.name}」的文字編碼", fix=fix) from error


class ConsolePanel(FilePrompts, QWidget):
    """第一次執行或送入變數時才啟動子程序。

    ``selected`` 取得工作區中選取的變數；由主控台取回的變數以 ``fetched`` 送出，由工作區決定是否加入。
    """

    fetched = Signal(tuple)

    def __init__(self, selected: Callable[[], list[Variable | NamedSystem]]) -> None:
        super().__init__()
        self._selected = selected
        self._has_selection = False
        self._console: Console | None = None
        self._script: Path | None = None
        self._script_folder = ""
        self._started = 0.0  # 目前工作開始的時刻
        self._interrupted: float | None = None  # 要求中斷的時刻
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self._build()
        self.output.add_line(_WELCOME, "gray")
        self._show_state()

    def _build(self) -> None:
        def button(text: str, slot: Callable[[], object], tip: str) -> QPushButton:
            made = QPushButton(text)
            made.setToolTip(tip)
            made.clicked.connect(lambda: slot())
            return made

        self.output = ConsoleOutput()
        self.input = ConsoleInput()
        self.input.setPlaceholderText(
            "Enter 執行，Shift+Enter 換行；多行的區塊以空行結束，或按 Ctrl+Enter 執行全部"
        )
        self.input.submitted.connect(self.run_code)
        self.input.interrupted.connect(self.interrupt)
        self.interrupt_button = button("中斷", self.interrupt, "停止執行中的程式，保留變數")
        self.restart_button = button(
            "重新啟動", self.restart, "結束主控台的程序並清除其中的變數；工作區不受影響"
        )
        self.clear_button = button("清除畫面", self.output.clear, "清除輸出的文字，變數不變")
        self.state = QLabel()
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        bar = QHBoxLayout()
        bar.addWidget(self.state, 1)
        for made in (self.interrupt_button, self.restart_button, self.clear_button):
            bar.addWidget(made)
        lines = QSplitter(Qt.Orientation.Vertical)
        lines.addWidget(self.output)
        lines.addWidget(self.input)
        lines.setStretchFactor(0, 1)
        lines.setSizes([220, 60])
        lines.setChildrenCollapsible(False)

        self.script_name = QLabel("還沒有開啟腳本。開啟後先顯示內容，按「執行」才會執行。")
        self.script_name.setTextFormat(Qt.TextFormat.PlainText)
        self.script_name.setWordWrap(True)
        self.script_text = QPlainTextEdit()
        self.script_text.setReadOnly(True)
        self.script_text.setFont(fixed_font())
        self.script_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.script_text.cursorPositionChanged.connect(self._show_line)
        self.script_line = QLabel()
        self.open_button = button(
            "開啟腳本…", self.choose_script, "選擇 Python 腳本並顯示內容，不會執行"
        )
        self.run_button = button(
            "執行", self.run_script, "重新讀取檔案並執行；以其他程式修改後不必重新開啟"
        )
        top = QHBoxLayout()
        top.addWidget(self.script_name, 1)
        for widget in (self.script_line, self.open_button, self.run_button):
            top.addWidget(widget)
        script = QWidget()
        column = QVBoxLayout(script)
        column.addLayout(top)
        column.addWidget(self.script_text)

        self.tabs = QTabWidget()
        self.tabs.addTab(lines, "主控台")
        self.tabs.addTab(script, "腳本")

        self.names = QListWidget()
        self.names.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.names.itemSelectionChanged.connect(self._show_state)
        self.names.itemDoubleClicked.connect(lambda _: self.fetch())
        self.send_button = button(
            "送入選取的變數", self.send, "把工作區選取的變數送到主控台，取代同名的變數"
        )
        self.fetch_button = button("加入工作區", self.fetch, "把下方選取的變數加入工作區")
        exchange = QHBoxLayout()
        exchange.addWidget(self.send_button)
        exchange.addWidget(self.fetch_button)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(exchange)
        column.addWidget(QLabel("主控台的變數"))
        column.addWidget(self.names)

        parts = QSplitter(Qt.Orientation.Horizontal)
        parts.addWidget(self.tabs)
        parts.addWidget(side)
        parts.setStretchFactor(0, 1)
        parts.setSizes([800, 280])
        parts.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(parts, 1)

    # --- 執行 ---

    @property
    def busy(self) -> bool:
        return self._console is not None and self._console.busy

    def run_code(self, code: str) -> bool:
        """執行輸入的程式；執行中時不處理，輸入的內容保留。"""
        if not self._start(lambda console: console.run(code)):
            return False
        self.input.remember(code)
        self.input.clear()
        first, *rest = code.rstrip().split("\n")
        self.output.add_line("\n".join([f">>> {first}", *(f"... {line}" for line in rest)]), "blue")
        return True

    def _start(self, action: Callable[[Console], object]) -> bool:
        if self.busy:
            return False
        try:
            if self._console is None:
                self._console = Console()
                self._timer.start()
                self.output.add_line(f"主控台已啟動，工作資料夾：{os.getcwd()}", "gray")
            action(self._console)
        except LabControlError as error:  # 無法啟動，或程序剛好在這時結束
            self._show_failure(Failure(error.reason, error.fix))
            self._show_state()
            return False
        self._started, self._interrupted = time.monotonic(), None
        self._show_state()
        return True

    def interrupt(self) -> None:
        if self.busy:
            self._console.interrupt()
            self._interrupted = self._interrupted or time.monotonic()
            self._show_state()

    def restart(self) -> bool:
        """結束目前的程序；下次使用時再啟動新的。"""
        if self._console is None:
            return False
        if self.names.count() or self.busy:
            text = "主控台中的變數都會清除，工作區不受影響。"
            if self.busy:
                text = "執行中的程式會立即強制結束，正在寫入的檔案可能不完整。\n" + text
            if not self._confirm("重新啟動主控台", text, "重新啟動"):
                return False
        self.shut_down()
        self.output.add_line("主控台已結束，下次執行時重新啟動", "gray")
        return True

    def _confirm(self, title: str, text: str, yes: str) -> bool:
        buttons = QMessageBox.StandardButton
        return self._ask(title, text, {buttons.Cancel: "取消", buttons.Yes: yes}) == buttons.Yes

    def may_close(self) -> bool:
        """結束本軟體之前，仍有程式在執行時先詢問。"""
        text = "主控台的程式還在執行，現在結束會強制停止，正在寫入的檔案可能不完整。"
        return not self.busy or self._confirm("主控台仍在執行", text, "強制停止")

    def shut_down(self) -> None:
        """結束子程序，不等待。"""
        if self._console is not None:
            if self._console.busy:
                self._console.kill()
            else:
                self._console.close()
            self._forget()

    def _forget(self) -> None:
        self._console = None
        self._timer.stop()
        self.names.clear()
        self._show_state()

    # --- 腳本 ---

    def choose_script(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "開啟腳本", self._script_folder, _SCRIPT_FILTER)
        if path:
            self.open_script(path)

    def open_script(self, path: str | os.PathLike[str]) -> bool:
        """顯示內容，不執行；失敗時保留先前的腳本。"""
        path = Path(path).absolute()
        if not self._show_script(path):
            return False
        self._script, self._script_folder = path, str(path.parent)
        self.script_name.setText(visible(str(path)))
        self.tabs.setCurrentIndex(1)
        self._show_state()
        return True

    def _show_script(self, path: Path) -> bool:
        try:
            text = visible(read_script(path))
        except LabControlError as error:
            self._show_error("無法開啟腳本", error)
            return False
        if text != self.script_text.toPlainText():
            self.script_text.setPlainText(text)
        self._show_line()
        return True

    def _show_line(self) -> None:
        number = self.script_text.textCursor().blockNumber() + 1
        self.script_line.setText(f"第 {number} 行，共 {self.script_text.blockCount()} 行")

    def run_script(self) -> bool:
        """重新讀取檔案，因此畫面上的內容就是執行的內容。"""
        path = self._script
        if path is None or self.busy or not self._show_script(path):
            return False
        if not self._start(lambda console: console.run_script(path)):
            return False
        self.output.add_line(f"執行腳本 {path}", "blue")
        self.tabs.setCurrentIndex(0)
        return True

    # --- 交換變數 ---

    def set_selection(self, any_selected: bool) -> None:
        self._has_selection = any_selected
        self._show_state()

    def send(self) -> bool:
        variables = self._selected()
        if not variables or not self._start(lambda console: console.send(variables)):
            return False
        self.output.add_line("由工作區送入：" + "、".join(v.name for v in variables), "blue")
        return True

    def fetch(self) -> bool:
        names = [item.data(_NAME) for item in self.names.selectedItems()]
        return bool(names) and self._start(lambda console: console.fetch(names))

    # --- 更新畫面 ---

    def _poll(self) -> None:
        if self._console is None:
            return
        events = self._console.take()
        self._show_output([e for e in events if isinstance(e, Output)])
        received: tuple[Variable | NamedSystem, ...] = ()
        for event in events:
            if isinstance(event, Finished):
                self._show_finished(event)
                received += event.variables
            elif isinstance(event, Ended):
                if event.failure is not None:
                    self._show_failure(event.failure)
                self._forget()
        self._show_state()
        if received:  # 最後才送出：對方可能開啟對話框，期間會再次進入這裡
            self.fetched.emit(received)

    def _show_output(self, outputs: list[Output]) -> None:
        skipped = sum(len(e.text) for e in outputs) - _MAX_SHOWN
        if skipped > 0:
            self.output.add_line(f"……（輸出太多，省略 {skipped} 字）……", "gray")
        for output in outputs:
            text = output.text
            if skipped > 0:
                text, skipped = text[skipped:], skipped - len(text)
            if text:
                self.output.add(text, "red" if output.error else None)

    def _show_finished(self, event: Finished) -> None:
        if event.interrupted:
            self.output.add_line("已中斷，變數仍保留", "gray")
        elif event.failure is not None:
            self._show_failure(event.failure)
        self._show_names(event.names)

    def _show_failure(self, failure: Failure) -> None:
        if failure.traceback:
            self.output.add_line(failure.traceback.rstrip("\n"), "gray")
        line = "" if failure.line is None else f"第 {failure.line} 行："
        self.output.add_line(f"{line}{failure.reason}\n修正方式：{failure.fix}", "red")

    def _show_names(self, names: tuple[NamedValue, ...]) -> None:
        chosen = {item.data(_NAME) for item in self.names.selectedItems()}
        self.names.clear()
        for value in names:
            item = QListWidgetItem(visible(f"{value.name}（{value.kind}）"))
            item.setData(_NAME, value.name)
            self.names.addItem(item)
            item.setSelected(value.name in chosen)

    def _show_state(self) -> None:
        busy = self.busy
        now = time.monotonic()
        if self._console is None:
            text = "尚未啟動"
        elif not busy:
            text = "可以輸入"
        elif self._interrupted is None:
            text = f"執行中（{now - self._started:.0f} 秒）"
        elif now - self._interrupted < _SLOW_SECONDS:
            text = "正在中斷……"
        else:
            text = "程式還沒有停止；可以繼續等待，或按「重新啟動」強制結束"
        self.state.setText(text)
        self.interrupt_button.setEnabled(busy)
        self.restart_button.setEnabled(self._console is not None)
        self.run_button.setEnabled(self._script is not None and not busy)
        self.send_button.setEnabled(self._has_selection and not busy)
        self.fetch_button.setEnabled(bool(self.names.selectedItems()) and not busy)
