"""主控台的輸入與輸出欄位。"""

from __future__ import annotations

import codeop

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase, QKeyEvent, QKeySequence, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit

from labcontrol.core.errors import visible
from labcontrol.gui.display_base import themed_color

_INDENT = "    "
_HISTORY = 200
_MAX_LINES = 5000  # 保留的輸出行數
_MAX_WIDTH = 5000  # 一行的字數；更長的行會使畫面停頓，因此換行


def fixed_font():
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)


def is_complete(code: str) -> bool:
    """按 Enter 時是否可以執行；只編譯，不執行。縮排的區塊要多一個空行才算結束。

    語法有錯時回傳 True，交給主控台說明原因。
    """
    last = code.rpartition("\n")[2]
    if last.strip() and last[0].isspace():
        return False
    try:
        return codeop.compile_command(code, symbol="exec") is not None
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError):
        return True


class ConsoleInput(QPlainTextEdit):
    """輸入的程式。貼上多行內容不會自動執行。"""

    submitted = Signal(str)
    interrupted = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setFont(fixed_font())
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.history: list[str] = []
        self._position = 0  # 目前顯示的歷史；等於長度時是正在輸入的內容
        self._draft = ""

    def remember(self, code: str) -> None:
        if not self.history or self.history[-1] != code:
            self.history = [*self.history, code][-_HISTORY:]
        self._position = len(self.history)
        self._draft = ""

    def submit(self) -> None:
        """不論游標在哪裡都執行全部的內容。"""
        code = self.toPlainText()
        if code.strip():
            self.submitted.emit(code)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, modifiers = event.key(), event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        plain = modifiers == Qt.KeyboardModifier.NoModifier
        cursor = self.textCursor()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if modifiers == Qt.KeyboardModifier.ControlModifier:
                self.submit()
            elif plain and self._ready():
                self.submit()
            else:
                self._new_line()
        elif key == Qt.Key.Key_Tab and plain:
            cursor.insertText(" " * (len(_INDENT) - len(self._before(cursor)) % len(_INDENT)))
        elif key == Qt.Key.Key_Up and plain and cursor.blockNumber() == 0:
            self._recall(-1)
        elif key == Qt.Key.Key_Down and plain and self._on_last_line():
            self._recall(1)
        elif event.matches(QKeySequence.StandardKey.Copy) and not cursor.hasSelection():
            self.interrupted.emit()  # 和終端機相同；有選取文字時才是複製
        else:
            super().keyPressEvent(event)

    def _on_last_line(self) -> bool:
        return self.textCursor().blockNumber() == self.blockCount() - 1

    def _ready(self) -> bool:
        return self._on_last_line() and is_complete(self.toPlainText())

    @staticmethod
    def _before(cursor: QTextCursor) -> str:
        """這一行在游標或選取範圍之前的文字。"""
        before = QTextCursor(cursor)
        before.setPosition(cursor.selectionStart())
        before.movePosition(
            QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor
        )
        return before.selectedText()

    def _new_line(self) -> None:
        """換行並沿用縮排；冒號之後多縮排一層。"""
        cursor = self.textCursor()
        line = self._before(cursor)
        indent = line[: len(line) - len(line.lstrip())]
        if line.rstrip().endswith(":"):
            indent += _INDENT
        cursor.insertText("\n" + indent)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def _recall(self, step: int) -> None:
        target = self._position + step
        if not 0 <= target <= len(self.history):
            return
        if self._position == len(self.history):
            self._draft = self.toPlainText()
        self._position = target
        text = self._draft if target == len(self.history) else self.history[target]
        cursor = self.textCursor()  # 以編輯的方式取代，才可以用 Ctrl+Z 復原
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)
        if step < 0:  # 停在第一行，連續按才能繼續往前
            cursor.movePosition(QTextCursor.MoveOperation.Start)
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock)
        self.setTextCursor(cursor)


class ConsoleOutput(QPlainTextEdit):
    """只能檢視的輸出，超過行數上限時移除最舊的內容。"""

    def __init__(self) -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setFont(fixed_font())
        self.setMaximumBlockCount(_MAX_LINES)

    def add(self, text: str, color: str | None = None) -> None:
        """接在最後。使用者往上捲動檢視時，畫面不會跳到最後。"""
        form = QTextCharFormat()
        if color is not None:
            form.setForeground(themed_color(color, self.palette()))
        bar = self.verticalScrollBar()
        follow = bar.value() >= bar.maximum()
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(_folded(visible(text), cursor.positionInBlock()), form)
        if follow:
            bar.setValue(bar.maximum())

    def add_line(self, text: str, color: str | None = None) -> None:
        """自成一行；前面的輸出沒有換行時先換行。"""
        started = self.document().lastBlock().length() > 1
        self.add(("\n" if started else "") + text + "\n", color)


def _folded(text: str, column: int) -> str:
    """把太長的行分成多行；``column`` 是最後一行已有的字數。"""
    lines = []
    for line in text.split("\n"):
        first = max(0, _MAX_WIDTH - column)
        column = 0
        if len(line) > first:
            rest = range(first, len(line), _MAX_WIDTH)
            line = "\n".join([line[:first], *(line[i : i + _MAX_WIDTH] for i in rest)])
        lines.append(line)
    return "\n".join(lines)
