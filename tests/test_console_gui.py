"""主控台的介面：輸入、歷史、腳本、中斷與重新啟動，以及和工作區交換變數。"""

import sys
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QMimeData, Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from test_main_window import errors  # noqa: F401

from labcontrol.analysis.console import Console, Ended, Finished
from labcontrol.analysis.workspace import Variable
from labcontrol.gui import console_panel, console_text
from labcontrol.gui.console_panel import ConsolePanel
from labcontrol.gui.console_text import ConsoleInput, ConsoleOutput, is_complete
from labcontrol.gui.file_prompts import FilePrompts
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.workspace_window import WorkspaceWindow

Button = QMessageBox.StandardButton
Key = Qt.Key
LIMIT = 30_000
LOOP = "while True: pass"
# 不理會中斷，只能強制結束。
STUBBORN = """import signal
signal.signal(signal.SIGINT, signal.SIG_IGN)
print('開始')
while True: pass"""


@pytest.fixture
def pressed():
    return []


@pytest.fixture
def window(qtbot, errors, pressed):  # noqa: F811
    made = WorkspaceWindow(lambda: None, lambda: pressed.append(True))
    made.shown = errors
    qtbot.addWidget(made)
    made.show()
    made.console_action.setChecked(True)
    yield made
    made.shut_down()


@pytest.fixture
def panel(window):
    return window.console


@pytest.fixture
def asked(monkeypatch):
    """記下問題並依序回答，沒有準備時回答取消。"""
    asked = []
    asked_replies = []

    def reply(self, title, text, labels):
        asked.append((title, text))
        return asked_replies.pop(0) if asked_replies else Button.Cancel

    monkeypatch.setattr(FilePrompts, "_ask", reply)
    return asked, asked_replies


def idle(qtbot, panel):
    """等待工作結束並且已經顯示。"""
    qtbot.waitUntil(
        lambda: not panel.busy and not (panel._console and panel._console._events), timeout=LIMIT
    )


def text(panel):
    return panel.output.toPlainText()


def run(qtbot, panel, code):
    """執行並回傳新增的輸出，不含輸入的內容。"""
    assert panel.run_code(code)
    before = len(text(panel))
    idle(qtbot, panel)
    return text(panel)[before:]


def names(panel):
    return [panel.names.item(i).data(console_panel._NAME) for i in range(panel.names.count())]


def pick(panel, *wanted):
    for i, name in enumerate(names(panel)):
        panel.names.item(i).setSelected(name in wanted)


# --- 完整的流程 ---


def test_measurement_goes_to_the_console_and_back(qtbot, window, panel):
    """送入、以鍵盤輸入計算，再取回：數值和手算相同，單位保留。"""
    t = np.linspace(0, 1, 11)
    window.add_variables((Variable("電流", 2 * t, "A", t), Variable("其他", 1)))
    window.select({"電流"})
    panel.send_button.click()
    idle(qtbot, panel)
    assert names(panel) == ["電流"]  # 只送入選取的變數
    panel.input.insertPlainText("功率 = Variable('功率', 電流.values**2 * 5, 'W', 電流.time)")
    qtbot.keyClick(panel.input, Key.Key_Return)
    idle(qtbot, panel)
    assert panel.input.toPlainText() == ""
    assert names(panel) == ["電流", "功率"]
    assert "功率" not in window.workspace  # 沒有自動加入
    pick(panel, "功率")
    panel.fetch_button.click()
    qtbot.waitUntil(lambda: "功率" in window.workspace, timeout=LIMIT)
    power = window.workspace["功率"]
    assert power.unit == "W" and power.values == pytest.approx(20 * t**2)
    assert np.array_equal(power.time, t)
    assert [v.name for v in window.selected()] == ["功率"]
    window.undo_action.trigger()  # 和其他加入的方式相同，可以復原
    assert "功率" not in window.workspace


def test_repeated_name_asks_before_replacing(qtbot, window, panel, monkeypatch):
    window.add_variables((Variable("x", 1),))
    run(qtbot, panel, "x = 2")
    seen = []
    monkeypatch.setattr(
        WorkspaceWindow, "_ask_to_overwrite", lambda self, n: seen.append(n) or Button.Cancel
    )
    pick(panel, "x")
    assert panel.fetch()
    qtbot.waitUntil(lambda: bool(seen), timeout=LIMIT)
    assert seen == [["x"]] and window.workspace["x"].values == 1


def test_failed_fetch_explains_and_changes_nothing(qtbot, window, panel):
    run(qtbot, panel, "good = 1\nbad = [[1, 2], [3]]")
    pick(panel, "good", "bad")
    assert panel.fetch()
    idle(qtbot, panel)
    assert "變數「bad」" in text(panel) and "修正方式：" in text(panel)
    assert len(window.workspace) == 0


def test_nothing_is_started_until_needed(qtbot, window, panel):
    assert panel._console is None and panel.state.text() == "尚未啟動"
    assert not panel.interrupt_button.isEnabled() and not panel.restart_button.isEnabled()
    assert not panel.send_button.isEnabled() and not panel.fetch_button.isEnabled()
    assert not panel.send() and not panel.fetch() and not panel.run_script()
    assert panel._console is None


# --- 輸出 ---


def test_output_echo_and_errors(qtbot, panel):
    shown = run(qtbot, panel, "for i in range(2):\n    print(i)")
    assert ">>> for i in range(2):\n...     print(i)\n" in text(panel)
    assert shown == "0\n1\n"
    shown = run(qtbot, panel, "a = 1\na / 0")
    assert "ZeroDivisionError" in shown
    assert shown.endswith("第 2 行：除以零\n修正方式：檢查該行的除數\n")
    run(qtbot, panel, "print('沒有換行', end='')")
    run(qtbot, panel, "1 + 1")
    assert text(panel).endswith("沒有換行\n>>> 1 + 1\n2\n")


def test_control_characters_are_visible(qtbot, panel):
    shown = run(qtbot, panel, r"print('a\x1b[31m\u202eb')")
    assert shown == "a\\x1b[31m\\u202eb\n"


def test_variable_names_cannot_hide_text(qtbot, panel):
    run(qtbot, panel, r"globals()['a\u202eb'] = 1")
    assert panel.names.item(0).text() == "a\\u202eb（int）"


def test_too_much_output_keeps_the_newest(qtbot, panel):
    shown = run(qtbot, panel, "print('x' * 300_000 + 'end')")
    assert "省略" in shown and shown.endswith("xend\n")
    assert len(shown) < 3 * console_panel._MAX_SHOWN


def test_skipped_count_is_exact(panel):
    limit = console_panel._MAX_SHOWN
    output = console_panel.Output
    panel.output.clear()
    panel._show_output([output("a" * 7), output("b" * 5, True), output("c" * (limit - 2))])
    shown = text(panel).replace("\n", "")
    assert shown == "……（輸出太多，省略 10 字）……" + "bb" + "c" * (limit - 2)
    panel.output.clear()
    panel._show_output([output("a" * 7), output("c" * (limit - 7))])
    assert text(panel).replace("\n", "") == "a" * 7 + "c" * (limit - 7)


def test_one_skipped_character_is_reported(panel):
    panel._show_output([console_panel.Output("a" * (console_panel._MAX_SHOWN + 1))])
    assert "省略 1 字" in text(panel)


def test_long_lines_are_folded_across_calls(qtbot):
    view = ConsoleOutput()
    qtbot.addWidget(view)
    width = console_text._MAX_WIDTH
    for _ in range(5):
        view.add("x" * (width - 1))
    lines = view.toPlainText().split("\n")
    assert [len(line) for line in lines] == [width] * 4 + [width - 5]
    view.clear()
    view.add("y" * width + "\n" + "z" * (2 * width))
    assert [len(line) for line in view.toPlainText().split("\n")] == [width] * 3
    view.clear()
    view.add("a" * 10)
    view.add("b" * 5 + "\n" + "c" * width)  # 前面已有的字數只影響第一行
    assert [len(line) for line in view.toPlainText().split("\n")] == [15, width]


def test_old_lines_are_removed_and_reading_position_is_kept(qtbot):
    view = ConsoleOutput()
    qtbot.addWidget(view)
    view.show()
    for i in range(200):
        view.add_line(str(i))
    bar = view.verticalScrollBar()
    assert bar.value() == bar.maximum() > 0
    bar.setValue(10)
    view.add_line("新的")
    assert bar.value() == 10  # 往上檢視時不跳走
    view.add("\n" * (console_text._MAX_LINES + 5))
    assert view.blockCount() == console_text._MAX_LINES


# --- 中斷與重新啟動 ---


def test_window_works_during_an_endless_loop(qtbot, window, panel, pressed):
    """驗收：無窮迴圈執行時介面仍可操作，中斷後變數仍在。"""
    run(qtbot, panel, "kept = 42")
    window.add_variables((Variable("x", [1.0, 2.0]),))
    assert panel.run_code("while True: print('忙碌')")
    gaps, last = [], [time.perf_counter()]

    def tick():
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now

    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(tick)
    timer.start()
    qtbot.wait(1000)
    window.select({"x"})
    assert window.plot._items  # 工作區仍可使用
    panel.input.setFocus()
    qtbot.keyClick(panel.input, Key.Key_F12)
    assert pressed == [True]  # 輸入欄有焦點時，緊急停止的快速鍵仍有效
    assert not panel.run_code("1") and "執行中" in panel.state.text()
    timer.stop()
    assert max(gaps) < 0.5 and len(gaps) > 20
    panel.interrupt_button.click()
    assert panel.state.text() == "正在中斷……"
    idle(qtbot, panel)
    assert text(panel).endswith("已中斷，變數仍保留\n")
    panel.output.clear()  # 已達行數上限，新增的內容會移除舊的
    assert run(qtbot, panel, "kept") == "42\n"


def test_ctrl_c_interrupts_only_without_selection(qtbot, panel):
    assert panel.run_code(LOOP)
    panel.input.setPlainText("abc")
    panel.input.selectAll()
    qtbot.keyClick(panel.input, Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QApplication.clipboard().text() == "abc" and panel._interrupted is None
    panel.input.moveCursor(QTextCursor.MoveOperation.End)
    qtbot.keyClick(panel.input, Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    idle(qtbot, panel)
    assert "已中斷" in text(panel) and panel.input.toPlainText() == "abc"


@pytest.mark.skipif(sys.platform == "win32", reason="使用 POSIX 的訊號")
def test_stubborn_program_is_ended_by_restart(qtbot, window, panel, asked, monkeypatch):
    monkeypatch.setattr(console_panel, "_SLOW_SECONDS", 0.2)
    seen, replies = asked
    window.add_variables((Variable("x", 1),))
    assert panel.run_code(STUBBORN)
    qtbot.waitUntil(lambda: "開始\n" in text(panel), timeout=LIMIT)
    panel.interrupt()
    qtbot.waitUntil(lambda: "強制結束" in panel.state.text(), timeout=LIMIT)
    process = panel._console._process
    assert not panel.restart() and panel.busy  # 取消時繼續執行
    replies.append(Button.Yes)
    panel.restart_button.click()
    assert "強制結束" in seen[-1][1]
    assert process.wait(10) != 0
    assert panel._console is None and panel.state.text() == "尚未啟動"
    assert run(qtbot, panel, "'x' in globals()").endswith("False\n")
    assert window.workspace["x"].values == 1


def test_restart_asks_only_when_variables_would_be_lost(qtbot, panel, asked):
    seen, replies = asked
    run(qtbot, panel, "1")
    assert panel.restart() and not seen
    run(qtbot, panel, "a = 1")
    assert not panel.restart() and len(seen) == 1 and names(panel) == ["a"]
    replies.append(Button.Yes)
    assert panel.restart() and names(panel) == []


def test_unexpected_end_is_explained_and_recovers(qtbot, window, panel):
    window.add_variables((Variable("x", 1),))
    run(qtbot, panel, "a = 1")
    assert panel.run_code("import os; os._exit(3)")
    qtbot.waitUntil(lambda: panel._console is None, timeout=LIMIT)
    assert "結束代碼 3" in text(panel) and names(panel) == []
    assert window.workspace["x"].values == 1
    assert run(qtbot, panel, "1 + 1").endswith("2\n")


def test_console_that_cannot_start_is_explained(panel, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("沒有權限")

    monkeypatch.setattr("subprocess.Popen", fail)
    panel.input.setPlainText("1")
    panel.input.submit()
    assert "無法啟動主控台的程序：沒有權限" in text(panel)
    assert panel.input.toPlainText() == "1" and panel._console is None  # 輸入的內容不遺失


# --- 關閉 ---


def test_hiding_keeps_the_program_running(qtbot, window, panel):
    run(qtbot, panel, "a = 1")
    window.close()
    window.show()
    window.console_action.setChecked(False)
    assert not panel.isVisible()
    window.console_action.setChecked(True)
    assert run(qtbot, panel, "a") == "1\n"


def test_main_window_asks_before_ending_a_running_program(qtbot, errors, asked):  # noqa: F811
    seen, replies = asked
    main = MainWindow()
    main.shown = errors
    qtbot.addWidget(main)
    main.show()
    main.console_action.trigger()
    panel = main._workspace.console
    assert panel.isVisible() and main._workspace.isVisible()
    assert panel.run_code(LOOP)
    process = panel._console._process
    main._workspace.close()
    assert not main.close() and panel.busy
    assert main._workspace.isVisible()  # 讓使用者看到是哪個程式
    assert seen[-1][0] == "主控台仍在執行"
    replies.append(Button.Yes)
    assert main.close()
    assert process.wait(10) != 0


def test_main_window_ends_an_idle_console_without_asking(qtbot, errors, asked):  # noqa: F811
    main = MainWindow()
    main.shown = errors
    qtbot.addWidget(main)
    main.show_console()
    panel = main._workspace.console
    run(qtbot, panel, "a = 1")
    process = panel._console._process
    assert main.close() and not asked[0]
    assert process.wait(10) == 0  # 正常結束，不是強制


def test_history_and_selection_are_kept_between_runs(qtbot, panel):
    assert panel.input.hasFocus() or panel.window().focusWidget() is panel.input
    run(qtbot, panel, "a = 1; b = 2")
    pick(panel, "b")
    run(qtbot, panel, "c = 3")
    assert [item.data(console_panel._NAME) for item in panel.names.selectedItems()] == ["b"]
    qtbot.keyClick(panel.input, Key.Key_Up)
    assert panel.input.toPlainText() == "c = 3"
    panel.shut_down()
    assert not panel._timer.isActive() and names(panel) == []


@pytest.mark.skipif(sys.platform == "win32", reason="使用 POSIX 的訊號")
def test_repeated_interrupts_do_not_hide_the_advice(qtbot, panel, monkeypatch):
    monkeypatch.setattr(console_panel, "_SLOW_SECONDS", 0.5)
    assert panel.run_code(STUBBORN)
    qtbot.waitUntil(lambda: "開始\n" in text(panel), timeout=LIMIT)
    end = time.monotonic() + 0.8
    while time.monotonic() < end:
        panel.interrupt()
        qtbot.wait(50)
    assert "強制結束" in panel.state.text()


# --- 腳本 ---


def test_opening_a_script_does_not_run_it(qtbot, window, panel, tmp_path, monkeypatch):
    """驗收：開啟檔案不會自動執行程式碼。"""
    marker = tmp_path / "執行過.txt"
    script = tmp_path / "分析.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\n結果 = 6 * 7\nprint(結果)\n", "utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(script), ""))
    panel.open_button.click()
    assert panel.script_text.toPlainText() == script.read_text("utf-8")
    assert panel.tabs.currentIndex() == 1 and str(script) in panel.script_name.text()
    qtbot.wait(300)
    assert not marker.exists() and panel._console is None
    panel.run_button.click()
    idle(qtbot, panel)
    assert marker.exists() and text(panel).endswith("42\n") and names(panel) == ["結果"]
    assert panel.tabs.currentIndex() == 0


def test_changed_script_is_shown_and_run(qtbot, panel, tmp_path):
    script = tmp_path / "a.py"
    script.write_text("print('舊的')", "utf-8")
    assert panel.open_script(script)
    script.write_text("print('新的')\n1/0", "utf-8")
    assert panel.run_script()
    idle(qtbot, panel)
    assert panel.script_text.toPlainText() == "print('新的')\n1/0"
    assert "新的\n" in text(panel) and "舊的" not in text(panel)
    assert "第 2 行：除以零" in text(panel)
    script.unlink()
    assert not panel.run_script() and "無法讀取" in "".join(map(str, panel.window().shown))


def test_script_view_is_not_changed_while_running(qtbot, panel, tmp_path):
    script = tmp_path / "a.py"
    script.write_text("a = 1\nb = 2\nc = 3", "utf-8")
    assert panel.open_script(script)
    panel.script_text.moveCursor(QTextCursor.MoveOperation.End)
    assert panel.script_line.text() == "第 3 行，共 3 行"
    assert panel.run_script()
    idle(qtbot, panel)
    assert panel.script_line.text() == "第 3 行，共 3 行"  # 內容沒有改變時停在原處
    assert panel.run_code(LOOP)
    script.write_text("改過", "utf-8")
    assert not panel.run_script() and "改過" not in panel.script_text.toPlainText()


def test_script_encodings_and_bad_files(panel, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(FilePrompts, "_show_error", lambda self, title, e: shown.append(str(e)))
    big5 = tmp_path / "big5.py"
    big5.write_bytes("# -*- coding: big5 -*-\nx = '轉速'\n".encode("big5"))
    assert panel.open_script(big5) and "轉速" in panel.script_text.toPlainText()
    hidden = tmp_path / "hidden.py"
    hidden.write_text("x = 1 # \u202e", "utf-8")
    assert panel.open_script(hidden) and "\\u202e" in panel.script_text.toPlainText()
    before = panel.script_text.toPlainText()
    bad = tmp_path / "bad.py"
    bad.write_bytes("x = '轉速'".encode("big5"))
    unknown = tmp_path / "unknown.py"
    unknown.write_bytes(b"# coding: nothing\n")
    big = tmp_path / "big.py"
    big.write_bytes(b"#" * (console_panel._MAX_SCRIPT + 1))
    for path in (bad, unknown, big, tmp_path / "沒有.py", tmp_path):
        assert not panel.open_script(path)
    assert len(shown) == 5 and all("修正方式" in s for s in shown)
    assert panel.script_text.toPlainText() == before and panel._script == hidden


# --- 輸入 ---


@pytest.mark.parametrize(
    ("code", "complete"),
    [
        ("1 + 1", True),
        ("a = 1\nb = 2", True),
        ("for i in x: print(i)", True),
        ("for i in x:", False),
        ("for i in x:\n    print(i)", False),
        ("for i in x:\n    print(i)\n", True),
        ("if a:\n    b\nelse:", False),
        ("f(1,", False),
        ("s = '''a", False),
        ("@d", False),
        ("a = = 1", True),  # 由主控台說明語法錯誤
        ("a\x00", True),
        ("(" * 5000, True),
    ],
)
def test_enter_runs_only_complete_code(code, complete):
    if code.startswith("(("):
        is_complete(code)  # 只要求不丟出例外
    else:
        assert is_complete(code) is complete


@pytest.fixture
def field(qtbot):
    made = ConsoleInput()
    qtbot.addWidget(made)
    made.show()
    made.sent = []
    made.submitted.connect(made.sent.append)
    return made


def test_block_is_typed_with_automatic_indent(qtbot, field):
    for line in ("for i in range(3):", "if i:", "print(i)"):
        qtbot.keyClicks(field, line)
        qtbot.keyClick(field, Key.Key_Return)
    assert field.toPlainText() == "for i in range(3):\n    if i:\n        print(i)\n        "
    assert not field.sent
    qtbot.keyClick(field, Key.Key_Return)  # 只有縮排的一行視為空行，區塊結束
    assert len(field.sent) == 1


def test_enter_variants(qtbot, field):
    control, shift = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClicks(field, "a=1")
    qtbot.keyClick(field, Key.Key_Return, shift)
    assert field.toPlainText() == "a=1\n" and not field.sent
    qtbot.keyClicks(field, "b=2")
    field.moveCursor(QTextCursor.MoveOperation.Start)
    qtbot.keyClick(field, Key.Key_Return)  # 游標不在最後一行：插入一行
    assert field.toPlainText() == "\na=1\nb=2" and not field.sent
    qtbot.keyClick(field, Key.Key_Return, control)
    assert field.sent == ["\na=1\nb=2"]
    field.setPlainText("  \n ")
    qtbot.keyClick(field, Key.Key_Return, control)
    assert len(field.sent) == 1  # 沒有內容


def test_paste_does_not_run_and_is_plain_text(field):
    data = QMimeData()
    data.setText("a = 1\nprint(a)\n")
    data.setHtml("<b>a = 1</b>")
    field.insertFromMimeData(data)
    assert field.toPlainText() == "a = 1\nprint(a)\n" and not field.sent


def test_tab_moves_to_the_next_multiple_of_four(qtbot, field):
    qtbot.keyClicks(field, "ab")
    qtbot.keyClick(field, Key.Key_Tab)
    assert field.toPlainText() == "ab  "
    qtbot.keyClick(field, Key.Key_Tab)
    assert field.toPlainText() == "ab" + " " * 6


def test_history_returns_to_the_unfinished_text(qtbot, field):
    def up():
        qtbot.keyClick(field, Key.Key_Up)
        return field.toPlainText()

    def down():
        qtbot.keyClick(field, Key.Key_Down)
        return field.toPlainText()

    assert up() == ""
    for code in ("a", "b\nc", "b\nc", "d"):
        field.remember(code)
    assert field.history == ["a", "b\nc", "d"]  # 連續相同的只記一次
    field.setPlainText("未完成")
    assert [up(), up(), up(), up()] == ["d", "b\nc", "a", "a"]
    assert down() == "b\nc"
    assert field.textCursor().blockNumber() == 1  # 往後時停在最後，連續按可以繼續
    qtbot.keyClick(field, Key.Key_Up)  # 還在同一段程式中，只移動游標
    assert field.toPlainText() == "b\nc" and field.textCursor().blockNumber() == 0
    assert down() == "b\nc" and field.textCursor().blockNumber() == 1
    assert [down(), down(), down()] == ["d", "未完成", "未完成"]
    for i in range(console_text._HISTORY + 5):
        field.remember(str(i))
    assert len(field.history) == console_text._HISTORY and field.history[-1] == str(i)


def test_delete_key_in_the_console_keeps_workspace_variables(qtbot, window, panel):
    window.add_variables((Variable("x", 1),))
    window.select({"x"})
    for widget in (panel.output, panel.names, panel.input):
        widget.setFocus()
        qtbot.keyClick(widget, Key.Key_Delete)
        assert "x" in window.workspace
    window.table.setFocus()
    qtbot.keyClick(window.table, Key.Key_Delete)
    assert "x" not in window.workspace


# --- 大量的短輸出 ---


def test_many_short_prints_do_not_block_other_threads():
    """每次 print 都是一則訊息；連續處理時曾經讓其他執行緒停頓約 0.4 秒。"""
    console = Console()
    try:
        console.run("while True: print(1)")
        console.take(LIMIT / 1000)
        worst, end = [], time.monotonic() + 2
        while time.monotonic() < end:
            start = time.perf_counter()
            time.sleep(0.01)
            worst.append(time.perf_counter() - start - 0.01)
            console.take()
        # 以比例判斷，電腦偶爾忙碌時才不會誤判。
        assert sorted(worst)[int(len(worst) * 0.9)] < 0.02
        console.interrupt()
        end = time.monotonic() + LIMIT / 1000
        while time.monotonic() < end:
            if done := [e for e in console.take(1) if isinstance(e, (Finished, Ended))]:
                break
        assert isinstance(done[0], Finished) and done[0].interrupted
    finally:
        console.kill()
