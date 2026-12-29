"""主視窗：開啟模型檔、執行控制、狀態與錯誤顯示。"""

import dataclasses
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import PortSpec
from labcontrol.engine.execution import RunState
from labcontrol.engine.simulation import SimulationError
from labcontrol.gui import main_window
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.main_window import SPEEDS, MainWindow, _decimals
from labcontrol.gui.signal_table import format_value

EXAMPLES = Path(__file__).parent.parent / "examples"
PYTHON = "labcontrol.custom.python_function"
WAIT = 20_000


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def errors(monkeypatch):
    """記下錯誤對話框的內容，不等待使用者。"""
    shown = []

    def record(box):
        assert box.textFormat() is Qt.TextFormat.PlainText
        shown.append(box.text())
        return 0

    monkeypatch.setattr(QMessageBox, "exec", record)
    return shown


def save(path, build, **settings):
    model = Model(load_library())
    build(model)
    settings = {"step": "0.01", "stop_time": "1"} | settings
    save_model(path, model, SimulationSettings(**settings))
    return path


def ramp(model):
    source = model.add("labcontrol.sources.constant", "常數", {"value": 2.0})
    integrator = model.add("labcontrol.continuous.integrator", "積分")
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (integrator, "u"))
    model.connect((integrator, "y"), (scope, "u1"))


def custom(code):
    def build(model):
        source = model.add("labcontrol.sources.clock", "時鐘")
        block = model.add(PYTHON, "自訂", {"code": code})
        scope = model.add("labcontrol.output.scope", "示波器")
        model.connect((source, "y"), (block, "u1"))
        model.connect((block, "y1"), (scope, "u1"))

    return build


def enabled(window):
    """目前可以使用的按鈕。"""
    names = ("open", "run", "pause", "step", "stop")
    return {name for name in names if getattr(window, f"{name}_action").isEnabled()}


def wait_for(qtbot, window, state):
    qtbot.waitUntil(lambda: window.state_label.text() == state.value, timeout=WAIT)


def unlimited(window):
    window.speed_box.setCurrentIndex(SPEEDS.index(None))


def cell(window, name, column=2):
    rows = [r for r in range(window.table.rowCount()) if window.table.item(r, 0).text() == name]
    return window.table.item(rows[0], column).text()


# --- 開啟 ---


def test_without_a_model_only_open_is_available(window):
    assert enabled(window) == {"open"}
    assert window.state_label.text() == "尚未開啟模型"
    assert window.pages.currentIndex() == 0


def test_endless_run_passes_the_stop_time_until_unchecked(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))  # 到 1 秒
    unlimited(window)
    window.endless_box.click()
    assert window.time_label.text() == "時間 0.00 秒，持續執行"
    window.run_action.trigger()
    qtbot.waitUntil(lambda: window._execution.status.time > 1.5, timeout=WAIT)
    assert enabled(window) == {"pause", "stop"}
    window.endless_box.click()  # 已超過結束時間，因此立即完成
    wait_for(qtbot, window, RunState.FINISHED)
    assert window._execution.status.time > 1.5
    assert window.time_label.text().endswith(" / 1 秒")
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert window._execution.status.time == 1.0


def test_endless_setting_applies_to_the_next_file(window, qtbot, tmp_path):
    window.endless_box.click()  # 還沒有開啟模型也可以選擇
    assert window.state_label.text() == "尚未開啟模型"
    path = save(tmp_path / "a.lcmodel", ramp)
    before = path.read_bytes()
    window.open_file(path)
    unlimited(window)
    window.run_action.trigger()
    qtbot.waitUntil(lambda: window._execution.status.time > 1.5, timeout=WAIT)
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)
    assert path.read_bytes() == before


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.lcmodel")), ids=lambda p: p.stem)
def test_examples_run_to_the_same_result_as_without_gui(window, qtbot, path):
    from labcontrol.apps.checking import prepare

    assert window.open_file(path)
    assert path.name in window.windowTitle()
    # 脈寬與三角函數的角度有單位，但訊號源與積分不能指定單位，因此只有這些範例有提示。
    hints = {"sg90_position": "1 個提示", "sg90_steps": "1 個提示", "inverted_pendulum": "2 個提示"}
    expected = hints.get(path.stem, "沒有發現問題")
    assert expected in window.messages.text
    assert enabled(window) == {"open", "run", "step"}
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)

    opened = load_model(path, load_library())
    with prepare(opened.model, opened.settings) as simulation:
        simulation.run(opened.settings.stop_time)
    for curve in window.waveform._curves:  # 停止更新前，最後一筆也要畫出來
        assert curve.getData()[0][-1] == pytest.approx(float(opened.settings.stop_time))
    shown = window._execution.simulation.result.records
    for mine, expected in zip(shown, simulation.result.records, strict=True):
        np.testing.assert_array_equal(mine.time, expected.time)
        for a, b in zip(mine.series, expected.series, strict=True):
            np.testing.assert_array_equal(a.values, b.values)


def test_file_dialog_opens_the_selected_file(window, tmp_path, monkeypatch):
    path = save(tmp_path / "a.lcmodel", ramp)
    folders = []

    def choose(parent, title, folder, filters):
        folders.append(folder)
        return str(path), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    window.open_action.trigger()
    assert window.windowTitle().startswith("a.lcmodel")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a: (folders.append(a[2]), ("", ""))[1]
    )
    window.open_action.trigger()  # 取消時保留目前的模型
    assert window.windowTitle().startswith("a.lcmodel")
    assert folders == ["", str(tmp_path)]


def test_failed_open_explains_and_keeps_the_current_model(window, tmp_path, errors):
    good = save(tmp_path / "good.lcmodel", ramp)
    assert window.open_file(good)
    bad = tmp_path / "bad.lcmodel"
    bad.write_text("{", encoding="utf-8")
    assert not window.open_file(bad)
    assert not window.open_file(tmp_path / "missing.lcmodel")
    assert "bad.lcmodel" in errors[0]
    assert "修正方式" in errors[1]
    assert window.windowTitle().startswith("good.lcmodel")
    assert enabled(window) == {"open", "run", "step"}


def test_model_with_errors_can_be_opened_but_not_run(window, tmp_path):
    path = save(tmp_path / "a.lcmodel", lambda m: m.add("labcontrol.math.gain", "<b>放大</b>"))
    assert window.open_file(path)
    assert enabled(window) == {"open"}
    assert "模組「<b>放大</b>」" in window.messages.text
    assert "[錯誤]" in window.messages.text
    assert window.state_label.text() == "模型有錯誤"
    window.run_model()
    assert window._execution is None


def test_opening_another_model_replaces_everything(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    window.open_file(save(tmp_path / "b.lcmodel", ramp, stop_time="2"))
    assert cell(window, "積分") == ""
    assert window.state_label.text() == RunState.IDLE.value
    assert window.time_label.text() == "時間 0.00 / 2 秒"
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert cell(window, "積分") == "4"


def test_opening_a_model_that_cannot_run_clears_the_waveform(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    assert window.waveform.legend.rowCount() == 1
    # 還沒同意自訂程式碼時不會建立模擬，不可留下前一個模型的曲線。
    code = "def outputs(t, u, p):\n    return u"
    window.open_file(save(tmp_path / "b.lcmodel", custom(code)))
    assert window.waveform.legend.rowCount() == 0


def test_upgraded_file_is_mentioned(window, tmp_path, monkeypatch):
    def load(path, registry):
        return dataclasses.replace(load_model(path, registry), upgraded_from=1)

    monkeypatch.setattr(main_window, "load_model", load)
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    assert "[提示] 檔案是第 1 版格式" in window.messages.text


# --- 執行控制 ---


def test_stepping_pausing_and_continuing(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert enabled(window) == {"run", "step", "stop"}
    assert window.run_action.text() == "繼續"
    assert window.time_label.text() == "時間 0.00 / 1 秒"
    assert (cell(window, "積分"), cell(window, "常數")) == ("0", "2")

    for _ in range(3):
        window.step_action.trigger()
        assert window.step_action.isEnabled()  # 計算中不閃爍
    qtbot.waitUntil(lambda: window.time_label.text() == "時間 0.03 / 1 秒", timeout=WAIT)
    assert float(cell(window, "積分")) == pytest.approx(0.06)

    window.run_action.trigger()
    assert enabled(window) == {"pause", "stop"}
    window.pause_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert enabled(window) == {"open", "run", "step"}
    assert window.run_action.text() == "執行"
    assert cell(window, "積分") == "2"  # ∫2 dt，0 到 1 秒
    assert not window._timer.isActive()


def test_stop_and_run_again(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp, stop_time="100000"))
    window.run_action.trigger()
    assert not window.open_file(tmp_path / "a.lcmodel")  # 執行中不能換模型
    qtbot.waitUntil(lambda: window._execution.status.time > 0, timeout=WAIT)
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)
    assert enabled(window) == {"open", "run", "step"}
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert window.time_label.text() == "時間 0.00 / 100000 秒"


def test_speed_is_applied_before_and_during_execution(window, qtbot, tmp_path):
    assert window.speed_box.currentData() == 1.0
    window.speed_box.setCurrentIndex(SPEEDS.index(2.0))
    window.open_file(save(tmp_path / "a.lcmodel", ramp, step="0.001", stop_time="100000"))
    assert window.time_label.text() == "時間 0.000 / 100000 秒"
    window.run_action.trigger()
    assert window._execution.status.speed == 2.0
    unlimited(window)
    assert window._execution.status.speed is None
    qtbot.waitUntil(lambda: window.speed_label.text().startswith("實際 "), timeout=WAIT)


def test_falling_behind_is_shown(window, qtbot, tmp_path):
    code = "import time\n\ndef outputs(t, u, p):\n    time.sleep(0.02)\n    return u[0]"
    path = save(tmp_path / "slow.lcmodel", custom(code), step="0.001", solver="euler")
    window.open_file(path)
    window._opened.model.approve_code(window._opened.model.pending_code)
    window.run_action.trigger()
    qtbot.waitUntil(lambda: "追不上" in window.speed_label.text(), timeout=WAIT)


# --- 錯誤 ---


def test_error_during_execution_is_shown_and_cleared_on_restart(window, qtbot, tmp_path):
    code = "def outputs(t, u, p):\n    return 1 / (0 if t > 0.015 else 1)"
    window.open_file(save(tmp_path / "a.lcmodel", custom(code), solver="euler"))
    window._opened.model.approve_code(window._opened.model.pending_code)
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FAILED)
    text = window.messages.text
    assert "模組「自訂」" in text
    assert "第 2 行" in text
    assert enabled(window) == {"open", "run", "step"}
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert "第 2 行" not in window.messages.text


def test_unexpected_error_is_not_hidden(window, qtbot, tmp_path, monkeypatch, capsys):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)

    def fail():
        raise RuntimeError("測試用的缺陷")

    monkeypatch.setattr(window._execution.simulation, "advance", fail)
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.FAILED)
    assert "RuntimeError：測試用的缺陷" in window.messages.text
    assert "Traceback" in capsys.readouterr().err


def test_problem_when_preparing_is_shown(window, tmp_path, errors, monkeypatch):
    def fail(model, settings):
        raise SimulationError("無法準備", fix="測試")

    monkeypatch.setattr(main_window, "prepare", fail)
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window.run_action.trigger()
    assert len(errors) == 2
    assert "無法準備" in errors[0]
    assert enabled(window) == {"open", "run", "step"}


def test_incomplete_recording_is_reported(window, qtbot, tmp_path):
    def build(model):
        ramp(model)
        scope = next(n.id for n in model.nodes if n.name == "示波器")
        model.set_params(scope, {"limit": 10})

    window.open_file(save(tmp_path / "a.lcmodel", build))
    unlimited(window)
    with pytest.warns():
        window.run_action.trigger()
        wait_for(qtbot, window, RunState.FINISHED)
    assert "[警告]" in window.messages.text


# --- 自訂程式碼 ---


def marking(path):
    return f"open({str(path)!r}, 'a').write('x')\n\ndef outputs(t, u, p):\n    return 2 * u[0]"


def test_custom_code_never_runs_without_consent(window, qtbot, tmp_path, monkeypatch):
    marker = tmp_path / "ran"
    window.open_file(save(tmp_path / "a.lcmodel", custom(marking(marker))))
    assert "同意後才會執行" in window.messages.text
    shown = []

    def answer(result):
        def reply(dialog):
            shown.append(dialog.code.toPlainText())
            return result

        monkeypatch.setattr(CodeDialog, "exec", reply)

    answer(CodeDialog.DialogCode.Rejected)
    for action in (window.run_action, window.step_action):
        action.trigger()
    assert window._execution is None
    assert not marker.exists()
    assert len(shown) == 2
    assert "return 2 * u[0]" in shown[0]

    answer(CodeDialog.DialogCode.Accepted)
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert marker.exists()
    assert cell(window, "自訂") == "2"
    window.run_action.trigger()  # 同一次開啟只需同意一次
    wait_for(qtbot, window, RunState.FINISHED)
    assert len(shown) == 3
    window.open_file(tmp_path / "a.lcmodel")  # 重新開啟須再次同意
    answer(CodeDialog.DialogCode.Rejected)
    window.run_action.trigger()
    assert len(shown) == 4


def test_code_dialog_defaults_to_cancel(qtbot):
    model = Model(load_library())
    custom("def outputs(t, u, p):\n    return u[0]  # <b>文字</b>")(model)
    dialog = CodeDialog(model)
    qtbot.addWidget(dialog)
    dialog.show()
    assert "    2 |     return u[0]  # <b>文字</b>" in dialog.code.toPlainText()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)
    assert dialog.result() == CodeDialog.DialogCode.Rejected
    dialog.show()
    dialog.code.setFocus()  # 閱讀程式碼時按 Enter 也不是同意
    dialog.setResult(-1)
    qtbot.keyClick(dialog.code, Qt.Key.Key_Return)
    assert dialog.result() == CodeDialog.DialogCode.Rejected
    dialog.show()
    qtbot.mouseClick(dialog.accept_button, Qt.MouseButton.LeftButton)
    assert dialog.result() == CodeDialog.DialogCode.Accepted


def test_stuck_code_does_not_block_the_window(window, qtbot, tmp_path):
    # 等待檔案出現，代表算不完的一步；測試結束前放行，不留下執行緒。
    release, entered = tmp_path / "release", tmp_path / "entered"
    code = (
        "import os, time\n\ndef outputs(t, u, p):\n"
        f"    if t > 0:\n        open({str(entered)!r}, 'w').close()\n"
        f"    while t > 0 and not os.path.exists({str(release)!r}):\n        time.sleep(0.005)\n"
        "    return u[0]"
    )
    window.open_file(save(tmp_path / "a.lcmodel", custom(code)))
    window._opened.model.approve_code(window._opened.model.pending_code)
    unlimited(window)
    window.run_action.trigger()
    qtbot.waitUntil(entered.exists, timeout=WAIT)
    begin = time.perf_counter()
    window.stop_action.trigger()
    assert time.perf_counter() - begin < 1
    qtbot.wait(150)
    try:
        assert window.state_label.text() == "正在停止"
        assert enabled(window) == set()
    finally:
        release.touch()
    wait_for(qtbot, window, RunState.STOPPED)


def test_closing_the_window_ends_the_simulation(qtbot, tmp_path):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.open_file(save(tmp_path / "a.lcmodel", ramp, stop_time="100000"))
    window.run_action.trigger()
    execution = window._execution
    window.close()
    assert execution.status.state is RunState.STOPPED
    assert not any(t is execution._thread for t in threading.enumerate())


def test_window_stays_responsive_at_unlimited_speed(window, qtbot, tmp_path):
    # 界限很寬，只用來發現介面被計算卡住；實際的量測結果見 docs/TESTING.md。
    window.open_file(save(tmp_path / "a.lcmodel", ramp, step="0.0001", stop_time="100000"))
    unlimited(window)
    window.run_action.trigger()
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    timer.start(20)
    qtbot.waitUntil(lambda: len(ticks) >= 25, timeout=WAIT)
    timer.stop()
    assert window._execution.status.state is RunState.RUNNING
    assert np.median(np.diff(ticks)) < 0.2


# --- 顯示 ---


def test_values_are_formatted_by_kind():
    number = PortSpec("y", "輸出")
    assert format_value(np.float64(1234.56789), number) == "1234.57"
    assert format_value(np.array([1.0, 2.5]), number) == "[1, 2.5]"
    assert format_value(np.array([[1.0, 2.0], [3.0, np.nan]]), number) == "[1, 2; 3, nan]"
    assert format_value(np.arange(12.0), number) == "[0, 1, 2, 3, 4, 5, 6, 7, 8, …]"
    boolean = PortSpec("y", "輸出", kind=SignalKind.BOOLEAN)
    assert format_value(np.bool_(True), boolean) == "真"
    assert format_value(np.array([True, False]), boolean) == "[真, 假]"
    enum = PortSpec(
        "y", "輸出", kind=SignalKind.ENUM, enum=EnumSpec("模式", {0: "手動", 1: "自動"})
    )
    assert format_value(np.int64(1), enum) == "自動"


def test_values_stay_readable_in_a_small_window(window):
    window.open_file(EXAMPLES / "dc_motor_speed.lcmodel")
    window.resize(700, 500)
    assert window.table.columnWidth(2) >= 80


def test_table_updates_rows_after_scrolling(window, qtbot, tmp_path):
    def build(model):
        for i in range(80):
            model.add("labcontrol.sources.constant", f"常數{i}", {"value": float(i)})

    window.open_file(save(tmp_path / "a.lcmodel", build))
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert cell(window, "常數0") == "0"
    window.table.scrollToBottom()
    qtbot.waitUntil(lambda: cell(window, "常數79") == "79", timeout=WAIT)


def test_old_values_are_cleared_when_there_are_none(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert cell(window, "常數") == "2"
    window.table.show_values(())
    assert cell(window, "常數") == ""


@pytest.mark.parametrize(
    ("step", "digits"), [("0.01", 2), ("1", 2), ("0.0001", 4), ("0.125", 3), ("1/3", 9)]
)
def test_time_shows_enough_digits(step, digits):
    assert _decimals(step) == digits
