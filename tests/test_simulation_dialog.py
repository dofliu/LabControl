"""模擬設定的對話框：在主視窗修改後執行、存檔與復原。"""

import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from test_main_window import custom, ramp, save, unlimited, wait_for

from labcontrol.apps.checking import check_settings, prepare
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model
from labcontrol.engine.execution import RunState
from labcontrol.engine.solvers import FIXED_STEP_SOLVERS, SOLVER_LABELS, VARIABLE_STEP_SOLVERS
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.simulation_dialog import SimulationDialog

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
SAVED = {"solver": "rk4", "step": "0.01", "stop_time": "1", "rtol": "1e-06", "atol": "1e-09"}


@pytest.fixture
def window(qtbot, tmp_path):
    window = MainWindow(tmp_path / "recovery")
    qtbot.addWidget(window)
    window.show()
    return window


@pytest.fixture
def dialogs(monkeypatch):
    """依序處理開啟的對話框；結束時必須全部用完。"""
    actions = []
    monkeypatch.setattr(SimulationDialog, "exec", lambda dialog: actions.pop(0)(dialog))
    yield actions
    assert actions == []


def decay(model):
    """x' = −x，x(0) = 1。"""
    gain = model.add("labcontrol.math.gain", "增益", {"gain": -1.0})
    x = model.add("labcontrol.continuous.integrator", "積分", {"initial_value": 1.0})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((x, "y"), (gain, "u"))
    model.connect((gain, "y"), (x, "u"))
    model.connect((x, "y"), (scope, "u1"))


def sampled(model):
    ramp(model)
    delay = model.add("labcontrol.discrete.unit_delay", "延遲", {"period": 0.02})
    model.connect(("b1", "y"), (delay, "u"))


def enter(dialog, **values):
    """和使用者一樣選擇或輸入，因此會更新說明。"""
    for name, value in values.items():
        field = dialog.form.fields[name]
        if name == "solver":
            field.setCurrentIndex(field.findData(value))
            field.activated.emit(field.currentIndex())
        else:
            field.setText(value)
            field.textEdited.emit(value)


def change(**values):
    def action(dialog):
        enter(dialog, **values)
        dialog.apply_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.message.text()

    return action


def text_of(window):
    return dump_model(window._opened.model, window._opened.settings)


def step_through(window, method):
    """逐步復原或重做到底，列出每一步的文字。"""
    texts = []
    offset = -1 if method == "undo" else 1
    while window.diagram.canvas.can_go(offset):
        getattr(window.diagram.canvas, method)()
        texts.append(text_of(window))
    return texts


def test_every_solver_can_be_chosen():
    assert list(SOLVER_LABELS) == [*FIXED_STEP_SOLVERS, *VARIABLE_STEP_SOLVERS]
    assert all(label.startswith(f"{name}：") for name, label in SOLVER_LABELS.items())
    for name, label in SOLVER_LABELS.items():
        assert ("定步長" in label) == (name in FIXED_STEP_SOLVERS)
        assert ("變步長" in label) == (name in VARIABLE_STEP_SOLVERS)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_applying_without_changes_keeps_everything(window, dialogs, path):
    window.open_file(path)
    text, execution = text_of(window), window._execution
    dialogs.append(change())
    window.settings_action.trigger()
    assert text_of(window) == text
    assert window._execution is execution  # 沒有改變時不清除結果
    assert not window._model_modified and not window.diagram.undo_button.isEnabled()


def test_changed_settings_are_used_by_the_simulation(window, qtbot, dialogs, tmp_path):
    """每個求解器的結果和它的步進公式或解析解比對，才知道真的換了求解器與步長。"""
    path = save(tmp_path / "a.lcmodel", decay)
    window.open_file(path)
    unlimited(window)
    h, n = 0.25, 8
    rk4 = 1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24
    expected = {
        "euler": ((1 - h) ** np.arange(n + 1), 1e-14),
        "rk4": (rk4 ** np.arange(n + 1), 1e-14),
        **{name: (np.exp(-h * np.arange(n + 1)), 1e-8) for name in VARIABLE_STEP_SOLVERS},
    }
    for solver, (values, error) in expected.items():
        dialogs.append(change(solver=solver, step="1/4", stop_time="2", rtol="1e-10", atol="1e-12"))
        window.settings_action.trigger()
        assert f"求解器 {solver}，步長 1/4 秒，到 2 秒" in window.summary.text()
        assert window.time_label.text() == "時間 0.00 / 2 秒"
        window.run_action.trigger()
        wait_for(qtbot, window, RunState.FINISHED)
        (record,) = window._execution.simulation.result.records
        np.testing.assert_array_equal(record.time, h * np.arange(n + 1))
        np.testing.assert_allclose(record.values, values, rtol=0, atol=error)
    window.save_action.trigger()
    assert not window._model_modified
    assert load_model(path, load_library()).settings == SimulationSettings(
        "radau", "1/4", "2", 1e-10, 1e-12
    )


def test_tolerances_reach_the_solver(window, qtbot, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", decay))
    unlimited(window)
    errors = []
    for rtol, atol in (("1e-2", "1e-2"), ("1e-11", "1e-13")):
        dialogs.append(change(solver="rk45", step="2", stop_time="2", rtol=rtol, atol=atol))
        window.settings_action.trigger()
        window.run_action.trigger()
        wait_for(qtbot, window, RunState.FINISHED)
        (record,) = window._execution.simulation.result.records
        errors.append(abs(record.values[-1] - np.exp(-2)))
    assert errors[0] > 1e-5 and errors[1] < 1e-9


@pytest.mark.parametrize(
    ("values", "word"),
    [
        ({"step": "0"}, "步長必須大於 0"),
        ({"step": ""}, "步長「」"),
        ({"step": "-0.1"}, "步長「-0.1」"),
        ({"step": "快"}, "步長「快」"),
        ({"step": "0.3"}, "不是步長 0.3 秒的整數倍"),
        ({"stop_time": "1/0"}, "結束時間「1/0」"),
        ({"stop_time": "0.015"}, "不是步長 0.01 秒的整數倍"),
        ({"rtol": "0"}, "容許誤差 rtol"),
        ({"rtol": "1"}, "容許誤差不合規定"),
        ({"rtol": "1e-14"}, "容許誤差不合規定"),
        ({"rtol": "小"}, "「相對容許誤差」的值「小」不是數值"),
        ({"atol": "nan"}, "容許誤差 atol"),
        ({"atol": ""}, "「絕對容許誤差」的值「」不是數值"),
    ],
)
def test_wrong_values_are_explained_and_nothing_changes(window, dialogs, tmp_path, values, word):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    text, execution = text_of(window), window._execution

    def action(dialog):
        enter(dialog, **values)
        for _ in range(2):  # 輸入時就說明；按下套用後仍保持開啟
            assert word in dialog.message.text() and "修正方式" in dialog.message.text()
            assert "步，" not in dialog.message.text()
            dialog.apply_button.click()
            assert dialog.result() == dialog.DialogCode.Rejected
        enter(dialog, **{name: SAVED[name] for name in values})
        assert dialog.message.text() == "共 100 步"

    dialogs.append(action)
    window.settings_action.trigger()
    assert text_of(window) == text and window._execution is execution


def test_full_width_digits_and_spaces_are_accepted(window, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    dialogs.append(change(step=" ０．０２ ", stop_time="２", rtol="１e－５"))
    window.settings_action.trigger()
    assert window._opened.settings == SimulationSettings("rk4", "0.02", "2", 1e-5, 1e-9)


def test_explanation_follows_the_solver_and_the_number_of_steps(qtbot):
    dialog = SimulationDialog(SimulationSettings(), None, lambda _: None)
    qtbot.addWidget(dialog)
    assert dialog.about.text().startswith("定步長") and dialog.message.text() == "共 1,000 步"
    enter(dialog, solver="radau", step="1e-6")
    assert dialog.about.text().startswith("變步長")
    assert dialog.message.text() == "共 10,000,000 步"
    enter(dialog, step="1e-300", stop_time="1e300")
    assert "超過一兆步" in dialog.message.text()


def test_step_not_dividing_a_sample_time_is_a_warning(window, dialogs, tmp_path):
    """可能要接著修改取樣週期，因此可以套用；訊息指出不能執行的原因。"""
    window.open_file(save(tmp_path / "a.lcmodel", sampled))

    def action(dialog):
        enter(dialog, step="0.05")
        assert "可以套用" in dialog.message.text() and "模組「延遲」" in dialog.message.text()
        enter(dialog, step="0.005")
        assert dialog.message.text() == "共 200 步"
        change(step="0.05")(dialog)

    dialogs.append(action)
    window.settings_action.trigger()
    assert not window.run_action.isEnabled()
    assert "取樣週期 0.02 秒不是步長 0.05 秒的整數倍" in window.messages.toPlainText()
    window.diagram.canvas.undo()
    assert window.run_action.isEnabled() and "步長 0.01 秒" in window.summary.text()


@pytest.mark.parametrize(
    ("wrong", "right"),
    [({"solver": "ode45"}, {"solver": "rk45"}), ({"rtol": 1e-20}, {"rtol": "1e-8"})],
)
def test_settings_of_a_file_that_cannot_run_are_corrected(window, dialogs, tmp_path, wrong, right):
    window.open_file(save(tmp_path / "a.lcmodel", ramp, **wrong))
    assert not window.run_action.isEnabled()

    def action(dialog):
        what = "還沒有選擇求解器" if "solver" in wrong else "容許誤差不合規定"
        assert what in dialog.message.text()
        dialog.apply_button.click()
        assert dialog.result() == dialog.DialogCode.Rejected
        change(**right)(dialog)

    dialogs.append(action)
    window.settings_action.trigger()
    assert window.run_action.isEnabled()


def test_a_model_with_errors_can_still_be_configured(window, dialogs):
    assert not window.settings_action.isEnabled()  # 還沒有模型
    window.new_action.trigger()
    window.diagram.canvas.add_block("labcontrol.math.gain")  # 輸入沒有連接
    dialogs.append(change(stop_time="3"))
    window.settings_action.trigger()
    assert window._opened.settings.stop_time == "3"


def test_custom_code_is_neither_run_nor_approved(window, dialogs, tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w')\n\ndef outputs(t, u, p):\n    return u[0]"

    def build(model):
        custom(code)(model)
        delay = model.add("labcontrol.discrete.unit_delay", "延遲", {"period": 0.02})
        model.connect(("b1", "y"), (delay, "u"))

    window.open_file(save(tmp_path / "a.lcmodel", build))

    def action(dialog):
        enter(dialog, step="0.05")
        assert "模組「延遲」" in dialog.message.text()  # 還沒同意時仍能檢查取樣時間
        change(step="0.02")(dialog)

    dialogs.append(action)
    window.settings_action.trigger()
    assert not marker.exists() and window._opened.model.pending_code


def test_settings_cannot_change_while_running(window, qtbot, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    dialogs.append(change(stop_time="100"))
    window.settings_action.trigger()
    window.run_action.trigger()
    window.pause_action.trigger()
    assert not window.settings_action.isEnabled()
    window.diagram.edit_simulation()  # 沒有開啟對話框
    canvas = window.diagram.canvas
    assert not window.diagram.undo_button.isEnabled()
    canvas.undo()
    assert window._opened.settings.stop_time == "100"
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)
    assert window.settings_action.isEnabled()
    canvas.undo()
    assert window._opened.settings.stop_time == "1"
    assert window.time_label.text().endswith("/ 1 秒")


def test_adjusted_parameters_are_kept(window, qtbot, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window._execution.tune("b1", {"value": 5.0})
    window.panel._show_adjusted()
    dialogs.append(change(stop_time="2"))
    window.settings_action.trigger()
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    (record,) = window._execution.simulation.result.records
    assert record.values[-1] == pytest.approx(10)  # 5 × 2 s，不是模型的 2 × 2 s


def test_settings_and_edits_are_undone_in_order(window, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    rng, canvas = random.Random(3), window.diagram.canvas
    texts = [text_of(window)]
    for n in range(30):
        kind = rng.choice(["settings", "add", "move", "rename"])
        if kind == "settings":
            field = rng.choice(["solver", "step", "stop_time", "rtol", "atol"])
            value = {
                "solver": rng.choice(list(SOLVER_LABELS)),
                "step": rng.choice(["0.01", "0.02", "1/4"]),
                "stop_time": str(rng.randint(1, 9)),
            }.get(field, f"{rng.randint(1, 9)}e-7")
            dialogs.append(change(**{field: value}))
            window.settings_action.trigger()
        elif kind == "add":
            canvas.add_block("labcontrol.sources.clock")
        elif kind == "move":
            canvas.diagram.select_all()
            canvas.diagram.nudge(rng.choice([-1, 1]), 0)
        else:
            canvas.diagram.configure("b1", f"名稱 {n}", window._opened.model.node("b1").params)
        if text_of(window) != texts[-1]:
            texts.append(text_of(window))
        assert window._model_modified == (texts[-1] != texts[0])
    assert step_through(window, "undo") == texts[-2::-1]
    assert not window._model_modified
    assert step_through(window, "redo") == texts[1:]


def test_undo_button_names_the_step_and_reopening_starts_again(window, dialogs, tmp_path):
    path = save(tmp_path / "a.lcmodel", ramp)
    window.open_file(path)
    dialogs.append(change(solver="euler"))
    window.settings_action.trigger()
    assert "修改模擬設定" in window.diagram.undo_button.toolTip()
    assert window._model_modified
    window.open_file(path)
    assert window._opened.settings.solver == "rk4"
    dialogs.append(change(step="0.02"))  # 由重新開啟的設定開始，不是先前的
    window.settings_action.trigger()
    assert window._opened.settings == SimulationSettings("rk4", "0.02", "1")


def test_unsaved_settings_are_recovered(window, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    dialogs.append(change(solver="dop853", stop_time="7"))
    window.settings_action.trigger()
    assert window._recovery_timer.isActive() and window._write_recovery()
    (file,) = (tmp_path / "recovery").glob("*.lcrecovery")
    assert "dop853" in file.read_text("utf-8")


def test_shortcut_and_enter_key(window, qtbot, dialogs, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp))
    window.activateWindow()

    def action(dialog):
        dialog.show()
        field = dialog.form.fields["stop_time"]
        field.selectAll()
        qtbot.keyClicks(field, "4")
        qtbot.keyClick(field, Qt.Key.Key_Return)
        assert not dialog.isVisible()

    dialogs.append(action)
    qtbot.keyClick(window, Qt.Key.Key_E, Qt.KeyboardModifier.ControlModifier)
    assert window._opened.settings.stop_time == "4"


def test_check_agrees_with_the_engine():
    """對話框的檢查和建立模擬時的檢查一致。"""
    model, rng = Model(load_library()), random.Random(7)
    ramp(model)
    outcomes = set()
    for _ in range(300):
        settings = SimulationSettings(
            rng.choice([*SOLVER_LABELS, "無"]),
            rng.choice(["0.1", "1/3", "0.25", "2"]),
            rng.choice(["1", "2", "0", "0.5"]),
            rng.choice([1e-14, 1e-13, 1e-3, 0.999, 1.0]),
            rng.choice([1e-300, 1e-9, 5.0]),
        )
        results = []
        for check in (check_settings, lambda s: prepare(model, s).steps_until(s.stop_time)):
            try:
                results.append(check(settings))
            except LabControlError as error:
                results.append(str(error))
        assert results[0] == results[1]
        outcomes.add(type(results[0]))
    assert outcomes == {int, str}
