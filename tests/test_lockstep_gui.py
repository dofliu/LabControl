"""由圖形介面使用控制器在環：經由虛擬序列埠和模擬的韌體執行。沒有使用任何實際的控制板。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("serial")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog
from test_controller_code import SCOPE, Harness
from test_device_gui import click, window  # noqa: F401
from test_lockstep import PythonPI, pi_loop
from test_main_window import WAIT, cell, errors, ramp, save, unlimited, wait_for  # noqa: F401
from test_serial import every_port_is_closed, plug  # noqa: F401

from labcontrol.apps.binding import ParamBinding, SignalBinding
from labcontrol.apps.controller_code import generate_controller
from labcontrol.core.model import PortRef
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.engine.breakpoints import Condition, Trigger
from labcontrol.engine.execution import RunState
from labcontrol.gui.board_dialog import BoardDialog
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.diagram_view import EXTERNAL
from labcontrol.gui.item_dialog import ItemDialog
from labcontrol.gui.main_window import SPEEDS
from labcontrol.io import serial_port
from labcontrol.io.device import Device
from labcontrol.io.protocol import ControllerInfo

GAIN = "labcontrol.math.gain"


@pytest.fixture(autouse=True)
def no_ports(monkeypatch):
    """測試電腦上實際的連接埠不可出現，更不可開啟。"""
    monkeypatch.setattr(serial_port, "comports", lambda: [])


@pytest.fixture
def loop(window, tmp_path):  # noqa: F811
    """手寫解可以驗證的 PI 迴路；示波器同時接到控制器與受控體的輸出。"""
    model, system = pi_loop()
    scope = model.add(SCOPE, "示波器", {"inputs": 2})
    output = model.node(system).block.output_ports[0].name
    body = next(n.id for n in model.nodes if n.name == "受控體")
    model.connect((system, output), (scope, "u1"))
    model.connect((body, "y"), (scope, "u2"))
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="2"))
    assert window.open_file(path)
    unlimited(window)
    window.pi = next(
        p for p, _, n in window._opened.model.walk() if n.type_id == "labcontrol.control.pid"
    )
    window.system = system
    return window


def program_id(window):  # noqa: F811
    return generate_controller(window._opened.model, window.system).id


def set_up(qtbot, window, act):  # noqa: F811
    """由選單開啟對話框，並對它執行 ``act``；最後一定關閉。"""

    def respond():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, BoardDialog)
            act(dialog)
            done.append(True)
        finally:
            if dialog.isVisible():
                dialog.reject()

    done = []
    QTimer.singleShot(0, respond)
    window.board_action.trigger()
    assert done


def connect(qtbot, window, port, realtime=False):  # noqa: F811
    def act(dialog):
        dialog.mode.setCurrentIndex(int(realtime))
        dialog.sources.address.setEditText(port)
        click(qtbot, dialog.connect_button)

    set_up(qtbot, window, act)
    bar = window.board_bar
    qtbot.waitUntil(lambda: bar.idle or bar.connected, timeout=WAIT)


def leave(qtbot, window):  # noqa: F811
    click(qtbot, window.board_bar.end_button)
    qtbot.waitUntil(lambda: window.board_bar.idle, timeout=WAIT)


def texts(window):  # noqa: F811
    window._show_messages()
    return "\n".join(
        n.text
        for n in (*window.board_bar.notices(), *window._device_problem, *window._unused_notices)
    )


def outcome(window):  # noqa: F811
    return "\n".join(n.text for n in window._outcome)


def exact(steps):
    """受控體 1/(s+1)、PI、週期 0.1 秒的精確離散解：每個取樣時刻的命令與輸出。"""
    y = integral = 0.0
    rows = []
    decay = math.exp(-0.1)
    for _ in range(steps):
        error = 1.0 - y
        command = PythonPI.KP * error + integral
        integral += 0.1 * PythonPI.KI * error
        rows.append((command, y))
        y = decay * y + (1 - decay) * command
    return np.array(rows)


# --- 完整流程 ---


@pytest.mark.parametrize("realtime", [False, True])
def test_whole_flow_matches_the_exact_solution(loop, qtbot, plug, realtime):  # noqa: F811
    controller = PythonPI(program_id(loop))
    board = plug(controller=controller)
    connect(qtbot, loop, board.port, realtime)
    bar = loop.board_bar
    assert bar.connected and bar.isVisible() and texts(loop) == ""
    assert ("即時" if realtime else "鎖步") in bar.mode.text()
    assert "尚未實機驗證" in bar.detail.text()
    # 還沒執行就列出訊號：控制器只剩傳回電腦的輸出。
    names = [loop.table.item(r, 0).text() for r in range(loop.table.rowCount())]
    assert sorted(names) == sorted(["目標", "控制器 › 模組5", "受控體"])

    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert outcome(loop) == "" and controller.computed == 21
    qtbot.waitUntil(lambda: "已計算 21 步，重送 0 次" in bar.detail.text(), timeout=WAIT)
    record = loop._execution.simulation.result.records[0]
    every = slice(None, None, 10)
    actual = np.column_stack([s.values for s in record.series])[every]
    np.testing.assert_allclose(actual, exact(21), rtol=0, atol=1e-6)
    assert float(cell(loop, "受控體")) == pytest.approx(exact(21)[-1, 1], abs=1e-5)
    # 控制器的輸出由取樣時刻計算，因此畫成階梯。
    assert loop.waveform._holds == [True, False]
    assert ("逾時" in loop.speed_label.text()) is realtime

    leave(qtbot, loop)
    assert not bar.isVisible() and loop.table.rowCount() > 3
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert controller.computed == 21  # 改由電腦計算


def test_a_second_run_starts_again_from_zero(loop, qtbot, plug):  # noqa: F811
    controller = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=controller).port)
    results = []
    for _ in range(2):
        loop.run_action.trigger()
        wait_for(qtbot, loop, RunState.FINISHED)
        results.append(loop._execution.simulation.result.records[0].series[0].values.copy())
    np.testing.assert_array_equal(*results)
    assert controller.computed == 42


def test_stepping_waits_for_the_board(loop, qtbot, plug):  # noqa: F811
    controller = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=controller).port)
    for _ in range(12):  # 時刻 0，之後 11 步，經過 0.1 秒的取樣時刻
        loop.step_action.trigger()
        assert loop._execution.wait(5)
        loop._refresh()
    assert controller.computed == 2
    assert not loop.board_bar.end_button.isEnabled() and not loop.board_action.isEnabled()
    loop.stop_action.trigger()
    wait_for(qtbot, loop, RunState.STOPPED)
    assert loop.board_bar.end_button.isEnabled()


# --- 不相符 ---


def test_another_program_is_explained_and_editing_is_checked_again(loop, qtbot, plug):  # noqa: F811
    original = program_id(loop)
    controller = PythonPI(original)
    connect(qtbot, loop, plug(controller=controller).port)
    diagram = loop.diagram.canvas.diagram
    outer, inner = loop.pi.split("/")
    diagram.open_level((outer,))
    params = dict(loop._opened.model.find(loop.pi).block.params)
    diagram.configure(inner, "模組5", params | {"kp": 2.5})
    changed = program_id(loop)
    assert changed != original
    text = texts(loop)
    assert f"識別碼 {original:08x}，模型是 {changed:08x}" in text and "燒錄" in text
    assert loop._device_problem[0].blocks == (loop.system,)
    assert not loop.run_action.isEnabled() and not loop.step_action.isEnabled()
    loop.run_model()  # 不可改用模擬值執行
    assert not loop._active and controller.computed == 0
    qtbot.waitUntil(lambda: "模型不能使用" in loop.board_bar.detail.text(), timeout=WAIT)
    loop.diagram.canvas.undo()
    assert texts(loop) == "" and loop.run_action.isEnabled()
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert controller.computed == 21


def test_board_without_a_program(loop, qtbot, plug):  # noqa: F811
    connect(qtbot, loop, plug().port)
    assert "控制板上沒有控制器程式" in texts(loop)
    assert not loop.run_action.isEnabled()
    leave(qtbot, loop)
    assert texts(loop) == "" and loop.run_action.isEnabled()


def test_deleting_and_restoring_the_subsystem(loop, qtbot, plug):  # noqa: F811
    controller = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=controller).port)
    canvas = loop.diagram.canvas
    canvas.diagram.blocks[loop.system].setSelected(True)
    canvas.diagram.delete_selection()
    assert not loop.run_action.isEnabled() and loop.board_bar.connected
    canvas.undo()
    assert texts(loop) == ""
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert controller.computed == 21


def test_grouping_keeps_the_choice(loop, qtbot, plug):  # noqa: F811
    """包進另一個子系統後路徑改變，仍是同一個控制器。"""
    controller = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=controller).port)
    loop._relocate({loop.system: f"b99/{loop.system}"})
    assert loop.board_bar.choice.path == f"b99/{loop.system}"
    loop._relocate({f"b99/{loop.system}": loop.system})
    assert loop.board_bar.choice.path == loop.system


def test_wrong_port(loop, qtbot):
    connect(qtbot, loop, "/dev/沒有這個連接埠")
    assert loop.board_bar.idle and "無法開啟連接埠" in texts(loop)
    assert loop.run_action.isEnabled()  # 沒有使用控制板，由電腦計算


# --- 中斷 ---


def test_unplugging_keeps_the_result_and_needs_a_new_connection(loop, qtbot, plug):  # noqa: F811
    loop.endless_box.setChecked(True)
    controller = PythonPI(program_id(loop))
    board = plug(controller=controller)
    connect(qtbot, loop, board.port)
    loop.run_action.trigger()
    qtbot.waitUntil(lambda: controller.computed > 20, timeout=WAIT)
    board.unplug()
    wait_for(qtbot, loop, RunState.FAILED)
    assert "控制板" in outcome(loop) or "連線" in outcome(loop) or "回應" in outcome(loop)
    # 第 21 次算完、回應還沒處理就拔除時，只有前 20 個取樣週期，每個 10 筆
    assert len(loop._execution.simulation.result.records[0].time) >= 200
    qtbot.waitUntil(lambda: loop.board_bar.link.lost, timeout=WAIT)
    assert "連線中斷" in texts(loop) and not loop.run_action.isEnabled()
    leave(qtbot, loop)
    again = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=again).port)
    loop.endless_box.setChecked(False)
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert again.computed == 21


def test_opening_another_model_and_closing_release_the_port(loop, qtbot, plug, tmp_path):  # noqa: F811
    connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port)
    assert loop.open_file(save(tmp_path / "b.lcmodel", ramp))
    qtbot.waitUntil(lambda: loop.board_bar.idle, timeout=WAIT)
    assert loop.board_bar.choice.path == ""
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    # 關閉視窗時也釋放，由 every_port_is_closed 檢查。
    assert loop.open_file(tmp_path / "a.lcmodel")
    connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port)
    loop.close()


def test_leaving_while_connecting(loop, qtbot, plug):  # noqa: F811
    board = plug(controller=PythonPI(program_id(loop)))
    board.boot = 0.3

    def act(dialog):
        dialog.sources.address.setEditText(board.port)
        click(qtbot, dialog.connect_button)

    set_up(qtbot, loop, act)
    assert loop.board_bar.link.connecting and not loop.run_action.isEnabled()
    assert "正在連接" in loop.board_bar.detail.text()
    leave(qtbot, loop)
    assert texts(loop) == "" and loop.run_action.isEnabled()


# --- 子系統內的功能 ---


def test_inside_the_subsystem(loop, qtbot, plug):  # noqa: F811
    """面板、探針與斷點：內層的參數不能調整並說明原因，傳回的輸出仍可使用。"""
    panel = loop.panel.panel
    slider = panel.add(
        "slider", {"minimum": 0.0, "maximum": 5.0}, ParamBinding(loop.pi, "kp")
    )
    shown = panel.add("number_display", None, SignalBinding(loop.pi, "y"))
    slider.item.changed.emit(3.0)
    assert loop._execution.params(loop.pi)["kp"] == 3.0
    diagram = loop.diagram.canvas.diagram
    entry = next(  # 控制器內層，直接由外側的訊號而來的埠
        p for p, _, n in loop._opened.model.walk()
        if p.startswith(loop.system + "/") and n.block.output_ports and p != loop.pi
    )
    connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port)
    # 調整沒有燒錄在控制板上：提醒，並保留到改回由電腦計算。
    assert "不使用操作面板的調整（3）" in texts(loop)
    assert "由控制板計算" in slider.note.full and not slider.linked
    assert shown.linked
    assert diagram._index(PortRef(entry, "y")) is not None  # 來自電腦的訊號

    seen = []
    loop.diagram.canvas.tell = seen.append
    loop._add_to_panel(loop.pi, None)
    assert seen == [EXTERNAL]

    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert outcome(loop) == ""
    assert shown.item.value == pytest.approx(exact(21)[-1, 0], abs=1e-5)
    leave(qtbot, loop)
    assert slider.linked and loop._execution.params(loop.pi)["kp"] == 3.0
    assert texts(loop) == ""


def test_hidden_signals_have_no_probe_or_breakpoint(window, qtbot, plug, tmp_path):  # noqa: F811
    """子系統內沒有傳回的訊號。"""
    harness = Harness()
    first = harness.add("labcontrol.discrete.unit_delay", {"period": 0.1}, harness.input())
    harness.output(harness.add(GAIN, {"gain": 2.0}, first))
    model, system = harness.build()
    scope = model.add(SCOPE)
    model.connect((system, model.node(system).block.output_ports[0].name), (scope, "u1"))
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="1"))
    assert window.open_file(path)
    hidden = PortRef(f"{system}/{first[0]}", "y")
    diagram = window.diagram.canvas.diagram
    diagram.open_level((system,))
    diagram.probes.add(hidden)
    diagram._show_probes()
    diagram.set_breakpoint(hidden, Condition(Trigger.ABOVE, 1.0))

    class Delay:
        info = ControllerInfo(1, 1, generate_controller(model, system).id)

        def reset(self):
            self.state = 0.0

        def step(self, inputs):
            result, self.state = 2 * self.state, inputs[0]
            return (result,)

    assert window._breakpoint_notices == ()
    window.system = system
    connect(qtbot, window, plug(controller=Delay()).port)
    assert texts(window) == ""
    (item,) = diagram._probe_items.values()
    assert EXTERNAL in item.toolTip()
    assert "由控制板計算" in window._breakpoint_notices[0].text
    leave(qtbot, window)
    assert EXTERNAL not in item.toolTip() and window._breakpoint_notices == ()


def test_only_available_targets_can_be_added(loop, qtbot, plug):  # noqa: F811
    """加入元件時只列出電腦有的參數與訊號；先前綁定的說明原因。"""
    walk = [(p, n) for p, _, n in loop._opened.model.walk() if p.startswith(loop.system + "/")]
    hidden = next(p for p, n in walk if "hold" in n.type_id)
    display = loop.panel.panel.add("number_display", None, SignalBinding(hidden, "y"))
    assert display.linked

    def listed(kind):
        dialog = ItemDialog(loop._execution, loop._opened.model, loop)
        dialog.type_box.setCurrentIndex(dialog.type_box.findData(kind))
        found = {p for p in dialog._targets() if p.startswith(loop.system + "/")}
        dialog.deleteLater()
        return found

    assert loop.pi in listed("slider") and hidden in listed("number_display")
    connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port)
    assert listed("slider") == set() and listed("number_display") == {loop.pi}
    assert not display.linked and "子系統內的輸出不能使用" in display.note.full


def test_device_that_cannot_run_controllers(loop, qtbot, plug, monkeypatch):  # noqa: F811
    monkeypatch.setattr(serial_port.SerialDevice, "_controller", Device._controller)
    connect(qtbot, loop, plug().port)
    assert loop.board_bar.idle and "不能執行控制器程式" in texts(loop)
    # 連接埠已經釋放，由 every_port_is_closed 檢查。


# --- 倍速與裝置 ---


def test_speed_can_change_while_in_lockstep(loop, qtbot, plug):  # noqa: F811
    loop.endless_box.setChecked(True)
    connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port)
    loop.run_action.trigger()
    loop.speed_box.setCurrentIndex(SPEEDS.index(0.5))
    assert loop._execution.status.speed == 0.5
    loop.stop_action.trigger()
    wait_for(qtbot, loop, RunState.STOPPED)


def test_speed_is_fixed_only_in_real_time(loop, qtbot, plug):  # noqa: F811
    unlimited_index = SPEEDS.index(None)
    for realtime in (False, True):
        connect(qtbot, loop, plug(controller=PythonPI(program_id(loop))).port, realtime)
        assert loop.speed_box.isEnabled() is not realtime
        assert loop.speed_box.currentData() == (1.0 if realtime else None)
        assert not loop.device_bar.link_button.isEnabled()  # 不可同時使用裝置
        leave(qtbot, loop)
        assert loop.speed_box.isEnabled() and loop.speed_box.currentIndex() == unlimited_index


# --- 對話框 ---


def test_dialog_lists_problems_and_saves_the_program(loop, qtbot, tmp_path, monkeypatch):  # noqa: F811
    target = tmp_path / "controller.cpp"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))

    def act(dialog):
        assert not dialog.connect_button.isEnabled()
        assert "沒有找到連接埠" in dialog.message.text() or "還沒有選擇" in dialog.message.text()
        assert f"{program_id(loop):08x}" in dialog.program.text()
        assert "取樣週期 0.1 秒" in dialog.program.text()
        assert not dialog.sources.read_button.isVisible()
        assert dialog.sources.kind.findText("模擬裝置") < 0
        click(qtbot, dialog.save_button)
        dialog.sources.address.setEditText("COM7")
        assert dialog.connect_button.isEnabled()
        dialog.mode.setCurrentIndex(1)
        assert dialog.connect_button.isEnabled()

    set_up(qtbot, loop, act)
    code = generate_controller(loop._opened.model, loop.system)
    assert target.read_text(encoding="utf-8") == code.source
    # 取消後，下次仍是相同的選擇。
    assert loop.board_bar.choice.address == "COM7" and loop.board_bar.choice.realtime
    assert loop.board_bar.idle


def test_dialog_checks_the_solver_and_missing_subsystems(loop, qtbot, tmp_path):  # noqa: F811
    from dataclasses import replace

    loop._opened = replace(loop._opened, settings=replace(loop._opened.settings, solver="rk45"))

    def variable(dialog):
        dialog.sources.address.setEditText("COM7")
        assert dialog.connect_button.isEnabled()  # 鎖步可以使用變步長
        dialog.mode.setCurrentIndex(1)
        assert not dialog.connect_button.isEnabled() and "變步長" in dialog.message.text()
        assert dialog.save_button.isEnabled()
        dialog.accept()  # 按 Enter 也不可略過
        assert dialog.isVisible() and dialog.link is None

    set_up(qtbot, loop, variable)
    assert loop.open_file(save(tmp_path / "b.lcmodel", ramp))

    def without(dialog):
        dialog.sources.address.setEditText("COM7")
        assert "模型中沒有子系統" in dialog.message.text()
        assert not dialog.connect_button.isEnabled() and not dialog.save_button.isEnabled()

    set_up(qtbot, loop, without)


def test_custom_code_still_needs_consent(loop, qtbot, plug, monkeypatch):  # noqa: F811
    """對話框與相符的檢查都不執行自訂程式碼，也不代替使用者同意。"""
    model = loop._opened.model
    block = model.add("labcontrol.custom.python_function", "自訂", {"code": "def outputs(t, u, p):\n    return 3 * u[0]"})
    source = next(n.id for n in model.nodes if n.name == "目標")
    model.connect((source, "y"), (block, model.node(block).block.input_ports[0].name))
    loop._model_edited()
    controller = PythonPI(program_id(loop))
    connect(qtbot, loop, plug(controller=controller).port)
    assert texts(loop) == "" and model.pending_code
    asked = []

    def answer(accepted):
        def respond(dialog):
            asked.append(accepted)
            return dialog.DialogCode.Accepted if accepted else dialog.DialogCode.Rejected

        monkeypatch.setattr(CodeDialog, "exec", respond)

    answer(False)
    loop.run_action.trigger()
    assert model.pending_code and not loop._active and controller.computed == 0
    answer(True)
    loop.run_action.trigger()
    wait_for(qtbot, loop, RunState.FINISHED)
    assert asked == [False, True] and controller.computed == 21
    assert float(cell(loop, "自訂")) == 3.0
