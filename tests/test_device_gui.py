"""裝置介面：以滑鼠完成設定、連線、執行、啟用與緊急停止。只使用模擬裝置。"""

import dataclasses
import math
import random

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtWidgets import QApplication, QComboBox
from test_main_window import WAIT, errors, ramp, save, wait_for  # noqa: F401
from test_safety import Gate

from labcontrol.apps.hardware import needs
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import RunState
from labcontrol.gui import device_dialog
from labcontrol.gui.device_dialog import DeviceDialog, Selection, Setup
from labcontrol.gui.main_window import SPEEDS, MainWindow
from labcontrol.io.device import DeviceState, Watchdog
from labcontrol.io.safety import OutputLimit, OutputState, UnsafeStateError
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

LEFT = Qt.MouseButton.LeftButton
READING = {"AI0": {"reading": "1.5"}}
LIMITS = READING | {"AO0": {"safe": "0.5", "rate": "不限制"}}


def loop(model):
    """比例控制：命令 = 4 ×（2 − 讀值）。"""
    target = model.add("labcontrol.sources.constant", "目標", {"value": 2.0})
    error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    gain = model.add("labcontrol.math.gain", "比例", {"gain": 4.0})
    write = model.add("labcontrol.hardware.analog_output", "致動", {"period": 0.02})
    read = model.add("labcontrol.hardware.analog_input", "量測", {"period": 0.02})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    for source, port in [
        (target, (error, "u1")),
        (read, (error, "u2")),
        (error, (gain, "u")),
        (gain, (write, "u")),
        (read, (scope, "u1")),
        (write, (scope, "u2")),
    ]:
        model.connect((source, "y"), port)


def reader(model):
    read = model.add("labcontrol.hardware.analog_input", "量測")
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((read, "y"), (scope, "u1"))


@pytest.fixture
def window(qtbot, errors):  # noqa: F811
    """錯誤對話框只記錄，不等待。"""
    window = MainWindow()
    window.shown = errors
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()
    assert not window._active


@pytest.fixture
def opened(window, tmp_path):
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    return window


def enter(dialog, **rows):
    """和使用者一樣輸入，因此會更新說明。"""
    for name, values in rows.items():
        for key, text in values.items():
            row = dialog.rows[name]
            box = row.channel if key == "channel" else row.fields[key]
            if isinstance(box, QComboBox):
                box.setCurrentIndex(box.findData(text))
                box.activated.emit(box.currentIndex())
            else:
                box.setText(text)
                box.textEdited.emit(text)


def set_up(qtbot, window, act=None, rows=LIMITS):
    """按「連接裝置…」，填寫後按「連線」；``act`` 改為自訂的動作。"""

    def fill():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, DeviceDialog)
        if act is not None:
            act(dialog)
            return
        enter(dialog, **rows)
        qtbot.mouseClick(dialog.connect_button, LEFT)
        if dialog.isVisible():
            failures.append(dialog.message.text())
            dialog.reject()

    failures = []
    QTimer.singleShot(0, fill)
    qtbot.mouseClick(window.device_bar.link_button, LEFT)
    assert failures == []


def connect(qtbot, window, rows=LIMITS):
    set_up(qtbot, window, rows=rows)
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    return bar.connection.devices[0]


def click(qtbot, button):
    assert button.isVisible() and button.isEnabled(), button.text()
    qtbot.mouseClick(button, LEFT)


def enable(qtbot, window):
    button = window.device_bar.output_button
    qtbot.waitUntil(button.isEnabled, timeout=WAIT)  # 前一個動作完成後才能按
    click(qtbot, button)
    qtbot.waitUntil(lambda: "輸出啟用" in window.device_bar.output.text(), timeout=WAIT)


def path_of(window, name):
    return next(path for path, found, _ in window._opened.model.walk() if found == name)


def messages(window):
    return [str(notice) for notice in window.device_bar.notices() + window._device_problem]


# --- 完整流程 ---


def test_whole_flow_with_the_mouse(opened, qtbot):
    window, bar = opened, opened.device_bar
    assert bar.mode.text() == "模擬值" and bar.stop_button.isVisible()
    assert not bar.output_button.isVisible() and not bar.reset_button.isVisible()
    window.speed_box.setCurrentIndex(SPEEDS.index(10.0))
    device = connect(qtbot, window)
    assert (bar.mode.text(), bar.output.text()) == ("模擬裝置", "輸出關閉")
    assert bar.detail.full == "連線後尚未啟用"
    assert device.output("AO0") == 0.5  # 連線就送出安全值

    window.run_action.trigger()
    wait_for(qtbot, window, RunState.RUNNING)
    qtbot.waitUntil(lambda: window._execution.status.time > 0.1, timeout=WAIT)
    assert device.output("AO0") == 0.5  # 執行了，但還沒有啟用
    assert not bar.link_button.isEnabled() and bar.link_button.toolTip() == "先停止執行"
    enable(qtbot, window)
    qtbot.waitUntil(lambda: device.output("AO0") == 2.0, timeout=WAIT)  # 4 ×（2 − 1.5）

    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: device.output("AO0") == 0.5, timeout=WAIT)
    assert bar.output.text() == "緊急停止" and not bar.output_button.isEnabled()
    before = window._execution.status.time
    qtbot.waitUntil(lambda: window._execution.status.time > before + 0.1, timeout=WAIT)
    assert device.output("AO0") == 0.5  # 仍在執行，但不輸出

    click(qtbot, bar.reset_button)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出關閉", timeout=WAIT)
    qtbot.wait(100)
    assert device.output("AO0") == 0.5  # 解除不等於啟用
    enable(qtbot, window)
    qtbot.waitUntil(lambda: device.output("AO0") == 2.0, timeout=WAIT)
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)
    qtbot.waitUntil(lambda: bar.detail.full == "模擬已停止", timeout=WAIT)
    assert device.output("AO0") == 0.5 and bar.output.text() == "輸出關閉"

    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert bar.mode.text() == "模擬值" and device.state is DeviceState.CLOSED
    assert window.speed_box.isEnabled() and window.speed_box.currentData() == 10.0
    assert window.shown == [] and messages(window) == []


def test_closing_the_window_sends_safe_values(opened, qtbot):
    device = connect(qtbot, opened)
    opened.run_action.trigger()
    enable(qtbot, opened)
    qtbot.waitUntil(lambda: device.output("AO0") == 2.0, timeout=WAIT)
    opened.close()
    assert device.output("AO0") == 0.5 and device.state is DeviceState.CLOSED
    assert opened.shown == []


def test_closing_warns_when_the_safe_value_is_not_confirmed(opened, qtbot):
    device = connect(qtbot, opened)
    enable(qtbot, opened)
    device.unplug()
    opened.close()
    (text,) = opened.shown
    assert "無法確認裝置已收到安全值" in text and "切斷設備的動力" in text


def test_simulated_values_return_after_disconnecting(opened, qtbot):
    """同一個模型：連接時使用裝置的讀值，中斷後恢復模擬值（沒有接，因此是 0）。"""

    def reading():
        window.run_action.trigger()
        qtbot.waitUntil(lambda: window._execution.status.time > 0.05, timeout=WAIT)
        window.stop_action.trigger()
        wait_for(qtbot, window, RunState.STOPPED)
        return window._execution.simulation.result["示波器"].series[0].values[-1]

    window = opened
    assert reading() == 0.0
    connect(qtbot, window)
    assert reading() == 1.5
    click(qtbot, window.device_bar.link_button)
    qtbot.waitUntil(lambda: window.device_bar.idle, timeout=WAIT)
    assert window._execution.simulation.result["示波器"].series[0].values[-1] == 1.5  # 結果還在
    assert reading() == 0.0


# --- 緊急停止 ---


def test_emergency_stop_is_kept_for_the_next_connection(opened, qtbot):
    window, bar = opened, opened.device_bar
    qtbot.keyClick(window, Qt.Key.Key_F12)  # 還沒有連線
    assert bar.output.text() == "緊急停止" and bar.reset_button.isVisible()
    for _ in range(2):
        device = connect(qtbot, window)
        assert bar.output.text() == "緊急停止" and not bar.output_button.isEnabled()
        assert device.output("AO0") == 0.5
        click(qtbot, bar.link_button)
        qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
        assert bar.stopped
    click(qtbot, bar.reset_button)
    assert not bar.output.isVisible()
    connect(qtbot, window)
    enable(qtbot, window)


def test_emergency_stop_without_a_model(window, qtbot):
    click(qtbot, window.device_bar.stop_button)
    assert window.device_bar.stopped and not window.device_bar.link_button.isEnabled()
    click(qtbot, window.device_bar.reset_button)
    assert not window.device_bar.stopped


def test_emergency_stop_is_not_delayed_by_a_stuck_device(opened, qtbot, monkeypatch):
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Gate)
    device = connect(qtbot, opened)
    opened.run_action.trigger()
    enable(qtbot, opened)
    device.hold = "write"
    assert device.entered.wait(5)
    try:
        click(qtbot, opened.device_bar.stop_button)  # 介面沒有等待，否則會卡在這裡
        assert opened.device_bar.output.text().startswith("緊急停止")
        assert not device.release.is_set()
        # 太久沒有確認時要提醒。
        qtbot.waitUntil(lambda: "輸出不明" in opened.device_bar.output.text(), timeout=WAIT)
    finally:
        device.log.clear()
        device.release.set()
    qtbot.waitUntil(lambda: opened.device_bar.output.text() == "緊急停止", timeout=WAIT)
    assert device.log[1] == {"AO0": 0.5} and device.output("AO0") == 0.5


def test_stop_button_beside_a_modal_dialog(opened, qtbot):
    """對話框擋住主視窗時，旁邊的按鈕與快速鍵仍然可用；沒有連線時不顯示。"""
    window, bar = opened, opened.device_bar
    attribute = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
    connect(qtbot, window)
    assert QCoreApplication.testAttribute(attribute)
    seen = []

    def during(use):
        dialog = QApplication.activeModalWidget()
        try:
            qtbot.waitUntil(lambda: bar._floating is not None, timeout=WAIT)
            floating = bar._floating
            assert not floating.geometry().intersects(dialog.frameGeometry())
            use(floating, dialog)
            qtbot.waitUntil(lambda: bar.stopped, timeout=WAIT)
            assert dialog.isVisible()  # 不會順便關閉對話框
            seen.append(floating.isVisible())
        finally:
            dialog.close()

    for use in (
        lambda floating, dialog: qtbot.mouseClick(floating.button, LEFT),
        lambda floating, dialog: qtbot.keyClick(dialog, Qt.Key.Key_F12),
    ):
        enable(qtbot, window)
        QTimer.singleShot(0, lambda use=use: during(use))
        window.show_about()
        click(qtbot, bar.reset_button)
        qtbot.waitUntil(lambda: bar.output.text() == "輸出關閉", timeout=WAIT)
        assert bar._floating is None
    assert seen == [True, True]
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert not QCoreApplication.testAttribute(attribute)


# --- 不能使用裝置的原因 ---


def test_variable_step_solver_is_explained_before_running(opened, qtbot):
    window = opened
    connect(qtbot, window)
    settings = window._opened.settings
    window.diagram.canvas.diagram.configure_simulation(dataclasses.replace(settings, solver="rk45"))
    (text,) = messages(window)
    assert "變步長求解器" in text and "rk4" in text
    assert text in [str(n) for n in window.messages._notices]
    assert not window.run_action.isEnabled() and not window.step_action.isEnabled()
    window.run_model()  # 快速鍵或程式呼叫也不會改用模擬值執行
    assert not window._active
    window.diagram.canvas.undo()
    assert messages(window) == [] and window.run_action.isEnabled()
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.RUNNING)
    assert window._execution.status.timing is not None


def test_changing_the_model_disables_the_output(opened, qtbot):
    window, bar = opened, opened.device_bar
    device = connect(qtbot, window)
    enable(qtbot, window)
    block = path_of(window, "致動")

    def modify():
        dialog = QApplication.activeModalWidget()
        dialog.form.fields["channel"].setText("AO1")
        dialog.form.fields["channel"].textEdited.emit("AO1")
        dialog.accept()

    QTimer.singleShot(0, modify)
    window.diagram.edit_block(block, {})
    qtbot.waitUntil(lambda: bar.detail.full == "模型已修改", timeout=WAIT)  # 動作已完成
    assert bar.output.text() == "輸出關閉" and device.output("AO0") == 0.5
    (text,) = messages(window)
    assert "連線時沒有選用模型的通道「AO1」" in text and not window.run_action.isEnabled()
    assert window._device_problem[0].blocks == (block,)


def test_opening_another_model_disconnects(opened, qtbot, tmp_path):
    window = opened
    device = connect(qtbot, window)
    enable(qtbot, window)
    assert window.open_file(save(tmp_path / "b.lcmodel", ramp))
    qtbot.waitUntil(lambda: window.device_bar.idle, timeout=WAIT)
    assert device.output("AO0") == 0.5 and device.state is DeviceState.CLOSED
    assert window.run_action.isEnabled()

    def look(dialog):
        assert "沒有硬體 I/O 模組" in dialog.message.text()
        assert not dialog.connect_button.isEnabled()
        dialog.reject()

    set_up(qtbot, window, look)
    assert window.device_bar.idle


def test_lost_connection(opened, qtbot):
    window, bar = opened, opened.device_bar
    device = connect(qtbot, window)
    window.run_action.trigger()
    enable(qtbot, window)
    device.unplug()
    wait_for(qtbot, window, RunState.FAILED)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出不明", timeout=WAIT)
    texts = "\n".join(map(str, window.messages._notices))
    assert "裝置連線中斷" in texts and "已拔除" in texts and "切斷設備的動力" in texts
    assert not window.run_action.isEnabled()  # 不可悄悄改用模擬值
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert bar.output.text() == "輸出不明"  # 關閉後仍然提醒
    connect(qtbot, window, rows={})  # 上次填寫的內容還在
    assert bar.output.text() == "輸出關閉" and messages(window) == []


def test_failed_connection_is_explained(opened, qtbot, monkeypatch):
    class Broken(SimulatedDevice):
        def __init__(self, **options):
            super().__init__(timeout=0.05, **options)
            self.inject(FaultKind.TIMEOUT, Operation.WRITE)

    monkeypatch.setattr(device_dialog, "SimulatedDevice", Broken)
    set_up(qtbot, opened)
    qtbot.waitUntil(lambda: opened.device_bar.idle, timeout=WAIT)
    (text,) = (t for t in messages(opened) if "逾時" in t or "回應" in t)
    assert "修正方式" in text
    assert opened.run_action.isEnabled()


def test_error_messages_of_the_bar_do_not_repeat_the_unsafe_state(opened, qtbot):
    device = connect(qtbot, opened)
    enable(qtbot, opened)
    device.unplug()
    click(qtbot, opened.device_bar.link_button)
    qtbot.waitUntil(lambda: opened.device_bar.idle, timeout=WAIT)
    assert isinstance(opened.device_bar._error, UnsafeStateError)
    assert len(messages(opened)) == 1


def test_real_device_is_marked_as_unverified(opened, qtbot, monkeypatch):
    """只改變標示；沒有真的連接硬體。"""

    class Real(SimulatedDevice):
        simulated = False
        watchdog = Watchdog("測試用的韌體", math.inf)

    monkeypatch.setattr(device_dialog, "SimulatedDevice", Real)
    connect(qtbot, opened)
    assert opened.device_bar.mode.text() == "實機（尚未實機驗證）"
    assert "會輸出到實際的硬體" in opened.device_bar.mode.toolTip()


class Undeclared(SimulatedDevice):
    """當作實機，但沒有說明看門狗；沒有真的連接硬體。"""

    simulated = False


def test_outputs_are_refused_without_a_watchdog(opened, qtbot, monkeypatch):
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Undeclared)
    seen = []

    def act(dialog):
        enter(dialog, **LIMITS)
        seen.extend([dialog.watchdog.text(), dialog.message.text()])
        assert not dialog.connect_button.isEnabled()
        dialog.accept()  # 按 Enter 也不可略過
        assert dialog.connection is None and dialog.isVisible()
        dialog.reject()

    set_up(qtbot, opened, act)
    label, message = seen
    assert label.startswith("沒有") and "只能讀取" in label
    assert message.count("看門狗，或驅動") == 1 and message.startswith("裝置沒有看門狗")
    assert "移除模型的輸出模組" in message
    assert opened.device_bar.idle


def test_reading_works_without_a_watchdog(window, qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Undeclared)
    window.open_file(save(tmp_path / "a.lcmodel", reader))
    connect(qtbot, window, rows=READING)
    assert window.device_bar.mode.text() == "實機（尚未實機驗證）"
    assert not window.device_bar.output_button.isEnabled()


def test_dialog_shows_when_the_watchdog_acts(qtbot, monkeypatch):
    class Real(Undeclared):
        watchdog = Watchdog("測試用的韌體", 10.0, 0.25)

    found = found_of(("analog_output", "AO0"))
    dialog = DeviceDialog(found)
    qtbot.addWidget(dialog)
    assert dialog.watchdog.text().startswith("不需要，模擬裝置")
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Real)
    dialog = DeviceDialog(found)
    qtbot.addWidget(dialog)
    assert dialog.watchdog.text() == "電腦停止控制約 0.75 秒後，由測試用的韌體送出安全值"
    for text, words in [("2", "約 2.25 秒後"), ("11", "超過命令時限再過 0.25 秒後"), ("x", "超過")]:
        dialog.timeout.setText(text)
        dialog.timeout.textEdited.emit(text)
        assert words in dialog.watchdog.text()


def test_inputs_only_cannot_enable(window, qtbot, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", reader))
    connect(qtbot, window, rows=READING)
    button = window.device_bar.output_button
    assert not button.isEnabled() and "沒有輸出模組" in button.toolTip()


def test_panel_adjustments_survive_connecting(opened, qtbot):
    window = opened
    gain = path_of(window, "比例")
    window._execution.tune(gain, {"gain": 6.0})  # 和拖動滑桿相同
    window.panel.panel.written.emit()
    device = connect(qtbot, window)
    window.run_action.trigger()
    enable(qtbot, window)
    qtbot.waitUntil(lambda: device.output("AO0") == 3.0, timeout=WAIT)  # 6 ×（2 − 1.5）


# --- 設定對話框 ---


def found_of(*blocks):
    model = Model(load_library())
    number = model.add("labcontrol.sources.constant", "常數")
    truth = model.add("labcontrol.logic.compare", "比較")
    for port in ("u1", "u2"):
        model.connect((number, "y"), (truth, port))
    for index, (kind, channel, *rest) in enumerate(blocks):
        params = {"channel": channel, **(rest[0] if rest else {})}
        block = model.add(f"labcontrol.hardware.{kind}", f"b{index}", params)
        if kind.endswith("output"):
            model.connect((truth if kind.startswith("digital") else number, "y"), (block, "u"))
    return needs(compile_model(model))


def test_dialog_lists_every_problem_in_order(qtbot):
    dialog = DeviceDialog(
        found_of(
            ("analog_input", "AI0"),
            ("analog_input", "W", {"maximum": 9.0}),
            ("analog_output", "AO0"),
            ("digital_output", "LED"),
            ("pwm_output", "PWM0"),
        )
    )
    qtbot.addWidget(dialog)
    enter(
        dialog,
        AI0={"reading": "高"},
        W={"channel": "AI1"},
        AO0={"safe": "9", "rate": "1"},
        PWM0={"safe": "0", "rate": "-1"},
    )
    dialog.timeout.setText("0")
    dialog.timeout.textEdited.emit("0")
    lines = [line for line in dialog.message.text().split("\n") if line and "修正方式" not in line]
    expected = [
        "命令的時限「0.0」",
        "通道「AI0」：模擬的讀值",
        "通道「W」：範圍 0 到 9 V 超出",
        "通道「AO0」：安全值不合規定",
        "通道「LED」：還沒有選擇裝置的通道",
        "通道「LED」：沒有選擇安全值",
        "通道「PWM0」：變化率限制",
    ]
    assert len(lines) == len(expected)
    for line, start in zip(lines, expected, strict=True):
        assert line.startswith(start), (line, start)
    assert not dialog.connect_button.isEnabled()
    dialog.accept()  # 按 Enter
    assert dialog.connection is None and dialog.result() != DeviceDialog.DialogCode.Accepted
    assert dialog.rows["AO0"].fields["maximum"].placeholderText() == "5"


def test_dialog_sets_up_a_servo(qtbot):
    dialog = DeviceDialog(found_of(("servo_output", "SERVO0"), ("servo_output", "S")))
    qtbot.addWidget(dialog)
    assert "SERVO0（伺服輸出，s）" in dialog.rows["SERVO0"].label.text()
    fields = dialog.rows["SERVO0"].fields
    assert (fields["minimum"].placeholderText(), fields["maximum"].placeholderText()) == (
        "0.0005",
        "0.0025",
    )
    enter(
        dialog,
        SERVO0={"safe": "0", "minimum": "0", "rate": "0.001"},
        S={"channel": "SERVO1", "safe": "0.0001", "rate": "0.001"},
    )
    text = dialog.message.text()
    assert "通道「SERVO0」：下限不合規定：0 代表停止脈波" in text
    assert "通道「S」：安全值不合規定" in text and "或以 0 停止脈波" in text
    assert not dialog.connect_button.isEnabled()
    enter(dialog, SERVO0={"minimum": "0.001", "maximum": "0.002"}, S={"safe": "0.0015"})
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    dialog.accept()
    assert dialog.connection.describe_outputs() == (
        "SERVO0（模型的「SERVO0」）：0.001 到 0.002 s，安全值 0 s（停止脈波），每秒最多改變：0.001 s",
        "SERVO1（模型的「S」）：0.0005 到 0.0025 s，安全值 0.0015 s，每秒最多改變：0.001 s",
    )


def test_dialog_passes_exactly_what_was_entered(qtbot):
    """隨機填寫合格的內容：連線使用的限制和輸入的相同，留白時是裝置的範圍。"""
    rng = random.Random(3)
    found = found_of(
        ("analog_output", "X", {"maximum": 2.0}), ("digital_output", "Y"), ("analog_input", "Z")
    )
    for _ in range(40):
        low, high = sorted(round(rng.uniform(0, 5), 3) for _ in range(2))
        safe = round(rng.uniform(0, 5), 3)
        rate = rng.choice([None, round(rng.uniform(0.1, 9), 3)])
        blank = rng.random() < 0.3
        truth = rng.random() < 0.5
        seconds = round(rng.uniform(0.2, 3), 3)
        reading = round(rng.uniform(0, 5), 3)
        pins = rng.choice(["AO0", "AO1"]), rng.choice(["DO1", "DO3"]), rng.choice(["AI1", "AI3"])
        dialog = DeviceDialog(found)
        qtbot.addWidget(dialog)
        x = {"channel": pins[0], "safe": str(safe), "rate": "不限制" if rate is None else str(rate)}
        x |= {} if blank else {"minimum": f" {low}", "maximum": str(high)}
        enter(
            dialog,
            X=x,
            Y={"channel": pins[1], "safe": str(truth).lower()},
            Z={"channel": pins[2], "reading": str(reading)},
        )
        dialog.timeout.setText(str(seconds))
        dialog.timeout.textEdited.emit(str(seconds))
        assert dialog.connect_button.isEnabled(), dialog.message.text()
        dialog.accept()
        outputs = dialog.connection.outputs
        assert outputs.command_timeout == seconds
        got = outputs._outputs[pins[0]]
        assert (got.safe, got.minimum, got.maximum, got.rate) == (
            safe,
            0.0 if blank else low,
            5.0 if blank else high,
            math.inf if rate is None else rate,
        )
        assert outputs._outputs[pins[1]].safe is truth
        device = dialog.slots[0].device
        device.connect(pins[2])
        assert device.read(pins[2]).values[pins[2]] == reading
        device.close()
        # 再次開啟時內容相同。
        again = DeviceDialog(found, dialog.setup)
        qtbot.addWidget(again)
        assert again.setup == dialog.setup and again.connect_button.isEnabled()
    assert Setup() == Setup((Selection(),), {}, {}, None)
    assert OutputLimit(safe=0.0).rate is None  # 沒有預設的變化率


def test_cancelled_dialog_keeps_the_entries(opened, qtbot):
    def cancel(dialog):
        enter(dialog, **LIMITS)
        dialog.reject()

    set_up(qtbot, opened, cancel)
    assert opened.device_bar.idle
    connect(qtbot, opened, rows={})
    assert opened.device_bar.connection.outputs.state is OutputState.DISABLED


def test_unfinished_reset_keeps_the_emergency_stop(opened, qtbot, monkeypatch):
    """解除還沒進行就關閉連線：下一個連線仍然是緊急停止。"""
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Gate)
    bar, device = opened.device_bar, connect(qtbot, opened)
    device.hold = "write"
    click(qtbot, bar.output_button)
    assert device.entered.wait(5)
    try:
        click(qtbot, bar.stop_button)
        bar.reset()
        bar.release()
    finally:
        device.release.set()
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert bar.stopped
    connect(qtbot, opened)
    assert bar.output.text() == "緊急停止"


def warm(model):
    """以溫度控制加熱功率：命令 = 2 ×（333.15 − 讀值）。"""
    target = model.add("labcontrol.sources.constant", "目標", {"value": Quantity(60, "degC")})
    error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    gain = model.add("labcontrol.math.gain", "比例", {"gain": Quantity(2, "W/K")})
    limits = {"minimum": Quantity(0, "degC"), "maximum": Quantity(100, "degC")}
    read = model.add(
        "labcontrol.hardware.value_input", "溫度", {"unit": "K", "period": 0.02, **limits}
    )
    write = model.add(
        "labcontrol.hardware.value_output", "功率", {"unit": "W", "maximum": 40, "period": 0.02}
    )
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    for source, port in [
        (target, (error, "u1")),
        (read, (error, "u2")),
        (error, (gain, "u")),
        (gain, (write, "u")),
        (read, (scope, "u1")),
        (write, (scope, "u2")),
    ]:
        model.connect((source, "y"), port)


def test_values_with_other_units_run_on_the_simulated_device(window, qtbot, tmp_path):
    """溫度與功率的通道由模型產生，名稱相同時已經選好；數值和手算相同。"""
    assert window.open_file(save(tmp_path / "a.lcmodel", warm, stop_time="1000"))
    device = connect(
        qtbot, window, rows={"IN0": {"reading": "323.15"}, "OUT0": {"safe": "0", "rate": "不限制"}}
    )
    enable(qtbot, window)
    window.run_action.trigger()
    qtbot.waitUntil(lambda: device.output("OUT0") == pytest.approx(20.0), timeout=WAIT)
    assert device.channels[-2].unit == "K" and device.channels[-1].unit == "W"
    window.stop_action.trigger()
    qtbot.waitUntil(lambda: device.output("OUT0") == 0.0, timeout=WAIT)


def test_dialog_shows_the_unit_of_a_value(qtbot):
    found = found_of(
        ("value_input", "T", {"unit": "K", "minimum": 250.0, "maximum": 400.0}),
        ("value_output", "S", {"maximum": 9.0}),
    )
    dialog = DeviceDialog(found)
    qtbot.addWidget(dialog)
    assert "T（類比輸入，K）" in dialog.rows["T"].label.text()
    assert "S（類比輸出）" in dialog.rows["S"].label.text()
    assert dialog.rows["S"].fields["maximum"].placeholderText() == "9"
    enter(dialog, T={"channel": "AI0"}, S={"safe": "0", "rate": "1"})
    assert "單位是 K，但裝置的通道「AI0」是 V" in dialog.message.text()
    enter(dialog, T={"channel": "T"})
    assert dialog.connect_button.isEnabled(), dialog.message.text()


def counting(model):
    """計數輸入 → 編碼器換算 → 示波器；每轉 400。"""
    options = {"bits": 8, "period": 0.02}
    count = model.add("labcontrol.hardware.counter_input", "計數", options)
    reading = model.add("labcontrol.sensors.encoder_reading", "換算", {"pulses": 100, **options})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    model.connect((count, "y"), (reading, "count"))
    model.connect((count, "y"), (scope, "u1"))
    model.connect((reading, "angle"), (scope, "u2"))


def test_counter_runs_on_the_simulated_device(window, qtbot, tmp_path):
    """讀值填入累計的 130；8 位元的計數器傳回 -126，不可停在上限 127。"""
    assert window.open_file(save(tmp_path / "a.lcmodel", counting, stop_time="0.1"))
    device = connect(qtbot, window, rows={"CNT0": {"reading": "130"}})
    assert device.channels[-1].label == "計數輸入"
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    count, angle = window._execution.simulation.result["示波器"].series
    assert set(count.values) == {-126.0}
    assert angle.values == pytest.approx(-126 * math.tau / 400)


def test_dialog_explains_wrong_counts(qtbot):
    dialog = DeviceDialog(found_of(("counter_input", "CNT0", {})))
    qtbot.addWidget(dialog)
    row = dialog.rows["CNT0"]
    assert "CNT0（計數輸入）" in row.label.text() and not row.calibrate.isEnabled()
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    enter(dialog, CNT0={"reading": "1.5"})
    assert "不是整數" in dialog.message.text() and not dialog.connect_button.isEnabled()
