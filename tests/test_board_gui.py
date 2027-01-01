"""裝置介面連接控制板：以滑鼠操作，經由虛擬序列埠和模擬的韌體通訊。沒有使用任何實際的控制板。"""

import random
import threading
import time
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("serial")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from test_device_gui import (  # noqa: F401
    LEFT,
    WAIT,
    click,
    enter,
    found_of,
    loop,
    messages,
    opened,
    set_up,
    window,
)
from test_main_window import errors, save, wait_for  # noqa: F401
from test_serial import every_port_is_closed, plug  # noqa: F401

from labcontrol.apps.background import Lookup
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.core.errors import LabControlError, MissingDependencyError
from labcontrol.core.registry import PluginProblem
from labcontrol.engine.execution import RunState
from labcontrol.engine.pacing import CycleStats
from labcontrol.gui import device_dialog, main_window
from labcontrol.gui.device_dialog import DeviceDialog, Selection
from labcontrol.io import serial_port
from labcontrol.io.device import ChannelKind, ChannelSpec, DeviceState, Direction
from labcontrol.io.deviceconfig import DeviceConfig
from labcontrol.io.drivers import DriverRegistry, Target
from labcontrol.io.simulated import GENERIC_CHANNELS

SERIAL = "labcontrol.serial"
EXEC = QMessageBox.exec  # 主視窗的測試會換掉它
LIMIT = {"AO0": {"safe": "0.5", "rate": "不限制"}}


@pytest.fixture(autouse=True)
def no_ports(monkeypatch):
    """測試電腦上實際的連接埠不可出現，更不可開啟。"""
    monkeypatch.setattr(serial_port, "comports", lambda: [])


def choose(dialog, address=None):
    kind = dialog.sources.kind
    kind.setCurrentIndex(kind.findData(SERIAL))
    if address is not None:
        dialog.sources.address.setEditText(address)


def read(qtbot, dialog):
    click(qtbot, dialog.sources.read_button)
    assert not dialog.connect_button.isEnabled() and "正在讀取" in dialog.message.text()
    sources = dialog.sources
    assert not any(w.isEnabled() for w in (sources.kind, sources.address, sources.read_button))
    qtbot.waitUntil(lambda: dialog.sources._reading is None, timeout=WAIT)


def connect(qtbot, window, board=None):  # noqa: F811
    """``board`` 省略時，直接使用上次的設定。"""

    def act(dialog):
        try:
            if board is not None:
                choose(dialog, board.port)
                read(qtbot, dialog)
                enter(dialog, **LIMIT)
            assert "由控制板的韌體送出安全值" in dialog.watchdog.text()
            seen.append(dialog.message.text())
            click(qtbot, dialog.connect_button)
        finally:
            if dialog.isVisible():
                dialog.reject()

    seen = []
    set_up(qtbot, window, act)
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert "設定沒有問題" in seen[0]


def answer(qtbot, window, act):  # noqa: F811
    """按「啟用輸出」，對確認的對話框執行 ``act``；回傳它的文字。"""

    def respond():
        box = QApplication.activeModalWidget()
        try:
            assert isinstance(box, QMessageBox)
            texts.append(box.text())
            assert box.defaultButton().text() == "取消"
            act(box)
        finally:
            if box.isVisible():
                box.reject()

    texts = []
    button = window.device_bar.output_button
    qtbot.waitUntil(button.isEnabled, timeout=WAIT)
    QTimer.singleShot(0, respond)
    with patch.object(QMessageBox, "exec", EXEC):
        click(qtbot, button)
    return texts[0]


def press(qtbot, label):
    def act(box):
        (button,) = (b for b in box.buttons() if b.text() == label)
        qtbot.mouseClick(button, LEFT)

    return act


def enable(qtbot, window):  # noqa: F811
    text = answer(qtbot, window, press(qtbot, "啟用輸出"))
    qtbot.waitUntil(lambda: "輸出啟用" in window.device_bar.output.text(), timeout=WAIT)
    return text


# --- 完整流程 ---


def test_whole_flow_with_unplugging_and_reconnecting(opened, qtbot, plug):  # noqa: F811
    window, bar = opened, opened.device_bar  # noqa: F811
    board = plug()
    board.firmware.inputs["AI0"] = 1.5
    connect(qtbot, window, board)
    assert bar.mode.text() == "實機（尚未實機驗證）" and bar.output.text() == "輸出關閉"
    assert board.port in bar.mode.toolTip() and "實際的硬體" in bar.mode.toolTip()
    assert board.firmware.outputs == {"AO0": 0.5}
    qtbot.wait(1000)  # 比看門狗的時限（0.75 秒）長；操作者慢慢核對後仍可啟用

    window.run_action.trigger()
    wait_for(qtbot, window, RunState.RUNNING)
    text = enable(qtbot, window)
    assert "尚未實機驗證" in text and "不能取代實體急停" in text
    assert "AO0（模型的「AO0」）：0 到 5 V，安全值 0.5 V，每秒最多改變：不限制" in text
    assert "看門狗：電腦停止控制約 0.75 秒後，由控制板的韌體送出安全值" in text
    qtbot.waitUntil(lambda: board.firmware.outputs["AO0"] == 2.0, timeout=WAIT)  # 4 ×（2 − 1.5）
    qtbot.waitUntil(lambda: "週期" in window.speed_label.text(), timeout=WAIT)
    assert "設定 20 ms" in window.speed_label.text()

    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: board.firmware.outputs["AO0"] == 0.5, timeout=WAIT)
    qtbot.waitUntil(bar.reset_button.isEnabled, timeout=WAIT)
    click(qtbot, bar.reset_button)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出關閉", timeout=WAIT)
    enable(qtbot, window)
    qtbot.waitUntil(lambda: board.firmware.outputs["AO0"] == 2.0, timeout=WAIT)

    board.unplug()
    wait_for(qtbot, window, RunState.FAILED)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出不明", timeout=WAIT)
    found = "\n".join(messages(window))
    assert "裝置連線中斷" in found and "切斷設備的動力" in found
    assert not window.run_action.isEnabled()
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert bar.output.text() == "輸出不明"

    again = plug()  # 重新接上，連接埠的名稱可能不同
    again.firmware.inputs["AI0"] = 1.0
    connect(qtbot, window, again)
    assert bar.output.text() == "輸出關閉" and messages(window) == []
    window.run_action.trigger()
    enable(qtbot, window)
    qtbot.waitUntil(lambda: again.firmware.outputs["AO0"] == 4.0, timeout=WAIT)
    window.close()
    assert again.firmware.outputs == {"AO0": 0.5} and window.shown == []


def test_restarted_board_reconnects_with_the_same_setup(opened, qtbot, plug):  # noqa: F811
    window, bar, board = opened, opened.device_bar, plug()  # noqa: F811
    connect(qtbot, window, board)
    window.run_action.trigger()
    enable(qtbot, window)
    board.firmware.reset()
    wait_for(qtbot, window, RunState.FAILED)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出不明", timeout=WAIT)
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    connect(qtbot, window)  # 不必重新讀取
    assert board.firmware.outputs == {"AO0": 0.5} and messages(window) == []
    # 換成通道不同的控制板時拒絕連線，也不輸出。
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    board.firmware.reset()
    board.firmware.channels = GENERIC_CHANNELS[::-1]
    set_up(qtbot, window, lambda dialog: click(qtbot, dialog.connect_button))
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert any("和先前讀取時不同" in text for text in messages(window))
    assert board.firmware.outputs == {}


# --- 啟用前的確認 ---


def test_output_stays_off_without_agreement(opened, qtbot, plug):  # noqa: F811
    window, bar, board = opened, opened.device_bar, plug()  # noqa: F811
    connect(qtbot, window, board)
    window.run_action.trigger()

    def stop_then_agree(box):
        qtbot.waitUntil(lambda: bar._floating is not None, timeout=WAIT)
        qtbot.mouseClick(bar._floating.button, LEFT)
        press(qtbot, "啟用輸出")(box)

    def fail_then_agree(box):
        board.firmware.reset()
        qtbot.waitUntil(lambda: not bar.connected, timeout=WAIT)
        press(qtbot, "啟用輸出")(box)

    def refused():
        qtbot.wait(150)
        assert not bar.connection.status.busy
        assert "啟用" not in bar.output.text()
        assert board.firmware.outputs.get("AO0", 0.5) == 0.5

    for act in (
        press(qtbot, "取消"),
        lambda box: qtbot.keyClick(box, Qt.Key.Key_Escape),
        lambda box: qtbot.keyClick(box.defaultButton(), Qt.Key.Key_Return),
        stop_then_agree,
    ):
        answer(qtbot, window, act)
        refused()
    assert bar.output.text() == "緊急停止"
    assert not any("不能啟用輸出" in text for text in messages(window))
    click(qtbot, bar.reset_button)
    qtbot.waitUntil(lambda: bar.output.text() == "輸出關閉", timeout=WAIT)
    answer(qtbot, window, fail_then_agree)
    refused()


# --- 選擇連接埠 ---


@pytest.fixture
def dialog_of(qtbot):
    def make(found=None, setup=None, **options):
        dialog = DeviceDialog(found or found_of(("analog_input", "AI0")), setup, **options)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitUntil(lambda: dialog.sources._listing is None, timeout=WAIT)
        return dialog

    return make


def test_ports_are_listed_but_never_opened(dialog_of, qtbot, monkeypatch):
    ports = [Target("COM1", "主機板"), Target("COM10", "USB-SERIAL <b>CH340</b>"), Target("COM3")]
    monkeypatch.setattr(serial_port.SerialDriver, "targets", lambda self: tuple(ports))
    monkeypatch.setattr(serial_port, "_connect", lambda *args: pytest.fail("不可自動連線"))
    dialog = dialog_of()
    sources = dialog.sources
    assert not sources.address.isVisible() and dialog.connect_button.isEnabled()
    choose(dialog)
    qtbot.waitUntil(lambda: sources.address.count() == 3, timeout=WAIT)
    assert sources.key == (SERIAL, "")  # 不替使用者選擇
    assert not sources.read_button.isEnabled() and not dialog.connect_button.isEnabled()
    assert "還沒有讀取控制板的通道" in dialog.message.text()
    sources.address.setCurrentIndex(1)
    assert sources.key == (SERIAL, "COM10") and sources.read_button.isEnabled()
    sources.address.lineEdit().selectAll()
    qtbot.keyClicks(sources.address.lineEdit(), "COM1")
    assert sources.address.completer() is None  # 不會補成 COM10
    assert sources.key == (SERIAL, "COM1")
    ports.pop()
    click(qtbot, sources.list_button)
    qtbot.waitUntil(lambda: sources.address.count() == 2, timeout=WAIT)
    assert sources.key == (SERIAL, "COM1")  # 重新列出後保留選擇


def test_reasons_that_channels_cannot_be_read(dialog_of, qtbot, plug, monkeypatch):  # noqa: F811
    monkeypatch.setattr(serial_port, "CONNECT_TIMEOUT", 0.2)
    dialog, board = dialog_of(), plug()
    choose(dialog)
    qtbot.waitUntil(lambda: "沒有找到連接埠" in dialog.message.text(), timeout=WAIT)
    choose(dialog, "/dev/labcontrol-missing")
    read(qtbot, dialog)
    assert "無法開啟連接埠" in dialog.message.text() and "修正方式" in dialog.message.text()
    board.mute = True
    choose(dialog, board.port)
    assert "還沒有讀取" in dialog.message.text()  # 先前的錯誤屬於別的連接埠
    read(qtbot, dialog)
    assert "沒有回應" in dialog.message.text() and not dialog.connect_button.isEnabled()
    board.mute = False
    read(qtbot, dialog)
    assert dialog.connect_button.isEnabled() and "已讀取" in dialog.message.text()
    dialog.sources.address.setEditText(board.port + "x")
    assert not dialog.connect_button.isEnabled()
    dialog.accept()  # 按 Enter
    assert dialog.connection is None


def test_listing_failure_is_explained(dialog_of, qtbot, monkeypatch):
    def broken(self):
        raise OSError("清單損壞")

    monkeypatch.setattr(serial_port.SerialDriver, "targets", broken)
    dialog = dialog_of()
    choose(dialog)
    qtbot.waitUntil(lambda: "OSError：清單損壞" in dialog.message.text(), timeout=WAIT)


def test_late_list_of_another_driver_is_ignored(dialog_of, qtbot):
    gate = threading.Event()

    class Slow(serial_port.SerialDriver):
        type_id, name = "test.slow", "較慢的驅動"

        def targets(self):
            gate.wait(5)
            return (Target("SLOW1"),)

    drivers = DriverRegistry()
    drivers.register(Slow)
    dialog = dialog_of(drivers=drivers)
    sources = dialog.sources
    sources.kind.setCurrentIndex(1)
    slow = sources._listing
    sources.kind.setCurrentIndex(0)  # 模擬裝置不必列出，先前的查詢仍在進行
    gate.set()
    qtbot.waitUntil(lambda: sources._listing is None, timeout=WAIT)
    assert slow[1].result == (Target("SLOW1"),) and sources.address.count() == 0


def test_disabled_driver_is_explained(dialog_of):
    drivers = DriverRegistry()
    error = MissingDependencyError("沒有 pyserial", fix="執行 pip install pyserial")
    drivers.problems = (PluginProblem("serial", error),)
    dialog = dialog_of(drivers=drivers)
    assert dialog.connect_button.isEnabled()  # 模擬裝置仍可使用
    dialog.sources.kind.setCurrentIndex(1)
    assert "沒有 pyserial\n修正方式：執行 pip install" in dialog.message.text()
    assert not dialog.connect_button.isEnabled() and not dialog.sources.address.isVisible()
    kept = dialog.setup
    assert dialog_of(setup=kept, drivers=drivers).setup == kept
    assert dialog_of(setup=kept, drivers=DriverRegistry()).sources.simulated  # 驅動不見了


def test_reading_again_after_cancelling_waits_for_the_port(dialog_of, qtbot, plug):  # noqa: F811
    """關閉對話框後，先前的讀取仍佔用連接埠；下一次讀取等它結束。"""
    board = plug()
    board.boot = 0.6
    first = dialog_of()
    choose(first, board.port)
    click(qtbot, first.sources.read_button)
    first.reject()
    second = dialog_of()
    choose(second, board.port)
    read(qtbot, second)
    assert second.connect_button.isEnabled(), second.message.text()


# --- 換裝置時的內容 ---


def test_limits_are_kept_but_channels_are_chosen_again(dialog_of, qtbot, plug):  # noqa: F811
    board = plug()
    found = found_of(("analog_output", "X"), ("analog_output", "AO1"), ("analog_input", "Z"))
    dialog = dialog_of(found)
    limits = {"safe": "1", "minimum": "0.5", "maximum": "4", "rate": "2"}
    enter(
        dialog,
        X={"channel": "AO0"} | limits,
        AO1={"safe": "2", "rate": "3"},
        Z={"channel": "AI2", "reading": "1.25"},
    )
    assert dialog.connect_button.isEnabled()
    before = dialog.setup
    choose(dialog, board.port)
    read(qtbot, dialog)
    rows = dialog.rows
    assert rows["X"].chosen is None and rows["Z"].chosen is None  # 腳位不沿用
    assert rows["AO1"].chosen.name == "AO1"  # 名稱和模型相同
    assert {name: rows["X"].text(name) for name in limits} == limits
    assert "reading" not in rows["Z"].fields
    enter(dialog, X={"channel": "AO0"}, Z={"channel": "AI3"})
    read(qtbot, dialog)  # 同一塊控制板重新讀取，保留選擇
    assert dialog.setup.devices[0].channels == {"X": "AO0", "AO1": "AO1", "Z": "AI3"}
    real = dialog.setup
    again = dialog_of(found, real)
    assert again.setup == real and again.connect_button.isEnabled()
    kind = again.sources.kind
    kind.setCurrentIndex(0)
    assert again.rows["Z"].text("reading") == "1.25" and again.setup.fields == before.fields
    dialog.sources.kind.setCurrentIndex(0)
    assert dialog.setup == before  # 換回模擬裝置


def test_board_without_the_needed_channel(dialog_of, qtbot, plug):  # noqa: F811
    """例如 Uno 沒有類比輸出；ESP32 的類比輸入只到 3.3 V。"""
    pins = [ChannelSpec("AI34", ChannelKind.ANALOG, Direction.INPUT, 0.0, 3.3, "V")]
    dialog = dialog_of(found_of(("analog_input", "AI34"), ("analog_output", "AO0")))
    choose(dialog, plug(channels=pins).port)
    read(qtbot, dialog)
    enter(dialog, AI34={"channel": "AI34"}, AO0={"safe": "0", "rate": "1"})
    text = dialog.message.text()
    assert "範圍 0 到 5 V 超出裝置通道「AI34」的 0 到 3.3 V" in text
    assert "通道「AO0」：裝置沒有類比輸出通道" in text


# --- 啟用前列出的限制 ---


def test_confirmation_lists_the_limits_in_use(dialog_of, qtbot, plug):  # noqa: F811
    rng = random.Random(5)
    found = found_of(("pwm_output", "P"), ("digital_output", "D"), ("analog_output", "A"))
    dialog = dialog_of(found)
    choose(dialog, plug().port)
    read(qtbot, dialog)
    low, high = sorted(rng.uniform(0, 5) for _ in range(2))
    enter(
        dialog,
        P={"channel": "PWM1", "safe": "0", "rate": "0.5"},
        D={"channel": "DO2", "safe": "true"},
        A={"channel": "AO1", "safe": "2", "rate": "不限制"}
        | {"minimum": str(low), "maximum": str(high)},
    )
    dialog.accept()
    assert set(dialog.connection.describe_outputs()) == {
        "PWM1（模型的「P」）：0 到 1，安全值 0，每秒最多改變：0.5",
        "DO2（模型的「D」）：安全值真",
        f"AO1（模型的「A」）：{low:g} 到 {high:g} V，安全值 2 V，每秒最多改變：不限制",
    }


# --- 背景查詢 ---


def test_lookups_run_one_after_another():
    order, gate = [], threading.Event()

    def slow():
        gate.wait(5)
        order.append("前")
        raise LabControlError("失敗", fix="重試")

    first = Lookup(slow)
    second = Lookup(lambda: order.append("後") or 7, first)
    time.sleep(0.05)
    assert not first.done and not second.done and order == []
    gate.set()
    assert second.wait(5) and order == ["前", "後"]
    assert second.result == 7 and second.error is None
    assert first.done and isinstance(first.error, LabControlError)


# --- 週期與逾時 ---


def test_timing_text_reports_skipped_cycles():
    text, tip = main_window._timing_text(CycleStats(0.02), False)
    assert text == "週期 —（設定 20 ms），逾時 0 次"
    stats = CycleStats(0.02, 50, 0.0212, 0.019, 0.0401, 0.0031, 0.004, 0.035, 3, 2)
    text, tip = main_window._timing_text(stats, True)
    assert text == "週期 21.2 ms（設定 20 ms），逾時 3 次，略過 2 個週期，趕不上設定的週期"
    assert "最短 19 ms，最長 40.1 ms，抖動（標準差）3.1 ms" in tip
    assert "平均 4 ms，最長 35 ms" in tip and "慢 0.04 秒" in tip


def test_slow_device_is_reported_in_the_status_bar(opened, qtbot, monkeypatch):  # noqa: F811
    from test_device_gui import connect as connect_simulated

    class Slow(device_dialog.SimulatedDevice):
        def _read(self, channels):
            time.sleep(0.05)
            return super()._read(channels)

    monkeypatch.setattr(device_dialog, "SimulatedDevice", Slow)
    device = connect_simulated(qtbot, opened)
    opened.run_action.trigger()
    label = opened.speed_label
    qtbot.waitUntil(lambda: "趕不上" in label.text(), timeout=WAIT)
    assert "略過" in label.text() and "倍速" not in label.text() and "抖動" in label.toolTip()
    opened.stop_action.trigger()
    wait_for(qtbot, opened, RunState.STOPPED)
    assert "略過" in label.text() and "趕不上" not in label.text()  # 停止後仍可查看
    assert device.state is DeviceState.OPEN
    assert Selection().driver == ""


def test_saved_board_is_selected_and_read_again(dialog_of, qtbot, plug, tmp_path):  # noqa: F811
    """序列埠驅動經由裝置設定使用；通道仍由控制板查得，而且不會自動連線。"""
    library, board = DeviceLibrary(tmp_path), plug()
    saved = library.add(DeviceConfig("桌上的板子", SERIAL, board.port))
    dialog = dialog_of(library=library)
    dialog.sources.kind.setCurrentIndex(dialog.sources.kind.findText("桌上的板子"))
    assert dialog.sources.saved == saved and not dialog.connect_button.isEnabled()
    assert "還沒有讀取裝置的通道" in dialog.message.text()
    read(qtbot, dialog)
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert dialog.slots[0].device.channels and not dialog.slots[0].device.simulated
