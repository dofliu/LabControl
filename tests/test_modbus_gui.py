"""以圖形介面使用 Modbus TCP：在「裝置管理」填寫通道，再由「連接裝置」連線並執行模型。"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pymodbus")

from modbus_server import HOST, RunningServer
from PySide6.QtWidgets import QDialog
from test_device_gui import click, set_up, window  # noqa: F401
from test_device_manager import write
from test_device_secrets_gui import read, select
from test_main_window import WAIT, errors, save  # noqa: F401

from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.engine.execution import RunState
from labcontrol.gui import device_dialog
from labcontrol.gui.device_editor import ChannelDialog, DeviceEditor
from labcontrol.io.drivers import DriverRegistry
from labcontrol.io.modbus import ModbusTcpDriver


@pytest.fixture
def drivers():
    registry = DriverRegistry()
    registry.register(ModbusTcpDriver)
    return registry


@pytest.fixture
def server():
    made = RunningServer({1: {"holding": {100: [253]}}})  # 25.3 °C
    yield made
    made.stop()


def choose(box, value):
    """和使用者選擇相同；只有使用者的選擇才算修改。"""
    box.setCurrentIndex(box.findData(value))
    box.activated.emit(box.currentIndex())


def fill_channel(qtbot, dialog):
    write(qtbot, dialog.name, "T1")
    write(qtbot, dialog.unit, "K")
    write(qtbot, dialog.low, "200")
    write(qtbot, dialog.high, "500")
    assert "位址" in dialog.message.text() and not dialog.ok_button.isEnabled()
    fields = dialog.form.fields
    write(qtbot, fields["address"], "100")
    write(qtbot, fields["scale"], "0.1")
    write(qtbot, fields["unit"], "degC")
    assert dialog.ok_button.isEnabled(), dialog.message.text()


def thermometer(model):
    source = model.add(
        "labcontrol.hardware.value_input",
        "溫度",
        {"channel": "T1", "unit": "K", "minimum": 250.0, "maximum": 400.0, "period": 0.02},
    )
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (scope, "u1"))


def test_channel_is_described_and_checked(qtbot, drivers, tmp_path):
    dialog = ChannelDialog(drivers.get("labcontrol.modbus_tcp"), None, frozenset())
    qtbot.addWidget(dialog)
    dialog.show()
    fill_channel(qtbot, dialog)
    hints = [hint for hint in dialog.form.hints.values() if hint.text()]
    assert len(hints) == 8
    qtbot.waitUntil(lambda: all(h.height() >= h.heightForWidth(h.width()) for h in hints))
    dialog.grab().save(str(tmp_path / "channel.png"))
    choose(dialog.form.fields["table"], "coil")
    assert "只有 0 與 1" in dialog.message.text() and not dialog.ok_button.isEnabled()
    choose(dialog.form.fields["table"], "input")
    dialog.kind.setCurrentIndex(dialog.kind.findText("類比輸出"))
    assert "只能讀取" in dialog.message.text() and not dialog.ok_button.isEnabled()
    dialog.kind.setCurrentIndex(dialog.kind.findText("類比輸入"))
    click(qtbot, dialog.ok_button)
    assert dialog.channel.settings == {
        "table": "input",
        "address": 100,
        "scale": 0.1,
        "unit": "degC",
    }


def test_from_the_editor_to_a_running_model(
    window,  # noqa: F811
    qtbot,
    drivers,
    server,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)

    def channel(dialog):
        fill_channel(qtbot, dialog)
        dialog.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ChannelDialog, "exec", channel)
    editor = DeviceEditor(None, drivers, DeviceLibrary(tmp_path / "devices").add)
    qtbot.addWidget(editor)
    editor.show()
    write(qtbot, editor.name, "水槽的溫度")
    editor.kind.setCurrentIndex(editor.kind.findData("labcontrol.modbus_tcp"))
    assert "尚未實機驗證" in editor.kind.currentText()
    write(qtbot, editor.address.lineEdit(), f"{HOST}:{server.port}")
    click(qtbot, editor.add_button)
    assert editor.save_button.isEnabled(), editor.message.text()
    qtbot.wait(50)  # 等捲軸出現後重新排列
    editor.grab().save(str(tmp_path / "editor.png"))
    click(qtbot, editor.save_button)
    assert editor.result() == QDialog.DialogCode.Accepted

    assert window.open_file(save(tmp_path / "a.lcmodel", thermometer, stop_time="1000"))
    failures = []

    def act(dialog):
        try:
            select(dialog, "水槽的溫度")
            read(qtbot, dialog)
            assert dialog.connect_button.isEnabled(), dialog.message.text()
            dialog.grab().save(str(tmp_path / "connect.png"))
            click(qtbot, dialog.connect_button)
        except BaseException as error:
            failures.append(error)
            dialog.reject()

    set_up(qtbot, window, act)
    if failures:
        raise failures[0]
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert bar.connection.status.error is None
    window.run_action.trigger()
    execution = window._execution
    qtbot.waitUntil(lambda: execution.status.time > 0.3, timeout=WAIT)
    window.grab().save(str(tmp_path / "running.png"))
    server.stop()
    qtbot.waitUntil(lambda: execution.status.state is RunState.FAILED, timeout=WAIT)
    assert "連線中斷" in str(execution.status.error)
    (series,) = execution.simulation.result["示波器"].series
    assert len(series.values) > 10
    assert list(series.values) == pytest.approx([25.3 + 273.15] * len(series.values), abs=1e-9)
