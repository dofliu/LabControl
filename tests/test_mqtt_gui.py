"""以圖形介面使用 MQTT：在「裝置管理」填寫通道，再由「連接裝置」連線並執行模型。"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import HOST, RunningBroker, Sensor
from PySide6.QtWidgets import QComboBox, QDialog
from test_device_gui import click, set_up, window  # noqa: F401
from test_device_manager import write
from test_device_secrets_gui import read, select
from test_main_window import WAIT, errors, save  # noqa: F401

from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.engine.execution import RunState
from labcontrol.gui import device_dialog
from labcontrol.gui.device_editor import ChannelDialog, DeviceEditor
from labcontrol.io.drivers import DriverRegistry
from labcontrol.io.mqtt import MqttDriver
from labcontrol.io.network import TcpDriver


@pytest.fixture
def drivers(monkeypatch):
    monkeypatch.delenv("LABCONTROL_MQTT_PASSWORD", raising=False)
    registry = DriverRegistry()
    for driver in (TcpDriver, MqttDriver):
        registry.register(driver)
    return registry


@pytest.fixture
def sensor():
    broker = RunningBroker()
    made = Sensor(broker.port)
    made.port = broker.port
    yield made
    made.close()
    broker.stop()


def fill_channel(qtbot, dialog):
    write(qtbot, dialog.name, "T1")
    write(qtbot, dialog.unit, "K")
    write(qtbot, dialog.low, "200")
    write(qtbot, dialog.high, "500")
    assert "主題" in dialog.message.text() and not dialog.ok_button.isEnabled()
    write(qtbot, dialog.form.fields["topic"], "lab/#")
    assert "萬用字元" in dialog.message.text() and not dialog.ok_button.isEnabled()
    write(qtbot, dialog.form.fields["topic"], "lab/tank")
    write(qtbot, dialog.form.fields["field"], "temperature")
    write(qtbot, dialog.form.fields["unit"], "degC")
    assert dialog.ok_button.isEnabled(), dialog.message.text()


def fill_device(qtbot, editor, address):
    write(qtbot, editor.name, "水槽的感測器")
    editor.kind.setCurrentIndex(editor.kind.findData("labcontrol.mqtt"))
    write(qtbot, editor.address.lineEdit(), address)
    write(qtbot, editor.form.fields["max_age"], "0.5")


def thermometer(model):
    source = model.add(
        "labcontrol.hardware.value_input",
        "溫度",
        {"channel": "T1", "unit": "K", "minimum": 250.0, "maximum": 400.0, "period": 0.02},
    )
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (scope, "u1"))


def test_channel_is_described_and_checked(qtbot, drivers):
    dialog = ChannelDialog(drivers.get("labcontrol.mqtt"), None, frozenset())
    qtbot.addWidget(dialog)
    dialog.show()
    fill_channel(qtbot, dialog)
    kind = dialog.findChild(QComboBox)
    kind.setCurrentIndex(kind.findText("類比輸出"))
    assert "只能讀取" in dialog.message.text() and not dialog.ok_button.isEnabled()
    kind.setCurrentIndex(kind.findText("類比輸入"))
    click(qtbot, dialog.ok_button)
    assert dialog.channel.settings == {
        "topic": "lab/tank", "field": "temperature", "unit": "degC"
    }


def test_from_the_editor_to_a_running_model(
    window, qtbot, drivers, sensor, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)

    def channel(dialog):
        fill_channel(qtbot, dialog)
        dialog.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ChannelDialog, "exec", channel)
    library = DeviceLibrary(tmp_path / "devices")
    for name in ("甲", "乙"):  # 同一個代理伺服器可以有多個設定
        editor = DeviceEditor(None, drivers, library.add)
        qtbot.addWidget(editor)
        editor.show()
        fill_device(qtbot, editor, f"{HOST}:{sensor.port}")
        write(qtbot, editor.name, name)
        click(qtbot, editor.add_button)
        assert editor.save_button.isEnabled(), editor.message.text()
        click(qtbot, editor.save_button)
        assert editor.result() == QDialog.DialogCode.Accepted

    sensor.repeat("lab/tank", '{"temperature": 25}')
    assert window.open_file(save(tmp_path / "a.lcmodel", thermometer, stop_time="1000"))
    failures = []

    def act(dialog):
        try:
            kinds = [dialog.sources.kind.itemText(n) for n in range(dialog.sources.kind.count())]
            assert any("TCP" in kind for kind in kinds)
            assert not any("MQTT" in kind for kind in kinds)  # 沒有設定時不能只由位址使用
            select(dialog, "乙")
            other = dialog.sources.place
            select(dialog, "甲")
            assert dialog.sources.place != other  # 相同的代理伺服器不視為同一個裝置
            read(qtbot, dialog)
            assert dialog.connect_button.isEnabled(), dialog.message.text()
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
    sensor.quiet()
    qtbot.waitUntil(lambda: execution.status.state is RunState.FAILED, timeout=WAIT)
    assert "沒有新的訊息" in str(execution.status.error)
