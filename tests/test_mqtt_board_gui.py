"""以圖形介面使用 MQTT 的控制板：在「裝置管理」建立設定，連線、啟用輸出與緊急停止。"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import HOST, RunningBroker
from network_board import TEXT
from paho.mqtt.client import Client as Paho
from paho.mqtt.enums import CallbackAPIVersion
from PySide6.QtWidgets import QDialog
from test_device_gui import LIMITS, click, enter, loop, set_up, window  # noqa: F401
from test_device_manager import write
from test_device_secrets_gui import agree, read, select, show
from test_main_window import WAIT, errors, save  # noqa: F401

from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.gui import device_dialog
from labcontrol.gui.device_editor import DeviceEditor
from labcontrol.io.authentication import Key
from labcontrol.io.drivers import DriverRegistry
from labcontrol.io.mqtt_board import MqttBoardDriver
from labcontrol.io.network import TcpDriver
from labcontrol.io.protocol import Decoder
from labcontrol.io.simulated_firmware import SimulatedFirmware


class PythonBoard:
    """以參考實作回應主題上的要求；和 C++ 的韌體分開實作。"""

    def __init__(self, port, topic):
        self.firmware = SimulatedFirmware(key=Key(TEXT))
        self._client = client = Paho(CallbackAPIVersion.VERSION2)

        def received(_, __, message):
            self.firmware._decoder = Decoder(sealed=True)  # 每個訊息是完整的封包
            if reply := self.firmware.receive(message.payload):
                client.publish(message.topic.replace("/request/", "/reply/"), reply)

        client.on_message = received
        client.connect(HOST, port)
        client.subscribe(f"{topic}/request/+")
        client.loop_start()

    def close(self):
        self._client.disconnect()
        self._client.loop_stop()


@pytest.fixture
def boards():
    broker = RunningBroker()
    made = [PythonBoard(broker.port, f"lab/board{n}") for n in (1, 2)]
    made[0].port = broker.port
    yield made
    for board in made:
        board.close()
    broker.stop()


@pytest.fixture
def drivers(monkeypatch):
    for name in ("KEY", "PASSWORD"):
        monkeypatch.delenv(f"LABCONTROL_MQTT_BOARD_{name}", raising=False)
    registry = DriverRegistry()
    for driver in (TcpDriver, MqttBoardDriver):
        registry.register(driver)
    return registry


def create(qtbot, drivers, library, name, address, topic):
    editor = DeviceEditor(None, drivers, library.add)
    qtbot.addWidget(editor)
    editor.show()
    write(qtbot, editor.name, name)
    editor.kind.setCurrentIndex(editor.kind.findData("labcontrol.mqtt_board"))
    write(qtbot, editor.address.lineEdit(), address)
    assert "控制板的主題" in editor.message.text() and not editor.save_button.isEnabled()
    write(qtbot, editor.form.fields["topic"], "lab/#")
    assert "不合規定" in editor.message.text() and not editor.save_button.isEnabled()
    write(qtbot, editor.form.fields["topic"], topic)
    assert editor.save_button.isEnabled(), editor.message.text()
    click(qtbot, editor.save_button)
    assert editor.result() == QDialog.DialogCode.Accepted


def test_from_the_editor_to_the_emergency_stop(
    window, qtbot, drivers, boards, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    library = DeviceLibrary(tmp_path / "devices")
    create(qtbot, drivers, library, "甲", f"{HOST}:{boards[0].port}", "lab/board1")
    assert TEXT not in "".join(p.read_text("utf-8") for p in (tmp_path / "devices").iterdir())
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    failures = []

    def act(dialog):
        try:
            kinds = [dialog.sources.kind.itemText(n) for n in range(dialog.sources.kind.count())]
            assert not any("MQTT" in kind for kind in kinds)  # 沒有主題時不能只由位址使用
            select(dialog, "甲")
            write(qtbot, dialog.sources.secrets["key"], TEXT)
            read(qtbot, dialog)
            enter(dialog, AO0=LIMITS["AO0"])
            assert "控制板的韌體" in dialog.watchdog.text()
            assert dialog.connect_button.isEnabled(), dialog.message.text()
            click(qtbot, dialog.connect_button)
        except BaseException as error:
            failures.append(error)
            dialog.reject()

    set_up(qtbot, window, act)
    if failures:
        raise failures[0]
    bar, firmware = window.device_bar, boards[0].firmware
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert firmware.outputs == {"AO0": 0.5}
    firmware.inputs["AI0"] = 1.5
    window.run_action.trigger()
    agree(qtbot, window)
    qtbot.waitUntil(lambda: firmware.outputs["AO0"] == 2.0, timeout=WAIT)
    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: firmware.outputs["AO0"] == 0.5, timeout=WAIT)
    assert boards[1].firmware.outputs == {}


def test_boards_on_one_broker_are_different_devices(qtbot, drivers, boards, tmp_path):
    library = DeviceLibrary(tmp_path / "devices")
    address = f"{HOST}:{boards[0].port}"
    for name, topic in (("甲", "lab/board1"), ("乙", "lab/board2"), ("丙", "lab/board2")):
        create(qtbot, drivers, library, name, address, topic)
    dialog = show(qtbot, drivers, library)
    click(qtbot, dialog.add_button)
    places = {}
    for name in "甲乙丙":
        select(dialog, name)
        places[name] = dialog.sources.place
    assert places["甲"] != places["乙"] == places["丙"]
    kind = dialog.slots[1].sources.kind
    kind.setCurrentIndex(next(n for n in range(kind.count()) if "乙" in kind.itemText(n)))
    for slot in dialog.slots:
        write(qtbot, slot.sources.secrets["key"], TEXT)
        click(qtbot, slot.sources.read_button)
        qtbot.waitUntil(lambda s=slot: s.sources._reading is None, timeout=WAIT)
    assert "是同一個" in dialog.message.text()
    select(dialog, "甲")
    write(qtbot, dialog.sources.secrets["key"], TEXT)
    read(qtbot, dialog)
    assert "是同一個" not in dialog.message.text()
