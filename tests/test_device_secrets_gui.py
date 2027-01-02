"""在「連接裝置」輸入驅動需要的金鑰：由模擬的韌體檢查，金鑰不存檔也不出現在訊息中。"""

from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QInputDialog, QLineEdit, QMessageBox
from test_calibration_gui import EXEC
from test_device_gui import (  # noqa: F401
    LEFT,
    LIMITS,
    click,
    enter,
    loop,
    needs,
    set_up,
    window,
)
from test_device_manager import write
from test_lockstep import pi_loop
from test_main_window import WAIT, errors, save  # noqa: F401

from labcontrol.apps.board import BoardChoice
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.engine.compiler import compile_model
from labcontrol.gui import device_dialog
from labcontrol.gui.board_dialog import BoardDialog
from labcontrol.gui.device_dialog import DeviceDialog
from labcontrol.io.authentication import Key
from labcontrol.io.client import Client
from labcontrol.io.device import Device, Reading, Watchdog
from labcontrol.io.deviceconfig import DeviceConfig
from labcontrol.io.drivers import Driver, DriverRegistry, Secret, Target
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

TEXT = "test-only-key-0123456789"  # 只用於測試
WRONG = "test-only-key-012345678X"


class KeyedDevice(Device):
    """使用金鑰的裝置，和之後的網路驅動相同，但直接接到模擬的韌體。"""

    watchdog = Watchdog("模擬的韌體", 60.0)
    firmware: SimulatedFirmware

    def __init__(self, name, key, timeout):
        self.client = Client(Loopback(self.firmware), timeout=timeout, key=key)
        count = self.client.open().channels
        channels = [self.client.describe(n) for n in range(count)]
        super().__init__(name, channels, timeout=timeout)
        self.numbers = {channel.name: n for n, channel in enumerate(channels)}

    def _open(self, channels, fallback):
        self.client.open()
        values, limit = (
            ({}, 1.0) if fallback is None else (fallback.values, fallback.command_timeout)
        )
        self.client.setup(
            limit + 0.25, {self.numbers[c.name]: values.get(c.name, 0) for c in channels}
        )

    def _read(self, channels):
        time, values = self.client.read(self.numbers[c.name] for c in channels)
        return Reading({c.name: v for c, v in zip(channels, values, strict=True)}, time)

    def _write(self, values):
        self.client.write({self.numbers[name]: value for name, value in values.items()})

    def _controller(self):
        return self.client.controller()

    def _close(self):
        pass


class KeyedDriver(Driver):
    type_id, name, device = "sample.keyed", "網路控制板", KeyedDevice
    secrets = (Secret("key", "金鑰"), Secret("note", "通行碼", required=False))
    received = None

    def targets(self):
        return (Target("10.0.0.5"),)

    def _create(self, setup):
        type(self).received = dict(setup.secrets)
        return KeyedDevice(f"控制板（{setup.address}）", Key(setup.secrets["key"]), setup.timeout)


VARIABLE = KeyedDriver.secrets[0].variable(KeyedDriver.type_id)


@pytest.fixture
def firmware(monkeypatch):
    monkeypatch.delenv(VARIABLE, raising=False)
    KeyedDevice.firmware = SimulatedFirmware(key=Key(TEXT))
    KeyedDriver.received = None
    return KeyedDevice.firmware


@pytest.fixture
def drivers(firmware):
    registry = DriverRegistry()
    registry.register(KeyedDriver)
    return registry


@pytest.fixture
def library(tmp_path):
    return DeviceLibrary(tmp_path / "devices")


@pytest.fixture
def dialog(qtbot, drivers, library, tmp_path):
    return show(qtbot, drivers, library)


def show(qtbot, drivers, library, setup=None):
    model = Model(load_library())
    loop(model)
    found = needs(compile_model(model))
    made = DeviceDialog(found, setup, drivers=drivers, library=library)
    qtbot.addWidget(made)
    made.show()
    return made


def agree(qtbot, window):  # noqa: F811
    """按「啟用輸出」並同意。"""

    def respond():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        (button,) = (b for b in box.buttons() if b.text() == "啟用輸出")
        qtbot.mouseClick(button, LEFT)

    button = window.device_bar.output_button
    qtbot.waitUntil(button.isEnabled, timeout=WAIT)
    QTimer.singleShot(0, respond)
    with patch.object(QMessageBox, "exec", EXEC):
        click(qtbot, button)
    qtbot.waitUntil(lambda: "輸出啟用" in window.device_bar.output.text(), timeout=WAIT)


def select(dialog, text):
    kind = dialog.sources.kind
    kind.setCurrentIndex(next(n for n in range(kind.count()) if text in kind.itemText(n)))


def read(qtbot, dialog):
    click(qtbot, dialog.sources.read_button)
    qtbot.waitUntil(lambda: dialog.sources._reading is None, timeout=WAIT)


def choose(qtbot, dialog, key):
    select(dialog, "網路控制板")
    dialog.sources.address.setEditText("10.0.0.5")
    write(qtbot, dialog.sources.secrets["key"], key)


def test_wrong_key_is_explained_and_the_right_one_works(qtbot, dialog):
    assert dialog.sources.secrets == {}  # 模擬裝置不需要
    choose(qtbot, dialog, WRONG)
    box = dialog.sources.secrets["key"]
    assert box.echoMode() is QLineEdit.EchoMode.Password and box.isVisible()
    assert WRONG not in box.displayText() and VARIABLE in box.placeholderText()
    read(qtbot, dialog)
    assert "不接受這個金鑰" in dialog.message.text() and WRONG not in dialog.message.text()
    assert not dialog.connect_button.isEnabled()

    write(qtbot, box, TEXT)
    assert "還沒有讀取" in dialog.message.text()
    read(qtbot, dialog)
    enter(dialog, AO0=LIMITS["AO0"])
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert KeyedDriver.received == {"key": TEXT}  # 沒有填寫的項目不傳
    assert TEXT not in repr(dialog.setup)

    write(qtbot, box, WRONG)  # 改過金鑰後須重新讀取
    assert dialog.sources.device is None and not dialog.connect_button.isEnabled()


def test_missing_or_unusable_key(qtbot, dialog):
    select(dialog, "網路控制板")
    dialog.sources.address.setEditText("10.0.0.5")
    read(qtbot, dialog)
    assert "需要金鑰" in dialog.message.text() and VARIABLE in dialog.message.text()
    write(qtbot, dialog.sources.secrets["key"], "hunter2")
    read(qtbot, dialog)
    assert "長度是 7 個字元" in dialog.message.text() and "hunter2" not in dialog.message.text()


def test_environment_variable_is_used_when_blank(qtbot, dialog, monkeypatch):
    monkeypatch.setenv(VARIABLE, TEXT)
    select(dialog, "網路控制板")
    dialog.sources.address.setEditText("10.0.0.5")
    read(qtbot, dialog)
    assert dialog.sources.device is not None


def test_key_is_not_kept_for_another_driver(qtbot, dialog):
    choose(qtbot, dialog, TEXT)
    select(dialog, "模擬裝置")
    assert dialog.sources.secrets == {} and dialog.sources.given_secrets == {}
    select(dialog, "網路控制板")
    assert dialog.sources.secrets["key"].text() == ""


def test_saved_device_asks_for_the_key_and_never_stores_it(
    qtbot, dialog, drivers, library, monkeypatch
):
    choose(qtbot, dialog, TEXT)
    read(qtbot, dialog)
    monkeypatch.setattr(
        QInputDialog, "exec", lambda self: self.setTextValue("水槽") or self.DialogCode.Accepted
    )
    click(qtbot, dialog.save_button)
    (saved,) = library.devices
    assert saved.config == DeviceConfig("水槽", "sample.keyed", "10.0.0.5", saved.config.timeout)
    assert dialog.sources.device is not None  # 存檔後不必重新輸入

    again = show(qtbot, drivers, library)
    select(again, "水槽")
    write(qtbot, again.sources.secrets["key"], TEXT)
    read(qtbot, again)
    assert again.sources.device is not None
    for path in library.folder.rglob("*"):
        assert path.is_dir() or TEXT.encode() not in path.read_bytes()

    later = show(qtbot, drivers, library, again.setup)  # 重新開啟時沿用讀取過的裝置
    assert later.sources.secrets["key"].text() == "" and later.sources.device is not None


def test_whole_flow_with_the_mouse(
    window,  # noqa: F811
    qtbot,
    firmware,
    drivers,
    tmp_path,
    monkeypatch,
):
    """讀取通道、連線、啟用並輸出；使用中時，沒有金鑰的程式不能改變輸出。"""
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))

    def act(dialog):
        choose(qtbot, dialog, TEXT)
        read(qtbot, dialog)
        enter(dialog, AO0=LIMITS["AO0"])
        assert dialog.connect_button.isEnabled(), dialog.message.text()
        click(qtbot, dialog.connect_button)

    failures = []

    def run(dialog):
        try:
            act(dialog)
        except BaseException as error:
            failures.append(error)
            dialog.reject()

    set_up(qtbot, window, run)
    if failures:
        raise failures[0]
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert firmware.outputs == {"AO0": 0.5}
    firmware.inputs["AI0"] = 1.5
    window.run_action.trigger()
    agree(qtbot, window)
    qtbot.waitUntil(lambda: firmware.outputs["AO0"] == 2.0, timeout=WAIT)

    intruder = Client(Loopback(firmware), timeout=0.2, key=Key(WRONG))
    with pytest.raises(Exception, match="不接受這個金鑰"):
        intruder.open()
    assert firmware.outputs["AO0"] == 2.0 and "輸出啟用" in bar.output.text()
    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: firmware.outputs["AO0"] == 0.5, timeout=WAIT)


@pytest.mark.parametrize("key", [TEXT, WRONG])
def test_controller_on_the_board_uses_the_key(qtbot, drivers, key):
    """「由控制板計算控制器」沒有讀取通道的步驟，按「連接」時才使用金鑰。"""
    dialog = BoardDialog(pi_loop()[0], SimulationSettings(), BoardChoice(), drivers=drivers)
    qtbot.addWidget(dialog)
    dialog.show()
    choose(qtbot, dialog, key)
    click(qtbot, dialog.connect_button)
    qtbot.waitUntil(lambda: not dialog.link.connecting, timeout=WAIT)
    assert (dialog.link.device is not None) == (key == TEXT)
