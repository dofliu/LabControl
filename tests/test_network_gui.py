"""在「連接裝置」與「裝置管理」使用網路驅動：由本機的 socket 和模擬的韌體通訊。"""

import pytest

pytest.importorskip("PySide6")

from network_board import TEXT, NetworkBoard
from PySide6.QtWidgets import QDialog
from test_device_gui import LIMITS, click, enter, loop, set_up, window  # noqa: F401
from test_device_manager import write
from test_device_secrets_gui import agree, read, select, show
from test_lockstep import pi_loop
from test_main_window import WAIT, errors, save  # noqa: F401
from test_node import Running

from labcontrol.apps.board import BoardChoice
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.gui import device_dialog
from labcontrol.gui.board_dialog import BoardDialog
from labcontrol.gui.device_editor import DeviceEditor
from labcontrol.io.device import Device
from labcontrol.io.drivers import Driver, DriverRegistry, Target
from labcontrol.io.network import TcpDriver, UdpDriver
from labcontrol.io.simulated import SimulatedDevice

NAMES = {"tcp": "網路控制板（TCP）", "udp": "網路控制板（UDP）"}


class Ports(Driver):
    """可以列出位置的驅動，代替序列埠，因此不使用測試電腦的連接埠。"""

    type_id, name, device, place = "sample.ports", "連接埠控制板", Device, "連接埠"

    def targets(self):
        return (Target("COM3"),)

    def _identify(self, address, timeout):
        raise AssertionError("不可自動連線")


@pytest.fixture
def drivers(monkeypatch):
    for name in ("LABCONTROL_TCP_KEY", "LABCONTROL_UDP_KEY"):
        monkeypatch.delenv(name, raising=False)
    registry = DriverRegistry()
    for driver in (Ports, TcpDriver, UdpDriver):
        registry.register(driver)
    return registry


@pytest.fixture(params=["tcp", "udp"])
def board(request):
    made = NetworkBoard(request.param)
    yield made
    made.unplug()


@pytest.fixture
def library(tmp_path):
    return DeviceLibrary(tmp_path / "devices")


def test_fields_follow_the_driver(qtbot, drivers, library):
    dialog = show(qtbot, drivers, library)
    sources = dialog.sources
    hint = sources.address.lineEdit().placeholderText
    select(dialog, "連接埠控制板")
    assert sources._place_label.text() == "連接埠" and sources.list_button.isVisible()
    qtbot.waitUntil(lambda: sources.address.count() == 1, timeout=WAIT)
    select(dialog, "TCP")
    assert sources._place_label.text() == "位址" == sources.address.accessibleName()
    assert hint() == "輸入位址，例如 192.168.1.50"
    assert not sources.list_button.isVisible() and sources.address.count() == 0
    assert "還沒有輸入控制板的位址" in dialog.message.text()
    assert not sources.read_button.isEnabled()
    sources.address.setEditText("192.168.5")
    write(qtbot, sources.secrets["key"], TEXT)
    assert "還沒有讀取" in dialog.message.text()
    read(qtbot, dialog)
    assert "不是正確的 IP 位址" in dialog.message.text()
    select(dialog, "連接埠控制板")
    assert hint() == "選擇或輸入連接埠" and sources.list_button.isVisible()


def test_whole_flow_with_the_mouse(window, qtbot, board, drivers, tmp_path, monkeypatch):  # noqa: F811
    """讀取通道、連線、啟用、輸出與緊急停止；控制板中斷後說明原因。"""
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    failures = []

    def act(dialog):
        try:
            select(dialog, NAMES[board.kind])
            write(qtbot, dialog.sources.address.lineEdit(), board.address)
            write(qtbot, dialog.sources.secrets["key"], TEXT)
            read(qtbot, dialog)
            enter(dialog, AO0=LIMITS["AO0"])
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
    assert board.firmware.outputs == {"AO0": 0.5}
    board.firmware.inputs["AI0"] = 1.5
    window.run_action.trigger()
    agree(qtbot, window)
    qtbot.waitUntil(lambda: board.firmware.outputs["AO0"] == 2.0, timeout=WAIT)
    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: board.firmware.outputs["AO0"] == 0.5, timeout=WAIT)


def test_remote_node_with_the_mouse(window, qtbot, drivers, tmp_path, monkeypatch):  # noqa: F811
    """以相同的驅動連接遠端節點：標示由節點保護，輸出與緊急停止送到節點的裝置。"""
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    local = SimulatedDevice("實驗台")
    local.set_input("AI0", 1.5)
    running = Running(local, outputs=["AO0"])
    failures = []

    def act(dialog):
        try:
            select(dialog, NAMES["tcp"])
            write(qtbot, dialog.sources.address.lineEdit(), running.address)
            write(qtbot, dialog.sources.secrets["key"], TEXT)
            read(qtbot, dialog)
            enter(dialog, AO0=LIMITS["AO0"])
            assert "由遠端節點送出安全值" in dialog.watchdog.text()
            click(qtbot, dialog.connect_button)
        except BaseException as error:
            failures.append(error)
            dialog.reject()

    try:
        set_up(qtbot, window, act)
        if failures:
            raise failures[0]
        bar = window.device_bar
        qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
        assert local.output("AO0") == 0.5
        window.run_action.trigger()
        agree(qtbot, window)
        qtbot.waitUntil(lambda: local.output("AO0") == 2.0, timeout=WAIT)
        click(qtbot, bar.stop_button)
        qtbot.waitUntil(lambda: local.output("AO0") == 0.5, timeout=WAIT)
    finally:
        running.end()


def test_device_manager_checks_the_address(qtbot, drivers):
    saved = []
    editor = DeviceEditor(None, drivers, saved.append)
    qtbot.addWidget(editor)
    editor.show()
    editor.name.setText("水槽")
    editor.kind.setCurrentIndex(editor.kind.findData("labcontrol.udp"))
    assert not editor.list_button.isVisible()
    assert "192.168.1.50" in editor.address.lineEdit().placeholderText()
    write(qtbot, editor.address.lineEdit(), "http://10.0.0.5")
    assert "通訊方式" in editor.message.text() and not editor.save_button.isEnabled()
    write(qtbot, editor.address.lineEdit(), "10.0.0.5:99")
    click(qtbot, editor.save_button)
    assert editor.result() == QDialog.DialogCode.Accepted and saved[0].address == "10.0.0.5:99"
    editor.kind.setCurrentIndex(editor.kind.findData("sample.ports"))
    assert not editor.list_button.isHidden()


def test_controller_on_the_board(qtbot, drivers, board):
    dialog = BoardDialog(pi_loop()[0], SimulationSettings(), BoardChoice(), drivers=drivers)
    qtbot.addWidget(dialog)
    dialog.show()
    select(dialog, NAMES[board.kind])
    assert "還沒有輸入控制板的位址" in dialog.message.text()
    write(qtbot, dialog.sources.address.lineEdit(), board.address)
    write(qtbot, dialog.sources.secrets["key"], TEXT)
    click(qtbot, dialog.connect_button)
    qtbot.waitUntil(lambda: not dialog.link.connecting, timeout=WAIT)
    assert dialog.link.device is not None
    dialog.link.device.close()
