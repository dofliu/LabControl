"""以圖形介面使用 NI-DAQmx 驅動：裝置管理的設定、擷取精靈與模型的輸出。原廠驅動是替身。"""

import math

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("nidaqmx")

from ni_runtime import Hardware, Runtime, install
from PySide6.QtWidgets import QApplication
from test_acquire_gui import click, finished, select, tick, write
from test_device_gui import LIMITS, enter, loop, set_up, window  # noqa: F401
from test_device_secrets_gui import agree, read
from test_main_window import WAIT, errors, save  # noqa: F401
from test_ni_daq_output import RealTime, card

from labcontrol.analysis.spectrum import find_tones
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.gui import device_dialog
from labcontrol.gui.acquire_dialog import AcquireDialog
from labcontrol.gui.device_editor import DeviceEditor
from labcontrol.io.deviceconfig import DeviceConfig, create_device
from labcontrol.io.drivers import DriverRegistry
from labcontrol.io.ni_daq import NiDriver


class Advancing(Runtime):
    """每次查詢可以取回幾筆時，時間前進 0.05 秒。"""

    def get_read_attribute_uint32(self, handle, attribute):
        if attribute == 0x1223:
            self.now += 0.05
        return super().get_read_attribute_uint32(handle, attribute)


@pytest.fixture
def ni(monkeypatch):
    found = install(monkeypatch, Advancing(Dev1=Hardware("USB-6009", simulated=True)))
    found.devices["Dev1"].signals["ai0"] = lambda t: 3 * math.sin(2 * math.pi * 50 * t)
    return found


@pytest.fixture
def drivers(ni):
    registry = DriverRegistry()
    registry.register(NiDriver)
    return registry


def test_from_the_wizard_to_the_spectrum(qtbot, drivers, tmp_path, ni):
    dialog = AcquireDialog(drivers=drivers, library=DeviceLibrary(tmp_path))
    qtbot.addWidget(dialog)
    dialog.show()
    select(dialog.sources.kind, "NI 擷取裝置")
    qtbot.waitUntil(lambda: dialog.sources.address.count() == 1)
    dialog.sources.address.setCurrentIndex(0)
    click(qtbot, dialog.sources.read_button)
    qtbot.waitUntil(lambda: dialog.channels.count() == 8)  # 差動；數位不能連續擷取
    assert "-10 到 10 V" in dialog.channels.item(0).text()
    tick(qtbot, dialog, "AI1")
    write(qtbot, dialog, "count", "1000")
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    QApplication.processEvents()
    dialog.grab().save(str(tmp_path / "wizard.png"))
    click(qtbot, dialog.add_button)
    voltage, other = dialog.variables
    assert find_tones(voltage, 1).frequency.values[0] == pytest.approx(50, rel=1e-6)
    assert not other.values.any()
    assert not ni.tasks


def test_settings_are_offered_by_the_device_manager(qtbot, drivers, tmp_path):
    saved = []
    editor = DeviceEditor(DeviceConfig("擷取卡", NiDriver.type_id, "Dev1"), drivers, saved.append)
    qtbot.addWidget(editor)
    editor.show()
    wiring = editor.form.fields["wiring"]
    wiring.setCurrentIndex(wiring.findText("單端，以裝置的接地為參考"))
    editor.form.fields["largest"].setText("5")
    QApplication.processEvents()
    editor.grab().save(str(tmp_path / "editor.png"))
    click(qtbot, editor.save_button)
    (config,) = saved
    device = create_device(config, NiDriver())
    assert [c.name for c in device.channels if c.name.startswith("AI")] == [
        f"AI{n}" for n in range(16)
    ]
    assert device.channels[0].maximum == 5


def fill(qtbot, dialog):
    select(dialog.sources.kind, "NI 擷取裝置")
    qtbot.waitUntil(lambda: dialog.sources.address.count() == 1, timeout=WAIT)
    dialog.sources.address.setCurrentIndex(0)
    read(qtbot, dialog)


def test_model_output_is_stopped_by_the_computer_or_the_watchdog(
    window, qtbot, drivers, monkeypatch, tmp_path  # noqa: F811
):
    live = install(monkeypatch, RealTime(Dev1=card()))
    hardware = live.devices["Dev1"]
    hardware.signals["ai0"] = lambda t: 1.5
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    failures = []

    def act(dialog):
        try:
            fill(qtbot, dialog)
            enter(dialog, AO0=LIMITS["AO0"])
            assert "裝置的看門狗（尚未實機驗證）" in dialog.watchdog.text()
            QApplication.processEvents()
            dialog.grab().save(str(tmp_path / "output.png"))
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
    assert hardware.levels == {"ao0": 0.5}
    window.run_action.trigger()
    agree(qtbot, window)
    qtbot.waitUntil(lambda: hardware.levels["ao0"] == 2.0, timeout=WAIT)
    click(qtbot, bar.stop_button)
    qtbot.waitUntil(lambda: hardware.levels["ao0"] == 0.5, timeout=WAIT)
    qtbot.wait(1000)  # 緊急停止之後不再送出命令，裝置也不可因此鎖定
    assert not hardware.expired
    window.grab().save(str(tmp_path / "stopped.png"))


def test_missing_watchdog_is_explained_before_connecting(
    window, qtbot, drivers, monkeypatch, tmp_path  # noqa: F811
):
    install(monkeypatch, RealTime(Dev1=card(guards="")))
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    assert window.open_file(save(tmp_path / "a.lcmodel", loop, stop_time="1000"))
    found = []

    def act(dialog):
        try:
            fill(qtbot, dialog)
            enter(dialog, AO0=LIMITS["AO0"])
            QApplication.processEvents()
            dialog.grab().save(str(tmp_path / "refused.png"))
            found.extend([dialog.connect_button.isEnabled(), dialog.message.text()])
        finally:
            dialog.reject()

    set_up(qtbot, window, act)
    enabled, text = found
    assert not enabled and "類比輸出沒有可以使用的看門狗" in text and "只讀取" in text
