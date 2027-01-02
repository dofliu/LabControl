"""擷取精靈：以滑鼠走完選擇、擷取、觸發、加入工作區、頻譜分析與匯出。只使用模擬裝置。"""

import math
import re
import time
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
from test_main_window import errors  # noqa: F401

from labcontrol.analysis.spectrum import find_tones
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.acquire_tool import Capture, acquirable, chart_of, practise
from labcontrol.apps.acquired import acquired_variables
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.apps.export import ExportError, write_samples
from labcontrol.core.signals import EnumSpec
from labcontrol.gui.acquire_dialog import AcquireDialog
from labcontrol.gui.import_dialog import ImportDialog
from labcontrol.gui.spectrum_dialog import SpectrumDialog
from labcontrol.gui.workspace_window import WorkspaceWindow
from labcontrol.io.acquisition import Edge, Trigger
from labcontrol.io.calibration import Method, calibrate
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
)
from labcontrol.io.deviceconfig import DeviceConfig
from labcontrol.io.drivers import Driver, DriverRegistry, ListedChannel, SimulatedDriver, Target
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

LEFT = Qt.MouseButton.LeftButton
WAIT = 10_000
Button = QMessageBox.StandardButton


class BoardDevice(SimulatedDevice):
    """當成實機的替身：標示尚未實機驗證，位址決定行為。"""

    simulated = False


class NoClockDevice(BoardDevice):
    acquisition = None


class BoardDriver(Driver):
    type_id, name, device = "sample.board", "擷取卡", BoardDevice
    made = []

    def targets(self):
        return (Target("A"), Target("B"))

    def _create(self, setup):
        kind = NoClockDevice if setup.address == "B" else BoardDevice
        found = kind(f"擷取卡（{setup.address}）", timeout=0.3)
        found.set_input("AI0", lambda t: 2.5 + 2 * math.sin(2 * math.pi * 20 * t))
        self.made.append(found)
        return found


@pytest.fixture
def drivers():
    BoardDriver.made = []
    registry = DriverRegistry()
    registry.register(BoardDriver)
    return registry


@pytest.fixture
def opened(qtbot, drivers, tmp_path):
    def make(entries=None, library=None):
        dialog = AcquireDialog(
            entries, drivers=drivers, library=library or DeviceLibrary(tmp_path / "devices")
        )
        qtbot.addWidget(dialog)
        dialog.show()
        return dialog

    return make


def click(qtbot, button):
    assert button.isVisible() and button.isEnabled(), button.text()
    qtbot.mouseClick(button, LEFT)


def tick(qtbot, dialog, name):
    """以滑鼠按通道前面的方塊。"""
    items = [dialog.channels.item(i) for i in range(dialog.channels.count())]
    item = next(i for i in items if i.text().startswith(name))
    dialog.channels.scrollToItem(item)
    place = dialog.channels.visualItemRect(item)
    spot = place.topLeft()
    spot.setX(spot.x() + 10)
    spot.setY(place.center().y())
    qtbot.mouseClick(dialog.channels.viewport(), LEFT, pos=spot)


def write(qtbot, dialog, name, text):
    box = dialog.boxes[name]
    assert box.isVisible() and box.isEnabled(), name
    box.selectAll()
    qtbot.keyClick(box, Qt.Key.Key_Delete)
    qtbot.keyClicks(box, str(text))


def select(box, text):
    index = next(i for i in range(box.count()) if text in box.itemText(i))
    box.setCurrentIndex(index)


def finished(qtbot, dialog):
    qtbot.waitUntil(lambda: dialog._capture is None, timeout=WAIT)


def answer(monkeypatch, *buttons):
    """依序回答詢問，傳回問過的文字。"""
    asked, left = [], list(buttons)

    def reply(self, title, text, labels):
        asked.append(text)
        return left.pop(0)

    monkeypatch.setattr(AcquireDialog, "_ask", reply)
    return asked


# 完整的流程


def test_from_the_workspace_to_the_spectrum(qtbot, errors):  # noqa: F811
    """在工作區開啟精靈，擷取兩個通道並加入工作區，再以頻譜分析得到設定的頻率。"""
    window = WorkspaceWindow(lambda: None, lambda: None)
    qtbot.addWidget(window)
    window.show()
    problems = []

    def drive():
        dialog = QApplication.activeModalWidget()
        try:
            tick(qtbot, dialog, "AI2")
            write(qtbot, dialog, "rate", 3000)
            write(qtbot, dialog, "count", 1500)
            write(qtbot, dialog, "frequency", 123.4)
            click(qtbot, dialog.start_button)
            finished(qtbot, dialog)
            assert "取得 1500 筆" in dialog.status.text()
            click(qtbot, dialog.add_button)
        except BaseException as error:  # 對話框的迴圈中不可丟出例外
            problems.append(error)
            dialog._kept = True
            dialog.done(QDialog.DialogCode.Rejected)

    QTimer.singleShot(100, drive)
    window.acquire_action.trigger()
    assert not problems, problems
    assert not errors
    names = [v.name for v in window.workspace]
    assert names == ["模擬裝置_AI0", "模擬裝置_AI2"]
    variable = window.workspace["模擬裝置_AI0"]
    assert "模擬裝置" in variable.note and "3000.30003 Hz" in variable.note
    assert window._acquisition.texts["rate"] == "3000"
    tone = find_tones(variable, 1)
    assert tone.frequency.values[0] == pytest.approx(123.4, rel=1e-6)
    assert tone.amplitude.values[0] == pytest.approx(2.0, rel=1e-6)

    spectrum = SpectrumDialog(window.workspace.variables, variable)
    qtbot.addWidget(spectrum)
    spectrum.show()
    qtbot.waitUntil(lambda: not spectrum.busy, timeout=WAIT)
    texts = [spectrum.table.item(0, c).text() for c in range(spectrum.table.columnCount())]
    assert any(text.startswith("123.4") for text in texts), texts
    window.shut_down()


def test_live_plot_grows_and_stopping_keeps_the_data(qtbot, opened):
    dialog = opened()
    write(qtbot, dialog, "count", 100_000)
    click(qtbot, dialog.start_button)
    qtbot.waitUntil(lambda: dialog._drawn is not None, timeout=WAIT)
    first = len(dialog._drawn)
    assert not dialog._settings.isEnabled() and not dialog.add_button.isEnabled()
    qtbot.waitUntil(lambda: len(dialog._drawn) > first, timeout=WAIT)
    assert len(dialog.chart.items) == 1
    assert "擷取中" in dialog.status.text()
    click(qtbot, dialog.stop_button)
    finished(qtbot, dialog)
    kept = dialog._drawn
    assert first < len(kept) < 100_000
    assert "提早停止" in dialog.status.text()
    x, _ = dialog.chart.items[0].getOriginalDataset()
    assert x[-1] == pytest.approx(kept.time[-1])
    expected = 2.5 + 2 * np.sin(2 * np.pi * 50 * kept.time + _phase(kept))
    np.testing.assert_allclose(kept.values["AI0"], expected, atol=1e-6)
    click(qtbot, dialog.add_button)
    (variable,) = dialog.variables
    assert len(variable.values) == len(kept) and "提早停止" in variable.note


def _phase(samples):
    """開始擷取和連線的時刻相差不定，因此由資料求起始的相位。"""
    t, y = samples.time, samples.values["AI0"] - 2.5
    a = np.column_stack([np.sin(2 * np.pi * 50 * t), np.cos(2 * np.pi * 50 * t)])
    sine, cosine = np.linalg.lstsq(a, y, rcond=None)[0]
    return math.atan2(cosine, sine)


# 觸發


def test_trigger_by_mouse(qtbot, opened):
    dialog = opened()
    for name in ("trigger_channel", "level", "before", "wait"):
        box = dialog.boxes.get(name) or dialog.trigger_channel
        assert not box.isVisible()
    tick(qtbot, dialog, "DI0")
    select(dialog.edge, "上升")
    write(qtbot, dialog, "level", 3)
    write(qtbot, dialog, "before", 100)
    write(qtbot, dialog, "count", 400)
    write(qtbot, dialog, "frequency", 5)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    samples = dialog._drawn
    assert samples.complete and samples.before == 100
    assert samples.values["AI0"][99] < 3 <= samples.values["AI0"][100]
    assert samples.time[0] == pytest.approx(-0.1)
    select(dialog.trigger_channel, "DI0")  # 數位不需要準位
    assert not dialog.boxes["level"].isVisible() and dialog.boxes["before"].isVisible()
    dialog._kept = True
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    wave = dialog._drawn.values["DI0"]
    assert not wave[99] and wave[100]


def test_waiting_shows_the_range_and_can_be_stopped(qtbot, opened):
    dialog = opened()
    select(dialog.edge, "上升")
    write(qtbot, dialog, "level", 4.9)
    click(qtbot, dialog.start_button)
    qtbot.waitUntil(lambda: "之間" in dialog.status.text(), timeout=WAIT)
    qtbot.waitUntil(lambda: _range(dialog)[1] - _range(dialog)[0] > 3.9, timeout=WAIT)
    assert "等待觸發" in dialog.status.text()
    click(qtbot, dialog.stop_button)
    finished(qtbot, dialog)
    assert "還沒有觸發就停止" in dialog.status.text()
    assert not dialog.add_button.isEnabled() and not dialog.export_button.isEnabled()
    dialog.reject()  # 沒有資料，不必詢問
    assert not dialog.isVisible()


def _range(dialog):
    return tuple(map(float, re.search(r"在 (\S+) 到 (\S+) 之間", dialog.status.text()).groups()))


def test_waiting_has_a_limit(qtbot, opened):
    dialog = opened()
    select(dialog.edge, "下降")
    write(qtbot, dialog, "level", 0.1)
    write(qtbot, dialog, "wait", 0.2)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    assert "0.2 秒仍沒有觸發" in dialog.status.text() and "修正方式" in dialog.status.text()
    assert dialog.start_button.isEnabled()


def test_trigger_follows_the_chosen_channels(qtbot, opened):
    dialog = opened()
    tick(qtbot, dialog, "AI1")
    select(dialog.edge, "上升")
    select(dialog.trigger_channel, "AI1")
    tick(qtbot, dialog, "AI0")
    assert dialog.trigger_channel.currentData() == "AI1" and dialog.trigger_channel.count() == 1


# 不合規定的設定


@pytest.mark.parametrize(
    ("name", "text", "words"),
    [
        ("rate", "", "沒有填入取樣率"),
        ("rate", "abc", "不是數值"),
        ("rate", "0", "使用 0.01 到 100000 Hz"),
        ("rate", "nan", "超出可以使用的範圍"),
        ("count", "10.5", "不是整數"),
        ("count", "0", "1 以上的整數"),
        ("count", "30000000", "超過一次擷取的上限"),
        ("frequency", "-1", "不能是負值"),
        ("noise", "-1", "不能是負值"),
    ],
)
def test_wrong_settings_are_explained(qtbot, opened, name, text, words):
    dialog = opened()
    before = dialog.boxes[name].text()
    write(qtbot, dialog, name, text)
    assert words in dialog.message.text() and not dialog.start_button.isEnabled()
    write(qtbot, dialog, name, before)
    assert dialog.start_button.isEnabled()


def test_wrong_trigger_and_no_channel(qtbot, opened):
    dialog = opened()
    select(dialog.edge, "上升")
    write(qtbot, dialog, "level", 9)
    assert "不可能上升觸發" in dialog.message.text()
    tick(qtbot, dialog, "AI0")
    assert "還沒有選擇通道" in dialog.message.text() and not dialog.start_button.isEnabled()
    write(qtbot, dialog, "rate", 100_000)
    for name in ("AI0", "AI1", "AI2"):
        tick(qtbot, dialog, name)
    write(qtbot, dialog, "level", 2)
    assert "66666.7 Hz" in dialog.message.text()  # 多個通道共用合計的上限


# 實機的驅動（替身）


def read_board(qtbot, dialog, address):
    select(dialog.sources.kind, "擷取卡")
    dialog.sources.address.setEditText(address)
    assert not dialog.start_button.isEnabled()
    click(qtbot, dialog.sources.read_button)
    qtbot.waitUntil(lambda: dialog.sources.device is not None, timeout=WAIT)


def test_board_is_marked_and_never_selects_outputs(qtbot, opened, monkeypatch):
    chosen = []
    connect = SimulatedDevice.connect
    monkeypatch.setattr(
        SimulatedDevice, "connect", lambda self, *n, **k: chosen.append(n) or connect(self, *n, **k)
    )
    dialog = opened()
    read_board(qtbot, dialog, "A")
    chosen.clear()
    assert not dialog.boxes["frequency"].isVisible()
    texts = [dialog.channels.item(i).text() for i in range(dialog.channels.count())]
    assert texts and all("輸入" in text for text in texts)
    write(qtbot, dialog, "count", 200)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    assert chosen == [("AI0",)]
    assert "尚未實機驗證" in dialog.status.text()
    assert dialog.sources.device.state is DeviceState.CLOSED


def test_disconnection_keeps_the_data_and_allows_another_try(qtbot, opened, monkeypatch):
    dialog = opened()
    read_board(qtbot, dialog, "A")
    write(qtbot, dialog, "count", 100_000)
    device = dialog.sources.device
    click(qtbot, dialog.start_button)
    qtbot.waitUntil(lambda: dialog._drawn is not None, timeout=WAIT)
    device.unplug()
    finished(qtbot, dialog)
    assert "連線中斷" in dialog.status.text() and len(dialog._drawn) > 0
    assert dialog.add_button.isEnabled()
    device.plug()
    write(qtbot, dialog, "count", 50)
    asked = answer(monkeypatch, Button.Cancel, Button.Discard)
    kept = dialog._drawn
    click(qtbot, dialog.start_button)
    assert dialog._drawn is kept and dialog._capture is None  # 取消時資料仍在
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    assert len(asked) == 2 and dialog._drawn.complete


def test_device_without_a_clock_is_explained(qtbot, opened):
    dialog = opened()
    read_board(qtbot, dialog, "B")
    assert "不能以自己的時脈連續擷取" in dialog.message.text()
    assert dialog.channels.count() == 0 and not dialog.start_button.isEnabled()


def test_saved_device_uses_its_calibration_and_entries_return(qtbot, opened, tmp_path):
    library = DeviceLibrary(tmp_path / "devices")
    spec = ChannelSpec("P", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V")
    scale = calibrate(
        Method.TWO_POINT,
        [0, 5],
        [0, 1000],
        raw_unit="V",
        unit="Pa",
        day=date(2027, 1, 2),
        basis="計算產生",
    )
    channel = ListedChannel(spec, {"value": 2.0, "noise": 0.0})
    library.add(
        DeviceConfig(
            "壓力",
            SimulatedDriver.type_id,
            "simulated",
            channels=(channel,),
            calibrations={"P": scale},
        )
    )
    dialog = opened(library=library)
    select(dialog.sources.kind, "壓力")
    assert "0 到 1000 Pa" in dialog.channels.item(0).text()
    assert not dialog.boxes["frequency"].isVisible()  # 使用設定中的讀值
    write(qtbot, dialog, "count", 77)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    np.testing.assert_allclose(dialog._drawn.values["P"], 400.0)
    click(qtbot, dialog.add_button)
    assert dialog.variables[0].unit == "Pa"
    again = opened(dialog.entries, library)
    assert again.boxes["count"].text() == "77" and "壓力" in again.sources.kind.currentText()
    assert [c.name for c in again._chosen()] == ["P"] and again.start_button.isEnabled()


# 離開


def test_closing_asks_about_unsaved_data(qtbot, opened, monkeypatch):
    dialog = opened()
    write(qtbot, dialog, "count", 50)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    asked = answer(monkeypatch, Button.Cancel, Button.Discard)
    click(qtbot, dialog.close_button)
    assert dialog.isVisible() and "50 筆" in asked[0]
    dialog.close()  # 視窗右上角
    assert not dialog.isVisible() and len(asked) == 2


def test_closing_while_acquiring_waits_for_the_connection(qtbot, opened, monkeypatch):
    dialog = opened()
    asked = answer(monkeypatch, Button.Cancel, Button.Discard)
    write(qtbot, dialog, "count", 100_000)
    click(qtbot, dialog.start_button)
    qtbot.waitUntil(lambda: dialog._drawn is not None, timeout=WAIT)
    click(qtbot, dialog.close_button)
    finished(qtbot, dialog)
    assert dialog.isVisible() and asked and dialog.add_button.isEnabled()
    assert dialog.sources.device.state is DeviceState.CLOSED
    click(qtbot, dialog.close_button)
    assert not dialog.isVisible()


# 匯出


def test_export_and_import_again_gives_the_same_values(qtbot, opened, tmp_path, monkeypatch):
    dialog = opened()
    tick(qtbot, dialog, "DI0")
    select(dialog.edge, "上升")
    write(qtbot, dialog, "level", 2)
    write(qtbot, dialog, "before", 30)
    write(qtbot, dialog, "count", 300)
    write(qtbot, dialog, "rate", 3000)  # 間隔不能以十進位完整表示
    write(qtbot, dialog, "noise", 1)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    path = tmp_path / "擷取.csv"
    monkeypatch.setattr(AcquireDialog, "_choose_path", lambda self, *a: path)
    click(qtbot, dialog.export_button)
    qtbot.waitUntil(lambda: dialog._export is None, timeout=WAIT)
    assert "已匯出" in dialog.status.text()
    asked = answer(monkeypatch)
    dialog.reject()  # 已匯出，不再詢問
    assert not dialog.isVisible() and not asked

    wizard = ImportDialog(path)
    qtbot.addWidget(wizard)
    wizard.show()
    qtbot.waitUntil(lambda: wizard._job is None, timeout=WAIT)
    wizard.accept()
    analog, digital = wizard.variables
    original = dialog._drawn
    np.testing.assert_array_equal(analog.values, original.values["AI0"])
    np.testing.assert_array_equal(analog.time, original.time)
    np.testing.assert_array_equal(digital.values, original.values["DI0"])
    assert (analog.name, analog.unit) == ("模擬裝置_AI0", "V")


def test_failed_export_keeps_the_data(qtbot, opened, tmp_path, monkeypatch):
    dialog = opened()
    write(qtbot, dialog, "count", 20)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    monkeypatch.setattr(AcquireDialog, "_choose_path", lambda self, *a: tmp_path / "沒有" / "a.csv")
    click(qtbot, dialog.export_button)
    qtbot.waitUntil(lambda: dialog._export is None, timeout=WAIT)
    assert "無法寫入" in dialog.status.text() and not dialog._kept
    assert dialog.add_button.isEnabled()


def test_samples_need_the_same_times(tmp_path):
    t = np.arange(3.0)
    good = Variable("甲", t, "V", t)
    state = Variable(
        "狀態", np.array([0, 1, 1]), None, t, enum=EnumSpec("模式", {0: "停", 1: "動"})
    )
    write_samples(tmp_path / "a.csv", [good, state])
    text = (tmp_path / "a.csv").read_text("utf-8-sig")
    assert text.splitlines() == ["時間 [s],甲 [V],狀態", "0.0,0.0,停", "1.0,1.0,動", "2.0,2.0,動"]
    for bad in (
        Variable("乙", t, "V", t + 1),
        Variable("丙", t),
        Variable("丁", np.ones((3, 2)), None, t),
    ):
        with pytest.raises(ExportError, match=bad.name):
            write_samples(tmp_path / "b.csv", [good, bad])
    assert not (tmp_path / "b.csv").exists()


# 背景工作


def test_reading_the_progress_never_waits_for_the_device():
    """裝置很慢時，介面查看進度也不可停住。"""
    device = SimulatedDevice(latency=0.4, timeout=1.0)
    capture = Capture(device, 1000, 2000, ["AI0"])
    slowest = 0.0
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        begin = time.monotonic()
        _ = capture.samples, capture.examined, capture.span, capture.done
        slowest = max(slowest, time.monotonic() - begin)
        time.sleep(0.005)
    capture.stop()
    assert capture.wait(5) and capture.error is None
    assert slowest < 0.2 and len(capture.samples) > 0


@pytest.mark.parametrize("operation", [Operation.CONNECT, Operation.START, Operation.FETCH])
def test_capture_always_closes_the_device(operation):
    device = SimulatedDevice(timeout=0.05)
    device.inject(FaultKind.TIMEOUT, operation)
    capture = Capture(device, 1000, 50, ["AI0"])
    assert capture.wait(5) and isinstance(capture.error, DeviceTimeoutError)
    assert device.state is DeviceState.CLOSED
    device.inject(FaultKind.DISCONNECT, operation)
    capture = Capture(device, 1000, 50, ["AI0"])
    assert capture.wait(5) and isinstance(capture.error, DeviceLostError)
    assert device.state is DeviceState.CLOSED


def test_chart_and_practice_signal():
    device = SimulatedDevice(seed=3)
    assert {c.direction for c in acquirable(device)} == {Direction.INPUT}
    practise(device, ["AI0", "AI1"], 10.0, 0.0)
    capture = Capture(device, 1000, 500, ["AI0", "AI1"], Trigger("AI0", Edge.FALLING, 2.5))
    assert capture.wait(5) and capture.error is None
    chart = chart_of(capture.samples)
    assert chart.y_label == "數值 (V)" and [t.name for t in chart.traces] == ["AI0", "AI1"]
    assert capture.samples.values["AI0"].max() == pytest.approx(4.5, abs=0.01)
    assert len(acquired_variables(capture.samples)) == 2


def test_noise_is_a_percentage_of_the_range(qtbot, opened):
    dialog = opened()
    write(qtbot, dialog, "frequency", 0)
    write(qtbot, dialog, "noise", 2)
    write(qtbot, dialog, "rate", 20_000)
    write(qtbot, dialog, "count", 4000)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    values = dialog._drawn.values["AI0"]
    assert values.mean() == pytest.approx(2.5, abs=0.01)
    assert values.std() == pytest.approx(0.1, rel=0.08)  # 5 V 的 2%


def test_a_failed_start_does_not_show_the_previous_data(qtbot, opened):
    """先前的資料不可被當成這一次的結果。"""
    dialog = opened()
    write(qtbot, dialog, "count", 20)
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    dialog._kept = True
    dialog.sources.device.unplug()
    click(qtbot, dialog.start_button)
    finished(qtbot, dialog)
    assert "修正方式" in dialog.status.text() and dialog._drawn is None
    assert not dialog.add_button.isEnabled() and not dialog.chart.items


def test_much_data_leaves_time_for_the_interface(qtbot, opened):
    """資料很多時，重畫之間的休息隨花費的時間加長。"""
    dialog = opened()
    device = dialog.sources.device
    capture = Capture(device, 1000, 20, ["AI0"])
    assert capture.wait(5)
    dialog._draw(replace(capture.samples, values={"AI0": np.zeros(5_000_000)}))
    spent = dialog._timer.interval() / 4
    assert dialog._timer.interval() >= 100 and spent < 1000
