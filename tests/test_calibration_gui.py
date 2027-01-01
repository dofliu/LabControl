"""校正的介面：以模擬裝置的已知偏移與倍率走完讀取、預覽、套用、連線與啟用。沒有使用硬體。"""

import math
import random
from datetime import date
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from test_device_gui import (  # noqa: F401
    LEFT,
    click,
    connect,
    enter,
    found_of,
    set_up,
    warm,
    window,
)
from test_main_window import WAIT, errors, save  # noqa: F401
from test_safety import Gate

from labcontrol.apps import calibration_tool
from labcontrol.apps.calibration_tool import SAMPLES, build, measure, residuals
from labcontrol.core.errors import LabControlError
from labcontrol.gui import device_dialog
from labcontrol.gui.calibration_dialog import CalibrationDialog
from labcontrol.gui.device_dialog import DeviceDialog
from labcontrol.io.calibration import CalibrationError, Method, calibrate
from labcontrol.io.device import (
    ChannelError,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Watchdog,
)
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

EXEC = QMessageBox.exec  # 主視窗的測試會換掉它
DAY = date(2026, 12, 31)
# 感測器：溫度（°C）= 40 × 電壓 - 20；加熱器：功率（W）= 50 × 占空比 - 2
GAIN, OFFSET = 40.0, -20.0


def channel_of(device, name):
    return next(c for c in device.channels if c.name == name)


def dialog_for(qtbot, device=None, name="AI0", unit="K", calibration=None):
    device = device or SimulatedDevice()
    dialog = CalibrationDialog(device, channel_of(device, name), unit, calibration)
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


def read_point(qtbot, dialog, raw, reference):
    """和使用者一樣：設定模擬的原始值、按讀取，再填入參考值。"""
    dialog.source.setText(str(raw))
    count = dialog.table.rowCount()
    click(qtbot, dialog.read_button)
    qtbot.waitUntil(lambda: dialog._reading is None, timeout=WAIT)
    assert dialog.table.rowCount() == count + 1, dialog.reading.text()
    editor = QApplication.focusWidget()
    qtbot.keyClicks(editor, str(reference))
    qtbot.keyClick(editor, Qt.Key.Key_Return)  # 表格稍後才取用編輯的內容
    qtbot.waitUntil(lambda: dialog._points()[-1][1] == str(reference), timeout=WAIT)
    assert dialog.isVisible()


def type_points(qtbot, dialog, points):
    for raw, reference in points:
        click(qtbot, dialog.add_button)
        row = dialog.table.rowCount() - 1
        dialog.table.item(row, 0).setText(str(raw))
        dialog.table.item(row, 1).setText(str(reference))
    dialog.table.setCurrentCell(-1, -1)


def finish(qtbot, dialog, basis="示範：標準溫度計"):
    dialog.day.setText(DAY.isoformat())
    dialog.basis.setText(basis)
    assert dialog.apply_button.isEnabled(), dialog.message.text()
    qtbot.mouseClick(dialog.apply_button, LEFT)


def during(qtbot, dialog, name, act):
    """在裝置設定中按通道的「校正…」，並在開啟的對話框執行 ``act``。"""
    problems = []

    def run():
        opened = QApplication.activeModalWidget()
        try:
            assert isinstance(opened, CalibrationDialog)
            act(opened)
        except BaseException as error:  # 事件迴圈中的例外不會傳回測試
            problems.append(error)
            raise
        finally:
            if opened.isVisible():
                opened.reject()

    QTimer.singleShot(0, run)
    click(qtbot, dialog.rows[name].calibrate)
    assert problems == []


def sensor(qtbot):
    def act(dialog):
        dialog.unit.setText("degC")
        for raw in (0.5, 1.0, 2.0, 3.0):
            read_point(qtbot, dialog, raw, GAIN * raw + OFFSET)
        finish(qtbot, dialog)

    return act


def heater(qtbot):
    def act(dialog):
        assert not dialog.read_button.isVisible() and not dialog.source.isVisible()
        assert dialog.table.horizontalHeaderItem(0).text() == "占空比"
        dialog.method.setCurrentIndex(dialog.method.findData(Method.TWO_POINT))
        type_points(qtbot, dialog, [(0.04, 0), (1, 48)])
        finish(qtbot, dialog, "示範：功率計")

    return act


def test_known_gain_and_offset_from_reading_to_output(window, qtbot, tmp_path, monkeypatch):  # noqa: F811
    """電壓換成溫度、功率換成占空比，閉迴路的結果和手算相同；校正期間沒有任何寫入。"""
    writes = []

    class Watched(SimulatedDevice):
        """當作實機以顯示啟用前的確認；沒有真的連接硬體。"""

        simulated = False
        watchdog = Watchdog("測試用的韌體", math.inf)

        def _open(self, channels, fallback):
            opens.append([c.name for c in channels])
            super()._open(channels, fallback)

        def _write(self, values):
            writes.append(dict(values))
            super()._write(values)

    opens = []
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Watched)
    assert window.open_file(save(tmp_path / "a.lcmodel", warm, stop_time="1000"))

    def fill(dialog):
        enter(dialog, IN0={"channel": "AI0"}, OUT0={"channel": "PWM0"})
        text = dialog.message.text()
        assert "單位是 K，但裝置的通道「AI0」是 V" in text and "按「校正…」" in text
        assert "換算成 W" in text and not dialog.connect_button.isEnabled()
        during(qtbot, dialog, "IN0", sensor(qtbot))
        assert opens == [["AI0"]] * 4 and dialog.slots[0].device.state is DeviceState.CLOSED
        during(qtbot, dialog, "OUT0", heater(qtbot))
        assert len(opens) == 4 and writes == []  # 校正期間沒有選用輸出，也沒有寫入
        assert dialog.rows["IN0"].calibrate.text() == "已校正…"
        enter(
            dialog,
            IN0={"reading": "1.75"},
            OUT0={"safe": "0", "minimum": "0", "maximum": "40", "rate": "不限制"},
        )
        assert dialog.rows["OUT0"].fields["maximum"].placeholderText() == "48"
        # 模組的上下限是 0 到 100 °C，校正點的範圍 0 到 100 °C 剛好包含它。
        assert dialog.connect_button.isEnabled(), dialog.message.text()
        qtbot.mouseClick(dialog.connect_button, LEFT)

    def act(dialog):
        try:
            fill(dialog)
        finally:
            if dialog.isVisible():  # 失敗時不可留著對話框
                dialog.reject()

    set_up(qtbot, window, act)
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    device = bar.connection.devices[0]._device
    assert set(opens[-1]) == {"AI0", "PWM0"}
    assert device.output("PWM0") == pytest.approx(0.04, abs=1e-12)  # 安全值 0 W

    def confirm():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        seen.append(box.text())
        accept = next(b for b in box.buttons() if b.text() == "啟用輸出")
        qtbot.mouseClick(accept, LEFT)

    seen = []
    window.run_action.trigger()
    qtbot.waitUntil(bar.output_button.isEnabled, timeout=WAIT)
    QTimer.singleShot(0, confirm)
    with patch.object(QMessageBox, "exec", EXEC):
        click(qtbot, bar.output_button)
    qtbot.waitUntil(lambda: "輸出啟用" in bar.output.text(), timeout=WAIT)
    (text,) = seen
    assert "\\u" not in text  # 沒有被當成看不見的字元
    assert "0 到 40 W，安全值 0 W" in text
    assert "送到裝置的占空比：0.04 到 0.84，安全值 0.04" in text
    assert "（2026-12-31 校正，依據：示範：功率計）" in text
    # 1.75 V → 50 °C；2 × (60 - 50) = 20 W → 占空比 (20 + 2) / 50
    qtbot.waitUntil(lambda: device.output("PWM0") == pytest.approx(0.44, abs=1e-9), timeout=WAIT)
    window.stop_action.trigger()
    qtbot.waitUntil(lambda: device.output("PWM0") == pytest.approx(0.04, abs=1e-12), timeout=WAIT)

    qtbot.waitUntil(bar.link_button.isEnabled, timeout=WAIT)
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    connect(qtbot, window, rows={})  # 校正和其他設定一樣會填回
    assert set(bar.connection.devices[0].calibrations) == {"AI0", "PWM0"}


def test_random_noisy_sensors_match_the_least_squares(qtbot):
    """每一點是 20 次讀值的平均；套用的結果和以同樣的數值直接計算的相同，且接近真值。"""
    rng = random.Random(11)
    for _ in range(4):
        gain, offset = rng.uniform(-80, 80) + 100, rng.uniform(-50, 50)
        device = SimulatedDevice(seed=rng.randrange(1000))
        device.set_noise("AI0", 0.002)
        dialog = dialog_for(qtbot, device, unit="Pa")
        for raw in (0.5, 1.7, 2.9, 4.4):
            read_point(qtbot, dialog, raw, round(gain * raw + offset, 6))
        finish(qtbot, dialog)
        points = [(float(a), float(b)) for a, b in dialog._points()]
        xs, ys = zip(*points, strict=True)
        expected = calibrate(
            Method.LINEAR, xs, ys, raw_unit="V", unit="Pa", day=DAY, basis="示範：標準溫度計"
        )
        assert dialog.calibration == expected
        assert all(0 < abs(x - t) < 0.003 for x, t in zip(xs, (0.5, 1.7, 2.9, 4.4), strict=True))
        assert dialog.calibration.gain == pytest.approx(gain, rel=2e-3)
        shown = [dialog.table.item(row, 2).text() for row in range(4)]
        assert shown == [f"{r:.4g}" for r in expected.residuals]
        assert device.state is DeviceState.CLOSED


def test_preview_explains_what_is_missing(qtbot):
    dialog = dialog_for(qtbot)
    message = dialog.message
    assert "還沒有校正點" in message.text() and not dialog.apply_button.isEnabled()
    type_points(qtbot, dialog, [("0", "300"), ("", ""), ("2", "")])
    assert "第 3 點沒有參考值" in message.text()
    dialog.table.item(2, 1).setText("x")
    assert "第 3 點的參考值" in message.text() and "不是數值" in message.text()
    dialog.table.item(2, 1).setText("350")
    assert "沒有填入校正的日期" in message.text()  # 不代填
    dialog.day.setText("12/31")
    assert "日期「12/31」不合規定" in message.text()
    click(qtbot, dialog.today_button)
    assert dialog.day.text() == date.today().isoformat()
    assert "沒有校正的依據" in message.text()
    dialog.basis.setText("示範")
    assert "至少 3 個校正點" in message.text()
    dialog.accept()  # 按 Enter 也不可略過
    assert dialog.isVisible() and dialog.calibration is None
    dialog.method.setCurrentIndex(dialog.method.findData(Method.TWO_POINT))
    assert dialog.apply_button.isEnabled()
    assert "25 K/V" in message.text() and "只有兩個校正點" in message.text()
    assert dialog.table.item(0, 2).text() == "—"  # 兩點沒有殘差可言
    dialog.high.setText("4")
    assert "2 到 4 V 在校正點之外" in message.text()
    dialog.low.setText("1")
    assert "沒有包含全部的校正點" in message.text()
    dialog.low.clear()
    dialog.unit.setText("bar")
    assert "模型的通道使用 K，這個校正的結果是 Pa" in message.text()
    dialog.unit.setText("沒有這種單位")
    assert not dialog.apply_button.isEnabled() and "單位" in message.text()
    dialog.table.selectRow(0)
    click(qtbot, dialog.remove_button)
    assert dialog._points() == (("", ""), ("2", "350"))


def test_residuals_stay_beside_their_points(qtbot):
    dialog = dialog_for(qtbot, unit="Pa")
    type_points(qtbot, dialog, [("0", "0"), ("", ""), ("1", "3"), ("2", "0")])
    dialog.day.setText(DAY.isoformat())
    dialog.basis.setText("示範")
    # 斜率 0、截距 1 的直線不能換算，因此改變一點再手算：y = 1.5 x + 0.5
    assert "物理量不隨原始值改變" in dialog.message.text()
    dialog.table.item(3, 1).setText("3")
    assert [dialog.table.item(row, 2).text() for row in range(4)] == ["-0.5", "—", "1", "-0.5"]
    assert dialog.table.horizontalHeaderItem(2).text() == "殘差（Pa）"
    assert "可能不是直線" in dialog.message.text()


def test_reading_fills_the_selected_empty_point_and_checks_the_result(qtbot):
    dialog = dialog_for(qtbot, unit="Pa")
    type_points(qtbot, dialog, [("1", "10"), ("3", "30"), ("", "20")])
    dialog.method.setCurrentIndex(dialog.method.findData(Method.TABLE))
    dialog.table.setCurrentCell(2, 1)
    dialog.source.setText("2")
    click(qtbot, dialog.read_button)
    qtbot.waitUntil(lambda: dialog._reading is None, timeout=WAIT)
    assert dialog._points()[2] == ("2", "20")
    qtbot.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
    dialog.day.setText(DAY.isoformat())
    dialog.basis.setText("示範")
    dialog.table.setCurrentCell(-1, -1)
    dialog.source.setText("2.5")  # 以另外的點檢查
    click(qtbot, dialog.read_button)
    qtbot.waitUntil(lambda: dialog._reading is None, timeout=WAIT)
    assert "平均 2.5 V" in dialog.reading.text() and "換算是 25 Pa" in dialog.reading.text()
    dialog.source.setText("9")
    click(qtbot, dialog.read_button)
    qtbot.waitUntil(lambda: dialog._reading is None, timeout=WAIT)
    assert "端點" in dialog.reading.text()


def test_failed_reading_is_explained(qtbot):
    device = SimulatedDevice(timeout=0.05)
    device.inject(FaultKind.TIMEOUT, Operation.READ, skip=3)
    dialog = dialog_for(qtbot, device)
    click(qtbot, dialog.read_button)
    qtbot.waitUntil(lambda: dialog._reading is None, timeout=WAIT)
    assert "沒有回應" in dialog.reading.text() and dialog.table.rowCount() == 0
    assert device.state is DeviceState.CLOSED and dialog._body.isEnabled()
    dialog.source.setText("高")
    click(qtbot, dialog.read_button)
    assert dialog._reading is None and "不是數值" in dialog.reading.text()


def test_closing_waits_until_the_device_is_released(qtbot):
    device = Gate()
    device.hold = "read"
    dialog = dialog_for(qtbot, device)
    click(qtbot, dialog.read_button)
    try:
        assert device.entered.wait(5)
        assert not dialog.apply_button.isEnabled() and not dialog._body.isEnabled()
        dialog.close()
        assert dialog.isVisible() and "正在結束讀取" in dialog.reading.text()
    finally:
        device.release.set()
    qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=WAIT)
    assert device.state is DeviceState.CLOSED and dialog.calibration is None


def test_existing_calibration_is_restored_changed_and_removed(qtbot):
    old = calibrate(
        Method.LINEAR,
        [0.1, 1.3, 2.7],
        [1, 2, 3.3],
        raw_unit="V",
        unit="bar",
        day=DAY,
        basis="甲",
        usable=(0, 5),
    )
    dialog = dialog_for(qtbot, unit="Pa", calibration=old)
    dialog.accept()
    assert dialog.calibration == old  # 沒有修改時完全相同
    dialog = dialog_for(qtbot, unit="Pa", calibration=old)
    dialog.basis.setText("乙")
    dialog.reject()
    assert dialog.calibration == old
    dialog = dialog_for(qtbot, unit="Pa", calibration=old)
    click(qtbot, dialog.clear_button)
    assert dialog.calibration is None and dialog.result() == dialog.DialogCode.Accepted
    assert not dialog_for(qtbot).clear_button.isVisible()


# --- 裝置設定 ---


def simple(qtbot, points, method=Method.TWO_POINT, unit=None):
    def act(dialog):
        if unit is not None:
            dialog.unit.setText(unit)
        dialog.method.setCurrentIndex(dialog.method.findData(method))
        type_points(qtbot, dialog, points)
        finish(qtbot, dialog)

    return act


def test_calibration_belongs_to_the_device_channel(qtbot):
    """兩個模型通道使用同一個裝置通道時共用校正；改選別的通道時不會跟著套用。"""
    limits = {"unit": "K", "minimum": 280.0, "maximum": 320.0}
    found = found_of(("value_input", "T", limits), ("value_input", "U", limits))
    dialog = DeviceDialog(found)
    qtbot.addWidget(dialog)
    dialog.show()
    enter(dialog, T={"channel": "AI0", "reading": "2"}, U={"channel": "AI0", "reading": "2"})
    during(qtbot, dialog, "T", simple(qtbot, [(1, 270), (3, 330)]))
    assert [row.calibrate.text() for row in dialog.rows.values()] == ["已校正…"] * 2
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert "V，校正前的原始值" in dialog.rows["T"].raw_unit.text()
    enter(dialog, U={"channel": "AI1"})
    assert dialog.rows["U"].calibrate.text() == "校正…"
    assert "通道「U」：單位是 K" in dialog.message.text()
    enter(dialog, U={"channel": "AI0"}, T={"reading": "4"})
    assert "模擬的讀值 4 V 超出校正可以使用的範圍" in dialog.message.text()
    again = DeviceDialog(found, dialog.setup)
    qtbot.addWidget(again)
    assert again.setup == dialog.setup
    enter(dialog, T={"reading": "2"})
    during(qtbot, dialog, "T", lambda opened: click(qtbot, opened.clear_button))
    assert [row.calibrate.text() for row in dialog.rows.values()] == ["校正…"] * 2
    assert not dialog.connect_button.isEnabled()


def test_output_calibration_must_be_reversible_and_cover_the_safe_value(qtbot):
    found = found_of(("value_output", "Q", {"unit": "W", "maximum": 30.0}), ("pwm_output", "PWM1"))
    dialog = DeviceDialog(found)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.rows["Q"].calibrate.isVisible()
    assert dialog.rows["PWM1"].calibrate.parent() is None  # 占空比的模組不能換算
    enter(dialog, Q={"channel": "PWM0"}, PWM1={"safe": "0", "rate": "1"})

    def hill(opened):
        opened.method.setCurrentIndex(opened.method.findData(Method.TABLE))
        type_points(qtbot, opened, [(0, 0), (0.5, 30), (1, 10)])
        opened.day.setText(DAY.isoformat())
        opened.basis.setText("示範")
        assert "不只一個命令" in opened.message.text()
        assert not opened.apply_button.isEnabled()

    during(qtbot, dialog, "Q", hill)
    assert dialog.rows["Q"].calibrate.text() == "校正…"
    # 反向：占空比愈大，功率愈小
    during(qtbot, dialog, "Q", simple(qtbot, [(0.1, 40), (0.9, 0)]))
    enter(dialog, Q={"safe": "50", "rate": "不限制"})
    assert "安全值不合規定" in dialog.message.text()
    enter(dialog, Q={"safe": "0", "minimum": "0", "maximum": "30"})
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    dialog.accept()
    line = dialog.connection.describe_outputs()[0]
    assert "0 到 30 W，安全值 0 W" in line and "占空比：0.3 到 0.9，安全值 0.9" in line


def test_pwm_is_offered_when_there_is_no_analog_output(qtbot, monkeypatch):
    """Uno 等板子沒有類比輸出。"""

    class Board(SimulatedDevice):
        def __init__(self, name, channels):
            super().__init__(name, [c for c in channels if not c.name.startswith("AO")])

    monkeypatch.setattr(device_dialog, "SimulatedDevice", Board)
    dialog = DeviceDialog(found_of(("analog_output", "AO0")))
    qtbot.addWidget(dialog)
    assert "也可以選擇 PWM 通道並加以校正" in dialog.message.text()
    enter(dialog, AO0={"channel": "PWM0"})
    assert "按「校正…」" in dialog.message.text() and "換算成 V" in dialog.message.text()


def test_calibration_that_no_longer_fits_is_explained(qtbot):
    """模擬裝置的通道由模型產生，修改模型的單位後，先前的校正不能使用。"""
    dialog = DeviceDialog(found_of(("value_input", "T", {"unit": "K", "maximum": 400.0})))
    qtbot.addWidget(dialog)
    wrong = calibrate(
        Method.TWO_POINT, [1, 2], [300, 400], raw_unit="V", unit="K", day=DAY, basis="示範"
    )
    dialog.applied(dialog.slots[0])["T"] = wrong
    dialog._explain()
    assert "不能套用校正" in dialog.message.text() and "移除校正" in dialog.message.text()
    assert not dialog.connect_button.isEnabled()


# --- 不含畫面的部分 ---


def test_measure_selects_only_the_input_and_always_closes():
    device = SimulatedDevice(timeout=0.01)
    values = iter(range(100))
    device.set_input("AI1", lambda _: 1.0 + next(values) / 100)
    waits = []
    found = measure(device, "AI1", sleep=waits.append)
    assert found.count == SAMPLES and len(waits) == SAMPLES - 1
    assert found.mean == pytest.approx(1.0 + (SAMPLES - 1) / 200)
    # 等差數列的樣本標準差
    assert found.deviation == pytest.approx(0.01 * math.sqrt(SAMPLES * (SAMPLES + 1) / 12))
    assert not found.clipped and device.state is DeviceState.CLOSED
    assert measure(device, "AI1", cancelled=lambda: True) is None
    assert device.state is DeviceState.CLOSED
    for name in ("AO0", "PWM0", "DI0", "沒有"):
        with pytest.raises(ChannelError, match="不是類比輸入"):
            measure(device, name)
    for kind, error in (
        (FaultKind.TIMEOUT, DeviceTimeoutError),
        (FaultKind.DISCONNECT, DeviceLostError),
    ):
        device.inject(kind, Operation.READ, skip=2)
        with pytest.raises(error):
            measure(device, "AI1", sleep=lambda _: None)
        assert device.state is DeviceState.CLOSED
    assert calibration_tool.measurable(channel_of(device, "AO0"))
    assert not calibration_tool.measurable(channel_of(device, "SERVO0"))


def test_build_converts_units_and_full_width_digits():
    found = build(
        Method.TWO_POINT,
        [("１", "0"), (" ", ""), ("2", "100")],
        raw_unit="V",
        unit="degC",
        day=" 2026-12-31 ",
        basis="示範",
        usable=("", "3"),
    )
    assert found.reference == pytest.approx((273.15, 373.15))
    assert found.usable == (1.0, 3.0) and found.day == DAY
    assert residuals(found, [("1", "0")]) == (None,)
    with pytest.raises(CalibrationError, match="絕對零度"):
        build(
            Method.TWO_POINT,
            [("1", "-1"), ("2", "5")],
            raw_unit="V",
            unit="K",
            day="2026-12-31",
            basis="示範",
        )
    with pytest.raises(LabControlError, match="可以使用的範圍"):
        build(
            Method.TWO_POINT,
            [("1", "1"), ("2", "5")],
            raw_unit="V",
            unit="",
            day="2026-12-31",
            basis="示範",
            usable=("x", ""),
        )
