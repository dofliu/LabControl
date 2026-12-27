"""M4 驗收：由匯入 CSV 到繪圖與存檔，只用滑鼠與鍵盤完成振動分析與感測器校正。

資料是 ``examples/data`` 的檔案，由 ``tools/make_example_data.py`` 的公式與固定的亂數產生。
結果和公式中的數值，以及由檔案直接計算的 NumPy、SciPy 結果比對；參考的計算不使用本軟體的程式。
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import scipy.signal

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QToolBar
from test_fit_gui import cell, write
from test_main_window import errors, window  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled

from labcontrol.apps.filter_tool import Run
from labcontrol.apps.fit_tool import Kind
from labcontrol.apps.spectrum_tool import Kind as Analysis
from labcontrol.apps.time_tool import Kind as Arrange
from labcontrol.gui.import_dialog import ImportDialog

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"
sys.path.insert(0, str(ROOT / "tools"))
import make_example_data as truth  # noqa: E402

CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def space(qtbot, window, errors):  # noqa: F811
    """由主視窗按「工作區」開啟。"""
    press(qtbot, window, window.workspace_action)
    space = window._workspace
    space.shown = errors
    yield space
    space.shut_down()


def press(qtbot, window, action):  # noqa: F811
    """以滑鼠按工具列的按鈕；被收進選單而看不到時失敗。"""
    (button,) = (
        bar.widgetForAction(action)
        for bar in window.findChildren(QToolBar)
        if bar.widgetForAction(action) is not None
    )
    qtbot.waitUntil(button.isVisible)
    assert button.isEnabled()
    click(qtbot, button)


def use(qtbot, space, action, act):
    """按下按鈕並操作開啟的對話框，最後按「匯入」或「加入工作區」；回傳加入的變數。"""
    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            ready(qtbot, dialog)
            act(dialog)
            ready(qtbot, dialog)
            button = dialog.import_button if isinstance(dialog, ImportDialog) else dialog.add_button
            assert button.isEnabled(), dialog.message.text()
            click(qtbot, button)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            if dialog is not None:
                dialog.reject()

    QTimer.singleShot(0, start)
    press(qtbot, space, action)
    if failures:
        raise failures[0]
    return space.selected()


def ready(qtbot, dialog):
    if isinstance(dialog, ImportDialog):
        qtbot.waitUntil(lambda: dialog._job is None, timeout=20_000)
    else:
        settled(qtbot, dialog)


def pick(qtbot, dialog, box, text):
    choose(qtbot, box, text)
    settled(qtbot, dialog)


def bring_in(qtbot, space, monkeypatch, name, expected):
    """作業系統的選擇檔案視窗不能在測試中操作，因此只有這一步由程式回答。"""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(DATA / name), ""))

    def act(dialog):
        assert expected in dialog.message.text()

    return use(qtbot, space, space.import_action, act)


def pick_rows(qtbot, space, *names):
    """在清單以滑鼠選取，第二個起按住 Ctrl。"""
    table = space.table
    for i, name in enumerate(names):
        (item,) = table.findItems(name, Qt.MatchFlag.MatchExactly)
        table.scrollToItem(item)
        qtbot.mouseClick(
            table.viewport(),
            Qt.MouseButton.LeftButton,
            CTRL if i else Qt.KeyboardModifier.NoModifier,
            table.visualItemRect(item).center(),
        )
    assert {v.name for v in space.selected()} == set(names)


def plotted(space):
    return [item.getData() for item in space.plot._items]


def save_and_reopen(qtbot, space, monkeypatch, path):
    """存檔、開新的工作區，再開啟；內容完全相同。"""
    monkeypatch.setattr(QFileDialog, "exec", lambda dialog: dialog.selectFile(str(path)) or 1)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    before = tuple(space.workspace)
    press(qtbot, space, space.save_action)
    assert path.exists() and not space.modified
    press(qtbot, space, space.new_action)
    assert len(space.workspace) == 0
    press(qtbot, space, space.open_action)
    for old, new in zip(before, space.workspace, strict=True):
        assert (old.name, old.unit, old.note) == (new.name, new.unit, new.note)
        assert np.array_equal(old.values, new.values, equal_nan=True)
        assert (old.time is None and new.time is None) or np.array_equal(old.time, new.time)


def column(name, index):
    """不經過本軟體，直接讀取檔案的一欄；空白是 NaN。"""
    return np.genfromtxt(
        DATA / name, delimiter=",", skip_header=2, usecols=index, encoding="utf-8-sig"
    )


# --- 示範資料 ---


def test_data_files_match_the_formulas():
    """檔案沒有被修改過，並寫明不是實測資料。"""
    for name, make in truth.FILES.items():
        text = (DATA / name).read_text(encoding="utf-8-sig")
        assert text == make()
        assert text.startswith("計算產生的示範資料，不是實測資料\n")
    assert {p.name for p in DATA.iterdir()} == set(truth.FILES)


# --- 振動訊號分析（訊號處理） ---


def test_vibration_from_import_to_plot(qtbot, space, monkeypatch, tmp_path):
    (raw,) = bring_in(qtbot, space, monkeypatch, "vibration.csv", "6000 筆，由 0 到 5.999 秒")
    assert (raw.name, raw.unit) == ("加速度", "m/s²")
    assert np.array_equal(raw.values, column("vibration.csv", 1))

    # 移除啟動時的暫態：1 秒後剩下 8 e^(-1/0.12)，約 0.002 m/s²。
    def section(dialog):
        pick(qtbot, dialog, dialog.kind, Arrange.SECTION.value)
        write(qtbot, dialog, dialog.start, "1")

    (part,) = use(qtbot, space, space.time_action, section)
    assert part.name == "加速度_區段" and len(part.values) == 5000

    # 移除 0.3 Hz 的漂移。
    def highpass(dialog):
        assert dialog.source.currentText() == "加速度_區段"
        pick(qtbot, dialog, dialog.band, "高通")
        write(qtbot, dialog, dialog.cutoff, "5")
        pick(qtbot, dialog, dialog.run, Run.BOTH_WAYS.value)

    (clean,) = use(qtbot, space, space.filter_action, highpass)
    assert clean.name == "加速度_區段_濾波"
    middle = slice(1000, 4000)  # 兩端 1 秒以外，不受起始方式影響
    sos = scipy.signal.butter(2, 5, "highpass", fs=truth.RATE, output="sos")
    direct = scipy.signal.sosfiltfilt(sos, raw.values[1000:])
    assert clean.values[middle] == pytest.approx(direct[middle], abs=1e-6)

    # 三個弦波的頻率、振幅與相位；相位以第一筆（1 秒）的時刻為準，公式則以 0 秒為準。
    def tones(dialog):
        assert dialog.source.currentText() == "加速度_區段_濾波"
        assert len(rows(dialog)) == 3

    use(qtbot, space, space.spectrum_action, tones)
    kept = space.workspace
    found = [kept[f"加速度_區段_濾波_弦波{name}"].values for name in ("頻率", "振幅", "相位")]
    # 5 秒、5000 筆與 0.2 m/s² 的雜訊，標準誤差的理論下限分別是 σ√(6/N)/(πAT)、
    # σ√(2/N) 與 2σ√(2/N)/A（弧度）。
    noise, n, seconds = truth.VIBRATION_NOISE, 5000, 5
    for i, (frequency, amplitude, phase) in enumerate(truth.TONES):
        limit = noise * np.sqrt(6 / n) / (np.pi * amplitude * seconds)
        assert found[0][i] == pytest.approx(frequency, abs=4 * limit)
        assert found[1][i] == pytest.approx(amplitude, abs=4 * noise * np.sqrt(2 / n))
        difference = found[2][i] - (phase + 360 * frequency * 1.0)
        limit = np.degrees(2 * noise * np.sqrt(2 / n) / amplitude)
        assert abs((difference + 180) % 360 - 180) < 4 * limit

    documented(*found[0], *found[1])

    # RMS：各弦波與雜訊的能量相加。
    pick_rows(qtbot, space, "加速度_區段_濾波")

    def level(dialog):
        pick(qtbot, dialog, dialog.kind, Analysis.LEVELS.value)

    use(qtbot, space, space.spectrum_action, level)
    expected = np.sqrt(sum(a**2 / 2 for _, a, _ in truth.TONES) + noise**2)
    assert kept_value(space, "加速度_區段_濾波_RMS") == pytest.approx(expected, rel=0.01)

    # 濾波前後畫在同一張圖，存檔再開啟後相同。
    pick_rows(qtbot, space, "加速度_區段", "加速度_區段_濾波")
    (x, before), (_, after) = plotted(space)
    assert x[0] >= 1.0 and np.ptp(before) > np.ptp(after) + 1.5  # 漂移的峰對峰值是 3
    save_and_reopen(qtbot, space, monkeypatch, tmp_path / "振動.lcwork")
    pick_rows(qtbot, space, "加速度_區段", "加速度_區段_濾波")
    assert np.array_equal(plotted(space)[1][1], after)
    assert space.shown == []


def documented(*values):
    """範例說明中寫的數字和實際的結果相同。"""
    text = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    for value in values:
        assert f"{abs(float(value)):.6g}" in text


def kept_value(space, name):
    return float(space.workspace[name].values)


# --- 感測器校正（曲線擬合） ---


def test_calibration_from_import_to_plot(qtbot, space, monkeypatch, tmp_path):
    pressure, voltage = bring_in(
        qtbot, space, monkeypatch, "pressure_calibration.csv", "各 22 筆，沒有時間"
    )
    assert (pressure.unit, voltage.unit) == ("kPa", "V")
    (reading,) = bring_in(qtbot, space, monkeypatch, "pressure_filling.csv", "601 筆")
    assert np.flatnonzero(np.isnan(reading.values)).tolist() == list(truth.MISSING)

    # 缺值由前後的資料內插。
    def even(dialog):
        pick(qtbot, dialog, dialog.kind, Arrange.EVEN.value)
        assert dialog.step.placeholderText() == "0.1"
        assert "3 筆含有 NaN" in dialog.message.text()

    (filled,) = use(qtbot, space, space.time_action, even)
    assert filled.name == "電壓_重取樣" and np.isfinite(filled.values).all()

    # 由校正資料擬合，並換算充氣時的讀值。
    pick_rows(qtbot, space, "標準壓力")
    x, y = column("pressure_calibration.csv", 1), column("pressure_calibration.csv", 0)
    (slope, offset), covariance = np.polyfit(x, y, 1, cov=True)

    def calibrate(dialog):
        assert dialog.source.currentText() == "標準壓力" and dialog.x.currentText() == "校正電壓"
        pick(qtbot, dialog, dialog.reading, "電壓_重取樣")
        table = {row[0]: row[1:] for row in rows(dialog)}
        assert float(table["c1"][0]) == pytest.approx(slope, rel=1e-5)
        assert float(table["c0"][0]) == pytest.approx(offset, rel=1e-5)
        assert float(table["c1"][2]) == pytest.approx(covariance[0, 0] ** 0.5, rel=1e-5)
        assert float(table["c1"][3]) < truth.SPAN < float(table["c1"][4])
        assert float(table["c0"][3]) < truth.OFFSET < float(table["c0"][4])

    use(qtbot, space, space.fit_action, calibrate)
    kept = space.workspace
    converted = kept["電壓_重取樣_換算"]
    volts, t = column("pressure_filling.csv", 1), column("pressure_filling.csv", 0)
    good = np.isfinite(volts)
    assert converted.unit == "kPa"
    assert converted.values[good] == pytest.approx(slope * volts[good] + offset, abs=1e-8)
    real = truth.FINAL * (1 - np.exp(-t / truth.TAU))
    low, high = (kept[f"電壓_重取樣_單一讀值{end}"].values for end in ("下限", "上限"))
    assert 0.9 < np.mean((low < real) & (real < high)) < 0.99  # 95% 的區間

    # 由換算後的壓力估計充氣的時間常數。
    pick_rows(qtbot, space, "電壓_重取樣_換算")

    def filling(dialog):
        pick(qtbot, dialog, dialog.kind, Kind.EXPRESSION.value)
        write(qtbot, dialog, dialog.expression, "P * (1 - exp(-t / tau))")
        for name, start, unit in (("P", "300", "kPa"), ("tau", "10", "s")):
            cell(qtbot, dialog, name, 2, start)
            cell(qtbot, dialog, name, 3, unit)
        assert "沒有收斂" not in dialog.message.text()

    use(qtbot, space, space.fit_action, filling)
    direct, _ = scipy.optimize.curve_fit(
        lambda t, p, tau: p * (1 - np.exp(-t / tau)),
        t,
        np.interp(t, t[good], slope * volts[good] + offset),
        (300, 10),
        xtol=1e-12,
    )
    final, tau = (space.workspace[f"電壓_重取樣_換算_{name}"] for name in ("P", "tau"))
    assert [float(final.values), float(tau.values)] == pytest.approx(direct, rel=1e-6)
    assert (final.unit, tau.unit) == ("kPa", "s")
    assert float(final.values) == pytest.approx(truth.FINAL, rel=0.002)
    assert float(tau.values) == pytest.approx(truth.TAU, rel=0.005)

    documented(slope, offset, final.values, tau.values)

    # 壓力與區間畫在同一張圖；以電壓為橫軸時是校正的直線。
    names = ("電壓_重取樣_換算", "電壓_重取樣_單一讀值下限", "電壓_重取樣_單一讀值上限")
    pick_rows(qtbot, space, *names)
    assert len(plotted(space)) == 3
    pick_rows(qtbot, space, "電壓_重取樣_換算")
    choose(qtbot, space.plot.axis_box, "電壓_重取樣")
    ((across, up),) = plotted(space)
    assert up == pytest.approx(slope * across + offset, abs=1e-8)
    save_and_reopen(qtbot, space, monkeypatch, tmp_path / "校正.lcwork")
    assert space.shown == []
