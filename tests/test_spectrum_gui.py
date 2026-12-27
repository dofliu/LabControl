"""頻譜分析的對話框：以滑鼠操作後和解析值比對，顯示的程式在主控台中得到相同的結果。"""

import threading
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox
from test_main_window import errors  # noqa: F401

from labcontrol.analysis.spectrum import Trend, Window, find_tones, power_density
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.spectrum_tool import Kind, SpectrumSettings, analyse, program, usable
from labcontrol.apps.workbench import Chart, Trace
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature
from labcontrol.gui import spectrum_dialog
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.spectrum_dialog import SpectrumDialog
from labcontrol.gui.workspace_window import WorkspaceWindow

Button = QMessageBox.StandardButton
Key = Qt.Key
T = np.arange(4000) / 1000
WAVE = 2 * np.cos(2 * np.pi * 29.3 * T + 0.5) + 0.5 * np.cos(2 * np.pi * 87.9 * T)
RAW = Variable("加速度", WAVE, "m/s**2", T)
AXES = Variable("三軸", np.stack([WAVE, 3 * np.sin(2 * np.pi * 50 * T)], axis=1), "V", T)
WARM = Variable("溫度", 25 + WAVE, "degC", T, Temperature.ABSOLUTE)


@pytest.fixture
def space(qtbot, errors):  # noqa: F811
    window = WorkspaceWindow(lambda: None, lambda: None)
    window.shown = errors
    qtbot.addWidget(window)
    window.show()
    yield window
    window.shut_down()


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None):
        dialog = SpectrumDialog(variables, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def settled(qtbot, dialog):
    qtbot.waitUntil(lambda: not dialog.busy, timeout=20_000)


def click(qtbot, widget):
    qtbot.mouseClick(widget, Qt.MouseButton.LeftButton)


def choose(qtbot, box, text):
    """以滑鼠開啟下拉選單並選擇。"""
    qtbot.mouseClick(box, Qt.MouseButton.LeftButton)
    view = box.view()
    qtbot.waitUntil(view.isVisible)
    index = box.model().index(box.findText(text), 0)
    view.scrollTo(index)
    place = view.visualRect(index).center()
    qtbot.wait(QApplication.doubleClickInterval() // 4)
    qtbot.mouseMove(view.viewport(), place)
    qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=place)
    if box.currentText() != text:  # offscreen 時，剛開啟的選單可能忽略第一次放開
        qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=place)
    assert box.currentText() == text


def rows(dialog):
    table = dialog.table
    return [
        [table.item(i, j).text() for j in range(table.columnCount())]
        for i in range(table.rowCount())
    ]


def same(a, b):
    """說明只在介面中加上，因此不比較。"""
    assert (a.name, a.unit, a.temperature) == (b.name, b.unit, b.temperature)
    assert np.array_equal(a.values, b.values, equal_nan=True)
    assert a.time is None and b.time is None


def during(qtbot, space, act):
    """開啟對話框，完成第一次計算後執行 ``act``；回傳是否加入了變數。"""
    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            settled(qtbot, dialog)
            act(dialog)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    QTimer.singleShot(0, start)
    space.spectrum_action.trigger()
    if failures:
        raise failures[0]


# --- 完整的流程 ---


def test_known_tones_are_found_with_the_mouse_and_stored(qtbot, space):
    space.add_variables((Variable("其他", 1), WARM, RAW))
    space.select({"加速度"})

    def act(dialog):
        assert dialog.source.currentText() == "加速度"  # 由選取的變數開始
        assert [dialog.source.itemText(i) for i in range(2)] == ["溫度", "加速度"]
        found = [[float(x) for x in row[1:]] for row in rows(dialog)]
        assert found[0] == pytest.approx([29.3, 2, np.degrees(0.5)], rel=1e-5)
        assert found[1][:2] == pytest.approx([87.9, 0.5], rel=1e-5)
        assert len(found) == 2
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    names = ["加速度_弦波頻率", "加速度_弦波振幅", "加速度_弦波相位"]
    assert [v.name for v in space.selected()] == names
    direct = find_tones(RAW)
    assert np.array_equal(space.workspace[names[0]].values, direct.frequency.values)
    assert np.array_equal(space.workspace[names[1]].values, direct.amplitude.values)
    assert space.workspace[names[1]].unit == "m/s**2"
    assert "找出弦波" in space.workspace[names[0]].note
    space.undo_action.trigger()
    assert names[0] not in space.workspace
    assert space.shown == []


def test_result_of_the_shown_program_is_the_same_in_the_console(qtbot, space):
    """複製程式、送入變數、在主控台執行並取回，逐位元相同。"""
    space.add_variables((RAW, AXES))
    space.select({"三軸"})

    def act(dialog):
        choose(qtbot, dialog.kind, Kind.DENSITY.value)
        choose(qtbot, dialog.element, "2")
        choose(qtbot, dialog.window, "平頂")
        for line, text in ((dialog.low, "40"), (dialog.high, "60")):
            click(qtbot, line)
            qtbot.keyClicks(line, text)
            qtbot.keyClick(line, Key.Key_Return)
            assert dialog.isVisible()  # Enter 只套用設定
        settled(qtbot, dialog)
        assert rows(dialog)[2][0] == "40 到 60 Hz 的 RMS"
        assert float(rows(dialog)[2][1]) == pytest.approx(3 / np.sqrt(2), rel=1e-3)
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    kept = {v.name: v for v in space.selected()}
    assert set(kept) == {"三軸_2_密度頻率", "三軸_2_功率密度", "三軸_2_頻帶RMS"}
    direct = power_density(
        Variable("x", AXES.values[:, 1], "V", T), Window.FLATTOP, segments=8, remove=Trend.MEAN
    )
    assert np.array_equal(kept["三軸_2_功率密度"].values, direct.density.values)
    assert kept["三軸_2_頻帶RMS"].values == direct.rms(40, 60).values

    console = space.console
    space.console_action.setChecked(True)
    space.select({"三軸"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    # 工作完成後，下一次更新畫面才列出變數。
    qtbot.waitUntil(lambda: console.names.count() > 3, timeout=30_000)
    for i in range(console.names.count()):
        item = console.names.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) in kept)
    assert len(console.names.selectedItems()) == 3
    with qtbot.waitSignal(console.fetched, timeout=30_000) as received:
        console.fetched.disconnect(space.add_variables)  # 名稱重複時會詢問
        assert console.fetch()
    for variable in received.args[0]:
        same(variable, kept[variable.name])


# --- 程式和計算相同 ---


def settings():
    yield SpectrumSettings(Kind.TONES)
    yield SpectrumSettings(Kind.TONES, count=1, remove=Trend.LINEAR)
    yield SpectrumSettings(Kind.AMPLITUDE)
    yield SpectrumSettings(Kind.AMPLITUDE, window=Window.RECTANGULAR, remove=Trend.LINEAR)
    yield SpectrumSettings(Kind.DENSITY)
    yield SpectrumSettings(Kind.DENSITY, segments=3, low=20.5, remove=Trend.LINEAR)
    yield SpectrumSettings(Kind.DENSITY, window=Window.HAMMING, low=1e-3, high=30.0)
    yield SpectrumSettings(Kind.LEVELS)


AWKWARD = ["find_tones", "result", "part", "Trend", "replace", "levels", "print_", "Ａ"]


@pytest.mark.parametrize("chosen", [*settings()], ids=lambda s: s.kind.name)
@pytest.mark.parametrize("source", [RAW, WARM, *(Variable(n, WAVE, None, T) for n in AWKWARD)])
def test_program_gives_the_same_variables(source, chosen, capsys):
    expected = analyse(source, chosen).variables
    names = {source.name: source}
    code = program(source, chosen)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        assert names[source.name] is source
        for variable in expected:
            same(replace(names[variable.name], name=variable.name), variable)  # 主控台取回時的作法
    # 沒有多出或缺少結果：其他的名稱都是匯入或暫時的。
    made = {n for n, v in names.items() if isinstance(v, Variable)} - {source.name}
    assert made == {v.name for v in expected}
    assert None not in names.values()


@pytest.mark.parametrize("name", ["part", "x"])
def test_program_selects_an_element_of_a_matrix(name):
    values = np.random.default_rng(0).normal(size=(400, 2, 3))
    source = Variable(name, values, "V", T[:400])
    chosen = SpectrumSettings(Kind.LEVELS, element=(1, 2))
    names = {name: source}
    exec(program(source, chosen), names)
    expected = analyse(source, chosen).variables
    assert expected[0].name == f"{name}_2_3_RMS"
    assert expected[0].values == pytest.approx(np.sqrt((values[:, 1, 2] ** 2).mean()))
    for variable in expected:
        same(replace(names[variable.name], name=variable.name), variable)  # 主控台取回時的作法


# --- 各種分析的內容 ---


def test_every_analysis_shows_its_own_settings_and_values(qtbot, opened):
    dialog = opened(RAW)

    def shown():
        names = ("remove", "count", "window", "segments", "low", "high")
        return {n for n in names if getattr(dialog, n).isVisible()}

    assert shown() == {"remove", "count"}
    assert not dialog.element.isVisible()
    assert not dialog.chart.logarithmic.isChecked()
    choose(qtbot, dialog.kind, Kind.AMPLITUDE.value)
    settled(qtbot, dialog)
    assert shown() == {"remove", "window"}
    assert rows(dialog)[0] == ["頻率的間隔", "0.25", "Hz"]
    assert rows(dialog)[1] == ["最高點的頻率", "29.25", "Hz"]
    choose(qtbot, dialog.kind, Kind.DENSITY.value)
    settled(qtbot, dialog)
    assert shown() == {"remove", "window", "segments", "low", "high"}
    assert dialog.chart.logarithmic.isChecked()  # 雜訊與弦波相差很多倍
    choose(qtbot, dialog.kind, Kind.LEVELS.value)
    settled(qtbot, dialog)
    assert shown() == set()
    assert not dialog.chart.logarithmic.isChecked() and not dialog.chart.logarithmic.isEnabled()
    table = {name: float(value) for name, value, _ in rows(dialog)}
    assert table["RMS"] == pytest.approx(np.sqrt((2**2 + 0.5**2) / 2), rel=1e-3)
    assert table["峰值"] == pytest.approx(np.abs(WAVE).max(), rel=1e-5)


def test_marks_are_on_the_peaks(qtbot, opened):
    """表格依振幅排列，圖上依頻率排列，兩者的配對要相同。"""
    x = 0.5 * np.cos(2 * np.pi * 20 * T) + 2 * np.cos(2 * np.pi * 200 * T)
    dialog = opened(Variable("x", x, None, T))
    assert [float(row[1]) for row in rows(dialog)] == pytest.approx([200, 20])
    places, sizes = dialog.chart.items[1].getData()
    assert places == pytest.approx([20, 200]) and sizes == pytest.approx([0.5, 2])


def test_enter_in_a_field_does_not_close(qtbot, opened):
    dialog = opened(RAW)
    dialog.kind.setCurrentText(Kind.DENSITY.value)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    for field in (dialog.low, dialog.segments):  # 沒有修改，因此結果仍有效
        qtbot.keyClick(field, Key.Key_Return)
    assert dialog.isVisible() and dialog.variables == ()


def test_temperature_has_no_rms(qtbot, opened):
    dialog = opened(WARM)
    dialog.kind.setCurrentText(Kind.LEVELS.value)
    settled(qtbot, dialog)
    assert [row[0] for row in rows(dialog)] == ["峰對峰值", "平均值", "標準差"]
    assert "溫度" in dialog.message.text()


def test_noise_has_no_tones_and_nothing_to_store(qtbot, opened):
    noise = np.random.default_rng(3).normal(size=4000)
    dialog = opened(Variable("雜訊", noise, None, T))
    assert rows(dialog) == [] and "沒有找到" in dialog.message.text()
    assert not dialog.add_button.isEnabled()


# --- 不能計算 ---


def test_problem_clears_the_previous_result(qtbot, opened):
    uneven = Variable("不固定", WAVE, None, T**2 + T)
    dialog = opened(RAW, uneven)
    assert rows(dialog) and dialog.chart.items
    dialog.source.setCurrentIndex(1)
    settled(qtbot, dialog)
    assert "間隔不固定" in dialog.message.text()
    assert rows(dialog) == [] and dialog.chart.items == [] and dialog.code.toPlainText() == ""
    assert not dialog.add_button.isEnabled() and not dialog.copy_button.isEnabled()
    dialog.source.setCurrentIndex(0)
    settled(qtbot, dialog)
    assert rows(dialog) and dialog.add_button.isEnabled() and dialog.copy_button.isEnabled()


@pytest.mark.parametrize(("low", "high"), [("abc", ""), ("60", "40"), ("0", "501"), ("nan", "")])
def test_wrong_limits_are_explained(qtbot, opened, low, high):
    dialog = opened(RAW)
    dialog.kind.setCurrentText(Kind.DENSITY.value)
    dialog.low.setText(low)
    dialog.high.setText(high)
    qtbot.keyClick(dialog.high, Key.Key_Return)
    settled(qtbot, dialog)
    assert "修正方式" in dialog.message.text() and rows(dialog) == []
    assert not dialog.add_button.isEnabled()
    # 其他分析不使用這些欄位，因此不受影響。
    dialog.kind.setCurrentText(Kind.TONES.value)
    settled(qtbot, dialog)
    assert len(rows(dialog)) == 2


def test_unexpected_error_is_shown(qtbot, opened, monkeypatch):
    def broken(*_):
        raise RuntimeError("壞了")

    monkeypatch.setattr(spectrum_dialog, "analyse", broken)
    dialog = opened(RAW)
    assert "RuntimeError：壞了" in dialog.message.text()


def test_usable_variables(space):
    level = EnumSpec("狀態", {0: "停", 1: "動"})
    assert usable(RAW) and usable(AXES)
    for variable in (
        Variable("a", [1.0, 2.0]),
        Variable("a", [True, False], time=[0, 1]),
        Variable("a", [1j, 2], time=[0, 1]),
        Variable("a", [0, 1], time=[0, 1], enum=level),
        Variable("a", np.empty((2, 0)), time=[0, 1]),
        Variable("a", np.empty(0), time=np.empty(0)),
    ):
        assert not usable(variable)
        space.workspace.add(variable, replace=True)
        assert not space.analyse_spectrum()
        assert "沒有可以分析的變數" in space.shown.pop()


# --- 背景計算 ---


def test_only_the_latest_settings_are_shown(qtbot, opened, monkeypatch):
    dialog = opened(RAW)
    gate, asked = threading.Event(), []

    def slow(variable, chosen):
        asked.append(chosen.count)
        assert gate.wait(20)
        return analyse(variable, chosen)

    monkeypatch.setattr(spectrum_dialog, "analyse", slow)
    dialog.count.setValue(4)
    assert dialog.busy and not dialog.add_button.isEnabled()
    dialog.accept()
    assert dialog.isVisible()  # 還沒算完時不能加入
    dialog.count.setValue(3)
    dialog.count.setValue(1)
    gate.set()
    settled(qtbot, dialog)
    assert asked == [4, 1]
    assert len(rows(dialog)) == 1 and "count=1" in dialog.code.toPlainText()


def test_result_that_is_no_longer_valid_is_dropped(qtbot, opened, monkeypatch):
    dialog = opened(RAW)
    dialog.kind.setCurrentText(Kind.DENSITY.value)
    settled(qtbot, dialog)
    gate = threading.Event()
    monkeypatch.setattr(spectrum_dialog, "analyse", lambda *a: gate.wait(20) and analyse(*a))
    dialog.segments.setValue(4)
    dialog.low.setText("x")
    qtbot.keyClick(dialog.low, Key.Key_Return)
    gate.set()
    settled(qtbot, dialog)
    assert "不是數字" in dialog.message.text()
    assert rows(dialog) == [] and not dialog.add_button.isEnabled()


def test_closing_while_calculating(qtbot, opened, monkeypatch):
    dialog = opened(RAW)
    gate = threading.Event()
    monkeypatch.setattr(spectrum_dialog, "analyse", lambda *_: gate.wait(20))
    dialog.count.setValue(2)
    dialog.reject()
    gate.set()
    qtbot.wait(100)
    assert not dialog.isVisible() and not dialog.busy and dialog.variables == ()


def test_cancelling_the_name_question_returns_to_the_dialog(qtbot, space, monkeypatch):
    space.add_variables((RAW, Variable("加速度_弦波頻率", 1)))
    space.select({"加速度"})
    replies = [Button.Cancel, Button.No]
    monkeypatch.setattr(WorkspaceWindow, "_ask_to_overwrite", lambda *_: replies.pop(0))
    counts = []

    def again():
        dialog = QApplication.activeModalWidget()
        counts.append(dialog.count.value())
        dialog.add_button.click()

    def act(dialog):
        dialog.count.setValue(2)
        settled(qtbot, dialog)
        QTimer.singleShot(200, again)
        dialog.add_button.click()

    during(qtbot, space, act)
    assert counts == [2] and replies == []  # 設定仍保留
    assert "加速度_弦波頻率_2" in space.workspace
    assert space.workspace["加速度_弦波頻率"].values == 1


# --- 圖 ---


@pytest.fixture
def view(qtbot):
    made = ChartView()
    qtbot.addWidget(made)
    made.resize(600, 300)
    made.show()
    return made


def test_narrow_peak_survives_thinning(view):
    y = np.ones(500_001)
    y[123_456] = 7
    view.show_chart(Chart((Trace("a", np.arange(500_001.0), y),), "頻率 (Hz)", "振幅"))
    x, drawn = view.items[0].getData()
    assert len(x) < 5000 and np.nanmax(drawn) == 7


def test_scale_keeps_the_range_and_hides_rounding(view):
    x = np.arange(101.0)
    y = np.where(x == 30, 1.0, 1e-17)
    y[60] = 1e-6
    view.show_chart(Chart((Trace("a", x, y),), "頻率 (Hz)", "振幅", False))
    view._view.setXRange(20, 70, padding=0)
    view.logarithmic.setChecked(True)
    view.grab()  # 自動範圍在繪製時才生效
    assert view._view.viewRange()[0] == pytest.approx([20, 70])
    drawn = view.items[0].getData()[1]  # 以 10 為底的對數
    assert np.nanmax(drawn) == pytest.approx(0) and np.nanmin(drawn) == pytest.approx(-6)
    view.whole_button.click()
    assert view._view.viewRange()[0] == pytest.approx([0, 100])


def test_zoom_is_kept_for_the_same_axis(view):
    def chart(end):
        return Chart((Trace("a", np.linspace(0, end, 50), np.ones(50)),), "頻率 (Hz)", "y", False)

    view.show_chart(chart(100))
    view._view.setXRange(10, 20, padding=0)
    view.show_chart(chart(100))
    assert view._view.viewRange()[0] == pytest.approx([10, 20])
    view.show_chart(chart(50))
    assert view._view.viewRange()[0] == pytest.approx([0, 50])


def test_text_from_files_is_not_html(view):
    view.show_chart(Chart((Trace("<b>a", np.arange(3.0), np.ones(3)),), "x", "<i>y"))
    assert view.legend.itemAt(1).widget().text() == "<b>a"
    assert view.legend.itemAt(1).widget().textFormat() is Qt.TextFormat.PlainText
    assert "&lt;i>y" in view.plot.getPlotItem().getAxis("left").labelText
