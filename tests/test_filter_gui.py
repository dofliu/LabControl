"""濾波器設計的對話框：結果和直接設計及解析值比對，程式與加入方塊圖的模組都得到相同的結果。"""

import itertools
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from test_main_window import errors, window  # noqa: F401
from test_signal_processing import respond
from test_spectrum_gui import choose, click, rows, settled

from labcontrol.analysis.filters import Band, Family, design_fir, design_iir
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.filter_tool import (
    FilterSettings,
    Method,
    Run,
    Sizing,
    analyse,
    default_cutoff,
    program,
)
from labcontrol.apps.results import result_variables
from labcontrol.apps.workbench import tidy_period
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.filter_dialog import FilterDialog
from labcontrol.gui.plotting import PlainAxis

Key = Qt.Key
T = np.arange(3000) / 1000
SLOW, HUM = 5 * np.sin(4 * np.pi * T), np.sin(120 * np.pi * T)
RAW = Variable("位移", SLOW + HUM, "mm", T)
AXES = Variable("三軸", np.stack([SLOW + HUM, 2 * HUM + 1], axis=1), "V", T)
WARM = Variable("溫度", 25 + HUM, "degC", T, Temperature.ABSOLUTE)


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None, place=None):
        dialog = FilterDialog(variables, chosen, None, place)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def fill(qtbot, dialog, **texts):
    """以鍵盤填入欄位，按 Enter 套用。"""
    for name, text in texts.items():
        line = getattr(dialog, name)
        click(qtbot, line)
        line.selectAll()
        qtbot.keyClicks(line, text)
        qtbot.keyClick(line, Key.Key_Return)
    settled(qtbot, dialog)
    assert dialog.isVisible()


def value(dialog, name):
    return float(next(row[1] for row in rows(dialog) if row[0] == name))


# --- 完整的流程 ---


def test_hum_is_removed_and_block_added_with_the_mouse(qtbot, window, errors):  # noqa: F811
    window.new_model()
    window.show_workspace()
    space = window._workspace
    space.add_variables((RAW,))
    failures = []

    def act():
        dialog = QApplication.activeModalWidget()
        try:
            settled(qtbot, dialog)
            assert not dialog.upper.isVisible() and dialog.cutoff.placeholderText() == "100"
            choose(qtbot, dialog.sizing, Sizing.NEEDED.value)
            fill(qtbot, dialog, cutoff="10", stop="60")
            assert rows(dialog)[0] == ["階數", "3", ""]
            click(qtbot, dialog.place_button)
            assert "加入「濾波器」" in dialog.message.text()
            click(qtbot, dialog.add_button)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    QTimer.singleShot(0, act)
    space.filter_action.trigger()
    if failures:
        raise failures[0]
    (kept,) = space.selected()
    direct = design_iir(Band.LOWPASS, 10, 1000, stopband=60, attenuation=40).apply(RAW).value
    assert kept.name == "位移_濾波" and kept.unit == "mm"
    assert np.array_equal(kept.values, direct.values) and np.array_equal(kept.time, T)
    assert "3 階 Butterworth 低通，截止頻率 10 Hz" in kept.note
    # 60 Hz 至少衰減 40 dB；2 Hz 的倍率由 Butterworth 的公式計算（取樣率很高，扭曲可以忽略）。
    whole = slice(1000, 3000)  # 2 Hz 與 60 Hz 都是整數個週期
    size = [
        2 * abs(np.mean(kept.values[whole] * np.exp(2j * np.pi * f * T[whole]))) for f in (2, 60)
    ]
    assert size[0] == pytest.approx(5 / np.sqrt(1 + 0.2**6), rel=1e-4)
    assert size[1] < 0.01
    (node,) = window.diagram.canvas.diagram.model.nodes
    assert node.block.params["order"] == 3 and node.block.params["cutoff"] == 10
    assert float(node.block.params["period"]) == 0.001
    window.diagram.canvas.undo()
    assert not window.diagram.canvas.diagram.model.nodes
    space.undo_action.trigger()
    assert kept.name not in space.workspace and errors == []


def test_block_cannot_be_added_without_a_model_or_while_running(qtbot, window, opened):  # noqa: F811
    dialog = opened(RAW, place=window._place_block)
    click(qtbot, dialog.place_button)
    assert "還沒有開啟模型" in dialog.message.text()
    window.new_model()
    window.diagram.canvas.editable = False
    click(qtbot, dialog.place_button)
    assert "執行中不能加入" in dialog.message.text()
    assert not window.diagram.canvas.diagram.model.nodes
    window.diagram.canvas.editable = True
    choose(qtbot, dialog.run, Run.BOTH_WAYS.value)
    settled(qtbot, dialog)
    click(qtbot, dialog.place_button)
    click(qtbot, dialog.place_button)
    assert "因此有延遲" in dialog.message.text()
    model = window.diagram.canvas.diagram.model
    first, second = (model.position(n.id) for n in model.nodes)
    assert first != second  # 避開已有的模組


# --- 程式與模組得到相同的結果 ---


def settings():
    low, band = {"band": Band.LOWPASS, "cutoff": (10.0,)}, {"cutoff": (50.0, 72.0)}
    yield FilterSettings(**low)
    yield FilterSettings(**low, order=5, method=Method.CHEBYSHEV, ripple=0.5, run=Run.ZERO)
    yield FilterSettings(**low, method=Method.BESSEL, sizing=Sizing.NEEDED, stopband=(60.0,))
    yield FilterSettings(Band.HIGHPASS, (30.0,), order=3, run=Run.BOTH_WAYS)
    yield FilterSettings(
        Band.BANDSTOP, **band, sizing=Sizing.NEEDED, stopband=(59.0, 61.0), attenuation=30.0
    )
    yield FilterSettings(Band.BANDPASS, **band, method=Method.CHEBYSHEV)
    yield FilterSettings(**low, method=Method.FIR, taps=301)
    yield FilterSettings(
        Band.BANDSTOP, **band, method=Method.FIR, sizing=Sizing.NEEDED, transition=12.0,
        attenuation=50.0, run=Run.ZERO,
    )  # fmt: skip


def label(chosen):
    return f"{chosen.method.name}-{chosen.band.name}-{chosen.run.name}"


AWKWARD = ["design", "rate", "filtered", "Band", "sampling_rate", "design_iir", "Family"]


@pytest.mark.parametrize("chosen", [*settings()], ids=label)
@pytest.mark.parametrize(
    "source", [RAW, AXES, *(Variable(n, RAW.values, None, T) for n in AWKWARD)]
)
def test_program_gives_the_same_variable(source, chosen, capsys):
    (expected,) = analyse(source, chosen).variables
    names = {source.name: source}
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(program(source, chosen), names)
        assert names[source.name] is source
        made = replace(names[expected.name], name=expected.name, note=expected.note)
        assert (made.unit, made.temperature) == (expected.unit, expected.temperature)
        assert np.array_equal(made.values, expected.values)
        assert np.array_equal(made.time, expected.time)
    assert {n for n, v in names.items() if isinstance(v, Variable)} == {source.name, expected.name}


@pytest.mark.parametrize("chosen", [*settings()], ids=label)
def test_block_gives_the_same_result(chosen):
    outcome = analyse(AXES, chosen)
    type_id, params = outcome.block
    model = Model(load_library())
    block = model.node(model.add(type_id, params=params)).block
    y = respond(type(block), params, AXES.values)
    if chosen.run is Run.BOTH_WAYS:  # 模組只能由前往後
        outcome = analyse(AXES, replace(chosen, run=Run.HOLD))
    assert y == pytest.approx(outcome.variables[0].values, rel=1e-9, abs=1e-9)


def test_block_in_a_simulation_matches_the_workspace():
    """記錄模擬的訊號，在工作區濾波，和把模組加入同一個模型後執行的結果相同。"""
    model = Model(load_library())
    source = model.add("labcontrol.sources.sine", params={"frequency": 3.0})
    kept = model.add("labcontrol.output.to_workspace", params={"variable": "訊號"})
    model.connect((source, "y"), (kept, "u"))

    def run():
        with Simulation(compile_model(model), "0.005") as sim:
            sim.run("2")
            return {v.name: v for v in result_variables(sim.result)}

    chosen = FilterSettings(Band.LOWPASS, (5.0,), order=3)
    outcome = analyse(run()["訊號"], chosen)
    block = model.add(*outcome.block[:1], params=outcome.block[1])
    after = model.add("labcontrol.output.to_workspace", params={"variable": "模組"})
    model.connect((source, "y"), (block, "u"))
    model.connect((block, "y"), (after, "u"))
    result = run()["模組"]
    # 取樣週期 0.005 s 可以直接配合步長，沒有因為捨入而出現尾數。
    assert outcome.block[1]["period"] == 0.005
    assert np.interp(outcome.variables[0].time, result.time, result.values) == pytest.approx(
        outcome.variables[0].values, abs=1e-10
    )


def test_period_drops_only_the_rounding():
    assert tidy_period(1 / 999.9999999) == 0.001
    assert tidy_period(0.0025000001) == 0.0025
    assert tidy_period(0.00100002) == 0.00100002  # 差異超過 1e-6，是真正的週期
    assert tidy_period(1 / 60) == pytest.approx(1 / 60, rel=1e-6)


# --- 圖與表格 ---


def test_values_agree_with_the_formulas(qtbot, opened):
    dialog = opened(RAW)
    fill(qtbot, dialog, cutoff="100")
    # 雙線性轉換後的二階 Butterworth：wc = 2 fs tan(π fc / fs)，固定輸入的延遲是 √2 / wc。
    assert value(dialog, "截止頻率 100 Hz 的倍率") == pytest.approx(10 * np.log10(0.5), rel=1e-5)
    assert value(dialog, "固定輸入的倍率") == 1
    delay = dialog._outcome.charts[3].traces[0]
    assert delay.y[0] == pytest.approx(np.sqrt(2) / (2000 * np.tan(np.pi / 10)), rel=1e-3)
    assert value(dialog, "通帶中最長的延遲") == pytest.approx(
        delay.y[delay.x <= 100].max(), rel=1e-4
    )
    choose(qtbot, dialog.method, Method.FIR.value)
    settled(qtbot, dialog)
    assert value(dialog, "點數") == 101 and value(dialog, "通帶中最長的延遲") == 0.05
    assert value(dialog, "截止頻率 100 Hz 的倍率") == pytest.approx(-6.02, abs=0.05)
    choose(qtbot, dialog.band, Band.HIGHPASS.value)
    settled(qtbot, dialog)
    assert value(dialog, "固定輸入的倍率") < 0.01


def test_longest_delay_covers_the_passband_only():
    """帶通與高通的通帶不包含截止頻率以下，帶拒則有兩段。"""
    for band, inside in {
        Band.HIGHPASS: lambda f: f >= 50,
        Band.BANDPASS: lambda f: (f >= 50) & (f <= 72),
        Band.BANDSTOP: lambda f: (f <= 50) | (f >= 72),
    }.items():
        edges = (50.0,) if band is Band.HIGHPASS else (50.0, 72.0)
        outcome = analyse(RAW, FilterSettings(band, edges, order=3))
        shown = float(dict((r[0], r[1]) for r in outcome.rows)["通帶中最長的延遲"])
        f = np.append(np.linspace(0, 500, 50_001), edges)
        delay = design_iir(band, edges, 1000, 3).response(f).delay.values
        assert shown == pytest.approx(delay[inside(f)].max(), rel=1e-3)


def test_narrow_notch_is_drawn():
    chosen = FilterSettings(Band.BANDSTOP, (59.99, 60.01), order=1)
    chart = analyse(RAW, chosen).charts[1]
    assert np.nanmin(chart.traces[0].y) < -30
    assert np.all(np.diff(chart.traces[0].x) > 0) and chart.traces[0].x[-1] == 500
    assert chart.traces[1].y == pytest.approx([-3.0103] * 2, abs=1e-3)


def test_very_small_gains_are_not_drawn():
    chosen = FilterSettings(Band.LOWPASS, (10.0,), order=8)
    chart = analyse(RAW, chosen).charts[1]
    assert np.nanmin(chart.traces[0].y) >= -100 and np.isnan(chart.traces[0].y[-1])
    needed = replace(chosen, sizing=Sizing.NEEDED, stopband=(100.0,), attenuation=130.0)
    marks = analyse(RAW, needed).charts[1].traces[2]
    assert marks.marks and marks.y[0] <= -130  # 要求的衰減一定看得到


def test_all_elements_are_filtered_and_one_is_drawn(qtbot, opened):
    dialog = opened(AXES)
    assert dialog.element.isVisible()
    choose(qtbot, dialog.element, "2")
    settled(qtbot, dialog)
    traces = dialog._outcome.charts[0].traces
    assert np.array_equal(traces[0].y, AXES.values[:, 1])
    dialog.accept()
    (result,) = dialog.variables
    expected = design_iir(Band.LOWPASS, 100, 1000, 2).apply(AXES).value.values
    assert np.array_equal(result.values, expected)
    assert np.array_equal(traces[1].y, expected[:, 1])


def test_selected_chart_is_kept(qtbot, opened):
    dialog = opened(RAW)
    assert dialog.charts.isVisible()
    assert [dialog.charts.tabText(i) for i in range(4)] == ["濾波前後", "倍率", "相位", "群延遲"]
    assert len(dialog.chart.items) == 2
    click_at = dialog.charts.tabRect(1).center()
    qtbot.mouseClick(dialog.charts, Qt.MouseButton.LeftButton, pos=click_at)
    assert dialog.chart._chart.title == "倍率"
    assert dialog.chart._view.viewRange()[0] == pytest.approx(np.log10([1, 500]))
    x, _ = dialog.chart.items[1].getData()
    assert x == pytest.approx([2])  # 圓點在 100 Hz
    fill(qtbot, dialog, cutoff="50")
    assert dialog.chart._chart.title == "倍率"
    dialog.charts.setCurrentIndex(0)
    assert dialog.chart._view.viewRange()[0] == pytest.approx([0, T[-1]])


def test_zoom_on_a_logarithmic_axis(qtbot):
    view = ChartView()
    qtbot.addWidget(view)
    view.resize(600, 300)
    view.show()
    chosen = FilterSettings(Band.BANDSTOP, (50.0, 72.0), method=Method.FIR, taps=1001)
    view.show_chart(analyse(RAW, chosen).charts[1])
    view._view.setXRange(np.log10(40), np.log10(80), padding=0)
    x, y = view.items[0].getData()
    assert x[0] <= np.log10(40) and x[-1] >= np.log10(80) and np.nanmin(y) < -40
    assert x[0] > np.log10(35) and x[-1] < np.log10(90)
    view.whole_button.click()
    assert view._view.viewRange()[0] == pytest.approx(np.log10([0.5, 500]))


@pytest.mark.parametrize("size", [150, 300, 700, 1500])
def test_logarithmic_labels_do_not_overlap(qtbot, size):
    axis = PlainAxis("bottom")
    axis.setLogMode(True)
    for low, span in itertools.product([-3.3, 0.0, 1.62], [0.01, 0.2, 0.5, 1, 2.7, 4, 12]):
        groups = axis.tickValues(low, low + span, size)
        spacing, places = groups[0]
        labels = axis.tickStrings(places, 1, spacing)
        assert len(set(labels)) == len(labels) >= 1
        assert [float(s) for s in labels] == pytest.approx(10 ** np.array(places), rel=1e-5)
        assert all(low - 1e-9 <= p <= low + span + 1e-9 for p in places)
        gaps = np.diff(places) * size / span
        assert np.all(gaps > 40), (low, span, labels)
        for spacing, rest in groups[1:]:
            assert set(axis.tickStrings(rest, 1, spacing)) <= {""}


# --- 設定 ---


def test_only_the_related_fields_are_shown(qtbot, opened):
    dialog = opened(RAW)
    names = {"upper", "order", "taps", "stop", "stop_upper", "transition", "attenuation", "ripple"}

    def shown(band, method, sizing):
        dialog.band.setCurrentText(band.value)
        dialog.method.setCurrentText(method.value)
        dialog.sizing.setCurrentText(sizing.value)
        return {n for n in names if getattr(dialog, n).isVisible()}

    given, needed = Sizing
    assert shown(Band.LOWPASS, Method.BUTTERWORTH, given) == {"order"}
    assert shown(Band.BANDPASS, Method.CHEBYSHEV, given) == {"upper", "order", "ripple"}
    assert shown(Band.HIGHPASS, Method.BESSEL, needed) == {"stop", "attenuation"}
    two = {"upper", "stop", "stop_upper", "attenuation"}
    assert shown(Band.BANDSTOP, Method.BUTTERWORTH, needed) == two
    assert shown(Band.LOWPASS, Method.FIR, given) == {"taps", "attenuation"}
    assert shown(Band.LOWPASS, Method.FIR, needed) == {"transition", "attenuation"}
    settled(qtbot, dialog)


def test_every_field_reaches_the_design(qtbot, opened):
    dialog = opened(RAW)
    dialog.band.setCurrentText(Band.BANDSTOP.value)
    dialog.method.setCurrentText(Method.CHEBYSHEV.value)
    dialog.sizing.setCurrentText(Sizing.NEEDED.value)
    texts = {"cutoff": "50", "upper": "72", "stop": "58", "stop_upper": "62"}
    fill(qtbot, dialog, **texts, attenuation="35", ripple="0.3")
    expected = design_iir(
        Band.BANDSTOP, (50, 72), 1000, family=Family.CHEBYSHEV, ripple=0.3, stopband=(58, 62),
        attenuation=35,
    ).apply(RAW, from_zero=True)  # fmt: skip
    dialog.run.setCurrentText(Run.ZERO.value)
    settled(qtbot, dialog)
    assert np.array_equal(dialog._outcome.variables[0].values, expected.value.values)
    assert "漣波 0.3 dB" in dialog._outcome.variables[0].note
    dialog.method.setCurrentText(Method.FIR.value)
    fill(qtbot, dialog, transition="11")
    expected = design_fir(Band.BANDSTOP, (50, 72), 1000, transition=11, attenuation=35)
    values = expected.apply(RAW, from_zero=True).value.values
    assert np.array_equal(dialog._outcome.variables[0].values, values)
    dialog.sizing.setCurrentText(Sizing.GIVEN.value)
    dialog.taps.setValue(301)
    settled(qtbot, dialog)
    assert value(dialog, "點數") == 301


def test_cutoff_follows_the_sample_rate_until_filled(qtbot, opened):
    slow = Variable("慢", np.sin(T * 10), None, T * 1000 / 7)
    dialog = opened(RAW, slow)
    dialog.source.setCurrentIndex(1)
    settled(qtbot, dialog)
    assert dialog.cutoff.placeholderText() == "0.7" and dialog._outcome.block[1]["cutoff"] == 0.7
    dialog.band.setCurrentText(Band.BANDPASS.value)
    settled(qtbot, dialog)
    assert dialog._outcome.block[1]["upper"] == 1.4
    fill(qtbot, dialog, cutoff="0.5")
    dialog.source.setCurrentIndex(0)
    settled(qtbot, dialog)
    assert dialog._outcome.block[1]["cutoff"] == 0.5
    assert default_cutoff(1e6 / 3) == (33_000, 67_000)


def test_problems_are_explained_and_hidden_fields_ignored(qtbot, opened):
    uneven = Variable("不固定", RAW.values, None, T**2 + T)
    dialog = opened(RAW, uneven, place=lambda *_: pytest.fail("不應加入"))

    def problem(text):
        settled(qtbot, dialog)
        assert text in dialog.message.text() and "修正方式" in dialog.message.text()
        assert rows(dialog) == [] and dialog.chart.items == []
        for button in (dialog.add_button, dialog.place_button, dialog.copy_button):
            assert not button.isEnabled()
        dialog.place_block()

    dialog.sizing.setCurrentText(Sizing.NEEDED.value)
    problem("沒有填入阻帶的頻率")
    fill(qtbot, dialog, stop="50")
    problem("必須高於截止頻率")
    fill(qtbot, dialog, stop="x1")
    problem("「x1」不是數字")
    dialog.sizing.setCurrentText(Sizing.GIVEN.value)
    settled(qtbot, dialog)
    assert dialog.place_button.isEnabled()  # 沒有顯示的欄位不影響
    fill(qtbot, dialog, cutoff="500")
    problem("取樣率的一半")
    fill(qtbot, dialog, cutoff="100")
    dialog.method.setCurrentText(Method.FIR.value)
    dialog.taps.setValue(100)
    problem("偶數")
    dialog.sizing.setCurrentText(Sizing.NEEDED.value)
    problem("過渡帶的寬度")
    dialog.source.setCurrentIndex(1)
    problem("間隔不固定")


def test_temperature_without_its_mean_is_a_difference():
    low = analyse(WARM, FilterSettings(Band.LOWPASS, (10.0,)))
    assert low.variables[0].temperature is Temperature.ABSOLUTE and low.notes == ()
    high = analyse(WARM, FilterSettings(Band.HIGHPASS, (10.0,)))
    assert high.variables[0].temperature is Temperature.DIFFERENCE
    assert "溫差" in high.notes[-1]
    with pytest.raises(LabControlError, match="溫度"):
        analyse(WARM, FilterSettings(Band.LOWPASS, (10.0,), method=Method.CHEBYSHEV))


def test_without_a_diagram_there_is_no_button(opened):
    assert not opened(RAW).place_button.isVisible()


def test_nothing_to_filter_is_explained(qtbot, window, errors):  # noqa: F811
    window.show_workspace()
    assert not window._workspace.design_filter()
    assert "沒有可以分析的變數" in errors.pop() and errors == []
