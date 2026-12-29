"""由步階響應的紀錄整定 PID：以滑鼠與鍵盤操作，模型與增益和手算比對。資料都是計算產生的。"""

import cmath
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during
from test_time_response_gui import in_console

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import transfer_function
from labcontrol.analysis.tuning import ControllerKind, StepModel, fit_step_model, tune_pid
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.tuning_tool import (
    Goal,
    RecordSettings,
    TuningSettings,
    analyse,
    analyse_record,
    record_program,
)
from labcontrol.apps.workbench import Pick, SettingsError
from labcontrol.core.units import Temperature
from labcontrol.gui.tuning_dialog import TuningDialog

P, PI, PD, PID = ControllerKind
AUTO, CROSSOVER, BANDWIDTH = Goal
GAIN, TAU, DELAY = 0.8, 90.0, 12.5  # 延遲刻意不在取樣的時刻上


def risen(t):
    return -np.expm1(-np.maximum(t - DELAY, 0) / TAU)


TIME = np.arange(0, 700.0)
POWER = Variable("功率", np.where(TIME < 60, 30.0, 50.0), "%", TIME)
HEAT = Variable("溫度", 40 + 20 * GAIN * risen(TIME - 60), "degC", TIME, Temperature.ABSOLUTE)
# 第二次步階由 700 秒開始，往下 10
LONG = np.arange(0, 1400.0)
TWICE = Variable("u", np.where(LONG < 60, 30.0, np.where(LONG < 700, 50.0, 40.0)), time=LONG)
BOTH = Variable("y", 40 + 16 * risen(LONG - 60) - 8 * risen(LONG - 700), time=LONG)
PLANT = NamedSystem("馬達", transfer_function([8], [1, 2, 0]))


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, place=None, together=()):
        dialog = TuningDialog(items, chosen, place=place, together=together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def pi_by_hand(w, margin):
    """C(jw) = -exp(j margin) / P(jw)，P 包含準確的延遲。"""
    plant = GAIN * cmath.exp(-1j * w * DELAY) / (1 + 1j * w * TAU)
    wanted = -cmath.exp(1j * math.radians(margin)) / plant
    return wanted.real, -wanted.imag * w


def chart(outcome, title):
    return next(c for c in outcome.charts if c.title == title)


def trace(outcome, title, name):
    return next(t for t in chart(outcome, title).traces if t.name == name)


def value(outcome, name):
    return float(named_rows(outcome, name)[0][0])


# --- 完整的流程 ---


def test_record_is_tuned_with_the_mouse_and_the_console(qtbot, space):  # noqa: F811
    space.add_variables((PLANT, POWER, HEAT))
    space.select({"功率", "溫度"})
    placed = []
    space._place = lambda *block: placed.append(block) or "好"

    def act(dialog):
        # 一起選取時，像命令的是輸入
        assert (dialog.source.currentText(), dialog.command.currentText()) == ("溫度", "功率")
        pick(qtbot, dialog, dialog.kind, "PI")
        assert dialog.add_button.isEnabled()  # 有延遲，可以自動選擇速度
        pick(qtbot, dialog, dialog.goal, "交越頻率")
        fill(qtbot, dialog, dialog.frequency, "0.03")
        kp, ki = pi_by_hand(0.03, 60)
        shown = {row[0]: row[1:] for row in rows(dialog)}
        assert float(shown["受控體的倍率"][0]) == pytest.approx(GAIN, rel=1e-5)
        assert float(shown["受控體的延遲"][0]) == pytest.approx(DELAY, rel=1e-5)
        assert float(shown["受控體的時間常數"][0]) == pytest.approx(TAU, rel=1e-5)
        assert float(shown["比例增益 kp"][0]) == pytest.approx(kp, rel=1e-5)
        assert float(shown["積分增益 ki"][0]) == pytest.approx(ki, rel=1e-5)
        click(qtbot, dialog.place_button)
        ((block, params),) = placed
        assert block == "labcontrol.control.pid"
        assert (params["kp"], params["ki"]) == pytest.approx((kp, ki), rel=1e-6)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.tuning_action, act)
    kept = space.selected()
    assert [v.name for v in kept] == ["溫度_模型", "溫度_PI", "溫度_閉迴路", "溫度_步階響應"]
    assert "延遲 12.5 秒沒有包含" in kept[0].note and "「功率」" in kept[0].note
    in_console(qtbot, space, {"功率", "溫度"}, kept)
    assert space.shown == []


def test_system_is_used_when_nothing_suitable_is_selected(qtbot, space):  # noqa: F811
    space.add_variables((POWER, HEAT, PLANT))
    space.select(set())
    seen = []

    def act(dialog):
        seen.append(dialog.source.currentText())
        dialog.reject()

    during(qtbot, space.tuning_action, act)
    assert seen == ["馬達"]


# --- 欄位 ---


def test_fields_follow_the_kind_of_source(qtbot, opened):
    dialog = opened(PLANT, HEAT, POWER)
    record = {"command", "at", "stop"}

    def visible():
        every = (*record, "delay", "period", "margin", "element")
        return {name for name in every if getattr(dialog, name).isVisible()}

    assert visible() == {"delay", "period", "margin"}
    fill(qtbot, dialog, dialog.delay, "3")
    pick(qtbot, dialog, dialog.source, "溫度")
    assert visible() == {*record, "period", "margin"}
    # 模型已經包含延遲；沒有顯示的欄位不影響結果
    assert dialog.settings() == TuningSettings()
    assert dialog._outcome.block is not None
    fill(qtbot, dialog, dialog.at, "abc")
    assert "步階的時刻" in dialog.message.text() and not dialog.place_button.isEnabled()
    pick(qtbot, dialog, dialog.source, "馬達")
    assert dialog._outcome.block is not None and dialog.settings().delay == 3


def test_every_field_is_used(qtbot, opened):
    pair = np.column_stack([TWICE.values, BOTH.values])
    dialog = opened(Variable("紀錄", pair, time=LONG))
    label = dialog.form.labelForField(dialog.element)
    assert label.text() == "元素" and dialog.element.isVisible()
    assert "輸出與輸入都是「紀錄_1」" in dialog.message.text()
    pick(qtbot, dialog, dialog.element, "2")
    assert "改變了 2 次" in dialog.message.text() and not dialog.add_button.isEnabled()
    fill(qtbot, dialog, dialog.at, "700")
    fill(qtbot, dialog, dialog.stop, "1200")
    pick(qtbot, dialog, dialog.kind, "PI")
    fill(qtbot, dialog, dialog.period, "2")
    model = fit_step_model(BOTH, TWICE, at=700, stop=1200)
    assert (model.before, model.change, model.begin, model.end) == (50, -10, 700, 1200)
    expected = tune_pid(model, PI, phase_margin=60, sample_time=2)
    assert dialog._outcome.block[1] == expected.parameters
    assert dialog._outcome.variables[1].name == "紀錄_2_PI"
    shown = {row[0]: row for row in rows(dialog)}
    assert "700 秒由 50 變成 40" in shown["受控體的倍率"][3]
    assert "1200 秒" in shown["模型和紀錄的差距"][3]


def test_input_must_be_chosen(qtbot, opened):
    ramp = Variable("斜坡", TIME, time=TIME)
    dialog = opened(HEAT, ramp)
    assert dialog.command.currentText() == "還沒有選擇"
    assert "還沒有選擇受控體的輸入" in dialog.message.text()
    assert not dialog.add_button.isEnabled() and not dialog.place_button.isEnabled()
    with pytest.raises(SettingsError):
        analyse_record(HEAT, RecordSettings(), TuningSettings())


# --- 不能完成時 ---


def test_record_that_cannot_be_used_is_still_shown():
    rising = Variable("水位", np.maximum(TIME - 60, 0), "cm", TIME)
    outcome = analyse_record(rising, RecordSettings((), Pick(POWER)), TuningSettings(PI))
    assert "往同一個方向" in outcome.problem
    assert [c.title for c in outcome.charts] == ["紀錄與模型", "受控體的輸入"]
    assert [t.name for t in outcome.charts[0].traces] == ["水位"]
    assert outcome.rows == outcome.variables == () and outcome.block is None


def test_model_is_kept_when_it_cannot_be_tuned(qtbot, opened):
    quick = Variable("轉速", 3 * -np.expm1(-np.maximum(TIME - 60, 0) / 90), "rpm", TIME)
    dialog = opened(quick, POWER, place=lambda *block: "好")
    pick(qtbot, dialog, dialog.kind, "PI")
    # 沒有延遲的一階系統不能自動選擇速度；模型仍列出，也可以加入工作區
    assert "沒有限制速度" in dialog.message.text()
    assert [row[0] for row in rows(dialog)] == [
        "受控體的倍率", "受控體的延遲", "受控體的時間常數", "模型和紀錄的差距",
    ]  # fmt: skip
    assert not dialog.place_button.isEnabled()
    click(qtbot, dialog.add_button)
    (model,) = dialog.variables
    assert model.name == "轉速_模型" and "沒有包含" not in model.note
    assert model.system.steady_gain == pytest.approx(0.15, rel=1e-5)


def test_frequency_response_of_the_plant_contains_the_delay():
    """選擇頻率時須看得到延遲造成的相位落後。"""
    chosen = TuningSettings(PI, CROSSOVER, 1.0)  # 太快，相位不夠
    record = analyse_record(HEAT, RecordSettings((), Pick(POWER)), chosen)
    item = NamedSystem("G", transfer_function([GAIN], [TAU, 1]))
    system = analyse(item, TuningSettings(PI, CROSSOVER, 1.0, delay=DELAY))
    for outcome in (record, system):
        assert outcome.problem
        size, phase = (trace(outcome, f"受控體的{n}", n) for n in ("倍率", "相位"))
        w = phase.x
        exact = -np.degrees(np.arctan(w * TAU) + w * DELAY)
        np.testing.assert_allclose(phase.y, exact, rtol=1e-4)
        assert w[-1] == pytest.approx(2 * math.pi / DELAY)
        exact = GAIN / np.hypot(1, w * TAU)
        np.testing.assert_allclose(10 ** (size.y / 20), exact, rtol=1e-4)
    # 延遲比受控體的變化慢很多時，只畫到落後 360 度
    slow = analyse(PLANT, TuningSettings(PI, CROSSOVER, 1.0, delay=40.0))
    assert slow.problem
    w = trace(slow, "受控體的相位", "相位").x
    assert 0.9 * 2 * math.pi / 40 < w[-1] <= 2 * math.pi / 40


def test_frequency_response_of_a_sampled_plant_stops_at_half_the_rate():
    item = NamedSystem("D", transfer_function([0.2], [1, -0.9], 0.1))
    outcome = analyse(item, TuningSettings(PI, CROSSOVER, 25.0, delay=0.1))
    assert outcome.problem
    phase = trace(outcome, "受控體的相位", "相位")
    assert phase.x[-1] <= math.pi / 0.1 * (1 + 1e-12)
    z = np.exp(1j * phase.x * 0.1)
    exact = np.unwrap(np.angle(0.2 / (z - 0.9))) - phase.x * 0.1
    np.testing.assert_allclose(np.radians(phase.y), exact, atol=1e-6)


# --- 圖與表格 ---


def test_model_is_drawn_over_the_record():
    values = HEAT.values.copy()
    values[200:220] = np.nan
    values[5] = np.nan
    gaps = Variable("溫度", values, "degC", TIME, Temperature.ABSOLUTE)
    outcome = analyse_record(gaps, RecordSettings((), Pick(POWER)), TuningSettings(PI))
    drawn = chart(outcome, "紀錄與模型")
    assert drawn.y_label == "溫度 (degC)"
    record, model = drawn.traces
    assert np.isnan(record.y[200:220]).all() and np.array_equal(record.x, TIME)
    np.testing.assert_allclose(model.y, 40 + 16 * risen(model.x - 60), atol=1e-4)
    assert (model.x[0], model.x[-1]) == (60, 699)
    # 開始改變的時刻不在取樣的時刻上，仍有一個點
    assert abs(model.x - (60 + DELAY)).min() < 1e-3
    given = trace(outcome, "受控體的輸入", "功率")
    at = given.x == 60
    assert given.y[at].tolist() == [30, 50]  # 垂直的跳變
    assert chart(outcome, "受控體的輸入").y_label == "功率 (%)"


def test_model_is_drawn_only_where_the_record_was_used():
    record = RecordSettings((), Pick(TWICE), 60.0, 500.0)
    outcome = analyse_record(BOTH, record, TuningSettings(PI))
    x = trace(outcome, "紀錄與模型", "模型").x
    assert (x[0], x[-1]) == (60, 500)
    assert trace(outcome, "紀錄與模型", "y").x[-1] == 1399


def test_model_curve_formula():
    model = StepModel(2, 3, 0.5, initial=10, begin=1, change=-4)
    t = np.array([0, 1.5, 4.5])
    np.testing.assert_allclose(model.response(t), [10, 10, 10 - 8 * (1 - math.exp(-1))])
    unit = StepModel(2, 3, 0.5)
    np.testing.assert_allclose(unit.response([0.5, 3.5]), [0, 2 * (1 - math.exp(-1))])


def test_residual_is_listed_in_percent():
    noise = 0.16 * np.random.default_rng(5).standard_normal(len(TIME))
    noisy = Variable("溫度", HEAT.values + noise, time=TIME)
    outcome = analyse_record(noisy, RecordSettings((), Pick(POWER)), TuningSettings(PI))
    assert value(outcome, "模型和紀錄的差距") == pytest.approx(1, rel=0.1)  # 0.16 / 16


@pytest.mark.parametrize(
    ("above", "below", "expected"),
    [
        ("degC", "%", "degC/%"),
        (None, "V", "1/V"),
        ("mm", None, "mm"),
        ("mm", "1", "mm"),
        ("mm", "mm", ""),
        (None, None, ""),
        ("degC", "m/s", "degC/(m/s)"),
    ],
)
def test_unit_of_the_gain(above, below, expected):
    kind = Temperature.ABSOLUTE if above == "degC" else None
    output = Variable("y", HEAT.values, above, TIME, kind)
    command = Variable("u", POWER.values, below, TIME)
    outcome = analyse_record(output, RecordSettings((), Pick(command)), TuningSettings(PI))
    assert named_rows(outcome, "受控體的倍率")[0][1] == expected
    units = {above, below} - {None, "1"}
    assert any("增益依紀錄的單位" in n for n in outcome.notes) == bool(units)
    # 單位相同時，可能誤把設定值當成輸入
    assert any("不是控制器的設定值" in n for n in outcome.notes) == (above == below == "mm")


def test_delay_of_the_record_is_not_added_again():
    """模型已經包含延遲，設定中的延遲不使用。"""
    record = RecordSettings((), Pick(POWER))
    outcome = analyse_record(HEAT, record, TuningSettings(PI, delay=5.0))
    assert outcome.block == analyse_record(HEAT, record, TuningSettings(PI)).block
    assert "72.5 秒開始改變" in named_rows(outcome, "受控體的延遲")[0][2]


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize(
    ("output", "record", "settings"),
    [
        (HEAT, RecordSettings((), Pick(POWER)), TuningSettings(PI)),
        (BOTH, RecordSettings((), Pick(TWICE), 700.0, 1200.0), TuningSettings(PID)),
        (
            Variable("model", np.column_stack([TWICE.values, BOTH.values]), time=LONG),
            None,
            TuningSettings(PI, CROSSOVER, 0.03, 55.0, 0.0, 2.0),
        ),
        (
            Variable("fit_step_model", HEAT.values, time=TIME),
            RecordSettings((), Pick(POWER)),
            TuningSettings(P, CROSSOVER, 0.03),
        ),
    ],
)
def test_program_gives_the_same_result(output, record, settings, capsys):
    if record is None:  # 輸出與輸入在同一個變數中
        record = RecordSettings((1,), Pick(output, (0,)), 60.0)
    known = {output.name: output, record.command.variable.name: record.command.variable}
    exec(record_program(output, record, settings), known)
    outcome = analyse_record(output, record, settings)
    assert not outcome.problem
    *systems, step = outcome.variables
    assert len(systems) == 3
    for item in systems:
        same_system(item.system, known[item.name])
    assert np.array_equal(step.values, known[step.name].values)
    assert np.array_equal(step.time, known[step.name].time)
    assert str(outcome.block[1]) in capsys.readouterr().out
