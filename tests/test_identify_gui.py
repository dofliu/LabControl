"""系統識別的介面：以滑鼠與鍵盤操作，結果和已知的系統及手算比對。資料都是程式產生的。"""

import math

import numpy as np
import pytest
import scipy.signal

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem
from test_main_window import errors  # noqa: F401
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during
from test_time_response_gui import in_console

from labcontrol.analysis.identification import (
    identify_state_space,
    identify_transfer_function,
    validate,
)
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import transfer_function
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.identify_tool import (
    Check,
    IdentifySettings,
    Shape,
    analyse,
    program,
    usual_checks,
    usual_input,
)
from labcontrol.apps.workbench import Pick, SettingsError, picks
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature
from labcontrol.gui.identify_dialog import IdentifyDialog

STEP, GAIN, SLOW, FAST = 0.02, 20.0, 0.5, 0.05  # 20 / ((0.5 s + 1)(0.05 s + 1))


def motor(seed, count=900, noise=0.5, lag=0, start=0.0, names=("轉速", "電壓"), offset=0.0):
    """馬達的轉速與電壓；離散的係數由部分分式手算，不使用被測的程式。"""
    random = np.random.default_rng(seed)
    voltage = np.repeat(random.choice([3.0, 6.0], count // 15), 15)
    late = np.concatenate([np.zeros(lag), voltage[: count - lag]])
    speed = np.full(count, offset)
    for tau, share in ((SLOW, SLOW / (SLOW - FAST)), (FAST, -FAST / (SLOW - FAST))):
        a = math.exp(-STEP / tau)
        speed += scipy.signal.lfilter([0, GAIN * share * (1 - a)], [1, -a], late)
    time = start + np.arange(count) * STEP
    return (
        Variable(names[0], speed + random.normal(0, noise, count), "rad/s", time),
        Variable(names[1], voltage, "V", time),
    )


SPEED, VOLTAGE = motor(1)
SPEED_2, VOLTAGE_2 = motor(2, 600, names=("轉速2", "電壓2"))
GIVEN = {"command": Pick(VOLTAGE)}


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, together=()):
        dialog = IdentifyDialog(items, chosen, together=together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def chart(outcome, title):
    return next(c for c in outcome.charts if c.title == title)


def curve(outcome, title, name):
    return next(t for t in chart(outcome, title).traces if t.name == name)


def cut(variable, inside):
    return Variable(
        variable.name, variable.values[inside], variable.unit, variable.time[inside],
        variable.temperature,
    )  # fmt: skip


def bits(one, other):
    assert np.array_equal(np.asarray(one), np.asarray(other))


# --- 完整的流程 ---


@pytest.mark.parametrize("check", [Check.LATER, Check.OTHER])
def test_motor_is_identified_with_the_mouse_and_the_console(qtbot, space, check):  # noqa: F811
    space.add_variables((VOLTAGE, SPEED, VOLTAGE_2, SPEED_2))
    space.select({"轉速", "電壓"})

    def act(dialog):
        # 一起選取時，像命令的是輸入
        assert (dialog.source.currentText(), dialog.command.currentText()) == ("轉速", "電壓")
        assert dialog.check.currentData() is Check.LATER
        if check is Check.OTHER:
            pick(qtbot, dialog, dialog.check, check.value)
            chosen = dialog.other_output.currentText(), dialog.other_input.currentText()
            assert chosen == ("轉速2", "電壓2")
        shown = {row[0]: row[1:] for row in rows(dialog)}
        for name, tau in (("極點 1", SLOW), ("極點 2", FAST)):
            value, spread = map(float, shown[name][:2])
            assert abs(value + 1 / tau) < 4 * spread < 0.3 / tau
            shared = float(shown[name][3].removeprefix("時間常數 ").split()[0])
            assert shared == pytest.approx(-1 / value, rel=1e-4)
        value, spread = map(float, shown["穩態增益"][:2])
        assert abs(value - GAIN) < 4 * spread < 1 and shown["穩態增益"][2] == "rad/s/V"
        assert float(shown["識別的殘差"][0]) == pytest.approx(0.5, rel=0.1)
        assert float(shown["檢查的殘差"][0]) == pytest.approx(0.5, rel=0.15)
        assert float(shown["1 階"][0]) > 3 * float(shown["2 階"][0])
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.identify_action, act)
    kept = space.selected()
    names = ["轉速_識別", "轉速_識別_連續", "轉速_模擬", "轉速_殘差", "轉速_檢查"]
    assert [v.name for v in kept] == names
    system = kept[1].system
    assert kept[0].system.sample_time == STEP and system.continuous
    assert np.sort(system.poles.real) == pytest.approx([-1 / FAST, -1 / SLOW], rel=0.1)
    sources = {"轉速", "電壓"} | ({"轉速2", "電壓2"} if check is Check.OTHER else set())
    in_console(qtbot, space, sources, kept)
    assert space.shown == []


def test_workspace_without_records_says_what_is_needed(qtbot, space):  # noqa: F811
    space.add_variables((NamedSystem("G", transfer_function([1], [1, 1])),))
    space.identify_action.trigger()
    assert "有時間的實數資料" in space.shown[0]


# --- 欄位 ---


def test_fields_follow_the_model_and_the_check(qtbot, opened):
    dialog = opened(SPEED, VOLTAGE)
    every = ("zeros", "delay", "feedthrough", "until", "other_output", "other_input")

    def visible():
        return {name for name in every if getattr(dialog, name).isVisible()}

    assert visible() == {"zeros", "delay", "until"}
    fill(qtbot, dialog, dialog.delay, "abc")
    assert "延遲" in dialog.message.text() and not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.shape, "狀態空間")
    # 沒有顯示的欄位不影響結果
    assert visible() == {"feedthrough", "until"} and dialog.add_button.isEnabled()
    fill(qtbot, dialog, dialog.until, "abc")
    assert "識別使用到" in dialog.message.text() and not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.check, "另一份紀錄")
    assert visible() == {"feedthrough", "other_output", "other_input"}
    assert not dialog.more_checks.isVisible()  # 沒有其他的輸入與輸出
    assert "還沒有選擇檢查的輸出" in dialog.message.text()
    pick(qtbot, dialog, dialog.check, "不檢查")
    assert visible() == {"feedthrough"} and dialog.add_button.isEnabled()
    assert "沒有以另一組資料檢查" in dialog.message.text()


def test_every_field_is_used(qtbot, opened):
    pair = np.column_stack([SPEED.values, SPEED.values + 5])
    dialog = opened(Variable("紀錄", pair, "rad/s", SPEED.time), VOLTAGE)
    pick(qtbot, dialog, dialog.element, "2")
    dialog.order.setValue(3)
    dialog.zeros.setValue(1)
    settled(qtbot, dialog)
    fill(qtbot, dialog, dialog.delay, "0.02")
    fill(qtbot, dialog, dialog.until, "9.99")
    click(qtbot, dialog.offset)
    settled(qtbot, dialog)
    settings = dialog.settings()
    assert (settings.element, settings.order, settings.zeros) == ((1,), 3, 1)
    assert (settings.delay, settings.until, settings.offset) == (0.02, 9.99, False)
    first = SPEED.time < 9.99
    second = Variable("紀錄_2", pair[:, 1], "rad/s", SPEED.time)
    model = identify_transfer_function(
        cut(second, first), cut(VOLTAGE, first), 3, 1, delay=0.02, offset=False
    )
    check = validate(model, cut(second, ~first), cut(VOLTAGE, ~first))
    system, *_, checked = dialog._outcome.variables
    bits(system.system.numerator, model.system.numerator)
    bits(system.system.denominator, model.system.denominator)
    bits(checked.values, check.simulated[0].values)
    bits(checked.time, check.simulated[0].time)
    assert "延遲 0.02 秒沒有包含" in system.note
    assert not named_rows(dialog._outcome, "輸出的偏移")

    pick(qtbot, dialog, dialog.shape, "狀態空間")
    dialog.order.setValue(2)
    click(qtbot, dialog.feedthrough)
    settled(qtbot, dialog)
    model = identify_state_space(
        cut(second, first), cut(VOLTAGE, first), 2, feedthrough=True, offset=False
    )
    bits(dialog._outcome.variables[0].system.a, model.system.a)
    bits(dialog._outcome.variables[0].system.d, model.system.d)
    assert model.system.d.any()


def test_records_for_checking_follow_the_input(qtbot, opened):
    other = Variable("溫度", SPEED.values, "degC", SPEED.time, Temperature.ABSOLUTE)
    dialog = opened(SPEED, other, VOLTAGE, SPEED_2, VOLTAGE_2, chosen=SPEED)
    for box in (dialog.command, dialog.other_output, dialog.other_input):
        box.setCurrentIndex(box.findText("還沒有選擇"))
    assert "還沒有選擇輸入" in dialog.message.text()
    assert dialog.other_output.currentText() == "還沒有選擇"
    pick(qtbot, dialog, dialog.command, "電壓")
    # 目前沒有選擇時才自動選擇
    assert dialog.other_output.currentData().variable is SPEED_2
    assert dialog.other_input.currentData().variable is VOLTAGE_2
    dialog.other_output.setCurrentIndex(dialog.other_output.findText("溫度"))
    pick(qtbot, dialog, dialog.command, "電壓2")
    assert dialog.other_output.currentText() == "溫度"


def test_input_that_is_not_a_command_is_selected(qtbot, opened):
    sweep = Variable("掃頻", np.sin(SPEED.time**2), "V", SPEED.time)
    assert opened(SPEED, sweep).command.currentText() == "掃頻"


# --- 自動選擇變數 ---


def test_usual_input():
    noise = np.random.default_rng(3).normal(size=900)
    sweep = Variable("掃頻", noise, "V", SPEED.time)
    third = Variable("電流", noise, "A", SPEED.time)
    away = Variable("別次", VOLTAGE.values, "V", SPEED.time + 1)
    assert usual_input(SPEED, picks([away, sweep, VOLTAGE])) == 2
    assert usual_input(SPEED, picks([away, sweep])) == 1  # 時刻相同的只有一個
    assert usual_input(SPEED, picks([sweep, third])) is None
    assert usual_input(SPEED, picks([sweep, third]), [third, SPEED]) == 1
    assert usual_input(SPEED, picks([away])) is None


def test_usual_checks():
    def chosen(*items, together=()):
        found = usual_checks([Pick(SPEED)], [Pick(VOLTAGE)], picks(items), together)
        return found and [p.variable.name for p in found]

    assert chosen(SPEED, VOLTAGE, VOLTAGE_2, SPEED_2) == ["轉速2", "電壓2"]
    assert chosen(SPEED, VOLTAGE, SPEED_2) is None
    late = Variable("晚", VOLTAGE_2.values, "V", VOLTAGE_2.time + 1)
    assert chosen(SPEED_2, late) is None
    current = Variable("電流2", VOLTAGE_2.values, "A", VOLTAGE_2.time)
    assert chosen(SPEED_2, current) is None  # 單位和識別的輸入不同
    more = motor(3, 600, names=("轉速3", "電壓3"))
    assert chosen(SPEED_2, VOLTAGE_2, *more) == ["轉速2", "電壓2"]
    assert chosen(SPEED_2, VOLTAGE_2, *more, together=more) == ["轉速3", "電壓3"]
    # 沒有單位時，由像命令的程度分辨
    bare = [Variable(v.name, v.values, None, v.time) for v in (SPEED, VOLTAGE, VOLTAGE_2, SPEED_2)]
    found = usual_checks([Pick(bare[0])], [Pick(bare[1])], picks(bare))
    assert [p.variable.name for p in found] == ["轉速2", "電壓2"]


# --- 切開紀錄 ---


def test_record_is_split_without_overlap():
    outcome = analyse(SPEED, IdentifySettings(**GIVEN))
    used, checked = (curve(outcome, title, "轉速") for title in ("識別", "檢查"))
    bits(np.concatenate([used.x, checked.x]), SPEED.time)
    bits(np.concatenate([used.y, checked.y]), SPEED.values)
    assert len(used.x) == 600
    # 剛好在取樣的時刻時包含該筆，即使時間有捨入誤差
    assert SPEED.time[301] > 6.02
    for count, until in ((302, 6.02), (344, 6.86), (344, 6.87)):
        outcome = analyse(SPEED, IdentifySettings(**GIVEN, until=until))
        assert len(curve(outcome, "識別", "轉速").x) == count


@pytest.mark.parametrize("until", [-1.0, 17.98, 100.0, math.nan, math.inf])
def test_split_must_leave_both_parts(until):
    for run in (analyse, program):
        with pytest.raises(SettingsError, match="沒有把紀錄分成兩段"):
            run(SPEED, IdentifySettings(**GIVEN, until=until))


# --- 檢查 ---


def test_changed_system_is_found_by_the_check():
    changed = Variable("轉速2", 1.3 * SPEED_2.values, "rad/s", SPEED_2.time)
    outcome = analyse(
        SPEED,
        IdentifySettings(
            **GIVEN, check=Check.OTHER, other_output=Pick(changed), other_input=Pick(VOLTAGE_2)
        ),
    )
    assert any(n.startswith("檢查的資料：") and "倍" in n for n in outcome.notes)
    assert float(named_rows(outcome, "檢查的殘差")[0][0]) > 2


def test_other_record_uses_its_own_unit():
    volts = Variable("電壓2", 1000 * VOLTAGE_2.values, "mV", VOLTAGE_2.time)
    results = [
        analyse(
            SPEED,
            IdentifySettings(
                **GIVEN, check=Check.OTHER, other_output=Pick(SPEED_2), other_input=Pick(given)
            ),
        )
        for given in (VOLTAGE_2, volts)
    ]
    one, other = (r.variables[-1].values for r in results)
    assert one == pytest.approx(other, rel=1e-12)


def test_failed_check_keeps_the_model():
    slow = [Variable(v.name, v.values, v.unit, 2 * v.time) for v in (SPEED_2, VOLTAGE_2)]
    settings = IdentifySettings(
        **GIVEN, check=Check.OTHER, other_output=Pick(slow[0]), other_input=Pick(slow[1])
    )
    outcome = analyse(SPEED, settings)
    assert any("沒有完成檢查" in n and "取樣週期" in n for n in outcome.notes)
    assert [v.name for v in outcome.variables][-1] == "轉速_殘差"
    assert [t.name for t in chart(outcome, "檢查").traces] == ["轉速2"]
    assert not outcome.problem and not named_rows(outcome, "檢查的殘差")


def test_same_record_cannot_be_the_check():
    settings = IdentifySettings(
        **GIVEN, check=Check.OTHER, other_output=Pick(SPEED), other_input=Pick(VOLTAGE)
    )
    with pytest.raises(SettingsError, match="和識別的都是「轉速」"):
        analyse(SPEED, settings)
    settings = IdentifySettings(**GIVEN, check=Check.OTHER, other_output=Pick(SPEED_2))
    with pytest.raises(SettingsError, match="檢查的輸入"):
        analyse(SPEED, settings)


# --- 表格與圖 ---


def test_orders_are_compared():
    outcome = analyse(SPEED, IdentifySettings(**GIVEN, order=3, zeros=2, check=Check.NOTHING))
    marks = curve(outcome, "階數的比較", "識別")
    bits(marks.x, [1, 2, 3])
    # 零點不可多於極點，因此較低的階數使用較少的零點
    trials = [identify_transfer_function(SPEED, VOLTAGE, n, z) for n, z in ((1, 1), (2, 2), (3, 2))]
    bits(marks.y, [t.residual_std[0] for t in trials])
    assert f"BIC {trials[0].criterion:.6g}" in named_rows(outcome, "1 階")[0][3]
    assert any("2 階的 BIC 較小" in n for n in outcome.notes)
    single = analyse(SPEED, IdentifySettings(**GIVEN, order=1))
    assert "階數的比較" not in [c.title for c in single.charts]
    assert not any("BIC 較小" in n for n in single.notes)


def test_rows_of_an_oscillating_system():
    a, w = 0.6, math.sqrt(4 - 0.36)  # 4 / (s² + 1.2 s + 4)
    top, bottom, _ = scipy.signal.cont2discrete(([4.0], [1.0, 1.2, 4.0]), 0.1)
    random = np.random.default_rng(5)
    u = np.repeat(random.choice([-1.0, 1.0], 100), 6)
    y = scipy.signal.lfilter(top.ravel(), bottom, u) + 7 + random.normal(0, 0.01, 600)
    time = np.arange(600) * 0.1
    given = Variable("u", u, time=time)
    outcome = analyse(Variable("y", y, time=time), IdentifySettings(command=Pick(given)))
    ((value, spread, unit, text),) = named_rows(outcome, "極點")  # 共軛的一對只列一次
    real, imag = map(float, value.removesuffix("j").split(" ± "))
    assert (real, imag) == pytest.approx((-a, w), rel=0.02) and unit == "rad/s"
    assert spread.count("0.0") == 2 and "阻尼比 0.3" in text
    assert float(named_rows(outcome, "輸出的偏移")[0][0]) == pytest.approx(7, abs=0.01)
    found = [float(named_rows(outcome, f"分母{n}")[0][0]) for n in (" z^1 的係數", "的常數項")]
    assert found == pytest.approx(bottom[1:], rel=0.01)
    found = [float(named_rows(outcome, f"分子{n}")[0][0]) for n in (" z^1 的係數", "的常數項")]
    assert found == pytest.approx(top.ravel()[1:], rel=0.1)
    assert not named_rows(outcome, "分母 z^2 的係數")


def test_alternating_pole_has_no_continuous_system():
    random = np.random.default_rng(6)
    u = random.choice([-1.0, 1.0], 600)
    y = scipy.signal.lfilter([0, 1], [1, 0.5], u) + random.normal(0, 0.01, 600)
    time = np.arange(600) * 0.1
    given = Variable("u", u, time=time)
    output = Variable("y", y, time=time)
    outcome = analyse(output, IdentifySettings(command=Pick(given), order=1))
    ((value, _, unit, text),) = named_rows(outcome, "極點")
    assert float(value) == pytest.approx(-0.5, abs=0.01) and unit == ""
    assert "正負交替" in text
    assert [v.name for v in outcome.variables][:2] == ["y_識別", "y_模擬"]
    assert any("沒有連續的系統" in n for n in outcome.notes)


def test_frequency_response_includes_the_delay():
    speed, voltage = motor(4, lag=5)
    settings = IdentifySettings(command=Pick(voltage), delay=5 * STEP, check=Check.NOTHING)
    outcome = analyse(speed, settings)
    size, phase = curve(outcome, "倍率", "倍率"), curve(outcome, "相位", "相位")
    # 零階保持在頻率不高時，相當於再延遲半個取樣週期
    w = 2.0
    true = GAIN / ((1j * w * SLOW + 1) * (1j * w * FAST + 1))
    lag = math.degrees(w * (5.5 * STEP))
    assert np.interp(w, size.x, size.y) == pytest.approx(20 * math.log10(abs(true)), abs=0.1)
    wanted = math.degrees(np.angle(true)) - lag
    assert np.interp(w, phase.x, phase.y) == pytest.approx(wanted, abs=1)
    low, high = (t for t in chart(outcome, "倍率").traces if t.name == "± 標準差")
    model = identify_transfer_function(speed, voltage, 2, delay=5 * STEP)
    value, spread = (v.ravel() for v in model.frequency_response(size.x))
    inside = np.isfinite(low.y)
    assert inside.any() and high.joined
    assert 10 ** (low.y[inside] / 20) == pytest.approx((abs(value) - spread)[inside])
    assert 10 ** (high.y / 20) == pytest.approx(abs(value) + spread)


# --- 不能識別 ---


def test_records_that_cannot_be_used_are_still_shown():
    flat = Variable("電壓", np.full(900, 3.0), "V", SPEED.time)
    away = Variable("電壓", VOLTAGE.values, "V", SPEED.time + 0.01)
    missing = Variable("電壓", np.where(SPEED.time == 1, np.nan, VOLTAGE.values), "V", SPEED.time)
    short = Variable("電壓", VOLTAGE.values[:50], "V", SPEED.time[:50])
    for given, reason in (
        (flat, "激發不足"), (away, "時刻不同"), (missing, "NaN"), (short, "50 筆")
    ):  # fmt: skip
        outcome = analyse(SPEED, IdentifySettings(command=Pick(given)))
        assert reason in outcome.problem and not outcome.variables and not outcome.rows
        assert [c.title for c in outcome.charts] == ["識別", "輸入"]


@pytest.mark.parametrize("delay", [-0.02, 0.013, math.nan, math.inf])
def test_wrong_delay_is_explained(delay):
    outcome = analyse(SPEED, IdentifySettings(**GIVEN, delay=delay))
    assert "延遲" in outcome.problem


def test_messages_do_not_use_python_names(qtbot, opened):
    # 取樣比系統的變化快很多時，轉移函數的係數沒有足夠的有效位數
    time = np.arange(3000) * 1e-4
    random = np.random.default_rng(1)
    u = np.repeat(random.choice([-1.0, 1.0], 30), 100)
    y = u.copy()
    for tau in (0.01, 0.02, 0.03, 0.04, 0.05):
        a = math.exp(-1e-4 / tau)
        y = scipy.signal.lfilter([0, 1 - a], [1, -a], y)
    given = Variable("u", u, time=time)
    settings = IdentifySettings(command=Pick(given), order=5)
    outcome = analyse(Variable("y", y + random.normal(0, 1e-4, 3000), time=time), settings)
    for text in (outcome.problem or "", *outcome.notes):
        assert "identify_" not in text and "frequency_response" not in text


# --- 對應的 Python 程式 ---


def test_program_gives_the_same_result(capsys):
    pair = Variable("紀錄", np.column_stack([VOLTAGE.values, SPEED.values]), None, SPEED.time)
    other = {"check": Check.OTHER, "other_output": Pick(SPEED_2), "other_input": Pick(VOLTAGE_2)}
    # 名稱和程式使用的函式與暫時的變數相同
    named = [Variable(n, v.values, v.unit, v.time) for n, v in
             (("model", SPEED), ("select_time", VOLTAGE))]  # fmt: skip
    cases = [
        (SPEED, IdentifySettings(**GIVEN, until=5.0, zeros=2, offset=False)),
        (SPEED, IdentifySettings(**GIVEN, delay=0.04, order=1, check=Check.NOTHING)),
        (SPEED, IdentifySettings(**GIVEN, shape=Shape.MATRICES, feedthrough=True, **other)),
        (pair, IdentifySettings(element=(1,), command=Pick(pair, (0,)))),
        (named[0], IdentifySettings(command=Pick(named[1]))),
    ]
    for output, settings in cases:
        outcome = analyse(output, settings)
        assert not outcome.problem
        given = [output, settings.command.variable, SPEED_2, VOLTAGE_2]
        scope = {v.name: v for v in given}
        exec(program(output, settings), scope)
        for item in outcome.variables:
            got = scope[item.name]
            if isinstance(item, NamedSystem):
                assert got.sample_time == item.system.sample_time
                for name in "abcd":
                    bits(getattr(got, name), getattr(item.system, name))
            else:
                assert (got.name, got.unit) == (item.name, item.unit)
                bits(got.values, item.values)
                bits(got.time, item.time)
    capsys.readouterr()


def test_program_continues_when_a_part_fails(capsys):
    slow = [Variable(v.name, v.values, v.unit, 2 * v.time) for v in (SPEED_2, VOLTAGE_2)]
    settings = IdentifySettings(
        **GIVEN, check=Check.OTHER, other_output=Pick(slow[0]), other_input=Pick(slow[1])
    )
    scope = {v.name: v for v in (SPEED, VOLTAGE, *slow)}
    exec(program(SPEED, settings), scope)
    assert "取樣週期" in capsys.readouterr().out
    assert "轉速_識別" in scope and "轉速_檢查" not in scope
    with pytest.raises(LabControlError):
        program(SPEED, IdentifySettings())


# --- 多個輸入與輸出 ---

LEAK, FLOW, PUMP = 0.05, 0.1, 0.02  # 兩個相同而且相通的水槽；1/s、1/s、m/s/V
MODES = (LEAK, LEAK + 2 * FLOW)  # 水位的和與差各自是一階系統
OWN, CROSS = (PUMP / 2 * (1 / MODES[0] + sign / MODES[1]) for sign in (1, -1))


def tanks(seed, count=900, noise=0.002, suffix="", start=0.0):
    """兩個水槽的水位與兩個泵的電壓；由水位的和與差手算，不使用被測的程式。"""
    random = np.random.default_rng(seed)
    pumps = np.repeat(random.choice([1.0, 3.0], (2, count // 10)), 10, axis=1)
    parts = []
    for rate, drive in zip(MODES, (pumps[0] + pumps[1], pumps[0] - pumps[1]), strict=True):
        a = math.exp(-rate)  # 每秒取樣一次
        parts.append(scipy.signal.lfilter([0, PUMP * (1 - a) / rate], [1, -a], drive))
    levels = (parts[0] + parts[1]) / 2, (parts[0] - parts[1]) / 2
    time = start + np.arange(count, dtype=float)
    return (
        *(Variable(f"水位{n}{suffix}", h + random.normal(0, noise, count), "m", time)
          for n, h in zip("甲乙", levels, strict=True)),
        *(Variable(f"泵{n}{suffix}", u, "V", time) for n, u in zip("甲乙", pumps, strict=True)),
    )  # fmt: skip


TANKS, TANKS_2 = tanks(11), tanks(12, 600, suffix="二")
BOTH = {
    "command": Pick(TANKS[2]),
    "shape": Shape.MATRICES,
    "more_outputs": (Pick(TANKS[1]),),
    "more_inputs": (Pick(TANKS[3]),),
}
AGAIN = {
    "check": Check.OTHER,
    "other_output": Pick(TANKS_2[0]),
    "other_input": Pick(TANKS_2[2]),
    "more_checks": (Pick(TANKS_2[1]), Pick(TANKS_2[3])),
}


def ticked(more):
    return [p.variable.name for p in more.chosen()]


def tick(qtbot, dialog, more, name):
    """以滑鼠按下名稱前面的方框。"""
    item = next(more.item(i) for i in range(more.count()) if more.item(i).text() == name)
    more.scrollToItem(item)
    option = QStyleOptionViewItem()
    more.itemDelegate().initStyleOption(option, more.indexFromItem(item))
    option.rect = more.visualItemRect(item)
    box = more.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, more)
    qtbot.mouseClick(more.viewport(), Qt.MouseButton.LeftButton, pos=box.center())
    settled(qtbot, dialog)


@pytest.mark.parametrize("check", [Check.LATER, Check.OTHER])
def test_two_tanks_are_identified_with_the_mouse_and_the_console(qtbot, space, check):  # noqa: F811
    space.add_variables((*TANKS, *TANKS_2))
    space.select({v.name for v in TANKS})

    def act(dialog):
        assert (dialog.source.currentText(), dialog.command.currentText()) == ("水位甲", "泵甲")
        assert not dialog.more_outputs.isVisible() and not dialog.more_inputs.isVisible()
        pick(qtbot, dialog, dialog.shape, "狀態空間")
        # 一起選取的已經勾選
        assert dialog.more_outputs.isVisible() and dialog.more_inputs.isVisible()
        assert ticked(dialog.more_outputs) == ["水位乙"] and ticked(dialog.more_inputs) == ["泵乙"]
        if check is Check.OTHER:
            pick(qtbot, dialog, dialog.check, check.value)
            assert dialog.other_output.currentText() == "水位甲二"
            assert dialog.other_input.currentText() == "泵甲二"
            assert dialog.more_checks.isVisible()
            shown = [box.currentText() for box in dialog._check_boxes]
            assert shown == ["水位乙二", "泵乙二"]
        shown = {row[0]: row[1:] for row in rows(dialog)}
        for name, rate in (("極點 1", MODES[0]), ("極點 2", MODES[1])):
            value, spread = map(float, shown[name][:2])
            assert abs(value + rate) < 4 * spread < 0.2 * rate
        for command in "甲乙":
            for output in "甲乙":
                row = shown[f"穩態增益：泵{command} → 水位{output}"]
                value, spread = map(float, row[:2])
                wanted = OWN if command == output else CROSS
                assert abs(value - wanted) < 4 * spread < 0.1 * wanted and row[2] == "m/V"
        for output in "甲乙":
            for kind in ("識別", "檢查"):
                found = float(shown[f"{kind}的殘差：水位{output}"][0])
                assert found == pytest.approx(0.002, rel=0.15)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.identify_action, act)
    kept = space.selected()
    names = ["水位甲_識別", "水位甲_識別_連續"]
    names += [f"水位{n}_{last}" for n in "甲乙" for last in ("模擬", "殘差", "檢查")]
    assert [v.name for v in kept] == names
    assert kept[0].note == "由「泵甲」、「泵乙」到「水位甲」、「水位乙」識別，2 階"
    gain = kept[1].system.steady_gain
    assert gain == pytest.approx(np.array([[OWN, CROSS], [CROSS, OWN]]), rel=0.05)
    used = (*TANKS, *TANKS_2) if check is Check.OTHER else TANKS
    in_console(qtbot, space, {v.name for v in used}, kept)
    assert space.shown == []


def test_lists_follow_the_output_and_the_input(qtbot, opened):
    dialog = opened(*TANKS, *TANKS_2, SPEED, chosen=TANKS[0])
    dialog.command.setCurrentIndex(dialog.command.findText("泵甲"))
    pick(qtbot, dialog, dialog.shape, "狀態空間")
    lists = dialog.more_outputs, dialog.more_inputs
    for more in lists:  # 只有時刻相同的，沒有一起選取時不勾選
        assert [more.item(i).text() for i in range(more.count())] == ["水位乙", "泵乙"]
        assert ticked(more) == []
    assert not named_rows(dialog._outcome, "穩態增益：泵甲 → 水位乙")
    tick(qtbot, dialog, dialog.more_outputs, "水位乙")
    tick(qtbot, dialog, dialog.more_inputs, "泵乙")
    assert len(named_rows(dialog._outcome, "穩態增益：泵乙 → 水位乙")) == 1
    model = identify_state_space(
        [cut(v, v.time < 600) for v in TANKS[:2]], [cut(v, v.time < 600) for v in TANKS[2:]], 2
    )
    bits(dialog._outcome.variables[0].system.b, model.system.b)
    # 主要的輸入改變後，仍可使用的勾選保留，成為主要的就不再列出
    pick(qtbot, dialog, dialog.command, "泵乙")
    assert ticked(dialog.more_outputs) == ["水位乙"] and ticked(dialog.more_inputs) == []
    assert [lists[1].item(i).text() for i in range(lists[1].count())] == ["水位乙", "泵甲"]
    tick(qtbot, dialog, dialog.more_inputs, "水位乙")
    assert "「水位乙」選擇了兩次" in dialog.message.text() and not dialog.add_button.isEnabled()
    # 轉移函數不使用勾選的資料
    pick(qtbot, dialog, dialog.shape, "轉移函數")
    assert dialog.settings().more_inputs == () and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.source, "轉速")
    pick(qtbot, dialog, dialog.shape, "狀態空間")
    assert not any(more.isVisible() for more in lists)


def test_checks_chosen_by_hand_are_kept(qtbot, opened):
    third = tanks(13, 600, suffix="三")
    dialog = opened(*TANKS, *TANKS_2, *third, chosen=TANKS[0], together=TANKS)
    pick(qtbot, dialog, dialog.shape, "狀態空間")
    pick(qtbot, dialog, dialog.check, "另一份紀錄")
    pick(qtbot, dialog, dialog._check_boxes[0], "水位乙三")
    assert dialog.settings().more_checks[0].variable is third[1]
    pick(qtbot, dialog, dialog.other_output, "水位乙三")
    assert "「水位乙三」選擇了兩次" in dialog.message.text()
    pick(qtbot, dialog, dialog.other_output, "水位甲三")
    assert dialog.add_button.isEnabled()
    tick(qtbot, dialog, dialog.more_inputs, "泵乙")  # 取消
    assert dialog.more_checks.rowCount() == 1
    assert dialog._check_boxes[0].currentText() == "水位乙三"
    assert dialog.other_output.currentText() == "水位甲三"
    dialog._check_boxes[0].setCurrentIndex(dialog._check_boxes[0].findText("還沒有選擇"))
    assert "還沒有選擇檢查的輸出" in dialog.message.text()
    # 取消選擇後不再使用先前的選擇，重新列出時自動對應
    tick(qtbot, dialog, dialog.more_inputs, "泵乙")
    assert dialog._check_boxes[0].currentText() == "水位乙二"


def test_elements_of_one_variable_are_separate_signals(qtbot, opened):
    levels = Variable("水位", np.column_stack([v.values for v in TANKS[:2]]), "m", TANKS[0].time)
    dialog = opened(levels, *TANKS[2:], chosen=levels, together=(levels, *TANKS[2:]))
    pick(qtbot, dialog, dialog.shape, "狀態空間")
    assert [p.index for p in dialog.more_outputs.chosen()] == [(1,)]
    pick(qtbot, dialog, dialog.element, "2")
    assert dialog.more_outputs.item(0).text() == "水位_1"
    tick(qtbot, dialog, dialog.more_outputs, "水位_1")
    outcome = dialog._outcome
    assert [v.name for v in outcome.variables][2:] == [
        f"水位_{n}_{last}" for n in "21" for last in ("模擬", "殘差", "檢查")
    ]


def test_usual_checks_of_several_signals():
    def chosen(outputs, inputs, every, together=()):
        found = usual_checks([Pick(v) for v in outputs], [Pick(v) for v in inputs], every, together)
        return found and [p.value.name for p in found]

    wanted = ["水位甲二", "水位乙二", "泵甲二", "泵乙二"]
    every = picks([*TANKS, *TANKS_2])
    assert chosen(TANKS[:2], TANKS[2:], every) == wanted
    # 主要的是第二個時，仍依工作區的順序對應
    assert chosen(TANKS[1::-1], TANKS[:1:-1], every) == [wanted[i] for i in (1, 0, 3, 2)]
    # 缺少任何一個時，都不自動選擇
    assert chosen(TANKS[:2], TANKS[2:], picks([*TANKS, *TANKS_2[:3]])) is None
    # 不同時刻的紀錄不可混用
    late = Variable("晚", TANKS_2[3].values, "V", TANKS_2[3].time + 1)
    assert chosen(TANKS[:2], TANKS[2:], picks([*TANKS, *TANKS_2[:3], late])) is None
    more = tanks(13, 500, suffix="三")
    every = picks([*TANKS, *TANKS_2, *more])
    assert chosen(TANKS[:2], TANKS[2:], every)[0] == "水位甲二"
    assert chosen(TANKS[:2], TANKS[2:], every, more)[0] == "水位甲三"
    # 向量的元素使用相同的位置
    pair = [Variable(n, np.column_stack([v.values for v in r[:2]]), "m", r[0].time)
            for n, r in (("一", TANKS), ("二", TANKS_2))]  # fmt: skip
    every = picks([*pair, TANKS[2], TANKS_2[2]])
    found = usual_checks([Pick(pair[0], (1,))], [Pick(TANKS[2])], every)
    assert found[0].value.name == "二_2"


def test_swapped_records_are_found_by_the_check():
    swapped = {**AGAIN, "other_output": AGAIN["more_checks"][0],
               "more_checks": (AGAIN["other_output"], AGAIN["more_checks"][1])}  # fmt: skip
    notes = [analyse(TANKS[0], IdentifySettings(**BOTH, **s)).notes for s in (AGAIN, swapped)]
    warned = [sum("倍" in n for n in found) for found in notes]
    assert warned == [0, 2]


def test_signals_must_be_distinct():
    def fails(match, **changed):
        for run in (analyse, program):
            with pytest.raises(SettingsError, match=match):
                run(TANKS[0], IdentifySettings(**{**BOTH, **AGAIN, **changed}))

    fails("「水位甲」選擇了兩次", more_outputs=(Pick(TANKS[0]),))
    fails("「泵甲」選擇了兩次", more_inputs=(Pick(TANKS[2]),))
    fails("還沒有選擇檢查的輸出", more_checks=(None, AGAIN["more_checks"][1]))
    fails("還沒有選擇檢查的輸入", more_checks=AGAIN["more_checks"][:1])
    fails("和識別的都是「水位乙」", more_checks=(Pick(TANKS[1]), AGAIN["more_checks"][1]))
    fails("「泵甲二」選擇了兩次", more_checks=(AGAIN["more_checks"][0], Pick(TANKS_2[2])))
    same = Variable("水位甲", TANKS[1].values, "m", TANKS[1].time)
    fails("兩個輸出的名稱都是「水位甲」", more_outputs=(Pick(same),))


def test_signals_with_other_times_are_explained():
    late = Variable("泵乙二", TANKS[3].values, "V", TANKS[3].time + 1)
    outcome = analyse(TANKS[0], IdentifySettings(**{**BOTH, "more_inputs": (Pick(late),)}))
    assert "時刻不同" in outcome.problem and not outcome.variables
    assert [t.name for c in outcome.charts for t in c.traces] == [
        "水位甲", "水位乙", "泵甲", "泵乙二"
    ]  # fmt: skip


def test_inputs_that_change_together_are_refused():
    double = Variable("泵乙", 2 * TANKS[2].values, "V", TANKS[2].time)
    outcome = analyse(TANKS[0], IdentifySettings(**{**BOTH, "more_inputs": (Pick(double),)}))
    assert "各自獨立改變" in outcome.problem


def test_charts_of_several_signals():
    scaled = Variable("壓力", 9.81 * TANKS[1].values, "kPa", TANKS[1].time)
    given = {**BOTH, "more_outputs": (Pick(scaled),), "check": Check.NOTHING, "order": 3}
    outcome = analyse(TANKS[0], IdentifySettings(**given))
    assert [c.title for c in outcome.charts] == [
        "識別：水位甲", "識別：壓力", "殘差：水位甲", "殘差：壓力", "階數的比較", "倍率", "相位", "輸入"
    ]  # fmt: skip
    model = identify_state_space([TANKS[0], scaled], TANKS[2:], 3)
    assert chart(outcome, "識別：壓力").y_label == "壓力 (kPa)"
    bits(curve(outcome, "識別：壓力", "模擬：壓力").y, model.simulated[1].values)
    bits(curve(outcome, "殘差：壓力", "識別：壓力").y, model.residual[1].values)
    orders = curve(outcome, "階數的比較", "識別：壓力")
    bits(orders.x, [1, 2, 3])
    assert orders.y[2] == pytest.approx(100 - model.fit[1])
    assert named_rows(outcome, "3 階：壓力")[0][0] == f"{model.residual_std[1]:.6g}"
    assert named_rows(outcome, "3 階：壓力")[0][2] == "kPa"
    assert named_rows(outcome, "穩態增益：泵乙 → 壓力")[0][2] == "kPa/V"
    pairs = [f"泵{u} → {y}" for y in ("水位甲", "壓力") for u in "甲乙"]
    size, phase = chart(outcome, "倍率"), chart(outcome, "相位")
    assert [t.name for t in phase.traces] == pairs
    # 每一對的範圍和自己的曲線同色
    assert [t.name for t in size.traces if not t.joined] == pairs
    at = [t.name for t in size.traces].index("泵甲 → 壓力")
    line, low, high = size.traces[at : at + 3]
    value, spread = (v[:, 1, 0] for v in model.frequency_response(line.x))
    assert 10 ** (line.y / 20) == pytest.approx(abs(value))
    assert 10 ** (high.y / 20) == pytest.approx(abs(value) + spread)
    inside = np.isfinite(low.y)
    assert 10 ** (low.y[inside] / 20) == pytest.approx((abs(value) - spread)[inside])
    # 單位相同時畫在同一張圖
    outcome = analyse(TANKS[0], IdentifySettings(**BOTH, order=1))
    names = ["水位甲", "模擬：水位甲", "水位乙", "模擬：水位乙"]
    assert [t.name for t in chart(outcome, "檢查").traces] == names
    assert chart(outcome, "檢查").y_label == "水位甲、水位乙 (m)"


def test_program_of_several_signals_gives_the_same_result(capsys):
    levels = Variable("水位", np.column_stack([v.values for v in TANKS[:2]]), "m", TANKS[0].time)
    one_input = {**BOTH, "more_inputs": ()}
    cases = [
        (TANKS[0], IdentifySettings(**BOTH, **AGAIN)),
        (TANKS[0], IdentifySettings(**one_input, until=500.0, feedthrough=True)),
        (TANKS[0], IdentifySettings(**{**BOTH, "more_outputs": ()}, check=Check.NOTHING)),
        (levels, IdentifySettings(
            **{**BOTH, "more_outputs": (Pick(levels, (0,)),)}, element=(1,), offset=False)),
    ]  # fmt: skip
    for output, settings in cases:
        outcome = analyse(output, settings)
        assert not outcome.problem
        scope = {v.name: v for v in (levels, *TANKS, *TANKS_2)}
        exec(program(output, settings), scope)
        for item in outcome.variables:
            got = scope[item.name]
            if isinstance(item, NamedSystem):
                for name in "abcd":
                    bits(getattr(got, name), getattr(item.system, name))
            else:
                assert (got.name, got.unit) == (item.name, item.unit)
                bits(got.values, item.values)
                bits(got.time, item.time)
    assert "檢查的殘差" in capsys.readouterr().out


def test_rows_belong_to_their_own_output():
    # 單位、偏移與雜訊都不同，取錯輸出時數值會明顯不同
    first, second = (
        [Variable(v.name, 9.81 * v.values + 30, "kPa", v.time) for v in record[1:2]]
        for record in (TANKS, TANKS_2)
    )
    given = {**BOTH, "more_outputs": (Pick(first[0]),)}
    again = {**AGAIN, "more_checks": (Pick(second[0]), AGAIN["more_checks"][1])}
    outcome = analyse(TANKS[0], IdentifySettings(**given, **again))
    outputs = [TANKS[0], first[0]]
    model = identify_state_space(outputs, TANKS[2:], 2)
    check = validate(model, [TANKS_2[0], second[0]], TANKS_2[2:])
    lower = identify_state_space(outputs, TANKS[2:], 1)
    lower_check = validate(lower, [TANKS_2[0], second[0]], TANKS_2[2:])
    for i, name in enumerate(("水位甲", "水位乙")):
        (offset,) = named_rows(outcome, f"輸出的偏移：{name}")
        assert float(offset[0]) == pytest.approx((0, 30)[i], abs=0.05)
        assert offset[2] == ("m", "kPa")[i]
        (used,) = named_rows(outcome, f"識別的殘差：{name}")
        assert used[0] == f"{model.residual_std[i]:.6g}" and f"{model.fit[i]:.6g}%" in used[3]
        (checked,) = named_rows(outcome, f"檢查的殘差：{name}")
        assert checked[0] == f"{check.residual_std[i]:.6g}" and f"{check.fit[i]:.6g}%" in checked[3]
        (trial,) = named_rows(outcome, f"1 階：{name}")
        assert trial[0] == f"{lower.residual_std[i]:.6g}"
        assert f"檢查的殘差 {lower_check.residual_std[i]:.6g}" in trial[3]
