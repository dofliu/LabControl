"""時域分析的對話框：以滑鼠與鍵盤操作後和公式比對，顯示的程式在主控台中得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import Role
from labcontrol.apps.time_response_tool import (
    RecordSettings,
    Response,
    Rise,
    SystemSettings,
    analyse_record,
    analyse_system,
    commands_for,
    looks_like_command,
    record_program,
    system_program,
    usual_command,
)
from labcontrol.apps.workbench import Pick, picks
from labcontrol.core.units import Temperature
from labcontrol.gui.time_response_dialog import TimeResponseDialog

# 8 / (s² + 2 s) 接回後是 8 / (s² + 2 s + 8)：自然頻率 √8、阻尼比 1 / √8
LOOP = NamedSystem("馬達", transfer_function([8], [1, 2, 0]))
FAST = math.sqrt(7)  # 接回後振盪的角頻率
OVER = math.exp(-math.pi / FAST)
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
SAMPLED = NamedSystem("D", transfer_function([0.5], [1, -0.5], 0.1))
IMPULSE = Response.IMPULSE


def second(t):
    """接回後的步階響應。"""
    t = np.maximum(t, 0)
    return 1 - np.exp(-t) * (np.cos(FAST * t) + np.sin(FAST * t) / FAST)


TIME = np.arange(0, 1300) / 100
OUTPUT = Variable("位置", 20 + 4.9 * second(TIME - 1), "mm", TIME)
COMMAND = Variable("命令", np.where(TIME < 1, 20.0, 25.0), "mm", TIME)


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, together=()):
        dialog = TimeResponseDialog(items, chosen, together=together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def write(qtbot, dialog, field, text):
    field.setFocus()
    field.selectAll()
    qtbot.keyClick(field, Qt.Key.Key_Delete)
    qtbot.keyClicks(field, text)
    qtbot.keyClick(field, Qt.Key.Key_Return)
    settled(qtbot, dialog)


def table(outcome):
    return {row[0]: row[1:] for row in outcome.rows}


def trace(outcome, name):
    return next(t for t in outcome.charts[0].traces if t.name == name)


def names(outcome):
    return [t.name for t in outcome.charts[0].traces]


def shown_fields(dialog):
    every = ("role", "response", "length", "command", "at", "stop", "initial", "final")
    return {name for name in (*every, "band", "rise") if getattr(dialog, name).isVisible()}


def in_console(qtbot, space, sources, kept):  # noqa: F811
    """把來源送入主控台，執行剪貼簿的程式後取回；``kept`` 是介面得到的結果。"""
    console, wanted_names = space.console, {v.name for v in kept}
    space.console_action.setChecked(True)
    space.select(sources)
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    wanted = []

    def listed():
        every = [console.names.item(i) for i in range(console.names.count())]
        wanted[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) in wanted_names]
        return not console.busy and len(wanted) == len(kept)

    qtbot.waitUntil(listed, timeout=30_000)
    space.select(wanted_names)
    space.remove_action.trigger()
    assert not any(name in space.workspace for name in wanted_names)
    for item in wanted:
        item.setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: all(n in space.workspace for n in wanted_names), timeout=30_000)
    for item in kept:
        equal(item, space.workspace[item.name])


def equal(wanted, got):
    if isinstance(wanted, NamedSystem):
        same_system(wanted.system, getattr(got, "system", got))
        return
    assert (got.name, got.unit, got.temperature) == (wanted.name, wanted.unit, wanted.temperature)
    assert np.array_equal(got.values, wanted.values, equal_nan=True)
    assert (got.time is None) == (wanted.time is None)
    assert wanted.time is None or np.array_equal(got.time, wanted.time)


# --- 完整的流程 ---


def test_closed_loop_with_the_mouse_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((SAMPLED, OUTPUT, LOOP))
    space.select({"馬達"})

    def act(dialog):
        listed = [dialog.source.itemText(i) for i in range(dialog.source.count())]
        assert listed == ["D", "馬達", "位置"] and dialog.source.currentText() == "馬達"
        # 開迴路有積分，沒有穩定值，但仍畫出曲線
        assert rows(dialog)[0][1] == "臨界" and rows(dialog)[1][1] == "—"
        pick(qtbot, dialog, dialog.role, Role.LOOP.value)
        found = {row[0]: row[1:] for row in rows(dialog)}
        assert found["閉迴路"][0] == "穩定"
        assert float(found["超越量"][0]) == pytest.approx(100 * OVER, rel=1e-5)
        assert found["斜坡命令的穩態誤差"][0] == "0.25"
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.response_action, act)
    kept = space.selected()
    assert [v.name for v in kept] == ["馬達_閉迴路_步階響應", "馬達_閉迴路"]
    assert np.allclose(kept[0].values, second(kept[0].time), atol=1e-12)
    same_system(kept[1].system, feedback(LOOP.system))
    in_console(qtbot, space, {"馬達"}, kept)
    assert space.shown == []


def test_record_with_its_command_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((COMMAND, LOOP, OUTPUT))
    space.select({"命令", "位置"})

    def act(dialog):
        assert dialog.source.currentText() == "位置"  # 命令不是輸出
        assert dialog.command.currentText() == "命令"
        found = {row[0]: row[1:] for row in rows(dialog)}
        assert found["步階的時刻"][0] == "1"
        assert float(found["最終值"][0]) == pytest.approx(24.9, abs=1e-3)
        assert float(found["超越量"][0]) == pytest.approx(100 * OVER, abs=0.01)
        assert float(found["穩態誤差"][0]) == pytest.approx(0.1, abs=1e-3)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.response_action, act)
    kept = space.selected()
    assert [v.name for v in kept] == [
        f"位置_{n}" for n in ("上升時間", "安定時間", "超越量", "最終值")
    ]
    assert [v.unit for v in kept] == ["s", "s", "1", "mm"]
    assert all("命令" in v.note and "1 秒" in v.note for v in kept)
    in_console(qtbot, space, {"位置", "命令"}, kept)
    assert space.shown == []


def test_nothing_to_analyse_is_explained(space):  # noqa: F811
    space.add_variables((Variable("x", [1.0, 2.0]), Variable("b", [True, False], time=[0, 1])))
    space.response_action.trigger()
    assert len(space.shown) == 1 and "建立系統" in str(space.shown[0])


def test_first_system_is_used_when_nothing_suitable_is_selected(qtbot, space):  # noqa: F811
    space.add_variables((COMMAND, Variable("x", 1.0), LOOP))
    for selected, wanted in (({"x"}, "馬達"), ({"命令"}, "命令"), ({"命令", "馬達"}, "馬達")):
        space.select(selected)

        def act(dialog, wanted=wanted):
            assert dialog.source.currentText() == wanted
            dialog.reject()

        during(qtbot, space.response_action, act)


# --- 對話框 ---


def test_fields_follow_the_kind_of_source(qtbot, opened):
    dialog = opened(LOOP, TWO, OUTPUT, COMMAND, chosen=LOOP)
    assert shown_fields(dialog) == {"role", "response", "length", "band", "rise"}
    assert not dialog.element.isVisible()
    pick(qtbot, dialog, dialog.response, IMPULSE.value)
    assert shown_fields(dialog) == {"role", "response", "length"}
    write(qtbot, dialog, dialog.length, "3")
    assert dialog._outcome.variables[0].time[-1] == 3
    pick(qtbot, dialog, dialog.source, "位置")  # 脈衝響應只用於系統
    assert shown_fields(dialog) == {"command", "at", "stop", "initial", "final", "band", "rise"}
    assert dialog.command.currentText() == "命令" and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.source, "T")
    assert dialog.element.isVisible()
    assert dialog.form.labelForField(dialog.element).text() == "路徑"
    assert dialog.element.itemText(1) == "輸入 2 到輸出 1"


def test_band_and_rise_change_the_metrics(qtbot, opened):
    # 1 / (s + 1)：ln(9)、ln(19)、ln(4) 與 -ln(band)
    dialog = opened(NamedSystem("G", transfer_function([1], [1, 1])))
    for rise, ratio in ((Rise.USUAL, 9), (Rise.WIDE, 19), (Rise.NARROW, 4)):
        if rise is not Rise.USUAL:  # 一開始就是這一項
            pick(qtbot, dialog, dialog.rise, rise.value)
        assert rows(dialog)[2][0] == f"上升時間（{rise.value}）"
        assert float(rows(dialog)[2][1]) == pytest.approx(math.log(ratio), rel=1e-5)
    write(qtbot, dialog, dialog.band, "5")
    assert rows(dialog)[3][0] == "安定時間（±5%）"
    assert float(rows(dialog)[3][1]) == pytest.approx(math.log(20), rel=1e-5)
    write(qtbot, dialog, dialog.length, "2")  # 只改變曲線
    assert float(rows(dialog)[3][1]) == pytest.approx(math.log(20), rel=1e-5)
    assert "安定時間" not in names(dialog._outcome)


@pytest.mark.parametrize("text", ["0", "100", "-1", "", "nan", "abc"])
def test_wrong_band_is_explained(qtbot, opened, text):
    dialog = opened(LOOP)
    write(qtbot, dialog, dialog.band, text)
    assert "安定的範圍" in dialog.message.text() and not dialog.add_button.isEnabled()
    assert dialog.code.toPlainText() == ""
    write(qtbot, dialog, dialog.band, "2")
    assert dialog.add_button.isEnabled()


def test_step_to_analyse_is_chosen_from_the_chart(qtbot, opened):
    """命令改變兩次：先看到資料與改變的時刻，填入後才有結果。"""
    late = np.where(TIME < 7, 0.0, 1.0)
    values = 4 * (TIME >= 1) * (1 - np.exp(-5 * np.maximum(TIME - 1, 0)))
    values += 2 * late * (1 - np.exp(-5 * np.maximum(TIME - 7, 0)))
    output = Variable("y", values, "V", TIME)
    command = Variable("r", 4.0 * (TIME >= 1) + 2 * late, "V", TIME)
    dialog = opened(output, command)
    assert "改變了 2 次（1、7 秒）" in dialog.message.text()
    assert not dialog.add_button.isEnabled() and len(dialog.chart.items) == 2
    write(qtbot, dialog, dialog.at, "7")
    found = {row[0]: row[1:] for row in rows(dialog)}
    assert found["步階的時刻"][0] == "7" and float(found["起始值"][0]) == pytest.approx(4)
    assert float(found["最終值"][0]) == pytest.approx(6, abs=1e-5)
    assert float(found[f"上升時間（{Rise.USUAL.value}）"][0]) == pytest.approx(
        math.log(9) / 5, abs=2e-3
    )
    write(qtbot, dialog, dialog.at, "1")
    assert float(rows(dialog)[1][1]) == pytest.approx(4, abs=1e-5)
    # 只分析到命令下一次改變之前
    line = trace(dialog._outcome, "最終值")
    assert line.x.tolist() == [1, 6.99]


def test_without_a_command_the_values_are_typed(qtbot, opened):
    dialog = opened(OUTPUT, chosen=OUTPUT)
    assert dialog.command.currentText() == "沒有，直接填入時刻"
    assert "步階的時刻" in dialog.message.text() and len(dialog.chart.items) == 1
    write(qtbot, dialog, dialog.at, "1")
    assert "穩態誤差" not in {row[0] for row in rows(dialog)}
    write(qtbot, dialog, dialog.initial, "19")
    write(qtbot, dialog, dialog.final, "25")
    write(qtbot, dialog, dialog.stop, "9")
    found = {row[0]: row[1:] for row in rows(dialog)}
    assert (found["起始值"][0], found["最終值"][0]) == ("19", "25")
    assert "分析到 9 秒" in found["步階的時刻"][2]
    assert float(found["超越量"][0]) == pytest.approx(100 * (4.9 * (1 + OVER) - 5) / 6, abs=0.01)
    write(qtbot, dialog, dialog.final, "abc")
    assert "最終值「abc」不是數字" in dialog.message.text()


def test_output_and_command_must_differ(qtbot, opened):
    both = Variable("m", np.stack([OUTPUT.values, COMMAND.values], axis=1), "mm", TIME)
    dialog = opened(both)
    assert dialog.element.isVisible() and dialog.command.currentText() == "m_2"
    assert dialog.form.labelForField(dialog.element).text() == "元素"
    assert dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.element, "2")
    assert "輸出與命令都是「m_2」" in dialog.message.text()


def test_command_is_kept_while_it_can_still_be_used(qtbot, opened):
    other = Variable("另一個", COMMAND.values, "mm", TIME)
    second_output = Variable("z", OUTPUT.values, "mm", TIME)
    dialog = opened(OUTPUT, second_output, COMMAND, other)
    pick(qtbot, dialog, dialog.command, "另一個")
    pick(qtbot, dialog, dialog.source, "z")
    assert dialog.command.currentText() == "另一個"
    pick(qtbot, dialog, dialog.source, "另一個")
    assert dialog.command.currentText() == "命令"


# --- 命令的選擇 ---


def test_likely_commands():
    ramp = Variable("斜坡", TIME, "mm", TIME)
    constant = Variable("固定", np.ones(len(TIME)), "mm", TIME)
    later = Variable("之後", COMMAND.values, "mm", TIME + 100)
    gap = Variable("缺值", np.where(TIME < 2, np.nan, COMMAND.values), "mm", TIME)
    assert looks_like_command(COMMAND)
    for wrong in (ramp, constant, gap, OUTPUT, Variable("s", 1.0)):
        assert not looks_like_command(wrong)
    every = picks([OUTPUT, ramp, later, COMMAND, Variable("另一個", COMMAND.values, "V", TIME)])
    found = commands_for(OUTPUT, every)
    assert [p.variable.name for p in found] == ["斜坡", "之後", "命令", "另一個"]
    assert usual_command(OUTPUT, found) == 2
    assert usual_command(OUTPUT, found, [found[3].variable]) == 3
    assert usual_command(OUTPUT, found, [ramp]) == 2
    assert usual_command(OUTPUT, found[:2]) is None


# --- 系統的結果 ---


def test_table_and_marks_agree_with_the_formulas():
    outcome = analyse_system(LOOP, SystemSettings(role=Role.LOOP))
    found = table(outcome)
    top = math.pi / FAST
    assert f"在步階之後 {top:.6g} 秒" in found["超越量"][2]
    peak = trace(outcome, "最大的超越")
    assert peak.x == pytest.approx([top]) and peak.y == pytest.approx([1 + OVER])
    mark = trace(outcome, "安定時間")
    settled_at = float(found["安定時間（±2%）"][0])
    assert mark.x == pytest.approx([settled_at], rel=1e-5)
    assert abs(mark.y[0] - 1) == pytest.approx(0.02) and mark.y == pytest.approx(second(mark.x))
    after = np.linspace(settled_at * (1 + 1e-5), 20, 5000)
    assert np.abs(second(after) - 1).max() < 0.02
    limits = [t.y[0] for t in outcome.charts[0].traces if t.name == "安定的範圍"]
    assert limits == pytest.approx([0.98, 1.02])
    assert [t.joined for t in outcome.charts[0].traces if t.name == "安定的範圍"] == [False, True]
    assert found["開迴路的積分個數"][0] == "1"
    assert found["速度誤差常數"][:2] == ("4", "1/s")
    assert [found[f"{n}命令的穩態誤差"][0] for n in ("步階", "斜坡", "拋物線")] == [
        "0",
        "0.25",
        "∞",
    ]
    assert "穩態誤差" not in found  # 只列一次


def test_marks_outside_the_shown_time_are_left_out():
    outcome = analyse_system(LOOP, SystemSettings(role=Role.LOOP, length=1.0))
    assert not {"最大的超越", "安定時間"} & set(names(outcome))
    assert table(outcome) == table(analyse_system(LOOP, SystemSettings(role=Role.LOOP)))
    outcome = analyse_system(LOOP, SystemSettings(role=Role.LOOP, length=2.0))
    assert "最大的超越" in names(outcome) and "安定時間" not in names(outcome)


@pytest.mark.parametrize(
    ("system", "name", "value"),
    [
        (transfer_function([3], [1, 1]), "位置誤差常數", "3"),
        (transfer_function([2, 2], [1, 0, 0]), "加速度誤差常數", "2"),
        (zero_pole_gain([-1, -1], [0, 0, 0], 5), "誤差常數", "5"),
    ],
)
def test_names_of_the_error_constant(system, name, value):
    outcome = analyse_system(NamedSystem("G", system), SystemSettings(role=Role.LOOP))
    assert table(outcome)[name][0] == value


def test_whole_system_lists_its_error_and_direction():
    found = table(
        analyse_system(NamedSystem("G", transfer_function([-3], [1, 1])), SystemSettings())
    )
    assert (found["最終值"][0], found["穩態誤差"][0]) == ("-3", "4")
    assert found["超越量"][:2] == ("0", "%") and "反向的最大量" not in found
    # (1 - s) / (s + 1)²：y = 1 - e^-t - 2 t e^-t，最低點在 t = 0.5
    item = NamedSystem("G", transfer_function([-1, 1], [1, 2, 1]))
    found = table(analyse_system(item, SystemSettings()))
    low = 2 * math.exp(-0.5) - 1
    assert float(found["反向的最大量"][0]) == pytest.approx(100 * low, rel=1e-5)


def test_unstable_loop_keeps_the_curve_and_says_why():
    item = NamedSystem("G", transfer_function([12], [1, 3, 2, 0]))
    outcome = analyse_system(item, SystemSettings(role=Role.LOOP))
    found = table(outcome)
    assert found["閉迴路"][0] == "不穩定" and found["響應指標"][0] == "—"
    assert "沒有穩定值" in found["響應指標"][2]
    assert names(outcome) == ["輸出"] and not any("誤差" in name for name in found)
    assert any("沒有響應指標" in note and "極點" in note for note in outcome.notes)
    assert len(outcome.variables) == 2


def test_output_that_returns_to_zero():
    item = NamedSystem("G", transfer_function([1, 0], [1, 1]))
    assert "穩態的倍率是 0" in table(analyse_system(item, SystemSettings()))["響應指標"][2]


def test_impulse_response_and_its_area():
    # (2 s + 6) / (s + 1) = 2 + 4 / (s + 1)
    item = NamedSystem("G", transfer_function([2, 6], [1, 1]))
    outcome = analyse_system(item, SystemSettings(response=IMPULSE, length=5.0))
    values = outcome.variables[0]
    assert values.name == "G_脈衝響應" and values.time[-1] == 5
    assert np.allclose(values.values, 4 * np.exp(-values.time))
    found = table(outcome)
    assert found["最大值"][0] == "4" and "在 0 秒" in found["最大值"][2]
    assert float(found["最小值"][0]) == pytest.approx(4 * math.exp(-5), rel=1e-5)
    assert found["時刻 0 的脈衝面積"][0] == "2" and names(outcome) == ["輸出"]
    outcome = analyse_system(LOOP, SystemSettings(Role.LOOP, IMPULSE))
    assert [v.name for v in outcome.variables] == ["馬達_閉迴路_脈衝響應", "馬達_閉迴路"]
    assert "時刻 0 的脈衝面積" not in table(outcome)


def test_discrete_system_is_drawn_as_steps():
    outcome = analyse_system(SAMPLED, SystemSettings(length=0.35))
    line, values = trace(outcome, "輸出"), outcome.variables[0]
    # y = 1 - 0.5^k
    assert values.time == pytest.approx([0, 0.1, 0.2, 0.3])
    assert values.values == pytest.approx([0, 0.5, 0.75, 0.875])
    assert line.x == pytest.approx([0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3])
    assert line.y == pytest.approx([0, 0, 0.5, 0.5, 0.75, 0.75, 0.875])
    outcome = analyse_system(SAMPLED, SystemSettings())
    mark = trace(outcome, "安定時間")  # 0.5^6 < 2%
    assert mark.x == pytest.approx([0.6]) and mark.y == pytest.approx([1 - 0.5**6])


def test_one_path_of_several():
    outcome = analyse_system(TWO, SystemSettings(place=(1, 1)))  # 3 / (s + 5)
    assert outcome.variables[0].name == "T_2_2_步階響應"
    assert table(outcome)["最終值"][0] == "0.6"


# --- 紀錄的結果 ---


def test_marks_of_a_record_use_its_own_time():
    outcome = analyse_record(OUTPUT, RecordSettings(command=Pick(COMMAND)))
    peak, mark = trace(outcome, "最大的超越"), trace(outcome, "安定時間")
    assert peak.x == pytest.approx([1 + math.pi / FAST], abs=0.006)
    assert peak.y == pytest.approx([20 + 4.9 * (1 + OVER)], abs=1e-3)
    exact = trace(analyse_system(LOOP, SystemSettings(role=Role.LOOP)), "安定時間")
    assert mark.x == pytest.approx(1 + exact.x, abs=0.01)
    assert mark.y == pytest.approx(20 + 4.9 * exact.y, abs=1e-3)
    given = trace(outcome, "命令")
    at = np.flatnonzero(np.diff(given.y))
    assert len(at) == 1 and given.x[at[0]] == given.x[at[0] + 1] == 1


def test_falling_temperature():
    fall = Variable("T", 80 - 50 * (1 - np.exp(-TIME)), "degC", TIME, Temperature.ABSOLUTE)
    outcome = analyse_record(fall, RecordSettings(at=0.0, initial=80.0))
    found = table(outcome)
    assert float(found["最終值"][0]) == pytest.approx(30, abs=1e-3)
    rise = found[f"上升時間（{Rise.USUAL.value}）"][0]
    assert float(rise) == pytest.approx(math.log(9), abs=1e-3)
    final = outcome.variables[-1]
    assert final.unit == "degC" and final.temperature is Temperature.ABSOLUTE
    low, high = (t.y[0] for t in outcome.charts[0].traces if t.name == "安定的範圍")
    assert sorted([low, high]) == pytest.approx([29, 31], abs=1e-3)


def test_lowest_value_when_falling():
    down = Variable("y", -OUTPUT.values, "mm", TIME)
    found = table(analyse_record(down, RecordSettings(at=1.0)))
    assert found["超越量"][2].startswith("最小值 -26.39")


def test_mark_when_the_step_itself_was_not_recorded():
    """起始值到第一筆之間就已經安定：記號仍在安定的範圍內。"""
    time = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    output = Variable("y", np.where(time < 4, 0.0, 1.0), None, time)
    outcome = analyse_record(output, RecordSettings(at=3.5))
    mark = trace(outcome, "安定時間")
    assert mark.x == pytest.approx([3.5 + 0.5 * 0.98]) and mark.y == pytest.approx([0.98])
    # 指定的起始值和前一筆不同：由 0.2 直線到 1，範圍是 1 - 0.02 × 0.8
    mark = trace(analyse_record(output, RecordSettings(at=3.5, initial=0.2)), "安定時間")
    assert mark.x == pytest.approx([3.5 + 0.5 * 0.98]) and mark.y == pytest.approx([0.984])


def test_other_unit_and_missing_values():
    command = Variable("電壓", COMMAND.values, "V", TIME)
    values = OUTPUT.values.copy()
    values[[300, 301]] = np.nan
    output = Variable("位置", values, "mm", TIME)
    outcome = analyse_record(output, RecordSettings(command=Pick(command)))
    assert "電壓" not in names(outcome) and "穩態誤差" not in table(outcome)
    assert any("缺值" in note for note in outcome.notes)
    assert any("沒有計算穩態誤差" in note for note in outcome.notes)
    assert np.isfinite(trace(outcome, "安定時間").y).all()


def test_record_that_does_not_settle():
    outcome = analyse_record(OUTPUT, RecordSettings(command=Pick(COMMAND), stop=2.0))
    assert outcome.problem and outcome.variables == () and outcome.rows == ()
    assert names(outcome) == ["位置", "命令"]
    outcome = analyse_record(OUTPUT, RecordSettings(command=Pick(COMMAND), stop=1.3, final=24.9))
    found = table(outcome)  # 指定最終值後可以分析，但還沒有到達
    assert found[f"上升時間（{Rise.USUAL.value}）"][0] == "—"
    assert found["安定時間（±2%）"][0] == "—" and "結束時" in found["安定時間（±2%）"][2]
    assert "安定時間" not in names(outcome) and math.isinf(outcome.variables[1].values)


# --- 對應的程式 ---


@pytest.mark.parametrize("role", Role)
@pytest.mark.parametrize(
    "settings",
    [{}, {"response": IMPULSE}, {"length": 2.0, "band": 0.05, "rise": Rise.WIDE}],
)
@pytest.mark.parametrize(
    ("item", "place"),
    [
        (NamedSystem("step_response", LOOP.system), (0, 0)),  # 和函式的名稱相同
        (NamedSystem("curve", TWO.system), (1, 0)),
        (NamedSystem("found", SAMPLED.system), (0, 0)),
        (NamedSystem("G", transfer_function([12], [1, 3, 2, 0])), (0, 0)),  # 接回後不穩定
    ],
)
def test_program_of_a_system(role, settings, item, place, capsys):
    settings = SystemSettings(role=role, place=place, **settings)
    outcome = analyse_system(item, settings)
    given = {item.name: item.system}
    exec(system_program(item, settings), given)
    for wanted in outcome.variables:
        equal(wanted, given[wanted.name])
    printed = capsys.readouterr().out
    found = table(outcome)
    assert ("安定時間" in printed) == any(name.startswith("安定時間") for name in found)
    assert ("沒有穩定值" in printed) == ("響應指標" in found)
    assert ("斜坡" in printed) == ("斜坡命令的穩態誤差" in found)


BOTH = Variable("found", np.stack([OUTPUT.values, COMMAND.values], axis=1), "mm", TIME)
WARM = Variable("replace", OUTPUT.values, "degC", TIME, Temperature.ABSOLUTE)


@pytest.mark.parametrize(
    ("output", "settings"),
    [
        (OUTPUT, RecordSettings(command=Pick(COMMAND))),
        (BOTH, RecordSettings((0,), Pick(BOTH, (1,)))),
        (WARM, RecordSettings(at=1.0, stop=9.0, initial=19.0, final=25.0)),
        (OUTPUT, RecordSettings((), Pick(BOTH, (1,)), at=1.0, band=0.05, rise=Rise.NARROW)),
        (OUTPUT, RecordSettings(command=Pick(COMMAND), stop=1.3, final=24.9)),
        (Variable("y", OUTPUT.values, None, TIME), RecordSettings(at=1.0)),
    ],
)
def test_program_of_a_record(output, settings, capsys):
    given = {v.name: v for v in (OUTPUT, COMMAND, BOTH, output)}
    exec(record_program(output, settings), given)
    outcome = analyse_record(output, settings)
    assert len(outcome.variables) == 4
    for wanted in outcome.variables:
        equal(wanted, given[wanted.name])
    assert "安定時間" in capsys.readouterr().out
