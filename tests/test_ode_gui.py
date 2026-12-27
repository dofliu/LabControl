"""常微分方程式的對話框：以鍵盤輸入方程式後和解析解比對，顯示的程式得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from test_fit_gui import cell as fill
from test_fit_gui import same_values
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401
from test_table_gui import during, run_in_console

from labcontrol.analysis.ode import OdeError
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.ode_tool import (
    Entered,
    OdeSettings,
    analyse,
    parameters_in,
    parse_equations,
    program,
    usable_times,
    usable_value,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.units import Temperature
from labcontrol.gui.ode_dialog import _KIND, _SOURCE, _UNIT, _VALUE, OdeDialog

# 示範用的數值，不是實測資料。
SPRING = "x' = v\nv' = -(k * x + c * v) / m"
COOLING = "dT/dt = -(T - Ta) / tau"
AMBIENT = Variable("Ta", 25, "degC", temperature=Temperature.ABSOLUTE)
CLOCK = Variable("量測", [80.0, 70, 40], "degC", [0.0, 100, 450], Temperature.ABSOLUTE)
MASS = Variable("m", 500, "g")
VALUES = {
    "x": Entered(50, "mm"),
    "v": Entered(0, "m/s"),
    "k": Entered(200, "N/m"),
    "c": Entered(2, "N*s/m"),
}


@pytest.fixture
def opened(qtbot):
    def make(*others, entries=None):
        dialog = OdeDialog(others, entries)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def write(qtbot, dialog, text):
    """以鍵盤輸入方程式，取代原本的內容。"""
    click(qtbot, dialog.equations.viewport())
    dialog.equations.selectAll()
    qtbot.keyClick(dialog.equations, Qt.Key.Key_Delete)
    for i, line in enumerate(text.split("\n")):
        if i:
            qtbot.keyClick(dialog.equations, Qt.Key.Key_Return)
        qtbot.keyClicks(dialog.equations, line)
    settled(qtbot, dialog)


def fill_line(qtbot, dialog, line, text):
    click(qtbot, line)
    line.selectAll()
    qtbot.keyClicks(line, text) if text else qtbot.keyClick(line, Qt.Key.Key_Delete)
    qtbot.keyClick(line, Qt.Key.Key_Return)
    settled(qtbot, dialog)


def fill_spring(qtbot, dialog):
    write(qtbot, dialog, SPRING)
    given = {**VALUES, "m": Entered(500, "g")}
    for name, one in given.items():
        fill(qtbot, dialog, name, _VALUE, f"{one.value:g}")
        fill(qtbot, dialog, name, _UNIT, one.unit)


def damped(t, x0=0.05, k=200.0, c=2.0, m=0.5):
    """由靜止釋放的阻尼振盪；位置與速度，SI 單位。"""
    decay = c / (2 * m)
    fast = math.sqrt(k / m - decay**2)
    fade = x0 * np.exp(-decay * t)
    return (
        fade * (np.cos(fast * t) + decay / fast * np.sin(fast * t)),
        -fade * k / (m * fast) * np.sin(fast * t),
    )


def source(dialog, name):
    return dialog.terms.cellWidget(dialog.terms.names().index(name), _SOURCE)


# --- 完整的流程 ---


def test_typed_equations_are_solved_and_the_program_agrees(qtbot, space):  # noqa: F811
    """由空白的工作區開始，不寫程式算出阻尼振盪，再修改參數重新計算。"""

    def act(dialog):
        assert "還沒有輸入方程式" in dialog.message.text()
        assert not dialog.source.isVisible() and not dialog.element.isVisible()
        assert not dialog.terms.isVisible() and not dialog.add_button.isEnabled()
        fill_spring(qtbot, dialog)
        fill_line(qtbot, dialog, dialog.end, "3")
        assert dialog.message.text() == ""
        found = rows(dialog)
        assert [row[:3] for row in found] == [["x", "mm", "50"], ["v", "m/s", "0"]]
        half = math.pi / math.sqrt(396)  # 半個週期後是最小值
        assert float(found[0][4]) == pytest.approx(-50 * math.exp(-2 * half), rel=1e-3)
        assert [dialog.charts.tabText(i) for i in range(2)] == ["x", "v"]
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        assert dialog.copied.text() == "已複製；貼上後按 Ctrl+Enter 執行"
        click(qtbot, dialog.add_button)

    during(qtbot, space.ode_action, act)
    kept = {v.name: v for v in space.selected()}
    assert list(kept) == ["x", "v"]
    x, v = damped(kept["x"].time)
    assert kept["x"].time[-1] == 3 and len(kept["x"].time) == 1001
    assert kept["x"].values == pytest.approx(1000 * x, abs=50e-6)
    assert kept["v"].values == pytest.approx(v, abs=1e-6)
    assert kept["x"].note == (
        "x' = v、v' = -(k * x + c * v) / m；k = 200 N/m、c = 2 N*s/m、m = 500 g；"
        "開始時 x = 50 mm、v = 0 m/s"
    )
    space.add_variables((Variable("其他", 1),))
    run_in_console(qtbot, space, {"其他"}, kept)

    def again(dialog):
        assert dialog.equations.toPlainText() == SPRING and dialog.end.text() == "3"
        fill(qtbot, dialog, "c", _VALUE, "0")
        assert float(rows(dialog)[0][4]) == pytest.approx(-50, rel=1e-3)
        click(qtbot, dialog.add_button)

    asked = []

    def ask(title, text, labels):
        asked.append(text)
        return QMessageBox.StandardButton.No  # 保留兩者

    space._ask = ask
    during(qtbot, space.ode_action, again)
    assert "x、v" in asked[0]
    assert [v.name for v in space.selected()] == ["x_2", "v_2"]
    assert space.workspace["x"] is kept["x"]


def test_values_and_times_come_from_the_workspace(qtbot, space):  # noqa: F811
    space.add_variables((AMBIENT, CLOCK, Variable("其他", [1.0, 2])))

    def act(dialog):
        write(qtbot, dialog, COOLING)
        box = source(dialog, "Ta")
        assert [box.itemText(i) for i in range(box.count())] == ["直接輸入", "Ta"]
        assert box.currentText() == "Ta" and source(dialog, "T").currentText() == "直接輸入"
        fill(qtbot, dialog, "T", _VALUE, "80")
        fill(qtbot, dialog, "T", _UNIT, "degC")
        fill(qtbot, dialog, "tau", _VALUE, "5")
        fill(qtbot, dialog, "tau", _UNIT, "min")
        assert "「T」的單位「degC」可能是溫度或溫差" in dialog.message.text()
        kinds = [dialog.terms.cellWidget(row, _KIND).isEnabled() for row in range(3)]
        assert kinds == [True, False, False]  # 工作區的變數已經有種類
        choose(qtbot, dialog.terms.cellWidget(0, _KIND), "溫度")
        settled(qtbot, dialog)
        choose(qtbot, dialog.times, "和「量測」相同")
        settled(qtbot, dialog)
        assert not dialog.end.isVisible() and not dialog.step.isVisible()
        assert dialog.message.text() == ""
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        assert "先把變數送入主控台" in dialog.copied.text()
        click(qtbot, dialog.add_button)

    during(qtbot, space.ode_action, act)
    (found,) = space.selected()
    assert (found.name, found.unit, found.temperature) == ("T", "degC", Temperature.ABSOLUTE)
    assert np.array_equal(found.time, CLOCK.time)
    assert found.values == pytest.approx(25 + 55 * np.exp(-CLOCK.time / 300), abs=3e-4)
    run_in_console(qtbot, space, {"Ta", "量測"}, {"T": found})


# --- 方程式的寫法 ---


def test_equations_can_be_written_in_several_ways():
    expected = {"x": "v", "v": "-k * x"}
    for text in (
        "x' = v\nv' = -k * x",
        "\n dx/dt = v \n\n d v / dt=-k * x\n".replace("d v", "dv"),
        "x′ = v\nv’ = -k * x",
        "ｘ＇＝ｖ\nv´ = -k * x",
    ):
        assert parse_equations(text) == expected
    assert parse_equations("角度' = 速度 * sin(t)") == {"角度": "速度 * sin(t)"}


def test_parameters_are_listed_in_order():
    rates = parse_equations("v' = g - b * v + pi * t\nx' = v + b + a")
    assert parameters_in(rates) == ("g", "b", "a")


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("", "還沒有輸入方程式"),
        ("x' = v\nv'", "第 2 行不是一個方程式"),
        ("x' = a = b", "第 1 行不是一個方程式"),
        ("\nx = v", "第 2 行的左邊「x」不是變數的變化率"),
        ("2x' = v", "第 1 行的左邊「2x'」"),
        ("x'' = -x", "第 1 行是高階的方程式"),
        ('x" = -x', "第 1 行是高階的方程式"),
        ("x″ = -x", "例如 x' = v，再寫 v'"),
        ("x' = v\nx' = 1", "第 2 行和第 1 行都是「x」的方程式"),
        ("x' = v\nv' = -x'", "第 2 行的右邊有變化率"),
        ("x' = 2 * (", "第 1 行：算式"),
        ("x' =", "第 1 行：算式是空白"),
        ("t' = 1", "「t」代表時間"),
        ("sin' = 1", "「sin」是算式中的函數或常數"),
        ("dpi/dt = 1", "「pi」是算式中的函數或常數"),
    ],
)
def test_wrong_equations_name_the_line(text, said):
    with pytest.raises(SettingsError) as error:
        parse_equations(text)
    assert said in str(error.value)


# --- 計算 ---


def test_variables_with_the_same_unit_share_a_chart():
    given = {name: Entered(i, "V" if i % 2 else None) for i, name in enumerate("abcd")}
    outcome = analyse(OdeSettings("a'=1\nb'=1\nc'=2\nd'=0", given, begin=2, end=4, step=0.5))
    assert [chart.title for chart in outcome.charts] == ["a、c", "b、d"]
    assert outcome.charts[1].y_label == "b、d (V)"
    assert [t.name for t in outcome.charts[0].traces] == ["a", "c"]
    assert np.array_equal(outcome.variables[2].time, [2, 2.5, 3, 3.5, 4])
    assert outcome.charts[0].traces[1].y == pytest.approx([2, 3, 4, 5, 6])
    assert outcome.rows[2][:6] == ("c", "", "2", "6", "2", "6")
    many = {f"x{i}": Entered(i) for i in range(8)}
    outcome = analyse(OdeSettings("\n".join(f"{name}' = 1" for name in many), many))
    assert [len(chart.traces) for chart in outcome.charts] == [6, 2]


def run(settings, *sources):
    """執行顯示的程式。"""
    names = {v.name: v for v in sources}
    exec(program(settings), names)  # 內容由本軟體產生
    return names


@pytest.mark.parametrize("step", [None, 0.25])
def test_the_program_gives_the_same_values(step, capsys):
    settings = OdeSettings(SPRING, {**VALUES, "m": MASS}, 0.5, 2, step, accuracy=1e-8)
    outcome = analyse(settings)
    found = run(settings, MASS)
    for variable in outcome.variables:
        same_values(found[variable.name], variable)
    assert len(outcome.variables[0].time) == (1001 if step is None else 7)
    assert "m = 500 g" in outcome.variables[0].note
    assert "accuracy=1e-08" in program(settings)
    assert capsys.readouterr().out


def test_names_in_the_program_do_not_collide():
    given = {"solution": Entered(1), "Quantity": Entered(2, "s"), "k": Entered(3, "K", None)}
    given["k"] = Entered(3, "K", Temperature.DIFFERENCE)
    settings = OdeSettings("solution' = -solution\nQuantity' = 1 + 0 * k", given, end=1)
    found = run(settings)
    for variable in analyse(settings).variables:
        same_values(found[variable.name], variable)


def test_a_value_may_share_its_name_with_the_result():
    start = Variable("x", 3, "m")
    settings = OdeSettings("x' = 0 * x", {"x": start}, end=1)
    assert np.array_equal(run(settings, start)["x"].values, np.full(1001, 3.0))


def test_problems_from_the_solver_are_shown():
    with pytest.raises(OdeError, match="只能計算到約 20"):
        analyse(OdeSettings("h' = -0.1 * sqrt(h)", {"h": Entered(1)}, end=60))
    outcome = analyse(OdeSettings("x' = x", {"x": Entered(1, "m")}, end=1))
    assert "「x」的方程式兩邊單位不一致" in outcome.notes[0]
    with pytest.raises(SettingsError, match="「a」沒有數值"):
        analyse(OdeSettings("x' = a", {"x": Entered(1)}))


def test_times_of_a_variable_replace_the_interval():
    given = {
        "T": Entered(80, "degC", Temperature.ABSOLUTE),
        "Ta": AMBIENT,
        "tau": Entered(300, "s"),
    }
    settings = OdeSettings(COOLING, given, begin=5, step=0.1, times=CLOCK)
    (found,) = analyse(settings).variables
    assert np.array_equal(found.time, CLOCK.time)
    same_values(run(settings, AMBIENT, CLOCK)["T"], found)


def test_only_suitable_variables_are_offered():
    assert usable_value(MASS) and not usable_value(CLOCK)
    assert not usable_value(Variable("w", [1.0])) and not usable_value(Variable("b", True))
    assert usable_times(CLOCK) and not usable_times(MASS)
    assert not usable_times(Variable("一筆", [1.0], time=[0.0]))


# --- 畫面 ---


def test_results_cannot_be_added_while_typing(qtbot, opened):
    dialog = opened()
    fill_spring(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    qtbot.keyClicks(dialog.equations, " ")
    assert dialog.busy
    assert not dialog.add_button.isEnabled() and not dialog.copy_button.isEnabled()
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    dialog.refresh()  # 計算途中又開始輸入：完成後不可顯示先前的結果
    qtbot.keyClicks(dialog.equations, " ")
    qtbot.waitUntil(lambda: dialog._job is None, timeout=20_000)
    assert dialog._outcome is None or not dialog._pause.isActive()
    settled(qtbot, dialog)


def test_typed_values_are_kept_when_names_change(qtbot, opened):
    dialog = opened()
    fill_spring(qtbot, dialog)
    write(qtbot, dialog, "x' = v +")
    assert "第 1 行：算式" in dialog.message.text() and rows(dialog) == []
    assert dialog.terms.names() == ("x", "v", "k", "c", "m")  # 保留表格
    write(qtbot, dialog, "x' = -k * x")
    assert dialog.terms.names() == ("x", "k")
    write(qtbot, dialog, SPRING)
    assert dialog.terms.item(3, _VALUE).text() == "2" and dialog.add_button.isEnabled()
    reopened = opened(entries=dialog.entries)
    assert rows(reopened) == rows(dialog)


def test_roles_are_updated_when_a_parameter_becomes_a_variable(qtbot, opened):
    dialog = opened()
    write(qtbot, dialog, "x' = v")
    assert dialog.terms.listed() == [("x", "初始值"), ("v", "參數")]
    write(qtbot, dialog, "x' = v\nv' = 1")
    assert dialog.terms.listed() == [("x", "初始值"), ("v", "初始值")]


def test_the_source_of_a_value_can_be_changed(qtbot, opened):
    dialog = opened(MASS)
    write(qtbot, dialog, SPRING)
    for name, one in VALUES.items():
        fill(qtbot, dialog, name, _VALUE, f"{one.value:g}")
    row = dialog.terms.names().index("m")
    assert dialog.terms.item(row, _VALUE).text() == "500"
    assert not dialog.terms.item(row, _VALUE).flags() & Qt.ItemFlag.ItemIsEditable
    choose(qtbot, source(dialog, "m"), "直接輸入")
    settled(qtbot, dialog)
    assert "「m」還沒有數值" in dialog.message.text()
    fill(qtbot, dialog, "m", _VALUE, "2")
    assert dialog.settings().given["m"] == Entered(2.0)
    # 選過直接輸入後，再次開啟時不可換回同名的變數。
    assert opened(MASS, entries=dialog.entries).settings().given["m"] == Entered(2.0)
    choose(qtbot, source(dialog, "m"), "m")
    settled(qtbot, dialog)
    assert dialog.settings().given["m"] is MASS
    entries = dialog.entries
    # 工作區已經沒有這個變數時，恢復先前輸入的數值。
    assert opened(entries=entries).settings().given["m"] == Entered(2.0)


def test_wrong_values_are_explained(qtbot, opened):
    dialog = opened()
    write(qtbot, dialog, "x' = -a * x")
    assert "「x、a」還沒有數值" in dialog.message.text()
    write(qtbot, dialog, "x' = -a *")  # 先說明方程式的錯誤，表格是先前的內容
    assert "第 1 行：算式" in dialog.message.text()
    write(qtbot, dialog, "x' = -a * x")
    fill(qtbot, dialog, "x", _VALUE, "1 m")
    fill(qtbot, dialog, "a", _VALUE, "  ")
    assert "「a」還沒有數值" in dialog.message.text()
    fill(qtbot, dialog, "a", _VALUE, "1")
    assert "「x」的初始值「1 m」不是數字" in dialog.message.text()
    fill(qtbot, dialog, "x", _VALUE, "nan")
    assert "「x」是 NaN 或無限大" in dialog.message.text()
    fill(qtbot, dialog, "x", _VALUE, "1")
    fill(qtbot, dialog, "x", _UNIT, "meterz")
    assert "meterz" in dialog.message.text() and not dialog.add_button.isEnabled()
    fill(qtbot, dialog, "x", _UNIT, "")
    assert dialog.add_button.isEnabled()
    for line, text, said in (
        (dialog.end, "", "沒有結束的時刻"),
        (dialog.end, "-1", "不合規定"),
        (dialog.end, "10 s", "結束「10 s」不是數字"),
        (dialog.step, "20", "比整個時段長"),
        (dialog.accuracy, "1", "準確度 1.0 不合規定"),
    ):
        before = line.text()
        fill_line(qtbot, dialog, line, text)
        assert said in dialog.message.text() and not dialog.add_button.isEnabled()
        fill_line(qtbot, dialog, line, before)
        assert dialog.add_button.isEnabled()
    fill_line(qtbot, dialog, dialog.begin, "4")
    assert dialog.settings().begin == 4
    fill_line(qtbot, dialog, dialog.begin, "")  # 空白時由 0 開始
    fill_line(qtbot, dialog, dialog.step, "2.5")
    fill_line(qtbot, dialog, dialog.accuracy, "1e-9")
    settings = dialog.settings()
    assert (settings.begin, settings.end, settings.step, settings.accuracy) == (0, 10, 2.5, 1e-9)


def test_temperature_kind_fits_in_the_table(qtbot, opened):
    dialog = opened(CLOCK)
    write(qtbot, dialog, "T' = -(T - Ta) / tau")
    terms = dialog.terms
    assert terms.isColumnHidden(_KIND)
    fill(qtbot, dialog, "Ta", _UNIT, "degC")
    assert not terms.isColumnHidden(_KIND)
    assert [terms.cellWidget(row, _KIND).isEnabled() for row in range(3)] == [False, True, False]
    total = sum(terms.columnWidth(i) for i in range(terms.columnCount()))
    assert total <= terms.viewport().width()  # 不必捲動就看得到
    choose(qtbot, terms.cellWidget(1, _KIND), "溫差")
    choose(qtbot, dialog.times, "和「量測」相同")
    settled(qtbot, dialog)
    reopened = opened(CLOCK, entries=dialog.entries)
    assert reopened.terms.cellWidget(1, _KIND).currentData() is Temperature.DIFFERENCE
    assert reopened.times.currentData() is CLOCK
    assert opened(entries=dialog.entries).times.currentData() is None  # 變數已經不在


def test_closing_while_typing_stops_the_calculation(qtbot, opened):
    dialog = opened()
    qtbot.keyClicks(dialog.equations, "x' = 1")
    dialog.reject()
    assert not dialog.busy
