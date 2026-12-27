"""最佳化的對話框：以鍵盤輸入目標與限制條件後和解析解比對，顯示的程式得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from test_fit_gui import cell as fill
from test_fit_gui import same_values
from test_main_window import errors  # noqa: F401
from test_ode_gui import fill_line
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401
from test_table_gui import during, run_in_console

from labcontrol.analysis.optimization import OptimizationError, Range, optimize
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.ode_tool import Entered
from labcontrol.apps.optimize_tool import (
    OptimizeSettings,
    analyse,
    names_used,
    parse_constraints,
    program,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.units import Temperature
from labcontrol.gui.optimize_dialog import (
    _HIGH,
    _KIND,
    _LOW,
    _UNIT,
    _USE,
    _VALUE,
    OptimizeDialog,
)

# 示範用的數值，不是實測資料。
BEAM = "密度 * b * h * L"
LIMITS = "6 * F * L / (b * h**2) <= 應力上限\n4 * F * L**3 / (E * b * h**3) <= 下垂上限\nh <= 3 * b"
FIXED = {
    "F": Entered(100, "N"),
    "L": Entered(50, "cm"),
    "E": Entered(70, "GPa"),
    "密度": Entered(2700, "kg/m**3"),
    "應力上限": Entered(80, "MPa"),
    "下垂上限": Entered(2, "mm"),
}
SIZES = {"b": Range(5, 50, "mm"), "h": Range(5, 50, "mm")}
POWER = "V**2 * R / (R + Rs)**2"
SOURCE = Variable("Rs", 50, "ohm")


@pytest.fixture
def opened(qtbot):
    def make(*others, entries=None):
        dialog = OptimizeDialog(others, entries)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitUntil(dialog.isActiveWindow)
        settled(qtbot, dialog)
        return dialog

    return make


def write(qtbot, dialog, text):
    """以鍵盤輸入限制條件，取代原本的內容。"""
    click(qtbot, dialog.constraints.viewport())
    dialog.constraints.selectAll()
    qtbot.keyClick(dialog.constraints, Qt.Key.Key_Delete)
    for i, line in enumerate(text.split("\n")):
        if i:
            qtbot.keyClick(dialog.constraints, Qt.Key.Key_Return)
        qtbot.keyClicks(dialog.constraints, line)
    settled(qtbot, dialog)


def use(dialog, name):
    return dialog.terms.cellWidget(dialog.terms.names().index(name), _USE)


def pick(qtbot, dialog, box, text):
    """選擇後等選單關閉，之後的點選才不會落在選單上。"""
    choose(qtbot, box, text)
    qtbot.waitUntil(lambda: not box.view().isVisible())
    settled(qtbot, dialog)


def adjust(qtbot, dialog, name, one):
    if use(dialog, name).currentText() != "調整":
        pick(qtbot, dialog, use(dialog, name), "調整")
    fill(qtbot, dialog, name, _LOW, f"{one.low:g}")
    fill(qtbot, dialog, name, _HIGH, f"{one.high:g}")
    if one.unit:
        fill(qtbot, dialog, name, _UNIT, one.unit)


def fix(qtbot, dialog, name, one):
    fill(qtbot, dialog, name, _VALUE, f"{one.value:g}")
    if one.unit:
        fill(qtbot, dialog, name, _UNIT, one.unit)


def lightest():
    """應力有餘裕，下垂與比例剛好達到界線：以 b = h / 3 代入下垂的公式，SI 單位。"""
    h = (4 * 100 * 0.5**3 * 3 / (70e9 * 0.002)) ** 0.25
    return h / 3, h, 2700 * h / 3 * h * 0.5


# --- 完整的流程 ---


def test_typed_problem_is_solved_and_the_program_agrees(qtbot, space):  # noqa: F811
    """由空白的工作區開始，不寫程式找出最輕的懸臂梁，再固定其中一個尺寸重新計算。"""
    b, h, mass = lightest()

    def act(dialog):
        qtbot.waitUntil(dialog.isActiveWindow)
        assert "還沒有輸入目標" in dialog.message.text()
        assert not dialog.source.isVisible() and not dialog.element.isVisible()
        assert not dialog.terms.isVisible() and not dialog.add_button.isEnabled()
        fill_line(qtbot, dialog, dialog.goal, "rho * b * h * L")
        assert "還沒有要調整的參數" in dialog.message.text()
        fill_line(qtbot, dialog, dialog.unit, "g")
        write(qtbot, dialog, "4 * F * L**3 / (E * b * h**3) <= sag\nh <= 3 * b")
        assert dialog.terms.names() == ("rho", "b", "h", "L", "F", "E", "sag")
        for name, one in SIZES.items():
            adjust(qtbot, dialog, name, one)
        given = {**FIXED, "rho": FIXED["密度"], "sag": FIXED["下垂上限"]}
        for name in ("rho", "L", "F", "E"):
            fix(qtbot, dialog, name, given[name])
        assert dialog.message.text().startswith("「sag」的數值還沒有填寫")
        fix(qtbot, dialog, "sag", given["sag"])
        assert dialog.message.text() == ""
        found = rows(dialog)
        assert found[0] == ["目標（最小）", f"{1000 * mass:.6g}", "g", ""]
        assert found[1] == ["b", f"{1000 * b:.6g}", "mm", ""]
        assert found[3][1:] == ["0.002 <= 0.002", "SI", "剛好達到界線"]
        assert "&lt;=" in dialog.table.item(3, 0).toolTip()
        assert [dialog.charts.tabText(i) for i in range(2)] == ["b", "h"]
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        assert dialog.copied.text() == "已複製；貼上後按 Ctrl+Enter 執行"
        click(qtbot, dialog.add_button)

    during(qtbot, space.optimize_action, act)
    kept = {v.name: v for v in space.selected()}
    assert list(kept) == ["b", "h", "目標"]
    assert float(kept["b"].values) == pytest.approx(1000 * b, rel=1e-6)
    assert float(kept["h"].values) == pytest.approx(1000 * h, rel=1e-6)
    assert float(kept["目標"].values) == pytest.approx(1000 * mass, rel=1e-9)
    assert kept["目標"].note == (
        "使 rho * b * h * L 最小；"
        "限制條件 4 * F * L**3 / (E * b * h**3) <= sag、h <= 3 * b；"
        "範圍 b = 5 到 50 mm、h = 5 到 50 mm；"
        "rho = 2700 kg/m**3、L = 50 cm、F = 100 N、E = 70 GPa、sag = 2 mm"
    )
    space.add_variables((Variable("其他", 1),))
    run_in_console(qtbot, space, {"其他"}, kept)

    def again(dialog):
        """恢復上次的內容；b 已經在工作區，但上次選了「調整」，因此維持調整。"""
        assert dialog.constraints.toPlainText().endswith("h <= 3 * b")
        assert use(dialog, "b").currentText() == "調整"
        pick(qtbot, dialog, use(dialog, "b"), "固定")
        fix(qtbot, dialog, "b", Entered(12, "mm"))  # 改用較寬的規格，只剩下垂的限制
        assert [row[0] for row in rows(dialog)][:2] == ["目標（最小）", "h"]
        expected = (4 * 100 * 0.5**3 / (70e9 * 0.012 * 0.002)) ** (1 / 3)
        assert float(rows(dialog)[1][1]) == pytest.approx(1000 * expected, rel=1e-5)
        click(qtbot, dialog.add_button)

    space._ask = lambda *_: QMessageBox.StandardButton.No  # 保留兩者
    during(qtbot, space.optimize_action, again)
    assert [v.name for v in space.selected()] == ["h_2", "目標_2"]


def test_a_value_from_the_workspace_is_used(qtbot, space):  # noqa: F811
    """負載和電源內阻相同時功率最大，等於 V²/(4 Rs)。"""
    space.add_variables((SOURCE, Variable("時間序列", [1.0, 2], "V", [0.0, 1])))

    def act(dialog):
        qtbot.waitUntil(dialog.isActiveWindow)
        pick(qtbot, dialog, dialog.direction, "最大")
        fill_line(qtbot, dialog, dialog.goal, POWER)
        box = use(dialog, "Rs")
        assert [box.itemText(i) for i in range(box.count())] == ["固定", "調整", "Rs"]
        assert box.currentText() == "Rs" and use(dialog, "V").currentText() == "固定"
        assert dialog.terms.text(2, _VALUE) == "50" and dialog.terms.text(2, _UNIT) == "ohm"
        fix(qtbot, dialog, "V", Entered(12, "V"))
        adjust(qtbot, dialog, "R", Range(1, 1e6, "ohm"))
        fill_line(qtbot, dialog, dialog.unit, "mW")
        assert rows(dialog)[0][:3] == ["目標（最大）", "720", "mW"]
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        assert "先把變數送入主控台" in dialog.copied.text()
        click(qtbot, dialog.add_button)

    during(qtbot, space.optimize_action, act)
    kept = {v.name: v for v in space.selected()}
    assert float(kept["R"].values) == pytest.approx(50, rel=1e-5)
    assert float(kept["目標"].values) == pytest.approx(720, rel=1e-9)
    run_in_console(qtbot, space, {"Rs"}, kept)


# --- 目標與限制條件的寫法 ---


def test_constraints_are_listed_one_per_line():
    text = "\n x + y <= 3 \n\nx ≥ 1\ny = 2 * x"
    assert parse_constraints(text) == ("x + y <= 3", "x ≥ 1", "y = 2 * x")
    assert names_used("b * a", "c + sin(a) <= d\npi * e = 1") == ("b", "a", "c", "d", "e")


@pytest.mark.parametrize(
    ("goal", "constraints", "said"),
    [
        (" ", "", "還沒有輸入目標"),
        ("y = x", "", "目標含有等號或比較符號"),
        ("x <= 2", "", "目標含有等號或比較符號"),
        ("x * (", "", "算式"),
        ("x", "x <= 1\n\nx + 1", "第 3 行：限制條件"),
        ("x", "1 <= x <= 3", "第 1 行：限制條件"),
        ("x", "x < 3", "第 1 行：限制條件"),
        ("x", "x >= 0\nx + <= 3", "第 2 行：算式"),
        ("x", "x <=", "第 1 行：算式是空白"),
    ],
)
def test_wrong_expressions_are_explained(goal, constraints, said):
    with pytest.raises(SettingsError if said != "算式" else Exception) as error:
        names_used(goal, constraints)
    assert said in str(error.value)


# --- 計算 ---


def beam(**changes):
    options = {"goal": BEAM, "terms": SIZES | FIXED, "constraints": LIMITS, "unit": "g"}
    return OptimizeSettings(**(options | changes))


def test_every_constraint_shows_both_sides():
    outcome = analyse(beam())
    b, h, _ = lightest()
    assert [row[0] for row in outcome.rows[3:]] == LIMITS.split("\n")
    stress = 6 * 100 * 0.5 / (b * h**2)
    assert outcome.rows[3][1:] == (f"{stress:.6g} <= 8e+07", "SI", "還有餘裕")
    assert [row[3] for row in outcome.rows[4:]] == ["剛好達到界線"] * 2
    # 寫成 >= 時，兩邊維持原本的順序。
    terms = {"x": Range(0, 9), "y": Range(0, 9)}
    outcome = analyse(OptimizeSettings("x + y", terms, "x >= 2\n8 >= y\ny = 2 * x"))
    assert [row[1] for row in outcome.rows[3:]] == ["2 >= 2", "8 >= 4", "4 = 4"]
    assert [row[3] for row in outcome.rows[3:]] == ["剛好達到界線", "還有餘裕", "相等"]


def test_charts_separate_the_places_that_break_a_constraint():
    outcome = analyse(beam())
    first = outcome.charts[0]
    b, h, _ = lightest()
    met, broken, best = first.traces
    assert (first.title, first.y_label) == ("b", "目標 (g)")
    assert first.x_label == "b (mm)，其他參數固定在最佳值"
    assert met.x[0] == 5 and met.x[-1] == 50 and not first.log_x
    # h 固定時 b 不能更小，因此違反的部分在最佳值的左邊；交界的一段兩邊都有。
    good, bad = np.isfinite(met.y), np.isfinite(broken.y)
    assert np.array_equal(good, met.x >= 1000 * b)
    assert np.count_nonzero(good & bad) == 1 and (good | bad).all()
    line = 1000 * 2700 * met.x / 1000 * h * 0.5
    assert met.y[good] == pytest.approx(line[good], rel=1e-6)
    assert broken.y[bad] == pytest.approx(line[bad], rel=1e-6)
    assert best.marks and best.layer == 1
    assert (best.x[0], best.y[0]) == (outcome.variables[0].values, outcome.variables[2].values)
    # 另一張圖改變的是 h，b 固定；變小時下垂太多，變大時超過比例，因此整條都違反。
    met, broken, _ = outcome.charts[1].traces
    whole = np.fmax(met.y, broken.y)
    assert whole == pytest.approx(1000 * 2700 * b * met.x / 1000 * 0.5, rel=1e-6)
    assert not np.isfinite(met.y).any()
    # 中間的一段符合時，兩側的交界都相連。
    outcome = analyse(OptimizeSettings("(x - 3)**2", {"x": Range(0, 10)}, "x >= 2\nx <= 5"))
    met, broken, _ = outcome.charts[0].traces
    assert met.x[np.isfinite(met.y) & np.isfinite(broken.y)] == pytest.approx([2, 5])


def test_charts_without_constraints_and_with_wide_ranges():
    terms = {"V": Entered(12, "V"), "Rs": SOURCE, "R": Range(1, 1e6, "ohm")}
    outcome = analyse(OptimizeSettings(POWER, terms, maximize=True, unit="W"))
    (chart,) = outcome.charts
    assert [t.name for t in chart.traces] == ["目標", "最佳"]
    assert chart.log_x is True and chart.logarithmic is False
    x, y = chart.traces[0].x, chart.traces[0].y
    assert np.diff(np.log(x)) == pytest.approx(math.log(1e6) / 1000)
    assert y == pytest.approx(144 * x / (x + 50) ** 2)
    (chart,) = analyse(OptimizeSettings("-1 - x", {"x": Range(0, 5)})).charts
    assert chart.logarithmic is None
    # 不能計算的位置斷開。
    (chart,) = analyse(
        OptimizeSettings("(x - 1)**2 - 4 + 0 * sqrt(4 - x)", {"x": Range(0, 5)})
    ).charts
    assert chart.logarithmic is None and chart.log_x is False
    curve = chart.traces[0]
    assert np.array_equal(np.isnan(curve.y), curve.x > 4)


def test_ends_and_units_are_explained():
    outcome = analyse(OptimizeSettings("x - y", {"x": Range(1, 3, "mm"), "y": Range(1, 3, "mm")}))
    assert outcome.rows == (
        ("目標（最小）", "-0.002", "", "沒有指定單位，是 SI 的數值"),
        ("x", "1", "mm", "停在下限"),
        ("y", "3", "mm", "停在上限"),
    )
    assert "停在範圍的界限" in outcome.notes[0]
    # 換算成 SI 再換回來會有捨入誤差，因此上限直接使用填寫的數值。
    outcome = analyse(OptimizeSettings("-x", {"x": Range(1, 31.4, "mm")}))
    assert outcome.rows[1][3] == "停在上限" and outcome.charts[0].traces[0].x[-1] == 31.4
    outcome = analyse(OptimizeSettings("(x - 1)**2", {"x": Range(0, 3)}))
    assert outcome.rows[0][3] == "" and outcome.rows[1][3] == ""


def run(settings, *sources):
    """執行顯示的程式。"""
    names = {v.name: v for v in sources}
    exec(program(settings), names)  # 內容由本軟體產生
    return names


WARM = Variable("T0", 20, "degC", temperature=Temperature.ABSOLUTE)
CASES = {
    "beam": (beam(),),
    "power": (
        OptimizeSettings(
            POWER, {"V": Entered(12, "V"), "Rs": SOURCE, "R": Range(1, 99, "ohm")}, maximize=True
        ),
        SOURCE,
    ),
    "temperature": (
        OptimizeSettings(
            "(T - T0 - d)**2 + 目標",
            {
                "T": Range(0, 50, "degC", Temperature.ABSOLUTE),
                "T0": WARM,
                "d": Entered(5, "delta_degC", Temperature.DIFFERENCE),
                "目標": Entered(1),
            },
        ),
        WARM,
    ),
    "names": (OptimizeSettings("(best - Range)**2", {"best": Range(0, 5), "Range": Entered(2)}),),
}


@pytest.mark.parametrize("case", CASES)
def test_the_program_gives_the_same_values(case, capsys):
    settings, *sources = CASES[case]
    outcome = analyse(settings)
    found = run(settings, *sources)
    for variable in outcome.variables:
        same_values(found[variable.name], variable)
    assert capsys.readouterr().out
    if case == "temperature":
        assert [v.name for v in outcome.variables] == ["T", "目標_2"]
        assert float(outcome.variables[0].values) == pytest.approx(25, abs=1e-4)


def test_problems_from_the_solver_are_shown():
    with pytest.raises(OptimizationError, match="找不到符合全部限制條件"):
        analyse(OptimizeSettings("x", {"x": Range(0, 1)}, "x >= 2"))
    with pytest.raises(SettingsError, match="「a」沒有數值"):
        analyse(OptimizeSettings("a * x", {"x": Range(0, 1)}))
    outcome = analyse(OptimizeSettings("x + 1", {"x": Range(0, 1, "m")}))
    assert any("單位不一致" in note for note in outcome.notes)


def test_a_slice_changes_only_one_parameter():
    best = optimize("(x - 1)**2 + y", {"x": (0, 4), "y": (2, 3)}, constraints=["x + y <= 4"])
    line = best.along("x", 5)
    assert np.array_equal(line.at, [0, 1, 2, 3, 4]) and not line.logarithmic
    assert line.goal == pytest.approx([3, 2, 3, 6, 11])
    assert np.array_equal(line.met, [True, True, True, False, False])
    assert best.sides[0] == pytest.approx((3, 4))
    with pytest.raises(OptimizationError, match="沒有參數「z」"):
        best.along("z")
    assert "_along" not in repr(best)


# --- 畫面 ---


def simple(qtbot, dialog):
    fill_line(qtbot, dialog, dialog.goal, "(x - a)**2")
    adjust(qtbot, dialog, "x", Range(0, 10))
    fix(qtbot, dialog, "a", Entered(3))
    assert dialog.add_button.isEnabled()


def test_results_cannot_be_added_while_typing(qtbot, opened):
    dialog = opened()
    simple(qtbot, dialog)
    qtbot.keyClicks(dialog.constraints, "x >= 4")
    assert dialog.busy
    assert not dialog.add_button.isEnabled() and not dialog.copy_button.isEnabled()
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled() and rows(dialog)[1][1] == "4"


def test_typed_values_are_kept(qtbot, opened):
    dialog = opened()
    simple(qtbot, dialog)
    fill_line(qtbot, dialog, dialog.goal, "(x - a")
    assert "算式" in dialog.message.text() and rows(dialog) == []
    assert dialog.terms.names() == ("x", "a")  # 保留表格
    fill_line(qtbot, dialog, dialog.goal, "x")
    fill_line(qtbot, dialog, dialog.goal, "(x - a)**2")
    assert rows(dialog)[1][1] == "3"
    # 換成另一種用途再換回來，填過的內容仍在。
    pick(qtbot, dialog, use(dialog, "x"), "固定")
    assert dialog.terms.text(0, _LOW) == "" and "還沒有要調整的參數" in dialog.message.text()
    assert not dialog.terms.item(0, _LOW).flags() & Qt.ItemFlag.ItemIsEditable
    pick(qtbot, dialog, use(dialog, "x"), "調整")
    assert not dialog.terms.item(0, _VALUE).flags() & Qt.ItemFlag.ItemIsEditable
    pick(qtbot, dialog, dialog.direction, "最大")
    assert rows(dialog)[1][1] == "10"  # 改變後就重新計算
    fill_line(qtbot, dialog, dialog.unit, "m")
    reopened = opened(entries=dialog.entries)
    assert rows(reopened) == rows(dialog) and rows(dialog)[1][1] == "10"
    assert reopened.settings().maximize and reopened.settings().unit == "m"
    # 工作區出現同名的變數時，仍使用填過的數值。
    assert use(opened(Variable("a", 9), entries=dialog.entries), "a").currentText() == "固定"


def test_wrong_values_are_explained(qtbot, opened):
    dialog = opened()
    fill_line(qtbot, dialog, dialog.goal, "(x - a)**2")
    pick(qtbot, dialog, use(dialog, "x"), "調整")
    assert "「x」的下限、「x」的上限、「a」的數值還沒有填寫" in dialog.message.text()
    adjust(qtbot, dialog, "x", Range(5, 1))
    fill(qtbot, dialog, "a", _VALUE, "3 m")
    assert "「a」的數值「3 m」不是數字" in dialog.message.text()
    fill(qtbot, dialog, "a", _VALUE, "3")
    assert "「x」的範圍 5.0 到 1.0 不合規定" in dialog.message.text()
    fill(qtbot, dialog, "x", _HIGH, "abc")
    assert "「x」的上限「abc」不是數字" in dialog.message.text()
    fill(qtbot, dialog, "x", _HIGH, "9")
    assert dialog.add_button.isEnabled() and rows(dialog)[1][1] == "5"
    fill(qtbot, dialog, "x", _UNIT, "meterz")
    assert "meterz" in dialog.message.text() and not dialog.add_button.isEnabled()
    fill(qtbot, dialog, "x", _UNIT, "")
    fill_line(qtbot, dialog, dialog.unit, "nothing")
    assert "nothing" in dialog.message.text() and not dialog.add_button.isEnabled()


def test_temperature_kind_fits_in_the_table(qtbot, opened):
    dialog = opened()
    simple(qtbot, dialog)
    terms = dialog.terms
    assert terms.isColumnHidden(_KIND)
    fill(qtbot, dialog, "x", _UNIT, "degC")
    assert "「x」的單位「degC」可能是溫度或溫差" in dialog.message.text()
    assert "修正方式：選擇溫度的種類" in dialog.message.text()
    assert not terms.isColumnHidden(_KIND)
    assert [terms.cellWidget(row, _KIND).isEnabled() for row in range(2)] == [True, False]
    total = sum(terms.columnWidth(i) for i in range(terms.columnCount()))
    assert total <= terms.viewport().width()  # 不必捲動就看得到
    pick(qtbot, dialog, terms.cellWidget(0, _KIND), "溫差")
    assert dialog.settings().terms["x"] == Range(0, 10, "degC", Temperature.DIFFERENCE)
