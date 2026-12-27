"""線性代數與輸入數值的對話框：以滑鼠和鍵盤操作後和手算比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication
from test_fit_gui import same_values
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401
from test_table_gui import during, run_in_console

from labcontrol.analysis.linear import MatrixError
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.entry import EntryError, parse_values
from labcontrol.apps.linear_tool import (
    Kind,
    LinearSettings,
    analyse,
    matches,
    program,
    suggested_kind,
    usable_matrix,
    usable_right_side,
)
from labcontrol.apps.workbench import Chart, SettingsError, Trace
from labcontrol.core.units import Temperature
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.entry_dialog import EntryDialog
from labcontrol.gui.linear_dialog import LinearDialog

# 示範用的數值，不是實測資料。
R = Variable("R", [[3.0, -2], [-2, 5]], "ohm")
U = Variable("U", [10.0, 0], "V")
K = Variable("K", [[200.0, -100], [-100, 200]], "1/s**2")
T = np.arange(5.0)
TERMS = Variable("項", [[1.0, 1], [2, 1], [3, 1], [4, 1], [5, 1]], time=T)
FORCE = Variable("F", [2.6, 4.4, 6.5, 8.4, 10.6], time=T)
FLAT = Variable("M", TERMS.values)
TALL = Variable("y", FORCE.values)
SPIN = Variable("旋轉", [[0.0, 1], [-4, 0]], "1/s")
PHASOR = Variable("Z", [[3 + 4j, -1], [-1, 2 - 1j]], "ohm")


@pytest.fixture
def opened(qtbot):
    def make(*variables, together=()):
        every = [v for v in variables if usable_matrix(v)]
        dialog = LinearDialog(every, every[0], None, variables, together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def check(qtbot, box):
    qtbot.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))


def traces(outcome):
    return {chart.title: chart.traces for chart in outcome.charts}


# --- 完整的流程 ---


def test_typed_equations_are_solved_with_the_mouse_and_the_console(qtbot, space):  # noqa: F811
    """由空白的工作區開始，不寫程式解出兩個網目的電流。"""

    def enter(name, text, unit):
        def act(dialog):
            assert isinstance(dialog, EntryDialog)
            dialog.name.selectAll()
            qtbot.keyClicks(dialog.name, name)
            click(qtbot, dialog.values)
            for i, line in enumerate(text.split("\n")):
                if i:
                    qtbot.keyClick(dialog.values, Qt.Key.Key_Return)
                qtbot.keyClicks(dialog.values, line)
            qtbot.keyClicks(dialog.unit, unit)
            click(qtbot, dialog.add_button)

        dialog_action(qtbot, space.enter_action, act)

    enter("R", "3 -2\n-2 5", "ohm")
    enter("U", "10\n0", "V")
    assert np.array_equal(space.workspace["R"].values, R.values)
    assert np.array_equal(space.workspace["U"].values, U.values)
    space.select({"R"})

    def act(dialog):
        assert (dialog.source.currentText(), dialog.b.currentText()) == ("R", "U")
        assert dialog.kind.currentData() is Kind.SOLVE
        # 行列式是 11，由 Cramer 法則得到 50/11 與 20/11。
        assert rows(dialog) == [["1", "4.54545"], ["2", "1.81818"]]
        assert dialog.table.horizontalHeaderItem(1).text() == "U_解 (V/Ω)"
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.linear_action, act)
    kept = {v.name: v for v in space.selected()}
    assert set(kept) == {"U_解", "U_解_殘差"}
    assert kept["U_解"].values == pytest.approx([50 / 11, 20 / 11], rel=1e-14)
    assert kept["U_解"].to("A").values == pytest.approx([50 / 11, 20 / 11], rel=1e-14)
    assert kept["U_解"].note == "由「R」（A）與「U」（b）計算，聯立方程式 A x = b"
    run_in_console(qtbot, space, {"R", "U"}, kept)
    space.undo_action.trigger()
    assert "U_解" not in space.workspace and space.shown == []


def dialog_action(qtbot, action, act):
    """和 ``during`` 相同，但對話框沒有背景的計算。"""
    from PySide6.QtCore import QTimer

    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            act(dialog)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    QTimer.singleShot(0, start)
    action.trigger()
    if failures:
        raise failures[0]


def test_natural_frequencies_with_the_mouse(qtbot, space):  # noqa: F811
    space.add_variables((K,))

    def act(dialog):
        assert dialog.kind.currentData() is Kind.EIGEN  # 沒有可以當成 b 的變數
        assert not dialog.b.isVisible()
        found = rows(dialog)
        assert [row[1] for row in found] == ["100", "300"]  # k/m 與 3 k/m
        assert [abs(float(x)) for x in found[0][4:]] == pytest.approx([0.707107] * 2)
        assert float(found[1][4]) == pytest.approx(-float(found[1][5]))
        assert dialog.charts.count() == 2
        shapes = dialog._outcome.charts[1].traces
        assert [t.name for t in shapes] == ["向量 1", "向量 2"] and not shapes[0].marks
        click(qtbot, dialog.add_button)

    during(qtbot, space.linear_action, act)
    assert [v.name for v in space.selected()] == ["K_特徵值", "K_特徵向量"]
    assert space.workspace["K_特徵值"].unit == "1/s**2"


# --- 計算 ---


def test_least_squares_shows_data_residual_and_solution():
    for a, b in ((TERMS, FORCE), (FLAT, TALL)):
        outcome = analyse(a, LinearSettings(Kind.LEAST_SQUARES, b))
        # 正規方程式：斜率 2、截距 0.5。
        assert outcome.variables[0].values == pytest.approx([2, 0.5])
        found = traces(outcome)
        assert list(found) == ["資料與計算值", "殘差", "解"]
        data, computed = found["資料與計算值"]
        assert np.array_equal(data.y, b.values)
        assert computed.y == pytest.approx([2.5, 4.5, 6.5, 8.5, 10.5])
        assert found["殘差"][0].y == pytest.approx([0.1, -0.1, 0, -0.1, 0.1], abs=1e-14)
        assert "殘差的 RMS 0.0894" in outcome.notes[0] and "秩 2" in outcome.notes[0]
        timed = a.time is not None
        assert outcome.charts[0].x_label == ("時間 (s)" if timed else "第幾個方程式")
        assert np.array_equal(data.x, T if timed else T + 1) and data.marks is not timed
        assert outcome.charts[2].x_label == "第幾個未知數"


def test_condition_numbers_are_shown():
    a = Variable("A", [[1.0, 0], [0, 1000]])
    outcome = analyse(a, LinearSettings(b=Variable("b", [1.0, 1])))
    # 調整大小使用 2 的次方，因此剩下 0.5 與 1000/1024 的比。
    assert "條件數 1e+03（調整大小後 1.95）" in outcome.notes[0]
    risky = Variable("A", [[1, 2], [2, 4.0000001]])
    outcome = analyse(risky, LinearSettings(b=Variable("b", [3.0, 6])))
    assert any("條件數不佳" in note for note in outcome.notes)


def test_each_time_is_solved():
    b = Variable("b", np.stack([3 * T, 5 - T], axis=1), time=T)
    a = Variable("A", [[2.0, 0], [0, 4]])
    outcome = analyse(a, LinearSettings(b=b))
    assert outcome.titles == ("時間 (s)", "未知數 1", "未知數 2")
    assert outcome.rows[2] == ("2", "3", "0.75")
    (chart,) = outcome.charts
    assert chart.x_label == "時間 (s)" and [t.name for t in chart.traces] == ["解 1", "解 2"]
    assert np.array_equal(chart.traces[1].y, (5 - T) / 4) and not chart.traces[0].marks


def test_several_right_sides():
    b = Variable("b", np.eye(2) * 11, "V")
    outcome = analyse(R, LinearSettings(b=b))
    assert outcome.titles == ("未知數", "第 1 欄 (V/Ω)", "第 2 欄 (V/Ω)")
    assert outcome.rows == (("1", "5", "2"), ("2", "2", "3"))  # 11 倍的反矩陣


def test_complex_impedances():
    b = Variable("E", [10.0, 0], "V")
    outcome = analyse(PHASOR, LinearSettings(b=b))
    determinant = (3 + 4j) * (2 - 1j) - 1
    expected = np.array([10 * (2 - 1j), 10]) / determinant
    assert outcome.variables[0].values == pytest.approx(expected, rel=1e-14)
    assert outcome.charts == () and "結果是複數，沒有畫成圖" in outcome.notes
    assert outcome.rows[1][1] == f"{expected[1].real:.6g}{expected[1].imag:+.6g}j"


def test_eigenvalues_on_the_complex_plane():
    outcome = analyse(SPIN, LinearSettings(Kind.EIGEN))
    assert outcome.variables[0].values == pytest.approx([-2j, 2j])
    (chart,) = outcome.charts
    assert (chart.x_label, chart.y_label) == ("實部 (1/s)", "虛部 (1/s)")
    assert list(chart.traces[0].x) == [0, 0]
    assert chart.traces[0].y == pytest.approx([-2, 2])
    # 旋轉後實部只剩捨入誤差，不可放大成一張只有誤差的圖。
    turn = np.array([[0.6, -0.8], [0.8, 0.6]])
    tilted = replace(SPIN, values=turn @ SPIN.values @ np.diag([1, 3]) @ turn.T)
    assert not np.any(analyse(tilted, LinearSettings(Kind.EIGEN)).charts[0].traces[0].x)
    damped = Variable("A", [[-1.0, 5, 0], [-5, -1, 0], [0, 0, -3]])
    points = analyse(damped, LinearSettings(Kind.EIGEN)).charts[0].traces[0]
    assert points.x == pytest.approx([-3, -1, -1]) and points.y == pytest.approx([0, -5, 5])


def test_each_row_lists_one_eigenvector():
    # 特徵值 1 的向量是 (1, 0)，特徵值 3 的向量是 (1, 1)。
    outcome = analyse(Variable("A", [[1.0, 2], [0, 3]]), LinearSettings(Kind.EIGEN))
    assert [(row[1], *row[4:]) for row in outcome.rows] == [
        ("1", "1", "0"),
        ("3", "0.707107", "0.707107"),
    ]


def test_negative_zero_is_shown_as_zero():
    outcome = analyse(Variable("A", np.eye(2)), LinearSettings(b=Variable("b", [-0.0, 1])))
    assert [row[1] for row in outcome.rows] == ["0", "1"]


def test_factors_in_one_table():
    a = Variable("A", [[4.0, 2], [2, 10]], "N/m")
    outcome = analyse(a, LinearSettings(Kind.CHOLESKY))
    assert outcome.titles == ("因子", "列", "1", "2")
    assert [row[1:] for row in outcome.rows] == [("1", "2", "0"), ("2", "1", "3")]
    assert outcome.rows[0][0].startswith("L (") and outcome.charts == ()
    tall = Variable("A", [[3.0, 0], [0, -4], [0, 0]])
    outcome = analyse(tall, LinearSettings(Kind.SVD))
    assert [row[0] for row in outcome.rows] == ["U"] * 3 + ["S"] * 2 + ["V"] * 2
    assert outcome.rows[3] == ("S", "1", "4", "")  # 欄數不同時補上空白
    assert [v.name for v in outcome.variables] == ["A_U", "A_S", "A_V"]
    assert outcome.charts[0].logarithmic is False
    assert "A = U diag(S) Vᴴ；秩 2，條件數 1.33" in outcome.notes[0]
    spread = Variable("A", np.diag([1.0, 1e-6]))
    assert analyse(spread, LinearSettings(Kind.SVD)).charts[0].logarithmic is True
    singular = analyse(Variable("A", np.ones((2, 2))), LinearSettings(Kind.LU))
    assert not any("-0" in row for row in singular.rows)


def test_large_results_are_listed_in_part():
    rng = np.random.default_rng(1)
    a = Variable("A", rng.normal(size=(300, 300)))
    outcome = analyse(a, LinearSettings(b=Variable("b", rng.normal(size=300))))
    assert len(outcome.rows) == 200 and len(outcome.variables[0].values) == 300
    assert any("只列出一部分" in note for note in outcome.notes)
    outcome = analyse(a, LinearSettings(Kind.QR))
    assert {row[0] for row in outcome.rows} == {"Q", "R"} and len(outcome.rows) == 200
    assert len(outcome.titles) == 2 + 12
    assert sum("只列出一部分" in note for note in outcome.notes) == 1
    outcome = analyse(a, LinearSettings(b=Variable("b", rng.normal(size=(300, 5)))))
    assert len(outcome.charts[0].traces) == 4 and "圖只畫出前 4 欄" in outcome.notes


@pytest.mark.parametrize(
    "a, chosen",
    [
        (R, LinearSettings(b=U)),
        (R, LinearSettings(b=replace(U, name="solve"))),
        (PHASOR, LinearSettings(b=U)),
        (TERMS, LinearSettings(Kind.LEAST_SQUARES, FORCE)),
        (Variable("S", np.ones((3, 2))), LinearSettings(Kind.LEAST_SQUARES, Variable("b", T[:3]), True)),
        (replace(R, name="U_解"), LinearSettings(b=U)),
        (replace(R, name="U_解_殘差"), LinearSettings(b=U)),
        (replace(R, name="result"), LinearSettings(Kind.EIGEN)),
        (SPIN, LinearSettings(Kind.EIGEN)),
        (replace(R, name="lu"), LinearSettings(Kind.LU)),
        (FLAT, LinearSettings(Kind.QR)),
        (R, LinearSettings(Kind.CHOLESKY)),
        (FLAT, LinearSettings(Kind.SVD)),
    ],
)  # fmt: skip
def test_program_gives_the_same_variables(a, chosen, capsys):
    outcome = analyse(a, chosen)
    given = {v.name: v for v in (a, chosen.b) if v is not None}
    code = program(a, chosen)
    assert all(name in code.splitlines()[0] for name in given)
    names = dict(given)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        assert all(names[name] is variable for name, variable in given.items())
        for variable in outcome.variables:
            same_values(names[variable.name], variable)
    printed = capsys.readouterr().out
    warnings = [n for n in outcome.notes if "條件數不佳" in n or "資料不足" in n]
    assert all(note in printed for note in warnings)


# --- 對話框 ---


def test_problems_are_explained(qtbot, opened):
    singular = Variable("A", [[1.0, 2], [2, 4]])
    b = Variable("b", [3.0, 6])
    dialog = opened(singular, b)
    text = dialog.message.text()
    assert "奇異矩陣" in text and "第 1、2 欄" in text
    assert not dialog.add_button.isEnabled() and rows(dialog) == []
    choose(qtbot, dialog.kind, Kind.LEAST_SQUARES.value)
    settled(qtbot, dialog)
    assert "資料不足" in dialog.message.text() and dialog.minimum_norm.isVisible()
    check(qtbot, dialog.minimum_norm)
    settled(qtbot, dialog)
    # 在 x + 2y = 3 上最靠近原點的點。
    assert [float(row[1]) for row in rows(dialog)] == pytest.approx([0.6, 1.2])
    assert "長度最小" in dialog.message.text() and dialog.add_button.isEnabled()
    choose(qtbot, dialog.kind, Kind.SOLVE.value)  # 隱藏的選項不影響計算
    settled(qtbot, dialog)
    assert not dialog.add_button.isEnabled() and not dialog.minimum_norm.isVisible()


def test_suitable_right_side_is_chosen(qtbot, opened):
    short = Variable("短", [1.0, 2, 3])
    other = Variable("另一個", [1.0, 2], "V")
    dialog = opened(R, short, other, U, TERMS, FORCE, together=(R, U))
    assert (dialog.b.currentText(), dialog.kind.currentData()) == ("U", Kind.SOLVE)
    choose(qtbot, dialog.source, "項")
    settled(qtbot, dialog)
    assert dialog.b.currentText() == "F" and "時間序列" in dialog.message.text()
    assert dialog.kind.currentData() is Kind.SOLVE  # 不自動改變使用者看到的計算
    choose(qtbot, dialog.kind, Kind.LEAST_SQUARES.value)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    choose(qtbot, dialog.source, "R")
    settled(qtbot, dialog)
    assert dialog.b.currentText() == "U"
    choose(qtbot, dialog.b, "另一個")
    choose(qtbot, dialog.b, "短")
    settled(qtbot, dialog)
    assert "列數相同" in dialog.message.text() and not dialog.add_button.isEnabled()


def test_kind_follows_the_shape_of_the_matrix(opened):
    assert opened(FLAT, TALL).kind.currentData() is Kind.LEAST_SQUARES
    assert opened(FLAT).kind.currentData() is Kind.SVD
    assert opened(TERMS, FORCE).kind.currentData() is Kind.LEAST_SQUARES
    assert suggested_kind(R, True) is Kind.SOLVE and suggested_kind(R, False) is Kind.EIGEN


def test_which_variables_can_be_used():
    timed = Variable("t", np.zeros((5, 2, 2)), time=T)
    flags = Variable("旗標", [[True, False]])
    assert [usable_matrix(v) for v in (R, TERMS, PHASOR)] == [True] * 3
    assert [usable_matrix(v) for v in (U, FORCE, timed, flags)] == [False] * 4
    assert not usable_matrix(Variable("空", np.zeros((0, 2))))
    assert usable_right_side(U) and usable_right_side(R) and usable_right_side(FORCE)
    assert not usable_right_side(Variable("c", 1.0)) and not usable_right_side(flags)
    assert not matches(R, R) and not matches(R, None) and matches(R, K)
    assert matches(TERMS, FORCE) and not matches(TERMS, replace(FORCE, time=T + 1))
    assert not matches(TERMS, TALL) and not matches(FLAT, FORCE) and matches(FLAT, TALL)
    assert matches(Variable("A", np.eye(2)), replace(TERMS, time=T + 1))
    with pytest.raises(SettingsError, match="沒有可以當成 b"):
        analyse(R, LinearSettings())
    with pytest.raises(MatrixError, match="K"):
        analyse(Variable("A", np.eye(2) * 20, "degC", temperature=Temperature.ABSOLUTE),
                LinearSettings(Kind.LU))  # fmt: skip


def test_numbers_are_not_cut_off(qtbot, opened):
    matrix = Variable("A", [[0, 1.0, 0, 0], [-200, -2, 100, 1], [0, 0, 0, 1], [100, 1, -200, -2]])
    dialog = opened(matrix)
    table = dialog.table
    assert "j" in table.item(0, 5).text()
    for i in range(table.rowCount()):
        for j in range(table.columnCount()):
            width = table.fontMetrics().horizontalAdvance(table.item(i, j).text())
            assert table.columnWidth(j) > width + 6


def test_tables_take_the_space_when_there_is_no_chart(qtbot, opened):
    dialog = opened(R, U)
    assert dialog.drawing.isVisible()
    choose(qtbot, dialog.kind, Kind.LU.value)
    settled(qtbot, dialog)
    assert not dialog.drawing.isVisible()
    choose(qtbot, dialog.kind, Kind.SVD.value)
    settled(qtbot, dialog)
    assert dialog.drawing.isVisible() and len(dialog.chart.items) == 1


def test_window_prefers_a_matrix_over_records(qtbot, space):  # noqa: F811
    b = Variable("量測", np.ones((5, 2)), "V", T)
    space.add_variables((b, R))
    for chosen in ({"量測", "R"}, set()):
        space.select(chosen)
        seen = []

        def act(dialog, seen=seen):
            seen.append((dialog.source.currentText(), dialog.b.currentText()))
            dialog.reject()

        during(qtbot, space.linear_action, act)
        assert seen == [("R", "量測")]


def test_window_explains_a_missing_matrix(space):  # noqa: F811
    space.add_variables((U,))
    assert not space.solve_linear()
    assert "線性代數使用矩陣，可以按「輸入數值」直接輸入" in space.shown[0]


def test_a_single_position_is_centred(qtbot):
    view = ChartView()
    qtbot.addWidget(view)
    view.show()
    for at in (0.0, -5000.0, 1e9):
        x = np.array([at, at])
        view.show_chart(Chart((Trace("a", x, np.array([-1.0, 1]), marks=True),), str(at), "y"))
        low, high = view.plot.getPlotItem().getViewBox().viewRange()[0]
        assert low < at < high and (low + high) / 2 == pytest.approx(at)
        assert high - low == pytest.approx(1.04 * max(1, abs(at) / 5))  # 和先前的範圍無關


# --- 輸入數值 ---


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3 -2\n-2 5", [[3, -2], [-2, 5]]),
        ("1\t2.5\r\n3\t4\r\n", [[1, 2.5], [3, 4]]),  # 由試算表貼上
        ("1, 2\n\n3, 4\n", [[1, 2], [3, 4]]),
        ("１，２\n３，−４", [[1, 2], [3, -4]]),  # 全形與數學的負號
        ("1 2 3", [1, 2, 3]),
        ("1\n2\n3", [1, 2, 3]),
        ("1e-3", 1e-3),
        ("0.1 nan inf", [0.1, np.nan, np.inf]),
        ("1+2j 3", [1 + 2j, 3]),
    ],
)
def test_text_becomes_values(text, expected):
    values = parse_values(text)
    assert values.shape == np.shape(expected)
    assert np.array_equal(values, expected, equal_nan=True)
    assert np.iscomplexobj(values) == np.iscomplexobj(expected)


def test_single_rows_and_columns_as_matrices():
    assert parse_values("1 2 3", matrix=True).shape == (1, 3)
    assert parse_values("1\n2", matrix=True).shape == (2, 1)
    assert parse_values("1", matrix=True).shape == (1, 1)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "還沒有輸入數值"),
        (" \n\n", "還沒有輸入數值"),
        ("\n1 2\n\n3", "第 4 行有 1 個數字，但第 2 行有 2 個"),
        ("1 2\n3 4V", "第 2 行第 2 個「4V」不是數字"),
        ("1\t\t3", "第 1 行第 2 個是空白"),
        ("1,2,", "第 1 行第 3 個是空白"),
        ("1,000 2,000", "第 1 行第 2 個「000 2」不是數字"),  # 不可把千分位當成兩個數字
        ("1 1e999", "超出浮點數的範圍"),
        ("x" * 100, "x" * 30 + "…"),
    ],
)
def test_wrong_text_is_located(text, message):
    with pytest.raises(EntryError) as caught:
        parse_values(text)
    assert message in str(caught.value)


def test_entry_dialog_previews_and_checks(qtbot):
    dialog = EntryDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    assert not dialog.add_button.isEnabled() and dialog.message.text() == ""
    QApplication.clipboard().setText("20\t30\n")
    dialog.values.paste()
    assert dialog.message.text() == "內容：數值，長度 2 的向量"
    check(qtbot, dialog.matrix)
    assert dialog.message.text() == "內容：數值，1×2 的矩陣"
    assert not dialog.temperature.isVisible()
    qtbot.keyClicks(dialog.unit, "degC")
    assert dialog.temperature.isVisible() and "溫度或溫差" in dialog.message.text()
    assert not dialog.add_button.isEnabled()
    choose(qtbot, dialog.temperature, "溫度")
    qtbot.waitUntil(dialog.add_button.isEnabled)
    dialog.name.setText("1A")
    assert "不能當成變數名稱" in dialog.message.text() and not dialog.add_button.isEnabled()
    dialog.name.setText("室溫")
    dialog.note.setText("手動輸入")
    click(qtbot, dialog.add_button)
    (variable,) = dialog.variables
    assert np.array_equal(variable.values, [[20, 30]])
    assert (variable.name, variable.unit, variable.note) == ("室溫", "degC", "手動輸入")
    assert variable.temperature is Temperature.ABSOLUTE


def test_entry_suggests_a_free_name(qtbot, space):  # noqa: F811
    space.add_variables((Variable("A", 1.0),))
    seen = []

    def act(dialog):
        seen.append(dialog.name.text())
        dialog.reject()

    dialog_action(qtbot, space.enter_action, act)
    assert seen == ["A_2"] and len(space.workspace) == 1
