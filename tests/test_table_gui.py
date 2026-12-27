"""查表換算的對話框，以及曲線擬合的換算讀值：和手算比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication
from test_fit_gui import FitDialog, cell, same_values, write
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401

from labcontrol.analysis.expression_fitting import Start
from labcontrol.analysis.fitting import FitError, fit_polynomial
from labcontrol.analysis.interpolation import InterpolationError, Method
from labcontrol.analysis.workspace import Variable
from labcontrol.apps import fit_tool
from labcontrol.apps.fit_tool import FitSettings
from labcontrol.apps.table_tool import TableSettings, analyse, program
from labcontrol.apps.workbench import Pick, SettingsError
from labcontrol.core.units import Temperature, UnitError
from labcontrol.gui.table_dialog import TableDialog

Key = Qt.Key
# 示範用的數值，不是實測資料。
VOLT = Variable("校正電壓", [1.0, 2, 3, 4, 5], "V")
FLOW = Variable("流量", [0.0, 12, 20, 26, 30], "L/min")
READ = Variable("讀值", [3250.0, 1500], "mV")
WARM = Variable("溫度", [0.0, 11, 19, 31, 40], "degC", temperature=Temperature.ABSOLUTE)
T = np.arange(50) / 10
LOG = Variable("紀錄", np.stack([1 + T / 2, 5 - T / 2], axis=1), "V", T)
TABLE = TableSettings(Pick(VOLT), Pick(FLOW))


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None, kind=TableDialog):
        dialog = kind(variables, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def during(qtbot, action, act):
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
    action.trigger()
    if failures:
        raise failures[0]


def run_in_console(qtbot, space, sources, kept):  # noqa: F811
    """在實際的主控台執行剪貼簿中的程式，和 ``kept`` 比對。"""
    console = space.console
    space.console_action.setChecked(True)
    space.select(sources)
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)

    def listed():
        names = [console.names.item(i) for i in range(console.names.count())]
        return [i for i in names if i.data(Qt.ItemDataRole.UserRole) in kept]

    qtbot.waitUntil(lambda: len(listed()) == len(kept), timeout=30_000)
    for item in listed():
        item.setSelected(True)
    with qtbot.waitSignal(console.fetched, timeout=30_000) as received:
        console.fetched.disconnect(space.add_variables)  # 名稱重複時會詢問
        assert console.fetch()
    assert len(received.args[0]) == len(kept)
    for variable in received.args[0]:
        same_values(variable, kept[variable.name])


# --- 查表 ---


def test_readings_are_converted_with_the_mouse_and_the_console(qtbot, space):  # noqa: F811
    space.add_variables((WARM, FLOW, VOLT, READ))
    space.select({"讀值"})

    def act(dialog):
        assert dialog.source.currentText() == "讀值"
        assert dialog.x.currentText() == "校正電壓"  # 唯一能和 mV 換算的變數
        choose(qtbot, dialog.y, "流量")
        settled(qtbot, dialog)
        # 3.25 V 在 20 與 26 之間的 1/4；1.5 V 在 0 與 12 的中間。
        assert rows(dialog) == [["1", "3250", "21.5"], ["2", "1500", "6"]]
        titles = [dialog.table.horizontalHeaderItem(i).text() for i in range(3)]
        assert titles == ["第幾筆", "讀值 (mV)", "讀值_換算 (L/min)"]
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.table_action, act)
    (done,) = space.selected()
    assert done.name == "讀值_換算" and done.unit == "L/min"
    assert done.values == pytest.approx([21.5, 6], rel=1e-12)
    assert done.note == "由「讀值」以校正表「校正電壓」與「流量」換算，線性"
    run_in_console(qtbot, space, {"讀值", "校正電壓", "流量"}, {done.name: done})
    space.undo_action.trigger()
    assert "讀值_換算" not in space.workspace and space.shown == []


def test_readings_outside_the_table(qtbot, opened):
    dialog = opened(VOLT, FLOW, replace(READ, values=[1500.0, 5500, 900]), chosen=None)
    choose(qtbot, dialog.source, "讀值")
    settled(qtbot, dialog)
    text = dialog.message.text()
    assert "有 2 個值超出「校正電壓」的範圍 1 到 5" in text and "填入 NaN" in text
    assert not dialog.add_button.isEnabled() and rows(dialog) == []
    box = dialog.outside
    qtbot.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))
    settled(qtbot, dialog)
    assert [row[2] for row in rows(dialog)] == ["6", "—", "—"]
    assert "已填入 NaN" in dialog.message.text() and dialog.add_button.isEnabled()
    marks = dialog._outcome.charts[0].traces[2]
    assert list(marks.x) == [1.5] and list(marks.y) == [6]


def test_method_changes_the_result(qtbot, opened):
    dialog = opened(READ, VOLT, FLOW)
    choose(qtbot, dialog.method, Method.PREVIOUS.value)
    settled(qtbot, dialog)
    assert [row[2] for row in rows(dialog)] == ["20", "0"]


@pytest.mark.parametrize(
    "source, chosen",
    [
        (READ, TABLE),
        (READ, replace(TABLE, method=Method.MONOTONE)),
        (READ, replace(TABLE, y=Pick(WARM), method=Method.SPLINE)),
        (replace(READ, values=[0.0, 2000]), replace(TABLE, outside_as_nan=True)),
        (LOG, replace(TABLE, element=(1,))),
        (READ, TableSettings(Pick(LOG, (0,)), Pick(LOG, (1,)))),
        (replace(READ, name="interpolate"), TABLE),
        (
            READ,
            TableSettings(Pick(replace(VOLT, name="result")), Pick(replace(FLOW, name="Method"))),
        ),
        (replace(LOG, name="part"), replace(TABLE, element=(0,))),
    ],
)
def test_program_gives_the_same_variable(source, chosen, capsys):
    outcome = analyse(source, chosen)
    given = {v.name: v for v in (source, chosen.x.variable, chosen.y.variable)}
    code = program(source, chosen)
    assert all(name in code.splitlines()[0] for name in given)
    names = dict(given)
    (expected,) = outcome.variables
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        assert all(names[name] is variable for name, variable in given.items())
        nan = np.isnan(expected.values)
        assert np.array_equal(np.isnan(names[expected.name].values), nan)
        found = names[expected.name]
        same_values(*(replace(v, values=np.where(nan, 0, v.values)) for v in (found, expected)))
    assert all(note in capsys.readouterr().out for note in outcome.notes)


def test_charts_show_the_table_and_the_readings():
    order = [3, 0, 4, 1, 2]  # 校正表不一定依大小排列
    x, y = (replace(v, values=v.values[order]) for v in (VOLT, FLOW))
    table, result = analyse(READ, TableSettings(Pick(x), Pick(y))).charts
    points, curve, marks = table.traces
    assert np.array_equal(points.x, VOLT.values) and np.array_equal(points.y, FLOW.values)
    assert (table.x_label, table.y_label) == ("校正電壓 (V)", "流量 (L/min)")
    assert curve.y == pytest.approx(np.interp(curve.x, VOLT.values, FLOW.values))
    assert np.isin(VOLT.values, curve.x).all() and len(curve.x) > 400
    assert list(marks.x) == [1.5, 3.25] and marks.y == pytest.approx([6, 21.5])  # 單位是 V
    assert points.marks and marks.marks and not curve.marks
    assert curve.layer < marks.layer < points.layer  # 讀值很多時仍看得到校正點
    assert result.x_label == "第幾筆" and list(result.traces[0].x) == [1, 2]
    assert result.traces[0].marks

    table, result = analyse(LOG, replace(TABLE, element=(0,))).charts
    assert result.x_label == "時間 (s)" and not result.traces[0].marks
    assert np.array_equal(result.traces[0].x, T)


def test_missing_points_in_the_table_are_skipped():
    y = replace(FLOW, values=[0.0, 12, np.nan, 26, np.nan])
    outcome = analyse(READ, TableSettings(Pick(VOLT), Pick(y)))
    assert outcome.variables[0].values == pytest.approx([12 + 14 * 0.625, 6])
    curve = outcome.charts[0].traces[1]
    assert np.isnan(curve.y[curve.x > 4]).all() and np.isfinite(curve.y[curve.x <= 4]).all()
    assert any("已略過" in note for note in outcome.notes)


def test_long_records_list_only_the_first_rows():
    t = np.arange(5000) / 1000
    outcome = analyse(Variable("長", 1 + t / 2, "V", t), TABLE)
    assert len(outcome.rows) == 200 and len(outcome.variables[0].values) == 5000
    assert any("前 200 筆" in note and "5000" in note for note in outcome.notes)
    assert len(outcome.charts[0].traces) == 2  # 讀值太多時不畫，否則蓋住曲線


def test_suitable_table_is_chosen(qtbot, opened):
    dialog = opened(WARM, READ, VOLT, FLOW, LOG, chosen=READ)
    assert (dialog.x.currentText(), dialog.y.currentText()) == ("校正電壓", "溫度")
    choose(qtbot, dialog.x, "紀錄_1")  # 標準值改為同一次記錄的另一欄
    settled(qtbot, dialog)
    assert dialog.y.currentText() == "紀錄_2" and dialog.add_button.isEnabled()
    choose(qtbot, dialog.source, "紀錄")  # 讀值不可當成自己的校正表
    settled(qtbot, dialog)
    assert (dialog.x.currentText(), dialog.y.currentText()) == ("校正電壓", "溫度")
    assert dialog.element.isVisible()
    choose(qtbot, dialog.element, "2")
    settled(qtbot, dialog)
    assert dialog._outcome.variables[0].name == "紀錄_2_換算"
    choose(qtbot, dialog.y, "流量")
    choose(qtbot, dialog.element, "1")
    settled(qtbot, dialog)
    assert dialog.y.currentText() == "流量"  # 仍適合時保留


def test_readings_are_not_part_of_their_own_table(qtbot, opened):
    same_size = Variable("新讀值", [1.5, 2.5, 3.5, 4.5, 4.9], "V")
    dialog = opened(same_size, VOLT, FLOW)
    assert (dialog.x.currentText(), dialog.y.currentText()) == ("校正電壓", "流量")


def test_columns_of_a_table_are_recorded_together(qtbot, opened):
    volt = Variable("電壓", 1 + T, "V", T)
    later = Variable("較晚", T, "L/min", T + 1)
    untimed = Variable("沒有時間", T, "L/min")
    flow = Variable("同時", T, "L/min", T)
    dialog = opened(READ, later, untimed, volt, flow)
    assert (dialog.x.currentText(), dialog.y.currentText()) == ("電壓", "同時")
    assert dialog.add_button.isEnabled()


def test_curve_passes_through_close_points():
    x, y = Variable("x", [1.0, 1.001, 1.002, 5], "V"), Variable("y", [0.0, 9, 0, 1])
    curve = analyse(READ, TableSettings(Pick(x), Pick(y))).charts[0].traces[1]
    assert curve.y.max() == 9  # 固定間隔的點會漏掉


def test_unsuitable_tables_are_explained(qtbot, opened, space):  # noqa: F811
    alone = opened(READ)
    assert "兩欄都是「讀值」" in alone.message.text() and not alone.add_button.isEnabled()
    many = Variable("矩陣", np.zeros((50, 101)), "V", T)
    assert "沒有選擇校正表" in opened(many).message.text()
    with pytest.raises(UnitError, match="不能換算"):
        analyse(READ, TableSettings(Pick(WARM), Pick(FLOW)))
    with pytest.raises(InterpolationError, match="50 筆"):
        analyse(READ, TableSettings(Pick(replace(LOG, name="a"), (0,)), Pick(FLOW)))
    space.add_variables((Variable("v", 1.0),))
    assert not space.convert_readings()
    assert "查表換算使用有時間或一維的實數資料" in space.shown[0]


# --- 以擬合的結果換算 ---


def test_fitted_calibration_converts_readings_with_intervals(qtbot, space):  # noqa: F811
    space.add_variables((VOLT, WARM, READ))
    space.select({"溫度"})

    def act(dialog):
        choose(qtbot, dialog.x, "校正電壓")
        choose(qtbot, dialog.reading, "讀值")
        settled(qtbot, dialog)
        shown = {row[0]: row[1:] for row in rows(dialog)}
        x, y = VOLT.values, WARM.values
        n, dx = len(x), x - x.mean()
        slope = dx @ y / (dx @ dx)
        value = y.mean() + slope * (3.25 - x.mean())
        residual = y - y.mean() - slope * dx
        deviation = np.sqrt(residual @ residual / (n - 2))
        spread = 1 / n + (3.25 - x.mean()) ** 2 / (dx @ dx)
        half = 3.1824463053 * deviation * np.sqrt(1 + spread)  # 自由度 3 的 t 分布（查表）
        line = shown["讀值 3250 (mV)"]
        assert line[1] == "degC" and line[2] == ""
        numbers = [float(line[i]) for i in (0, 3, 4)]
        assert numbers == pytest.approx([value, value - half, value + half], rel=1e-5)
        dialog.charts.setCurrentIndex(2)
        assert dialog.charts.tabText(2) == "換算的結果" and len(dialog.chart.items) == 5
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.fit_action, act)
    kept = {v.name: v for v in space.selected()}
    direct = fit_polynomial(VOLT, WARM, 1).predict(READ)
    names = ("換算", "曲線下限", "曲線上限", "單一讀值下限", "單一讀值上限")
    fields = (direct.value, direct.low, direct.high, direct.new_low, direct.new_high)
    for name, expected in zip(names, fields, strict=True):
        same_values(kept[f"讀值_{name}"], expected)
    assert kept["讀值_換算"].temperature is Temperature.ABSOLUTE
    note = "由「讀值」換算，由「溫度」擬合，1 次多項式，x 是「校正電壓」"
    assert kept["讀值_換算"].note == note
    assert kept["讀值_單一讀值上限"].note == note + "，95% 區間"
    assert len(kept) == 4 + 5
    run_in_console(qtbot, space, {"讀值", "校正電壓", "溫度"}, kept)


CURVE = FitSettings(
    fit_tool.Kind.EXPRESSION,
    expression="a * v ** 2 + b",
    variables=(("v", Pick(VOLT)),),
    starts=(("a", Start(1.0)), ("b", Start(1.0))),
    reading=Pick(READ),
)


@pytest.mark.parametrize(
    "source, chosen",
    [
        (FLOW, CURVE),
        (FLOW, FitSettings(degree=2, x=Pick(VOLT), reading=Pick(LOG, (1,)), confidence=0.9)),
        (FLOW, FitSettings(degree=4, x=Pick(VOLT), reading=Pick(READ))),  # 沒有區間
        (LOG, FitSettings(element=(1,), x=Pick(LOG, (0,)), reading=Pick(LOG, (0,)))),
        (
            FLOW,
            FitSettings(x=Pick(VOLT), reading=Pick(replace(READ, name="converted"))),
        ),
    ],
)
def test_program_converts_the_same_way(source, chosen):
    expected = fit_tool.analyse(source, chosen).variables
    used = [chosen.x, chosen.reading, *(p for _, p in chosen.variables)]
    given = {source.name: source} | {p.variable.name: p.variable for p in used if p}
    code = fit_tool.program(source, chosen)
    assert all(name in code.splitlines()[0] for name in given)
    names = dict(given)
    for _ in range(2):
        exec(code, names)
        assert all(names[name] is variable for name, variable in given.items())
        for variable in expected:
            same_values(names[variable.name], variable)


def test_conversion_without_an_error_estimate():
    outcome = fit_tool.analyse(FLOW, FitSettings(degree=4, x=Pick(VOLT), reading=Pick(READ)))
    assert [v.name for v in outcome.variables][-2:] == ["流量_c4", "讀值_換算"]
    assert outcome.rows[1][4:] == ("—", "—") and len(outcome.charts[2].traces) == 1


def test_conversion_chart_and_notes():
    high = Variable("高", np.linspace(1, 6, 50), "V", T)
    outcome = fit_tool.analyse(FLOW, FitSettings(x=Pick(VOLT), reading=Pick(high)))
    chart = outcome.charts[2]
    value, low, top, new_low, new_top = chart.traces
    assert chart.x_label == "時間 (s)" and chart.y_label == "流量 (L/min)"
    assert np.array_equal(value.x, T) and not value.marks
    assert (top.joined, new_top.joined, low.joined, new_low.joined) == (True, True, False, False)
    assert np.all(new_low.y < low.y) and np.all(low.y < value.y) and np.all(value.y < top.y)
    assert np.all(top.y < new_top.y)
    assert any("外插" in note for note in outcome.notes)
    assert any("前 20 筆" in note and "50" in note for note in outcome.notes)
    assert sum(row[0].startswith("讀值 ") for row in outcome.rows) == 20
    points = fit_tool.analyse(FLOW, CURVE).charts[2]
    assert points.x_label == "第幾筆" and all(t.marks for t in points.traces)


def test_conversion_that_is_not_possible_is_explained(qtbot, opened):
    both = replace(
        CURVE, expression="a * v + b * w", variables=(("v", Pick(VOLT)), ("w", Pick(WARM)))
    )
    with pytest.raises(SettingsError, match="2 個變數，不能只由一個讀值換算"):
        fit_tool.analyse(FLOW, both)
    clash = replace(
        CURVE,
        expression="a * v ** 2 + 換算",
        starts=(("a", Start(1.0)), ("換算", Start(1.0))),
        reading=Pick(replace(READ, name="流量")),
    )
    with pytest.raises(SettingsError, match="都會命名為「流量_換算」"):
        fit_tool.analyse(FLOW, clash)
    fit_tool.analyse(FLOW, replace(clash, reading=Pick(READ)))
    with pytest.raises(FitError, match="NaN"):
        fit_tool.analyse(FLOW, replace(CURVE, reading=Pick(replace(READ, values=[1.0, np.nan]))))

    dialog = opened(FLOW, VOLT, READ, WARM, chosen=FLOW, kind=FitDialog)
    choose(qtbot, dialog.reading, "溫度")
    settled(qtbot, dialog)
    assert not dialog.add_button.isEnabled() and "V" in dialog.message.text()
    choose(qtbot, dialog.reading, "讀值")
    choose(qtbot, dialog.kind, fit_tool.Kind.EXPRESSION.value)
    write(qtbot, dialog, dialog.expression, "a * x + b")
    cell(qtbot, dialog, "a", 2, "2")
    assert rows(dialog)[0][0] == "讀值 3250 (mV)" and dialog.add_button.isEnabled()
    choose(qtbot, dialog.reading, "不換算")
    settled(qtbot, dialog)
    assert len(dialog._outcome.charts) == 2
