"""曲線擬合的對話框：以滑鼠與鍵盤操作後和精確解及直接擬合比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, same, settled, space  # noqa: F401

from labcontrol.analysis.expression_fitting import Start, fit_expression
from labcontrol.analysis.fitting import FitError, fit_polynomial
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.fit_tool import FitSettings, Kind, Pick, analyse, names_in, program
from labcontrol.apps.workbench import Chart, SettingsError, Trace, fittable
from labcontrol.core.expression import ExpressionError
from labcontrol.core.units import Temperature
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.fit_dialog import _KIND, _LOW, _ROLE, _UNIT, _VALUE, FitDialog

Key = Qt.Key
T = np.linspace(0, 0.2, 100)
NOISE = np.random.default_rng(2).normal(0, 0.03, 100)
DECAY = Variable("電壓", 5 * np.exp(-T / 0.047) + NOISE, "V", T)
AXES = Variable("三軸", np.stack([DECAY.values, 3 * T + 1 + NOISE], axis=1), "V", T)
SENSOR = Variable("讀值", [0.51, 0.99, 1.52, 2.01, 2.48, 3.02], "V")
WARM = Variable("溫度", [0, 10, 20, 30, 40, 50], "degC", temperature=Temperature.ABSOLUTE)
EXPONENTIAL = FitSettings(
    Kind.EXPRESSION,
    expression="U0 * exp(-t / tau)",
    variables=(("t", None),),
    starts=(("U0", Start(1.0, "V")), ("tau", Start(0.1, "s", low=0.0))),
)


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None):
        dialog = FitDialog(variables, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def write(qtbot, dialog, line, text):
    click(qtbot, line)
    line.selectAll()
    qtbot.keyClick(line, Key.Key_Delete)
    qtbot.keyClicks(line, text)
    qtbot.keyClick(line, Key.Key_Return)
    settled(qtbot, dialog)
    assert dialog.isVisible()  # Enter 只套用設定


def cell(qtbot, dialog, name, column, text):
    """以滑鼠點選表格的一格並填入。"""
    terms = dialog.terms
    item = terms.item(terms.names().index(name), column)
    qtbot.mouseClick(
        terms.viewport(), Qt.MouseButton.LeftButton, pos=terms.visualItemRect(item).center()
    )
    editor = QApplication.focusWidget()
    assert terms.isAncestorOf(editor)
    editor.selectAll()
    qtbot.keyClick(editor, Key.Key_Delete)
    qtbot.keyClicks(editor, text)
    qtbot.keyClick(editor, Key.Key_Return)
    qtbot.waitUntil(lambda: item.text() == text)  # Qt 在下一次處理事件時才套用
    settled(qtbot, dialog)
    assert dialog.isVisible()


def role(dialog, name):
    return dialog.terms.cellWidget(dialog.terms.names().index(name), _ROLE)


def table(dialog):
    return {row[0]: row[1:] for row in rows(dialog)}


def exponential(qtbot, dialog):
    choose(qtbot, dialog.kind, Kind.EXPRESSION.value)
    write(qtbot, dialog, dialog.expression, EXPONENTIAL.expression)


def during(qtbot, space, act):  # noqa: F811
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
    space.fit_action.trigger()
    if failures:
        raise failures[0]


# --- 完整的流程 ---


def test_calibration_with_the_mouse_agrees_with_the_normal_equations(qtbot, space):  # noqa: F811
    space.add_variables((SENSOR, WARM))
    space.select({"溫度"})

    def act(dialog):
        assert dialog.source.currentText() == "溫度" and dialog.x.currentText() == "讀值"
        x, y = SENSOR.values, WARM.values
        n, dx = len(x), x - x.mean()
        slope = dx @ y / (dx @ dx)
        offset = y.mean() - slope * x.mean()
        residual = y - offset - slope * x
        deviation = np.sqrt(residual @ residual / (n - 2))
        shown = table(dialog)
        half = 2.7764451052 * deviation / np.sqrt(dx @ dx)  # 自由度 4 的 t 分布，雙側 95%（查表）
        numbers = [float(shown["c1"][i]) for i in (0, 2, 3, 4)]
        assert numbers == pytest.approx(
            [slope, deviation / np.sqrt(dx @ dx), slope - half, slope + half], rel=1e-5
        )
        assert float(shown["c0"][0]) == pytest.approx(offset, rel=1e-5)
        assert float(shown["殘差的標準差"][0]) == pytest.approx(deviation, rel=1e-5)
        dy = y - y.mean()
        r2 = 1 - residual @ residual / (dy @ dy)
        assert float(shown["R²"][0]) == pytest.approx(r2, rel=1e-6)
        assert shown["資料筆數"][0] == "6" and shown["自由度"][0] == "4"
        assert dialog.table.horizontalHeaderItem(4).text() == "95% 下限"
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    assert [v.name for v in space.selected()] == ["溫度_擬合", "溫度_殘差", "溫度_c0", "溫度_c1"]
    direct = fit_polynomial(SENSOR, WARM, 1)
    kept = space.workspace
    assert np.array_equal(kept["溫度_擬合"].values, direct.fitted.values)
    assert kept["溫度_擬合"].temperature is Temperature.ABSOLUTE
    assert kept["溫度_殘差"].temperature is Temperature.DIFFERENCE
    assert kept["溫度_c1"].values == direct["c1"].value.values
    assert (
        "1 次多項式，x 是「讀值」" in kept["溫度_c1"].note
        and "95% 區間 19.4" in kept["溫度_c1"].note
    )
    space.undo_action.trigger()
    assert "溫度_c1" not in space.workspace and space.shown == []


def test_time_constant_with_the_mouse_and_the_console(qtbot, space):  # noqa: F811
    space.add_variables((SENSOR, DECAY))
    space.select({"電壓"})

    def act(dialog):
        exponential(qtbot, dialog)
        assert dialog.terms.names() == ("U0", "t", "tau")
        assert [box.currentText() for box in dialog.terms.roles()] == ["係數", "時間", "係數"]
        assert "沒有檢查算式的單位" in dialog.message.text()
        cell(qtbot, dialog, "U0", _UNIT, "V")
        cell(qtbot, dialog, "tau", _VALUE, "0.1")
        cell(qtbot, dialog, "tau", _UNIT, "s")
        cell(qtbot, dialog, "tau", _LOW, "0")
        assert not dialog.message.isVisible()
        write(qtbot, dialog, dialog.confidence, "99")
        assert dialog.table.horizontalHeaderItem(5).text() == "99% 上限"
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    kept = {v.name: v for v in space.selected()}
    direct = fit_expression(
        DECAY, EXPONENTIAL.expression, {"t": None}, dict(EXPONENTIAL.starts), confidence=0.99
    )
    assert kept["電壓_tau"].values == direct["tau"].value.values
    assert kept["電壓_tau"].values == pytest.approx(0.047, rel=0.02)
    assert kept["電壓_tau"].unit == "s"

    console = space.console
    space.console_action.setChecked(True)
    space.select({"電壓"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    qtbot.waitUntil(lambda: console.names.count() > 4, timeout=30_000)
    for i in range(console.names.count()):
        item = console.names.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) in kept)
    assert len(console.names.selectedItems()) == 4
    with qtbot.waitSignal(console.fetched, timeout=30_000) as received:
        console.fetched.disconnect(space.add_variables)  # 名稱重複時會詢問
        assert console.fetch()
    for variable in received.args[0]:
        assert variable.unit == kept[variable.name].unit
        assert np.array_equal(variable.values, kept[variable.name].values)


# --- 程式和計算相同 ---


def cases():
    other = Variable("x軸", np.stack([T**2, np.cos(40 * T)], axis=1), "m", T)
    yield DECAY, FitSettings(degree=3)
    yield AXES, FitSettings(element=(1,), degree=2, confidence=0.9)
    yield AXES, FitSettings(element=(1,), x=Pick(AXES, (0,)))
    yield WARM, FitSettings(x=Pick(SENSOR))
    yield DECAY, EXPONENTIAL
    yield WARM, FitSettings(x=Pick(replace(SENSOR, name="fit")))
    yield (
        AXES,
        FitSettings(
            Kind.EXPRESSION,
            (1,),
            0.99,
            expression=" a*x + b*w + c ",
            variables=(("x", Pick(other, (0,))), ("w", Pick(other, (1,)))),
            starts=(("a", Start(1.0)), ("b", Start(0.0, high=5.0)), ("c", Start(1.0, "V"))),
        ),
    )
    yield (
        WARM,
        FitSettings(
            Kind.EXPRESSION,
            expression="T0 + k * x",
            variables=(("x", Pick(SENSOR)),),
            starts=(
                ("T0", Start(1.0, "degC", temperature=Temperature.ABSOLUTE)),
                ("k", Start(1.0)),
            ),
        ),
    )
    for name in ("fit", "Start", "fit_expression", "name", "c", "replace"):
        yield replace(DECAY, name=name), EXPONENTIAL
    yield replace(DECAY, name="fit_polynomial"), FitSettings()
    yield replace(AXES, name="part"), FitSettings(element=(1,), x=Pick(other, (0,)))


@pytest.mark.parametrize("source, chosen", [*cases()])
def test_program_gives_the_same_variables(source, chosen, capsys):
    expected = analyse(source, chosen).variables
    picks = [chosen.x, *(p for _, p in chosen.variables)]
    given = {source.name: source} | {p.variable.name: p.variable for p in picks if p is not None}
    code = program(source, chosen)
    assert all(name in code.splitlines()[0] for name in given)
    names = dict(given)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        assert all(names[name] is variable for name, variable in given.items())
        for variable in expected:
            same_values(names[variable.name], variable)
    assert str(float(expected[-1].values))[:6] in capsys.readouterr().out


def same_values(a, b):
    assert (a.unit, a.temperature) == (b.unit, b.temperature)
    assert np.array_equal(a.values, b.values)
    assert (a.time is None) == (b.time is None)
    assert a.time is None or np.array_equal(a.time, b.time)


# --- 圖 ---


def test_charts_show_the_curve_its_intervals_and_the_residual():
    shuffled = np.array([3, 0, 5, 1, 4, 2])  # 資料不一定依 x 排列
    x, y = (
        replace(SENSOR, values=SENSOR.values[shuffled]),
        replace(WARM, values=WARM.values[shuffled]),
    )
    comparison, residual = analyse(y, FitSettings(x=Pick(x))).charts
    data, curve, low, high, new_low, new_high = comparison.traces
    assert np.array_equal(data.x, SENSOR.values) and np.array_equal(data.y, WARM.values)
    assert data.marks and not curve.marks and new_low.layer < data.layer < curve.layer
    assert (low.joined, high.joined, new_low.joined, new_high.joined) == (False, True, False, True)
    direct = fit_polynomial(SENSOR, WARM, 1)
    at = direct.predict(replace(SENSOR, values=curve.x))
    for trace, expected in zip(
        (curve, low, high, new_low, new_high),
        (at.value, at.low, at.high, at.new_low, at.new_high),
        strict=True,
    ):
        assert trace.y == pytest.approx(expected.values, abs=1e-9)
    assert np.all(new_low.y < low.y) and np.all(high.y < new_high.y)
    assert np.isin(SENSOR.values, curve.x).all() and len(curve.x) > 400
    assert residual.traces[0].y == pytest.approx(direct.residual.values, abs=1e-9)
    assert comparison.x_label == "讀值 (V)" and comparison.y_label == "溫度 (degC)"


def test_fast_curve_is_calculated_at_every_sample():
    """曲線的變化比固定的點數快時，仍通過每一個資料點。"""
    t = np.arange(5000) / 1000
    fast = Variable("波", np.sin(2 * np.pi * 180 * t), None, t)
    chosen = FitSettings(
        Kind.EXPRESSION,
        expression="a * sin(2 * pi * f * t)",
        variables=(("t", None),),
        starts=(("a", Start(0.9)), ("f", Start(180.01))),
    )
    data, curve, *intervals = analyse(fast, chosen).charts[0].traces
    assert not data.marks  # 點數很多時連成線，區間畫在前面才看得到
    assert len(intervals) == 4 and all(data.layer < t.layer < curve.layer for t in intervals)
    assert curve.y[np.isin(curve.x, t)] == pytest.approx(fast.values, abs=1e-9)


def test_curve_avoids_places_that_cannot_be_calculated():
    x = Variable("x", [-2.0, -1.0, 1.0, 2.0])
    y = Variable("y", [-1.0, -2.1, 2.0, 1.1])
    chosen = FitSettings(
        Kind.EXPRESSION,
        expression="k / x",
        variables=(("x", Pick(x)),),
        starts=(("k", Start(1.0)),),
    )
    curve = analyse(y, chosen).charts[0].traces[1]
    assert np.array_equal(curve.x, x.values)  # 固定間隔的點包含 0，不能計算


def test_several_variables_are_drawn_against_time_or_order():
    a, b = Variable("a", [1.0, 2, 3, 4, 5]), Variable("b", [1.0, 0, 2, 0, 1])
    y = Variable("y", 2 * a.values - b.values + [0.1, -0.1, 0, 0.1, -0.1])
    chosen = FitSettings(
        Kind.EXPRESSION,
        expression="m * a + n * b",
        variables=(("a", Pick(a)), ("b", Pick(b))),
        starts=(("m", Start(1.0)), ("n", Start(1.0))),
    )
    outcome = analyse(y, chosen)
    # 最小平方的精確解。
    exact = np.linalg.solve(
        [[a.values @ a.values, a.values @ b.values], [a.values @ b.values, b.values @ b.values]],
        [a.values @ y.values, b.values @ y.values],
    )
    assert [float(r[1]) for r in outcome.rows[:2]] == pytest.approx(exact, rel=1e-5)
    data, fitted = outcome.charts[0].traces
    assert outcome.charts[0].x_label == "第幾筆" and list(data.x) == [1, 2, 3, 4, 5]
    assert fitted.y == pytest.approx(exact[0] * a.values + exact[1] * b.values)
    timed = [replace(v, time=np.arange(5) / 10) for v in (a, b, y)]
    chosen = replace(chosen, variables=(("a", Pick(timed[0])), ("b", Pick(timed[1]))))
    chart = analyse(timed[2], chosen).charts[0]
    assert chart.x_label == "時間 (s)" and chart.traces[0].x[-1] == 0.4


def test_exact_fit_has_no_interval(qtbot, opened):
    two = Variable("y", [1.0, 3.0], None, [0.0, 1.0])
    dialog = opened(two)
    shown = table(dialog)
    assert shown["c1"] == ["2", "", "—", "—", "—"] and shown["自由度"][0] == "0"
    assert len(dialog._outcome.charts[0].traces) == 2
    assert "無法估計誤差" in dialog.message.text()
    dialog.accept()
    assert "沒有信賴區間" in dialog.variables[-1].note


def test_pairs_share_a_color_and_marks_at_the_edge_are_visible(qtbot):
    view = ChartView()
    qtbot.addWidget(view)
    view.resize(600, 400)
    view.show()
    x = np.array([1.0, 2.0, 3.0])
    traces = (
        Trace("點", x, x, marks=True),
        Trace("下", x, x - 1, layer=-1),
        Trace("", x, x + 1, joined=True, layer=-1),
        Trace("線", x, 2 * x),
    )
    view.show_chart(Chart(traces, "x", "y"))
    colors = [i.opts["pen"].color().name() for i in view.items[1:]]
    assert colors[0] == colors[1] != colors[2]
    assert view.legend.count() == 2 * 3
    assert view.items[1].zValue() < view.items[0].zValue()
    low, high = view.plot.getPlotItem().getViewBox().viewRange()[0]
    assert low < 1 and high > 3
    inside = Trace("點", 2 * x[1:2], x[1:2], marks=True)
    view.show_chart(Chart((Trace("線", 2 * x, x), inside), "x", "y"))
    low, high = view.plot.getPlotItem().getViewBox().viewRange()[0]
    assert (low, high) == pytest.approx((2, 6))


# --- 沒有答案與錯誤 ---


def test_bad_start_shows_the_data_and_the_starting_curve(qtbot, opened):
    dialog = opened(DECAY)
    exponential(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    cell(qtbot, dialog, "tau", _VALUE, "-1")
    assert "沒有收斂" in dialog.message.text()
    assert not dialog.add_button.isEnabled() and rows(dialog) == []
    data, curve = dialog._outcome.charts[0].traces
    assert np.array_equal(data.y, DECAY.values)
    assert curve.y == pytest.approx(np.exp(curve.x)) and len(dialog.chart.items) == 2
    dialog.accept()
    assert dialog.variables == ()
    cell(qtbot, dialog, "tau", _VALUE, "0.1")
    assert dialog.add_button.isEnabled() and not dialog._outcome.problem


def test_start_that_cannot_be_drawn_still_explains():
    chosen = replace(EXPONENTIAL, starts=(("U0", Start(1.0)), ("tau", Start(0.0))))
    outcome = analyse(DECAY, chosen)
    assert "以起始值計算時" in outcome.problem
    wrong = replace(EXPONENTIAL, variables=(("t", Pick(SENSOR)),))
    with pytest.raises(FitError, match="100 筆"):
        analyse(DECAY, wrong)
    with pytest.raises(FitError, match="不是時間序列"):
        analyse(SENSOR, EXPONENTIAL)


def test_settings_that_are_not_numbers_are_explained(qtbot, opened):
    dialog = opened(DECAY)
    write(qtbot, dialog, dialog.confidence, "100")
    assert "填入 0 與 100 之間" in dialog.message.text() and not dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.confidence, "")
    choose(qtbot, dialog.kind, Kind.EXPRESSION.value)
    settled(qtbot, dialog)
    assert "算式是空白" in dialog.message.text() and not dialog.terms.isVisible()
    write(qtbot, dialog, dialog.expression, EXPONENTIAL.expression)
    cell(qtbot, dialog, "U0", _VALUE, "abc")
    assert "係數「U0」的起始值「abc」不是數字" in dialog.message.text()
    cell(qtbot, dialog, "U0", _VALUE, "")
    assert "係數「U0」沒有起始值" in dialog.message.text()
    cell(qtbot, dialog, "U0", _VALUE, "1")
    cell(qtbot, dialog, "U0", _UNIT, "nounit")
    assert "nounit" in dialog.message.text() and not dialog.add_button.isEnabled()
    cell(qtbot, dialog, "U0", _UNIT, "")
    write(qtbot, dialog, dialog.expression, "U0 * exp(")
    assert not dialog.add_button.isEnabled() and dialog.terms.names() == ("U0", "t", "tau")
    # 多項式不使用填錯的算式。
    choose(qtbot, dialog.kind, Kind.POLYNOMIAL.value)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()


def test_coefficient_named_like_a_result_is_refused():
    with pytest.raises(SettingsError, match="殘差"):
        analyse(
            DECAY,
            replace(EXPONENTIAL, expression="殘差 * t", starts=(("殘差", Start(1.0)),)),
        )


# --- 欄位 ---


def test_only_related_fields_are_shown(qtbot, opened):
    dialog = opened(DECAY, SENSOR)
    fields = ("degree", "x", "expression", "terms")

    def shown():
        return {name for name in fields if getattr(dialog, name).isVisible()}

    assert shown() == {"degree", "x"}
    exponential(qtbot, dialog)
    assert shown() == {"expression", "terms"}
    write(qtbot, dialog, dialog.expression, "")
    assert shown() == {"expression", "terms"}  # 還有錯誤時保留填過的內容


def test_names_become_data_or_coefficients(qtbot, opened):
    other = Variable("w", np.cos(T), "m", T)
    dialog = opened(DECAY, SENSOR, other)
    choose(qtbot, dialog.kind, Kind.EXPRESSION.value)
    write(qtbot, dialog, dialog.expression, "k * w + b")
    assert [box.currentText() for box in dialog.terms.roles()] == ["係數", "w", "係數"]
    assert dialog.terms.item(1, _UNIT).text() == "m"
    assert not dialog.terms.item(1, _VALUE).flags() & Qt.ItemFlag.ItemIsEditable
    cell(qtbot, dialog, "k", _VALUE, "7")
    write(qtbot, dialog, dialog.expression, "b * w")
    write(qtbot, dialog, dialog.expression, "b * w + k")
    assert dialog.terms.names() == ("b", "w", "k")
    assert dialog.terms.item(2, _VALUE).text() == "7"  # 名稱再出現時恢復填過的內容
    choose(qtbot, role(dialog, "w"), "時間")
    settled(qtbot, dialog)
    assert dialog.settings().variables == (("w", None),)
    assert dialog.terms.item(1, _UNIT).text() == "s"
    choose(qtbot, role(dialog, "w"), "係數")
    settled(qtbot, dialog)
    assert [name for name, _ in dialog.settings().starts] == ["b", "w", "k"]
    assert dialog.terms.item(1, _VALUE).text() == "1"


def test_changing_y_chooses_data_that_fits(qtbot, opened):
    dialog = opened(DECAY, SENSOR, WARM)
    assert dialog.x.currentText() == "時間"
    choose(qtbot, dialog.source, "讀值")
    settled(qtbot, dialog)
    assert dialog.x.currentText() == "溫度" and dialog.add_button.isEnabled()
    choose(qtbot, dialog.source, "溫度")
    settled(qtbot, dialog)
    assert dialog.x.currentText() == "讀值" and dialog.add_button.isEnabled()
    choose(qtbot, dialog.kind, Kind.EXPRESSION.value)
    write(qtbot, dialog, dialog.expression, "a * x + b")
    assert role(dialog, "x").currentText() == "讀值"
    choose(qtbot, dialog.source, "電壓")
    settled(qtbot, dialog)
    assert role(dialog, "x").currentText() == "時間" and dialog.x.currentText() == "時間"
    assert dialog.terms.item(1, _UNIT).text() == "s"


def test_temperature_unit_needs_its_kind(qtbot, opened):
    dialog = opened(SENSOR, WARM, chosen=WARM)
    choose(qtbot, dialog.kind, Kind.EXPRESSION.value)
    write(qtbot, dialog, dialog.expression, "k * x + b")
    assert dialog.terms.isColumnHidden(_KIND)
    cell(qtbot, dialog, "b", _UNIT, "degC")
    assert "可能是溫度或溫差" in dialog.message.text() and not dialog.terms.isColumnHidden(_KIND)
    kinds = [dialog.terms.cellWidget(row, _KIND) for row in range(3)]
    assert [box.isEnabled() for box in kinds] == [False, False, True]
    choose(qtbot, kinds[2], "溫度")
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    assert dialog._outcome.variables[-1].temperature is Temperature.ABSOLUTE
    total = sum(dialog.terms.columnWidth(i) for i in range(dialog.terms.columnCount()))
    assert total <= dialog.terms.viewport().width()  # 不必捲動就看得到
    cell(qtbot, dialog, "b", _UNIT, "")
    assert dialog.terms.isColumnHidden(_KIND) and dialog.add_button.isEnabled()


def test_elements_of_y_and_x(qtbot, opened):
    big = Variable("大", np.zeros((100, 11, 10)), None, T)
    dialog = opened(AXES, big)
    listed = [dialog.x.itemText(i) for i in range(dialog.x.count())]
    assert listed == ["時間", "三軸_1", "三軸_2"]  # 元素太多的矩陣不列出
    choose(qtbot, dialog.element, "2")
    choose(qtbot, dialog.x, "三軸_1")
    settled(qtbot, dialog)
    x, y = (Variable(n, AXES.values[:, i], "V", T) for i, n in enumerate("xy"))
    expected = fit_polynomial(x, y, 1)
    assert np.array_equal(dialog._outcome.variables[0].values, expected.fitted.values)
    assert dialog._outcome.variables[0].name == "三軸_2_擬合"


def test_names_keep_their_order():
    assert names_in("U0 * exp(-ｔ / tau) + U0 + 1e3 + pi") == ("U0", "t", "tau")
    assert names_in("e + 2e5 * 質量") == ("e", "質量")
    with pytest.raises(ExpressionError):
        names_in("a +")


def test_unusable_variables_are_not_offered(qtbot, space):  # noqa: F811
    assert fittable(SENSOR) and fittable(AXES)
    for values in (1.0, np.zeros((3, 2)), np.zeros(0), np.array([True]), np.array([1j])):
        assert not fittable(Variable("v", values))
    space.add_variables((Variable("v", 1.0),))
    assert not space.fit_curve()
    assert "有時間或一維的實數資料" in str(space.shown)
