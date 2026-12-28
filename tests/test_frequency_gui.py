"""頻域分析的對話框：以滑鼠操作後和手算比對，顯示的程式在主控台中得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.frequency import frequency_response, margins, nyquist
from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import (
    FrequencySettings,
    FrequencyUnit,
    Role,
    analyse,
    program,
)
from labcontrol.gui.frequency_dialog import FrequencyDialog

# K / (s (s + 1) (s + 2))：相位在 √2 rad/s 是 -180 度，該處的倍率是 K / 6
LOOP = NamedSystem("馬達", transfer_function([4], [1, 3, 2, 0]))
UNSTABLE = NamedSystem("U", transfer_function([10], [1, 1, -2]))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
HERTZ = FrequencyUnit.HERTZ


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None):
        dialog = FrequencyDialog(items, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def table(outcome):
    return {row[0]: row[1:] for row in outcome.rows}


def chart(outcome, title):
    return next(c for c in outcome.charts if c.title == title)


def trace(outcome, title, name):
    return next(t for t in chart(outcome, title).traces if t.name == name)


def leading(text):
    return float(text.split(" ")[0])


# --- 完整的流程 ---


def test_margins_with_the_mouse_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    other = NamedSystem("G", transfer_function([1], [1, 1]))
    space.add_variables((other, Variable("x", [1.0, 2.0]), LOOP))
    space.select({"x", "馬達"})

    def act(dialog):
        assert dialog.source.currentText() == "馬達"  # 由選取的系統開始
        assert [dialog.source.itemText(i) for i in range(dialog.source.count())] == ["G", "馬達"]
        found = {row[0]: row[1:] for row in rows(dialog)}
        assert found["閉迴路"][0] == "穩定"
        assert found["增益裕度"][:2] == ["1.5 倍（3.522 dB）", "1.41421"]
        tabs = dialog.charts
        qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(2).center())
        assert dialog.chart._chart.title == "奈奎斯特圖"
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.frequency_action, act)
    names = ["馬達_頻率", "馬達_倍率", "馬達_相位", "馬達_閉迴路"]
    kept = space.selected()
    assert [v.name for v in kept] == names
    direct = frequency_response(LOOP.system)
    for item, values in zip(kept, (direct.frequency, direct.magnitude, direct.phase), strict=False):
        assert np.array_equal(item.values, values)
    assert [v.unit for v in kept[:3]] == ["rad/s", "1", "deg"]
    same_system(kept[3].system, feedback(LOOP.system))

    console = space.console
    space.console_action.setChecked(True)
    space.select({"馬達"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    wanted = []

    def listed():
        every = [console.names.item(i) for i in range(console.names.count())]
        wanted[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) in names]
        return not console.busy and len(wanted) == 4

    qtbot.waitUntil(listed, timeout=30_000)
    space.select(set(names))
    space.remove_action.trigger()
    for item in wanted:
        item.setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: "馬達_閉迴路" in space.workspace, timeout=30_000)
    for item in kept[:3]:
        got = space.workspace[item.name]
        assert np.array_equal(got.values, item.values) and got.unit == item.unit
    same_system(kept[3].system, space.workspace["馬達_閉迴路"].system)
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.add_variables((Variable("x", [1.0, 2.0]),))
    space.frequency_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])
    assert "建立系統" in str(space.shown[0])


# --- 對話框 ---


def test_role_and_unit_change_the_result(qtbot, opened):
    dialog = opened(NamedSystem("G", transfer_function([3], [1, 1])))
    assert dialog.charts.count() == 3
    pick(qtbot, dialog, dialog.role, Role.WHOLE.value)
    assert dialog.charts.count() == 2
    assert [r[:2] for r in rows(dialog)] == [
        ["穩定性", "穩定"],
        ["穩態倍率", "3 倍"],
        ["頻寬", "1 rad/s"],
        ["共振", "沒有"],
    ]
    pick(qtbot, dialog, dialog.unit, "Hz")
    assert rows(dialog)[2][1] == "0.159155 Hz"
    assert dialog.table.horizontalHeaderItem(2).text() == "頻率 (Hz)"
    click(qtbot, dialog.add_button)
    assert [v.name for v in dialog.variables] == ["G_頻率", "G_倍率", "G_相位"]
    assert dialog.variables[0].unit == "Hz"


def test_one_path_of_several_inputs_and_outputs(qtbot, opened):
    dialog = opened(LOOP, TWO, chosen=TWO)
    texts = [dialog.element.itemText(i) for i in range(dialog.element.count())]
    assert texts == ["輸入 1 到輸出 1", "輸入 2 到輸出 1", "輸入 1 到輸出 2", "輸入 2 到輸出 2"]
    pick(qtbot, dialog, dialog.role, Role.WHOLE.value)
    pick(qtbot, dialog, dialog.element, "輸入 1 到輸出 2")  # 2 / (s + 1)
    assert rows(dialog)[1][1] == "2 倍"
    assert dialog._outcome.variables[0].name == "T_2_1_頻率"
    pick(qtbot, dialog, dialog.element, "輸入 2 到輸出 2")  # 3 / (s + 5)
    assert [r[1] for r in rows(dialog)[1:3]] == ["0.6 倍", "5 rad/s"]
    pick(qtbot, dialog, dialog.source, "馬達")
    assert not dialog.element.isVisible()


def test_nyquist_keeps_circles_round_and_returns_to_the_first_view(qtbot, opened):
    dialog = opened(LOOP)
    view, box = dialog.chart, dialog.chart._view
    assert view.whole_button.text() == "顯示全部"
    dialog.charts.setCurrentIndex(2)
    qtbot.wait(20)
    assert view.whole_button.text() == "回到原本的範圍"

    def pixels(x, y):
        return box.mapViewToScene(QPointF(x, y))

    def is_round():
        center = pixels(0, 0)
        across, up = pixels(1, 0).x() - center.x(), center.y() - pixels(0, 1).y()
        assert across == pytest.approx(up, rel=1e-6)

    is_round()
    first = box.viewRange()
    left, right, bottom, top = view._chart.focus
    assert first[0][0] <= left < right <= first[0][1]
    assert first[1][0] <= bottom < top <= first[1][1]
    place = QPointF(view.plot.viewport().rect().center())
    wheel = QWheelEvent(
        place,
        view.plot.viewport().mapToGlobal(place),
        QPoint(),
        QPoint(0, -1200),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(view.plot.viewport(), wheel)
    assert box.viewRange()[0][1] > 2 * first[0][1]
    is_round()
    click(qtbot, view.whole_button)
    assert np.allclose(box.viewRange(), first)
    dialog.resize(dialog.width() + 150, dialog.height())
    qtbot.wait(50)
    is_round()
    dialog.charts.setCurrentIndex(0)
    # 回到一般的圖：兩軸各自調整，橫軸剛好是全部的頻率
    x = np.log10(view._chart.traces[0].x)
    assert box.viewRange()[0] == pytest.approx([x[0], x[-1]])
    assert not box.state["aspectLocked"]


def test_drawn_curve_is_in_order(qtbot, opened):
    # 共振使曲線先向右再繞回左側，橫軸不依序
    dialog = opened(NamedSystem("G", transfer_function([1], [1, 0.5, 1])))
    dialog.charts.setCurrentIndex(2)
    dialog.chart._view.setXRange(-0.2, 0.0, padding=0)  # 放大後也不可只留下部分的點
    given = dialog.chart._chart.traces[0]
    x, y = dialog.chart.items[0].getData()
    assert np.array_equal(x, given.x) and np.array_equal(y, given.y)
    assert np.any(np.diff(x) > 0) and np.any(np.diff(x) < 0)


def test_range_follows_another_system(qtbot, opened):
    dialog = opened(LOOP, UNSTABLE)
    dialog.charts.setCurrentIndex(2)
    dialog.chart._view.setRange(xRange=(-1.5, -0.5), yRange=(-0.5, 0.5), padding=0)
    pick(qtbot, dialog, dialog.unit, "Hz")  # 相同的曲線
    # 保留使用者放大的範圍；寬度由版面決定，因此只比較中央與高度
    (left, right), height = dialog.chart._view.viewRange()
    assert (left + right) / 2 == pytest.approx(-1) and height == pytest.approx([-0.5, 0.5])
    pick(qtbot, dialog, dialog.source, "U")
    left, right = dialog.chart._view.viewRange()[0]
    focus = dialog.chart._chart.focus
    assert (left + right) / 2 == pytest.approx((focus[0] + focus[1]) / 2)


# --- 結果 ---


def test_table_agrees_with_hand_calculation():
    found = table(analyse(LOOP, FrequencySettings()))
    assert float(found["增益裕度"][1]) == pytest.approx(math.sqrt(2), rel=1e-5)
    # 倍率是 1：w²(w² + 1)(w² + 4) = 16，相位是 -90 - atan(w) - atan(w / 2)
    w2 = max(r.real for r in np.roots([1, 5, 4, -16]) if abs(r.imag) < 1e-9)
    w = math.sqrt(w2)
    margin = 90 - math.degrees(math.atan(w) + math.atan(w / 2))
    assert leading(found["相位裕度"][0]) == pytest.approx(margin, rel=1e-5)
    assert float(found["相位裕度"][1]) == pytest.approx(w, rel=1e-5)
    assert leading(found["延遲裕度"][0]) == pytest.approx(math.radians(margin) / w, rel=1e-5)
    assert found["圍繞 -1 的圈數"][0] == "0"
    assert "倍率的下限" not in found


def test_hertz_only_changes_the_frequencies():
    one = analyse(LOOP, FrequencySettings())
    two = analyse(LOOP, FrequencySettings(unit=HERTZ))
    for a, b in zip(one.rows, two.rows, strict=True):
        if a[0] == "閉迴路的頻寬":
            assert leading(a[1]) == pytest.approx(2 * math.pi * leading(b[1]), rel=1e-5)
            assert b[1].endswith(" Hz")
            continue
        assert (a[0], a[1], a[3]) == (b[0], b[1], b[3])
        if a[2]:
            assert float(a[2]) == pytest.approx(2 * math.pi * float(b[2]), rel=1e-5)
    for title in ("倍率", "相位"):
        for a, b in zip(chart(one, title).traces, chart(two, title).traces, strict=True):
            assert np.allclose(a.x, 2 * math.pi * b.x) and np.array_equal(a.y, b.y, equal_nan=True)
        assert chart(two, title).x_label == "頻率 (Hz)"
    a, b = chart(one, "奈奎斯特圖"), chart(two, "奈奎斯特圖")
    assert a.focus == b.focus


def test_unstable_open_loop_has_a_lower_limit():
    outcome = analyse(UNSTABLE, FrequencySettings())
    found = table(outcome)
    assert found["閉迴路"][0] == "穩定" and found["增益裕度"][0] == "∞"
    # 特性方程式 s² + s - 2 + 10k = 0，k 須大於 0.2
    assert found["倍率的下限"][:2] == ("0.2 倍（-13.98 dB）", "0")
    assert found["圍繞 -1 的圈數"][0] == "1" and "1 個不穩定" in found["圍繞 -1 的圈數"][2]
    # 頻率 0 的界線不能畫在對數的橫軸上
    assert "相位是 ±180 度" not in [t.name for t in chart(outcome, "倍率").traces]


def test_unstable_closed_loop_does_not_claim_a_margin():
    item = NamedSystem("G", transfer_function([12], [1, 3, 2, 0]))
    outcome = analyse(item, FrequencySettings())
    found = table(outcome)
    assert found["閉迴路"][0] == "不穩定" and found["圍繞 -1 的圈數"][0] == "-2"
    for name in ("增益裕度", "倍率的下限", "相位裕度", "延遲裕度"):
        assert "沒有穩定" in found[name][2]
    assert "閉迴路的頻寬" not in found
    assert sum("不表示安全" in note for note in outcome.notes) == 1
    assert outcome.variables[-1].system.stability.value == "不穩定"


def test_every_crossing_is_listed_and_marked_on_the_curves():
    # 條件穩定：倍率增加與減少都會不穩定
    item = NamedSystem("G", zero_pole_gain([-1, -1], [0, 0, 0, -20, -20], 4000))
    outcome = analyse(item, FrequencySettings())
    found = margins(item.system)
    listed = [r for r in outcome.rows if r[0] == "相位是 ±180 度"]
    assert [float(r[2]) for r in listed] == pytest.approx(
        [g.frequency for g in found.gains], rel=1e-5
    )
    assert len(listed) == 2
    for title, name in (("倍率", "相位是 ±180 度"), ("相位", "增益裕度")):
        mark = trace(outcome, title, name)
        response = frequency_response(item.system, mark.x)
        curve = response.decibels if title == "倍率" else response.phase
        assert np.allclose(mark.y, curve)
    for title, name in (("倍率", "倍率是 1"), ("相位", "相位裕度")):
        mark = trace(outcome, title, name)
        response = frequency_response(item.system, mark.x)
        curve = response.decibels if title == "倍率" else response.phase
        assert np.allclose(mark.y, curve, atol=1e-9)
    assert trace(outcome, "倍率", "0 dB").y.tolist() == [0, 0]
    line = trace(outcome, "相位", "±180 度")
    assert line.y.tolist() == [-180, -180]


def test_crossings_of_different_turns_lie_on_the_phase_curve():
    item = NamedSystem("G", zero_pole_gain([], [-1] * 7, 1))
    mark = trace(analyse(item, FrequencySettings()), "相位", "增益裕度")
    assert mark.y.tolist() == [-180, -540]
    # 每個極點分擔 180 / 7 度與 540 / 7 度
    assert mark.x == pytest.approx([math.tan(math.pi / 7), math.tan(3 * math.pi / 7)])


def test_several_phase_crossings_are_listed():
    # 積分加上很窄的共振，倍率三次經過 1
    item = NamedSystem("G", transfer_function([0.1], np.polymul([1, 0], [1, 0.02, 1])))
    outcome = analyse(item, FrequencySettings())
    assert len([r for r in outcome.rows if r[0] == "倍率是 1"]) == 3
    assert len(trace(outcome, "倍率", "倍率是 1").x) == 3


@pytest.mark.parametrize(
    ("system", "levels"),
    [
        (transfer_function([1], [1, 1]), [-180]),  # 0 到 -90 度，仍畫出最接近的界線
        (transfer_function([-1], [1, 1]), [-180]),  # -180 到 -270 度
        (zero_pole_gain([], [-1] * 7, 1), [-540, -180]),  # 0 到 -630 度
        (zero_pole_gain([0], [-1, -1, -2], 1), [-180]),  # 90 到 -180 度，接近 -180 度
    ],
)
def test_lines_of_half_a_turn(system, levels):
    outcome = analyse(NamedSystem("G", system), FrequencySettings())
    lines = [t for t in chart(outcome, "相位").traces if t.name == "±180 度"]
    curve = chart(outcome, "相位").traces[0].y
    got = [t.y[0] for t in lines]
    inside = [v for v in levels if curve.min() <= v <= curve.max()]
    assert got == (inside or [max(levels)])
    assert [t.joined for t in lines] == [i > 0 for i in range(len(lines))]


@pytest.mark.parametrize(
    "item",
    [
        LOOP,
        UNSTABLE,
        NamedSystem("G", transfer_function([1], [1, 0.02, 1])),
        NamedSystem("G", transfer_function([2, 1], [1, 3])),  # 頻率很高時仍有倍率
        NamedSystem("G", transfer_function([0.05, 0.04], [1, -1.8, 0.8], 0.1)),
        NamedSystem("G", zero_pole_gain([], [2j, -2j, -1], 1)),
    ],
)
def test_nyquist_traces_contain_the_whole_closed_curve(item):
    curve = nyquist(item.system)
    outcome = analyse(item, FrequencySettings())
    names = [t.name for t in chart(outcome, "奈奎斯特圖").traces]
    assert ("繞過極點" in names) == curve.detour.any()

    def values(name):
        t = trace(outcome, "奈奎斯特圖", name)
        return t.x + 1j * t.y

    up, down = values("頻率大於 0"), values("頻率小於 0")
    # 兩半互為共軛，方向相反
    assert np.allclose(up, down[::-1].conj(), equal_nan=True, rtol=1e-9)
    straight = curve.values[~curve.detour]
    shown = np.concatenate([up, down])
    assert set(straight.tolist()) <= set(shown[np.isfinite(shown)].tolist())
    if curve.detour.any():
        around = values("繞過極點")
        assert set(curve.values[curve.detour].tolist()) <= set(around.tolist())
        # 兩端和其他部分相連
        ends = around[np.isfinite(around)]
        assert set(ends.tolist()) & set(shown[np.isfinite(shown)].tolist())
    # 頻率大於 0 的部分由低頻開始
    first = next(v for v in up if np.isfinite(v))
    where = curve.points[np.flatnonzero(curve.values == first)]
    assert np.abs(where).min() <= np.abs(curve.points).max()


def test_small_curves_are_shown_completely_and_large_ones_around_minus_one():
    outcome = analyse(UNSTABLE, FrequencySettings())
    left, right, bottom, top = chart(outcome, "奈奎斯特圖").focus
    assert left < -5 and 1 < right < 3 and bottom < -1.05 and top > 1.05
    assert not any("只顯示" in note for note in outcome.notes)
    large = analyse(LOOP, FrequencySettings())
    left, right, *_ = chart(large, "奈奎斯特圖").focus
    assert -4 < left < -1 and right > 1
    assert len(set(large.notes)) == len(large.notes)
    assert any("只顯示 -1 附近" in note for note in large.notes)
    # 倍率可以降低很多：界線在 -8，也要看得到
    item = NamedSystem("G", zero_pole_gain([-1, -1], [0, 0, 0, -20, -20], 2000))
    crossing = 1 / margins(item.system).lowest_gain
    assert 2 < crossing < 10
    assert chart(analyse(item, FrequencySettings()), "奈奎斯特圖").focus[0] < -crossing


def test_loop_without_an_answer_still_shows_the_response():
    """1 + G = 0 在直接饋通時沒有解，只顯示開迴路的頻率響應。"""
    item = NamedSystem("G", transfer_function([-1, 1], [1, 2]))
    outcome = analyse(item, FrequencySettings())
    assert outcome.problem and outcome.rows == () and outcome.variables == ()
    assert [c.title for c in outcome.charts] == ["倍率", "相位"]


def test_whole_system_marks_the_bandwidth_and_resonance():
    # 1 / (s² + 0.4 s + 1)：阻尼比 0.2
    item = NamedSystem("G", transfer_function([1], [1, 0.4, 1]))
    outcome = analyse(item, FrequencySettings(Role.WHOLE))
    z = 0.2
    wide = math.sqrt(1 - 2 * z**2 + math.sqrt(4 * z**4 - 4 * z**2 + 2))
    found = table(outcome)
    assert leading(found["頻寬"][0]) == pytest.approx(wide, rel=1e-5)
    assert leading(found["共振"][0]) == pytest.approx(1 / (2 * z * math.sqrt(1 - z**2)), rel=1e-5)
    assert float(found["共振"][1]) == pytest.approx(math.sqrt(1 - 2 * z**2), rel=1e-5)
    mark = trace(outcome, "倍率", "頻寬")
    assert mark.x == pytest.approx([wide]) and mark.y == pytest.approx([-10 * math.log10(2)])


def test_whole_system_that_never_settles_explains_why():
    outcome = analyse(LOOP, FrequencySettings(Role.WHOLE))
    found = table(outcome)
    assert found["穩定性"][0] == "臨界"
    assert found["頻寬"][0] == "—" and "沒有意義" in found["頻寬"][2]
    assert len(outcome.variables) == 3


def test_opposite_direction_is_mentioned():
    for gain, text in ((2, ""), (-2, "輸出的方向相反")):
        item = NamedSystem("G", transfer_function([gain], [1, 1]))
        row = table(analyse(item, FrequencySettings(Role.WHOLE)))["穩態倍率"]
        assert row == ("2 倍", "0", text)


def test_no_gain_and_constant_gain():
    nothing = analyse(NamedSystem("G", transfer_function([0], [1, 1])), FrequencySettings())
    assert table(nothing)["閉迴路"][0] == "穩定" and table(nothing)["增益裕度"][0] == "∞"
    constant = analyse(NamedSystem("G", transfer_function([-0.5], [1])), FrequencySettings())
    assert table(constant)["閉迴路"][0] == "穩定"


@pytest.mark.parametrize("role", Role)
@pytest.mark.parametrize("unit", FrequencyUnit)
@pytest.mark.parametrize(
    ("item", "place"),
    [
        (NamedSystem("margins", LOOP.system), (0, 0)),  # 和函式的名稱相同
        (NamedSystem("response", TWO.system), (1, 0)),
        (NamedSystem("found", transfer_function([0.05], [1, -0.8], 0.1)), (0, 0)),
    ],
)
def test_program_gives_the_same_result(role, unit, item, place, capsys):
    settings = FrequencySettings(role, unit, place)
    names = {item.name: item.system}
    exec(program(item, settings), names)
    for wanted in analyse(item, settings).variables:
        got = names[wanted.name]
        if isinstance(wanted, NamedSystem):
            same_system(wanted.system, got)
        else:
            assert np.array_equal(got.values, wanted.values, equal_nan=True)
            assert (got.name, got.unit) == (wanted.name, wanted.unit)
    wanted = "裕度" if role is Role.LOOP else "頻寬"
    printed = capsys.readouterr().out
    assert (wanted in printed) == (role is Role.LOOP or item.name != "margins")
