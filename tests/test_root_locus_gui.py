"""根軌跡的對話框：以滑鼠點選位置後和手算比對，顯示的程式在主控台中得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.rootlocus import root_locus
from labcontrol.analysis.systems import state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.root_locus_tool import (
    Choice,
    RootLocusSettings,
    analyse,
    point_text,
    program,
    read_gain,
    read_point,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.errors import LabControlError
from labcontrol.gui.frequency_dialog import FrequencyDialog
from labcontrol.gui.root_locus_dialog import RootLocusDialog

# 1 / (s (s + 1) (s + 2))：分離點 -1 + 1/√3，增益 6 時以 √2 rad/s 振盪
MOTOR = NamedSystem("馬達", transfer_function([1], [1, 3, 2, 0]))
UNSTABLE = NamedSystem("U", transfer_function([1, 1], [1, 3, -4, 0]))  # 增益須大於 6
DISCRETE = NamedSystem("D", transfer_function([1], [1, -0.5], 0.1))  # 極點 0.5 - 增益
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None):
        dialog = RootLocusDialog(items, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        qtbot.wait(20)  # 版面配置完成後，圖上的位置才正確
        return dialog

    return make


def place_of(dialog, at):
    """圖上的位置換成滑鼠的位置。"""
    scene = dialog.chart._view.mapViewToScene(QPointF(at.real, at.imag))
    return dialog.chart.plot.mapFromScene(scene)


def press(qtbot, dialog, at, button=Qt.MouseButton.LeftButton):
    qtbot.mouseClick(dialog.chart.plot.viewport(), button, pos=place_of(dialog, at))
    settled(qtbot, dialog)


def fill(qtbot, dialog, field, text):
    field.selectAll()
    qtbot.keyClicks(field, text)
    qtbot.keyClick(field, Qt.Key.Key_Return)
    settled(qtbot, dialog)


def named_rows(outcome, name):
    return [row[1:] for row in outcome.rows if row[0] == name]


def trace(outcome, name):
    found = next(t for t in outcome.charts[0].traces if t.name == name)
    return found.x + 1j * found.y


def names(outcome):
    return [t.name for t in outcome.charts[0].traces]


# --- 完整的流程 ---


def test_gain_picked_on_the_chart_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    other = NamedSystem("G", transfer_function([1], [1, 1]))
    space.add_variables((other, Variable("x", [1.0, 2.0]), MOTOR))
    space.select({"x", "馬達"})
    # 阻尼比 0.5：極點 -w/2 ± j w√3/2 與 p，(s² + w s + w²)(s + p) = s³ + 3s² + 2s + k
    w, k = 2 / 3, 28 / 27
    at = w * complex(-0.5, math.sqrt(3) / 2)

    def act(dialog):
        qtbot.wait(20)
        assert dialog.source.currentText() == "馬達"
        assert dialog.element.isHidden()
        assert rows(dialog)[0][:2] == ["閉迴路穩定的增益", "0 到 6"]
        press(qtbot, dialog, at)
        assert dialog.choice.currentData() is Choice.POINT and dialog.point.isVisible()
        found = next(r for r in rows(dialog) if r[0] == "閉迴路極點" and "±" in r[2])
        assert float(found[1]) == pytest.approx(k, rel=0.03)  # 一個像素約 0.015
        assert float(found[4]) == pytest.approx(0.5, abs=0.015)
        fill(qtbot, dialog, dialog.point, f"{at.real:.15f}+{at.imag:.15f}j")
        found = next(r for r in rows(dialog) if r[0] == "閉迴路極點" and "±" in r[2])
        assert [float(v) for v in (found[1], found[3], found[4])] == pytest.approx(
            [k, w, 0.5], rel=1e-5
        )
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.locus_action, act)
    wanted = ["馬達_增益", "馬達_閉迴路"]
    gain, closed = space.selected()
    assert [gain.name, closed.name] == wanted
    assert gain.values == pytest.approx(k, rel=1e-9) and gain.unit == "1"
    same_system(closed.system, feedback(series(MOTOR.system, float(gain.values))))

    console = space.console
    space.console_action.setChecked(True)
    space.select({"馬達"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    items = []

    def listed():
        every = [console.names.item(i) for i in range(console.names.count())]
        items[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) in wanted]
        return not console.busy and len(items) == 2

    qtbot.waitUntil(listed, timeout=30_000)
    space.select(set(wanted))
    space.remove_action.trigger()
    for item in items:
        item.setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: "馬達_閉迴路" in space.workspace, timeout=30_000)
    assert space.workspace["馬達_增益"].values == gain.values
    same_system(closed.system, space.workspace["馬達_閉迴路"].system)
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.locus_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.locus_action.associatedObjects()) >= 2


# --- 對話框 ---


def test_only_a_left_click_inside_the_chart_chooses(qtbot, opened):
    dialog = opened(MOTOR)
    press(qtbot, dialog, -0.4 + 1j, Qt.MouseButton.RightButton)
    viewport = dialog.chart.plot.viewport()
    qtbot.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=QPoint(3, 3))  # 座標軸
    start = place_of(dialog, -1 + 1j)
    before = dialog.chart._view.viewRange()[0][0]
    qtbot.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
    for i in range(1, 6):
        qtbot.mouseMove(viewport, start + QPoint(12 * i, 0), delay=60)
    qtbot.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=start + QPoint(60, 0))
    settled(qtbot, dialog)
    assert dialog.chart._view.viewRange()[0][0] < before  # 拖曳只移動圖
    assert dialog.choice.currentData() is Choice.GAIN
    # 選擇之後保留移動過的範圍
    moved = dialog.chart._view.viewRange()
    press(qtbot, dialog, -0.4 + 0.5j)
    assert dialog.choice.currentData() is Choice.POINT
    assert np.allclose(dialog.chart._view.viewRange(), moved, atol=1e-9)


def test_click_near_the_real_axis_is_a_real_pole(qtbot, opened):
    dialog = opened(MOTOR)
    press(qtbot, dialog, -0.2 + 0.001j)
    assert "j" not in dialog.point.text()
    point = float(dialog.point.text())
    row = next(r for r in rows(dialog) if r[0] == "選擇的增益")
    # 特徵方程式：增益 = -s (s + 1) (s + 2)
    assert float(row[1]) == pytest.approx(-point * (point + 1) * (point + 2), rel=1e-5)


def test_other_charts_do_not_choose_a_position(qtbot):
    dialog = FrequencyDialog([MOTOR])
    qtbot.addWidget(dialog)
    dialog.show()
    settled(qtbot, dialog)
    got = []
    dialog.chart.picked.connect(lambda *given: got.append(given))
    click(qtbot, dialog.chart.plot.viewport())
    assert got == []


def test_fields_follow_the_choice_and_hidden_errors_do_not_matter(qtbot, opened):
    dialog = opened(MOTOR)
    assert dialog.gain.isVisible() and not dialog.point.isVisible()
    fill(qtbot, dialog, dialog.gain, "abc")
    assert "abc" in dialog.message.text() and not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.choice, Choice.POINT.value)
    assert not dialog.gain.isVisible() and "還沒有填寫位置" in dialog.message.text()
    fill(qtbot, dialog, dialog.point, "-0.2")
    assert dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.choice, Choice.GAIN.value)
    fill(qtbot, dialog, dialog.gain, "2")
    assert dialog.settings() == RootLocusSettings(2.0)
    click(qtbot, dialog.add_button)
    assert dialog.variables[0].values == 2


def test_one_path_of_several_inputs_and_outputs(qtbot, opened):
    dialog = opened(MOTOR, TWO, chosen=TWO)
    pick(qtbot, dialog, dialog.element, "輸入 2 到輸出 2")  # 3 / (s + 5)，增益 1 時極點 -8
    assert next(r for r in rows(dialog) if r[0] == "閉迴路極點")[2] == "-8"
    assert [v.name for v in dialog._outcome.variables] == ["T_2_2_增益", "T_2_2_閉迴路"]
    pick(qtbot, dialog, dialog.choice, Choice.POINT.value)
    fill(qtbot, dialog, dialog.point, "-11")
    assert dialog._outcome.variables[0].name == "T_2_2_增益"
    assert dialog._outcome.variables[0].values == pytest.approx(2)


# --- 結果 ---


def test_special_points_agree_with_hand_calculation():
    outcome = analyse(MOTOR, RootLocusSettings(6.0))
    (split,) = named_rows(outcome, "分離點")
    s = -1 + 1 / math.sqrt(3)
    assert float(split[0]) == pytest.approx(2 / (3 * math.sqrt(3)), rel=1e-5)
    assert float(split[1]) == pytest.approx(s, rel=1e-5) and split[4].startswith("2 個")
    (crossing,) = named_rows(outcome, "到達穩定的界線")
    assert crossing[:3] == ("6", "± 1.41421j", "1.41421") and "持續振盪" in crossing[4]
    (center,) = named_rows(outcome, "漸近線的交點")
    assert center[1] == "-1" and "-60、60、180 度" in center[4]
    assert named_rows(outcome, "選擇的增益") == [("6", "", "", "", "閉迴路臨界")]
    # s³ + 3s² + 2s + 6 = (s + 3)(s² + 2)
    poles = {row[1]: row for row in named_rows(outcome, "閉迴路極點")}
    assert set(poles) == {"-3", "± 1.41421j"}
    assert poles["-3"][2:] == ("3", "1", "時間常數 0.333333 s")
    assert poles["± 1.41421j"][4] == "臨界"
    assert trace(outcome, "分離點") == pytest.approx([s])
    assert trace(outcome, "界線上") == pytest.approx([-1j * math.sqrt(2), 1j * math.sqrt(2)])
    assert np.allclose(sorted(trace(outcome, "選擇的增益").imag), [-math.sqrt(2), 0, math.sqrt(2)])


def test_stable_ranges_are_listed():
    def ranges(system):
        found = analyse(NamedSystem("G", system), RootLocusSettings())
        return [row[0] for row in named_rows(found, "閉迴路穩定的增益")]

    assert ranges(UNSTABLE.system) == ["大於 6"]
    assert ranges(DISCRETE.system) == ["0 到 1.5"]
    assert ranges(transfer_function([1], [1, 1])) == ["大於 0"]
    assert ranges(transfer_function([1], [1, 0, 0])) == ["沒有"]
    # 條件穩定：中間的增益不穩定
    system = zero_pole_gain([-3, -1 + 4j, -1 - 4j], [0, -1, -0.5 + 3j, -0.5 - 3j], 2)
    assert len(ranges(system)) == 2


def test_boundary_at_zero_and_at_infinity():
    outcome = analyse(NamedSystem("G", transfer_function([1], [1, -1])), RootLocusSettings())
    (row,) = named_rows(outcome, "到達穩定的界線")
    assert row == ("1", "0", "0", "", "極點剛好沒有衰減")
    item = NamedSystem("G", transfer_function([-1, 0, 1], [1, 3, 5]))  # 1 - 增益 = 0 時在無限遠
    outcome = analyse(item, RootLocusSettings(0.5))
    row = next(r for r in named_rows(outcome, "到達穩定的界線") if r[1] == "無限遠")
    assert row == ("1", "無限遠", "", "", "極點由無限遠處換到另一側")
    assert np.isfinite(outcome.charts[0].focus).all()


def test_curves_contain_every_branch():
    for item in (MOTOR, UNSTABLE, DISCRETE):
        outcome = analyse(item, RootLocusSettings())
        poles = root_locus(item.system).poles
        curve = trace(outcome, "軌跡")
        breaks = np.flatnonzero(np.isnan(curve))
        pieces = [p[np.isfinite(p)] for p in np.split(curve, breaks)]
        pieces = [p for p in pieces if len(p)]
        assert len(pieces) == poles.shape[1]
        for i, piece in enumerate(pieces):
            assert np.array_equal(piece, poles[:, i])


def test_boundary_is_the_axis_or_the_circle():
    assert np.all(trace(analyse(MOTOR, RootLocusSettings()), "虛軸").real == 0)
    outcome = analyse(DISCRETE, RootLocusSettings())
    assert np.allclose(np.abs(trace(outcome, "單位圓")), 1)
    assert outcome.charts[0].x_label == "實部"
    left, right, bottom, top = outcome.charts[0].focus
    assert left < -1 and right > 1 and bottom < -1 and top > 1  # 看得到整個圓


def test_asymptotes_leave_from_the_center_and_skip_the_real_axis():
    lines = trace(analyse(MOTOR, RootLocusSettings()), "漸近線").reshape(-1, 3)
    assert len(lines) == 2 and np.all(lines[:, 0] == -1)
    assert np.degrees(np.angle(lines[:, 1] + 1)) == pytest.approx([-60, 60])
    # 曲線在很遠處接近漸近線
    far = root_locus(MOTOR.system, [1e9]).poles[0]
    angles = np.degrees(np.angle(far + 1))
    assert sorted(abs(angles)) == pytest.approx([60, 60, 180], abs=0.1)
    assert "漸近線" not in names(analyse(DISCRETE, RootLocusSettings()))


def test_range_does_not_move_with_the_gain():
    one, two = (analyse(MOTOR, RootLocusSettings(k)) for k in (1.0, 1e4))
    assert one.charts[0].focus == two.charts[0].focus
    assert not any("範圍外" in n for n in one.notes)
    assert any("範圍外" in n for n in two.notes)
    left, right, bottom, top = one.charts[0].focus
    assert left < -2 and right > 0 and bottom < -math.sqrt(2) and top > math.sqrt(2)
    # 圖比較寬：-31 已經看得到，不必提醒
    item = NamedSystem("G", zero_pole_gain([-1, -1], [0, 0, 0, -20, -20], 4000))
    outcome = analyse(item, RootLocusSettings())
    assert min(float(r[1]) for r in named_rows(outcome, "閉迴路極點") if "j" not in r[1]) < -30.9
    assert not any("範圍外" in n for n in outcome.notes)
    # 只有左側在範圍外
    item = NamedSystem("G", transfer_function([1], [1, 1]))
    assert any("範圍外" in n for n in analyse(item, RootLocusSettings(1e3)).notes)


def test_range_contains_the_breakpoints_and_is_never_empty():
    # 零點 -1、極點 0 與 0：在 -2 相遇，比全部的極點與零點更遠
    item = NamedSystem("G", transfer_function([1, 1], [1, 0, 0]))
    outcome = analyse(item, RootLocusSettings())
    assert float(named_rows(outcome, "分離點")[0][1]) == pytest.approx(-2)
    assert outcome.charts[0].focus[0] < -2
    left, right, bottom, top = (
        analyse(NamedSystem("G", transfer_function([1], [1, 0])), RootLocusSettings())
        .charts[0]
        .focus
    )
    assert left < 0 < right and bottom < 0 < top
    # 快慢相差很大時，仍看得到全部的極點
    item = NamedSystem("G", zero_pole_gain([-1000], [0, -1], 1))
    left, right, *_ = analyse(item, RootLocusSettings()).charts[0].focus
    assert left < -1900 and right > 0  # 分離點在 -2000 附近
    item = NamedSystem("G", zero_pole_gain([-1], [-1, -1000], 1))
    left, right, *_ = analyse(item, RootLocusSettings()).charts[0].focus
    assert left < -1200 and right > 200  # 兩側留下空間


def test_position_away_from_the_locus():
    near = analyse(MOTOR, RootLocusSettings(point=-0.33 + 0.58j))
    assert not any("補償器" in n for n in near.notes)
    far = analyse(MOTOR, RootLocusSettings(point=-3 + 3j))
    assert any("補償器" in n for n in far.notes)
    (wanted,) = named_rows(far, "希望的位置")
    gain, pole = root_locus(MOTOR.system).nearest(-3 + 3j)
    assert wanted[1] == "-3 ± 3j"
    assert float(wanted[4].split(" ")[1]) == pytest.approx(abs(pole - (-3 + 3j)), rel=1e-5)
    assert far.variables[0].values == gain
    exact = analyse(MOTOR, RootLocusSettings(point=-0.2))
    assert named_rows(exact, "希望的位置")[0][4] == "在軌跡上"
    # 離散系統的快慢由和 1 的距離決定：0.98 附近相差 0.02 已經很遠
    slow = NamedSystem("G", transfer_function([1], np.poly([0.99, 0.97]), 0.01))
    assert any("補償器" in n for n in analyse(slow, RootLocusSettings(point=0.95 + 0.01j)).notes)


def test_gain_zero_is_the_open_loop():
    outcome = analyse(MOTOR, RootLocusSettings(0.0))
    assert sorted(r[1] for r in named_rows(outcome, "閉迴路極點")) == ["-1", "-2", "0"]
    assert named_rows(outcome, "選擇的增益")[0][4] == "閉迴路臨界"


def test_gain_without_a_solution_still_shows_the_locus():
    item = NamedSystem("G", transfer_function([-1, 1], [1, 2]))  # 增益 1 時 1 + L 沒有 s
    outcome = analyse(item, RootLocusSettings(1.0))
    assert outcome.problem and outcome.rows == () and outcome.variables == ()
    assert len(outcome.charts) == 1 and np.isfinite(outcome.charts[0].focus).all()
    assert "選擇的增益" not in names(outcome)  # 唯一的極點在無限遠
    crossed = analyse(item, RootLocusSettings(0.5))
    assert crossed.rows and any("代數迴路" in n for n in crossed.notes)
    curve = trace(crossed, "軌跡")
    assert np.isfinite(curve).any() and not np.isinf(curve.real).any()


def test_cancelled_pole_is_kept_in_the_closed_loop():
    item = NamedSystem("G", zero_pole_gain([1], [1, -2], 1))  # 不穩定的極點被抵銷
    outcome = analyse(item, RootLocusSettings(3.0))
    assert named_rows(outcome, "選擇的增益")[0][4] == "閉迴路不穩定"
    assert {r[1] for r in named_rows(outcome, "閉迴路極點")} == {"1", "-5"}
    assert named_rows(outcome, "閉迴路穩定的增益")[0][0] == "沒有"


# --- 欄位的文字 ---


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("-1", -1),
        ("-1+2j", -1 + 2j),
        (" -1 + 2 i ", -1 + 2j),
        ("-0.33 ± 0.58j", -0.33 + 0.58j),
        ("± 1.4j", 1.4j),
        ("−1－2j", -1 - 2j),  # noqa: RUF001
        ("1e-3", 0.001),
    ],
)
def test_positions_can_be_written_in_several_ways(text, value):
    assert read_point(text) == value


@pytest.mark.parametrize(
    ("read", "text", "expected"),
    [
        (read_point, "", "還沒有填寫位置"),
        (read_point, "abc", "abc"),
        (read_point, "nan", "不是有限"),
        (read_point, "1 2 j j", "不是有限"),
        (read_gain, " ", "還沒有填寫增益"),
        (read_gain, "inf", "不是有限"),
        (read_gain, "1+2j", "不是有限"),
        (read_gain, "-2", "負值"),
    ],
)
def test_wrong_text_is_explained(read, text, expected):
    with pytest.raises(SettingsError) as caught:
        read(text)
    assert expected in str(caught.value) and caught.value.fix


def test_clicked_position_has_the_resolution_of_the_screen():
    assert point_text(-0.123456, 0.654321, 0.01) == "-0.123+0.654j"
    assert point_text(-0.123456, -0.654321, 0.01) == "-0.123+0.654j"
    assert point_text(-1234.56, 0.4, 0.1) == "-1234.56"
    assert point_text(1e-7, 3e-7, 1e-9) == "1e-07+3e-07j"
    assert point_text(-51234.4, 9000.0, 300) == "-51234.0+9000.0j"
    for x, y, pixel in ((-0.123456, 0.654321, 0.01), (2e-7, 3e-7, 1e-9), (-5e4, 9e3, 300)):
        assert abs(read_point(point_text(x, y, pixel)) - complex(x, y)) <= pixel


def test_system_without_a_locus_is_explained():
    with pytest.raises(LabControlError, match="沒有會移動的極點"):
        analyse(NamedSystem("G", transfer_function([2], [1])), RootLocusSettings())


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize("settings", [{"gain": 0.3}, {"point": -0.5 + 0.2j}])
@pytest.mark.parametrize(
    ("item", "place"),
    [
        (NamedSystem("root_locus", MOTOR.system), (0, 0)),  # 和函式的名稱相同
        (NamedSystem("gain", TWO.system), (1, 0)),
        (NamedSystem("pole", DISCRETE.system), (0, 0)),
    ],
)
def test_program_gives_the_same_result(settings, item, place, capsys):
    settings = RootLocusSettings(**settings, place=place)
    known = {item.name: item.system}
    exec(program(item, settings), known)
    gain, closed = analyse(item, settings).variables
    assert known[gain.name].values == gain.values
    assert (known[gain.name].name, known[gain.name].unit) == (gain.name, gain.unit)
    same_system(closed.system, known[closed.name])
    printed = capsys.readouterr().out
    assert "閉迴路穩定的增益" in printed
    assert ("最接近的位置" in printed) == (settings.point is not None)


def test_typing_the_earlier_point_again_after_picking(qtbot, opened):
    """在圖上點選後，改回先前輸入的位置也要重新計算。1 / (s (s + 2)) 在 -1 ± 2j 的增益是 5。"""
    dialog = opened(NamedSystem("G", transfer_function([1], [1, 2, 0])))
    pick(qtbot, dialog, dialog.choice, Choice.POINT.value)
    fill(qtbot, dialog, dialog.point, "-1+2j")

    def gain():
        return float(named_rows(dialog._outcome, "閉迴路極點")[0][0])

    assert gain() == pytest.approx(5)
    press(qtbot, dialog, -1 + 0.3j)
    assert gain() < 2
    fill(qtbot, dialog, dialog.point, "-1+2j")
    assert gain() == pytest.approx(5)
    assert "-1+2j" in dialog.code.toPlainText()
