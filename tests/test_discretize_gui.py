"""離散化的對話框：以滑鼠與鍵盤操作後和手算比對，顯示的程式在主控台中得到相同的結果。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.discretization import Method, discretize
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.discretize_tool import (
    DiscretizeSettings,
    analyse,
    program,
    read_number,
    suggested_period,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.errors import LabControlError
from labcontrol.gui.discretize_dialog import DiscretizeDialog

HOLD, BILINEAR, MATCHED = Method.HOLD, Method.BILINEAR, Method.MATCHED
LAG = NamedSystem("馬達", transfer_function([3], [1, 2]))  # 3 / (s + 2)
LEAD = NamedSystem("控制器", transfer_function([1.5, 1.5], [0.1, 1]))
SPRING = NamedSystem("彈簧", transfer_function([4], [1, 0.4, 4]))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
DISCRETE = NamedSystem("D", transfer_function([1], [1, -0.5], 0.1))


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None):
        dialog = DiscretizeDialog(items, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def trace(chart, name):
    return next(t for t in chart.traces if t.name == name)


def value_at(system, w):
    """不使用頻域分析的程式，直接代入 s = jw 或 z = exp(jwT)。"""
    period = system.sample_time
    at = 1j * w if period is None else np.exp(1j * w * period)
    n = system.order
    return (system.c @ np.linalg.solve(at * np.eye(n) - system.a, system.b) + system.d)[0, 0]


# --- 完整的流程 ---


def test_both_methods_by_mouse_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((LEAD, Variable("x", [1.0, 2.0]), LAG))
    space.select({"x", "馬達"})
    period = 0.1

    def act(dialog):
        assert dialog.source.currentText() == "馬達"
        assert dialog.element.isHidden() and not dialog.match.isVisible()
        fill(qtbot, dialog, dialog.period, "0.1")
        # 零階保持：1.5 (1 - p) / (z - p)，p = exp(-2 T)
        p = math.exp(-2 * period)
        found = dialog._outcome.variables[0].system.as_transfer_function()
        assert found[0] == pytest.approx([1.5 * (1 - p)], rel=1e-12)
        assert found[1] == pytest.approx([1, -p], rel=1e-12)
        assert next(r for r in rows(dialog) if r[0] == "極點")[1:3] == ["-2", f"{p:.6g}"]
        # 雙線性：s = 20 (z - 1) / (z + 1)，得到 3 (z + 1) / (22 z - 18)
        pick(qtbot, dialog, dialog.method, BILINEAR.value)
        found = dialog._outcome.variables[0].system.as_transfer_function()
        assert found[0] == pytest.approx([3 / 22, 3 / 22], rel=1e-12)
        assert found[1] == pytest.approx([1, -18 / 22], rel=1e-12)
        # 對準 4 rad/s：s = k (z - 1) / (z + 1)，k = 4 / tan(0.2)
        assert dialog.match.isVisible()
        fill(qtbot, dialog, dialog.match, "4")
        k = 4 / math.tan(0.2)
        found = dialog._outcome.variables[0].system.as_transfer_function()
        assert found[0] == pytest.approx([3 / (k + 2)] * 2, rel=1e-12)
        assert found[1] == pytest.approx([1, (2 - k) / (k + 2)], rel=1e-12)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.discretize_action, act)
    (result,) = space.selected()
    assert result.name == "馬達_離散" and result.system.sample_time == period
    assert result.note == "「馬達」以雙線性離散化，取樣週期 0.1 s，對準 4 rad/s"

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
        items[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) == "馬達_離散"]
        return not console.busy and len(items) == 1

    qtbot.waitUntil(listed, timeout=30_000)
    space.select({"馬達_離散"})
    space.remove_action.trigger()
    assert "馬達_離散" not in space.workspace
    items[0].setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: "馬達_離散" in space.workspace, timeout=30_000)
    same_system(result.system, space.workspace["馬達_離散"].system)
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.discretize_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.discretize_action.associatedObjects()) >= 2


# --- 對話框 ---


def test_empty_period_is_chosen_from_the_system(qtbot, opened):
    dialog = opened(LAG, NamedSystem("快", transfer_function([1], [1, 200])))
    assert dialog.period.placeholderText() == "自動：0.1"
    assert dialog._outcome.variables[0].system.sample_time == 0.1
    pick(qtbot, dialog, dialog.source, "快")
    assert dialog.period.placeholderText() == "自動：0.001"
    assert dialog._outcome.variables[0].system.sample_time == 0.001
    fill(qtbot, dialog, dialog.period, "0.004")
    assert dialog._outcome.variables[0].system.sample_time == 0.004


def test_hidden_field_does_not_matter(qtbot, opened):
    dialog = opened(LAG)
    pick(qtbot, dialog, dialog.method, BILINEAR.value)
    fill(qtbot, dialog, dialog.match, "abc")
    assert "abc" in dialog.message.text() and not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.method, HOLD.value)
    assert dialog.add_button.isEnabled()
    assert dialog.settings() == DiscretizeSettings(0.1)
    pick(qtbot, dialog, dialog.method, MATCHED.value)
    assert not dialog.match.isVisible() and dialog.add_button.isEnabled()


def test_discrete_system_is_explained_and_another_can_be_chosen(qtbot, opened):
    dialog = opened(DISCRETE, LAG)
    assert "已經是離散的" in dialog.message.text() and "選擇" in dialog.message.text()
    assert not dialog.add_button.isEnabled() and dialog.period.placeholderText() == ""
    pick(qtbot, dialog, dialog.source, "馬達")
    assert dialog.add_button.isEnabled()


def test_several_paths(qtbot, opened):
    dialog = opened(LAG, TWO, chosen=TWO)
    fill(qtbot, dialog, dialog.period, "0.05")
    pick(qtbot, dialog, dialog.element, "輸入 2 到輸出 2")  # 3 / (s + 5)
    (whole,) = dialog._outcome.variables
    assert whole.name == "T_離散" and whole.system.d.shape == (2, 2)
    assert named_rows(dialog._outcome, "穩態倍率")[0][:2] == ("0.6", "0.6")
    assert np.allclose(sorted(whole.system.poles.real), np.exp([-0.25, -0.05]))
    # 匹配極零點只換算選擇的一組
    pick(qtbot, dialog, dialog.method, MATCHED.value)
    (part,) = dialog._outcome.variables
    assert part.name == "T_2_2_離散" and part.system.d.shape == (1, 1)
    assert value_at(part.system, 0) == pytest.approx(0.6)
    assert "只換算選擇的路徑" in dialog.message.text()


# --- 結果 ---


@pytest.mark.parametrize("item", [LAG, LEAD, SPRING])
@pytest.mark.parametrize("method", list(Method))
def test_curves_and_marks_agree_with_direct_substitution(item, method):
    period = 0.05
    matched = 3.0 if method is BILINEAR else None
    outcome = analyse(item, DiscretizeSettings(period, method, matched))
    found = outcome.variables[0].system
    assert [c.title for c in outcome.charts] == ["倍率", "相位"]
    names = [t.name for t in outcome.charts[0].traces]
    assert names == [t.name for t in outcome.charts[1].traces]
    assert ("對準的頻率" in names) == (matched is not None)
    for name in names:
        size, phase = (trace(c, name) for c in outcome.charts)
        system = item.system if name == "原本" else found
        exact = np.array([value_at(system, w) for w in size.x])
        shown = 10 ** (size.y / 20) * np.exp(1j * np.radians(phase.y))
        assert np.array_equal(size.x, phase.x)
        assert np.allclose(shown, exact, rtol=1e-6, atol=1e-9 * abs(exact).max())
        assert size.x.max() <= math.pi / period
    if matched is not None:
        assert trace(outcome.charts[0], "對準的頻率").x == [3.0]
        assert value_at(found, 3.0) == pytest.approx(value_at(item.system, 3.0), rel=1e-9)
    if "相差 10%" in names:
        (w,) = trace(outcome.charts[0], "相差 10%").x
        error = abs(value_at(found, w) / value_at(item.system, w) - 1)
        assert error == pytest.approx(0.1, rel=1e-6)
        shown = named_rows(outcome, "相差不超過 10%")[0][1]
        assert float(shown.split(" ")[0]) == pytest.approx(w, rel=1e-5)


def test_marks_are_on_the_phase_curve():
    outcome = analyse(SPRING, DiscretizeSettings(0.05, BILINEAR, 3.0))
    curve = trace(outcome.charts[1], "離散化後")
    for name in ("相差 10%", "對準的頻率"):
        mark = trace(outcome.charts[1], name)
        near = np.interp(mark.x, curve.x, curve.y)
        assert mark.y == pytest.approx(near, abs=1)  # 不可相差 360 度


@pytest.mark.parametrize("method", list(Method))
def test_poles_are_paired_with_hand_calculation(method):
    period, matched = 0.1, 4.0 if method is BILINEAR else None
    item = NamedSystem("G", zero_pole_gain([-3], [0, -1 + 2j, -1 - 2j, -5], 2))
    outcome = analyse(item, DiscretizeSettings(period, method, matched))
    k = 4 / math.tan(0.2)

    def moved(p):
        return (k + p) / (k - p) if method is BILINEAR else np.exp(p * period)

    found = {row[0]: row[1:] for row in named_rows(outcome, "極點")}
    assert set(found) == {"0", "-1 ± 2j", "-5"}
    for text, pole in (("0", 0), ("-5", -5)):
        assert float(found[text][0]) == pytest.approx(moved(pole), rel=1e-5)
    real, imaginary = found["-1 ± 2j"][0].rstrip("j").split(" ± ")
    z = moved(-1 + 2j)
    assert [float(real), float(imaginary)] == pytest.approx([z.real, z.imag], rel=1e-5)
    assert found["0"][1] == "積分作用"
    count = float(found["-5"][1].split(" ")[1])
    assert count == pytest.approx(2 * math.pi / 0.5, rel=1e-2)


@pytest.mark.parametrize(("matched", "k"), [(None, 20.0), (25.0, 25 / math.tan(1.25))])
def test_fast_poles_are_paired_after_a_bilinear_conversion(matched, k):
    """取樣太慢時換算後的位置和 exp(sT) 相差很多，仍要對應到正確的極點。"""
    item = NamedSystem("G", zero_pole_gain([], [-30, -15], 450))
    outcome = analyse(item, DiscretizeSettings(0.1, BILINEAR, matched))
    found = {row[1]: float(row[2]) for row in outcome.rows if row[0] == "極點"}
    assert found["-30"] == pytest.approx((k - 30) / (k + 30), rel=1e-5)
    assert found["-15"] == pytest.approx((k - 15) / (k + 15), rel=1e-5)


def test_table_of_an_integrator_and_of_an_unstable_system():
    outcome = analyse(NamedSystem("G", transfer_function([-2], [1, 0])), DiscretizeSettings(0.1))
    assert named_rows(outcome, "穩定性") == [("臨界", "臨界", "")]
    assert named_rows(outcome, "穩態倍率")[0][:2] == ("-∞", "-∞")
    assert "沒有穩定" in named_rows(outcome, "穩態倍率")[0][2]
    outcome = analyse(NamedSystem("G", transfer_function([1], [1, -1])), DiscretizeSettings(0.1))
    assert named_rows(outcome, "穩定性") == [("不穩定", "不穩定", "")]
    outcome = analyse(NamedSystem("G", transfer_function([1], [1, 2, 1])), DiscretizeSettings(0.1))
    assert len(named_rows(outcome, "極點（重複 2 次）")) == 1
    assert "固定的輸入" in named_rows(outcome, "穩態倍率")[0][2]


def test_zeros_added_by_sampling():
    # 1/s²：T²/2 (z + 1) / (z - 1)²
    item = NamedSystem("G", transfer_function([1], [1, 0, 0]))
    ((before, after, text),) = named_rows(analyse(item, DiscretizeSettings(0.1)), "零點")
    assert (before, float(after)) == ("沒有", pytest.approx(-1)) and "增加零點" in text
    assert named_rows(analyse(LAG, DiscretizeSettings(0.1)), "零點") == []
    ((before, after, text),) = named_rows(analyse(LEAD, DiscretizeSettings(0.05, MATCHED)), "零點")
    assert before == "-1" and float(after) == pytest.approx(math.exp(-0.05), rel=1e-5)
    assert text == ""


def test_slow_sampling_is_reminded_and_gain_is_unchanged():
    outcome = analyse(SPRING, DiscretizeSettings(3.0))
    assert any("取樣太慢" in n for n in outcome.notes)
    assert any("超過 10%" in n for n in outcome.notes)
    only = analyse(NamedSystem("K", transfer_function([2], [1])), DiscretizeSettings(0.1))
    assert named_rows(only, "相差不超過 10%")[0][1] == "全部的頻率"
    assert only.notes == () and "相差 10%" not in [t.name for t in only.charts[0].traces]
    text = named_rows(outcome, "取樣頻率的一半")[0][1]
    assert float(text.split(" ")[0]) == pytest.approx(math.pi / 3, rel=1e-5)


def test_path_without_a_response_still_gives_the_system():
    outcome = analyse(TWO, DiscretizeSettings(0.02, place=(0, 1)))
    assert outcome.charts == () and outcome.rows and not outcome.problem
    assert any("沒有比較頻率響應" in n for n in outcome.notes)
    same_system(outcome.variables[0].system, discretize(TWO.system, 0.02).system)
    assert named_rows(outcome, "相差不超過 10%") == []


# --- 自動選擇的取樣週期 ---


def test_suggested_period_samples_the_fastest_pole_enough():
    for fastest in np.geomspace(1e-4, 1e6, 61):
        period = suggested_period(transfer_function([1], np.poly([-fastest, -fastest / 7])))
        count = 2 * math.pi / (fastest * period)
        assert 20 * (1 - 1e-9) <= count < 50 * (1 + 1e-9)
        assert f"{period:e}"[0] in "125" and float(f"{period:.0e}") == period
    assert suggested_period(SPRING.system) == 0.1  # 自然頻率 2 rad/s，最多 0.157 秒
    for system in (transfer_function([1], [1, 0]), transfer_function([2], [1]), DISCRETE.system):
        assert suggested_period(system) == 0.1


# --- 欄位的文字 ---


def test_numbers_and_wrong_text():
    assert read_number("取樣週期", " 1e-3 ", "秒", "0.05") == 0.001
    assert read_number("取樣週期", "  ", "秒", "0.05") is None
    for text, expected in (("abc", "abc"), ("inf", "不是有限"), ("0", "大於 0"), ("-1", "大於 0")):
        with pytest.raises(SettingsError) as caught:
            read_number("取樣週期", text, "秒", "0.05")
        assert expected in str(caught.value) and "秒" in caught.value.fix


def test_match_above_half_the_sampling_rate_is_explained():
    with pytest.raises(LabControlError, match="對準的頻率"):
        analyse(LAG, DiscretizeSettings(0.1, BILINEAR, 40.0))


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize(
    "settings", [(HOLD, None), (BILINEAR, None), (BILINEAR, 3.0), (MATCHED, None)]
)
@pytest.mark.parametrize(
    ("item", "place"),
    [
        (NamedSystem("discretize", LEAD.system), (0, 0)),  # 和函式的名稱相同
        (NamedSystem("found", TWO.system), (1, 1)),
        (NamedSystem("change", SPRING.system), (0, 0)),
    ],
)
def test_program_gives_the_same_result(settings, item, place, capsys):
    settings = DiscretizeSettings(0.07, *settings, place)
    known = {item.name: item.system}
    exec(program(item, settings), known)
    outcome = analyse(item, settings)
    (result,) = outcome.variables
    same_system(result.system, known[result.name])
    printed = capsys.readouterr().out
    shown = named_rows(outcome, "相差不超過 10%")[0][1]
    until = float(printed.strip().splitlines()[-1].split(" ")[-1])
    assert float(shown.split(" ")[0]) == pytest.approx(until, rel=1e-5)
