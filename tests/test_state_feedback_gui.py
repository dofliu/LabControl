"""狀態回授的對話框：以滑鼠與鍵盤設計並加入方塊圖，模擬的結果和手算比對。"""

import math

import numpy as np
import pytest
import scipy.linalg

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_from_blank import hand, recorded, window  # noqa: F401
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_place_system_gui import nodes
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.state_feedback_tool import (
    Command,
    Design,
    FeedbackSettings,
    Plane,
    analyse,
    output_choices,
    output_label,
    pole_count,
    program,
    read_poles,
    read_weight,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.state_feedback_dialog import StateFeedbackDialog

WEIGHTS, POLES = Design
GAIN, INTEGRAL = Command
S, Z = Plane
MASS = NamedSystem("滑車", state_space([[0, 1], [0, 0]], [0, 1], [1, 0]))  # 力到位置，1 kg
BOTH = NamedSystem("全部", state_space([[0, 1], [0, 0]], [0, 1], np.eye(2)))
LAG = NamedSystem("馬達", transfer_function([3], [1, 2]))  # 3 / (s + 2)
SAMPLED = NamedSystem("D", state_space(0.5, 1, 1, sample_time=0.1))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
G = 9.81
CART = NamedSystem(
    "倒單擺",
    state_space(
        [[0, 1, 0, 0], [0, 0, -0.2 * G, 0], [0, 0, 0, 1], [0, 0, 2 * G, 0]],
        [0, 1, 0, -2],
        [[1, 0, 0, 0], [0, 0, 1, 0]],
    ),
)


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, place=None):
        dialog = StateFeedbackDialog(items, chosen, place=place)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def trace(outcome, title, name):
    chart = next(c for c in outcome.charts if c.title == title)
    return next(t for t in chart.traces if t.name == name)


def value(outcome, name):
    return float(named_rows(outcome, name)[0][0])


def titles(outcome):
    return [c.title for c in outcome.charts]


def mass_weights(q1, q2, r):
    """雙積分器的 LQR，手算黎卡提方程式。"""
    k1 = math.sqrt(q1 / r)
    return k1, math.sqrt(2 * k1 + q2 / r)


# --- 完整的流程 ---


def test_designed_feedback_is_placed_connected_and_simulated(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
):
    """極點 -1、-2、-3：s³ + 6 s² + 11 s + 6，因此 K = [11, 6]、Ki = 6。"""
    hand.build(
        [
            ("步階", "命令", 0, 0, {"final_value": "2", "step_time": ("0.5", "s")}),
            ("示波器", "示波器", 5, 0, {"inputs": "2"}),
            ("常數", "多餘", 5, 4, {}),  # 讓放大的範圍足夠
        ],
        "",
    )
    hand.simulation(stop_time="6", step="0.005")
    window.show_workspace()
    space = window._workspace  # noqa: F811
    space.add_variables((MASS,))

    def act(dialog):
        assert dialog.element.isHidden()
        pick(qtbot, dialog, dialog.design, "極點的位置")
        pick(qtbot, dialog, dialog.command, "誤差的積分")
        assert "還沒有填寫極點" in dialog.message.text() and "3 個" in dialog.message.text()
        fill(qtbot, dialog, dialog.poles, "-1, -2, -3")
        table = [row[1] for row in rows(dialog)[:3]]
        assert [float(v) for v in table] == pytest.approx([11, 6, 6], rel=1e-5)
        click(qtbot, dialog.place_button)
        text = dialog.message.text()
        assert "加入「狀態回授」" in text and "上下限" in text and "y 接輸出 1" in text
        click(qtbot, dialog.add_button)

    during(qtbot, space.feedback_action, act)
    space.select({"滑車", "滑車_狀態輸出"})
    space.place_action.trigger()
    assert errors == []
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    params = nodes(window)["狀態回授"].params
    np.testing.assert_allclose(params["gain"], [[11, 6]], rtol=1e-12)
    np.testing.assert_allclose(params["integral_gain"], [[6]], rtol=1e-12)
    for link in (
        "命令>狀態回授.r",
        "滑車_狀態輸出>狀態回授.x",
        "滑車>狀態回授.y",
        "狀態回授.u>滑車_狀態輸出.u",
        "狀態回授.u>滑車.u",
        "滑車>示波器.u1",
        "狀態回授.u>示波器.u2",
    ):
        hand.connect(link)
    t, found = hand.run()
    since = np.maximum(t - 0.5, 0)
    fade = np.exp(-since)
    np.testing.assert_allclose(found["滑車"], 2 * (1 - fade) ** 3, atol=1e-6)
    # u 是位置的二次微分：(1 - e^-t)³ 微分兩次
    force = 2 * (-3 * fade + 12 * fade**2 - 9 * fade**3)
    np.testing.assert_allclose(found["狀態回授"], force, atol=1e-5)


def test_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((LAG, Variable("x", [1.0, 2.0]), MASS))
    space.select({"x", "滑車"})

    def act(dialog):
        assert dialog.source.currentText() == "滑車"
        fill(qtbot, dialog, dialog.state_weight, "4, 1")
        fill(qtbot, dialog, dialog.input_weight, "0.25")
        k1, k2 = mass_weights(4, 1, 0.25)
        table = [row[1] for row in rows(dialog)[:3]]
        assert [float(v) for v in table] == pytest.approx([k1, k2, k1], rel=1e-5)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.feedback_action, act)
    kept = {item.name: item for item in space.selected()}
    ends = ("狀態的增益", "命令的倍率", "狀態輸出", "閉迴路", "步階響應")
    assert set(kept) == {f"滑車_{end}" for end in ends}

    console = space.console
    space.console_action.setChecked(True)
    space.select({"滑車"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    items = []

    def listed():
        every = [console.names.item(i) for i in range(console.names.count())]
        items[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) in kept]
        return not console.busy and len(items) == len(kept)

    qtbot.waitUntil(listed, timeout=30_000)
    space.select(set(kept))
    space.remove_action.trigger()
    assert not any(name in space.workspace for name in kept)
    for item in items:
        item.setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: all(n in space.workspace for n in kept), timeout=30_000)
    for name, before in kept.items():
        same_item(before, space.workspace[name])
    assert space.shown == []


def same_item(before, after):
    if isinstance(before, NamedSystem):
        same_system(before.system, after.system)
        return
    assert np.array_equal(before.values, after.values)
    assert (before.time is None) == (after.time is None)
    assert before.time is None or np.array_equal(before.time, after.time)


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.feedback_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.feedback_action.associatedObjects()) >= 2


# --- 對話框 ---


def test_fields_follow_the_choice_and_hidden_errors_do_not_matter(qtbot, opened):
    dialog = opened(MASS, SAMPLED)
    names = ("plane", "poles", "state_weight", "input_weight", "integral_weight")

    def visible():
        return {name for name in names if getattr(dialog, name).isVisible()}

    assert visible() == {"state_weight", "input_weight"}
    pick(qtbot, dialog, dialog.command, "誤差的積分")
    assert visible() == {"state_weight", "input_weight", "integral_weight"}
    fill(qtbot, dialog, dialog.integral_weight, "abc")
    assert "abc" in dialog.message.text() and not dialog.place_button.isEnabled()
    pick(qtbot, dialog, dialog.command, "命令的倍率")
    assert dialog.settings() == FeedbackSettings()
    fill(qtbot, dialog, dialog.state_weight, "?")
    pick(qtbot, dialog, dialog.design, "極點的位置")
    fill(qtbot, dialog, dialog.poles, "-1±2j")
    assert visible() == {"poles"} and "共 2 個" in dialog.poles.toolTip()
    assert dialog.settings() == FeedbackSettings(POLES, (-1 + 2j, -1 - 2j))
    pick(qtbot, dialog, dialog.source, "D")
    assert visible() == {"plane", "poles"} and "共 1 個" in dialog.poles.toolTip()
    fill(qtbot, dialog, dialog.poles, "0.2")
    assert "不穩定" in dialog.message.text() and "極點的平面" in dialog.message.text()
    pick(qtbot, dialog, dialog.plane, "z 平面")
    assert dialog.settings() == FeedbackSettings(POLES, (0.2,))
    assert dialog._outcome.block[1]["gain"] == pytest.approx(np.array([[0.3]]))


def test_every_weight_is_used(qtbot, opened):
    dialog = opened(CART)
    assert dialog.element.isVisible() and dialog.element.currentText() == "輸出 1"
    pick(qtbot, dialog, dialog.command, "誤差的積分")
    fill(qtbot, dialog, dialog.state_weight, "25, 1, 100, 2")
    fill(qtbot, dialog, dialog.input_weight, "0.5")
    fill(qtbot, dialog, dialog.integral_weight, "3")
    # 以 SciPy 求解加上積分後的黎卡提方程式
    plant = CART.system
    a = np.block([[plant.a, np.zeros((4, 1))], [-plant.c[:1], np.zeros((1, 1))]])
    b = np.vstack([plant.b, [[0]]])
    p = scipy.linalg.solve_continuous_are(a, b, np.diag([25, 1, 100, 2, 3]), [[0.5]])
    whole = (b.T @ p / 0.5)[0]
    params = dialog._outcome.block[1]
    np.testing.assert_allclose(params["gain"], [whole[:4]], rtol=1e-8)
    np.testing.assert_allclose(params["integral_gain"], [[-whole[4]]], rtol=1e-8)
    pick(qtbot, dialog, dialog.element, "不跟隨命令")
    assert "輸入只有 1 個" in dialog.message.text() and not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.command, "命令的倍率")
    assert dialog.add_button.isEnabled() and "reference_gain" not in dialog._outcome.block[1]


def test_failure_shows_the_poles_and_has_no_python_names(qtbot, opened):
    hidden = NamedSystem("H", state_space([[-1, 0], [0, -2]], [0, 1], [1, 1]))
    placed = []
    dialog = opened(hidden, MASS, place=lambda *block: placed.append(block) or "好")
    assert dialog.place_button.isEnabled()  # 會自行衰減，LQR 仍可使用
    pick(qtbot, dialog, dialog.design, "極點的位置")
    fill(qtbot, dialog, dialog.poles, "-3, -4")
    text = dialog.message.text()
    assert "輸入無法改變極點 -1" in text and "改用 LQR" in text and "minimal" not in text
    assert titles(dialog._outcome) == ["極點"]
    assert not dialog.add_button.isEnabled() and not dialog.place_button.isEnabled()
    dialog.place_block()
    assert placed == []
    pick(qtbot, dialog, dialog.source, "滑車")
    click(qtbot, dialog.place_button)
    assert placed[0][0] == "labcontrol.control.state_feedback"
    np.testing.assert_allclose(placed[0][1]["gain"], [[12, 7]], rtol=1e-12)
    np.testing.assert_allclose(placed[0][1]["reference_gain"], [[12]], rtol=1e-12)
    assert "y 接" not in dialog.message.text()  # 沒有積分時沒有這個輸入


def test_every_tracked_output_is_listed_after_placing(qtbot, opened):
    dialog = opened(TWO, place=lambda *block: "好")
    pick(qtbot, dialog, dialog.command, "誤差的積分")
    click(qtbot, dialog.place_button)
    assert "y 接輸出 1、2" in dialog.message.text()
    pick(qtbot, dialog, dialog.element, "輸出 2")
    click(qtbot, dialog.place_button)
    assert "y 接輸出 2。" in dialog.message.text()


def test_static_system_is_explained(opened):
    dialog = opened(NamedSystem("K", transfer_function([2], [1])))
    assert "沒有狀態" in dialog.message.text() and not dialog.add_button.isEnabled()


def test_place_button_needs_a_diagram(opened):
    assert not opened(MASS).place_button.isVisible()


# --- 欄位的文字 ---


def test_output_choices_put_the_usual_one_first():
    def labels(system):
        return [output_label(system, chosen) for chosen in output_choices(system)]

    assert labels(MASS.system) == ["全部的輸出"]
    assert labels(TWO.system) == ["全部的輸出", "輸出 1", "輸出 2"]
    assert labels(CART.system) == ["輸出 1", "輸出 2", "不跟隨命令"]
    three = state_space(-np.eye(3), np.eye(3)[:, :2], np.eye(3))
    assert labels(three)[3:] == ["輸出 1、2", "輸出 1、3", "輸出 2、3", "不跟隨命令"]
    many = state_space(-np.eye(20), np.eye(20)[:, :10], np.eye(20))
    assert len(output_choices(many)) < 100


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("-1, -2", [-1, -2]),
        ("－1、－2", [-1, -2]),
        ("-1 -2", [-1, -2]),
        ("-1 ± 2j", [-1 + 2j, -1 - 2j]),
        ("-1±2i", [-1 + 2j, -1 - 2j]),
        ("-1 + 2j, -1 - 2j", [-1 + 2j, -1 - 2j]),
        ("-1.5e1 + 2e-1j; -15-0.2j", [-15 + 0.2j, -15 - 0.2j]),
        ("± 2j", [2j, -2j]),
    ],
)
def test_poles_are_read(text, wanted):
    assert read_poles(text, 2, None, S) == tuple(wanted)
    assert read_poles(text, 2, 0.1, Z) == tuple(wanted)


def test_poles_in_the_s_plane_are_converted():
    found = read_poles("-1±2j, -3", 3, 0.1, S)
    size = math.exp(-0.1)
    wanted = [
        size * complex(math.cos(0.2), math.sin(0.2)),
        size * complex(math.cos(0.2), -math.sin(0.2)),
        math.exp(-0.3),
    ]
    assert found == pytest.approx(wanted, rel=1e-14)
    assert found[0] == found[1].conjugate()


@pytest.mark.parametrize(
    ("text", "period", "message"),
    [
        ("", None, "還沒有填寫極點"),
        ("-1", None, "填入 1 個極點，應為 2 個"),
        ("-1, abc", None, "「abc」不是有限的數字"),
        ("-1, nan", None, "「nan」不是有限的數字"),
        ("-1, 0.5", 0.1, "s 平面的極點 0.5 不穩定"),
        ("-1±40j", 0.1, "31.4159 rad/s"),  # π / 0.1
    ],
)
def test_wrong_poles_say_why(text, period, message):
    with pytest.raises(SettingsError, match=message):
        read_poles(text, 2, period, S)


def test_weights_are_numbers_diagonals_or_matrices():
    assert read_weight("Q", " ") == 1 and read_weight("Q", "0.5") == 0.5
    assert read_weight("Q", "1, 2") == [1, 2]
    assert read_weight("Q", "1, 2; 3, 4") == [[1, 2], [3, 4]]
    with pytest.raises(LabControlError, match="狀態的權重"):
        read_weight("狀態的權重 Q", "1, x")


def test_each_integral_needs_one_more_pole():
    assert pole_count(CART.system, FeedbackSettings()) == 4
    assert pole_count(CART.system, FeedbackSettings(command=INTEGRAL, tracked=(1,))) == 5
    assert pole_count(TWO.system, FeedbackSettings(command=INTEGRAL)) == 4


# --- 結果 ---


def test_table_and_curves_match_the_hand_calculation():
    """極點 -2 ± 2j：K = [8, 4]、N = 8，y = 1 - e^-2t (cos 2t + sin 2t)。"""
    outcome = analyse(MASS, FeedbackSettings(POLES, (-2 + 2j, -2 - 2j)))
    gains = [float(row[0]) for row in named_rows(outcome, "狀態的增益")]
    assert gains == pytest.approx([8, 4]) and value(outcome, "命令的倍率") == pytest.approx(8)
    ((pole, unit, text),) = named_rows(outcome, "閉迴路的極點")
    assert (pole, unit) == ("-2 ± 2j", "rad/s")
    assert "0.5 s" in text and "2.82843 rad/s" in text and "0.707107" in text
    line = trace(outcome, "步階響應", "輸出")
    fade, w = np.exp(-2 * line.x), 2 * line.x
    np.testing.assert_allclose(line.y, 1 - fade * (np.cos(w) + np.sin(w)), atol=1e-9)
    assert value(outcome, "超越量") == pytest.approx(100 * math.exp(-math.pi), rel=1e-5)
    force = trace(outcome, "控制器的輸出", "控制器的輸出")
    np.testing.assert_allclose(force.y, 8 * fade * (np.cos(w) - np.sin(w)), atol=1e-8)
    assert value(outcome, "控制器一開始的輸出") == pytest.approx(8)
    assert value(outcome, "控制器最大的輸出") == pytest.approx(8)
    # 固定的力 1 使位置偏移 1 / k1
    assert value(outcome, "干擾的影響") == pytest.approx(1 / 8, rel=1e-5)
    assert named_rows(outcome, "穩態誤差") == [("0", "", "命令 1 減去最終值")]
    # 開迴路 (4 s + 8) / s²
    size = trace(outcome, "開迴路的倍率", "倍率")
    angle = trace(outcome, "開迴路的相位", "相位")
    drawn = 10 ** (size.y / 20) * np.exp(1j * np.radians(angle.y))
    np.testing.assert_allclose(drawn, (4j * size.x + 8) / (1j * size.x) ** 2, rtol=1e-6)
    crossover = math.sqrt(8 + math.sqrt(128))
    margin = math.degrees(math.atan(crossover / 2))
    assert value(outcome, "相位裕度") == pytest.approx(margin, rel=1e-5)
    assert value(outcome, "延遲裕度") == pytest.approx(math.radians(margin) / crossover, rel=1e-5)
    assert named_rows(outcome, "增益裕度")[0][0] == "∞"
    assert np.array_equal(trace(outcome, "極點", "原本的極點").x, [0, 0])
    np.testing.assert_allclose(trace(outcome, "極點", "閉迴路的極點").x, [-2, -2])


def test_integral_removes_the_effect_of_the_disturbance():
    outcome = analyse(MASS, FeedbackSettings(POLES, (-1, -2, -3), command=INTEGRAL))
    assert value(outcome, "積分的增益") == pytest.approx(6)
    assert named_rows(outcome, "干擾的影響")[0][0] == "0"
    assert value(outcome, "控制器一開始的輸出") == 0
    line = trace(outcome, "步階響應", "輸出")
    np.testing.assert_allclose(line.y, (1 - np.exp(-line.x)) ** 3, atol=1e-9)
    assert outcome.block[1]["command"] == "integral"


def test_discrete_curves_hold_between_samples():
    """x[k+1] = 0.5 x + u，極點 0.2：K = 0.3、N = 0.8，y[k] = 1 - 0.2^k。"""
    outcome = analyse(SAMPLED, FeedbackSettings(POLES, (0.2,)))
    assert value(outcome, "狀態的增益") == pytest.approx(0.3)
    assert value(outcome, "取樣週期") == 0.1
    assert named_rows(outcome, "閉迴路的極點")[0][:2] == ("0.2", "")
    line = trace(outcome, "步階響應", "輸出")
    assert np.array_equal(line.x[1::2], line.x[2::2]) and np.array_equal(
        line.y[::2][:-1], line.y[1::2]
    )
    k = np.rint(line.x[::2] / 0.1)
    np.testing.assert_allclose(line.y[::2], 1 - 0.2**k, atol=1e-12)
    params = outcome.block[1]
    assert params["timing"] == "discrete" and params["period"] == 0.1
    assert "穩定的界線（單位圓）" in [t.name for t in outcome.charts[-3].traces]


def test_period_with_rounding_is_tidied_in_the_block():
    item = NamedSystem("D", state_space(0.5, 1, 1, sample_time=0.1 * (1 + 1e-9)))
    assert analyse(item, FeedbackSettings()).block[1]["period"] == 0.1


def test_several_commands_have_their_own_charts():
    outcome = analyse(TWO, FeedbackSettings())
    assert titles(outcome) == [
        "步階響應（命令 1）",
        "控制器的輸出（命令 1）",
        "步階響應（命令 2）",
        "控制器的輸出（命令 2）",
        "極點",
    ]
    # 對角線的受控體：k = -a + √(a² + 1)
    k = [math.sqrt(2) - 1, math.sqrt(26) - 5]
    gains = [float(row[0]) for row in named_rows(outcome, "狀態的增益")]
    assert gains == pytest.approx([k[0], 0, 0, k[1]], rel=1e-5, abs=1e-12)
    assert [row[2] for row in named_rows(outcome, "狀態的增益")][:2] == [
        "輸入 1，狀態 1",
        "輸入 1，狀態 2",
    ]
    # 命令 2 改變時，狀態 1 不變、狀態 2 停在 1/3；輸出 2 = 3 x2
    first = trace(outcome, "步階響應（命令 2）", "輸出 2")
    p = math.sqrt(26)
    np.testing.assert_allclose(first.y, 1 - np.exp(-p * first.x), atol=1e-9)
    assert abs(trace(outcome, "步階響應（命令 2）", "輸出 1").y).max() < 1e-12
    # u2 = 5 x2 + x2'，x2 = (1 - e^-pt) / 3
    force = trace(outcome, "控制器的輸出（命令 2）", "控制器的輸出 2")
    np.testing.assert_allclose(force.y, (5 + (p - 5) * np.exp(-p * force.x)) / 3, atol=1e-9)
    name = "控制器一開始的輸出（命令 2，輸入 2）"
    assert value(outcome, name) == pytest.approx(p / 3, rel=1e-5)
    assert named_rows(outcome, "控制器最大的輸出（命令 2，輸入 1）")[0][0] == "0"
    # 命令 1：x1 = 1，輸出 2 停在 0，因此 x2 = -2/3
    name = "控制器一開始的輸出（命令 1，輸入 2）"
    assert value(outcome, name) == pytest.approx(-2 * p / 3, rel=1e-5)
    # 干擾 1 使 x1 偏移 1/√2；輸出 2 = 2 x1 + 3 x2
    assert value(outcome, "干擾的影響（輸出 2，輸入 1）") == pytest.approx(math.sqrt(2), rel=1e-5)
    assert value(outcome, "干擾的影響（輸出 2，輸入 2）") == pytest.approx(3 / p, rel=1e-5)
    assert named_rows(outcome, "輸出 2：最終值")[0][0] == "1"
    assert any("沒有單一的裕度" in n for n in outcome.notes)
    assert not any(v.name.endswith("步階響應") for v in outcome.variables)


def test_only_the_chosen_output_of_several_follows():
    outcome = analyse(TWO, FeedbackSettings(tracked=(1,)))
    assert [t.name for t in outcome.charts[0].traces][:1] == ["輸出 2"]
    assert titles(outcome)[1] == "其他的輸出"
    assert [t.name for t in outcome.charts[1].traces] == ["輸出 1"]
    step = outcome.variables[-1]
    assert step.name == "T_步階響應" and "輸出 2" in step.note
    assert np.array_equal(step.values, trace(outcome, "步階響應", "輸出 2").y)
    assert [r[0] for r in outcome.rows if r[0].startswith("干擾")] == [
        "干擾的影響（輸入 1）",
        "干擾的影響（輸入 2）",
    ]


def test_without_a_command_only_the_feedback_is_found():
    speed = NamedSystem("速度", state_space([[0, 1], [0, 0]], [0, 1], [0, 1]))
    outcome = analyse(speed, FeedbackSettings())
    assert any("沒有計算命令的倍率" in n for n in outcome.notes)
    assert titles(outcome) == ["極點", "開迴路的倍率", "開迴路的相位"]
    names = [v.name for v in outcome.variables]
    assert names == ["速度_狀態的增益", "速度_狀態輸出", "速度_閉迴路"]
    assert "干擾" in outcome.variables[-1].note
    # 由干擾到速度：s / (s² + √3 s + 1)
    closed = outcome.variables[-1].system
    assert closed.evaluate(2j)[0, 0] == pytest.approx(2j / (-4 + 2j * math.sqrt(3) + 1))
    assert not named_rows(outcome, "干擾的影響")
    outcome = analyse(speed, FeedbackSettings(tracked=(0,)))
    assert "頻率 0 有零點" in outcome.problem and "tracked" not in outcome.problem


def test_state_output_is_only_added_when_needed():
    assert "全部_狀態輸出" not in [v.name for v in analyse(BOTH, FeedbackSettings()).variables]
    outcome = analyse(MASS, FeedbackSettings())
    states = next(v for v in outcome.variables if v.name == "滑車_狀態輸出").system
    np.testing.assert_array_equal(states.c, np.eye(2))
    assert not states.d.any() and states.sample_time is None
    np.testing.assert_array_equal(states.a, MASS.system.a)
    assert any("滑車_狀態輸出" in n for n in outcome.notes)
    direct = NamedSystem("直通", state_space(-1, 1, 1, 2))  # 輸出是 x + 2 u，不是狀態
    assert "直通_狀態輸出" in [v.name for v in analyse(direct, FeedbackSettings()).variables]


def test_zero_gain_has_no_margins():
    outcome = analyse(LAG, FeedbackSettings(state_weight=0))
    assert any("增益全部是 0" in n for n in outcome.notes)
    assert titles(outcome) == ["步階響應", "控制器的輸出", "極點"]
    assert not named_rows(outcome, "相位裕度")


def test_gains_remain_when_the_metrics_or_margins_cannot_be_calculated():
    outcome = analyse(MASS, FeedbackSettings(POLES, (-1e-7 + 1j, -1e-7 - 1j)))
    assert value(outcome, "狀態的增益") == pytest.approx(1) and outcome.block is not None
    assert any("沒有輸出 1 的響應指標" in n for n in outcome.notes)
    assert any("只有一部分的時間" in n for n in outcome.notes)
    assert not named_rows(outcome, "最終值")
    assert [t.name for t in outcome.charts[0].traces] == ["輸出"]
    wide = state_space(-np.diag([1e-7, 1, 1e7]), [1, 1, 1], [1, 1, 1])
    outcome = analyse(NamedSystem("寬", wide), FeedbackSettings())
    assert any("不能計算裕度" in n for n in outcome.notes) and outcome.block is not None
    assert titles(outcome) == ["步階響應", "控制器的輸出", "極點"]


def test_large_gain_matrices_are_not_listed_one_by_one():
    n = 25
    item = NamedSystem("大", state_space(-np.eye(n), np.eye(n)[:, :2], np.eye(n)[:2]))
    outcome = analyse(item, FeedbackSettings())
    assert named_rows(outcome, "狀態的增益")[0][0] == "2×25 的矩陣"


def test_block_with_the_design_gives_the_drawn_response():
    """離散且有兩個輸入的積分控制：模組的模擬和圖中的步階響應相同。"""
    sampled = NamedSystem("T", discretize(TWO.system, 0.05).system)
    settings = FeedbackSettings(command=INTEGRAL, integral_weight=[4, 9])
    outcome = analyse(sampled, settings)
    model = Model(load_library())
    kind, params = outcome.block
    command = model.add("labcontrol.sources.constant", None, {"value": [1.0, 0.0]})
    control = model.add(kind, None, params)
    parts = {name: getattr(sampled.system, name) for name in "abd"} | {"period": 0.05}
    states = {**parts, "c": np.eye(2), "d": np.zeros((2, 2))}
    plant = model.add("labcontrol.discrete.state_space", None, states)
    output = model.add("labcontrol.discrete.state_space", None, {**parts, "c": sampled.system.c})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((command, "y"), (control, "r"))
    model.connect((plant, "y"), (control, "x"))
    model.connect((output, "y"), (control, "y"))
    model.connect((control, "u"), (plant, "u"))
    model.connect((control, "u"), (output, "u"))
    model.connect((output, "y"), (scope, "u1"))
    with Simulation(compile_model(model), "0.05") as simulation:
        simulation.run(3.0)
        record = simulation.result["示波器"]
    for i in range(2):
        line = trace(outcome, "步階響應（命令 1）", f"輸出 {i + 1}")
        count = min(len(record.time), len(line.x) // 2)
        found = np.asarray(record.series[0].values)[:count, i]
        np.testing.assert_allclose(found, line.y[::2][:count], atol=1e-10)


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize(
    ("item", "settings"),
    [
        (NamedSystem("lqr", MASS.system), FeedbackSettings()),
        (NamedSystem("found", LAG.system), FeedbackSettings(state_weight=[3], input_weight=0.1)),
        (NamedSystem("output", CART.system), FeedbackSettings(tracked=(0,))),
        (CART, FeedbackSettings()),  # 不跟隨命令
        (
            CART,
            FeedbackSettings(POLES, (-2, -3, -1 + 1j, -1 - 1j, -4), command=INTEGRAL, tracked=(0,)),
        ),
        (TWO, FeedbackSettings(state_weight=[[2, 1], [1, 3]], command=INTEGRAL)),
        (TWO, FeedbackSettings(tracked=(1,))),
        (BOTH, FeedbackSettings(tracked=(0,))),
        (SAMPLED, FeedbackSettings(POLES, (0.3,))),
    ],
)
def test_program_gives_the_same_result(item, settings, capsys):
    known = {item.name: item.system}
    exec(program(item, settings), known)
    outcome = analyse(item, settings)
    assert not outcome.problem
    for kept in outcome.variables:
        made = known[kept.name]
        same_item(kept, made if isinstance(made, Variable) else NamedSystem(kept.name, made))
    kept = {v.name for v in outcome.variables}
    extra = {n for n in known if n.startswith(f"{item.name}_") and not n.endswith("_")} - kept
    assert not extra
    assert "閉迴路的極點" in capsys.readouterr().out
