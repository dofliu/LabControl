"""狀態估計的對話框：以滑鼠與鍵盤設計、和狀態回授組合並加入方塊圖，模擬的結果和手算比對。"""

import math

import numpy as np
import pytest
import scipy.linalg

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_from_blank import hand, recorded, window  # noqa: F401
from test_main_window import errors  # noqa: F401
from test_place_system_gui import nodes
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_state_feedback_gui import CART, MASS, TWO, same_item, titles, trace, value
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.estimation import kalman, output_feedback, place_observer
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.statefeedback import feedback_with_gain, lqr, place_poles
from labcontrol.analysis.systems import LinearSystemError, state_space, transfer_function
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.estimation_tool import (
    Design,
    Entry,
    EstimationSettings,
    analyse,
    feedback_choices,
    integral_choices,
    measured_choices,
    measured_label,
    program,
    tracked_choices,
    usual_feedback,
    usual_integral,
)
from labcontrol.apps.state_feedback_tool import Command, FeedbackSettings
from labcontrol.apps.state_feedback_tool import analyse as design_feedback
from labcontrol.blocks.control import add_estimator
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.gui.estimation_dialog import EstimationDialog

NOISE, POLES = Design
INPUT, STATES = Entry
SLOW = NamedSystem("D", state_space(0.5, 1, 1, sample_time=0.1))
DIRECT = NamedSystem("直通", state_space(0.5, 1, 1, 2, sample_time=0.1))
DIGITAL = NamedSystem("擺", discretize(CART.system, 0.01).system)
GAIN = Variable("滑車_狀態的增益", [[2.0, 3.0]])  # 極點 -1、-2


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, place=None, variables=()):
        dialog = EstimationDialog(items, chosen, place=place, variables=variables)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def disturbed(t):
    """滑車的極點是 -1、-2，估計誤差的極點是 -4、-5，固定的力 1 由時刻 0 開始。

    x = (s² + 12 s + 49) / ((s + 1)(s + 2)(s + 4)(s + 5)) × 1/s，以部分分式展開。
    """
    poles = [-1, -2, -4, -5]
    total = np.full_like(t, 49 / 40)
    for p in poles:
        below = p * math.prod(p - q for q in poles if q != p)
        total += (p * p + 12 * p + 49) / below * np.exp(p * t)
    return total


# --- 完整的流程 ---


def test_designed_estimator_is_placed_connected_and_simulated(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
):
    """只量測位置：K = [2, 3]，L = [9, 20]；估計器不知道干擾，位置和手算相同。"""
    hand.build(
        [
            ("常數", "命令", 0, 0, {"value": "0"}),
            ("步階", "干擾", 0, 2, {"final_value": "1", "step_time": ("0.5", "s")}),
            ("加減", "合力", 3, 2, {"signs": "++"}),
            ("示波器", "示波器", 6, 0, {}),
            ("常數", "多餘", 6, 5, {}),  # 讓放大的範圍足夠
        ],
        "",
    )
    hand.simulation(stop_time="6", step="0.005")
    window.show_workspace()
    space = window._workspace  # noqa: F811
    space.add_variables((MASS,))

    def regulate(dialog):
        pick(qtbot, dialog, dialog.design, "極點的位置")
        fill(qtbot, dialog, dialog.poles, "-1, -2")
        click(qtbot, dialog.place_button)
        click(qtbot, dialog.add_button)

    def estimate(dialog):
        assert dialog.feedback.currentText() == "滑車_狀態的增益"
        assert dialog.integral.currentText() == "沒有積分"
        pick(qtbot, dialog, dialog.design, "極點的位置")
        fill(qtbot, dialog, dialog.poles, "-4, -5")
        assert [float(row[1]) for row in rows(dialog)[:2]] == pytest.approx([9, 20])
        click(qtbot, dialog.place_button)
        text = dialog.message.text()
        assert "加入「狀態估計」" in text and "y 接受控體的輸出" in text and "限制之後" in text
        click(qtbot, dialog.add_button)

    space.select({"滑車"})
    during(qtbot, space.feedback_action, regulate)
    space.select({"滑車"})
    during(qtbot, space.estimation_action, estimate)
    space.select({"滑車"})
    space.place_action.trigger()
    assert errors == []
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    np.testing.assert_allclose(nodes(window)["狀態估計"].params["gain"], [[9], [20]], rtol=1e-12)
    for link in (
        "命令>狀態回授.r",
        "狀態估計.x>狀態回授.x",
        "狀態回授.u>合力.u1",
        "干擾>合力.u2",
        "合力>滑車.u",
        "滑車>狀態估計.y",
        "狀態回授.u>狀態估計.u",
        "滑車>示波器.u1",
    ):
        hand.connect(link)
    t, found = hand.run()
    np.testing.assert_allclose(found["滑車"], disturbed(np.maximum(t - 0.5, 0)), atol=1e-6)


def test_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((SLOW, MASS, GAIN))
    space.select({"滑車"})

    def act(dialog):
        assert dialog.source.currentText() == "滑車"
        fill(qtbot, dialog, dialog.process_noise, "4")
        fill(qtbot, dialog, dialog.measurement_noise, "0.25")
        # 雙積分器：L = [√(2 w), w]，w = √(Q / R)
        assert [float(r[1]) for r in rows(dialog)[:2]] == pytest.approx([math.sqrt(8), 4], rel=1e-5)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.estimation_action, act)
    kept = {item.name: item for item in space.selected()}
    assert set(kept) == {f"滑車_{end}" for end in ("估計的增益", "狀態估計", "估計回授的開迴路")}

    console = space.console
    space.console_action.setChecked(True)
    space.select({"滑車", GAIN.name})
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


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.estimation_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.estimation_action.associatedObjects()) >= 2
    keys = [a.shortcut().toString() for a in space.findChildren(type(space.estimation_action))]
    assert keys.count(space.estimation_action.shortcut().toString()) == 1


# --- 對話框 ---


def test_fields_follow_the_choice_and_hidden_errors_do_not_matter(qtbot, opened):
    dialog = opened(MASS, SLOW)
    names = ("entry", "process_noise", "measurement_noise", "plane", "poles", "current")
    names += ("feedback", "integral", "tracked", "element")
    noise = {"entry", "process_noise", "measurement_noise"}

    def visible():
        return {name for name in names if getattr(dialog, name).isVisible()}

    assert visible() == noise and "頻譜密度" in dialog.process_noise.toolTip()
    assert "只是起點" in dialog.message.text()
    fill(qtbot, dialog, dialog.process_noise, "abc")
    assert "abc" in dialog.message.text() and not dialog.place_button.isEnabled()
    pick(qtbot, dialog, dialog.design, "極點的位置")
    assert visible() == {"poles"} and "共 2 個" in dialog.poles.toolTip()
    assert "還沒有填寫極點" in dialog.message.text()
    fill(qtbot, dialog, dialog.poles, "-1±2j")
    assert dialog.settings().poles == (-1 + 2j, -1 - 2j) and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.source, "D")
    assert visible() == {"plane", "poles", "current"} and "共 1 個" in dialog.poles.toolTip()
    fill(qtbot, dialog, dialog.poles, "0.2")
    assert "不穩定" in dialog.message.text()
    pick(qtbot, dialog, dialog.plane, "z 平面")
    # 使用這一次的量測：0.5 (1 - M) = 0.2；不使用時 0.5 - L = 0.2
    assert dialog._outcome.block[1]["gain"] == pytest.approx(np.array([[0.6]]))
    dialog.current.click()
    settled(qtbot, dialog)
    params = dialog._outcome.block[1]
    assert params["gain"] == pytest.approx(np.array([[0.3]])) and params["current"] is False
    pick(qtbot, dialog, dialog.design, "雜訊（卡爾曼濾波）")
    fill(qtbot, dialog, dialog.process_noise, "2")
    assert visible() == noise | {"current"} and "每次取樣" in dialog.process_noise.toolTip()


def test_noise_fields_reach_the_design(qtbot, opened):
    dialog = opened(CART)
    pick(qtbot, dialog, dialog.entry, "每個狀態")
    fill(qtbot, dialog, dialog.process_noise, "1, 2, 3, 4")
    fill(qtbot, dialog, dialog.measurement_noise, "0.1, 0.2")
    a, c, q, r = CART.system.a, CART.system.c, np.diag([1.0, 2, 3, 4]), np.diag([0.1, 0.2])
    p = scipy.linalg.solve_continuous_are(a.T, c.T, q, r)
    gain = p @ c.T @ np.linalg.inv(r)
    np.testing.assert_allclose(dialog._outcome.block[1]["gain"], gain, rtol=1e-7)
    shown = [float(row[0]) for row in named_rows(dialog._outcome, "估計誤差的標準差")]
    assert shown == pytest.approx(np.sqrt(np.diag(p)), rel=1e-5)
    pick(qtbot, dialog, dialog.entry, "和輸入相同")
    assert "4×4，應為 1×1" in dialog.message.text()
    fill(qtbot, dialog, dialog.process_noise, "7")
    b = CART.system.b
    p = scipy.linalg.solve_continuous_are(a.T, c.T, 7 * b @ b.T, r)
    gain = p @ c.T @ np.linalg.inv(r)
    np.testing.assert_allclose(dialog._outcome.block[1]["gain"], gain, rtol=1e-6)


def test_measured_outputs_are_chosen_and_explained_after_placing(qtbot, opened):
    three = NamedSystem("三", state_space(-np.eye(3), np.ones((3, 1)), np.eye(3)))
    placed = []
    dialog = opened(three, place=lambda *block: placed.append(block) or "好")
    assert dialog.element.isVisible() and dialog.element.currentText() == "全部的輸出"
    click(qtbot, dialog.place_button)
    assert "y 接受控體的輸出" in dialog.message.text() and "分解" not in dialog.message.text()
    pick(qtbot, dialog, dialog.element, "輸出 3")
    click(qtbot, dialog.place_button)
    assert "y 只接輸出 3，須先以「分解」取出；" in dialog.message.text()
    pick(qtbot, dialog, dialog.element, "輸出 1、3")
    click(qtbot, dialog.place_button)
    assert "合併" in dialog.message.text()
    assert placed[0][0] == "labcontrol.control.state_estimator"
    np.testing.assert_array_equal(placed[1][1]["c"], [[0, 0, 1]])
    np.testing.assert_array_equal(placed[2][1]["c"], [[1, 0, 0], [0, 0, 1]])
    assert not opened(three).place_button.isVisible()


def test_feedback_and_its_integral_are_found_in_the_workspace(qtbot, opened):
    control = lqr(DIGITAL.system, [25, 0, 100, 0], 0.01, tracked=0, integral_weight=50)
    variables = [
        Variable("擺_狀態的增益", 2 * control.gain),
        Variable("擺_命令的倍率", [[1.0]]),
        Variable("擺_狀態的增益_2", control.gain),
        Variable("擺_積分的增益_2", control.integral_gain),
        GAIN,
    ]
    dialog = opened(DIGITAL, MASS, variables=variables)
    assert dialog.feedback.currentText() == "擺_狀態的增益_2"
    assert dialog.integral.currentText() == "擺_積分的增益_2" and dialog.integral.isVisible()
    assert dialog.tracked.isVisible() and dialog.tracked.currentText() == "輸出 1"
    fill(qtbot, dialog, dialog.measurement_noise, "1e-6, 2.5e-5")
    system = DIGITAL.system
    whole = output_feedback(control, kalman(system, 1, [1e-6, 2.5e-5], noise_input=system.b))
    outcome = dialog._outcome
    assert value(outcome, "相位裕度") == pytest.approx(whole.margins.phase_margin, rel=1e-5)
    alone = value(outcome, "相位裕度（直接使用狀態）")
    assert alone == pytest.approx(control.margins.phase_margin, rel=1e-5)
    assert named_rows(outcome, "干擾的影響（輸出 1）")[0][0] == "0"
    assert named_rows(outcome, "干擾的影響（輸出 2）")[0][0] == "0"  # 不顯示捨入誤差
    pick(qtbot, dialog, dialog.tracked, "輸出 2")
    assert (
        "不能和狀態回授組合" in dialog.message.text() and "頻率 0 有零點" in dialog.message.text()
    )
    assert not dialog.place_button.isEnabled() and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.tracked, "輸出 1")
    pick(qtbot, dialog, dialog.element, "輸出 2")
    fill(qtbot, dialog, dialog.measurement_noise, "2.5e-5")
    assert "看不到極點" in dialog.message.text()  # 只由角度看不到位置
    pick(qtbot, dialog, dialog.feedback, "不組合")
    assert not dialog.integral.isVisible() and not dialog.tracked.isVisible()
    assert dialog.settings().integral is None
    pick(qtbot, dialog, dialog.source, "滑車")
    assert dialog.feedback.currentText() == "滑車_狀態的增益"
    pick(qtbot, dialog, dialog.feedback, "不組合")
    assert titles(dialog._outcome) == ["估計的誤差", "極點"]


def test_failure_shows_the_poles_and_has_no_python_names(qtbot, opened):
    speed = NamedSystem("速度", state_space([[0, 1], [0, 0]], [0, 1], [0, 1]))
    dialog = opened(speed)
    text = dialog.message.text()
    assert "看不到極點 0" in text and "增加量測" in text
    assert titles(dialog._outcome) == ["極點"]
    assert not dialog.add_button.isEnabled() and not dialog.place_button.isEnabled()
    hidden = NamedSystem("H", state_space([[-1, 0], [0, -2]], [1, 1], [0, 1]))
    outcome = analyse(hidden, EstimationSettings(POLES, (-3, -4)))
    assert "卡爾曼濾波" in outcome.problem
    still = NamedSystem("S", state_space([[0, 0], [0, -1]], [0, 1], np.eye(2)))
    other = analyse(still, EstimationSettings()).problem
    assert "干擾不影響極點 0" in other
    for text in (outcome.problem, other):
        assert not any(word in text for word in ("kalman", "minimal", "process_noise"))
    static = opened(NamedSystem("K", transfer_function([2], [1])))
    assert "沒有狀態" in static.message.text()


# --- 選單的內容 ---


def test_measured_choices():
    labels = [measured_label(c) for c in measured_choices(state_space(-1, 1, np.ones((3, 1))))]
    assert labels[:5] == ["全部的輸出", "輸出 1", "輸出 2", "輸出 3", "輸出 1、2"]
    assert len(labels) == 7 and measured_choices(MASS.system) == [None]
    assert len(measured_choices(state_space(-1, 1, np.ones((20, 1))))) < 100


def test_only_variables_of_the_right_size_are_gains():
    good = [GAIN, Variable("v", [1.0, 2.0])]
    bad = [
        Variable("一行", [[1.0], [2.0]]),
        Variable("時間", [[1.0, 2.0]], time=[0.0]),
        Variable("缺值", [1.0, math.nan]),
        Variable("布林", [True, False]),
    ]
    assert feedback_choices(MASS.system, [*bad, *good]) == good
    one, square = Variable("k", 3.0), Variable("m", np.eye(2))
    assert integral_choices(MASS.system, [*bad, *good, one]) == [one]
    assert integral_choices(TWO.system, [*good, one, square, bad[0]]) == [square, bad[0]]
    assert tracked_choices(TWO.system, square) == [(0, 1)]
    assert tracked_choices(TWO.system, bad[0]) == [(0,), (1,)]
    assert usual_feedback("滑車", good) is GAIN and usual_feedback("車", good) is None
    assert usual_integral(good[1], [one]) is None and usual_integral(GAIN, [one]) is None


# --- 結果 ---


def test_error_and_disturbance_match_the_hand_calculation():
    """誤差的極點 -4、-5：e1 = 5 e^-5t - 4 e^-4t，e2 = 5 e^-4t - 4 e^-5t。"""
    outcome = analyse(MASS, EstimationSettings(POLES, (-4, -5), feedback=GAIN))
    slow, fast = (lambda t: np.exp(-4 * t)), (lambda t: np.exp(-5 * t))
    line = trace(outcome, "估計的誤差", "狀態 1")
    np.testing.assert_allclose(line.y, 5 * fast(line.x) - 4 * slow(line.x), atol=1e-9)
    line = trace(outcome, "估計的誤差", "狀態 2")
    np.testing.assert_allclose(line.y, 5 * slow(line.x) - 4 * fast(line.x), atol=1e-9)
    line = trace(outcome, "干擾的響應", "使用估計的狀態")
    np.testing.assert_allclose(line.y, disturbed(line.x), atol=1e-9)
    line = trace(outcome, "干擾的響應", "直接使用狀態")
    wanted = 0.5 - np.exp(-line.x) + np.exp(-2 * line.x) / 2
    np.testing.assert_allclose(line.y, wanted, atol=1e-9)
    assert value(outcome, "干擾的影響") == pytest.approx(49 / 40, rel=1e-5)
    assert value(outcome, "干擾的影響（直接使用狀態）") == pytest.approx(0.5)
    # 控制器是 (78 s + 40) / (s² + 12 s + 49)，開迴路再除以 s²
    loop = outcome.variables[-1].system
    s = 2j
    wanted = (78 * s + 40) / (s * s + 12 * s + 49) / s**2
    assert loop.evaluate(s)[0, 0] == pytest.approx(wanted, rel=1e-12)
    size = trace(outcome, "開迴路的倍率", "倍率")
    s = 1j * size.x
    wanted = abs((78 * s + 40) / (s * s + 12 * s + 49) / s**2)
    np.testing.assert_allclose(10 ** (size.y / 20), wanted, rtol=1e-6)
    np.testing.assert_allclose(trace(outcome, "極點", "估計誤差的極點").x, [-5, -4])
    np.testing.assert_allclose(trace(outcome, "極點", "狀態回授的極點").x, [-2, -1])


@pytest.mark.parametrize("current", [True, False])
def test_discrete_error_matches_the_hand_calculation(current):
    """x[k+1] = 0.5 x：誤差每次乘上 0.2；使用這一次的量測時，一開始就先乘上 1 - M = 0.4。"""
    outcome = analyse(SLOW, EstimationSettings(POLES, (0.2,), current=current))
    line = trace(outcome, "估計的誤差", "狀態 1")
    k = np.rint(line.x[::2] / 0.1)
    np.testing.assert_allclose(line.y[::2], (0.4 if current else 1) * 0.2**k, atol=1e-14)
    assert np.array_equal(line.y[::2][:-1], line.y[1::2])
    params = outcome.block[1]
    assert params["period"] == 0.1 and params["timing"] == "discrete"
    assert value(outcome, "取樣週期") == 0.1
    assert ("M" in outcome.variables[0].note) == current


def test_block_parameters_are_those_of_the_python_function():
    for item, current in ((CART, True), (DIGITAL, True), (DIGITAL, False)):
        settings = EstimationSettings(current=current, measured=(0,))
        kind, params = analyse(item, settings).block
        options = {} if current else {"current": False}
        system = item.system
        design = kalman(system, 1, 1, 0, system.b, **options)
        model = Model(load_library())
        placed, made = model.add(kind, None, params), add_estimator(model, design)
        one, other = (next(n for n in model.nodes if n.id == i).params for i in (placed, made))
        assert other.keys() - one.keys() == {"initial_state"} and other["initial_state"] == 0
        for name in one:
            assert np.array_equal(one[name], other[name]), name


def test_period_with_rounding_is_tidied_in_the_block():
    item = NamedSystem("D", state_space(0.5, 1, 1, sample_time=0.1 * (1 + 1e-9)))
    assert analyse(item, EstimationSettings()).block[1]["period"] == 0.1


def test_measurement_that_depends_on_the_input_needs_the_earlier_one():
    settings = EstimationSettings(feedback=Variable("k", 0.3))
    outcome = analyse(DIRECT, settings)
    assert "不使用這一次的量測" in outcome.problem and outcome.block is None
    assert outcome.rows and len(outcome.variables) == 2  # 估計器仍可保留
    outcome = analyse(DIRECT, EstimationSettings(feedback=settings.feedback, current=False))
    assert not outcome.problem and outcome.block is not None


def test_several_inputs_have_no_single_margin():
    control = lqr(TWO.system, 1, 1, integral_weight=[1, 4])
    settings = EstimationSettings(
        feedback=Variable("k", control.gain),
        integral=Variable("i", control.integral_gain),
        tracked=(0, 1),
    )
    outcome = analyse(TWO, settings)
    assert any("沒有單一的裕度" in n for n in outcome.notes)
    assert not named_rows(outcome, "相位裕度")
    charts = [t for t in titles(outcome) if t.startswith("干擾")]
    assert len(charts) == 4 and "干擾的響應（輸出 2，輸入 1）" in charts
    whole = output_feedback(control, kalman(TWO.system, 1, 1, noise_input=TWO.system.b))
    a, b, c = (getattr(whole.disturbance, name) for name in "abc")
    for j in range(2):
        line = trace(outcome, f"干擾的響應（輸出 2，輸入 {j + 1}）", "使用估計的狀態")
        for k in range(5, len(line.x), 40):  # 固定的輸入：x = A⁻¹ (e^At - I) B
            x = np.linalg.solve(a, (scipy.linalg.expm(a * line.x[k]) - np.eye(len(a))) @ b[:, j])
            assert line.y[k] == pytest.approx(c[1] @ x, abs=1e-9)
    assert named_rows(outcome, "干擾的影響（輸出 2，輸入 1）")[0][0] == "0"


def test_small_effect_of_the_disturbance_is_not_hidden():
    """1e-10 / (s + 1)，增益是 0：影響很小，但不是捨入誤差。"""
    item = NamedSystem("小", state_space(-1, 1e-10, 1))
    outcome = analyse(item, EstimationSettings(POLES, (-2,), feedback=Variable("k", 0.0)))
    assert value(outcome, "干擾的影響") == pytest.approx(1e-10)
    assert not any("只是起點" in n for n in outcome.notes)  # 沒有使用雜訊


def test_many_states_are_shortened():
    n = 10
    item = NamedSystem("大", state_space(-np.diag(np.arange(1.0, n + 1)), np.ones(n), np.ones(n)))
    outcome = analyse(item, EstimationSettings())
    assert len(outcome.charts[0].traces) == 8 and any("前 8 個狀態" in n for n in outcome.notes)
    wide = NamedSystem("寬", state_space(-np.eye(4), np.eye(4), np.eye(4)))
    outcome = analyse(wide, EstimationSettings(feedback=Variable("k", np.eye(4))))
    assert sum(t.startswith("干擾") for t in titles(outcome)) == 6
    assert any("前 6 張" in n for n in outcome.notes)
    # 沒有互相影響的項目是 0，不顯示捨入誤差
    assert named_rows(outcome, "干擾的影響（輸出 2，輸入 1）")[0][0] == "0"


# --- 已知的增益 ---


def test_known_gain_gives_the_same_feedback():
    for item, options in ((MASS, {}), (DIGITAL, {"tracked": 0, "integral_weight": 50})):
        made = lqr(item.system, 1, 1, **options)
        found = feedback_with_gain(item.system, made.gain, made.tracked, made.integral_gain)
        assert found.tracked == made.tracked
        for name in ("gain", "reference_gain", "integral_gain"):
            one, other = getattr(found, name), getattr(made, name)
            assert (one is None) == (other is None)
            assert one is None or np.allclose(one, other, rtol=1e-12, atol=0)
        same_item(NamedSystem("a", made.disturbance), NamedSystem("a", found.disturbance))
    placed = place_poles(MASS.system, [-1, -2])
    assert feedback_with_gain(MASS.system, [2, 3]).gain == pytest.approx(placed.gain)


@pytest.mark.parametrize(
    ("gain", "options", "message"),
    [
        ([1, 2, 3], {}, "狀態的增益的大小是 1×3，應為 1×2"),
        ([[2], [3]], {}, "狀態的增益的大小是 2×1，應為 1×2"),
        ([-1, -2], {}, "不能使系統穩定"),
        ([2, 3], {"integral_gain": [1, 2]}, "積分的增益的大小是 1×2，應為 1×1"),
        ([2, 3], {"integral_gain": -1}, "不能使系統穩定"),
        ([2, 3], {"integral_gain": 6}, "不能使系統穩定"),  # 剛好在界線上：2 × 3 = 6
        ([2, 3], {"tracked": 1}, "沒有編號 1"),
    ],
)
def test_wrong_gains_say_why(gain, options, message):
    with pytest.raises(LinearSystemError, match=message):
        feedback_with_gain(MASS.system, gain, **options)


def test_error_decay_of_coupled_states():
    """第 j 個輸入的脈衝響應是一開始狀態 j 差 1 時的誤差，包含其他狀態。"""
    system = DIGITAL.system
    found = place_observer(system, [0.8, 0.82, 0.84, 0.86])
    error, decay = np.eye(4), found.error_decay
    for k in range(5):
        wanted = error - found.update_gain @ system.c @ error
        power = np.linalg.matrix_power(decay.a, max(k - 1, 0))
        shown = decay.d if k == 0 else decay.c @ power @ decay.b
        np.testing.assert_allclose(shown, wanted, atol=1e-9)
        error = system.a @ wanted


# --- 對應的 Python 程式 ---

_KEPT = lqr(DIGITAL.system, [25, 0, 100, 0], 0.01, tracked=0, integral_weight=50)
_BOTH = lqr(TWO.system, 1, 1)


@pytest.mark.parametrize(
    ("item", "settings"),
    [
        (NamedSystem("kalman", MASS.system), EstimationSettings()),
        (NamedSystem("found", SLOW.system), EstimationSettings(POLES, (0.3,), current=False)),
        (CART, EstimationSettings(POLES, (-2, -3, -1 + 1j, -1 - 1j))),
        (CART, EstimationSettings(entry=STATES, process_noise=[1, 2, 3, 4], measured=(0,))),
        (DIGITAL, EstimationSettings(measurement_noise=[[2, 1], [1, 3]], current=False)),
        (MASS, EstimationSettings(feedback=Variable("control", [2.0, 3.0]))),
        (
            DIGITAL,
            EstimationSettings(
                feedback=Variable("whole", _KEPT.gain),
                integral=Variable("k2", _KEPT.integral_gain),
                tracked=(0,),
            ),
        ),
        (TWO, EstimationSettings(feedback=Variable("k", _BOTH.gain))),
    ],
)
def test_program_gives_the_same_result(item, settings, capsys):
    used = [v for v in (settings.feedback, settings.integral) if v is not None]
    known = {item.name: item.system, **{v.name: v for v in used}}
    exec(program(item, settings), known)
    outcome = analyse(item, settings)
    assert not outcome.problem
    for kept in outcome.variables:
        made = known[kept.name]
        same_item(kept, made if isinstance(made, Variable) else NamedSystem(kept.name, made))
    kept = {v.name for v in outcome.variables}
    assert not {n for n in known if n.startswith(f"{item.name}_") and not n.endswith("_")} - kept
    assert "估計誤差的極點" in capsys.readouterr().out


def test_old_integral_gain_is_not_mixed_with_a_new_design():
    """重新設計成沒有積分後，工作區中先前的積分增益不再自動選擇。"""
    first = design_feedback(
        DIGITAL, FeedbackSettings(command=Command.INTEGRAL, tracked=(0,), integral_weight=50)
    ).variables
    second = design_feedback(
        DIGITAL, FeedbackSettings(command=Command.GAIN, tracked=(0,))
    ).variables
    old = next(v for v in first if v.name.endswith("積分的增益"))
    with_integral, without = first[0], second[0]
    assert usual_integral(with_integral, [old]) is old
    assert without.name == with_integral.name and usual_integral(without, [old]) is None
