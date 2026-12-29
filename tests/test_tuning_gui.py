"""PID 整定的對話框：以滑鼠與鍵盤整定並加入方塊圖，模擬的結果和手算比對。"""

import cmath
import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_from_blank import hand, recorded, window  # noqa: F401
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_place_system_gui import nodes
from test_place_system_gui import space as joined  # noqa: F401
from test_root_locus_gui import fill, named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function
from labcontrol.analysis.tuning import ControllerKind, tune_pid
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.tuning_tool import Goal, TuningSettings, analyse, program
from labcontrol.apps.workbench import SettingsError
from labcontrol.gui.tuning_dialog import TuningDialog

P, PI, PD, PID = ControllerKind
AUTO, CROSSOVER, BANDWIDTH = Goal
LAG = NamedSystem("馬達", transfer_function([3], [1, 2]))  # 3 / (s + 2)
POSITION = NamedSystem("位置", transfer_function([8], [1, 2, 0]))
HEATER = NamedSystem("加熱器", transfer_function([0.8], [90, 1]))
SAMPLED = NamedSystem("D", transfer_function([0.2], [1, -0.9], 0.1))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None, place=None):
        dialog = TuningDialog(items, chosen, place=place)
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


def pi_by_hand(w, margin):
    """3 / (s + 2) 的 PI：C(jw) = -exp(j margin) / P(jw)。"""
    wanted = -cmath.exp(1j * math.radians(margin)) * (1j * w + 2) / 3
    return wanted.real, -wanted.imag * w


def closed_step(kp, ki, t):
    """(3 kp s + 3 ki) / (s² + (2 + 3 kp) s + 3 ki) 的步階響應，以部分分式計算。"""
    r1, r2 = np.roots([1, 2 + 3 * kp, 3 * ki]).astype(complex)
    a1 = (3 * kp * r1 + 3 * ki) / (r1 * (r1 - r2))
    a2 = (3 * kp * r2 + 3 * ki) / (r2 * (r2 - r1))
    return (1 + a1 * np.exp(r1 * t) + a2 * np.exp(r2 * t)).real


# --- 完整的流程 ---


def test_tuned_pid_is_placed_connected_and_simulated(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
):
    hand.build(
        [
            ("步階", "命令", 0, 0, {"final_value": "2", "step_time": ("0.5", "s")}),
            ("示波器", "示波器", 4, 0, {"inputs": "2"}),
            ("常數", "多餘", 4, 3, {}),  # 讓放大的範圍足夠
        ],
        "",
    )
    hand.simulation(stop_time="3", step="0.005")
    window.show_workspace()
    space = window._workspace  # noqa: F811
    space.add_variables((LAG,))
    kp, ki = pi_by_hand(4, 70)

    def act(dialog):
        pick(qtbot, dialog, dialog.kind, "PI")
        pick(qtbot, dialog, dialog.goal, "交越頻率")
        fill(qtbot, dialog, dialog.frequency, "4")
        fill(qtbot, dialog, dialog.margin, "70")
        click(qtbot, dialog.place_button)
        assert "加入「PID」" in dialog.message.text() and "上下限" in dialog.message.text()
        click(qtbot, dialog.add_button)

    during(qtbot, space.tuning_action, act)
    space.select({"馬達"})
    space.place_action.trigger()
    assert errors == []
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    params = nodes(window)["PID"].params
    assert (params["kp"], params["ki"]) == pytest.approx((kp, ki), rel=1e-12)
    for link in ("命令>PID.setpoint", "馬達>PID.measurement", "PID>馬達.u", "馬達>示波器.u1"):
        hand.connect(link)
    hand.connect("PID>示波器.u2")
    t, found = hand.run()
    since = np.maximum(t - 0.5, 0)
    exact = 2 * closed_step(kp, ki, since)
    np.testing.assert_allclose(found["馬達"], exact, atol=1e-6)
    # 對話框畫出的控制器輸出和模擬相同
    effort = trace(
        analyse(LAG, TuningSettings(PI, CROSSOVER, 4.0, 70.0)), "控制器的輸出", "控制器的輸出"
    )
    used = (since > 0.01) & (since < effort.x[-1])
    drawn = 2 * np.interp(since[used], effort.x, effort.y)
    np.testing.assert_allclose(found["PID"][used], drawn, atol=2e-3)


def test_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((HEATER, Variable("x", [1.0, 2.0]), LAG))
    space.select({"x", "馬達"})

    def act(dialog):
        assert dialog.source.currentText() == "馬達" and dialog.element.isHidden()
        assert "沒有限制速度" in dialog.message.text()  # 一階系統不能自動選擇
        assert not dialog.add_button.isEnabled()
        pick(qtbot, dialog, dialog.kind, "PI")
        pick(qtbot, dialog, dialog.goal, "交越頻率")
        assert "還沒有填寫交越頻率" in dialog.message.text()
        fill(qtbot, dialog, dialog.frequency, "4")
        kp, ki = pi_by_hand(4, 60)
        shown = {row[0]: row[1] for row in rows(dialog)}
        assert float(shown["比例增益 kp"]) == pytest.approx(kp, rel=1e-5)
        assert float(shown["積分增益 ki"]) == pytest.approx(ki, rel=1e-5)
        assert shown["相位裕度"] == "60"
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.tuning_action, act)
    kept = {item.name: item for item in space.selected()}
    assert set(kept) == {"馬達_PI", "馬達_閉迴路", "馬達_步階響應"}
    assert kept["馬達_PI"].note.startswith("「馬達」的 PI 控制器，kp = ")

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
        items[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) in kept]
        return not console.busy and len(items) == 3

    qtbot.waitUntil(listed, timeout=30_000)
    space.select(set(kept))
    space.remove_action.trigger()
    assert not any(name in space.workspace for name in kept)
    for item in items:
        item.setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: all(n in space.workspace for n in kept), timeout=30_000)
    same_system(kept["馬達_PI"].system, space.workspace["馬達_PI"].system)
    same_system(kept["馬達_閉迴路"].system, space.workspace["馬達_閉迴路"].system)
    for field in ("time", "values"):
        before, after = (getattr(s["馬達_步階響應"], field) for s in (kept, space.workspace))
        assert np.array_equal(before, after)
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.tuning_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.tuning_action.associatedObjects()) >= 2


# --- 對話框 ---


def test_fields_follow_the_choice_and_hidden_errors_do_not_matter(qtbot, opened):
    dialog = opened(POSITION, SAMPLED)
    shown = {
        name: getattr(dialog, name) for name in ("frequency", "margin", "delay", "period", "filter")
    }

    def visible():
        return {name for name, field in shown.items() if field.isVisible()}

    assert visible() == {"margin", "delay", "period", "filter"}
    fill(qtbot, dialog, dialog.filter, "abc")
    assert "abc" in dialog.message.text() and not dialog.place_button.isEnabled()
    pick(qtbot, dialog, dialog.kind, "PI")
    assert visible() == {"margin", "delay", "period"}
    assert dialog.settings() == TuningSettings(PI)
    pick(qtbot, dialog, dialog.kind, "P")
    fill(qtbot, dialog, dialog.margin, "xyz")
    pick(qtbot, dialog, dialog.goal, "閉迴路的頻寬")
    fill(qtbot, dialog, dialog.frequency, "3")
    assert visible() == {"frequency", "delay", "period"}
    assert dialog.settings() == TuningSettings(P, BANDWIDTH, 3.0)
    fill(qtbot, dialog, dialog.period, "?")
    assert "取樣週期" in dialog.message.text()
    pick(qtbot, dialog, dialog.source, "D")
    assert visible() == {"frequency", "delay"} and dialog.settings().sample_time is None


def test_every_field_is_used(qtbot, opened):
    dialog = opened(POSITION)
    pick(qtbot, dialog, dialog.goal, "交越頻率")
    for field, text in (
        (dialog.frequency, "2"),
        (dialog.margin, "50"),
        (dialog.delay, "0.03"),
        (dialog.period, "0.02"),
        (dialog.filter, "0.04"),
    ):
        fill(qtbot, dialog, field, text)
    assert dialog.settings() == TuningSettings(PID, CROSSOVER, 2.0, 50.0, 0.03, 0.02, 0.04)
    expected = tune_pid(
        POSITION.system, PID,
        crossover=2, phase_margin=50, delay=0.03, sample_time=0.02, filter_time=0.04,
    )  # fmt: skip
    assert dialog._outcome.block == ("labcontrol.control.pid", expected.parameters)
    assert expected.parameters["period"] == 0.02 and expected.parameters["filter_time"] == 0.04


def test_failure_shows_the_plant_and_cannot_be_placed(qtbot, opened):
    placed = []
    dialog = opened(LAG, POSITION, place=lambda *block: placed.append(block) or "好")
    assert [c.title for c in dialog._outcome.charts] == ["受控體的倍率", "受控體的相位"]
    assert not dialog.add_button.isEnabled() and not dialog.place_button.isEnabled()
    dialog.place_block()
    assert placed == []
    # 說明是給介面的使用者看的，不可出現 Python 的參數名稱
    assert not any(w in dialog.message.text() for w in ("crossover", "bandwidth", "delay", "_"))
    pick(qtbot, dialog, dialog.source, "位置")
    assert dialog.place_button.isEnabled()
    click(qtbot, dialog.place_button)
    assert len(placed) == 1 and placed[0][0] == "labcontrol.control.pid"


def test_place_button_needs_a_diagram(opened):
    assert not opened(POSITION).place_button.isVisible()


# --- 結果 ---


@pytest.mark.parametrize("sample_time", [None, 0.02])
def test_curves_and_table_agree_with_the_pid_formula(sample_time):
    outcome = analyse(POSITION, TuningSettings(PID, CROSSOVER, 3.0, 55.0, 0.0, sample_time))
    kp, ki, kd, lag = (
        value(outcome, n) for n in ("比例增益 kp", "積分增益 ki", "微分增益 kd", "微分濾波時間")
    )
    x = trace(outcome, "開迴路的倍率", "倍率").x
    if sample_time is None:
        s = 1j * x
        control = kp + ki / s + kd * s / (lag * s + 1)
        plant = 8 / (s * (s + 2))
    else:
        h, z = sample_time, np.exp(1j * x * sample_time)
        control = kp + ki * h / (z - 1) + kd * (z - 1) / ((lag + h) * z - lag)
        # 8 / (s (s + 2)) = 4 / s - 4 / (s + 2)，以零階保持換算
        plant = 4 * h / (z - 1) - 2 * (1 - math.exp(-2 * h)) / (z - math.exp(-2 * h))
    size = 10 ** (trace(outcome, "開迴路的倍率", "倍率").y / 20)
    phase = trace(outcome, "開迴路的相位", "相位").y
    drawn = size * np.exp(1j * np.radians(phase))
    np.testing.assert_allclose(drawn, control * plant, rtol=2e-4)
    assert (value(outcome, "交越頻率"), value(outcome, "相位裕度")) == (3, 55)
    (mark,) = trace(outcome, "開迴路的相位", "相位裕度").y
    assert mark == pytest.approx(-125)
    # 時刻 0 的誤差是 1
    first = kp + kd / (lag + (sample_time or 0))
    assert value(outcome, "控制器一開始的輸出") == pytest.approx(first, rel=1e-4)
    effort = trace(outcome, "控制器的輸出", "控制器的輸出")
    assert effort.y[0] == pytest.approx(first, rel=1e-4)
    assert value(outcome, "控制器最大的輸出") == pytest.approx(
        effort.y[abs(effort.y).argmax()], 1e-5
    )
    if sample_time is not None:  # 取樣之間保持不變
        assert np.array_equal(effort.x[1::2], effort.x[2::2])
        assert np.array_equal(effort.y[0:-1:2], effort.y[1::2])
    assert named_rows(outcome, "穩態誤差") == [("0", "", "命令 1 減去最終值")]


def test_delay_is_exact_in_the_curves():
    """延遲期間輸出是 0，控制器只看到固定的誤差；波德圖只畫到近似準確的頻率。"""
    delay = 12.0
    outcome = analyse(HEATER, TuningSettings(PI, delay=delay))
    kp, ki = value(outcome, "比例增益 kp"), value(outcome, "積分增益 ki")
    output, effort = (
        trace(outcome, "步階響應", "輸出"),
        trace(outcome, "控制器的輸出", "控制器的輸出"),
    )
    early = output.x < delay * (1 - 1e-9)
    assert early.sum() > 20 and not output.y[early].any()
    np.testing.assert_allclose(effort.y[early], kp + ki * output.x[early], rtol=1e-5)
    # 第二段延遲之前，受控體的輸入是 kp + ki t，輸出是一階系統的斜坡響應
    middle = (output.x > delay) & (output.x < 2 * delay)
    t = output.x[middle] - delay
    fade = np.exp(-t / 90)
    exact = 0.8 * (kp * (1 - fade) + ki * (t - 90 * (1 - fade)))
    np.testing.assert_allclose(output.y[middle], exact, atol=1e-5)

    size, phase = (trace(outcome, f"開迴路的{n}", n) for n in ("倍率", "相位"))
    w = size.x
    assert 0.9 * 2 * math.pi / delay < w[-1] <= 2 * math.pi / delay
    loop = (kp + ki / (1j * w)) * 0.8 / (90j * w + 1) * np.exp(-1j * w * delay)
    drawn = 10 ** (size.y / 20) * np.exp(1j * np.radians(phase.y))
    assert abs(drawn / loop - 1).max() < 3e-3
    for name in ("增益裕度", "相位裕度"):
        assert (trace(outcome, "開迴路的相位", name).x <= w[-1]).all()
    assert named_rows(outcome, "穩態誤差") == [("0", "", "命令 1 減去最終值")]
    assert any("近似的" in n for n in outcome.notes)
    assert "近似" in outcome.variables[1].note


def test_discrete_delay_is_not_approximate():
    outcome = analyse(HEATER, TuningSettings(PI, delay=12.0, sample_time=1.0))
    assert not any("近似" in n for n in outcome.notes)
    assert "近似" not in outcome.variables[1].note
    output = outcome.variables[2]
    assert not output.values[output.time <= 12].any() and output.values[14] > 0


def test_one_path_of_several():
    outcome = analyse(TWO, TuningSettings(PI, CROSSOVER, 6.0, place=(1, 1)))  # 3 / (s + 5)
    assert [v.name for v in outcome.variables] == ["T_2_2_PI", "T_2_2_閉迴路", "T_2_2_步階響應"]
    wanted = -cmath.exp(1j * math.radians(60)) * (6j + 5) / 3
    assert value(outcome, "比例增益 kp") == pytest.approx(wanted.real, rel=1e-5)


def test_p_controller_has_a_steady_error_and_no_other_gains():
    outcome = analyse(LAG, TuningSettings(P, CROSSOVER, 4.0))
    kp = math.hypot(4, 2) / 3
    assert value(outcome, "比例增益 kp") == pytest.approx(kp, rel=1e-5)
    assert value(outcome, "穩態誤差") == pytest.approx(1 / (1 + 1.5 * kp), rel=1e-5)
    for name in ("積分增益 ki", "微分增益 kd", "微分濾波時間", "取樣週期", "倍率的下限"):
        assert named_rows(outcome, name) == []


def test_p_controller_uses_the_phase_margin_when_the_speed_is_automatic():
    # 8 / (s (s + 2))：-90° - atan(w / 2) = -180° + 45°
    outcome = analyse(POSITION, TuningSettings(P, phase_margin=45.0))
    assert value(outcome, "交越頻率") == pytest.approx(2, rel=1e-5)


def test_negative_plant_has_a_negative_output():
    item = NamedSystem("冷卻", transfer_function([-3], [1, 2]))
    outcome = analyse(item, TuningSettings(PI, CROSSOVER, 4.0, 70.0))
    kp, ki = pi_by_hand(4, 70)
    assert value(outcome, "比例增益 kp") == pytest.approx(-kp, rel=1e-5)
    assert value(outcome, "積分增益 ki") == pytest.approx(-ki, rel=1e-5)
    effort = trace(outcome, "控制器的輸出", "控制器的輸出").y
    assert effort.max() < 0
    assert value(outcome, "控制器最大的輸出") == pytest.approx(effort.min(), rel=1e-5)


def test_effort_agrees_with_the_output_when_the_delay_is_very_short():
    """逐步計算太慢而使用近似的延遲時，P 控制器的輸出仍是 kp (1 - 輸出)。"""
    found = tune_pid(LAG.system, P, crossover=4, delay=1e-5)
    np.testing.assert_allclose(found.effort.values, found.kp * (1 - found.output.values), atol=1e-9)


def test_unused_filter_time_is_not_in_the_program():
    assert "filter_time" not in program(HEATER, TuningSettings(PI, delay=12.0, filter_time=3.0))


def test_unstable_plant_lists_the_lowest_gain():
    item = NamedSystem("U", transfer_function([3], [1, -1]))
    outcome = analyse(item, TuningSettings(PI, CROSSOVER, 5.0, 50.0))
    kp, ki = value(outcome, "比例增益 kp"), value(outcome, "積分增益 ki")
    # s² + (3 k kp - 1) s + 3 k ki：k > 1 / (3 kp)
    assert ki > 0 and value(outcome, "倍率的下限") == pytest.approx(1 / (3 * kp), rel=1e-4)


def test_plant_without_steady_gain_has_no_metrics():
    item = NamedSystem("高通", transfer_function([1, 0], [1, 3, 2]))
    outcome = analyse(item, TuningSettings(P, BANDWIDTH, 1.0))
    assert outcome.problem and outcome.charts  # 沒有頻寬可以指定
    outcome = analyse(item, TuningSettings(PD, CROSSOVER, 3.0, 150.0))
    assert not outcome.problem and outcome.block is not None
    assert named_rows(outcome, "上升時間（10% 到 90%）") == []
    assert any("沒有計算響應指標" in n for n in outcome.notes)
    assert [t.name for t in outcome.charts[0].traces] == ["輸出"]


def test_frequency_is_needed():
    with pytest.raises(SettingsError, match="還沒有填寫閉迴路的頻寬"):
        analyse(LAG, TuningSettings(PI, BANDWIDTH))


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize(
    ("item", "settings"),
    [
        (NamedSystem("tune_pid", POSITION.system), TuningSettings()),
        (NamedSystem("found", HEATER.system), TuningSettings(PI, delay=12.0)),
        (LAG, TuningSettings(P, BANDWIDTH, 9.0)),
        (NamedSystem("part", TWO.system), TuningSettings(PI, CROSSOVER, 2.0, place=(1, 0))),
        (SAMPLED, TuningSettings(PI, CROSSOVER, 1.0, 50.0, 0.2, 0.7)),
        (POSITION, TuningSettings(PID, CROSSOVER, 2.0, 50.0, 0.03, 0.02, 0.04)),
    ],
)
def test_program_gives_the_same_result(item, settings, capsys):
    known = {item.name: item.system}
    exec(program(item, settings), known)
    outcome = analyse(item, settings)
    assert not outcome.problem
    controller, closed, step = outcome.variables
    same_system(controller.system, known[controller.name])
    same_system(closed.system, known[closed.name])
    assert np.array_equal(step.values, known[step.name].values)
    assert np.array_equal(step.time, known[step.name].time)
    assert str(outcome.block[1]) in capsys.readouterr().out


def test_period_with_rounding_is_tidied_in_the_block():
    plant = NamedSystem("P", transfer_function([1], [1, -0.9], 0.0100000000239))
    ((_, params),) = [analyse(plant, TuningSettings(ControllerKind.PI)).block]
    assert params["period"] == 0.01


@pytest.mark.parametrize("name", ["frequency", "delay", "period"])
@pytest.mark.parametrize("text", ["1e308", "inf", "nan", "1e-308"])
def test_values_without_a_physical_meaning_are_explained(qtbot, opened, name, text):
    dialog = opened(HEATER)
    pick(qtbot, dialog, dialog.goal, Goal.CROSSOVER.value)
    fill(qtbot, dialog, dialog.frequency, "1")
    fill(qtbot, dialog, getattr(dialog, name), text)
    shown = dialog.message.text()
    assert "範圍" in shown or "不是有限的數字" in shown
    assert not dialog.add_button.isEnabled() and not dialog.busy
    fill(qtbot, dialog, getattr(dialog, name), "0.1")
    assert "未預期" not in dialog.message.text() and dialog._outcome is not None
