"""輸入元件：數值與位置的對應、使用者操作、由程式更新、錯誤輸入與安全放開。"""

import math
import random
from fractions import Fraction

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.controls import (
    CONTROLS,
    Button,
    Dropdown,
    Knob,
    NumberInput,
    Scale,
    Slider,
    Switch,
    format_number,
)

LEFT = Qt.MouseButton.LeftButton
NUMERIC = (Knob, Slider, NumberInput)
SLIDING = (Knob, Slider)


@pytest.fixture
def make(qtbot):
    """建立並顯示元件；``control.seen`` 是使用者操作後發出的值。"""

    windows = []  # pytest-qt 只保留弱參考，視窗會提早被回收

    def build(cls, **properties):
        # 放在另一個可取得焦點的元件旁，才能測試失去焦點。
        window = QWidget()
        window.other = QWidget(window)
        window.other.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        control = cls(properties, window)
        layout = QVBoxLayout(window)
        layout.addWidget(control)
        layout.addWidget(window.other)
        control.seen = []
        control.changed.connect(control.seen.append)
        qtbot.addWidget(window)
        windows.append(window)
        window.resize(300, 300)
        window.show()
        window.activateWindow()
        window.other.setFocus()
        qtbot.waitUntil(window.other.hasFocus)
        return control

    return build


def enter(qtbot, control, text, key=Qt.Key.Key_Return):
    edit = control.field.lineEdit()
    control.field.setFocus()
    edit.selectAll()
    for letter in text:  # keyClicks 不接受中文與全形字元
        event = QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, letter)
        QApplication.sendEvent(edit, event)
    if key is not None:
        qtbot.keyClick(control.field, key)


def leave(control):
    control.window().other.setFocus()


def wheel(widget, notches=1):
    center = QPointF(widget.rect().center())
    event = QWheelEvent(
        center,
        widget.mapToGlobal(center),
        QPoint(),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


def drag_knob(qtbot, control, *points):
    """``points`` 是相對於按下位置的位移。"""
    knob = control.slider
    qtbot.mousePress(knob, LEFT, pos=QPoint(100, 100))
    for point in points:
        qtbot.mouseMove(knob, QPoint(100, 100) + QPoint(*point))
    qtbot.mouseRelease(knob, LEFT, pos=QPoint(100, 100) + QPoint(*points[-1]))


# --- 刻度 ---


def test_positions_match_exact_fractions():
    rng = random.Random(1)
    for _ in range(200):
        step = Fraction(rng.randint(1, 50), 10 ** rng.randint(0, 6))
        low = step * rng.randint(-500, 500)
        cells = rng.randint(1, 900)
        scale = Scale(float(low), float(low + step * cells), float(step))
        assert scale.cells == cells
        for position in rng.sample(range(cells + 1), min(cells, 20)):
            assert scale.value(position) == float(low + step * position)
            assert scale.position(float(low + step * position)) == position


def test_last_cell_is_shorter_when_the_range_is_not_a_multiple():
    scale = Scale(0, 1, 0.3)
    assert [scale.value(p) for p in range(scale.cells + 1)] == [0, 0.3, 0.6, 0.9, 1]
    assert [scale.position(v) for v in (0.94, 0.96, 0.44, 0.46)] == [3, 4, 1, 2]
    whole = Scale(0, 1, 5)  # 間隔比範圍大時只有兩端
    assert [whole.value(p) for p in range(whole.cells + 1)] == [0, 1]


@pytest.mark.parametrize(
    ("low", "high", "increment"), [(0, 10, 0.01), (0, 7, 0.01), (-24, 24, 0.05), (0, 3e-6, 5e-9)]
)
def test_automatic_step_is_a_round_number(low, high, increment):
    scale = Scale(low, high)
    assert scale.increment == increment
    assert 400 <= scale.cells <= 1000


@pytest.mark.parametrize(
    ("low", "high"), [(0.1, 1000), (1, 1.001), (1e-300, 1e300), (1 / 3, 2 / 3), (20, 20000)]
)
def test_logarithmic_scale(low, high):
    scale = Scale(low, high, logarithmic=True)
    values = [scale.value(p) for p in range(scale.cells + 1)]
    assert values == sorted(set(values))
    assert (values[0], values[-1]) == (low, high)
    ratio = math.log(high) - math.log(low)
    for p, value in enumerate(values):
        exact = math.log(low) + ratio * p / scale.cells
        assert abs(math.log(value) - exact) <= 0.1 * ratio / scale.cells + 1e-12
        assert scale.position(value) == p
    # 顯示的文字足以分辨每一格。
    assert len({format_number(v) for v in values}) == len(values)


@pytest.mark.parametrize("scale", [Scale(-3, 7), Scale(-3, 7, 0.7), Scale(0.2, 7, 0, True)])
def test_position_is_the_nearest(scale):
    rng = random.Random(2)
    values = [scale.value(p) for p in range(scale.cells + 1)]
    for _ in range(100):
        x = rng.uniform(-5, 9)
        nearest = min(abs(v - scale.clamp(x)) for v in values)
        assert abs(scale.value(scale.position(x)) - scale.clamp(x)) == nearest


def test_keyboard_steps_keep_the_typed_remainder():
    assert Scale(0, 10, 0.1).move(5.25, 1) == 5.35
    assert Scale(0, 10, 0.1).move(5.25, -2) == 5.05
    assert Scale(0, 10, 1).move(9.5, 1) == 10
    assert Scale(0, 10).move(5, 1) == 5.1  # 自動間隔時一次十格
    assert Scale(0, 10, 1).move(50, -1) == 9  # 由範圍外回到範圍內
    log = Scale(1, 1000, 0, True)
    assert log.move(1, 100) == 1000
    assert log.move(1, 1) == pytest.approx(1000**0.01, rel=1e-3)


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ((5, 5), "最小值必須小於最大值"),
        ((6, 5), "最小值必須小於最大值"),
        ((0, 5, 0, True), "必須大於 0"),
        ((1, 5, 0.1, True), "不能指定間隔"),
        ((0, 1, 1e-7), "格數過多"),
        ((1e9, 1e9 + 1), "無法分辨"),
        ((1, 1 + 1e-6, 0, True), "無法分辨"),
        ((-1.7e308, 1.7e308), "可計算的大小"),
    ],
)
def test_bad_ranges_are_explained(args, words):
    with pytest.raises(ParameterError, match=words):
        Scale(*args)


# --- 所有元件 ---


@pytest.mark.parametrize("cls", CONTROLS.values())
def test_every_control_works_with_defaults_and_rejects_unknown_properties(make, cls):
    control = make(cls)
    assert control.seen == []
    assert dict(control.properties) == {s.name: s.default for s in cls.specs}
    assert CONTROLS[cls.type_id] is cls
    with pytest.raises(ParameterError, match="沒有屬性「colour」"):
        cls({"colour": 1})
    with pytest.raises(ParameterError, match="標題"):
        cls({"title": 5})


@pytest.mark.parametrize("cls", CONTROLS.values())
def test_texts_are_shown_as_plain_text(make, cls):
    control = make(cls, title="<b>甲</b>\u202e乙")
    assert control.title_label.textFormat() is Qt.TextFormat.PlainText
    assert control.title_label.full == "<b>甲</b>\\u202e乙"
    assert not make(cls).title_label.isVisible()


@pytest.mark.parametrize(
    ("cls", "value"),
    [(Knob, 3.0), (Slider, 3.0), (NumberInput, 3.0), (Switch, True), (Dropdown, 2.0)],
)
def test_program_updates_do_not_emit(make, cls, value):
    control = make(cls)
    assert control.value != value
    control.set_value(value)
    assert control.value == value
    assert control.seen == []


def test_long_title_is_shortened_with_the_full_text_in_the_tooltip(make):
    control = make(Switch, title="<i>" + "很長的標題" * 20)
    label = control.title_label
    assert label.text().endswith("…")
    assert label.fontMetrics().horizontalAdvance(label.text()) <= label.width()
    assert label.toolTip() == "&lt;i>" + "很長的標題" * 20


# --- 數值欄位 ---


@pytest.mark.parametrize("cls", NUMERIC)
def test_typed_value_is_used_exactly(qtbot, make, cls):
    control = make(cls, step=1.0)
    enter(qtbot, control, "5.4321")
    assert control.value == 5.4321  # 不改成間隔的倍數
    assert control.seen == [5.4321]
    if cls is not NumberInput:
        assert control.slider.value() == 5
    qtbot.keyClick(control.field, Qt.Key.Key_Return)
    leave(control)
    enter(qtbot, control, "5.43210")
    assert control.seen == [5.4321]  # 數值沒有改變就不再送出


@pytest.mark.parametrize("text", ["１２．５", "1.25e1", " 12.5 ", "+12.5"])
def test_accepted_ways_to_write_a_number(qtbot, make, text):
    control = make(NumberInput, maximum=20.0)
    enter(qtbot, control, text)
    assert control.seen == [12.5]


def test_minus_sign_variants(qtbot, make):
    control = make(NumberInput, minimum=-20.0)
    for text in ("−3", "－4"):
        enter(qtbot, control, text)
    assert control.seen == [-3, -4]


@pytest.mark.parametrize("text", ["", "abc", "1_0", "nan", "inf", "10.001", "-0.1", "1,5"])
def test_bad_input_is_explained_and_not_applied(qtbot, make, text):
    control = make(NumberInput, unit="V")
    control.set_value(4.0)
    edit = control.field.lineEdit()
    control.field.setFocus()
    edit.selectAll()
    qtbot.keyClick(control.field, Qt.Key.Key_Delete)
    enter(qtbot, control, text)
    assert control.seen == [] and control.value == 4
    assert edit.text() == text  # 保留文字，方便修改
    expected = "超出範圍" if text in ("10.001", "-0.1") else "請輸入數值"
    assert control.message.full == f"{expected}：0 至 10 V"
    control.set_value(4.5)  # 執行中的更新不可蓋掉說明與文字
    assert edit.text() == text and control.message.full.startswith(expected)
    leave(control)
    assert edit.text() == "4.5"  # 離開後顯示真正生效的值
    assert control.message.full.startswith(expected)
    enter(qtbot, control, "5")
    assert control.seen == [5] and control.message.full == "0 至 10 V"


def test_escape_restores_the_value_and_leaving_applies_it(qtbot, make):
    control = make(NumberInput)
    enter(qtbot, control, "99")
    qtbot.keyClick(control.field, Qt.Key.Key_Escape)
    assert control.field.text() == "0" and control.message.full == "0 至 10"
    enter(qtbot, control, "7", key=None)
    assert control.seen == []
    leave(control)
    assert control.seen == [7]


def test_rounded_display_does_not_change_the_value(qtbot, make):
    control = make(NumberInput)
    control.set_value(math.pi)
    assert control.field.text() == "3.141592654"
    control.field.setFocus()
    qtbot.keyClick(control.field, Qt.Key.Key_Return)
    leave(control)
    assert control.value == math.pi and control.seen == []


def test_arrow_keys_in_the_field(qtbot, make):
    control = make(NumberInput, step=0.1)
    enter(qtbot, control, "5.25", key=Qt.Key.Key_Up)
    qtbot.keyClick(control.field, Qt.Key.Key_Down)
    assert control.seen == [5.35, 5.25]
    enter(qtbot, control, "abc", key=Qt.Key.Key_Up)
    assert control.seen == [5.35, 5.25] and control.message.full.startswith("請輸入數值")
    enter(qtbot, control, "10")
    qtbot.keyClick(control.field, Qt.Key.Key_Up)
    assert control.seen == [5.35, 5.25, 10]


@pytest.mark.parametrize("cls", NUMERIC)
def test_value_outside_the_range_is_shown_as_it_is(make, cls):
    control = make(cls, unit="V")
    control.set_value(12.0)
    assert control.value == 12 and control.field.text() == "12"
    assert control.message.full == "目前值超出 0 至 10 V"
    control.set_value(3.0)
    assert control.message.full == "0 至 10 V"
    for bad in (math.nan, math.inf):
        with pytest.raises(ParameterError):
            control.set_value(bad)
    assert control.value == 3


# --- 滑桿與旋鈕 ---


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_slider_drag(qtbot, make, orientation):
    control = make(Slider, orientation=orientation, step=1.0)
    slider = control.slider
    vertical = orientation == "vertical"
    slider.setSliderDown(True)
    slider.setSliderDown(False)
    assert control.seen == []
    # 由端點拖到另一端，途中的值都會送出，最後正好是上限。
    start = QPoint(slider.width() // 2, slider.height() - 6) if vertical else QPoint(6, 12)
    end = QPoint(start.x(), -50) if vertical else QPoint(slider.width() + 50, 12)
    middle = slider.rect().center()
    qtbot.mousePress(slider, LEFT, pos=start)
    qtbot.mouseMove(slider, middle)
    qtbot.mouseMove(slider, end)
    qtbot.mouseRelease(slider, LEFT, pos=end)
    assert len(control.seen) == 2
    assert 4 <= control.seen[0] <= 6 and control.seen[1] == 10
    assert control.field.text() == "10"


def test_knob_drag_does_not_jump_and_is_relative(qtbot, make):
    control = make(Knob)
    control.set_value(5.0)
    drag_knob(qtbot, control, (0, 0))
    assert control.seen == []
    drag_knob(qtbot, control, (0, -20), (20, -20), (0, 0))  # 200 點是全範圍
    assert control.seen == [6, 7, 5]
    drag_knob(qtbot, control, (0, -5000), (0, -4980))  # 超出端點後立即可以往回
    assert control.seen[3:] == [10, 9]


def test_knob_fine_adjustment(make):
    control = make(Knob)
    knob = control.slider

    def send(kind, y, buttons):
        point = QPointF(10, y)
        shift = Qt.KeyboardModifier.ShiftModifier
        event = QMouseEvent(kind, point, knob.mapToGlobal(point), LEFT, buttons, shift)
        QApplication.sendEvent(knob, event)

    send(QEvent.Type.MouseButtonPress, 50, LEFT)
    send(QEvent.Type.MouseMove, 30, LEFT)
    send(QEvent.Type.MouseButtonRelease, 30, Qt.MouseButton.NoButton)
    assert control.seen == [0.1]


@pytest.mark.parametrize("cls", SLIDING)
def test_other_mouse_buttons_do_nothing(qtbot, make, cls):
    control = make(cls)
    slider = control.slider
    qtbot.mousePress(slider, Qt.MouseButton.RightButton, pos=QPoint(5, 5))
    qtbot.mouseMove(slider, QPoint(40, 5))
    qtbot.mouseRelease(slider, Qt.MouseButton.RightButton, pos=QPoint(40, 5))
    assert control.seen == []


@pytest.mark.parametrize("cls", SLIDING)
def test_keyboard_on_sliders(qtbot, make, cls):
    control = make(cls)
    control.slider.setFocus()
    qtbot.keyClick(control.slider, Qt.Key.Key_Up)
    qtbot.keyClick(control.slider, Qt.Key.Key_PageUp)
    qtbot.keyClick(control.slider, Qt.Key.Key_End)
    qtbot.keyClick(control.slider, Qt.Key.Key_Home)
    assert control.seen == [0.1, 1.1, 10, 0]


@pytest.mark.parametrize("cls", SLIDING)
def test_program_updates_wait_for_the_drag_to_end(make, cls):
    control = make(cls)
    slider = control.slider
    slider.setSliderDown(True)
    slider.setSliderPosition(500)
    control.set_value(2.0)  # 例如較早送出的值才剛套用
    assert slider.sliderPosition() == 500
    slider.setSliderPosition(600)
    slider.setSliderDown(False)
    assert control.seen == [5, 6] and control.value == 6

    slider.setSliderDown(True)
    control.set_value(2.0)
    slider.setSliderDown(False)
    assert slider.sliderPosition() == 200
    assert control.seen == [5, 6] and control.value == 2


@pytest.mark.parametrize("cls", SLIDING)
def test_apply_on_release(qtbot, make, cls):
    control = make(cls, live=False)
    slider = control.slider
    slider.setSliderDown(True)
    slider.setSliderPosition(300)
    slider.setSliderPosition(700)
    assert control.seen == [] and control.value == 0
    assert control.field.text() == "7" and control.message.full == "放開後套用"
    control.set_value(1.0)
    assert control.field.text() == "7"
    slider.setSliderDown(False)
    assert control.seen == [7] and control.message.full == "0 至 10"
    assert slider.value() == 700
    slider.setFocus()
    qtbot.keyClick(slider, Qt.Key.Key_Home)  # 鍵盤操作沒有「放開」，立即套用
    assert control.seen == [7, 0]


@pytest.mark.parametrize("cls", SLIDING)
def test_disabling_cancels_an_unfinished_drag(make, cls):
    control = make(cls, live=False)
    control.slider.setSliderDown(True)
    control.slider.setSliderPosition(700)
    control.setEnabled(False)
    assert not control.slider.isSliderDown()
    assert control.seen == [] and control.value == 0
    assert control.field.text() == "0" and control.slider.value() == 0


def test_a_successful_operation_clears_the_previous_problem(qtbot, make):
    control = make(Slider)
    enter(qtbot, control, "99")
    leave(control)
    assert control.message.full.startswith("超出範圍")
    control.slider.setValue(500)
    assert control.seen == [5] and control.message.full == "0 至 10"


def test_knob_arc_starts_at_zero(make):
    assert make(Knob, minimum=-10.0, maximum=30.0).slider.origin == 0.25
    assert make(Knob, minimum=5.0).slider.origin == 0
    assert make(Knob, minimum=-10.0, maximum=-5.0).slider.origin == 1
    assert make(Knob, minimum=1.0, scale="log").slider.origin == 0


def test_wheel_needs_focus(make):
    for cls in (*SLIDING, NumberInput, Dropdown):
        control = make(cls)
        if cls is Dropdown:
            control.set_value(2.0)
        widget = {NumberInput: "field", Dropdown: "box"}.get(cls, "slider")
        widget = getattr(control, widget)
        wheel(widget)
        assert control.seen == [], cls
        widget.setFocus()
        wheel(widget)
        assert len(control.seen) == 1, cls


# --- 按鈕、開關、下拉選單 ---


def test_button_is_true_only_while_held(qtbot, make):
    control = make(Button, text="加料 & 混合")
    assert control.button.text() == "加料 && 混合"
    qtbot.mousePress(control.button, LEFT)
    assert control.value is True
    control.set_value(False)
    assert control.value is True
    qtbot.mouseRelease(control.button, LEFT)
    qtbot.keyPress(control.button, Qt.Key.Key_Space)
    qtbot.keyRelease(control.button, Qt.Key.Key_Space)
    assert control.seen == [True, False, True, False]


@pytest.mark.parametrize("cause", ["disable", "hide", "hide_window", "focus", "leave"])
def test_button_never_stays_pressed(qtbot, make, cause):
    control = make(Button)
    control.button.setFocus()
    if cause == "focus":
        qtbot.keyPress(control.button, Qt.Key.Key_Space)
    else:
        qtbot.mousePress(control.button, LEFT)
    assert control.seen == [True]
    match cause:
        case "disable":
            control.setEnabled(False)
        case "hide":
            control.hide()
        case "hide_window":
            control.window().close()
        case "focus":
            leave(control)
        case "leave":
            qtbot.mouseMove(control.button, QPoint(-100, -100))
    assert control.seen == [True, False] and control.value is False
    qtbot.mouseRelease(control.button, LEFT)
    assert control.seen == [True, False]


def test_hiding_releases_a_button_that_never_had_focus(qtbot, make):
    # 有些平台按下按鈕時不會取得焦點，因此不能只依靠失去焦點。
    control = make(Button)
    control.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    qtbot.mousePress(control.button, LEFT)
    control.hide()
    assert control.seen == [True, False]
    assert not control.button.isDown()


def test_switch_keeps_its_state(qtbot, make):
    control = make(Switch)
    qtbot.mouseClick(control.button, LEFT)
    control.button.setFocus()
    qtbot.keyClick(control.button, Qt.Key.Key_Space)
    qtbot.mouseClick(control.button, LEFT)
    assert control.seen == [True, False, True] and control.value is True
    control.setEnabled(False)
    qtbot.mouseClick(control.button, LEFT)
    assert control.value is True  # 停用時保持原來的狀態


def test_dropdown_selects_values_not_labels(qtbot, make):
    control = make(Dropdown, options="0.3 = 低速\n\n 2=高速 = 最大\n7")
    assert [control.box.itemText(i) for i in range(3)] == ["低速", "高速 = 最大", "7"]
    assert control.value == 0.3
    control.box.setFocus()
    qtbot.keyClick(control.box, Qt.Key.Key_Down)
    qtbot.keyClick(control.box, Qt.Key.Key_Down)
    control.box.activated.emit(2)  # 展開後選了同一項
    assert control.seen == [2, 7]
    control.set_value(0.1 * 3)  # 0.30000000000000004
    assert control.box.currentText() == "低速"


def test_dropdown_shows_a_value_that_is_not_an_option(make):
    control = make(Dropdown, options="a = 甲\nb = 乙", value_type="text")
    control.set_value("b")
    assert control.box.currentText() == "乙"
    control.set_value("c")
    assert control.box.currentIndex() == -1 and control.value == "c"
    assert control.box.placeholderText() == "（目前值 c）"
    control.box.activated.emit(0)
    assert control.seen == ["a"]


def test_dropdown_values_may_contain_equal_signs(make):
    options = "> = 大於\n>= = 大於或等於\n== = 等於\n!= = 不等於\n<==較小或相等\na = b = c\nd"
    control = make(Dropdown, options=options, value_type="text")
    assert control.offered() == (">", ">=", "==", "!=", "<=", "a", "d")
    shown = [control.box.itemText(i) for i in range(control.box.count())]
    assert shown == ["大於", "大於或等於", "等於", "不等於", "較小或相等", "b = c", "d"]


@pytest.mark.parametrize(
    ("options", "words"),
    [
        ("", "沒有任何選項"),
        ("快 = 1", "不是有效的數值"),
        ("nan = 甲", "不是有效的數值"),
        ("1 = 甲\n1.0 = 乙", "重複"),
        ("1 = 甲\n2 = 甲", "重複"),
    ],
)
def test_bad_options_are_explained(options, words):
    with pytest.raises(ParameterError, match=words):
        Dropdown({"options": options})


# --- 與模擬一起使用 ---


def test_slider_changes_a_running_model(qtbot, make):
    """拖動滑桿改變常數，積分的結果和逐段手算相同。"""
    model = Model(load_library())
    source = model.add("labcontrol.sources.constant", "輸入", {"value": 0.0})
    integrator = model.add("labcontrol.continuous.integrator", "積分")
    model.connect((source, "y"), (integrator, "u"))
    simulation = Simulation(compile_model(model), "0.01", "rk4")
    control = make(Slider)
    with Execution(simulation, speed=None) as execution:
        control.changed.connect(lambda v: execution.tune(source, {"value": v}))
        execution.start(paused=True)
        expected = 0.0
        for position in (300, 1000, 50):
            control.slider.setSliderDown(True)
            control.slider.setSliderPosition(position)
            control.slider.setSliderDown(False)
            for _ in range(100):
                execution.step()
            assert execution.wait(10)
            expected += position / 100
            names = [s.ref.block_id for s in simulation.plan.signals]
            assert execution.latest[1][names.index(integrator)] == pytest.approx(expected, abs=1e-9)
    assert control.seen == [3, 10, 0.5]
