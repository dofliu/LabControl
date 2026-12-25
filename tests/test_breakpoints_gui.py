"""方塊圖的斷點：以滑鼠與鍵盤設定，停住的時刻和矩陣的 RK4 步進公式比對。"""

from dataclasses import replace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter
from test_diagram_copy import choose
from test_probes import P, key, redo, response, scene, show, step, stop, undo
from test_subsystem import CONSTANT, cascade
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    COMPARE,
    GAIN,
    LIBRARY,
    PLAIN,
    SCOPE,
    build,
    click,
    middle,
    port,
    view,
    window,
)

from labcontrol.core.model import Model, PortRef, Severity
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.engine.breakpoints import Condition, Trigger
from labcontrol.engine.execution import RunState
from labcontrol.gui.breakpoint_dialog import BreakpointDialog

LONG = SimulationSettings("rk4", "0.1", "5")
B = Qt.Key.Key_B
FIRST, SECOND = PortRef("b2", "b5"), PortRef("b3", "b5")
ABOVE = Trigger.ABOVE


@pytest.fixture
def dialogs(monkeypatch):
    """依序處理開啟的對話框；沒有預期的對話框會失敗。"""
    actions = []
    monkeypatch.setattr(BreakpointDialog, "exec", lambda dialog: actions.pop(0)(dialog))
    yield actions
    assert not actions


def fill(trigger, value=None, signal=None):
    """選擇後按「設定」。"""

    def action(dialog):
        if signal is not None:
            dialog.signal_box.setCurrentText(signal)
        dialog.trigger_box.setCurrentText(trigger)
        if value is not None and dialog.value_box.currentWidget() is dialog.choice_box:
            dialog.choice_box.setCurrentText(value)
        elif value is not None:
            dialog.value_edit.setText(value)
        dialog.apply_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.message.text()

    return action


def markers(view):  # noqa: F811
    """目前這一層的標記：（模組，埠）→（有沒有作用，是否觸發）。"""
    items = scene(view)._breakpoint_items
    return {tuple(ref): (not item.problem, item.hit) for ref, item in items.items()}


def settle(window):  # noqa: F811
    assert window._execution.wait(20)
    window._refresh()
    return window._execution.status


def notices(window, text):  # noqa: F811
    return [n for n in window.messages.notices if text in n.text]


def first_step(limit, index):
    return next(n for n in range(100) if response(n)[index] > limit)


# --- 完整的操作 ---


def test_run_stops_when_the_condition_becomes_true(window, tmp_path, dialogs):  # noqa: F811
    """點選連線後按 B，執行後停在正確的一步；可以單步、繼續，結束後移除。"""
    show(window, tmp_path, cascade(), LONG)
    view = window.diagram
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    dialogs += [fill("大於", "1.5"), fill("大於", "2.5")]
    click(view, port(view, "b2", "b5", output=True, shift=(40, 0)))
    key(view, B)
    click(view, middle(view, "b3"))
    view.breakpoint_button.click()
    assert markers(view) == {tuple(FIRST): (True, False), tuple(SECOND): (True, False)}

    window.run_action.trigger()
    status = settle(window)
    count = first_step(1.5, 0)
    assert (status.state, status.time) == (RunState.PAUSED, count / 10)
    assert window.state_label.text() == "已暫停（斷點）"
    assert markers(view) == {tuple(FIRST): (True, True), tuple(SECOND): (True, False)}
    (notice,) = notices(window, "斷點成立")
    assert notice.text == (
        f"斷點成立：「甲：實際」大於 1.5，當時是 {response(count)[0]:.6g}（時間 {count / 10:.2f} 秒）"
    )
    assert notice.blocks == ("b2",)
    assert window.run_action.isEnabled() and window.run_action.text() == "繼續"
    assert window.step_action.isEnabled() and not window.pause_action.isEnabled()

    step(window)
    assert window._execution.status.time == (count + 1) / 10
    assert not notices(window, "斷點成立") and markers(view)[tuple(FIRST)] == (True, False)
    assert window.state_label.text() == "已暫停"

    window.run_action.trigger()
    status = settle(window)
    assert (status.state, status.time) == (RunState.PAUSED, first_step(2.5, 1) / 10)
    assert markers(view) == {tuple(FIRST): (True, False), tuple(SECOND): (True, True)}
    window.run_action.trigger()
    assert settle(window).state is RunState.FINISHED
    assert not notices(window, "斷點成立")
    assert [hit for _, hit in markers(view).values()] == [False, False]

    window.clear_breakpoints_action.trigger()
    assert not markers(view) and not window.clear_breakpoints_action.isEnabled()
    window.run_action.trigger()
    assert settle(window).state is RunState.FINISHED


def test_breakpoint_inside_a_subsystem_is_reached_from_the_message(window, tmp_path, dialogs):  # noqa: F811
    show(window, tmp_path, cascade(), LONG)
    view = window.diagram
    scene(view).open_level(("b3",))
    choose(view, "b4")
    dialogs.append(fill("大於", "1"))
    key(view, B)
    view.canvas.leave()
    assert not markers(view)
    window.run_action.trigger()
    assert settle(window).time == first_step(1, 1) / 10
    window.messages.go_on()
    assert scene(view).path == ("b3",) and scene(view).selection == ["b4"]
    assert markers(view) == {("b4", "y"): (True, True)}


def test_breakpoint_can_be_changed_and_removed_while_paused(window, tmp_path, dialogs):  # noqa: F811
    show(window, tmp_path, cascade(), LONG)
    view = window.diagram
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    step(window)
    choose(view, "b2")
    dialogs.append(fill("大於", "1"))
    key(view, B)
    window.run_action.trigger()
    assert settle(window).time == first_step(1, 0) / 10

    def change(dialog):
        assert dialog.trigger_box.currentText() == "大於" and dialog.value_edit.text() == "1"
        fill("大於", "2")(dialog)

    dialogs.append(change)
    key(view, B)
    window._refresh()
    assert not notices(window, "斷點成立") and markers(view) == {tuple(FIRST): (True, False)}
    window.run_action.trigger()
    assert settle(window).time == first_step(2, 0) / 10
    dialogs.append(lambda dialog: dialog.remove_button.click())
    key(view, B)
    assert not markers(view)
    window.run_action.trigger()
    assert settle(window).state is RunState.FINISHED


def test_message_keeps_the_value_at_the_hit(window, tmp_path):  # noqa: F811
    """停住後調整參數會改變目前值，訊息仍是觸發當時的值，不會自相矛盾。"""
    show(window, tmp_path, cascade(), LONG)
    scene(window.diagram).set_breakpoint(PortRef("b1", "y"), Condition(ABOVE, 2.0))
    window.run_action.trigger()
    assert settle(window).time == 0
    window._execution.tune("b1", {"value": 1.0})
    settle(window)
    assert window._execution.latest[1][0] == 1.0
    (notice,) = notices(window, "斷點成立")
    assert "當時是 3（時間 0.00 秒）" in notice.text


def test_hit_at_the_last_step_is_listed_with_the_outcome(window, tmp_path):  # noqa: F811
    show(window, tmp_path, cascade(), SimulationSettings("rk4", "0.1", "0.5"))
    limit = (response(4)[0] + response(5)[0]) / 2
    scene(window.diagram).set_breakpoint(FIRST, Condition(ABOVE, limit))
    window.run_action.trigger()
    assert settle(window).state is RunState.FINISHED
    assert len(notices(window, "斷點成立")) == 1
    window.run_action.trigger()  # 重新執行時清除
    assert not notices(window, "斷點成立")


def test_message_follows_each_run(window, tmp_path):  # noqa: F811
    """單步計算途中不閃爍；同一時刻再次觸發時使用新的數值；修改模型後清除。"""
    show(window, tmp_path, cascade(), LONG)
    source = PortRef("b1", "y")
    scene(window.diagram).set_breakpoint(source, Condition(ABOVE, 2.0))
    window.run_action.trigger()
    status = settle(window)
    window._show_hits(replace(status, state=RunState.RUNNING))
    assert len(notices(window, "當時是 3")) == 1
    stop(window)
    window._execution.tune("b1", {"value": 5.0})
    window.run_action.trigger()
    settle(window)
    assert [bool(notices(window, f"當時是 {x}")) for x in (3, 5)] == [False, True]
    stop(window)
    scene(window.diagram).configure("b1", "設定", {"value": 4.0})
    assert not notices(window, "斷點成立")
    assert markers(window.diagram) == {tuple(source): (True, False)}


def test_clearing_is_offered_only_when_there_are_breakpoints(window, tmp_path):  # noqa: F811
    show(window, tmp_path, cascade(), LONG)
    assert not window.clear_breakpoints_action.isEnabled()
    scene(window.diagram).set_breakpoint(FIRST, Condition(ABOVE, 2.0))
    assert window.clear_breakpoints_action.isEnabled()
    model, _ = build(SCOPE)  # 不能執行的模型，不會準備模擬
    show(window, tmp_path, model)
    assert not window._runnable and not window.clear_breakpoints_action.isEnabled()


# --- 沒有作用的斷點 ---


def test_breakpoints_without_effect_are_listed(window, tmp_path):  # noqa: F811
    """輸出沒有接到來源，或型別改變時說明原因；修正後恢復作用。"""
    show(window, tmp_path, cascade(), LONG)
    view = window.diagram
    scene(view).set_breakpoint(PortRef("b1", "y"), Condition(Trigger.EQUAL, 1))
    assert not notices(window, "沒有作用")
    scene(view).breakpoints[PortRef("b1", "y")] = Condition(ABOVE, float("inf"))
    window._apply_breakpoints()
    (notice,) = notices(window, "沒有作用")
    assert notice.severity is Severity.WARNING and notice.blocks == ("b1",)
    assert "不是有限的數值" in notice.text
    window.run_action.trigger()
    assert window._execution.status.hits == ()
    stop(window)
    scene(view).set_breakpoint(PortRef("b1", "y"), Condition(ABOVE, 1.0))
    assert not notices(window, "沒有作用")


def test_edits_keep_breakpoints_and_undo_restores_them(window, tmp_path):  # noqa: F811
    show(window, tmp_path, cascade(), LONG)
    view = window.diagram
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    scene(view).set_breakpoint(PortRef("b1", "y"), Condition(ABOVE, 3.5))
    scene(view).set_breakpoint(FIRST, Condition(ABOVE, 1.5))
    choose(view, "b2")
    key(view, Qt.Key.Key_Delete)
    assert markers(view) == {("b1", "y"): (True, False)}
    assert not notices(window, "沒有作用")  # 刪除的模組不必提醒
    undo(view)
    assert set(markers(view)) == {("b1", "y"), tuple(FIRST)}
    scene(view).configure("b1", "設定", {"value": 4.0})
    window.run_action.trigger()
    assert settle(window).hits == (PortRef("b1", "y"),)  # 修改後的模型仍使用同樣的斷點
    window.run_action.trigger()
    assert settle(window).hits == (FIRST,)
    stop(window)
    undo(view)
    window.run_action.trigger()
    assert settle(window).time == first_step(1.5, 0) / 10
    stop(window)
    redo(view)
    window.new_model()
    assert not scene(view).breakpoints and not window.clear_breakpoints_action.isEnabled()


# --- 對話框 ---


def test_dialog_offers_what_fits_the_signal(view, dialogs):  # noqa: F811
    model, c, compare, s = build(CONSTANT, COMPARE, SCOPE)
    model.connect((c, "y"), (compare, "u1"))
    model.connect((compare, "y"), (s, "u1"))
    view.set_model(model)
    choose(view, c, compare)

    def look(dialog):
        names = [dialog.signal_box.itemText(i) for i in range(dialog.signal_box.count())]
        assert names == ["常數：輸出", "比較：結果"]
        assert dialog.trigger_box.count() == len(Trigger)
        assert not dialog.remove_button.isEnabled()
        dialog.apply_button.click()  # 還沒有填值
        assert dialog.result() != dialog.DialogCode.Accepted
        assert "不是數值" in dialog.message.text()
        dialog.trigger_box.setCurrentText("等於")
        assert "很少剛好等於" in dialog.message.text()
        dialog.trigger_box.setCurrentText("改變")
        assert not dialog.value_edit.isEnabled() and dialog.message.isHidden()
        dialog.signal_box.setCurrentIndex(1)
        texts = [dialog.trigger_box.itemText(i) for i in range(dialog.trigger_box.count())]
        assert texts == ["等於", "改變"]
        fill("等於", "假")(dialog)

    def again(dialog):
        assert dialog.trigger_box.currentText() == "等於"
        assert dialog.choice_box.currentText() == "假"
        dialog.reject()

    dialogs += [look, again]
    key(view, B)
    expected = {PortRef(compare, "y"): Condition(Trigger.EQUAL, 0)}
    assert scene(view).breakpoints == expected
    choose(view, compare)
    key(view, B)
    assert scene(view).breakpoints == expected


def test_nothing_to_set(view, dialogs):  # noqa: F811
    model, s = build(SCOPE)
    inner = Model(LIBRARY)
    inner.add("labcontrol.subsystem.output", "輸出")
    empty = model.add_subsystem(inner, "空的")
    view.set_model(model)
    choose(view, s)
    key(view, B)
    assert "先選取" in view.canvas.notice.text()
    choose(view, empty)
    key(view, B)
    assert "還沒有接到訊號來源" in view.canvas.notice.text()


def test_holding_the_key_does_not_open_another_dialog(view, dialogs):  # noqa: F811
    model, c = build(CONSTANT)
    view.set_model(model)
    choose(view, c)
    key(view, B, repeat=True)  # 開啟對話框時會因為沒有預期的動作而失敗


def test_unit_and_names_come_from_the_real_source(window, tmp_path, dialogs):  # noqa: F811
    """子系統的埠沒有單位，改用產生訊號的埠；名稱不會被當成 HTML。"""
    model = Model(LIBRARY)
    pid = model.add("labcontrol.sources.clock", "<b>時鐘</b>")
    scope = model.add(SCOPE, "示波器")
    model.connect((pid, "y"), (scope, "u1"))
    show(window, tmp_path, model, LONG)
    view = window.diagram

    def look(dialog):
        assert dialog.value_label.text() == "值（s）"
        fill("大於或等於", "0.25")(dialog)

    dialogs.append(look)
    choose(view, pid)
    key(view, B)
    (item,) = scene(view)._breakpoint_items.values()
    assert "&lt;b&gt;時鐘&lt;/b&gt;" in item.toolTip() and "大於或等於 0.25 s" in item.toolTip()
    window.run_action.trigger()
    assert settle(window).time == pytest.approx(0.3)


# --- 畫面 ---


@pytest.mark.parametrize("zoom", [0.1, 0.3, 0.6, 1.0, 2.0])
def test_marker_is_drawn_on_the_wire_and_follows_the_block(view, zoom):  # noqa: F811
    model, c, s = build(CONSTANT, SCOPE)
    model.connect((c, "y"), (s, "u1"))
    view.set_model(model)
    scene(view).set_breakpoint(PortRef(c, "y"), Condition(ABOVE, 1.0))
    (item,) = scene(view)._breakpoint_items.values()
    for hit in (False, True):
        item.show_state("", "", hit)
        area = item.boundingRect()
        image = QImage(
            int(area.width() * zoom) + 2, int(area.height() * zoom) + 2, QImage.Format.Format_RGB32
        )
        image.fill(QColor("white"))
        painter = QPainter(image)
        painter.scale(zoom, zoom)
        painter.translate(-area.topLeft())
        item.paint(painter, None, view.canvas.viewport())
        painter.end()
        found = [
            (x, y)
            for x in range(image.width())
            for y in range(image.height())
            if (c0 := image.pixelColor(x, y)).red() > 150 and c0.green() < 90 and c0.blue() < 90
        ]
        assert len(found) >= 4
        yellow = [
            1
            for x in range(image.width())
            for y in range(image.height())
            if (c0 := image.pixelColor(x, y)).red() > 220 and c0.green() > 130 and c0.blue() < 120
        ]
        assert bool(yellow) == hit
        center = (area.height() * zoom) / 2
        assert abs(sum(y for _, y in found) / len(found) - center) < 1
    before = item.pos()
    choose(view, c)
    key(view, Qt.Key.Key_Down)
    assert item.pos().y() == before.y() + 10
    assert item.pos() == scene(view).port_position(PortRef(c, "y"), output=True)


def test_marker_without_effect_is_hollow(view):  # noqa: F811
    model, c = build(CONSTANT)
    view.set_model(model)
    scene(view).set_breakpoint(PortRef(c, "y"), Condition(ABOVE, 1.0))
    (item,) = scene(view)._breakpoint_items.values()
    centers = []
    for problem in ("", "<原因>"):
        item.show_state("", problem, False)
        image = QImage(60, 60, QImage.Format.Format_RGB32)
        painter = QPainter(image)
        painter.translate(0, 30)
        item.paint(painter, None, view.canvas.viewport())
        painter.end()
        centers.append(image.pixelColor(int(item.shape().boundingRect().center().x()), 30))
    assert centers[0].green() < 90 and centers[1].green() > 200
    assert "沒有作用：&lt;原因&gt;" in item.toolTip()


def test_marker_does_not_block_the_wire_or_the_port(view):  # noqa: F811
    model, c, g = build(CONSTANT, GAIN)
    model.connect((c, "y"), (g, "u"))
    view.set_model(model)
    scene(view).set_breakpoint(PortRef(c, "y"), Condition(ABOVE, 1.0))
    view.canvas.viewport().repaint()
    click(view, port(view, c, "y", output=True, shift=(16, 0)))
    assert [item.isSelected() for item in scene(view).links] == [True]
    menu = view.canvas.context_menu()
    assert next(a for a in menu.actions() if a.text() == "斷點…\tB").isEnabled()
    key(view, P)  # 探針與斷點可以同時存在
    assert len(scene(view)._probe_items) == len(markers(view)) == 1
