"""方塊圖的復原與重做：以滑鼠與鍵盤操作，和當時存檔的文字比對。"""

import math
import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    CLOCK,
    COMPARE,
    CTRL,
    EXAMPLES,
    GAIN,
    INTEGRATOR,
    LIBRARY,
    PLAIN,
    SCOPE,
    SINE,
    SUM,
    assert_in_step,
    build,
    click,
    finish,
    links,
    middle,
    move,
    port,
    press,
    release,
    view,
    window,
    wire,
)

from labcontrol.apps.binding import ParamBinding
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model, save_model
from labcontrol.engine.execution import RunState

SHIFT = Qt.KeyboardModifier.ShiftModifier


def undo(view, qtbot):
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, CTRL)


def redo(view, qtbot):
    qtbot.keyClick(view.canvas, Qt.Key.Key_Y, CTRL)


def enabled(view):
    return view.undo_button.isEnabled(), view.redo_button.isEnabled()


def drag(view, start, end):
    press(view, start)
    move(view, (start + end) / 2)
    move(view, end)
    release(view, end)


def selected(view):
    diagram = view.canvas.diagram
    return diagram.selection, [item.link for item in diagram.links if item.isSelected()]


def test_random_editing_undoes_to_the_original_and_redoes(view, qtbot):
    path = EXAMPLES / "dc_motor_speed.lcmodel"
    model = load_model(path, LIBRARY).model
    view.set_model(model)
    texts, rng = [dump_model(model)], random.Random(11)
    assert enabled(view) == (False, False)
    kinds = dict.fromkeys(["add", "wire", "drag", "nudge", "delete"], 0)
    diagram = view.canvas.diagram
    while len(texts) <= 90:
        kind = rng.choice(list(kinds))
        view.canvas.fit()
        if kind == "add":
            view.canvas.add_block(rng.choice([CLOCK, GAIN, SUM, SCOPE, COMPARE]))
        elif kind == "wire" and diagram.ports(output=True) and diagram.ports(output=False):
            source = rng.choice(diagram.ports(output=True))
            target = rng.choice(diagram.ports(output=False))
            wire(view, port(view, *source, output=True), port(view, *target))
        elif kind == "drag" and diagram.blocks:
            at = middle(view, rng.choice(list(diagram.blocks)))
            drag(view, at, at + QPoint(rng.randint(-90, 90), rng.randint(-90, 90)))
        elif kind in ("nudge", "delete"):
            diagram.clearSelection()
            pool = [*diagram.blocks.values()] + diagram.links * (kind == "delete")
            for item in rng.sample(pool, min(2, len(pool))):
                item.setSelected(True)
            key = Qt.Key.Key_Delete if kind == "delete" else Qt.Key.Key_Right
            qtbot.keyClick(view.canvas, key)
        if (text := dump_model(model)) != texts[-1]:
            texts.append(text)
            kinds[kind] += 1
    assert min(kinds.values()) >= 5
    for step, wanted in ((undo, texts[-2::-1]), (redo, texts[1:])):
        for text in wanted:
            step(view, qtbot)
            assert dump_model(model) == text
            assert_in_step(view, model)
            for block_id, item in view.canvas.diagram.blocks.items():
                assert item.pos() == QPointF(*model.position(block_id))
        assert enabled(view) == ((False, True) if step is undo else (True, False))
        step(view, qtbot)  # 沒有可以進行的步驟
        assert dump_model(model) == wanted[-1]
    # 走線只由模型與位置決定，因此和重新開啟時相同。
    shown = [item.points for item in view.canvas.diagram.links]
    view.set_model(model)
    assert [item.points for item in view.canvas.diagram.links] == shown
    assert enabled(view) == (False, False)


def test_buttons_and_keys_with_a_description_of_the_step(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    names = [model.node(i).name for i in (a, b)]
    wire(view, port(view, a, "y", output=True), port(view, b, "u"))
    assert f"連接「{names[0]}」到「{names[1]}」" in view.undo_button.toolTip()
    view.canvas.diagram.select_all()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert "刪除 2 個模組與 1 條連線" in view.undo_button.toolTip()
    qtbot.mouseClick(view.undo_button, Qt.MouseButton.LeftButton)
    assert "刪除 2 個模組與 1 條連線" in view.redo_button.toolTip()
    assert links(model) == [((a, "y"), (b, "u"))]
    undo(view, qtbot)
    assert links(model) == []
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, CTRL | SHIFT)
    assert links(model) == [((a, "y"), (b, "u"))]
    qtbot.mouseClick(view.redo_button, Qt.MouseButton.LeftButton)
    assert model.nodes == ()
    undo(view, qtbot)
    view.canvas.diagram.clearSelection()
    view.canvas.diagram.links[0].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert "刪除 1 條連線" in view.undo_button.toolTip()
    view.canvas.add_block(GAIN)
    assert f"加入「{model.nodes[-1].name}」" in view.undo_button.toolTip()
    assert not view.redo_button.isEnabled()  # 復原後再編輯，不能再重做


def test_names_in_the_description_are_plain_text(view):
    model, a, b = build(CLOCK, GAIN)
    model.rename(a, "<img src=x>")
    view.set_model(model)
    wire(view, port(view, a, "y", output=True), port(view, b, "u"))
    tip = view.undo_button.toolTip()
    assert "&lt;img src=x&gt;" in tip and "<img" not in tip


def test_what_changed_is_selected(view, qtbot):
    model, a, b, c = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    wire(view, port(view, a, "y", output=True), port(view, b, "u"))
    link = model.connections[0]
    click(view, middle(view, b))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    undo(view, qtbot)
    assert selected(view) == ([b], [link])
    click(view, middle(view, c))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Down)
    click(view, middle(view, a))
    undo(view, qtbot)
    assert selected(view) == ([c], [])
    undo(view, qtbot)  # 復原連接後沒有出現新的部分
    assert selected(view) == ([], [])
    redo(view, qtbot)
    assert selected(view) == ([], [link])


def test_holding_an_arrow_key_is_one_step(view, qtbot):
    model, block = build(GAIN)
    view.set_model(model)
    click(view, middle(view, block))

    def arrow(repeated):
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, PLAIN, "", repeated)
        QApplication.sendEvent(view.canvas, event)

    for repeated in (False, True, True, False):
        arrow(repeated)
    assert model.position(block) == (40, 0)
    undo(view, qtbot)
    assert model.position(block) == (30, 0)
    undo(view, qtbot)
    assert model.position(block) == (0, 0)
    assert enabled(view) == (False, True)


def test_cancelled_or_unchanged_operations_are_not_steps(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    at = middle(view, a)
    press(view, at)
    move(view, at + QPoint(60, 60))
    undo(view, qtbot)  # 拖曳途中不處理
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    release(view, at + QPoint(60, 60))
    press(view, at)
    move(view, at + QPoint(60, 60))
    move(view, at)
    release(view, at)
    wire(view, port(view, a, "y", output=True), QPoint(5, 5))
    assert enabled(view) == (False, False)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, CTRL)


def test_undo_during_a_drag_waits_until_it_ends(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    wire(view, port(view, a, "y", output=True), port(view, b, "u"))
    at = middle(view, a)
    press(view, at)
    move(view, at + QPoint(0, 80))
    undo(view, qtbot)
    assert len(model.connections) == 1
    release(view, at + QPoint(0, 80))
    assert model.position(a) == (0, 80)
    start = port(view, a, "y", output=True)
    press(view, start)
    move(view, start + QPoint(60, 40))
    undo(view, qtbot)
    assert model.position(a) == (0, 80)
    release(view, start + QPoint(60, 40))
    undo(view, qtbot)
    assert model.position(a) == (0, 0)


def test_undo_while_the_button_is_down_does_not_move_a_missing_block(view, qtbot):
    model, a = build(CLOCK)
    view.set_model(model)
    view.canvas.add_block(GAIN)
    added = model.nodes[-1].id
    at = middle(view, added)
    press(view, at)
    undo(view, qtbot)
    move(view, at + QPoint(80, 80))
    release(view, at + QPoint(80, 80))
    assert [node.id for node in model.nodes] == [a]
    assert_in_step(view, model)
    click(view, middle(view, a))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    at = middle(view, a)
    press(view, at)
    undo(view, qtbot)
    move(view, at + QPoint(80, 80))
    release(view, at + QPoint(80, 80))
    assert model.position(a) == (0, 0)


def test_the_block_on_top_stays_on_top(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    model.place({b: (30, 0)})
    view.set_model(model)
    view.canvas.diagram.blocks[a].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    undo(view, qtbot)
    diagram = view.canvas.diagram
    at = diagram.blocks[b].sceneBoundingRect().center()
    assert diagram.items(diagram.blocks[b].mapToScene(5, 5))[0] is diagram.blocks[b]
    assert diagram.block_at(at) == b


def test_view_scrolls_only_when_the_change_is_out_of_sight(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    click(view, middle(view, a))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Down)
    before = view.canvas.mapToScene(0, 0)
    undo(view, qtbot)
    assert view.canvas.mapToScene(0, 0) == before
    view.canvas._scroll(5000, 0)
    redo(view, qtbot)
    area = view.canvas.mapToScene(view.canvas.viewport().rect()).boundingRect()
    assert area.contains(view.canvas.diagram.blocks[a].sceneBoundingRect())


def test_buttons_leave_the_keyboard_and_the_zoom_alone(view, qtbot):
    model, a = build(CLOCK)
    view.set_model(model)
    view.canvas.setFocus()
    view.canvas.diagram.blocks[a].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Down)
    view.canvas.fit()
    qtbot.mouseClick(view.undo_button, Qt.MouseButton.LeftButton)
    assert view.focusWidget() is view.canvas  # 接著按 Ctrl+Y 仍有作用
    center = view.canvas.transform(), view.canvas.mapToScene(0, 0)
    view.resize(900, 600)
    assert (view.canvas.transform(), view.canvas.mapToScene(0, 0)) == center


def test_only_moves_can_be_undone_while_running(view, qtbot):
    model, a = build(CLOCK)
    view.set_model(model)
    view.canvas.add_block(GAIN)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    text = dump_model(model)
    view.set_editable(False)
    assert enabled(view) == (True, False)
    undo(view, qtbot)
    assert dump_model(model) != text
    assert enabled(view) == (False, True)  # 上一步是加入模組，要先停止
    undo(view, qtbot)
    assert len(model.nodes) == 2
    redo(view, qtbot)
    assert dump_model(model) == text
    undo(view, qtbot)
    view.set_editable(True)
    assert enabled(view) == (True, True)
    undo(view, qtbot)
    view.set_editable(False)
    assert enabled(view) == (False, False)
    redo(view, qtbot)
    assert len(model.nodes) == 1


# --- 主視窗 ---


def test_undone_deletion_runs_with_the_same_result_and_adjustment(window, qtbot, tmp_path):
    model, a, b, c, d = build(SINE, GAIN, INTEGRATOR, SCOPE)
    for source, target in ((a, b), (b, c), (c, d)):
        output = model.node(source).block.output_ports[0].name
        model.connect((source, output), (target, model.node(target).block.input_ports[0].name))
    path = tmp_path / "loop.lcmodel"
    save_model(path, model, SimulationSettings(stop_time="1"))
    assert window.open_file(path)
    item = window.panel.panel.add("number", {}, ParamBinding(b, "gain"))
    window._execution.tune(b, {"gain": 3.0})
    window.panel._show_adjusted()
    finish(window, qtbot)
    (first,) = window._execution.simulation.result.records
    diagram = window.diagram
    diagram.canvas.diagram.blocks[b].setSelected(True)
    qtbot.keyClick(diagram.canvas, Qt.Key.Key_Delete)
    assert not window.run_action.isEnabled()  # 積分沒有輸入
    undo(diagram, qtbot)
    assert window._execution.status.state is RunState.IDLE
    assert [item.current for item in window.panel.adjusted] == [3.0]
    assert item.linked
    finish(window, qtbot)
    (again,) = window._execution.simulation.result.records
    assert np.array_equal(again.time, first.time) and np.array_equal(again.values, first.values)
    # 3∫A·sin(ωt)dt = 3A(1 - cos(ωt))/ω，確認調整過的增益真的有作用
    params = model.node(a).block.params
    omega = 2 * math.pi * params["frequency"]
    exact = 3 * params["amplitude"] * (1 - np.cos(omega * again.time)) / omega
    assert np.max(np.abs(np.ravel(again.values) - exact)) < 1e-6
    # 改回原值之後，先前的調整不可再出現。
    window._execution.tune(b, {"gain": model.node(b).block.params["gain"]})
    window.panel._show_adjusted()
    diagram.canvas.add_block(GAIN)
    undo(diagram, qtbot)
    assert not window.panel.adjusted


def test_undoing_a_move_keeps_the_results(window, qtbot):
    assert window.open_file(EXAMPLES / "mass_spring_damper.lcmodel")
    finish(window, qtbot)
    execution = window._execution
    diagram = window.diagram
    next(iter(diagram.canvas.diagram.blocks.values())).setSelected(True)
    qtbot.keyClick(diagram.canvas, Qt.Key.Key_Down)
    undo(diagram, qtbot)
    assert window._execution is execution
    diagram.canvas.add_block(GAIN)
    undo(diagram, qtbot)
    assert window._execution is not execution and window.run_action.isEnabled()
