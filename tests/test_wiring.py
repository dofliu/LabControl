"""方塊圖的連接與刪除：以滑鼠和鍵盤操作，結果和以 Python 建立的模型及解析解比對。"""

import math
import random
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPalette
from PySide6.QtWidgets import QApplication

from labcontrol.apps.binding import ParamBinding
from labcontrol.apps.checking import prepare
from labcontrol.apps.diagram import WIDTH, port_offset
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.engine.execution import RunState
from labcontrol.gui.diagram_view import DiagramView
from labcontrol.gui.main_window import MainWindow

LIBRARY = load_library()
EXAMPLES = Path(__file__).parents[1] / "examples"
LEFT, RIGHT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
CTRL, PLAIN = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier
CLOCK, SINE = "labcontrol.sources.clock", "labcontrol.sources.sine"
GAIN, SUM = "labcontrol.math.gain", "labcontrol.math.sum"
INTEGRATOR, SCOPE = "labcontrol.continuous.integrator", "labcontrol.output.scope"
COMPARE = "labcontrol.logic.compare"


@pytest.fixture
def view(qtbot):
    view = DiagramView(LIBRARY)
    qtbot.addWidget(view)
    view.resize(1000, 700)
    view.show()
    return view


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.views.setCurrentWidget(window.diagram)
    yield window
    window.panel.panel.mark_saved()
    window.close()


def build(*types):
    """每列三個、互不相連的模組。"""
    model = Model(LIBRARY)
    ids = [model.add(type_id) for type_id in types]
    model.place({i: (200 * (n % 3), 150 * (n // 3)) for n, i in enumerate(ids)})
    return model, *ids


def send(view, kind, at, button=LEFT, buttons=LEFT, modifiers=PLAIN):
    target = view.canvas.viewport()
    at = QPointF(at)
    event = QMouseEvent(kind, at, target.mapToGlobal(at), button, buttons, modifiers)
    QApplication.sendEvent(target, event)


def press(view, at, modifiers=PLAIN):
    send(view, QEvent.Type.MouseButtonPress, at, modifiers=modifiers)


def move(view, at, buttons=LEFT):
    send(view, QEvent.Type.MouseMove, at, NONE, buttons)


def release(view, at, modifiers=PLAIN):
    send(view, QEvent.Type.MouseButtonRelease, at, LEFT, NONE, modifiers)


def click(view, at, modifiers=PLAIN):
    press(view, at, modifiers)
    release(view, at, modifiers)


def port(view, block_id, name, *, output=False, shift=(0, 0)):
    """埠在畫面上的位置，由模型的位置另外計算。"""
    model = view.canvas.diagram.model
    corner = model.position(block_id)
    offset = port_offset(model.node(block_id).block, name, output=output)
    return view.canvas.mapFromScene(corner.x + offset.x + shift[0], corner.y + offset.y + shift[1])


def middle(view, block_id):
    item = view.canvas.diagram.blocks[block_id]
    return view.canvas.mapFromScene(item.mapToScene(item.body.center()))


def wire(view, start, end):
    press(view, start)
    move(view, (start + end) / 2)
    move(view, end)
    release(view, end)


def links(model):
    return [(tuple(link.source), tuple(link.target)) for link in model.connections]


def assert_in_step(view, model):
    """畫面上的模組、連線與已連接的記號都和模型相同。"""
    diagram = view.canvas.diagram
    assert list(diagram.blocks) == [node.id for node in model.nodes]
    assert [item.link for item in diagram.links] == list(model.connections)
    shown = {item for item in diagram.items() if item.parentItem() is None}
    assert shown == {*diagram.blocks.values(), *diagram.links}
    used = {(ref.block_id, ref.port) for link in model.connections for ref in link}
    assert {(i, p) for i, item in diagram.blocks.items() for p in item.connected} == used


# --- 模型：不修改模型的檢查 ---


def test_connect_error_agrees_with_connect():
    types = [block.spec.type_id for block in LIBRARY]
    model = Model(LIBRARY)
    ids = [model.add(type_id) for type_id in types]
    refs = [
        (i, p.name)
        for i in ids
        for p in (*model.node(i).block.input_ports, *model.node(i).block.output_ports)
    ]
    refs += [(ids[0], "沒有"), ("b999", "y")]
    rng, seen = random.Random(1), {True: 0, False: 0}
    for _ in range(3000):
        source, target = rng.choice(refs), rng.choice(refs)
        before = links(model)
        error = model.connect_error(source, target)
        assert links(model) == before
        try:
            model.connect(source, target)
            found = None
        except LabControlError as raised:
            found = str(raised)
        assert found == (None if error is None else str(error))
        seen[found is None] += 1
    assert min(seen.values()) > 10
    clock = ids[types.index(CLOCK)]
    assert "沒有這個輸入埠" in str(model.connect_error((clock, "y"), (ids[0], "沒有")))
    assert "沒有識別碼為「b999」的模組" in str(model.connect_error((clock, "y"), ("b999", "y")))


# --- 連接 ---


@pytest.mark.parametrize("backward", [False, True])
def test_dragging_between_ports_connects_them(view, backward):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    edits = []
    view.edited.connect(lambda: edits.append(links(model)))
    ends = [port(view, clock, "y", output=True), port(view, gain, "u")]
    wire(view, *(reversed(ends) if backward else ends))
    expected = [((clock, "y"), (gain, "u"))]
    assert links(model) == expected
    assert edits == [expected]  # 只通知一次，而且模型已經改變
    assert_in_step(view, model)
    assert view.canvas.notice.isHidden()
    assert tuple(model.position(clock)) == (0, 0)  # 沒有移動模組


def test_nothing_changes_before_the_button_is_released(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    end = port(view, gain, "u")
    press(view, port(view, clock, "y", output=True))
    assert view.canvas.notice.isHidden()
    move(view, port(view, clock, "y", output=True, shift=(50, 40)))
    assert "拖到另一個模組的輸入埠" in view.canvas.notice.text()
    move(view, end)
    assert view.canvas.notice.isVisible()
    assert view.canvas.notice.text() == "放開後連接：「時鐘」的 y → 「增益」的 u"
    assert links(model) == []
    release(view, end)
    assert len(links(model)) == 1


def test_reason_is_shown_before_and_after_releasing_on_a_wrong_port(view):
    model, clock, gain, scope, other = build(CLOCK, GAIN, SCOPE, COMPARE)
    model.connect((clock, "y"), (gain, "u"))
    logic = model.add("labcontrol.logic.logic")
    model.place({logic: (200, 150)})
    view.set_model(model)
    before = links(model)
    cases = [
        (port(view, clock, "y", output=True), port(view, gain, "u"), "輸入已經接到"),
        (port(view, gain, "u"), port(view, clock, "y", output=True), "輸入已經接到"),
        (
            port(view, clock, "y", output=True),
            port(view, logic, model.node(logic).block.input_ports[0].name),
            "但來源是",
        ),
    ]
    for start, end, reason in cases:
        press(view, start)
        move(view, end)
        text = view.canvas.notice.text()
        assert text.startswith("不能連接") and reason in text and "修正方式" in text
        release(view, end)
        assert links(model) == before
        assert view.canvas.notice.isVisible()  # 放開後仍看得到原因
        assert view.canvas._notice_timer.isActive()
        click(view, QPoint(5, 5))
        assert view.canvas.notice.isHidden()
    assert_in_step(view, model)


def test_releasing_elsewhere_or_on_the_same_kind_of_port_does_nothing(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    start = port(view, clock, "y", output=True)
    # 空白處、起點的方塊、另一個輸出埠的外側。
    for end in (
        port(view, clock, "y", output=True, shift=(40, 200)),
        middle(view, clock),
        port(view, gain, "y", output=True, shift=(6, 0)),
    ):
        wire(view, start, end)
        assert links(model) == []
        assert view.canvas.notice.isHidden()
        assert view.canvas._wire is None


def test_releasing_on_a_block_uses_the_nearest_free_input(view):
    model, clock, total, sine = build(CLOCK, SUM, SINE)
    model.set_params(total, {"signs": "+++"})
    names = [p.name for p in model.node(total).block.input_ports]
    assert len(names) == 3
    model.connect((sine, "y"), (total, names[1]))
    view.set_model(model)
    start = port(view, clock, "y", output=True)
    low = port(view, total, names[1], shift=(WIDTH / 2, 6))  # 最近的已經使用，其次是第三個
    wire(view, start, low)
    assert links(model)[-1] == ((clock, "y"), (total, names[2]))
    wire(view, start, low)
    assert links(model)[-1] == ((clock, "y"), (total, names[0]))
    press(view, start)
    move(view, low)
    assert "輸入已經接到" in view.canvas.notice.text()
    release(view, low)
    assert len(links(model)) == 3
    assert_in_step(view, model)


def test_output_can_feed_its_own_input_only_when_aimed_at_the_port(view):
    model, delay = build("labcontrol.discrete.unit_delay")
    view.set_model(model)
    start = port(view, delay, "y", output=True)
    wire(view, start, middle(view, delay))
    assert links(model) == []
    wire(view, start, port(view, delay, "u"))
    assert links(model) == [((delay, "y"), (delay, "u"))]
    assert_in_step(view, model)


def test_clicking_a_port_without_dragging_is_an_ordinary_click(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    inside = port(view, gain, "u", shift=(4, 0))
    click(view, inside)
    assert view.canvas.diagram.selection == [gain]
    click(view, port(view, clock, "y", output=True, shift=(-4, 0)), CTRL)
    assert view.canvas.diagram.selection == [clock, gain]
    click(view, middle(view, clock))
    press(view, inside)
    move(view, inside + QPoint(2, 2))  # 輕微晃動
    release(view, inside + QPoint(2, 2))
    assert view.canvas.diagram.selection == [gain]
    assert links(model) == [] and view.canvas.notice.isHidden()


@pytest.mark.parametrize("zoom", [2.0, 0.5])
def test_port_area_and_the_rest_of_the_block(view, zoom):
    """埠的範圍以方塊圖的座標計算，縮小時外側加大；其餘部分仍是移動模組。"""
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    view.canvas.zoom_by(zoom)
    outside = max(12, 8 / zoom)
    for shift, hit in (
        ((outside - 2, 0), True),
        ((outside + 4, 0), False),
        ((-6, 0), True),
        ((-12, 0), False),
        ((0, 8), True),
        ((0, 14), False),
    ):
        press(view, port(view, clock, "y", output=True, shift=shift))
        assert (view.canvas._wire is not None) == hit, shift
        release(view, port(view, clock, "y", output=True, shift=shift))
    start = port(view, clock, "y", output=True, shift=(-12, 0))
    press(view, start)
    move(view, start + QPoint(40, 0))
    release(view, start + QPoint(40, 0))
    assert model.position(clock).x == 40 / zoom


def test_the_nearest_port_is_used_when_zoomed_out(view):
    model, clock, total, _ = build(CLOCK, SUM, SCOPE)
    model.set_params(total, {"signs": "+++"})
    names = [p.name for p in model.node(total).block.input_ports]
    view.set_model(model)
    view.canvas.zoom_by(0.3)  # 上下可接受 20 點，相鄰的埠也相距 20 點
    port_at = view.canvas.diagram.port_at
    for name in names:
        for shift in (-7, 0, 7):
            x, y = port_offset(model.node(total).block, name, output=False)
            at = QPointF(200 + x - 4, y + shift)
            assert port_at(at, view.canvas.zoom) == ((total, name), False)
    top = port_offset(model.node(total).block, names[0], output=False).y
    assert port_at(QPointF(196, top - 18), 0.3) == ((total, names[0]), False)
    assert port_at(QPointF(196, top - 18), 1.0) is None


def test_tiny_blocks_are_moved_instead_of_wired(view):
    model, clock, *_ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    view.canvas.zoom_by(0.2)
    press(view, port(view, clock, "y", output=True, shift=(-2, 0)))
    assert view.canvas._wire is None


def test_port_covered_by_another_block_cannot_be_used(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    model.place({gain: (60, 0)})  # 蓋住時鐘的輸出埠
    view.set_model(model)
    press(view, port(view, clock, "y", output=True))
    assert view.canvas._wire is None
    release(view, port(view, clock, "y", output=True))
    assert view.canvas.diagram.selection == [gain]


def test_escape_other_buttons_and_keys_during_wiring(view, qtbot):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    click(view, middle(view, gain))
    start, end = port(view, clock, "y", output=True), port(view, gain, "u")
    press(view, start)
    move(view, end)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert view.canvas.notice.isHidden()
    move(view, end)
    release(view, end)
    assert links(model) == []
    assert view.canvas.diagram.selection == [gain]  # 只取消連線，不清除選取
    press(view, start)
    move(view, end)
    for key in (Qt.Key.Key_Right, Qt.Key.Key_Delete):  # 拖曳途中不處理
        qtbot.keyClick(view.canvas, key)
    send(view, QEvent.Type.MouseButtonPress, end, RIGHT, LEFT | RIGHT)
    send(view, QEvent.Type.MouseButtonRelease, end, RIGHT, LEFT)
    assert links(model) == []
    assert tuple(model.position(gain)) == (200, 0)
    release(view, end)
    assert len(links(model)) == 1


def test_running_or_changing_the_model_stops_wiring(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    start, end = port(view, clock, "y", output=True), port(view, gain, "u")
    press(view, start)
    move(view, end)
    view.set_editable(False)
    assert view.canvas.notice.isHidden()
    release(view, end)
    wire(view, start, start + QPoint(0, 200))  # 執行中按在埠上是移動模組
    assert links(model) == []
    assert tuple(model.position(clock)) == (0, 200)
    view.set_editable(True)
    start = port(view, clock, "y", output=True)
    press(view, start)
    move(view, end)
    assert view.canvas._wire.end == (gain, "u")
    other, *_ = build(CLOCK, GAIN, SCOPE)
    view.set_model(other)
    assert view.canvas._wire is None and view.canvas.notice.isHidden()
    release(view, end)
    assert links(model) == links(other) == []
    press(view, port(view, "b1", "y", output=True))
    move(view, port(view, "b2", "u"))
    view.canvas.add_block(SINE)  # 例如以鍵盤由模組面板加入
    assert view.canvas._wire is None and view.canvas.notice.isHidden()
    release(view, port(view, "b2", "u"))
    assert links(other) == []


def test_pointer_shows_where_a_wire_can_start(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    cursor = view.canvas.viewport().cursor
    move(view, port(view, gain, "u"), NONE)
    assert cursor().shape() is Qt.CursorShape.CrossCursor
    move(view, middle(view, gain), NONE)
    assert cursor().shape() is not Qt.CursorShape.CrossCursor
    view.set_editable(False)
    move(view, port(view, gain, "u"), NONE)
    assert cursor().shape() is not Qt.CursorShape.CrossCursor


def test_preview_and_marks_are_drawn(view):
    model, clock, gain, logic = build(CLOCK, GAIN, "labcontrol.logic.logic")
    view.set_model(model)
    highlight = view.canvas.palette().color(QPalette.ColorRole.Highlight)

    def marked(at, radius=8):
        QApplication.processEvents()
        image = view.canvas.viewport().grab().toImage()
        return any(
            max(
                abs(a - b)
                for a, b in zip(
                    image.pixelColor(at + QPoint(x, y)).getRgb(), highlight.getRgb(), strict=True
                )
            )
            < 40
            for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
        )

    good = port(view, gain, "u")
    bad = port(view, logic, model.node(logic).block.input_ports[0].name)
    between = port(view, clock, "y", output=True, shift=(50, 0))
    assert not marked(good) and not marked(between, 2)
    press(view, port(view, clock, "y", output=True))
    move(view, port(view, clock, "y", output=True, shift=(30, 90)))
    assert marked(good) and not marked(bad)
    move(view, good)
    assert marked(between, 2)
    inside = port(view, gain, "u", shift=(20, 20))
    move(view, inside)  # 指到方塊的其他部分時，預覽接在埠上
    assert marked(between, 2) and not marked(inside, 2)
    release(view, inside)
    assert len(links(model)) == 1
    assert not marked(good) and not marked(between, 2)
    click(view, between)
    assert marked(between, 2)  # 選取的連線


# --- 選取與刪除 ---


def test_deleting_a_link_keeps_the_blocks(view, qtbot):
    model, clock, gain, scope = build(CLOCK, GAIN, SCOPE)
    model.connect((clock, "y"), (gain, "u"))
    model.connect((gain, "y"), (scope, "u1"))
    view.set_model(model)
    edits = []
    view.edited.connect(lambda: edits.append(1))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)  # 沒有選取
    click(view, port(view, clock, "y", output=True, shift=(50, 3)))
    assert [item.isSelected() for item in view.canvas.diagram.links] == [True, False]
    assert view.canvas.diagram.selection == []
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert links(model) == [((gain, "y"), (scope, "u1"))]
    assert edits == [1]
    assert_in_step(view, model)
    wire(view, port(view, clock, "y", output=True), port(view, gain, "u"))  # 可以重新連接
    assert len(links(model)) == 2


def test_editing_keeps_other_selected_links(view):
    model, clock, gain, scope = build(CLOCK, GAIN, SCOPE)
    model.connect((clock, "y"), (gain, "u"))
    view.set_model(model)
    view.canvas.diagram.links[0].setSelected(True)
    wire(view, port(view, gain, "y", output=True), port(view, scope, "u1"))
    assert [item.isSelected() for item in view.canvas.diagram.links] == [True, False]


def test_deleting_blocks_removes_their_links(view, qtbot):
    model, clock, gain, scope, sine = build(CLOCK, GAIN, SCOPE, SINE)
    model.set_params(scope, {"inputs": 2})
    model.connect((clock, "y"), (gain, "u"))
    model.connect((gain, "y"), (scope, "u1"))
    model.connect((sine, "y"), (scope, "u2"))
    view.set_model(model)
    click(view, middle(view, gain))
    for item in view.canvas.diagram.links:  # 同時選取要一起消失的連線
        item.setSelected(True)
    view.canvas.diagram.links[2].setSelected(False)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Backspace)
    assert [node.id for node in model.nodes] == [clock, scope, sine]
    assert links(model) == [((sine, "y"), (scope, "u2"))]
    assert_in_step(view, model)
    qtbot.keyClick(view.canvas, Qt.Key.Key_A, CTRL)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert model.nodes == () and model.connections == ()
    assert_in_step(view, model)


def test_delete_is_ignored_while_running_or_moving(view, qtbot):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    click(view, middle(view, gain))
    view.set_editable(False)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    view.set_editable(True)
    start = middle(view, gain)
    press(view, start)
    move(view, start + QPoint(50, 50))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    release(view, start + QPoint(50, 50))
    assert len(model.nodes) == 3
    assert tuple(model.position(gain)) == (250, 50)
    press(view, start + QPoint(50, 50))  # 按住但還沒移動
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    move(view, start)
    release(view, start)
    assert len(model.nodes) == 2
    assert_in_step(view, model)


def test_broken_link_can_be_deleted(view, qtbot):
    model, clock, scope = build(CLOCK, SCOPE)
    model.set_params(scope, {"inputs": 2})
    model.connect((clock, "y"), (scope, "u2"))
    model.set_params(scope, {"inputs": 1})
    view.set_model(model)
    (item,) = view.canvas.diagram.links
    assert item.broken
    item.setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert links(model) == []
    assert_in_step(view, model)


def test_random_editing_keeps_screen_and_model_in_step(view, qtbot):
    model = load_model(EXAMPLES / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)
    rng, types = random.Random(5), [CLOCK, GAIN, SUM, SCOPE, COMPARE]
    connected = deleted = 0
    for _ in range(150):
        choice, count = rng.random(), len(links(model))
        nodes = [node.id for node in model.nodes]
        if choice < 0.25:
            view.canvas.add_block(rng.choice(types))
            view.canvas.fit()
        elif choice < 0.8 and len(nodes) > 1:
            outputs = view.canvas.diagram.ports(output=True)
            inputs = view.canvas.diagram.ports(output=False)
            if not outputs or not inputs:
                continue
            source, target = rng.choice(outputs), rng.choice(inputs)
            ends = [port(view, *source, output=True), port(view, *target)]
            allowed = model.connect_error(source, target) is None
            # 埠可能被其他模組蓋住，因此只檢查真的指到的情形。
            canvas = view.canvas
            seen = [canvas._port_at(canvas.mapToScene(at)) for at in ends]
            wire(view, *(ends if rng.random() < 0.5 else reversed(ends)))
            if seen == [(source, True), (target, False)]:
                assert (len(links(model)) - count) == allowed
                connected += allowed
        else:
            view.canvas.diagram.clearSelection()
            pool = [*view.canvas.diagram.blocks.values(), *view.canvas.diagram.links]
            for item in rng.sample(pool, min(2, len(pool))):
                item.setSelected(True)
            qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
            deleted += 1
        assert_in_step(view, model)
    assert connected >= 10 and deleted >= 10


# --- 主視窗 ---


def finish(window, qtbot):
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    window.run_model()
    qtbot.waitUntil(lambda: not window._timer.isActive(), timeout=20_000)
    assert window._execution.status.state is RunState.FINISHED


def test_model_built_with_the_mouse_equals_the_python_model(window, qtbot, tmp_path):
    """正弦 → 積分 → 增益 → 示波器：∫sin(ωt)dt = (1 - cos(ωt))/ω。"""
    path, settings = tmp_path / "empty.lcmodel", SimulationSettings(step="0.01", stop_time="1")
    save_model(path, Model(LIBRARY), settings)
    assert window.open_file(path)
    view, model = window.diagram, window._opened.model
    chain = (SINE, INTEGRATOR, GAIN, SCOPE)
    for number, type_id in enumerate(chain):
        view.canvas.add_block(type_id, QPointF(view.canvas.mapFromScene(180 * number, 0)))
    view.canvas.fit()
    ids = [node.id for node in model.nodes]
    assert "輸入沒有連接" in window.messages.toPlainText()
    assert not window.run_action.isEnabled()
    pairs = [("y", "u"), ("y", "u"), ("y", "u1")]
    for (a, b), (out, into) in zip(pairwise(ids), pairs, strict=True):
        wire(view, port(view, a, out, output=True), port(view, b, into))
    assert "3 條連線" in window.summary.text()
    assert window.run_action.isEnabled()

    python = Model(LIBRARY)
    twin = [python.add(type_id) for type_id in chain]
    for (a, b), (out, into) in zip(pairwise(twin), pairs, strict=True):
        python.connect((a, out), (b, into))
    assert links(python) == links(model)
    finish(window, qtbot)
    simulation = prepare(python, settings)
    simulation.run(1.0)
    (ours,), (theirs,) = window._execution.simulation.result.records, simulation.result.records
    assert np.array_equal(ours.time, theirs.time)
    assert np.array_equal(ours.values, theirs.values)
    params = model.node(ids[0]).block.params
    amplitude, omega = params["amplitude"], 2 * math.pi * params["frequency"]
    exact = amplitude * (1 - np.cos(omega * ours.time)) / omega
    assert np.max(np.abs(np.ravel(ours.values) - exact)) < 1e-6


def test_deleting_an_adjusted_block_keeps_the_other_adjustments(window, qtbot, tmp_path):
    model = Model(LIBRARY)
    ids = [model.add("labcontrol.sources.constant", name) for name in ("甲", "乙")]
    scope = model.add(SCOPE, "示波器", {"inputs": 2})
    for number, block_id in enumerate(ids, 1):
        model.connect((block_id, "y"), (scope, f"u{number}"))
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="0.1"))
    window.open_file(path)
    items = [window.panel.panel.add("number", {}, ParamBinding(i, "value")) for i in ids]
    for block_id in ids:
        window._execution.tune(block_id, {"value": 7.0})
    window.panel._show_adjusted()
    view = window.diagram
    view.canvas.diagram.blocks[ids[0]].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert window._execution is None and "輸入沒有連接" in window.messages.toPlainText()
    wire(view, port(view, ids[1], "y", output=True), port(view, scope, "u1"))
    assert window._execution.params(ids[1])["value"] == 7.0
    assert [item.linked for item in items] == [False, True]
    view.canvas.diagram.blocks[ids[1]].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)  # 無法執行時再刪除仍有調整的模組
    view.canvas.diagram.blocks[scope].setSelected(True)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    view.canvas.add_block(CLOCK)
    assert window.run_action.isEnabled()
    finish(window, qtbot)


def test_editing_is_disabled_until_the_run_stops(window, qtbot):
    window.open_file(EXAMPLES / "rc_circuit.lcmodel")
    model, view = window._opened.model, window.diagram
    before = links(model)
    window.endless_box.setChecked(True)
    window.run_model()
    view.canvas.diagram.select_all()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    window.pause_model()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert links(model) == before
    window.stop_model()
    qtbot.waitUntil(lambda: not window._timer.isActive(), timeout=20_000)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert model.nodes == ()
    assert "0 個模組" in window.summary.text()


def test_names_in_the_notice_are_plain_text(view):
    model, clock, gain, _ = build(CLOCK, GAIN, SCOPE)
    model.rename(gain, "<b>粗體</b>")
    view.set_model(model)
    press(view, port(view, clock, "y", output=True))
    move(view, port(view, gain, "u"))
    assert "<b>粗體</b>" in view.canvas.notice.text()
    assert view.canvas.notice.textFormat() is Qt.TextFormat.PlainText
    area = view.canvas.viewport().rect()
    for width in (1000, 420):  # 改變大小時仍在畫布內
        view.resize(width, 500)
        QApplication.processEvents()
        area = view.canvas.viewport().rect()
        assert area.contains(view.canvas.notice.geometry())
    assert isinstance(view.canvas._wire.start, PortRef)


# --- 由連線拉出分支 ---


def branched(view, *, second=True):
    """一個時鐘接到上下兩個增益，另有一個未連接的增益。"""
    model = Model(LIBRARY)
    clock, upper, lower, spare = (model.add(kind) for kind in (CLOCK, GAIN, GAIN, GAIN))
    model.connect((clock, "y"), (upper, "u"))
    if second:
        model.connect((clock, "y"), (lower, "u"))
    model.place({clock: (0, 0), upper: (240, 0), lower: (240, 120), spare: (240, 240)})
    view.set_model(model)
    return model, (clock, upper, lower, spare)


def on_screen(view, x, y):
    return view.canvas.mapFromScene(QPointF(x, y))


def press_move_release(view, start, end, qtbot):
    port = view.canvas.viewport()
    qtbot.mousePress(port, LEFT, pos=start)
    for at in (start + QPoint(15, 15), end):
        move = QMouseEvent(
            QEvent.Type.MouseMove, QPointF(at), port.mapToGlobal(QPointF(at)), NONE, LEFT, PLAIN
        )
        QApplication.sendEvent(port, move)
    qtbot.mouseRelease(port, LEFT, pos=end)


def test_dragging_from_a_link_adds_a_branch(view, qtbot):
    model, (clock, upper, _, spare) = branched(view, second=False)
    press_move_release(view, on_screen(view, 160, 30), on_screen(view, 240, 270), qtbot)
    assert links(model) == [((clock, "y"), (upper, "u")), ((clock, "y"), (spare, "u"))]
    first, second = view.canvas.diagram.links
    assert first.dots == second.dots and len(first.dots) == 1
    assert first.points[0] == second.points[0]


def test_branch_only_connects_to_free_inputs(view, qtbot):
    model, (_, upper, _, _) = branched(view)
    before = links(model)
    press_move_release(view, on_screen(view, 130, 30), on_screen(view, 290, 30), qtbot)
    assert links(model) == before and "不能連接" in view.canvas.notice.text()
    press_move_release(view, on_screen(view, 130, 30), on_screen(view, 40, 200), qtbot)
    assert links(model) == before  # 在空白處放開
    view.set_editable(False)
    press_move_release(view, on_screen(view, 130, 30), on_screen(view, 240, 270), qtbot)
    assert links(model) == before


def test_shared_part_selects_every_link_through_it(view, qtbot):
    model, _ = branched(view)
    port = view.canvas.viewport()
    items = view.canvas.diagram.links
    (dot,) = items[0].dots
    trunk = on_screen(view, (100 + dot.x) / 2, 30)
    only_upper = on_screen(view, dot.x + 7, 30)  # 避開轉角與埠的範圍
    only_lower = on_screen(view, dot.x, 90)

    def chosen():
        return [item.isSelected() for item in items]

    qtbot.mouseClick(port, LEFT, pos=trunk)
    assert chosen() == [True, True]
    assert {item.zValue() for item in items} == {-0.5}
    qtbot.mouseClick(port, LEFT, pos=only_upper)
    assert chosen() == [True, False]
    qtbot.mouseClick(port, LEFT, CTRL, pos=only_lower)
    assert chosen() == [True, True]
    qtbot.mouseClick(port, LEFT, CTRL, pos=trunk)
    assert chosen() == [False, False]
    qtbot.mouseClick(port, LEFT, pos=trunk)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert links(model) == []


def test_lines_are_routed_again_after_moving(view, qtbot):
    """移到連線上的模組，放開後連線繞過它；取消時回到原本的走法。"""
    model, (_, _, _, spare) = branched(view)
    diagram = view.canvas.diagram
    before = [list(item.points) for item in diagram.links]
    port = view.canvas.viewport()
    body = on_screen(view, 290, 270)
    start, target = diagram.blocks[spare].pos(), on_screen(view, 170, 30)
    qtbot.mousePress(port, LEFT, pos=body)
    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(target), port.mapToGlobal(QPointF(target)), NONE, LEFT, PLAIN
    )
    QApplication.sendEvent(port, move)
    assert diagram.blocks[spare].pos() != start
    assert [item.points for item in diagram.links] == before  # 不相連的連線放開後才重算
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    qtbot.mouseRelease(port, LEFT, pos=target)
    assert [item.points for item in diagram.links] == before
    qtbot.mousePress(port, LEFT, pos=body)
    QApplication.sendEvent(port, move)
    qtbot.mouseRelease(port, LEFT, pos=target)
    assert [item.points for item in diagram.links] != before
    # 畫面和直接開啟這個模型相同。
    shown = [(item.link, item.points, item.dots) for item in diagram.links]
    view.set_model(model)
    assert [(item.link, item.points, item.dots) for item in view.canvas.diagram.links] == shown


def drawn(view):
    return [(item.link, item.points, item.dots) for item in view.canvas.diagram.links]


def test_lines_after_nudging_or_cancelling_match_a_reopened_model(view):
    model = load_model(EXAMPLES / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)
    diagram, before = view.canvas.diagram, drawn(view)
    changed = 0
    for block_id in list(diagram.blocks):
        start = model.position(block_id)
        diagram.clearSelection()
        diagram.press(diagram.blocks[block_id], QPointF(0, 0))
        diagram.drag_to(QPointF(170, 130), True)
        changed += drawn(view) != before
        diagram.cancel()
        assert drawn(view) == before
        diagram.nudge(170, 130)
        shown = drawn(view)
        diagram.set_model(model)
        assert drawn(view) == shown
        model.place({block_id: start})
        diagram.set_model(model)
        assert drawn(view) == before
    assert changed == len(diagram.blocks)


def test_crossing_of_different_outputs_selects_one(view, qtbot):
    model = Model(LIBRARY)
    a, b, c, d = (model.add(kind) for kind in (CLOCK, CLOCK, GAIN, GAIN))
    model.connect((a, "y"), (d, "u"))
    model.connect((b, "y"), (c, "u"))
    model.place({a: (0, 0), b: (0, 200), c: (400, 0), d: (400, 200)})
    view.set_model(model)
    items = view.canvas.diagram.links
    crossing = next(
        QPointF(x, y)
        for first, second in (items, items[::-1])
        for (x, y1), (x2, y2) in pairwise(first.points)
        for (x3, y), (x4, y4) in pairwise(second.points)
        if x == x2 and y == y4 and min(y1, y2) < y < max(y1, y2) and min(x3, x4) < x < max(x3, x4)
    )
    assert len(view.canvas.diagram.links_at(crossing)) == 2
    assert not any(item.dots for item in items)
    qtbot.mouseClick(view.canvas.viewport(), LEFT, pos=view.canvas.mapFromScene(crossing))
    assert [item.isSelected() for item in items].count(True) == 1


def test_block_on_top_of_a_link_is_moved_instead_of_branching(view, qtbot):
    model, (_, _, lower, spare) = branched(view, second=False)
    model.place({spare: (90, 0)})  # 蓋住輸出埠旁的連線
    view.set_model(model)
    before = links(model)
    assert view.canvas.diagram.links_at(QPointF(104, 30)) == []
    press_move_release(view, on_screen(view, 104, 30), on_screen(view, 104, 230), qtbot)
    assert links(model) == before and model.position(spare) == (90, 200)


@pytest.mark.parametrize("key", [CTRL, Qt.KeyboardModifier.ShiftModifier])
def test_modifier_keys_select_instead_of_branching(view, qtbot, key):
    model, (*_, spare) = branched(view, second=False)
    port, start = view.canvas.viewport(), on_screen(view, 160, 30)
    qtbot.mousePress(port, LEFT, key, pos=start)
    assert view.canvas._wire is None
    qtbot.mouseRelease(port, LEFT, key, pos=start)


def test_broken_link_has_no_branch(view, qtbot):
    model, (clock, upper, *_) = branched(view, second=False)
    view.canvas.diagram.links[0].broken = True
    qtbot.mousePress(view.canvas.viewport(), LEFT, pos=on_screen(view, 160, 30))
    assert view.canvas._wire is None
    qtbot.mouseRelease(view.canvas.viewport(), LEFT, pos=on_screen(view, 160, 30))


def test_branch_point_and_preview_are_drawn(view, qtbot):
    branched(view)
    (dot,) = view.canvas.diagram.links[0].dots
    port = view.canvas.viewport()

    def color(x, y):
        at = on_screen(view, x, y)
        return port.grab().toImage().pixelColor(at)

    base = view.palette().color(QPalette.ColorRole.Base)
    # 連線往左、右、下，正上方只有圓點會塗到。
    assert color(dot.x, dot.y - 2).lightness() < base.lightness() - 60
    start = on_screen(view, 130, 30)
    qtbot.mousePress(port, LEFT, pos=start)
    end = start + QPoint(0, 100)
    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(end), port.mapToGlobal(QPointF(end)), NONE, LEFT, PLAIN
    )
    QApplication.sendEvent(port, move)
    image = port.grab().toImage()
    column = [image.pixelColor(start + QPoint(0, dy)) for dy in range(10, 90)]
    assert sum(c.lightness() < base.lightness() - 60 for c in column) > 20  # 由按下的位置拉出虛線
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    qtbot.mouseRelease(port, LEFT, pos=end)
