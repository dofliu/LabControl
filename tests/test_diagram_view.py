"""方塊圖的畫面：以滑鼠與鍵盤操作，和預期的座標比對；外觀以畫面像素檢查。"""

import random
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QFocusEvent, QImage, QMouseEvent, QPainter, QPalette, QWheelEvent
from PySide6.QtWidgets import QApplication

from labcontrol.apps.diagram import GRID, WIDTH, block_height, port_offset
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import load_model, parse_model
from labcontrol.engine.execution import RunState
from labcontrol.gui.diagram_view import MAX_ZOOM, MIN_ZOOM, DiagramView
from labcontrol.gui.main_window import MainWindow

LIBRARY = load_library()
ROOT = Path(__file__).parents[1]
LEFT, MIDDLE = Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton
CTRL, PLAIN = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier


@pytest.fixture
def view(qtbot):
    view = DiagramView(LIBRARY)
    qtbot.addWidget(view)
    view.resize(900, 700)
    view.show()
    return view


def chain():
    """時鐘 → 增益 → 示波器，位置固定。"""
    model = Model(LIBRARY)
    a = model.add("labcontrol.sources.clock", "時鐘")
    b = model.add("labcontrol.math.gain", "增益")
    c = model.add("labcontrol.output.scope", "示波器")
    model.connect((a, "y"), (b, "u"))
    model.connect((b, "y"), (c, "u1"))
    model.place({a: (0, 0), b: (200, 0), c: (400, 100)})
    return model, a, b, c


def center(view, block_id):
    item = view.canvas.diagram.blocks[block_id]
    return view.canvas.mapFromScene(item.mapToScene(item.body.center()))


def send(view, kind, at, button=LEFT, buttons=LEFT, modifiers=PLAIN):
    target = view.canvas.viewport()
    at = QPointF(at)
    event = QMouseEvent(kind, at, target.mapToGlobal(at), button, buttons, modifiers)
    QApplication.sendEvent(target, event)


def press(view, at, button=LEFT, modifiers=PLAIN):
    send(view, QEvent.Type.MouseButtonPress, at, button, button, modifiers)


def move(view, at, button=LEFT, modifiers=PLAIN):
    send(view, QEvent.Type.MouseMove, at, Qt.MouseButton.NoButton, button, modifiers)


def release(view, at, button=LEFT, modifiers=PLAIN):
    none = Qt.MouseButton.NoButton
    send(view, QEvent.Type.MouseButtonRelease, at, button, none, modifiers)


def drag(view, start, offset, button=LEFT, modifiers=PLAIN):
    press(view, start, button, modifiers)
    for part in (0.5, 1):
        move(view, start + QPoint(*(round(d * part) for d in offset)), button, modifiers)
    release(view, start + QPoint(*offset), button, modifiers)


def click(view, at, modifiers=PLAIN):
    press(view, at, modifiers=modifiers)
    release(view, at, modifiers=modifiers)


def places(model):
    return [tuple(model.position(node.id)) for node in model.nodes]


def assert_links_attached(view, model):
    """每條連線的兩端都在畫面上的埠。"""
    diagram = view.canvas.diagram
    assert [item.link for item in diagram.links] == list(model.connections)
    for item in diagram.links:
        ends = (
            (item.link.source, item.points[0], True),
            (item.link.target, item.points[-1], False),
        )
        for ref, point, output in ends:
            offset = port_offset(model.node(ref.block_id).block, ref.port, output=output)
            corner = diagram.blocks[ref.block_id].pos()
            assert point == (corner.x() + offset.x, corner.y() + offset.y)


# --- 選取 ---


def test_selecting_with_mouse_and_keyboard(view, qtbot):
    model, a, b, c = chain()
    view.set_model(model)
    diagram = view.canvas.diagram
    click(view, center(view, b))
    assert diagram.selection == [b]
    click(view, center(view, c), CTRL)
    assert diagram.selection == [b, c]
    click(view, center(view, b), CTRL)
    assert diagram.selection == [c]
    qtbot.keyClick(view.canvas, Qt.Key.Key_A, CTRL)
    assert diagram.selection == [a, b, c]
    click(view, center(view, a))  # 沒有移動時，點選其中一個只留下它
    assert diagram.selection == [a]
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert diagram.selection == []
    # 由空白處框住前兩個模組。
    corner = view.canvas.mapFromScene(-15, -15)
    drag(view, corner, (330, 100))
    assert diagram.selection == [a, b]
    click(view, corner)
    assert diagram.selection == []
    assert places(model) == [(0, 0), (200, 0), (400, 100)]


def test_name_below_a_block_does_not_take_clicks(view):
    model, a, *_ = chain()
    view.set_model(model)
    click(view, view.canvas.mapFromScene(50, block_height(model.node(a).block) + 10))
    assert view.canvas.diagram.selection == []


# --- 移動 ---


def test_dragging_back_to_the_start_keeps_the_selection(view):
    model, a, b, c = chain()
    view.set_model(model)
    view.canvas.diagram.select_all()
    start = center(view, b)
    press(view, start)
    move(view, start + QPoint(60, 0))
    move(view, start)
    release(view, start)
    assert view.canvas.diagram.selection == [a, b, c]
    assert places(model) == [(0, 0), (200, 0), (400, 100)]


def test_dragging_snaps_to_the_grid_and_links_follow(view):
    model, _, b, _ = chain()
    view.set_model(model)
    start = center(view, b)
    press(view, start)
    move(view, start + QPoint(43, 58))
    assert view.canvas.diagram.blocks[b].pos() == QPointF(240, 60)
    assert_links_attached(view, model)
    assert model.position(b) == (200, 0)  # 放開之前不寫入模型
    release(view, start + QPoint(43, 58))
    assert model.position(b) == (240, 60)
    assert view.canvas.diagram.selection == [b]


def test_selected_blocks_move_together(view):
    model, a, b, c = chain()
    model.place({c: (403, 97)})  # 不在格線上的模組保持相對位置
    view.set_model(model)
    click(view, center(view, b))
    drag(view, center(view, c), (30, 0), modifiers=CTRL)  # 按住 Ctrl 拖曳時一併選取
    assert view.canvas.diagram.selection == [b, c]
    assert places(model) == [(0, 0), (227, 3), (430, 100)]
    drag(view, center(view, a), (0, 50))  # 拖曳沒有選取的模組時，只移動它
    assert view.canvas.diagram.selection == [a]
    assert places(model) == [(0, 50), (227, 3), (430, 100)]
    assert_links_attached(view, model)


def test_small_shake_is_a_click(view):
    model, _, b, _ = chain()
    model.place({b: (203, 4)})
    view.set_model(model)
    drag(view, center(view, b), (3, 3))
    assert model.position(b) == (203, 4)
    assert view.canvas.diagram.selection == [b]


def test_escape_cancels_the_drag(view, qtbot):
    model, _, b, c = chain()
    view.set_model(model)
    start = center(view, b)
    press(view, start)
    move(view, start + QPoint(60, 60))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)  # 拖曳途中不處理方向鍵
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert view.canvas.diagram.blocks[b].pos() == QPointF(200, 0)
    move(view, start + QPoint(90, 90))  # 還沒放開滑鼠，不會再次開始
    release(view, start + QPoint(90, 90))
    assert places(model) == [(0, 0), (200, 0), (400, 100)]
    assert_links_attached(view, model)
    drag(view, center(view, c), (20, 0))  # 之後可以正常拖曳
    assert model.position(c) == (420, 100)


def test_arrow_keys_move_the_selection(view, qtbot):
    model, _, b, _ = chain()
    view.set_model(model)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)  # 沒有選取
    click(view, center(view, b))
    for key in (Qt.Key.Key_Right, Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Left):
        qtbot.keyClick(view.canvas, key)
    assert places(model) == [(0, 0), (210, 10), (400, 100)]
    assert_links_attached(view, model)
    for _ in range(80):  # 移出畫面時，畫面跟著移動
        qtbot.keyClick(view.canvas, Qt.Key.Key_Down)
    assert view.canvas.viewport().rect().contains(center(view, b))


def test_opening_another_model_during_a_drag(view):
    model, _, b, _ = chain()
    view.set_model(model)
    start = center(view, b)
    press(view, start)
    move(view, start + QPoint(60, 60))
    other, *_ = chain()
    view.set_model(other)
    move(view, start + QPoint(90, 90))
    release(view, start + QPoint(90, 90))
    assert places(model) == places(other) == [(0, 0), (200, 0), (400, 100)]


def test_random_operations_keep_screen_and_model_in_step(view, qtbot):
    model = load_model(ROOT / "examples" / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)
    rng, ids = random.Random(3), [node.id for node in model.nodes]
    keys = (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_Escape, Qt.Key.Key_Home)
    for _ in range(80):
        choice = rng.random()
        visible = [i for i in ids if view.canvas.viewport().rect().contains(center(view, i))]
        if choice < 0.5 and visible:
            offset = rng.randint(-150, 150), rng.randint(-150, 150)
            modifiers = rng.choice((CTRL, PLAIN))
            drag(view, center(view, rng.choice(visible)), offset, modifiers=modifiers)
        elif choice < 0.7:
            view.canvas.zoom_by(rng.uniform(0.6, 1.6))
        else:
            qtbot.keyClick(view.canvas, rng.choice(keys))
        for block_id in ids:
            shown = view.canvas.diagram.blocks[block_id].pos()
            assert model.position(block_id) == (shown.x(), shown.y())
        assert_links_attached(view, model)


# --- 平移與縮放 ---


def wheel(view, at, notches):
    target = view.canvas.viewport()
    event = QWheelEvent(
        QPointF(at),
        target.mapToGlobal(QPointF(at)),
        QPoint(),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        PLAIN,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(target, event)


def test_wheel_zooms_around_the_pointer(view):
    model, *_ = chain()
    view.set_model(model)
    at = QPoint(123, 456)
    fixed = view.canvas.mapToScene(at)
    for notches, zoom in ((1, 1.25), (2, 1.25**3), (-4, 0.8)):
        wheel(view, at, notches)
        assert view.canvas.zoom == pytest.approx(zoom)
        apart = view.canvas.mapToScene(at) - fixed
        assert apart.manhattanLength() <= 4 / zoom  # 捲動只能到整數像素
    assert view.zoom_label.text() == "80%"
    for notches, limit, button in (
        (50, MAX_ZOOM, view.in_button),
        (-90, MIN_ZOOM, view.out_button),
    ):
        wheel(view, at, notches)
        assert view.canvas.zoom == limit
        assert not button.isEnabled()
    view.fit_button.click()
    assert view.canvas.zoom == 1


def test_dragging_uses_model_units_when_zoomed(view):
    model, _, b, _ = chain()
    view.set_model(model)
    view.canvas.zoom_by(0.5)
    drag(view, center(view, b), (50, 25))
    assert model.position(b) == (300, 50)


@pytest.mark.parametrize("space", [False, True])
def test_panning(view, qtbot, space):
    model, _, b, _ = chain()
    view.set_model(model)
    before = center(view, b)
    if space:
        qtbot.keyPress(view.canvas, Qt.Key.Key_Space)
    drag(view, before, (-70, 40), LEFT if space else MIDDLE)
    assert center(view, b) - before == QPoint(-70, 40)
    assert places(model) == [(0, 0), (200, 0), (400, 100)]
    assert view.canvas.diagram.selection == []
    if space:
        qtbot.keyRelease(view.canvas, Qt.Key.Key_Space)
    drag(view, center(view, b), (20, 0))
    assert model.position(b) == (220, 0)


def test_right_button_keeps_the_selection(view):
    model, _, b, _ = chain()
    view.set_model(model)
    click(view, center(view, b))
    press(view, QPoint(5, 5), Qt.MouseButton.RightButton)
    release(view, QPoint(5, 5), Qt.MouseButton.RightButton)
    assert view.canvas.diagram.selection == [b]


def test_everything_is_visible_until_the_user_changes_the_view(view):
    model = load_model(ROOT / "examples" / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)

    def all_shown():
        area = view.canvas.viewport().rect()
        rects = [
            view.canvas.mapFromScene(item.sceneBoundingRect()).boundingRect()
            for item in view.canvas.diagram.blocks.values()
        ]
        return all(area.contains(rect) for rect in rects)

    assert all_shown()
    for size in ((500, 400), (1100, 300)):
        view.resize(*size)
        QApplication.processEvents()
        assert all_shown()
    zoom = view.canvas.zoom * 1.25
    view.in_button.click()
    view.resize(700, 700)
    QApplication.processEvents()
    assert view.canvas.zoom == pytest.approx(zoom)
    view.set_model(Model(LIBRARY))  # 空白的模型
    assert view.canvas.zoom == 1


def test_leaving_the_canvas_forgets_the_space_key(view, qtbot):
    model, _, b, _ = chain()
    view.set_model(model)
    qtbot.keyPress(view.canvas, Qt.Key.Key_Space)
    QApplication.sendEvent(view.canvas, QFocusEvent(QEvent.Type.FocusOut))
    drag(view, center(view, b), (20, 0))
    assert model.position(b) == (220, 0)


def test_blocks_too_far_apart_to_fit(view):
    model, a, *_ = chain()
    model.place({a: (-9_000_000, 9_000_000)})
    view.set_model(model)
    assert view.canvas.zoom == MIN_ZOOM


# --- 外觀 ---


def pixels(view):
    QApplication.processEvents()
    return view.canvas.viewport().grab().toImage()


def far_from(color, other):
    return max(abs(a - b) for a, b in zip(color.getRgb(), other.getRgb(), strict=True)) > 60


def test_blocks_and_links_are_drawn_where_they_belong(view):
    model, _, b, _ = chain()
    view.set_model(model)
    view.canvas.zoom_by(2)
    image = pixels(view)
    base = view.canvas.palette().color(QPalette.ColorRole.Base)

    def color(x, y):
        return image.pixelColor(view.canvas.mapFromScene(x, y))

    fill = color(210, 10)
    for x, y in ((200, 15), (200 + WIDTH, 15), (230, 0), (230, block_height(model.node(b).block))):
        assert far_from(color(x, y), fill), (x, y)
    # 兩個模組之間的水平連線，以及它的上下方。
    for x in range(104, 192, 4):
        assert far_from(color(x, 30), base), x
        assert not far_from(color(x, 24), base), x
    assert not far_from(color(103, 28), base)  # 已連接的埠不再畫未連接的記號
    assert all(item.zValue() < 0 for item in view.canvas.diagram.links)  # 不遮住方塊內的字


@pytest.mark.parametrize("ratio", [1, 2])
def test_text_depends_on_the_zoom_but_not_on_the_screen(view, ratio):
    model, _, b, _ = chain()
    view.set_model(model)
    item = view.canvas.diagram.blocks[b]

    def written(zoom):
        """方塊內與方塊下方是否有字。"""
        image = QImage(400 * ratio, 400 * ratio, QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.scale(zoom, zoom)
        item.paint(painter, None, view.canvas.viewport())
        painter.end()

        def dark(top, bottom):
            scale = zoom * ratio
            return any(
                image.pixelColor(x, y).lightness() < 150
                for x in range(round(20 * scale), round(80 * scale))
                for y in range(round(top * scale), round(bottom * scale))
            )

        return dark(10, 50), dark(63, 96)

    assert written(1) == (True, True)
    assert written(0.34) == (False, True)  # 縮小時只留下名稱
    assert written(0.1) == (False, False)


def test_grid_points_match_the_coordinates(view):
    view.set_model(Model(LIBRARY))
    view.canvas.zoom_by(2)
    image = pixels(view)
    base = view.canvas.palette().color(QPalette.ColorRole.Base)
    for x in range(-50, 50, GRID):
        at = view.canvas.mapFromScene(x, 20)
        found = {
            image.pixelColor(at + QPoint(dx, dy)) != base for dx in (-1, 0, 1) for dy in (-1, 0, 1)
        }
        assert True in found
        assert image.pixelColor(at + QPoint(GRID, GRID)) == base  # 兩個格點的中間
    view.canvas.zoom_by(0.25)  # 縮小後改為每 50 點一個
    image = pixels(view)
    at = view.canvas.mapFromScene(0, 0)
    dots = [
        dx
        for dx in range(-100, 101)
        if any(image.pixelColor(at + QPoint(dx, dy)) != base for dy in (-1, 0, 1))
    ]
    assert len(dots) >= 9
    assert all(min(dx % 25, -dx % 25) <= 1 for dx in dots)


def test_dark_palette_and_every_block(view):
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Base, QColor("#101010"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#f0f0f0"))
    view.setPalette(palette)
    model = Model(LIBRARY)
    for block in LIBRARY:
        model.add(block.spec.type_id)
    view.set_model(model)
    assert all(model.position(node.id) is not None for node in model.nodes)
    for zoom in (MIN_ZOOM, 0.3, 1, MAX_ZOOM):
        view.canvas.zoom_by(zoom / view.canvas.zoom)
        image = pixels(view)
        assert image.pixelColor(2, 2).lightness() < 128


def test_unavailable_block_and_missing_port_are_still_shown(view):
    model, _, b, c = chain()
    d = model.add("labcontrol.math.gain", "<b>粗體</b>")
    model.set_params(c, {"inputs": 2})
    model.connect((b, "y"), (c, "u2"))
    model.set_params(c, {"inputs": 1})  # u2 消失，連線保留
    view.set_model(model)
    assert [item.broken for item in view.canvas.diagram.links] == [False, False, True]
    assert_links_attached(view, model)
    text = (ROOT / "examples" / "rc_circuit.lcmodel").read_text(encoding="utf-8")
    text = text.replace("labcontrol.math.product", "other.math.product")
    other = parse_model(text, LIBRARY).model
    broken = [node for node in other.nodes if node.problem is not None]
    assert broken
    tip = view.canvas.diagram.blocks[d].toolTip()
    assert "&lt;b&gt;粗體&lt;/b&gt;" in tip and "<b>" not in tip
    view.set_model(other)
    assert "修正方式" in view.canvas.diagram.blocks[broken[0].id].toolTip()
    pixels(view)


# --- 主視窗 ---


def test_main_window_shows_the_diagram_and_runs_the_moved_model(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        assert window.open_file(ROOT / "examples" / "rc_circuit.lcmodel")
        assert window.views.currentWidget() is window.waveform
        window.views.setCurrentWidget(window.diagram)
        QApplication.processEvents()
        view, model = window.diagram, window._opened.model
        assert view.canvas.diagram.model is model
        window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
        qtbot.keyClick(view.canvas, Qt.Key.Key_F5)  # 焦點在方塊圖時，快速鍵仍然有效
        first = model.nodes[0].id
        before = model.position(first)
        zoom = view.canvas.zoom
        drag(view, center(view, first), (0, 40))  # 執行中也可以移動
        moved = model.position(first)
        assert moved.x == before.x and abs(moved.y - before.y - 40 / zoom) <= GRID / 2 + 1 / zoom
        qtbot.waitUntil(lambda: window._execution.status.state is RunState.FINISHED, timeout=20_000)
        assert window.open_file(ROOT / "examples" / "rc_circuit.lcmodel")
        assert window._opened.model.position(first) == before  # 沒有寫回檔案
    finally:
        window.close()
