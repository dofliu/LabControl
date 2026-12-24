"""面板的編輯模式：以滑鼠與鍵盤選取、移動、縮放、排列與刪除元件。"""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication
from test_panel import constant_model

from labcontrol.apps.binding import ParamBinding, SignalBinding
from labcontrol.apps.layout import Rect
from labcontrol.gui.panel import Panel

LEFT = Qt.MouseButton.LeftButton
CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture
def panel(qtbot):
    """三個元件：滑桿 (10, 10)、儀表 (220, 10)、按鈕 (10, 170)，大小都是 200 × 150。"""
    panel = Panel()
    qtbot.addWidget(panel)
    panel.resize(600, 500)
    panel.show()
    panel.add("slider", None, ParamBinding("b1", "value"), 440)
    panel.add("gauge", None, SignalBinding("b1", "y"), 440)
    panel.add("button", None, ParamBinding("b1", "value", on=5.0, off=0.0), 440)
    for item, (x, y) in zip(panel.items, ((10, 10), (220, 10), (10, 170)), strict=True):
        panel.place(item, Rect(x, y, 200, 150))
    panel.set_execution(constant_model(0.0))
    qtbot.waitUntil(lambda: panel.editor.size() == panel.size())
    panel.set_editing(True)
    assert places(panel) == [(10, 10, 200, 150), (220, 10, 200, 150), (10, 170, 200, 150)]
    return panel


def places(panel):
    for item in panel.items:
        rect = item.geometry()
        assert item.place == Rect(rect.x(), rect.y(), rect.width(), rect.height())
    return [(p.x, p.y, p.width, p.height) for p in (item.place for item in panel.items)]


def drag(qtbot, panel, start, *points, modifier=Qt.KeyboardModifier.NoModifier, release=True):
    editor = panel.editor
    qtbot.mousePress(editor, LEFT, modifier, QPoint(*start))
    for point in points:
        qtbot.mouseMove(editor, QPoint(*point))
    if release:
        qtbot.mouseRelease(editor, LEFT, modifier, QPoint(*(points or (start,))[-1]))


def click(qtbot, panel, x, y, modifier=Qt.KeyboardModifier.NoModifier):
    drag(qtbot, panel, (x, y), modifier=modifier)


def selected(panel):
    return [panel.items.index(item) for item in panel.editor.selection]


def key(qtbot, panel, key, modifier=Qt.KeyboardModifier.NoModifier):
    qtbot.keyClick(panel.editor, key, modifier)


def test_dragging_moves_to_the_grid(panel, qtbot):
    drag(qtbot, panel, (100, 80), (150, 100), (337, 416))
    assert places(panel)[0] == (250, 350, 200, 150)  # 10 + 237 → 250，10 + 336 → 350
    assert places(panel)[1:] == [(220, 10, 200, 150), (10, 170, 200, 150)]
    assert selected(panel) == [0]
    assert panel.minimumHeight() == 510 and panel.minimumWidth() == 460


def test_a_shaky_click_does_not_move(panel, qtbot):
    panel.place(panel.items[0], Rect(13, 17, 200, 150))
    drag(qtbot, panel, (100, 80), (102, 81))
    assert places(panel)[0] == (13, 17, 200, 150) and selected(panel) == [0]


def test_a_selection_moves_together(panel, qtbot):
    click(qtbot, panel, 100, 80)
    click(qtbot, panel, 300, 80, CTRL)
    assert selected(panel) == [0, 1]
    drag(qtbot, panel, (300, 80), (300, 120))  # 按住已選取的元件，選取不變
    assert [p[:2] for p in places(panel)] == [(10, 50), (220, 50), (10, 170)]
    drag(qtbot, panel, (300, 80), (0, 80))  # 整組停在左邊界
    assert [p[:2] for p in places(panel)] == [(0, 50), (210, 50), (10, 170)]
    click(qtbot, panel, 300, 80)  # 點一下改為只選一個
    assert selected(panel) == [1]
    click(qtbot, panel, 300, 80, SHIFT)
    assert selected(panel) == []


def test_the_held_item_decides_the_grid(panel, qtbot):
    panel.place(panel.items[0], Rect(13, 10, 200, 150))
    panel.editor.select(panel.items[:2])
    drag(qtbot, panel, (300, 80), (322, 80))
    assert [p[0] for p in places(panel)] == [33, 240, 10]
    panel.editor.select(panel.items[:2])
    drag(qtbot, panel, (100, 80), (122, 80))
    assert [p[0] for p in places(panel)] == [60, 267, 10]  # 33 + 22 → 60，另一個同樣移動 27


def test_every_handle_resizes_its_own_edges(panel, qtbot):
    item = panel.items[0]
    for edges, expected in {
        (-1, -1): (130, 130, 170, 120),
        (0, -1): (100, 130, 200, 120),
        (1, -1): (100, 130, 230, 120),
        (-1, 0): (130, 100, 170, 150),
        (1, 0): (100, 100, 230, 150),
        (-1, 1): (130, 100, 170, 180),
        (0, 1): (100, 100, 200, 180),
        (1, 1): (100, 100, 230, 180),
    }.items():
        panel.place(item, Rect(100, 100, 200, 150))
        panel.editor.select([item])
        start = panel.editor.handles()[edges].center()
        drag(qtbot, panel, start.toTuple(), (start + QPoint(31, 29)).toTuple())
        assert places(panel)[0] == expected, edges


def test_items_do_not_shrink_below_their_content(panel, qtbot):
    for item in panel.items:
        panel.editor.select([item])
        place, corner = item.place, panel.editor.handles()[1, 1].center()
        drag(qtbot, panel, corner.toTuple(), (place.x, place.y))
        assert (item.place.width, item.place.height) == item.minimum
        hint = item.minimumSizeHint()
        assert item.width() >= hint.width() and item.height() >= hint.height()


def test_escape_restores_the_drag(panel, qtbot):
    before = places(panel)
    drag(qtbot, panel, (100, 80), (400, 700), release=False)
    assert places(panel) != before and panel.minimumHeight() > 700
    key(qtbot, panel, Qt.Key.Key_Delete)  # 拖曳中不刪除
    key(qtbot, panel, Qt.Key.Key_Escape)
    assert places(panel) == before and panel.minimumHeight() == 330
    qtbot.mouseMove(panel.editor, QPoint(300, 300))
    qtbot.mouseRelease(panel.editor, LEFT, pos=QPoint(300, 300))
    assert places(panel) == before and selected(panel) == [0]
    key(qtbot, panel, Qt.Key.Key_Escape)
    assert selected(panel) == []


def test_the_panel_only_shrinks_after_the_drag(panel, qtbot):
    drag(qtbot, panel, (100, 240), (100, 640), (100, 240), release=False)
    assert panel.minimumHeight() == 730
    qtbot.mouseRelease(panel.editor, LEFT, pos=QPoint(100, 240))
    assert panel.minimumHeight() == 330


def test_a_rubber_band_selects_what_it_touches(panel, qtbot):
    drag(qtbot, panel, (430, 300), (415, 5))
    assert selected(panel) == [1]
    drag(qtbot, panel, (500, 200), (205, 165), modifier=CTRL)
    assert selected(panel) == [1, 2]  # 保留原有的選取
    drag(qtbot, panel, (500, 300), (5, 5), modifier=CTRL, release=False)
    assert selected(panel) == [1, 2, 0]
    key(qtbot, panel, Qt.Key.Key_Escape)
    assert selected(panel) == [1, 2]
    click(qtbot, panel, 500, 300)
    assert selected(panel) == []


def test_the_upper_item_is_picked(panel, qtbot):
    panel.place(panel.items[2], Rect(50, 50, 200, 150))
    click(qtbot, panel, 100, 80)
    assert selected(panel) == [2]


def test_keyboard(panel, qtbot):
    key(qtbot, panel, Qt.Key.Key_Right)
    assert places(panel)[0][:2] == (10, 10)  # 沒有選取
    for keys, expected in (("  ", [1]), ("  ", [0])):
        qtbot.keyClicks(panel.editor, keys)
        assert selected(panel) == expected
    key(qtbot, panel, Qt.Key.Key_Space, SHIFT)
    assert selected(panel) == [2]
    for arrow in (Qt.Key.Key_Right, Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Left):
        key(qtbot, panel, arrow)
    assert places(panel)[2] == (20, 180, 200, 150)
    for arrow in (Qt.Key.Key_Right, Qt.Key.Key_Right, Qt.Key.Key_Up):
        key(qtbot, panel, arrow, SHIFT)
    assert places(panel)[2] == (20, 180, 220, 140)
    key(qtbot, panel, Qt.Key.Key_A, CTRL)
    assert selected(panel) == [0, 1, 2]
    for _ in range(3):
        key(qtbot, panel, Qt.Key.Key_Up)  # 整組停在上邊界
    assert [p[1] for p in places(panel)] == [0, 0, 170]
    key(qtbot, panel, Qt.Key.Key_Delete)
    assert panel.items == [] and selected(panel) == []


def test_arranging_and_deleting_the_selection(panel, qtbot):
    items = list(panel.items)
    panel.editor.select([items[2], items[0]])
    panel.place(items[2], Rect(50, 170, 150, 120))
    panel.editor.arrange("spread_x")  # 需要三個，不改變
    assert places(panel)[2] == (50, 170, 150, 120)
    panel.editor.arrange("left")
    panel.editor.arrange("same_width")
    assert places(panel) == [(10, 10, 150, 150), (220, 10, 200, 150), (10, 170, 150, 120)]
    panel.editor.delete()
    assert panel.items == [items[1]] and selected(panel) == []


def test_editing_never_changes_a_parameter(panel, qtbot):
    execution = panel._execution
    assert not any(item.item.isEnabled() for item in panel.items)
    for x, y in ((110, 90), (110, 250)):  # 滑桿與按鈕的位置
        click(qtbot, panel, x, y)
    assert panel.childAt(110, 90) is panel.editor
    for _ in range(4):  # 不會用 Tab 移到元件上
        qtbot.keyClick(QApplication.focusWidget() or panel.editor, Qt.Key.Key_Tab)
        assert not any(item.isAncestorOf(QApplication.focusWidget()) for item in panel.items)
    assert execution.params("b1")["value"] == 0.0
    panel.set_editing(False)
    assert all(item.item.isEnabled() for item in panel.items)
    button = panel.items[2].item.button
    qtbot.mousePress(button, LEFT)
    assert execution.params("b1")["value"] == 5.0
    panel.set_editing(True)  # 按住時進入編輯，按鈕放開
    assert execution.params("b1")["value"] == 0.0


def test_items_added_or_linked_while_editing_stay_locked(panel):
    item = panel.add("number", None, ParamBinding("b1", "value"), 440)
    assert item.linked and not item.item.isEnabled()
    assert places(panel)[3] == (220, 170, 200, 170)
    assert panel.childAt(300, 250) is panel.editor
    panel.set_execution(constant_model(3.0))
    assert not item.item.isEnabled() and item.item.value == 3.0
    panel.set_editing(False)
    assert item.item.isEnabled()


def test_leaving_the_mode_drops_an_unfinished_drag(panel, qtbot):
    before = places(panel)
    drag(qtbot, panel, (100, 80), (300, 300), release=False)
    panel.set_editing(False)
    assert places(panel) == before and selected(panel) == []
    assert not panel.editor.isVisible()


def test_removing_an_item_during_a_drag(panel, qtbot):
    panel.editor.select(panel.items[:2])
    drag(qtbot, panel, (100, 80), (300, 300), release=False)
    panel.remove(panel.items[0])  # 例如拖曳中以快速鍵開啟其他檔案
    qtbot.mouseMove(panel.editor, QPoint(320, 320))
    qtbot.mouseRelease(panel.editor, LEFT, pos=QPoint(320, 320))
    assert [p[:2] for p in places(panel)] == [(220, 10), (10, 170)]


def test_an_item_grows_when_its_unit_needs_more_room(panel):
    item = panel.add("number", None, ParamBinding("b1", "value"), 440)
    panel.place(item, Rect(220, 170, *item.minimum))
    before = item.place
    item.binding = ParamBinding("b1", "value", unit="kilogram * meter ** 2 / second ** 2")
    panel.set_execution(constant_model())
    assert item.linked, item.note.full
    assert (item.place.x, item.place.y) == (before.x, before.y)
    assert item.place.width == item.minimum[0] > before.width
    assert item.place.height == item.minimum[1]
