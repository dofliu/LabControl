"""主視窗中的操作面板：加入、移除、還原，以及換模型時的處理。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMessageBox
from test_main_window import (
    WAIT,
    cell,
    custom,
    ramp,
    save,
    unlimited,
    wait_for,
)

from labcontrol.apps.binding import SignalBinding
from labcontrol.engine.execution import RunState
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.item_dialog import ItemDialog
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.panel_view import describe

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.tabs.setCurrentWidget(window.panel)
    yield window
    window.close()


@pytest.fixture
def view(window, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", ramp, stop_time="100000"))
    return window.panel


def add(view, monkeypatch, type_id, block_id, name, **properties):
    """按「加入元件」，在對話框中選擇後按「加入」。"""

    def fill(dialog):
        for box, data in (
            (dialog.type_box, type_id),
            (dialog.block_box, block_id),
            (dialog.target_box, name),
        ):
            box.setCurrentIndex(box.findData(data))
        dialog.form.fill(properties)
        dialog.accept()
        assert dialog.chosen, dialog.message.text()
        return dialog.result()

    monkeypatch.setattr(ItemDialog, "exec", fill)
    count = len(view.panel.items)
    view.add_button.click()
    assert len(view.panel.items) == count + 1
    return view.panel.items[-1]


def texts(menu):
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def trigger(menu, start):
    next(a for a in menu.actions() if a.text().startswith(start)).trigger()


def pause(qtbot, window):
    window.pause_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)


def test_dragging_a_slider_changes_the_waveform_and_the_gauge(window, view, qtbot, monkeypatch):
    slider = add(view, monkeypatch, "slider", "b1", "value").item
    gauge = add(view, monkeypatch, "gauge", "b1", "y").item
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert (slider.value, gauge.value) == (2.0, 2.0)
    for _ in range(4):
        window.step_action.trigger()
    qtbot.waitUntil(lambda: window.time_label.text().startswith("時間 0.04"), timeout=WAIT)

    bar = slider.slider
    grab = QPoint(round(bar.width() * 0.4), bar.height() // 2)  # 目前值 2，範圍 0 至 5
    qtbot.mousePress(bar, LEFT, pos=grab)
    assert bar.isSliderDown()
    qtbot.mouseMove(bar, QPoint(bar.width() - 1, grab.y()))
    qtbot.mouseRelease(bar, LEFT, pos=QPoint(bar.width() - 1, grab.y()))
    assert slider.value == 5.0
    qtbot.waitUntil(lambda: gauge.value == 5.0, timeout=WAIT)
    for _ in range(4):
        window.step_action.trigger()
    qtbot.waitUntil(lambda: window.time_label.text().startswith("時間 0.08"), timeout=WAIT)
    wait_for(qtbot, window, RunState.PAUSED)
    # ∫2 dt 走 0.04 秒，再 ∫5 dt 走 0.04 秒。
    expected = [0, 0.02, 0.04, 0.06, 0.08, 0.13, 0.18, 0.23, 0.28]
    qtbot.waitUntil(lambda: len(window.waveform._curves[0].getData()[0]) == 9, timeout=WAIT)
    np.testing.assert_allclose(window.waveform._curves[0].getData()[1], expected, atol=1e-12)


def test_adjusted_parameters_survive_a_restart_and_can_be_restored(
    window, view, qtbot, monkeypatch
):
    number = add(view, monkeypatch, "number", "b1", "value").item
    assert not view.adjusted_button.isEnabled() and view.adjusted_button.text() == "參數未調整"
    assert "下次執行" in view.hint.full
    number.field.stepBy(1)
    changed = number.value
    assert changed > 2.0
    assert view.adjusted_button.text() == "已調整 1 個參數"
    assert describe(view.adjusted[0]) == f"常數 數值：{changed:g} → 2"
    for _ in range(2):  # 停止後再執行也保留
        window.run_action.trigger()
        assert view.hint.full == ""
        pause(qtbot, window)
        assert float(cell(window, "常數")) == pytest.approx(changed)
        window.stop_action.trigger()
        wait_for(qtbot, window, RunState.STOPPED)
    trigger(view.adjusted_menu, "全部還原")
    assert number.value == 2.0
    assert not view.adjusted_button.isEnabled() and texts(view.adjusted_menu) == []
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert cell(window, "常數") == "2"


def test_one_parameter_can_be_restored(view, monkeypatch):
    execution = view._execution
    add(view, monkeypatch, "number", "b1", "value").item.field.stepBy(1)
    add(view, monkeypatch, "number", "b2", "upper").item.field.stepBy(1)
    assert len(texts(view.adjusted_menu)) == 3
    trigger(view.adjusted_menu, "還原 積分")
    assert execution.params("b2")["upper"] == 1.0
    assert execution.params("b1")["value"] != 2.0
    assert [item.block_name for item in view.adjusted] == ["常數"]


def test_a_refused_restore_is_explained(window, qtbot, tmp_path, monkeypatch):
    def build(model):
        model.add("labcontrol.nonlinear.dead_zone", "死區")
        source = model.add("labcontrol.sources.constant", "常數")
        model.connect((source, "y"), ("b1", "u"))

    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()))
    window.open_file(save(tmp_path / "a.lcmodel", build))
    window._execution.tune("b1", {"lower": 5.0, "upper": 6.0})
    window.panel._show_adjusted()
    trigger(window.panel.adjusted_menu, "還原 死區 死區上限")
    assert "死區" in shown[0] and "修正方式" in shown[0]
    assert len(window.panel.adjusted) == 2


def test_items_can_be_selected_and_deleted(view, monkeypatch, qtbot):
    assert view._body.currentIndex() == 0 and not view.edit_button.isEnabled()
    first, second, third = (add(view, monkeypatch, "gauge", "b1", "y") for _ in "123")
    assert view._body.currentIndex() == 1
    assert not view.delete_button.isVisible() and not view.arrange_button.isVisible()
    view.edit_button.click()
    assert view.edit_button.text() == "完成編輯" and "Delete" in view.hint.full
    assert view.delete_button.isVisible() and not view.delete_button.isEnabled()
    editor = view.panel.editor
    assert editor.hasFocus()
    enabled = []
    for chosen in ([first], [first, second], [first, second, third]):
        editor.select(chosen)
        assert view.delete_button.isEnabled()
        enabled.append(sum(a.isEnabled() for a in view.arrange_menu.actions() if a.data()))
    assert enabled == [0, 8, 10] and view.arrange_button.isEnabled()
    trigger(view.arrange_menu, "靠左")
    assert {item.x() for item in (first, second, third)} == {10}
    editor.select([first, second])
    view.delete_button.click()
    assert view.panel.items == [third] and not first.isVisible()
    assert view.panel.editing
    editor.select([third])
    view.delete_button.click()  # 沒有元件時離開編輯
    assert view._body.currentIndex() == 0 and not view.edit_button.isEnabled()
    assert not view.panel.editing and view.edit_button.text() == "編輯面板"
    assert "Delete" not in view.hint.full


def test_entering_edit_mode_releases_a_held_button(view, monkeypatch, qtbot):
    button = add(view, monkeypatch, "button", "b1", "value").item
    qtbot.mousePress(button.button, LEFT)
    held = view._execution.params("b1")["value"]
    assert held == 1.0
    view.edit_button.toggle()
    assert view._execution.params("b1")["value"] == 0.0
    assert describe(view.adjusted[0]) == "常數 數值：0 → 2"


def test_an_item_added_while_editing_is_selected(view, monkeypatch, qtbot):
    items = [add(view, monkeypatch, "gauge", "b1", "y") for _ in range(8)]
    view.edit_button.click()
    items.append(add(view, monkeypatch, "gauge", "b1", "y"))
    assert view.panel.editor.selection == [items[-1]]
    qtbot.waitUntil(lambda: not items[-1].visibleRegion().isEmpty())
    # 移到畫面外時跟著捲動。
    view._scroll.verticalScrollBar().setValue(0)
    qtbot.keyClick(view.panel.editor, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: items[-1].visibleRegion().boundingRect().height() == items[-1].height())


def modify(view, monkeypatch, action):
    """按「修改」，在對話框中執行 ``action`` 後按「套用」。"""

    def fill(dialog):
        action(dialog)
        dialog.accept()
        assert dialog.chosen, dialog.message.text()
        return dialog.result()

    monkeypatch.setattr(ItemDialog, "exec", fill)
    view.modify_button.click()


def test_items_can_be_modified_copied_and_restored(window, view, monkeypatch, qtbot):
    assert not view.undo_button.isEnabled() and not view.redo_button.isEnabled()
    first = add(view, monkeypatch, "slider", "b1", "value")
    second = add(view, monkeypatch, "gauge", "b1", "y")
    width = view.width()
    view.edit_button.click()
    assert not view.modify_button.isEnabled() and not view.duplicate_button.isEnabled()
    view.panel.editor.select([first, second])
    assert not view.modify_button.isEnabled() and view.duplicate_button.isEnabled()
    view.panel.editor.select([second])
    assert view.modify_button.isEnabled()
    place = second.place
    modify(view, monkeypatch, lambda dialog: None)  # 沒有改變就不算一步
    assert view.panel.items[1] is second

    def rename(dialog):
        dialog.form.fill({"title": "轉速", "maximum": 50.0})

    modify(view, monkeypatch, rename)
    changed = view.panel.items[1]
    assert (changed.item.properties["title"], changed.item.properties["maximum"]) == ("轉速", 50.0)
    assert changed.place == place and view.panel.editor.selection == [changed]
    qtbot.waitUntil(lambda: view.width() == width)  # 編輯用的按鈕不擠壓波形圖

    view.duplicate_button.click()
    copy = view.panel.items[2]
    assert view.panel.editor.selection == [copy] and not copy.place.overlaps(place, 10)
    view.edit_button.click()
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    qtbot.waitUntil(lambda: copy.item.value == changed.item.value == 2.0, timeout=WAIT)
    view.undo_button.click()
    view.undo_button.click()
    assert [i.item.properties["maximum"] for i in view.panel.items] == [5.0, 10.0]
    qtbot.waitUntil(lambda: view.panel.items[1].item.value == 2.0, timeout=WAIT)
    view.redo_button.click()
    assert view.panel.items[1].item.properties["title"] == "轉速"


def test_deleting_everything_can_be_undone(view, monkeypatch):
    add(view, monkeypatch, "gauge", "b1", "y")
    view.edit_button.click()
    view.panel.editor.select(view.panel.items)
    view.delete_button.click()
    assert not view.panel.editing and view._body.currentIndex() == 0
    view.undo_button.click()
    assert len(view.panel.items) == 1 and view._body.currentIndex() == 1
    assert view.edit_button.isEnabled()


def test_opening_another_file_clears_the_history(window, view, monkeypatch, tmp_path):
    add(view, monkeypatch, "gauge", "b1", "y")
    monkeypatch.setattr(QMessageBox, "exec", lambda box: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(window, "_may_clear_panel", lambda: True)
    window.open_file(save(tmp_path / "b.lcmodel", ramp))
    assert view.panel.items == [] and not view.undo_button.isEnabled()


def test_without_a_model_items_cannot_be_modified(view, monkeypatch):
    add(view, monkeypatch, "gauge", "b1", "y")
    view.edit_button.click()
    view.panel.editor.select(view.panel.items)
    view.set_execution(None, None)
    assert not view.modify_button.isEnabled()
    monkeypatch.setattr(ItemDialog, "exec", lambda d: pytest.fail("不應開啟對話框"))
    view.panel.editor.edit_requested.emit()


def test_cancelling_adds_nothing(view, monkeypatch):
    monkeypatch.setattr(ItemDialog, "exec", lambda d: ItemDialog.DialogCode.Rejected)
    view.add_button.click()
    assert view.panel.items == []


def test_reopening_the_same_file_keeps_the_items(window, view, monkeypatch, tmp_path):
    item = add(view, monkeypatch, "number", "b1", "value")
    item.item.field.stepBy(1)
    (tmp_path / "c").mkdir()
    assert window.open_file(tmp_path / "c" / ".." / "a.lcmodel")
    assert view.panel.items == [item] and item.linked
    assert item.item.value == 2.0 and view.adjusted == ()  # 重新開啟後是檔案的值


def test_opening_another_file_asks_before_clearing(window, view, monkeypatch, tmp_path):
    other = save(tmp_path / "b.lcmodel", ramp)
    item = add(view, monkeypatch, "number", "b1", "value")
    asked = []

    def answer(button):
        def reply(*args):
            asked.append(args[2])
            return button

        monkeypatch.setattr(QMessageBox, "question", reply)

    answer(QMessageBox.StandardButton.Cancel)
    assert not window.open_file(other)
    assert window.windowTitle().startswith("a.lcmodel")
    assert view.panel.items == [item] and item.linked
    answer(QMessageBox.StandardButton.Yes)
    assert window.open_file(other)
    assert view.panel.items == [] and view._body.currentIndex() == 0
    assert len(asked) == 2 and "1 個元件" in asked[0]
    assert window.open_file(tmp_path / "a.lcmodel")  # 面板是空的，不必詢問
    assert len(asked) == 2


def test_the_panel_waits_for_consent_to_custom_code(window, qtbot, tmp_path, monkeypatch):
    path = save(tmp_path / "c.lcmodel", custom("def outputs(t, u, p):\n    return p[0]"))
    window.open_file(path)
    view = window.panel
    assert not view.add_button.isEnabled() and "同意" in view.hint.full
    monkeypatch.setattr(CodeDialog, "exec", lambda d: CodeDialog.DialogCode.Accepted)
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert view.add_button.isEnabled()
    item = add(view, monkeypatch, "number", "b2", "values")
    assert item.item.value == 1.0
    window.open_file(path)  # 還沒有再次同意，元件保留但不能操作
    assert view.panel.items == [item] and not item.linked and not item.item.isEnabled()
    window.run_action.trigger()
    assert item.linked and item.item.isEnabled()


def test_a_model_with_errors_disables_the_panel(window, tmp_path):
    window.open_file(save(tmp_path / "a.lcmodel", lambda m: m.add("labcontrol.math.gain", "放大")))
    assert not window.panel.add_button.isEnabled()
    assert "無法執行" in window.panel.hint.full


def test_new_items_fit_the_width(window, view, monkeypatch, qtbot):
    kinds = [("gauge", "b1", "y"), ("slider", "b1", "value"), ("number", "b2", "upper")]
    items = [add(view, monkeypatch, *kinds[i % 3]) for i in range(5)]
    qtbot.wait(50)
    assert [(item.x(), item.y()) for item in items] == [
        (x, y) for y in (10, 190, 370) for x in (10, 220)
    ][:5]
    assert view._scroll.horizontalScrollBar().maximum() == 0
    for item in items:
        assert view.panel.rect().contains(item.geometry())
    before = [item.geometry() for item in items]
    window.resize(1000, 600)  # 位置固定，較窄時以捲動查看
    qtbot.wait(50)
    assert [item.geometry() for item in items] == before


def test_new_items_never_need_horizontal_scrolling(window, view, qtbot):
    columns = set()
    for width in range(1000, 1500, 23):
        window.resize(width, 600)
        qtbot.wait(5)
        for _ in range(6):
            view.panel.add("indicator", None, SignalBinding("b1", "y"), view._room())
        qtbot.wait(5)
        assert view._scroll.verticalScrollBar().maximum() > 0
        assert view._scroll.horizontalScrollBar().maximum() == 0, width
        columns.add(len({item.x() for item in view.panel.items}))
        view.clear()
    assert columns == {1, 2} or columns == {2, 3}


def test_rows_scrolled_into_view_after_the_end_are_filled(window, qtbot, tmp_path):
    def build(model):
        for i in range(80):
            model.add("labcontrol.sources.constant", f"常數{i}", {"value": float(i)})

    window.tabs.setCurrentWidget(window.table)
    window.open_file(save(tmp_path / "a.lcmodel", build))
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    assert not window._timer.isActive()
    window.table.scrollToBottom()
    assert cell(window, "常數79") == "79"
