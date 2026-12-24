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


def test_items_can_be_removed(view, monkeypatch):
    assert view._body.currentIndex() == 0 and not view.remove_button.isEnabled()
    first = add(view, monkeypatch, "gauge", "b1", "y", title="A&B")
    second = add(view, monkeypatch, "gauge", "b1", "y", title="A&B")
    assert view._body.currentIndex() == 1
    assert texts(view.remove_menu) == ["1. 儀表：A&&B", "2. 儀表：A&&B"]
    trigger(view.remove_menu, "1.")
    assert view.panel.items == [second] and not first.isVisible()
    trigger(view.remove_menu, "1.")
    assert view._body.currentIndex() == 0 and not view.remove_button.isEnabled()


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


def test_columns_follow_the_width(view, monkeypatch, qtbot):
    kinds = [("gauge", "b1", "y"), ("slider", "b1", "value"), ("number", "b2", "upper")]
    items = [add(view, monkeypatch, *kinds[i % 3]) for i in range(5)]
    area = view._body.widget(1)
    area.setParent(None)  # 單獨顯示，才能指定寬度
    qtbot.addWidget(area)
    area.show()
    for width, columns in ((760, 4), (220, 1), (420, 2), (760, 4)):
        area.resize(width, 500)
        qtbot.wait(50)
        places = [(item.x(), item.y()) for item in items]
        assert len({x for x, _ in places}) == columns, (width, places)
        assert len({y for _, y in places}) == -(-5 // columns), (width, places)
        assert places == sorted(places, key=lambda p: (p[1], p[0]))
        assert area.horizontalScrollBar().maximum() == 0
        for a in items:
            assert view.panel.rect().contains(a.geometry())
            assert not any(a is not b and a.geometry().intersects(b.geometry()) for b in items)


def test_wide_items_still_shrink_to_one_column(view, monkeypatch, qtbot):
    items = [add(view, monkeypatch, "number", "b1", "value", unit="很長的單位" * 4) for _ in "123"]
    area = view._body.widget(1)
    area.setParent(None)
    qtbot.addWidget(area)
    area.show()
    for width, columns in ((1200, 3), (420, 1)):
        area.resize(width, 500)
        qtbot.wait(50)
        assert len({item.x() for item in items}) == columns
        assert area.horizontalScrollBar().maximum() == 0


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
