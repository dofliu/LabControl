"""主視窗中的面板檔：儲存、自動載入、未儲存的提示，以及有問題的檔案。"""

import json
from dataclasses import replace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox
from test_main_window import WAIT, custom, ramp, save, unlimited, wait_for

from labcontrol.apps.binding import ParamBinding, SignalBinding, SignalsBinding
from labcontrol.apps.layout import Rect
from labcontrol.apps.panelfile import SavedItem, load_panel
from labcontrol.engine.execution import RunState
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.controls import CONTROLS
from labcontrol.gui.displays import DISPLAYS
from labcontrol.gui.main_window import MainWindow

ASK = MainWindow._ask_to_save  # conftest.py 會換成固定的回答
Button = QMessageBox.StandardButton


@pytest.fixture
def open_window(qtbot):
    def make(path=None):
        window = MainWindow()
        qtbot.addWidget(window)
        window.show()
        window.tabs.setCurrentWidget(window.panel)
        if path is not None:
            assert window.open_file(path)
        return window

    return make


@pytest.fixture
def model(tmp_path):
    return save(tmp_path / "a.lcmodel", ramp, stop_time="100000")


@pytest.fixture
def answers(monkeypatch):
    """依序回答是否儲存；沒有預期的詢問視為錯誤。"""
    replies = []
    monkeypatch.setattr(MainWindow, "_ask_to_save", lambda self, what: replies.pop(0))
    yield replies
    assert replies == []
    monkeypatch.setattr(MainWindow, "_ask_to_save", lambda self, what: Button.Discard)


@pytest.fixture
def errors(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()) or 0)
    return shown


def fill(window):
    """每種綁定各一個元件，位置各不相同。"""
    panel = window.panel.panel
    panel.add("slider", {"title": "輸入", "maximum": 5.0}, ParamBinding("b1", "value"), 460)
    panel.add("switch", {}, ParamBinding("b1", "value", on=3.0, off=2.0), 460)
    panel.add("gauge", {"zones": "4 至 5 = 紅 過高"}, SignalBinding("b2", "y"), 460)
    panel.add("number", None, ParamBinding("b2", "upper"), 460)
    return panel


def tab(window):
    return window.tabs.tabText(window.tabs.indexOf(window.panel))


def test_a_saved_panel_returns_with_the_model(open_window, model, qtbot):
    first = open_window(model)
    assert not first.save_panel_action.isEnabled() and tab(first) == "操作面板"
    contents = fill(first).contents
    assert first.save_panel_action.isEnabled() and tab(first) == "操作面板 *"
    path = model.with_suffix(".lcpanel")
    assert first._write_panel(path)
    assert not first.save_panel_action.isEnabled() and tab(first) == "操作面板"
    assert load_panel(path).blocks == {"b1": "常數", "b2": "積分"}

    second = open_window(model)
    panel = second.panel.panel
    assert panel.contents == contents and not panel.modified and not panel.can_undo
    assert [item.linked for item in panel.items] == [True] * 4
    assert "沒有發現問題" in second.messages.toPlainText()
    panel.items[0].item.changed.emit(4.0)  # 元件確實連到參數
    assert second._execution.params("b1")["value"] == 4.0
    second.step_action.trigger()
    wait_for(qtbot, second, RunState.PAUSED)
    second.step_action.trigger()
    qtbot.waitUntil(lambda: (panel.items[2].item.value or 0) > 0, timeout=WAIT)
    assert not panel.modified  # 操作與執行都不改變面板


def test_every_change_is_noticed_and_undone(open_window, model, qtbot):
    window = open_window(model)
    panel = fill(window)
    window._write_panel(model.with_suffix(".lcpanel"))
    window.panel.edit_button.click()
    panel.editor.select([panel.items[1]])
    qtbot.keyClick(panel.editor, Qt.Key.Key_Down)
    assert panel.modified and tab(window) == "操作面板 *"
    panel.undo()
    assert not panel.modified and tab(window) == "操作面板"
    panel.redo()
    assert panel.modified and window.save_panel_action.isEnabled()
    window.save_panel_action.trigger()  # 已有檔案，不再詢問位置
    assert not panel.modified
    assert load_panel(model.with_suffix(".lcpanel")).items == panel.contents
    panel.undo()  # 存檔後仍可復原，內容又和檔案不同
    assert panel.modified


def test_growing_to_fit_is_not_a_change(open_window, model):
    window = open_window(model)
    fill(window)
    path = model.with_suffix(".lcpanel")
    window._write_panel(path)
    data = json.loads(path.read_text("utf-8"))
    data["items"][2]["place"][2:] = [10, 10]
    path.write_text(json.dumps(data), "utf-8")
    second = open_window(model)
    panel = second.panel.panel
    assert panel.items[2].place.width >= panel.items[2].minimum[0] > 10
    assert not panel.modified and not panel.can_undo


def test_the_save_dialog_suggests_the_model_name(open_window, model, monkeypatch, errors):
    window = open_window(model)
    fill(window)
    chosen = []

    def accept(dialog):
        chosen.append(dialog.selectedFiles()[0])
        assert dialog.acceptMode() is QFileDialog.AcceptMode.AcceptSave
        assert not dialog.testOption(QFileDialog.Option.DontConfirmOverwrite)
        return QFileDialog.DialogCode.Accepted

    monkeypatch.setattr(QFileDialog, "exec", lambda d: QFileDialog.DialogCode.Rejected)
    window.save_panel_action.trigger()
    assert window.panel.panel.modified and window._panel_path is None
    monkeypatch.setattr(QFileDialog, "exec", accept)
    window.save_panel_action.trigger()
    assert chosen == [str(model.with_suffix(".lcpanel"))]
    assert model.with_suffix(".lcpanel").exists() and not window.panel.panel.modified
    # 沒有填副檔名時自動補上。
    other = model.parent / "其他"
    monkeypatch.setattr(QFileDialog, "exec", lambda d: d.selectFile(str(other)) or 1)
    window.save_panel_as_action.trigger()
    assert window._panel_path == other.with_suffix(".lcpanel") and window._panel_path.exists()
    assert errors == []


def test_a_model_file_is_never_overwritten(open_window, model, errors):
    window = open_window(model)
    fill(window)
    before = model.read_bytes()
    assert not window._write_panel(model)
    assert "模型檔" in errors[0] and model.read_bytes() == before
    assert window.panel.panel.modified


def test_opening_another_model_asks_only_for_unsaved_changes(open_window, model, answers, tmp_path):
    window = open_window(model)
    other = save(tmp_path / "b.lcmodel", ramp)
    panel = fill(window)
    items = list(panel.items)
    answers.append(Button.Cancel)
    assert not window.open_file(other)
    assert window.windowTitle().startswith("a.lcmodel")
    assert panel.items == items and items[0].linked

    window._panel_path = model.with_suffix(".lcpanel")
    answers.append(Button.Save)
    assert window.open_file(other)
    assert panel.items == [] and window._panel_path is None and not panel.can_undo
    assert len(load_panel(model.with_suffix(".lcpanel")).items) == 4

    assert window.open_file(model)  # 面板是空的，不必詢問；存檔的面板自動回來
    assert len(panel.items) == 4
    assert window.open_file(other)  # 沒有未儲存的改變，也不必詢問
    fill(window)
    answers.append(Button.Discard)
    assert window.open_file(model)
    assert not other.with_suffix(".lcpanel").exists()


def test_a_failed_save_does_not_lose_the_panel(open_window, model, answers, errors, tmp_path):
    window = open_window(model)
    panel = fill(window)
    window._panel_path = tmp_path / "沒有這個資料夾" / "a.lcpanel"
    answers.append(Button.Save)
    assert not window.open_file(save(tmp_path / "b.lcmodel", ramp))
    assert len(panel.items) == 4 and "無法寫入" in errors[0]
    answers.append(Button.Save)
    assert not window.close() and window.isVisible()


def test_closing_asks_for_unsaved_changes(open_window, model, answers, qtbot):
    window = open_window(model)
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    fill(window)
    answers.append(Button.Cancel)
    assert not window.close() and window.isVisible()
    assert window._execution.status.state is RunState.PAUSED  # 取消後模擬仍在
    window._write_panel(model.with_suffix(".lcpanel"))
    assert window.close()


def test_the_question_can_be_read_and_cancelled(open_window, monkeypatch):
    window = open_window()
    seen = []

    def look(box):
        seen.append({b.text() for b in box.buttons()})
        assert box.escapeButton() is box.button(Button.Cancel)
        assert box.defaultButton() is box.button(Button.Save)
        return int(Button.Cancel.value)

    monkeypatch.setattr(QMessageBox, "exec", look)
    assert ASK(window, "操作面板") == Button.Cancel
    assert seen == [{"儲存", "不儲存", "取消"}]


def test_a_damaged_panel_does_not_block_the_model(open_window, model, tmp_path):
    path = model.with_suffix(".lcpanel")
    path.write_text("{", "utf-8")
    window = open_window(model)
    text = window.messages.toPlainText()
    assert "沒有載入面板檔「a.lcpanel」" in text and "修正方式" in text
    assert window.run_action.isEnabled() and window.panel.panel.items == []
    assert window._panel_path is None and path.read_text("utf-8") == "{"
    # 修正後重新開啟模型即可載入。
    other = open_window(save(tmp_path / "b.lcmodel", ramp))
    fill(other)
    other._write_panel(path)
    assert window.open_file(model)
    assert len(window.panel.panel.items) == 4
    assert "沒有發現問題" in window.messages.toPlainText()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"type": "sparkle"}, "第 2 個元件：沒有「sparkle」這種元件"),
        ({"type": "gauge"}, "第 2 個元件：儀表只能綁定訊號"),
        ({"properties": {"沒有": 1}}, "第 2 個元件：開關沒有屬性「沒有」"),
        ({"properties": {"title": 10**400}}, "第 2 個元件：參數「標題」"),
    ],
)
def test_items_that_do_not_exist_keep_the_current_panel(
    open_window, model, errors, answers, change, message
):
    window = open_window(model)
    panel = fill(window)
    window._write_panel(model.with_suffix(".lcpanel"))
    items = list(panel.items)
    text = model.with_suffix(".lcpanel").read_text("utf-8")
    data = json.loads(text)
    data["items"][1] |= change
    bad = model.parent / "壞.lcpanel"
    bad.write_text(json.dumps(data), "utf-8")
    assert not window.open_panel(bad)
    assert message in errors[0]
    assert panel.items == items and items[0].linked and not panel.modified
    assert window._panel_path == model.with_suffix(".lcpanel")


def test_another_panel_can_be_opened_while_running(open_window, model, answers, qtbot, monkeypatch):
    window = open_window(model)
    fill(window)
    path = model.parent / "第二個.lcpanel"
    window._write_panel(path)
    window.panel.panel.remove(*window.panel.panel.items)
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    answers.append(Button.Cancel)
    window.open_panel_action.trigger()
    assert window.panel.panel.items == []
    answers.append(Button.Discard)
    window.open_panel_action.trigger()
    assert [item.type_id for item in window.panel.panel.items] == [
        "slider", "switch", "gauge", "number",
    ]  # fmt: skip
    assert window.panel.panel.items[0].linked and window._panel_path == path


def test_blocks_that_changed_are_pointed_out(open_window, model):
    """以 Python 重建模型時，相同的識別碼可能變成不同的模組。"""

    def swapped(m):
        for name in ("別的常數", "積分"):
            m.add("labcontrol.sources.constant", name)
        m.connect((m.nodes[0].id, "y"), (m.add("labcontrol.output.scope", "示波器"), "u1"))

    window = open_window(model)
    fill(window)
    window._write_panel(model.with_suffix(".lcpanel"))
    save(model, swapped)
    for shown in (open_window(model), window):
        assert shown.open_file(model)  # 重新開啟時保留元件，也要指出
        text = shown.messages.toPlainText()
        assert "面板綁定的模組「常數」現在是「別的常數」" in text and "現在是「積分」" not in text
        assert not shown.panel.panel.modified
        assert shown._write_panel(model.with_suffix(".lcpanel"))  # 使用者確認後存檔
        shown.open_file(model)
        assert "現在是" not in shown.messages.toPlainText()
        save(model, ramp)
        shown.open_file(model)
        shown._write_panel(model.with_suffix(".lcpanel"))
        save(model, swapped)


def test_the_panel_waits_for_consent(open_window, tmp_path, monkeypatch, qtbot):
    path = save(tmp_path / "c.lcmodel", custom("def outputs(t, u, p):\n    return p[0]"))
    window = open_window(path)
    panel = window.panel.panel
    panel.add("number", {"title": "係數"}, ParamBinding("b2", "values", element=(1,)))
    window._write_panel(path.with_suffix(".lcpanel"))

    window = open_window(path)
    (item,) = window.panel.panel.items
    assert not item.linked and window._execution is None  # 載入面板不代表同意執行程式碼
    monkeypatch.setattr(CodeDialog, "exec", lambda d: CodeDialog.DialogCode.Accepted)
    unlimited(window)
    window.run_action.trigger()
    assert item.linked and not window.panel.panel.modified
    wait_for(qtbot, window, RunState.FINISHED)


def test_loading_does_not_touch_the_previous_model(open_window, model, tmp_path):
    """載入面板時，元件不可先連到前一個模型。"""
    window = open_window(model)
    fill(window)
    window._write_panel(tmp_path / "b.lcpanel")
    window._reset_panel()
    old = window._execution
    linked = []
    panel = window.panel.panel
    create = panel._create

    def record(*args):
        linked.append(panel._execution)
        return create(*args)

    panel._create = record
    assert window.open_file(save(tmp_path / "b.lcmodel", ramp))
    assert linked == [None] * 4 and window._execution is not old


def test_without_a_model_nothing_can_be_opened_or_saved(open_window, tmp_path):
    window = open_window()
    for name in ("open_panel", "save_panel", "save_panel_as"):
        assert not getattr(window, f"{name}_action").isEnabled()
    assert not window.open_panel(tmp_path / "a.lcpanel") and not window.save_panel()


def test_every_kind_of_item_is_restored(open_window, model, tmp_path):
    """包含元件自己補上的預設屬性。"""
    window = open_window(model)
    panel = window.panel.panel
    for type_id, kind in CONTROLS.items():
        binding = ParamBinding("b1", "value", on=1.0, off=0.0)
        panel.add(type_id, {s.name: s.default for s in kind.specs}, binding, 460)
    for type_id, kind in DISPLAYS.items():
        properties = {s.name: s.default for s in kind.specs}
        binding = SignalBinding("b2", "y", "1")
        if kind.binding_type is SignalsBinding:
            binding = SignalsBinding((("x", binding),))
        panel.add(type_id, properties, binding, 460)
    before = [(i.type_id, dict(i.item.properties), i.binding, i.place) for i in panel.items]
    path = tmp_path / "全部.lcpanel"
    assert window._write_panel(path)
    other = open_window(model)
    assert other.open_panel(path)
    after = other.panel.panel.items
    assert [(i.type_id, dict(i.item.properties), i.binding, i.place) for i in after] == before
    assert len(after) == len(CONTROLS) + len(DISPLAYS) == 11


def test_an_unsaved_panel_is_not_replaced_when_reopening(open_window, model, tmp_path):
    """面板還沒存檔，旁邊卻出現同名的面板檔時，保留使用者正在做的面板。"""
    window = open_window(model)
    items = list(fill(window).items)
    other = open_window(save(tmp_path / "b.lcmodel", ramp))
    other.panel.panel.add("gauge", None, SignalBinding("b1", "y"))
    other._write_panel(model.with_suffix(".lcpanel"))
    assert window.open_file(model)
    assert window.panel.panel.items == items and window.panel.panel.modified


def test_opening_a_panel_updates_the_screen(open_window, model, answers, errors, tmp_path):
    window = open_window(model)
    fill(window)
    path = tmp_path / "其他.lcpanel"
    window._write_panel(path)
    path.write_text(path.read_text("utf-8").replace('"常數"', '"舊名"'), "utf-8")
    window = open_window(model)
    window.tabs.setCurrentWidget(window.table)
    assert window.open_panel(path)
    assert window.tabs.currentWidget() is window.panel
    assert window.panel._body.currentIndex() == 1 and window.panel.edit_button.isEnabled()
    assert "「舊名」現在是「常數」" in window.messages.toPlainText()
    window._write_panel(path)  # 存檔後視為已確認
    assert window._panel_notices == ()
    window.open_file(model)
    assert "舊名" not in window.messages.toPlainText()
    # 檔案有問題時不必先問是否儲存目前的面板。
    window.panel.panel.remove(window.panel.panel.items[0])
    path.write_text("{", "utf-8")
    assert not window.open_panel(path) and "不是正確的 JSON" in errors[0]


def test_replaced_items_release_and_disappear(open_window, model):
    window = open_window(model)
    panel = window.panel.panel
    button = panel.add("button", None, ParamBinding("b1", "value", on=5.0, off=2.0), 460)
    saved = panel.contents
    button.item.button.setDown(True)
    button.item.button.pressed.emit()
    assert window._execution.params("b1")["value"] == 5.0
    panel.load(saved)
    assert window._execution.params("b1")["value"] == 2.0  # 按住中的按鈕已放開
    assert button.isHidden() and panel.items[0] is not button


def test_growth_after_connecting_is_not_a_change(open_window, model):
    window = open_window(model)
    panel, execution = window.panel.panel, window._execution
    panel.set_execution(None)
    item = SavedItem("gauge", {}, SignalBinding("b2", "y"), Rect(0, 0, 10, 10))
    panel.load([item])
    minimum = panel.items[0].minimum
    assert panel.items[0].place == Rect(0, 0, *minimum) and not panel.modified
    panel.load([replace(item, place=Rect(0, 0, 300, 300))])
    panel.place(panel.items[0], Rect(0, 0, 10, 10))  # 代替連結後需要更大空間的元件
    panel.set_execution(execution)
    assert panel.items[0].place == Rect(0, 0, *panel.items[0].minimum)
    assert not panel.modified and not panel.can_undo
