"""使用者模組庫的介面：以滑鼠存入、拖放、存成新版與更新，和解析解及存檔的文字比對。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication
from test_diagram_copy import choose
from test_diagram_undo import redo, undo
from test_levels import nested
from test_palette import QDragEnterEvent, drag_event, drop, mime
from test_panel_view import add
from test_subsystem_view import double_click, edit, join, put
from test_userlibrary import (
    CONSTANT,
    GAIN,
    LIBRARY,
    OUT,
    SCOPE,
    K,
    U,
    Y,
    lag,
    set_gain,
    wired,
)
from test_userlibrary import edit as change
from test_wiring import click, finish, middle

from labcontrol.apps.catalog import user_key
from labcontrol.apps.userlibrary import (
    Status,
    UserLibrary,
    dump_module,
    insert,
    save_revision,
    uses,
)
from labcontrol.core.hierarchy import MAX_DEPTH
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model, save_model
from labcontrol.gui.library_dialog import StoreDialog, UpdateDialog
from labcontrol.gui.main_window import MainWindow

pytestmark = pytest.mark.filterwarnings("ignore:Function. 'QDrag:DeprecationWarning")
CHECKED, UNCHECKED = Qt.CheckState.Checked, Qt.CheckState.Unchecked


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "模組庫"


@pytest.fixture
def others(folder):
    """同一個資料夾，由另一個程式開啟。"""
    return UserLibrary(folder, LIBRARY)


@pytest.fixture
def window(qtbot, folder):
    window = MainWindow(library_folder=folder)
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def dialogs(monkeypatch):
    """依序處理開啟的對話框；結束時必須全部用完。"""
    actions = []
    for cls in (StoreDialog, UpdateDialog):
        monkeypatch.setattr(cls, "exec", lambda dialog: actions.pop(0)(dialog))
    yield actions
    assert actions == []


def same_registry(model, window):
    """以視窗的模組庫重新建立，才能直接放入視窗中的模型。"""
    return parse_model(dump_model(model), window._registry).model


def show(window, model, tmp_path, name="a.lcmodel"):
    """存檔後開啟，回傳視窗中的模型。"""
    path = tmp_path / name
    save_model(path, model, SimulationSettings("rk4", "0.01", "2"))
    assert window.open_file(path)
    window.views.setCurrentWidget(window.diagram)
    return window._opened.model


def text_of(window):
    return dump_model(window._opened.model, window._opened.settings)


def store(name=None, description=None, *, new=None):
    def action(dialog):
        if new is not None:
            (dialog.new_button if new else dialog.revise_button).click()
        if name is not None:
            dialog.name_edit.setText(name)
        if description is not None:
            dialog.description_edit.setPlainText(description)
        dialog.save_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.message.text()

    return action


def states(dialog):
    """每一列能否勾選與是否勾選；不能勾選時為 None。"""
    rows = [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]
    checkable = Qt.ItemFlag.ItemIsUserCheckable
    result = []
    for row, use in zip(rows, dialog._uses, strict=True):
        assert use.replaceable == (row.data(0, Qt.ItemDataRole.CheckStateRole) is not None)
        result.append(
            row.checkState(0) == CHECKED if use.replaceable and row.flags() & checkable else None
        )
    return result


def update_all(expected=None):
    def action(dialog):
        if expected is not None:
            assert states(dialog) == expected
        dialog.update_button.click()
        assert dialog.result() == dialog.DialogCode.Accepted, dialog.message.text()

    return action


def run_and_check(window, qtbot, gain):
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    window.run_action.trigger()
    finish(window, qtbot)
    (record,) = window._execution.simulation.result.records
    exact = 3 * (1 - np.exp(-gain * record.time))
    assert record.time[-1] == 2 and np.abs(record.series[0].values - exact).max() < 1e-6


# --- 存入與放入 ---


def test_store_with_the_mouse_and_reuse_in_another_model(
    window, qtbot, tmp_path, dialogs, monkeypatch, others
):
    show(window, wired(lambda m: m.add_subsystem(lag(), "濾波器"))[0], tmp_path)
    view, diagram = window.diagram, window.diagram.canvas.diagram
    choose(view)
    assert not view.store_button.isEnabled() and not window.store_action.isEnabled()
    click(view, middle(view, "b1"))
    assert not view.store_button.isEnabled()  # 常數不是子系統
    click(view, middle(view, "b2"))
    assert view.store_button.isEnabled() and window.store_action.isEnabled()
    dialogs.append(store("一階濾波", "第一行\n第二行"))
    before = text_of(window)
    view.store_button.click()
    assert "已存入模組庫：「一階濾波」第 1 版" in view.canvas.notice.text()
    assert "把「濾波器」存入模組庫" in view.undo_button.toolTip()
    others.reload()
    (module,) = others.modules
    assert user_key(module) in view.palette_view.shown
    assert diagram.root.node("b2").library == module.ref
    assert window._model_modified and text_of(window) != before
    assert window.messages.text == "檢查完成，沒有發現問題"

    window.new_action.trigger()
    palette = view.palette_view
    item = palette._items[user_key(module)]
    assert item.parent().text(0) == "使用者模組庫" and not item.parent().isHidden()
    palette.tree.setCurrentItem(item)
    assert (
        palette.details.toPlainText() == "一階濾波\n第一行\n第二行\n第 1 版，檔案 一階濾波.lcblock"
    )
    drop(view, QPoint(300, 200), user_key(module))
    (system,) = diagram.selection
    where = view.canvas.mapToScene(QPoint(300, 200))
    corner = diagram.root.position(system)
    assert abs(corner.x + 50 - where.x()) <= 5
    source, scope = put(view, CONSTANT), put(view, SCOPE)
    choose(view, source)
    edit(monkeypatch, "設定", value="3")
    view.modify_button.click()
    join(view, source, system, U)
    join(view, system, scope, "u1", start=Y)
    diagram.configure_simulation(SimulationSettings("rk4", "0.01", "2"))
    run_and_check(window, qtbot, 2.0)
    path = tmp_path / "b.lcmodel"
    assert window._write_model(path)
    text = path.read_text("utf-8")
    assert window.open_file(path) and text_of(window) == text
    assert window._opened.model.node(system).library == module.ref


def test_double_click_adds_beside_the_others_and_undo_removes_it(window, qtbot, others):
    module = others.create("濾波", lag())
    window.new_action.trigger()  # 開始新的模型時重新讀取
    view, model = window.diagram, window._opened.model
    empty = text_of(window)
    item = view.palette_view._items[user_key(module)]
    view.palette_view.tree.itemDoubleClicked.emit(item, 0)
    view.palette_view.tree.itemDoubleClicked.emit(item, 0)
    assert [node.name for node in model.nodes] == ["濾波", "濾波 2"]
    assert model.position("b1") != model.position("b2")
    undo(view, qtbot)
    undo(view, qtbot)
    assert text_of(window) == empty
    redo(view, qtbot)
    assert model.nodes[0].library == module.ref
    assert "取自使用者模組庫，第 1 版" in view.canvas.diagram.blocks["b1"].toolTip()


def test_unknown_module_is_not_accepted_and_depth_limit_changes_nothing(window, others):
    module = others.create("很深", nested(MAX_DEPTH - 1))
    window.new_action.trigger()
    view, diagram = window.diagram, window.diagram.canvas.diagram
    assert not drag_event(view, QDragEnterEvent, QPoint(50, 50), mime("user-module:" + "0" * 32))
    assert not drag_event(view, QDragEnterEvent, QPoint(50, 50), mime(module.id))
    drop(view, QPoint(100, 100), user_key(module))
    outer = put(view, "labcontrol.subsystem.system")
    double_click(view, outer)
    text, errors = text_of(window), []
    view.canvas.failed.connect(lambda title, error: errors.append(title))
    window.diagram.failed.disconnect(window._show_error)
    view.palette_view.chosen.emit(user_key(module))
    QApplication.processEvents()
    assert errors == ["無法加入模組"]
    assert text_of(window) == text and diagram.path == (outer,) and diagram.blocks == {}


def test_new_version_and_update_from_the_dialogs(window, qtbot, tmp_path, dialogs, others):
    """甲存成新版，乙更新：結果和解析解相同，復原與重做後和當時存檔的文字相同。"""
    module = others.create("濾波", lag(), "說明")
    other = wired(lambda m: insert(m, module, "乙"))[0]
    author, block = wired(lambda m: insert(m, module, "甲"))
    model = show(window, author, tmp_path)
    view = window.diagram
    diagram = view.canvas.diagram
    diagram.open_level((block,))
    diagram.configure(K, "增益", {"gain": 5.0})
    view.leave_button.click()
    assert "內容在模型中修改過" in window.messages.text
    assert diagram.selection == [block]

    def revise(dialog):
        assert dialog.revise_button.isChecked() and dialog.revise_button.isEnabled()
        assert "「濾波」的第 2 版" in dialog.revise_button.text()
        assert (dialog.name_edit.text(), dialog.description_edit.toPlainText()) == ("濾波", "說明")
        dialog.new_button.click()
        assert dialog.name_edit.text() == "甲"  # 新的模組以子系統的名稱為預設
        dialog.revise_button.click()
        assert dialog.name_edit.text() == "濾波"
        dialog.save_button.click()

    dialogs.append(revise)
    window.store_action.trigger()
    assert "第 2 版" in view.canvas.notice.text()
    assert model.node(block).library.revision == 2
    assert window.messages.text == "檢查完成，沒有發現問題"
    dialogs.append(store())
    steps, edits = len(diagram.history._steps), []
    window.diagram.edited.connect(lambda: edits.append(1))
    view.store_button.click()
    assert edits == []  # 模型沒有改變，先前的模擬結果保留
    assert "沒有存成新版" in view.canvas.notice.text()
    assert len(diagram.history._steps) == steps

    model = show(window, other, tmp_path, "b.lcmodel")
    assert "模組庫有較新的版本" in window.messages.text
    assert "更新使用者模組…" in window.messages.text
    (newer,) = [n for n in window.messages.notices if "模組庫有較新的版本" in n.text]
    assert [window.diagram.canvas.diagram.root.find(x).library.id for x in newer.blocks] == [
        window._library.modules[0].id
    ]
    before = text_of(window)
    run_and_check(window, qtbot, 2.0)
    dialogs.append(update_all([True]))
    window.update_action.trigger()
    after = text_of(window)
    assert model.node("b2").name == "乙" and diagram.selection == ["b2"]
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert "更新「乙」" in view.undo_button.toolTip()
    run_and_check(window, qtbot, 5.0)
    undo(view, qtbot)
    assert text_of(window) == before and "較新的版本" in window.messages.text
    assert diagram.selection == ["b2"]
    redo(view, qtbot)
    assert text_of(window) == after


def test_undoing_a_save_keeps_the_file_and_can_be_updated_again(window, qtbot, dialogs, others):
    module = others.create("濾波", lag())
    window.new_action.trigger()
    view, model = window.diagram, window._opened.model
    view.palette_view.chosen.emit(user_key(module))
    change(model, "b1", set_gain(5.0))
    view.canvas.diagram._commit("修改")
    dialogs.append(store())
    view.store_button.click()
    view.canvas.diagram.clearSelection()
    undo(view, qtbot)
    assert view.canvas.diagram.selection == ["b1"]  # 指出改變的是哪一個
    others.reload()
    assert others.modules[0].revision == 2 and model.node("b1").library.revision == 1
    (use,) = uses(model, others)
    assert (use.status, use.modified, use.safe) == (Status.OUTDATED, False, True)
    dialogs.append(update_all([True]))  # 內容相同，不會失去任何東西
    window.update_action.trigger()
    assert model.node("b1").library == others.modules[0].ref


# --- 會失去修改、缺檔與其他情形的說明 ---


def test_update_that_loses_changes_needs_a_check_mark(window, qtbot, tmp_path, dialogs, others):
    module = others.create("濾波", lag())
    model, block = wired(lambda m: insert(m, module))
    second = insert(model, module, "沒有改過")
    others.revise(module.ref, change_gain(module.model, 7.0))
    change(model, block, set_gain(5.0))
    model = show(window, model, tmp_path)
    before = text_of(window)

    def look(dialog):
        assert states(dialog) == [False, True]
        first = dialog.tree.topLevelItem(0)
        assert first.text(3) == "模組庫較新，在模型中修改過"
        assert "失去模型中的內容" in dialog.about.text() and not dialog.warning.text()
        first.setCheckState(0, CHECKED)
        assert "有 1 個會失去" in dialog.warning.text()
        first.setCheckState(0, UNCHECKED)
        dialog.tree.topLevelItem(1).setCheckState(0, UNCHECKED)
        assert not dialog.update_button.isEnabled()
        dialog.accept()  # 沒有勾選時不更新
        assert dialog.result() != dialog.DialogCode.Accepted
        dialog.reject()

    dialogs.append(look)
    window.update_action.trigger()
    assert text_of(window) == before

    dialogs.append(update_all([False, True]))
    window.update_action.trigger()
    assert model.inner(block).node(K).params["gain"] == 5.0
    assert model.inner(second).node(K).params["gain"] == 7.0

    def agree(dialog):
        assert states(dialog) == [False, None]  # 已經相同的不能勾選
        assert dialog.tree.topLevelItem(1).text(3) == "相同"
        dialog.tree.topLevelItem(0).setCheckState(0, CHECKED)
        dialog.update_button.click()

    dialogs.append(agree)
    window.update_action.trigger()
    assert model.inner(block).node(K).params["gain"] == 7.0
    undo(window.diagram, qtbot)
    undo(window.diagram, qtbot)
    assert text_of(window) == before


def change_gain(inner, value):
    inner = inner.copy()
    inner.set_params(K, {"gain": value})
    return inner


def test_missing_broken_and_conflicting_files_are_explained(
    window, qtbot, tmp_path, dialogs, others, folder
):
    module, kept = others.create("濾波", lag()), others.create("保留", lag(3.0))
    model, block = wired(lambda m: insert(m, module, "甲<b>"))
    model = show(window, model, tmp_path)
    palette = window.diagram.palette_view
    assert palette._broken_group.isHidden()
    module.path.write_text("{", "utf-8")
    choose(window.diagram, block)
    window.reload_action.trigger()
    assert "1 個檔案無法使用" in window.statusBar().currentMessage()
    assert "模組庫中沒有這個模組" in window.messages.text
    assert user_key(module) not in palette._items and user_key(kept) in palette.shown
    assert not palette._broken_group.isHidden()
    assert palette._broken_group.text(0) == "無法使用的模組檔（1）"
    palette.tree.setCurrentItem(palette._broken_group.child(0))
    assert "濾波.lcblock" in palette.details.toPlainText()
    assert "修正方式" in palette.details.toPlainText()
    palette.search_box.setText("保留")
    assert palette._broken_group.isHidden() and palette.shown == [user_key(kept)]
    palette.search_box.clear()

    def missing(dialog):
        assert states(dialog) == [None] and not dialog.update_button.isEnabled()
        assert dialog.tree.topLevelItem(0).text(3) == "模組庫中沒有"
        assert "仍可模擬" in dialog.about.text() and "修正方式" in dialog.about.text()
        dialog.reject()

    def only_new(dialog):
        assert dialog.revise_button.isHidden() and dialog.new_button.isChecked()
        assert "沒有原本的模組" in dialog.reason.text()
        dialog.reject()

    dialogs += [missing, only_new]
    window.update_action.trigger()
    window.store_action.trigger()
    run_and_check(window, qtbot, 2.0)  # 缺檔不影響模擬

    module.path.unlink()  # 以相同的編號存入不同的內容
    same = UserLibrary(folder, LIBRARY)
    clash = replace(module, model=change_gain(module.model, 9.0))
    module.path.write_text(dump_module(clash), "utf-8")
    same.reload()
    assert uses(model, same)[0].status is Status.CONFLICT

    def conflict(dialog):
        assert states(dialog) == [False]
        assert dialog.tree.topLevelItem(0).text(3) == "編號相同但內容不同"
        dialog.reject()

    def refused(dialog):
        assert not dialog.revise_button.isEnabled() and dialog.new_button.isChecked()
        assert "不能存成新版" in dialog.reason.text()
        dialog.reject()

    dialogs += [conflict, refused]
    window.update_action.trigger()
    window.store_action.trigger()


def test_problems_while_storing_keep_the_dialog_open(window, dialogs, others, folder):
    others.create("濾波", lag())
    window.new_action.trigger()
    view, model = window.diagram, window._opened.model
    model.add_subsystem(same_registry(lag(), window), "濾波")
    empty = model.add_subsystem(Model(window._registry), "空的")
    view.canvas.set_model(model)
    choose(view, "b1")
    text = text_of(window)

    def twice(dialog):
        assert dialog.revise_button.isHidden() and not dialog.reason.text()
        dialog.save_button.click()
        assert "模組庫已經有「濾波」" in dialog.message.text()
        assert dialog.result() != dialog.DialogCode.Accepted
        dialog.name_edit.setText(" ")
        dialog.save_button.click()
        assert "不可空白" in dialog.message.text()
        assert text_of(window) == text and len(list(folder.iterdir())) == 1
        store("另一個")(dialog)

    dialogs.append(twice)
    view.store_button.click()
    assert len(list(folder.iterdir())) == 2 and model.node("b1").library is not None

    def nothing(dialog):
        dialog.save_button.click()
        assert "沒有內容" in dialog.message.text()
        dialog.reject()

    choose(view, empty)
    dialogs.append(nothing)
    view.store_button.click()
    assert model.node(empty).library is None


def test_update_reports_lost_links_and_taken_over_bindings(
    window, qtbot, tmp_path, dialogs, others, monkeypatch
):
    module = others.create("濾波", lag())

    def with_output(name, gain):
        def do(inner):
            port = inner.add(OUT, name)
            inner.connect((K, "y"), (port, "u"))
            inner.rename(K, gain)
            return port

        return do

    model, block = wired(lambda m: insert(m, module, "甲"))
    port = change(model, block, with_output("速度", "增益"))
    sink = model.add(SCOPE, "速度紀錄")
    model.connect((block, port), (sink, "u1"))
    author, b = wired(lambda m: insert(m, module))
    change(author, b, with_output("誤差輸出", "別的模組"))
    save_revision(author, b, others)

    model = show(window, model, tmp_path)
    add(window.panel, monkeypatch, "number", f"{block}/{K}", "gain")

    def agree(dialog):
        dialog.tree.topLevelItem(0).setCheckState(0, CHECKED)
        dialog.update_button.click()

    dialogs.append(agree)
    window.update_action.trigger()
    text = window.messages.text
    assert "模組「甲」更新後，無法判斷埠「速度」" in text and "重新連接" in text
    assert "面板綁定的模組「甲 › 增益」現在是「甲 › 別的模組」" in text
    located = {n.text.split("\n")[0]: n.blocks for n in window.messages.notices}
    assert [located[x] for x in located if "無法判斷埠" in x] == [(block,)]
    assert [located[x] for x in located if "現在是" in x] == [(f"{block}/{K}",)]
    assert all(target.block_id != sink for _, target in model.connections)
    undo(window.diagram, qtbot)
    assert "無法判斷埠" not in window.messages.text
    assert len(model.connections) == 3


# --- 各層與執行中 ---


def test_update_in_several_levels_is_one_step(window, qtbot, tmp_path, dialogs, others):
    module = others.create("濾波", lag())
    inner = Model(LIBRARY)
    insert(inner, module, "內")
    model = Model(LIBRARY)
    outer = model.add_subsystem(inner, "外層")
    top = insert(model, module, "上")
    others.revise(module.ref, change_gain(module.model, 5.0))
    model = show(window, model, tmp_path)
    view, diagram = window.diagram, window.diagram.canvas.diagram
    before = text_of(window)
    diagram.open_level((outer, "b1"))  # 正在看的內容會被換掉
    dialogs.append(update_all([True, True]))
    window.update_action.trigger()
    assert diagram.path == (outer,) and diagram.selection == ["b1"]
    assert view.level_label.text() == "位置：最上層 › 外層"
    gains = [node.params["gain"] for _, _, node in model.walk() if node.type_id == GAIN]
    assert gains == [5.0, 5.0]
    assert "更新 2 個使用者模組" in view.undo_button.toolTip()
    after = text_of(window)
    undo(view, qtbot)
    assert text_of(window) == before and diagram.path == ()
    assert diagram.selection == [outer, top]
    diagram.open_level((outer,))
    redo(view, qtbot)
    assert text_of(window) == after and diagram.path == ()

    undo(view, qtbot)
    diagram.open_level((outer,))  # 只更新內層時，留在這一層並由這一層復原
    dialogs.append(lambda d: (d.tree.topLevelItem(1).setCheckState(0, UNCHECKED), d.accept()))
    window.update_action.trigger()
    assert diagram.path == (outer,) and diagram.selection == ["b1"]
    diagram.open_level(())
    undo(view, qtbot)
    assert diagram.path == (outer,) and text_of(window) == before


def test_failed_update_changes_nothing(window, tmp_path, dialogs, others):
    """第一個可以更新，第二個會超過層數的上限：兩個都不更新。"""
    module = others.create("濾波", lag())
    inner = Model(LIBRARY)
    insert(inner, module)
    for _ in range(MAX_DEPTH - 2):
        outer = Model(LIBRARY)
        outer.add_subsystem(inner)
        inner = outer
    model = Model(LIBRARY)
    insert(model, module)
    model.add_subsystem(inner)
    deeper = module.model.copy()
    for _ in range(2):  # 內層多兩層
        outer = Model(LIBRARY)
        outer.add_subsystem(deeper)
        deeper = outer
    others.revise(module.ref, deeper)
    show(window, model, tmp_path)
    before = text_of(window)

    def fail(dialog):
        dialog.update_button.click()
        assert dialog.message.text() and dialog.result() != dialog.DialogCode.Accepted
        assert text_of(window) == before
        dialog.reject()

    dialogs.append(fail)
    window.update_action.trigger()
    assert text_of(window) == before
    assert not window.diagram.canvas.can_go(-1)


def test_library_actions_are_disabled_while_running(window, qtbot, tmp_path, others, folder):
    module = others.create("濾波", lag())
    assert not window.update_action.isEnabled() and not window.store_action.isEnabled()
    model, block = wired(lambda m: insert(m, module))
    show(window, model, tmp_path)
    others.revise(module.ref, change_gain(module.model, 5.0))
    choose(window.diagram, block)
    assert window.store_action.isEnabled() and window.update_action.isEnabled()
    window.speed_box.setCurrentIndex(0)
    window.run_action.trigger()
    assert window._active
    assert not window.store_action.isEnabled() and not window.update_action.isEnabled()
    assert not window.diagram.store_button.isEnabled()
    text = text_of(window)
    window.diagram.canvas.request_store()  # 沒有準備對話框，開啟時會失敗
    assert window.diagram.update_modules() is None
    window.diagram.palette_view.chosen.emit(user_key(module))
    window.reload_action.trigger()  # 只重新比較，不影響執行
    assert window._active and "較新的版本" in window.messages.text
    assert text_of(window) == text
    window.stop_action.trigger()
    qtbot.waitUntil(lambda: not window._active, timeout=20000)
    window._refresh()
    assert window.store_action.isEnabled() and window.update_action.isEnabled()


def test_reloading_keeps_the_search_and_the_selected_module(window, others):
    first = others.create("濾波甲", lag())
    window.new_action.trigger()
    palette = window.diagram.palette_view
    palette._user_group.setExpanded(False)
    palette.search_box.setText("濾波")
    assert palette.shown == [user_key(first)]
    second = others.create("濾波乙", lag(3.0), "說明")
    third = others.create("放大", lag(4.0), "濾波之後放大")
    window.reload_action.trigger()
    assert palette.shown == [user_key(m) for m in others.modules]
    assert palette.tree.currentItem() is palette._items[user_key(first)]
    assert "濾波甲" in palette.details.toPlainText()
    palette.search_box.clear()
    assert not palette._user_group.isExpanded()
    second.path.unlink()
    third.path.unlink()
    window.reload_action.trigger()
    assert user_key(second) not in palette._items
    first.path.unlink()
    window.reload_action.trigger()
    assert palette._user_group.isHidden()


def test_dialog_without_modules_and_context_menu(window, dialogs, others):
    window.new_action.trigger()

    def empty(dialog):
        assert "沒有使用模組庫的模組" in dialog.about.text()
        assert not dialog.update_button.isEnabled()
        dialog.reject()

    dialogs.append(empty)
    window.update_action.trigger()
    view, model = window.diagram, window._opened.model
    model.add_subsystem(same_registry(lag(), window), "A&B")
    view.canvas.set_model(model)
    choose(view, "b1")
    (action,) = [a for a in view.canvas.context_menu().actions() if "存入模組庫" in a.text()]
    assert action.isEnabled()
    dialogs.append(store())
    action.trigger()
    others.reload()
    assert [module.name for module in others.modules] == ["A&B"]

    def label(dialog):
        assert "「A&&B」的第 2 版" in dialog.revise_button.text()  # 不可當成快速鍵
        dialog.reject()

    dialogs.append(label)
    view.store_button.click()


def test_store_new_from_an_existing_module(window, dialogs, others):
    """取自模組庫的子系統也可以存成另一個新的模組，原有的檔案不變。"""
    module = others.create("濾波", lag())
    window.new_action.trigger()
    view, model = window.diagram, window._opened.model
    view.palette_view.chosen.emit(user_key(module))
    text = module.path.read_text("utf-8")
    dialogs.append(store("新的", new=True))
    view.store_button.click()
    others.reload()
    assert {m.name for m in others.modules} == {"濾波", "新的"}
    assert module.path.read_text("utf-8") == text
    assert model.node("b1").library.id != module.id
