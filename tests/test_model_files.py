"""主視窗的模型檔：新增、儲存、另存、未儲存的提示，以及舊版格式的原檔。"""

import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox
from test_main_window import cell, errors, ramp, save, unlimited, wait_for  # noqa: F401
from test_wiring import GAIN, INTEGRATOR, SCOPE, port, wire

from labcontrol.apps.binding import ParamBinding, SignalBinding
from labcontrol.apps.panelfile import load_panel
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import keep_copy
from labcontrol.core.model import Model
from labcontrol.core.modelfile import (
    FORMAT_VERSION,
    SimulationSettings,
    dump_model,
    load_model,
)
from labcontrol.engine.execution import RunState
from labcontrol.gui import main_window
from labcontrol.gui.main_window import MainWindow

ROOT = Path(__file__).parent
CONSTANT = "labcontrol.sources.constant"
Button = QMessageBox.StandardButton


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1500, 900)
    window.show()
    return window


@pytest.fixture
def asked(monkeypatch):
    """依序回答問題並記下問的內容；測試須檢查 ``seen``。沒有準備回答時，例如結束時關閉視窗，不儲存。"""
    asked = SimpleNamespace(replies=[], seen=[])

    def reply(_, what):
        asked.seen.append(what)
        return asked.replies.pop(0) if asked.replies else Button.Discard

    monkeypatch.setattr(MainWindow, "_ask_to_save", reply)
    monkeypatch.setattr(MainWindow, "_ask_to_keep", reply)
    yield asked
    assert asked.replies == []


@pytest.fixture
def choose(monkeypatch):
    """依序在存檔對話框選擇檔案；None 是取消。記下每次建議的名稱。"""

    choose = SimpleNamespace(paths=[], suggested=[])

    def execute(dialog):
        assert dialog.acceptMode() is QFileDialog.AcceptMode.AcceptSave
        assert not dialog.testOption(QFileDialog.Option.DontConfirmOverwrite)
        choose.suggested.append(Path(dialog.selectedFiles()[0]).name)
        path = choose.paths.pop(0)
        if path is None:
            return QFileDialog.DialogCode.Rejected
        dialog.selectFile(str(path))
        return QFileDialog.DialogCode.Accepted

    monkeypatch.setattr(QFileDialog, "exec", execute)
    yield choose
    assert choose.paths == []


@pytest.fixture
def path(tmp_path):
    return save(tmp_path / "a.lcmodel", ramp)


def scene(window):
    return window.diagram.canvas.diagram


def edit(window):
    """使用者的一次編輯；不影響模型能否執行。"""
    block = window._opened.model.nodes[0]
    scene(window).configure(block.id, block.name + "′", block.params)


def add_slider(window):
    window.panel.panel.add("slider", None, ParamBinding("b1", "value"), 460)


def starred(window):
    title = window.windowTitle()
    assert (" * - LabControl" in title) == window._model_modified
    return window._model_modified


def text_of(window):
    return dump_model(window._opened.model, window._opened.settings)


# --- 由空白開始 ---


def test_a_model_drawn_by_mouse_is_saved_and_gives_the_same_result(
    window, qtbot, tmp_path, choose, asked
):
    assert not window.save_action.isEnabled() and not window.save_as_action.isEnabled()
    window.new_action.trigger()
    assert window.windowTitle().startswith("未命名 - ") and not starred(window)
    assert window.views.currentWidget() is window.diagram
    assert window.save_action.isEnabled()  # 還沒有檔案
    canvas = window.diagram.canvas
    for n, kind in enumerate((CONSTANT, INTEGRATOR, GAIN, SCOPE)):
        canvas.add_block(kind, middle_left(canvas) + QPoint(170 * n, 0))
    source, integrator, gain, scope = (node.id for node in window._opened.model.nodes)
    view = window.diagram
    wire(view, port(view, source, "y", output=True), port(view, integrator, "u"))
    wire(view, port(view, integrator, "y", output=True), port(view, gain, "u"))
    wire(view, port(view, gain, "y", output=True), port(view, scope, "u1"))
    scene(window).configure(source, "常數", {"value": 2.0})
    scene(window).configure(gain, "增益", {"gain": -3.0})
    assert starred(window)
    unlimited(window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    name = window._opened.model.node(gain).name
    # 解析解：-3 × 2 × 10 秒。
    row = [window.table.item(r, 0).text() for r in range(window.table.rowCount())]
    (shown,) = [x for x in row if name in x]
    assert float(cell(window, shown)) == pytest.approx(-60, rel=1e-9)
    before = cell(window, shown)

    choose.paths.append(tmp_path / "第一個")  # 沒有填副檔名
    window.save_action.trigger()
    assert choose.suggested == ["未命名.lcmodel"]
    path = tmp_path / "第一個.lcmodel"
    assert not starred(window) and window.windowTitle().startswith("第一個.lcmodel - ")
    assert window.summary.text().startswith("第一個.lcmodel：4 個模組、3 條連線")
    assert not window.save_action.isEnabled()
    assert window.state_label.text() == RunState.FINISHED.value  # 存檔不清除結果
    assert path.read_text("utf-8") == text_of(window)

    other = MainWindow()
    qtbot.addWidget(other)
    assert other.open_file(path) and not other._model_modified
    unlimited(other)
    other.run_action.trigger()
    wait_for(qtbot, other, RunState.FINISHED)
    assert cell(other, shown) == before
    assert asked.seen == []


def middle_left(canvas):
    return QPoint(90, canvas.viewport().height() // 2)


def test_a_blank_model_has_the_default_settings(window, asked):
    assert window.new_model()
    assert text_of(window) == dump_model(Model(load_library()), SimulationSettings())
    assert window.close() and asked.seen == []  # 空白的模型不必詢問


# --- 是否需要存檔 ---


def test_modified_follows_the_content_not_the_actions(window, path, qtbot):
    window.open_file(path)
    assert not starred(window) and not window.save_action.isEnabled()
    before = path.read_bytes()
    edit(window)
    assert starred(window) and window.save_action.isEnabled()
    scene(window).go(-1)
    assert not starred(window)
    scene(window).blocks["b1"].setSelected(True)
    scene(window).nudge(10, 0)  # 位置也會存檔
    assert starred(window)
    scene(window).nudge(-10, 0)
    assert not starred(window)
    scene(window).go(-1)
    assert starred(window)
    window.save_action.trigger()
    assert not starred(window) and path.read_bytes() != before
    scene(window).go(1)
    assert starred(window)  # 存檔後仍可重做，內容又和檔案不同


def test_random_edits_agree_with_the_saved_text(window, path, qtbot):
    window.open_file(path)
    rng, seen = random.Random(3), set()
    for _ in range(150):
        action = rng.choice(["move", "move", "edit", "undo", "undo", "redo", "add", "save"])
        diagram = scene(window)
        if action == "move":
            diagram.clearSelection()
            diagram.blocks[rng.choice(list(diagram.blocks))].setSelected(True)
            diagram.nudge(rng.choice([-10, 10]), 0)
        elif action == "edit":
            edit(window)
        elif action == "add":
            window.diagram.canvas.add_block(GAIN)
        elif action == "save":
            window.save()
        else:
            diagram.go(-1 if action == "undo" else 1)
        same = path.read_text("utf-8") == text_of(window)
        # 剛開啟時，檔案沒有自動排列的位置；第一次存檔後才能直接比較。
        if "save" in seen:
            assert starred(window) is not same
            seen.add(same)
        seen.add(action)
    assert {True, False} <= seen


def test_saving_the_model_and_the_panel_together(window, path, choose):
    window.open_file(path)
    add_slider(window)
    model = path.read_bytes()
    window.save_action.trigger()  # 只有面板改變：不詢問位置，也不改寫模型檔
    panel = path.with_suffix(".lcpanel")
    assert len(load_panel(panel).items) == 1 and path.read_bytes() == model
    assert not window.panel.panel.modified and not window.save_action.isEnabled()
    before = panel.stat().st_mtime_ns, panel.read_bytes()
    edit(window)
    window.save_action.trigger()
    assert path.read_bytes() != model
    assert (panel.stat().st_mtime_ns, panel.read_bytes()) == before


def test_an_existing_panel_file_is_not_replaced_silently(window, path, choose):
    panel = path.with_suffix(".lcpanel")
    panel.write_text("{", "utf-8")  # 損壞，因此沒有載入
    window.open_file(path)
    add_slider(window)
    edit(window)
    choose.paths.append(None)
    assert not window.save()
    assert choose.suggested == ["a.lcpanel"] and panel.read_text("utf-8") == "{"
    assert not window._model_modified and window.panel.panel.modified


def test_adjusted_parameters_are_mentioned_but_not_saved(window, path):
    window.open_file(path)
    add_slider(window)
    window.panel.panel.items[0].item.changed.emit(4.0)
    edit(window)
    window.save_action.trigger()
    assert "調整過的 1 個參數不會寫入模型" in window.statusBar().currentMessage()
    assert load_model(path, load_library()).model.node("b1").params["value"] == 2.0
    add_slider(window)
    window.save_action.trigger()  # 沒有寫入模型檔，不必說明
    assert window.statusBar().currentMessage() == "已儲存：a.lcmodel、a.lcpanel"


def test_saving_while_paused_keeps_the_simulation(window, path, qtbot):
    window.open_file(path)
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert not window.new_action.isEnabled() and not window.new_model()
    scene(window).blocks["b1"].setSelected(True)
    scene(window).nudge(0, 10)
    execution = window._execution
    window.save_action.trigger()
    assert not starred(window) and window._execution is execution
    assert execution.status.state is RunState.PAUSED


# --- 失敗 ---


def test_a_failed_save_changes_nothing(window, path, errors, monkeypatch):  # noqa: F811
    window.open_file(path)
    edit(window)
    before, files = path.read_bytes(), sorted(path.parent.iterdir())

    def broken(*_):
        raise OSError(28, "磁碟已滿")

    monkeypatch.setattr("labcontrol.core.files.os.replace", broken)
    assert not window.save()
    assert "磁碟已滿" in errors[0]
    assert path.read_bytes() == before and sorted(path.parent.iterdir()) == files
    assert starred(window) and window._path == path
    monkeypatch.undo()
    assert window.save() and path.read_text("utf-8") == text_of(window)


def test_a_failed_save_as_keeps_the_old_place(window, path, errors, choose, tmp_path):  # noqa: F811
    window.open_file(path)
    add_slider(window)
    window.save()
    edit(window)
    choose.paths.append(tmp_path / "沒有這個資料夾" / "b.lcmodel")
    assert not window.save_as()
    assert "無法寫入" in errors[0] and window._path == path and starred(window)
    assert window._panel_path == path.with_suffix(".lcpanel")
    assert not window.panel.panel.modified


def test_a_panel_file_is_never_overwritten_by_a_model(window, path, errors):  # noqa: F811
    window.open_file(path)
    add_slider(window)
    window.save()
    panel = path.with_suffix(".lcpanel")
    before = panel.read_bytes()
    assert not window._write_model(panel)
    assert "面板檔" in errors[0] and panel.read_bytes() == before and window._path == path


# --- 另存 ---


def test_save_as_takes_the_panel_along(window, path, choose, tmp_path):
    window.open_file(path)
    add_slider(window)
    window.save()
    old = path.read_bytes(), path.with_suffix(".lcpanel").read_bytes()
    edit(window)
    choose.paths += [None, tmp_path / "b.lcmodel"]
    assert not window.save_as() and starred(window)
    assert window.save_as()
    assert choose.suggested == ["a.lcmodel"] * 2
    assert (path.read_bytes(), path.with_suffix(".lcpanel").read_bytes()) == old
    assert window._path == tmp_path / "b.lcmodel"
    assert window._panel_path == tmp_path / "b.lcpanel"
    assert load_panel(tmp_path / "b.lcpanel").items == window.panel.panel.contents
    assert load_panel(tmp_path / "b.lcpanel").blocks == {"b1": "常數′"}
    assert not window._model_modified and not window.panel.panel.modified


def test_save_as_asks_before_replacing_another_panel(window, path, choose, tmp_path):
    window.open_file(path)
    add_slider(window)
    window.save()
    old = path.with_suffix(".lcpanel").read_bytes()
    other = tmp_path / "b.lcpanel"
    other.write_text("別人的", "utf-8")
    choose.paths += [tmp_path / "b.lcmodel", None]
    assert not window.save_as()
    assert choose.suggested == ["a.lcmodel", "b.lcpanel"]
    assert other.read_text("utf-8") == "別人的"
    # 面板不再對應原本的檔案，之後的存檔不可改寫 a.lcpanel。
    assert window.panel.panel.modified and window._panel_path is None
    choose.paths.append(other)
    assert window.save()
    assert len(load_panel(other).items) == 1
    assert path.with_suffix(".lcpanel").read_bytes() == old


def test_save_as_without_a_panel_warns_about_an_existing_one(window, path, choose, tmp_path):
    window.open_file(path)
    (tmp_path / "b.lcpanel").write_text("別人的", "utf-8")
    choose.paths += [tmp_path / "b.lcmodel", tmp_path / "c.lcmodel"]
    assert window.save_as()
    assert "同名的面板檔「b.lcpanel」" in window.messages.toPlainText()
    assert window.save_as()
    assert not (tmp_path / "c.lcpanel").exists() and not window.panel.panel.modified


def test_save_as_to_the_same_file_keeps_the_panel(window, path, choose):
    window.open_file(path)
    add_slider(window)
    window.save()
    other = path.with_name("別的.lcpanel")
    window._write_panel(other)
    choose.paths.append(path)
    assert window.save_as()
    assert window._panel_path == other and not window.panel.panel.modified
    assert window.open_file(path) and window._panel_path == other  # 不換回同名的面板


def test_save_as_with_an_emptied_panel(window, path, choose, tmp_path):
    window.open_file(path)
    add_slider(window)
    window.save()
    window.panel.panel.remove(*window.panel.panel.items)
    choose.paths.append(tmp_path / "b.lcmodel")
    assert window.save_as()
    assert not window.panel.panel.modified and not (tmp_path / "b.lcpanel").exists()


def test_a_dot_in_the_name_is_not_a_suffix(window, path, choose, tmp_path):
    window.open_file(path)
    choose.paths.append(tmp_path / "馬達.v2")
    assert window.save_as() and window._path == tmp_path / "馬達.v2.lcmodel"
    # 補上副檔名後的檔案已存在：對話框還沒有問過是否取代，因此再問一次。
    taken = tmp_path / "馬達.v3.lcmodel"
    taken.write_text("別人的", "utf-8")
    choose.paths += [tmp_path / "馬達.v3", None]
    choose.suggested.clear()
    assert not window.save_as()
    assert choose.suggested == ["馬達.v2.lcmodel", "馬達.v3.lcmodel"]
    assert taken.read_text("utf-8") == "別人的"


# --- 未儲存的提示 ---


def test_every_way_of_leaving_asks_once(window, path, tmp_path, asked):
    other = save(tmp_path / "b.lcmodel", ramp)
    window.open_file(path)
    edit(window)
    model, text = window._opened.model, text_of(window)
    for leave in (
        lambda: window.open_file(other),
        lambda: window.open_file(path),
        window.new_model,
        window.close,
    ):
        asked.replies.append(Button.Cancel)
        assert not leave()
        assert window._opened.model is model and text_of(window) == text and window.isVisible()
    assert asked.seen == ["模型"] * 4
    add_slider(window)
    asked.replies.append(Button.Cancel)
    assert not window.new_model()
    scene(window).go(-1)
    asked.replies.append(Button.Cancel)
    assert not window.new_model()
    assert asked.seen[4:] == ["模型與操作面板", "操作面板"]


def test_answers_save_or_discard(window, path, tmp_path, asked):
    other = save(tmp_path / "b.lcmodel", ramp)
    before = path.read_bytes()
    window.open_file(path)
    edit(window)
    asked.replies.append(Button.Discard)
    assert window.open_file(other) and path.read_bytes() == before
    assert window.open_file(path)  # 沒有改變，不必詢問
    edit(window)
    add_slider(window)
    asked.replies.append(Button.Save)
    assert window.new_model()
    assert load_model(path, load_library()).model.node("b1").name == "常數′"
    assert path.with_suffix(".lcpanel").exists()
    assert window._path is None and window.panel.panel.items == []
    assert asked.seen == ["模型", "模型與操作面板"]


def test_reopening_after_saving_reads_the_new_content(window, path, asked):
    window.open_file(path)
    add_slider(window)
    edit(window)
    asked.replies.append(Button.Save)
    assert window.open_file(path)
    assert asked.seen == ["模型"]  # 重新開啟時保留面板，因此不詢問也不儲存它
    assert window._opened.model.node("b1").name == "常數′"
    assert len(window.panel.panel.items) == 1 and window.panel.panel.modified
    assert not path.with_suffix(".lcpanel").exists()
    edit(window)
    asked.replies.append(Button.Discard)
    assert window.open_file(path) and window._opened.model.node("b1").name == "常數′"


def test_untitled_saved_over_the_file_being_opened(window, path, asked, choose):
    window.new_model()
    window.diagram.canvas.add_block(GAIN)
    asked.replies.append(Button.Save)
    choose.paths.append(path)
    assert window.open_file(path)
    assert [node.type_id for node in window._opened.model.nodes] == [GAIN]
    assert asked.seen == ["模型"]


def test_cancelling_the_place_cancels_leaving(window, asked, choose, path):
    window.new_model()
    window.diagram.canvas.add_block(GAIN)
    asked.replies.append(Button.Save)
    choose.paths.append(None)
    assert not window.close() and window.isVisible()
    assert asked.seen == ["模型"]


def test_a_damaged_file_is_reported_without_asking(window, path, tmp_path, asked, errors):  # noqa: F811
    window.open_file(path)
    edit(window)
    bad = tmp_path / "壞.lcmodel"
    bad.write_text("{", "utf-8")
    assert not window.open_file(bad)
    assert len(errors) == 1 and asked.seen == [] and starred(window)


def test_the_panel_of_an_untitled_model(window, choose, asked, tmp_path, monkeypatch):
    window.new_model()
    window.diagram.canvas.add_block(CONSTANT)
    window.panel.panel.add("gauge", None, SignalBinding("b1", "y"), 460)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    window.open_panel_action.trigger()
    choose.paths += [None, tmp_path / "b.lcmodel"]
    window.save_panel_action.trigger()
    window.save_action.trigger()
    assert choose.suggested == ["未命名.lcpanel", "未命名.lcmodel"]
    assert (tmp_path / "b.lcpanel").exists() and not window.save_action.isEnabled()
    assert asked.seen == []


# --- 舊版格式 ---


@pytest.fixture
def old(tmp_path):
    source = sorted((ROOT / "data" / "models" / "v1").glob("*.lcmodel"))[0]
    return Path(shutil.copy(source, tmp_path / "舊.lcmodel"))


def test_the_original_of_an_old_format_can_be_kept(window, old, asked):
    before = old.read_bytes()
    assert window.open_file(old)
    assert not starred(window)  # 升級與自動排列不是使用者的改變
    edit(window)
    asked.replies.append(Button.Cancel)
    assert not window.save() and old.read_bytes() == before and starred(window)
    asked.replies.append(Button.Yes)
    assert window.save()
    kept = old.with_name("舊.v1.lcmodel")
    assert kept.read_bytes() == before
    text = window.messages.toPlainText()
    assert "保留為「舊.v1.lcmodel」" in text and "已在記憶體中升級" not in text
    assert load_model(old, load_library()).upgraded_from is None
    edit(window)
    assert window.save()  # 已是目前的格式，不再詢問
    assert asked.seen == [1, 1] and sorted(old.parent.iterdir()) == sorted([kept, old])


def test_the_original_can_be_replaced_or_left_alone(window, old, asked, choose):
    window.open_file(old)
    old.with_name("新.lcmodel").write_text("使用者已同意取代", "utf-8")
    choose.paths.append(old.with_name("新.lcmodel"))
    before = old.read_bytes()
    assert window.save_as() and old.read_bytes() == before  # 存到其他位置，不必詢問
    window.open_file(old)
    edit(window)
    asked.replies.append(Button.No)
    assert window.save()
    assert "版格式" not in window.messages.toPlainText()
    assert {p.name for p in old.parent.glob("*.lcmodel")} == {"舊.lcmodel", "新.lcmodel"}
    assert asked.seen == [1]


def test_when_the_original_cannot_be_kept_nothing_is_saved(
    window,
    old,
    asked,
    errors,
    monkeypatch,  # noqa: F811
):
    before = old.read_bytes()
    window.open_file(old)
    edit(window)

    def broken(*_):
        raise PermissionError(13, "拒絕存取")

    monkeypatch.setattr(main_window, "keep_copy", broken)
    asked.replies.append(Button.Yes)
    assert not window.save()
    assert "拒絕存取" in errors[0] and old.read_bytes() == before and starred(window)
    old.unlink()  # 原檔已不存在時沒有東西可以保留，直接存檔
    assert window.save() and asked.seen == [1]


def test_keep_copy_never_replaces(tmp_path):
    path = tmp_path / "a.lcmodel"
    names = []
    for content in (b"1", b"2", b"3"):
        path.write_bytes(content)
        names.append(keep_copy(path, "v1"))
    assert [p.name for p in names] == ["a.v1.lcmodel", "a.v1-2.lcmodel", "a.v1-3.lcmodel"]
    assert [p.read_bytes() for p in names] == [b"1", b"2", b"3"]
    assert FORMAT_VERSION == 4  # 提高格式版本時，確認對話框的說明仍正確


# --- 對話框與快速鍵 ---


def test_questions_can_be_read_and_cancelled(window, monkeypatch):
    seen = []

    def look(box):
        seen.append((box.text(), [b.text() for b in box.buttons()], box.defaultButton().text()))
        assert box.escapeButton() is box.button(Button.Cancel)
        return int(Button.Cancel.value)

    monkeypatch.setattr(QMessageBox, "exec", look)
    assert window._ask_to_keep(1) == Button.Cancel
    text, buttons, default = seen[0]
    assert "第 1 版格式" in text and default == "保留原檔"
    assert set(buttons) == {"保留原檔", "不保留", "取消存檔"}


def test_shortcuts(window, path, choose, qtbot):
    window.activateWindow()
    qtbot.keyClick(window, Qt.Key.Key_N, Qt.KeyboardModifier.ControlModifier)
    assert window._opened is not None and window._path is None
    window.open_file(path)
    edit(window)
    window.diagram.canvas.setFocus()
    qtbot.keyClick(window.diagram.canvas, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert not starred(window)
    choose.paths.append(None)
    both = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(window, Qt.Key.Key_S, both)
    assert choose.suggested == ["a.lcmodel"]


def test_content_that_cannot_be_written_counts_as_modified(window, path, monkeypatch):
    window.open_file(path)

    def broken(*_):
        raise LabControlError("不能存檔", fix="無")

    monkeypatch.setattr(main_window, "dump_model", broken)
    scene(window).history_changed.emit()
    assert starred(window)
