"""主視窗的自動復原：寫入與刪除的時機、程式被強制結束後取回，以及檔案被其他程式改過時的提醒。"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QMessageBox
from test_main_window import (  # noqa: F401
    PYTHON,
    cell,
    custom,
    errors,
    ramp,
    save,
    unlimited,
    wait_for,
)
from test_model_files import add_slider, asked, choose, edit, scene, starred, text_of  # noqa: F401
from test_recovery import MOTOR, REGISTRY, abandon, snapshot_of

from labcontrol.apps.binding import ParamBinding, SignalBinding
from labcontrol.apps.layout import Rect
from labcontrol.apps.panelfile import PanelFile, SavedItem, load_panel
from labcontrol.apps.recovery import SUFFIX, RecoveryStore
from labcontrol.core.model import Model
from labcontrol.core.modelfile import ModelFile, SimulationSettings
from labcontrol.engine.execution import RunState
from labcontrol.gui import app
from labcontrol.gui.main_window import _RECOVERY_MS, MainWindow

ROOT = Path(__file__).parent
Button = QMessageBox.StandardButton


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "recovery"


@pytest.fixture
def start(qtbot, folder):
    def start():
        window = MainWindow(folder)
        qtbot.addWidget(window)
        window.resize(1500, 900)
        window.show()
        return window

    return start


@pytest.fixture
def window(start):
    return start()


@pytest.fixture
def path(tmp_path):
    return save(tmp_path / "a.lcmodel", ramp)


@pytest.fixture
def offered(monkeypatch):
    """依序回答是否取回，並記下看到的內容。"""
    offered = SimpleNamespace(replies=[], seen=[])

    def reply(_, leftover, snapshot, problem):
        offered.seen.append((leftover.path, snapshot, problem))
        return offered.replies.pop(0)

    monkeypatch.setattr(MainWindow, "_ask_to_recover", reply)
    yield offered
    assert offered.replies == []


@pytest.fixture
def replace(monkeypatch):
    """依序回答是否取代被其他程式改過的檔案。"""
    replace = SimpleNamespace(replies=[], seen=[])

    def reply(_, name):
        replace.seen.append(name)
        return replace.replies.pop(0)

    monkeypatch.setattr(MainWindow, "_ask_to_replace", reply)
    yield replace
    assert replace.replies == []


def files(folder):
    return sorted(folder.glob(f"*{SUFFIX}"))


def crash(window):
    assert window._write_recovery()
    path = abandon(window._store)
    window._store = None
    return path


def test_changes_are_written_after_a_while(window, path, folder, qtbot):
    assert window._recovery_timer.interval() == _RECOVERY_MS <= 10_000
    window._recovery_timer.setInterval(50)
    window.open_file(path)
    assert not window._recovery_timer.isActive()
    edit(window)
    assert files(folder) == []
    qtbot.waitUntil(lambda: len(files(folder)) == 1)
    first = files(folder)[0].read_bytes()
    edit(window)
    qtbot.waitUntil(lambda: files(folder)[0].read_bytes() != first)
    assert not window._recovery_timer.isActive()  # 沒有新的改變時不重複寫入
    second = files(folder)[0].read_bytes()
    add_slider(window)
    qtbot.waitUntil(lambda: files(folder)[0].read_bytes() != second)


def test_continuous_editing_does_not_postpone_writing(window, path):
    window.open_file(path)
    edit(window)
    timer = window._recovery_timer.timerId()  # 重新計時會得到新的編號
    for _ in range(3):
        edit(window)
    add_slider(window)
    assert window._recovery_timer.isActive() and window._recovery_timer.timerId() == timer


@pytest.mark.parametrize("how", ["save", "undo", "discard", "close"])
def test_nothing_is_left_when_the_content_is_settled(window, path, folder, how, asked):  # noqa: F811
    window.open_file(path)
    edit(window)
    assert window._write_recovery() and len(files(folder)) == 1
    {
        "save": window.save,
        "undo": lambda: scene(window).go(-1),
        "discard": window.new_model,
        "close": window.close,
    }[how]()
    assert list(folder.iterdir()) == [] and not window._recovery_timer.isActive()


def test_cancelling_the_close_keeps_the_file(window, path, folder, asked):  # noqa: F811
    window.open_file(path)
    edit(window)
    window._write_recovery()
    asked.replies.append(Button.Cancel)
    assert not window.close() and len(files(folder)) == 1


def test_recovering_an_untitled_model_and_its_panel(
    window,
    start,
    folder,
    offered,
    choose,  # noqa: F811
    tmp_path,
    qtbot,
):
    window.new_model()
    model = Model(REGISTRY)
    ramp(model)
    window._use(None, ModelFile(model, SimulationSettings()))
    edit(window)
    window.panel.panel.add("gauge", None, SignalBinding("b2", "y"), 460)
    text, panel = text_of(window), window.panel.panel.contents
    left = crash(window)

    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    assert text_of(other) == text and other.panel.panel.contents == panel
    assert starred(other) and other.panel.panel.modified and other._path is None
    assert "已取回" in other.messages.toPlainText()
    assert not left.exists() and len(files(folder)) == 1  # 換成這個視窗自己的復原檔
    unlimited(other)
    other.run_action.trigger()
    wait_for(qtbot, other, RunState.FINISHED)
    # 解析解：常數 2 積分 10 秒。
    assert float(cell(other, "積分")) == pytest.approx(20, rel=1e-9)
    choose.paths.append(tmp_path / "b.lcmodel")
    assert other.save()
    assert (tmp_path / "b.lcmodel").read_text("utf-8") == text
    assert load_panel(tmp_path / "b.lcpanel").items == panel
    assert "已取回" not in other.messages.toPlainText() and files(folder) == []


def test_recovering_changes_to_a_file(window, start, path, offered):
    window.open_file(path)
    add_slider(window)
    window.save()
    edit(window)
    text, before = text_of(window), path.read_bytes()
    crash(window)
    other = start()
    offered.replies.append(Button.Yes)
    other.start(str(path))  # 取回的就是指定的檔案，不必再開啟
    assert other._path == path and text_of(other) == text and starred(other)
    assert path.read_bytes() == before
    assert not other.panel.panel.modified and other._panel_path == path.with_suffix(".lcpanel")
    assert other.save() and path.read_text("utf-8") == text  # 檔案沒有被別人改過，不詢問


def test_a_panel_only_change_leaves_the_model_clean(window, start, path, offered):
    window.open_file(path)
    add_slider(window)
    crash(window)
    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    assert not starred(other) and other.panel.panel.modified
    before = path.stat().st_mtime_ns
    assert other.save() and path.stat().st_mtime_ns == before


def test_a_file_changed_after_the_crash_is_noticed(window, start, path, offered, replace):
    window.open_file(path)
    add_slider(window)
    crash(window)
    path.write_text(path.read_text("utf-8") + "\n", "utf-8")
    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    assert starred(other)  # 模型本身沒有改過，但磁碟上已是不同的內容
    replace.replies.append(False)
    assert not other.save() and path.read_text("utf-8").endswith("\n\n")
    assert replace.seen == ["a.lcmodel"]


def test_the_old_format_is_still_asked_about(window, start, tmp_path, offered, asked):  # noqa: F811
    source = sorted((ROOT / "data" / "models" / "v1").glob("*.lcmodel"))[0]
    old = Path(shutil.copy(source, tmp_path / "舊.lcmodel"))
    window.open_file(old)
    edit(window)
    crash(window)
    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    asked.replies.append(Button.Yes)
    assert other.save() and asked.seen == [1]
    assert old.with_name("舊.v1.lcmodel").read_bytes() == source.read_bytes()


def test_custom_code_must_be_approved_again(window, start, tmp_path, offered):
    path = save(tmp_path / "c.lcmodel", custom("def output(t, u1):\n    return u1"))
    window.open_file(path)
    window._opened.model.approve_code(dict(window._opened.model.pending_code))
    edit(window)
    crash(window)
    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    assert other._opened.model.pending_code and other._execution is None


def test_later_delete_and_several(start, path, folder, offered):
    left = []
    for n in range(3):
        window = start()
        window.open_file(path)
        for _ in range(n + 1):
            edit(window)
        left.append(crash(window))
        os.utime(left[-1], (1000 + n, 1000 + n))
    window = start()
    offered.replies.append(Button.Cancel)
    window.start()
    assert files(folder) == sorted(left) and window._opened is None
    offered.replies += [Button.Discard, Button.Yes]
    window.recover_action.trigger()
    assert [x[0] for x in offered.seen] == [left[2], left[2], left[1]]
    assert window._opened.model.node("b1").name == "常數′′"
    assert left[0].exists() and not left[1].exists() and not left[2].exists()
    # 目前的內容還沒存檔：先詢問，取消時什麼都不變。
    offered.replies.append(Button.Yes)
    window._ask_to_save = lambda what: Button.Cancel
    window.recover_action.trigger()
    assert left[0].exists() and window._opened.model.node("b1").name == "常數′′"
    offered.replies.append(Button.Discard)
    window.recover_action.trigger()
    window.recover_action.trigger()
    assert window.statusBar().currentMessage() == "沒有可以取回的內容"


def test_an_unreadable_file_is_kept_unless_deleted(start, folder, offered):
    folder.mkdir()
    bad = folder / f"x{SUFFIX}"
    bad.write_text("{", "utf-8")
    window = start()
    offered.replies.append(Button.Cancel)
    window.start()
    path, snapshot, problem = offered.seen[0]
    assert path == bad and snapshot is None and "JSON" in problem and bad.exists()


def test_a_panel_that_cannot_be_created_changes_nothing(window, path, folder, offered, errors):  # noqa: F811
    item = SavedItem("沒有這種元件", {}, ParamBinding("b1", "value"), Rect(0, 0, 10, 10))
    store = RecoveryStore(folder)
    store.write(snapshot_of(MOTOR, panel=PanelFile((item,), {})))
    left = abandon(store)
    window.open_file(path)
    add_slider(window)
    window.save()
    text = text_of(window)
    offered.replies.append(Button.Yes)
    window.recover_action.trigger()
    assert len(errors) == 1 and left.exists()
    assert text_of(window) == text and window._path == path
    (slider,) = window.panel.panel.items
    slider.item.changed.emit(4.0)  # 原有的面板仍連到原有的模型
    assert len(window.panel.adjusted) == 1


def test_a_failed_write_is_told_without_interrupting(window, path, monkeypatch, start, offered):
    window.open_file(path)
    edit(window)
    left = crash(window)
    other = start()

    def broken(*_):
        raise OSError(28, "磁碟已滿")

    offered.replies.append(Button.Yes)
    with monkeypatch.context() as patch:
        patch.setattr("labcontrol.core.files.os.replace", broken)
        other.start()
    text = other.messages.toPlainText()
    assert "沒有寫入自動復原檔" in text and "磁碟已滿" in text and "已取回" in text
    assert left.exists()  # 自己的復原檔沒有寫好之前，不可刪除唯一的一份
    assert other._write_recovery()
    assert "沒有寫入自動復原檔" not in other.messages.toPlainText()


def test_names_of_deleted_blocks_are_kept(window, start, path, offered):
    window.open_file(path)
    add_slider(window)
    window.save()
    scene(window).blocks["b1"].setSelected(True)
    scene(window).delete_selection()
    names = window._bound_names()
    assert names == {"b1": "常數"}
    crash(window)
    other = start()
    offered.replies.append(Button.Yes)
    other.start()
    assert other._bound_names() == names


def test_not_available_while_running(window, path, qtbot, start, offered):
    other = start()
    other.new_model()
    other.diagram.canvas.add_block(PYTHON)
    crash(other)  # 有可以取回的內容，但執行中不詢問
    window.open_file(path)
    assert window.recover_action.isEnabled()
    window.step_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    assert not window.recover_action.isEnabled() and not window.offer_recovery()
    scene(window).blocks["b1"].setSelected(True)
    scene(window).nudge(0, 10)
    assert window._write_recovery()  # 執行中仍會保存


def test_without_a_folder_nothing_is_written(qtbot, path):
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_file(path)
    edit(window)
    assert not window._recovery_timer.isActive() and not window._write_recovery()
    assert not window.recover_action.isEnabled() and not window.offer_recovery()


CHILD = """
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from labcontrol.gui.main_window import MainWindow
app = QApplication([])
window = MainWindow(Path(sys.argv[1]))
window._recovery_timer.setInterval(50)
window.open_file(sys.argv[2])
diagram = window.diagram.canvas.diagram
block = window._opened.model.nodes[0]
diagram.configure(block.id, "強制結束前", block.params)
window._recovery_timer.timeout.connect(lambda: print("已寫入", flush=True))
app.exec()
"""


def test_a_killed_program_can_be_recovered(start, path, folder, offered):
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    command = [sys.executable, "-c", CHILD, str(folder), str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, env=environment) as child:
        try:
            assert child.stdout.readline().decode().strip() == "已寫入"
            window = start()
            window.start()
            assert offered.seen == []  # 另一個程式還在執行，不可取走它的內容
        finally:
            child.kill()
    offered.replies.append(Button.Yes)
    window.start()
    assert window._opened.model.nodes[0].name == "強制結束前" and starred(window)


def test_the_real_program_uses_a_local_folder(monkeypatch, tmp_path):
    seen = []

    class Fake:
        def __init__(self, folder):
            seen.append(folder)

        def show(self):
            pass

        def start(self, model):
            seen.append(model)

    monkeypatch.setattr(app, "MainWindow", Fake)
    monkeypatch.setattr(app.QApplication, "exec", lambda *_: 0)
    assert app.run("a.lcmodel") == 0
    assert seen[0].is_absolute() and seen[0].name == "recovery" and "LabControl" in seen[0].parts
    assert seen[1] == "a.lcmodel"


def test_the_question_names_the_file_and_the_time(window, path, folder, monkeypatch):
    window.open_file(path)
    edit(window)
    left = crash(window)
    os.utime(left, (1_700_000_000, 1_700_000_000))
    seen = []

    def look(box):
        seen.append((box.text(), {b.text() for b in box.buttons()}, box.defaultButton().text()))
        assert box.escapeButton() is box.button(Button.Cancel)
        return int(Button.Cancel.value)

    monkeypatch.setattr(QMessageBox, "exec", look)
    other = MainWindow(folder)
    assert other.offer_recovery()
    left.write_text("{", "utf-8")
    assert other.offer_recovery()
    other._ask_to_replace("a<b>.lcmodel")
    (text, buttons, default), (bad, few, safe), (changed, _, stay) = seen
    assert str(path) in text and "2023-11-1" in text and "未儲存的改變：模型\n" in text
    assert buttons == {"取回", "刪除", "稍後再決定"} and default == "取回"
    assert "無法讀取" in bad and str(left) in bad
    assert few == {"刪除", "稍後再決定"} and safe == "稍後再決定"
    assert "a<b>.lcmodel" in changed and stay == "取消"


# --- 檔案被其他程式改過 ---


def test_a_file_changed_elsewhere_is_not_replaced_silently(window, path, replace):
    window.open_file(path)
    edit(window)
    path.write_text("別人的", "utf-8")
    replace.replies += [False, True]
    assert not window.save() and path.read_text("utf-8") == "別人的" and starred(window)
    assert window.save() and path.read_text("utf-8") == text_of(window)
    edit(window)
    assert window.save()  # 自己存的內容不算被改過
    edit(window)
    path.unlink()
    assert window.save() and path.exists()
    assert replace.seen == ["a.lcmodel"] * 2


def test_reopening_after_saving_is_not_a_foreign_change(window, path, replace, asked):  # noqa: F811
    window.open_file(path)
    edit(window)
    asked.replies.append(Button.Save)
    assert window.open_file(path)
    edit(window)
    assert window.save() and replace.seen == []


def test_a_panel_changed_elsewhere_is_not_replaced_silently(window, path, replace):
    window.open_file(path)
    add_slider(window)
    window.save()
    add_slider(window)
    assert window.save()
    window.open_file(save(path.with_name("b.lcmodel"), ramp))
    window.open_file(path)
    panel = path.with_suffix(".lcpanel")
    add_slider(window)
    panel.write_text("別人的", "utf-8")
    replace.replies += [False, True]
    assert not window.save() and panel.read_text("utf-8") == "別人的"
    assert window.save_panel() and len(load_panel(panel).items) == 3
    assert replace.seen == ["a.lcpanel"] * 2


def test_save_as_to_another_place_does_not_ask(window, path, replace, choose, tmp_path):  # noqa: F811
    window.open_file(path)
    edit(window)
    path.write_text("別人的", "utf-8")
    choose.paths.append(tmp_path / "b.lcmodel")
    assert window.save_as() and path.read_text("utf-8") == "別人的" and replace.seen == []
