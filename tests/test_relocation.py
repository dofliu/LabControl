"""收成子系統後，面板的綁定、調整、探針與斷點跟著改用新的路徑，並和模型一起復原。"""

import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from test_diagram_copy import choose
from test_diagram_undo import redo, undo
from test_panel_view import add
from test_probes import RK4, response, scene, show, step, stop, texts
from test_subsystem import CONSTANT, EXAMPLES, cascade
from test_wiring import GAIN, LIBRARY, SCOPE, build, window  # noqa: F401  window 是 fixture

from labcontrol.apps.adjustments import Adjustment
from labcontrol.apps.adjustments import relocated as relocated_adjustment
from labcontrol.apps.binding import ParamBinding, SignalBinding, SignalsBinding, relocated
from labcontrol.apps.layout import Rect
from labcontrol.apps.levels import moves_into, relocate, reversed_moves
from labcontrol.apps.panelfile import SavedItem, load_panel, relocated_names
from labcontrol.core.hierarchy import is_structure
from labcontrol.core.model import PortRef
from labcontrol.core.modelfile import dump_model, load_model, save_model
from labcontrol.engine.breakpoints import Condition, Trigger
from labcontrol.engine.execution import RunState

ABOVE = Trigger.ABOVE


# --- 路徑 ---


def test_paths_move_by_whole_steps_and_can_be_reversed():
    moves = moves_into(("b9",), ["b1", "b2"], "b5")
    assert moves == {"b9/b1": "b9/b5/b1", "b9/b2": "b9/b5/b2"}
    expected = {
        "b9/b1": "b9/b5/b1",
        "b9/b2/b7/b1": "b9/b5/b2/b7/b1",  # 移動的是包含它的子系統
        "b9/b10": "b9/b10",  # 只有開頭的文字相同
        "b9": "b9",
        "b1": "b1",  # 另一層的相同識別碼
        "b9/b3/b1": "b9/b3/b1",
    }
    assert {path: relocate(path, moves) for path in expected} == expected
    assert {relocate(new, reversed_moves(moves)): new for new in expected.values()} == expected
    # 內外兩層都列出時，以較長的為準。
    assert relocate("a/b/c", {"a": "x", "a/b": "y"}) == "y/c"


def test_bindings_keep_everything_but_the_path():
    moves = {"b1": "b5/b1"}
    param = ParamBinding("b1", "gain", "rpm", (2,), 1.0, 0.0)
    assert relocated(param, moves) == ParamBinding("b5/b1", "gain", "rpm", (2,), 1.0, 0.0)
    one, other = SignalBinding("b1", "y", "mm", (1, 2)), SignalBinding("b2", "y")
    group = SignalsBinding((("x", one), ("z", other)))
    moved = SignalBinding("b5/b1", "y", "mm", (1, 2))
    assert relocated(group, moves) == SignalsBinding((("x", moved), ("z", other)))


def test_known_names_follow_only_when_they_were_right():
    model, a, b, c = build(CONSTANT, GAIN, GAIN)
    model.rename(a, "設定")
    model.rename(b, "放大")
    known = {a: "設定", b: "先前的名稱", c: model.node(c).name, "b99": "已刪除"}
    part = model.copy()
    inner = model.copy()
    part.remove(a)
    part.remove(b)
    inner.remove(c)
    system = part.add_subsystem(inner, "前級")
    names = relocated_names(known, part, moves_into((), [a, b], system))
    assert names == {
        f"{system}/{a}": "前級 › 設定",
        f"{system}/{b}": "先前的名稱",  # 原本就不同，之後仍要提醒
        c: known[c],
        "b99": "已刪除",
    }
    back = relocated_names(names, model, {f"{system}/{a}": a, f"{system}/{b}": b})
    assert back == known


def test_adjustment_shows_the_new_name():
    model = cascade()
    path, name, node = next(x for x in model.walk() if x[0] == "b2/b3")
    spec = next(p for p in node.block.spec.params if p.name == "gain")
    item = Adjustment("b3", "舊的", spec, 2.0, 5.0)
    moved = relocated_adjustment(item, model, {"b3": path})
    assert moved == Adjustment(path, name, spec, 2.0, 5.0)
    assert relocated_adjustment(item, model, {"b7": "b8"}) is item


# --- 主視窗 ---


def group(window, *blocks):  # noqa: F811
    choose(window.diagram, *blocks)
    window.diagram.canvas.group()
    (system,) = scene(window.diagram).selection
    return system


def enter(qtbot, item, text):
    """在面板的數值輸入元件填入數值。"""
    item.item.field.selectAll()
    qtbot.keyClicks(item.item.field, text)
    qtbot.keyClick(item.item.field, Qt.Key.Key_Return)


def test_everything_follows_into_the_subsystem_and_back(window, tmp_path, qtbot, monkeypatch):  # noqa: F811
    """調整成 6 的常數收進子系統後仍使用 6；每一步和矩陣的 RK4 步進公式相同。"""
    show(window, tmp_path, cascade())
    view, panel = window.diagram, window.panel
    window.tabs.setCurrentWidget(panel)
    number = add(panel, monkeypatch, "number", "b1", "value")
    gauge = add(panel, monkeypatch, "gauge", "b2/b4", "y")
    enter(qtbot, number, "6")
    assert [a.current for a in panel.adjusted] == [6.0]
    scene(view).probes = {PortRef("b1", "y"), PortRef("b2/b4", "y")}
    limit = 2 * float(response(1)[0]) + 0.01  # 第二步才超過
    scene(view).set_breakpoint(PortRef("b2/b4", "y"), Condition(ABOVE, limit))

    def check(constant, integrator):
        assert [i.binding.block_id for i in (number, gauge)] == [constant, integrator]
        assert number.linked and gauge.linked and number.item.value == 6.0
        assert [(a.block_id, a.current) for a in panel.adjusted] == [(constant, 6.0)]
        assert scene(view).probes == {PortRef(constant, "y"), PortRef(integrator, "y")}
        assert set(scene(view).breakpoints) == {PortRef(integrator, "y")}
        assert not [n for n in window.messages.notices if "面板" in n.text]
        window.run_action.trigger()
        assert window._execution.wait(5)
        window._refresh()
        status = window._execution.status
        assert status.state is RunState.PAUSED and status.hits == (PortRef(integrator, "y"),)
        assert status.time == pytest.approx(0.2)
        assert gauge.item.value == pytest.approx(2 * response(2)[0], rel=1e-12)
        step(window)
        assert gauge.item.value == pytest.approx(2 * response(3)[0], rel=1e-12)
        stop(window)

    check("b1", "b2/b4")
    system = group(window, "b1", "b2")
    check(f"{system}/b1", f"{system}/b2/b4")
    assert "› 設定" in panel.adjusted[0].block_name
    scene(view).open_level((system,))
    assert set(texts(view)) == {("b1", "y")}
    outer = f"{system}/{group(window, 'b2')}"  # 在內層再收一次
    check(f"{system}/b1", f"{outer}/b2/b4")
    undo(view, qtbot)
    check(f"{system}/b1", f"{system}/b2/b4")
    undo(view, qtbot)
    check("b1", "b2/b4")
    redo(view, qtbot)
    redo(view, qtbot)
    check(f"{system}/b1", f"{outer}/b2/b4")


def everything(model):
    """每個可調整的參數與每個輸出各一個元件，標題是模組自己的名稱。"""
    items = []
    for path, _, node in model.walk():
        if is_structure(node.block):
            continue
        title = {"title": node.name}
        place = Rect(0, 0, 200, 200)
        for spec in node.block.spec.params:
            if spec.tunable and spec.kind.name in ("REAL", "INTEGER"):
                items.append(SavedItem("number", title, ParamBinding(path, spec.name), place))
        for port in node.block.output_ports:
            one = SignalBinding(path, port.name)
            items.append(SavedItem("number_display", title, one, place))
            both = SignalsBinding((("x", one), ("y", one)))
            items.append(SavedItem("animation", title, both, place))
    return items


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_random_grouping_and_undoing_both_sides_keeps_every_target(path, window, qtbot):  # noqa: F811
    """面板與模型各自隨機編輯、復原與重做後，每個元件、探針與斷點仍指向原本的模組。"""
    rng = random.Random(path.stem)
    window.open_file(path)
    view, panel = window.diagram, window.panel.panel
    model = window._opened.model
    items = everything(model)
    panel.load(rng.sample(items, min(12, len(items))))
    by_name = {}
    for ref, _, node in model.walk():
        for port in node.block.output_ports:
            by_name[PortRef(ref, port.name)] = (node.name, port.name)
    assert len({name for name, _ in by_name.values()}) == len({r.block_id for r in by_name})
    scene(view).probes = set(by_name)
    for ref in by_name:
        scene(view).breakpoints[ref] = Condition(ABOVE, 1e9)
    grouped = 0
    for _ in range(60):
        now = scene(view)
        action = rng.choice(["group", "group", "level", "undo", "redo", "panel", "back", "again"])
        if action == "group":
            chosen = [i for i in now.blocks if not is_structure(now.model.node(i).block)]
            chosen = rng.sample(chosen, min(len(chosen), rng.randint(1, 4)))
            if chosen and len(now.path) < 4:
                choose(view, *chosen)
                before = dump_model(model)
                view.canvas.group()
                grouped += dump_model(model) != before
        elif action == "level":
            systems = [i for i in now.blocks if now.model.node(i).inner is not None]
            now.open_level((*now.path, rng.choice(systems)) if systems else ())
        elif action in ("undo", "redo"):
            view.canvas._go(-1 if action == "undo" else 1)
        elif action == "panel":
            if panel.items and rng.random() < 0.5:
                panel.remove(rng.choice(panel.items))
            elif panel.items:
                panel.duplicate([rng.choice(panel.items)])
        else:
            (panel.undo if action == "back" else panel.redo)()
        nodes = {p: node for p, _, node in model.walk()}
        for item in panel.items:
            assert item.linked, item.note.full
            for block_id in item.binding.block_ids:
                assert nodes[block_id].name == item.given["title"]
        for refs in (scene(view).probes, scene(view).breakpoints):
            seen = {(nodes[ref.block_id].name, ref.port) for ref in refs}
            assert seen == set(by_name.values())
    assert grouped >= 5
    while view.canvas.can_go(-1):
        view.canvas.undo()
    assert scene(view).probes == set(by_name)
    panel.mark_saved()


def test_undoing_the_panel_after_grouping_restores_a_working_item(
    window, tmp_path, qtbot, monkeypatch  # noqa: F811
):
    """收成子系統之前刪除的元件，之後由面板復原時也要對應新的路徑。"""
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    add(window.panel, monkeypatch, "number", "b1", "value")
    panel = window.panel.panel
    panel.remove(*panel.items)
    system = group(window, "b1")
    panel.undo()
    assert bound(window) == [f"{system}/b1"] and panel.items[0].linked
    panel.redo()
    undo(window.diagram, qtbot)
    panel.undo()
    assert bound(window) == ["b1"] and panel.items[0].linked


# --- 檔案 ---


def bound(window):  # noqa: F811
    return [item.binding.block_id for item in window.panel.panel.items]


def test_panel_needs_saving_after_grouping_but_not_after_undo(
    window, tmp_path, qtbot, monkeypatch  # noqa: F811
):
    path = tmp_path / "a.lcmodel"
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    add(window.panel, monkeypatch, "number", "b1", "value")
    assert window.save()
    system = group(window, "b1", "b2")
    panel = window.panel.panel
    assert panel.modified and panel.can_undo  # 加入元件那一步；收成子系統不另外算一步
    undo(window.diagram, qtbot)
    assert not panel.modified and not window._model_modified
    redo(window.diagram, qtbot)
    assert window.save()
    saved = load_panel(path.with_suffix(".lcpanel"))
    assert dict(saved.blocks) == {f"{system}/b1": "子系統 › 設定"}
    window.new_model()
    window.open_file(path)
    assert bound(window) == [f"{system}/b1"] and panel.items[0].linked
    assert "現在是" not in window.messages.text


def test_discarding_the_grouping_by_reopening_moves_the_panel_back(
    window, tmp_path, qtbot, monkeypatch  # noqa: F811
):
    path = tmp_path / "a.lcmodel"
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    item = add(window.panel, monkeypatch, "number", "b2/b3", "gain")
    first = group(window, "b2")
    assert window.save()  # 這次收成子系統已存檔，重新開啟後仍然存在
    second = group(window, first, "b3")
    group(window, second)
    undo(window.diagram, qtbot)
    redo(window.diagram, qtbot)
    assert bound(window)[0].endswith(f"/{second}/{first}/b2/b3")
    monkeypatch.setattr(window, "_ask_to_save", lambda *_: QMessageBox.StandardButton.Discard)
    assert window.open_file(path)
    assert bound(window) == [f"{first}/b2/b3"] and item.linked
    assert not window.panel.panel.modified
    assert "現在是" not in window.messages.text
    load_model(path, LIBRARY)


def test_saving_while_asked_keeps_the_new_paths(window, tmp_path, monkeypatch):  # noqa: F811
    path = tmp_path / "a.lcmodel"
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    item = add(window.panel, monkeypatch, "number", "b1", "value")
    system = group(window, "b1")
    monkeypatch.setattr(window, "_ask_to_save", lambda *_: QMessageBox.StandardButton.Save)
    assert window.open_file(path)
    assert bound(window) == [f"{system}/b1"] and item.linked


def test_grouping_in_another_file_does_not_matter(window, tmp_path, monkeypatch):  # noqa: F811
    """放棄 a 的子系統並開啟 b 之後，重新開啟 b 時不會套用 a 的路徑。"""
    model = cascade()
    show(window, tmp_path, model)
    system = group(window, "b1")
    save_model(tmp_path / "b.lcmodel", window._opened.model, RK4)
    assert window.open_file(tmp_path / "b.lcmodel")
    window.tabs.setCurrentWidget(window.panel)
    add(window.panel, monkeypatch, "number", f"{system}/b1", "value")
    assert window.open_file(tmp_path / "b.lcmodel")
    assert bound(window) == [f"{system}/b1"]


def test_renamed_block_is_still_reported_after_grouping(
    window, tmp_path, monkeypatch  # noqa: F811
):
    """面板檔記得的名稱和模型不同；收成子系統並存檔後，提醒不可消失。"""
    path = tmp_path / "a.lcmodel"
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    add(window.panel, monkeypatch, "number", "b1", "value")
    assert window.save()
    model = cascade()
    model.rename("b1", "別的設定")
    save_model(path, model, RK4)
    window.new_model()
    window.open_file(path)
    assert "「設定」現在是「別的設定」" in window.messages.text
    group(window, "b1")
    monkeypatch.setattr(window, "_ask_to_save", lambda *_: QMessageBox.StandardButton.Save)
    assert window.open_file(path)
    assert "「設定」現在是「子系統 › 別的設定」" in window.messages.text


# --- 暫時不能執行的模型 ---


def test_adjustment_waits_while_the_model_cannot_run(
    window, tmp_path, qtbot, monkeypatch  # noqa: F811
):
    """模型有錯誤時收成子系統，修正後調整仍套用在同一個模組。"""
    show(window, tmp_path, cascade())
    window.tabs.setCurrentWidget(window.panel)
    item = add(window.panel, monkeypatch, "number", "b1", "value")
    enter(qtbot, item, "7")
    view = window.diagram
    scene(view).add_block(SCOPE, scene(view).blocks["b4"].sceneBoundingRect().center())
    (extra,) = scene(view).selection
    assert not window._runnable
    system = group(window, "b1", "b2")
    assert not window._runnable
    choose(view, extra)
    scene(view).delete_selection()
    assert window._runnable
    assert window._execution.params(f"{system}/b1")["value"] == 7.0 == item.item.value
    # 在新的位置修改同一個參數後，以模型的值為準，訊息使用新的名稱。
    scene(view).open_level((system,))
    scene(view).configure("b1", "設定", {"value": 1.0})
    assert "「子系統 › 設定」的參數已在模型中改變" in window.messages.text
    np.testing.assert_equal(item.item.value, 1.0)


def test_failed_grouping_moves_nothing(window, tmp_path, monkeypatch):  # noqa: F811
    show(window, tmp_path, cascade(), RK4)
    window.tabs.setCurrentWidget(window.panel)
    add(window.panel, monkeypatch, "number", "b1", "value")
    failures = []
    window.diagram.failed.disconnect()
    window.diagram.failed.connect(lambda title, error: failures.append(title))
    monkeypatch.setattr("labcontrol.apps.levels.MAX_DEPTH", 0, raising=False)
    monkeypatch.setattr("labcontrol.core.model.MAX_DEPTH", 0)
    scene(window.diagram).probes = {PortRef("b1", "y")}
    choose(window.diagram, "b1", "b2")
    window.diagram.canvas.group()
    assert failures == ["無法建立子系統"]
    assert bound(window) == ["b1"] and scene(window.diagram).probes == {PortRef("b1", "y")}
    assert window._moves == []
