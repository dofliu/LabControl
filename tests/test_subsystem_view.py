"""在方塊圖建立、進入與修改子系統：以滑鼠和鍵盤操作，和解析解及另外計算的結果比對。"""

import json
import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QApplication
from test_diagram_copy import choose, key
from test_diagram_undo import drag, enabled, redo, undo
from test_levels import nested
from test_panel_view import add
from test_subsystem import CONSTANT, IN, OUT, cascade
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    CLOCK,
    CTRL,
    EXAMPLES,
    GAIN,
    INTEGRATOR,
    LIBRARY,
    PLAIN,
    SCOPE,
    SUM,
    assert_in_step,
    build,
    middle,
    port,
    send,
    view,
    window,
    wire,
)

from labcontrol.core.hierarchy import MAX_DEPTH
from labcontrol.core.block import Block
from labcontrol.core.model import Model
from labcontrol.core.modelfile import (
    SimulationSettings,
    dump_model,
    load_model,
    parse_model,
    save_model,
)
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, PortSpec
from labcontrol.engine.execution import RunState
from labcontrol.gui.block_dialog import BlockDialog

SYSTEM = "labcontrol.subsystem.system"
ALT = Qt.KeyboardModifier.AltModifier


@pytest.fixture(autouse=True)
def empty_clipboard(qapp):
    QApplication.clipboard().clear()
    yield
    QApplication.clipboard().clear()


def double_click(view, block_id):
    at = middle(view, block_id)
    for kind in (
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonRelease,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.MouseButtonRelease,
    ):
        released = kind is QEvent.Type.MouseButtonRelease
        buttons = Qt.MouseButton.NoButton if released else Qt.MouseButton.LeftButton
        send(view, kind, at, buttons=buttons)


def put(view, type_id):
    """由模組面板加入，回傳識別碼。"""
    view.palette_view.chosen.emit(type_id)
    (block_id,) = view.canvas.diagram.selection
    view.canvas.fit()
    return block_id


def join(view, source, target, name, start="y"):
    view.canvas.fit()
    wire(view, port(view, source, start, output=True), port(view, target, name))


def edit(monkeypatch, name, **values):
    """下一個開啟的屬性對話框填入這些內容並套用。"""

    def fill(dialog):
        dialog.name_edit.setText(name)
        for field, text in values.items():
            dialog.form.fields[field].setText(text)
        dialog.accept()
        return 1

    monkeypatch.setattr(BlockDialog, "exec", fill)


def test_build_a_subsystem_from_a_blank_diagram(window, qtbot, monkeypatch, tmp_path):
    """由空白開始建立一階系統 y' = 4·(3 − y)，和解析解比對，存檔再開啟後相同。"""
    window.new_action.trigger()
    view, diagram = window.diagram, window.diagram.canvas.diagram
    source, system, scope = put(view, CONSTANT), put(view, SYSTEM), put(view, SCOPE)
    choose(view, source)
    edit(monkeypatch, "設定", value="3")
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    choose(view, system)
    edit(monkeypatch, "受控體")
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)  # Enter 是修改，雙擊是進入
    assert diagram.path == () and diagram.root.node(system).name == "受控體"

    double_click(view, system)
    assert diagram.path == (system,) and diagram.model.nodes == ()
    assert view.level_label.text() == "位置：最上層 › 受控體"
    u, y = put(view, IN), put(view, OUT)
    error, gain, state = put(view, SUM), put(view, GAIN), put(view, INTEGRATOR)
    choose(view, error)
    edit(monkeypatch, "誤差", signs="+-")
    view.modify_button.click()
    choose(view, gain)
    edit(monkeypatch, "增益", gain="4")
    view.modify_button.click()
    join(view, u, error, "u1")
    join(view, state, error, "u2")
    join(view, error, gain, "u")
    join(view, gain, state, "u")
    join(view, state, y, "u")
    assert_in_step(view, diagram.model)
    assert len(diagram.model.connections) == 5

    qtbot.keyClick(view.canvas, Qt.Key.Key_Up, ALT)
    assert diagram.path == () and diagram.selection == [system]
    join(view, source, system, u)
    join(view, system, scope, "u1", start=y)
    assert window.messages.text == "檢查完成，沒有發現問題"

    diagram.configure_simulation(SimulationSettings("rk4", "0.002", "1"))
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    window.run_action.trigger()
    qtbot.waitUntil(lambda: not window._active, timeout=20000)
    (record,) = window._execution.simulation.result.records
    exact = 3 * (1 - np.exp(-4 * record.time))
    assert record.time[-1] == 1 and np.abs(record.series[0].values - exact).max() < 1e-9

    path = tmp_path / "a.lcmodel"
    assert window._write_model(path)
    text = path.read_text("utf-8")
    assert window.open_file(path) and not window._model_modified
    assert dump_model(window._opened.model, window._opened.settings) == text


def test_group_enter_edit_and_undo_across_levels(view, qtbot):
    model = load_model(EXAMPLES / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)
    diagram, original = view.canvas.diagram, dump_model(model)
    assert not view.group_button.isEnabled() and not view.enter_button.isEnabled()
    choose(view, "b4", "b5", "b7")
    assert view.group_button.isEnabled() and not view.enter_button.isEnabled()
    key(view, qtbot, "G")
    (system,) = diagram.selection
    assert "把 3 個模組收成子系統" in view.undo_button.toolTip()
    assert_in_step(view, model)
    grouped = dump_model(model)
    assert view.enter_button.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return, CTRL)
    assert diagram.path == (system,) and diagram.model is not model
    assert_in_step(view, diagram.model)

    choose(view, "b4")
    qtbot.keyClick(view.canvas, Qt.Key.Key_Delete)
    assert "b4" not in [n.id for n in model.node(system).inner.nodes]  # 已經放回整個模型
    deleted = dump_model(model)
    view.leave_button.click()
    assert diagram.path == () and dump_model(model) == deleted
    assert not view.leave_button.isEnabled()

    undo(view, qtbot)  # 在最上層復原內層的編輯，先回到那一層
    assert diagram.path == (system,) and diagram.selection == ["b4"]
    assert dump_model(model) == grouped
    assert_in_step(view, diagram.model)
    undo(view, qtbot)
    assert diagram.path == () and dump_model(model) == original
    assert diagram.selection == ["b4", "b5", "b7"]
    assert view.level_label.text() == "位置：最上層"
    redo(view, qtbot)
    assert diagram.selection == [system] and dump_model(model) == grouped
    redo(view, qtbot)
    assert diagram.path == (system,) and dump_model(model) == deleted
    assert_in_step(view, diagram.model)


def test_random_editing_in_all_levels_undoes_to_the_original_and_redoes(view, qtbot):
    model = load_model(EXAMPLES / "dc_motor_speed.lcmodel", LIBRARY).model
    view.set_model(model)
    canvas, diagram, rng = view.canvas, view.canvas.diagram, random.Random(3)
    texts, levels = [dump_model(model)], set()
    kinds = dict.fromkeys(["add", "wire", "drag", "delete", "paste", "group", "rename"], 0)
    while len(texts) <= 50:
        kind = rng.choice([*kinds, "enter", "leave"])
        canvas.fit()
        blocks = list(diagram.blocks)
        choose(view, *rng.sample(blocks, min(len(blocks), rng.randint(1, 3))))
        if kind == "add":
            canvas.add_block(rng.choice([CLOCK, GAIN, SYSTEM] + [IN, OUT] * bool(diagram.path)))
        elif kind == "wire" and diagram.ports(output=True) and diagram.ports(output=False):
            start = rng.choice(diagram.ports(output=True))
            end = rng.choice(diagram.ports(output=False))
            wire(view, port(view, *start, output=True), port(view, *end))
        elif kind == "drag" and blocks:
            at = middle(view, rng.choice(blocks))
            drag(view, at, at + QPointF(rng.randint(-90, 90), rng.randint(-90, 90)).toPoint())
        elif kind == "delete" and rng.random() < 0.8:
            qtbot.keyClick(canvas, Qt.Key.Key_Delete)
        elif kind == "paste" and blocks:
            canvas.copy()
            canvas.paste()
        elif kind == "group":
            types = {diagram.model.node(i).type_id for i in diagram.selection}
            if blocks and not types & {IN, OUT}:
                canvas.group()
        elif kind == "rename" and blocks:
            chosen = rng.choice(blocks)
            diagram.configure(chosen, f"名稱 {len(texts)}", diagram.model.node(chosen).params)
        elif kind == "enter":
            found = [n.id for n in diagram.model.nodes if n.inner is not None]
            if found:
                choose(view, rng.choice(found))
                canvas.enter()
        elif kind == "leave":
            canvas.leave()
        assert_in_step(view, diagram.model)
        if (text := dump_model(model)) != texts[-1]:
            texts.append(text)
            levels.add(diagram.path)
            if kind in kinds:
                kinds[kind] += 1
    assert min(kinds.values()) >= 3 and len(levels) >= 4
    for step, wanted in ((undo, texts[-2::-1]), (redo, texts[1:])):
        for text in wanted:
            step(view, qtbot)
            assert dump_model(model) == text
            assert_in_step(view, diagram.model)
            for block_id, item in diagram.blocks.items():
                assert item.pos() == QPointF(*diagram.model.position(block_id))
        assert enabled(view) == ((False, True) if step is undo else (True, False))


def test_undo_selects_only_what_changed_inside(view, qtbot):
    view.set_model(model := cascade())
    diagram = view.canvas.diagram
    diagram.open_level(("b2",))
    choose(view, "b3")
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    diagram.configure("b4", "狀態", {})
    before = model.node("b2").inner.position("b3")
    undo(view, qtbot)
    assert diagram.selection == ["b4"]
    undo(view, qtbot)
    assert diagram.selection == ["b3"]
    assert model.node("b2").inner.position("b3").x == before.x - 10


def test_ports_of_the_root_level_are_refused(view, qtbot):
    view.set_model(model := Model(LIBRARY))
    failures = []
    view.failed.connect(lambda title, error: failures.append((title, str(error))))
    view.canvas.add_block(IN)
    qtbot.waitUntil(lambda: bool(failures))
    assert "只能放在子系統內" in failures[0][1] and model.nodes == ()
    assert enabled(view) == (False, False)


def test_depth_limit_keeps_the_model_and_the_screen(view, qtbot):
    view.set_model(model := nested(MAX_DEPTH))
    failures = []
    view.failed.connect(lambda title, error: failures.append(title))
    diagram, text = view.canvas.diagram, dump_model(model)
    choose(view, "b1")
    view.canvas.copy()
    diagram.open_level(("b1",) * MAX_DEPTH)
    choose(view, "b1")
    view.canvas.group()
    assert failures == ["無法建立子系統"]
    view.canvas.paste()
    assert failures[1:] == ["無法貼上"]
    view.canvas.add_block(SYSTEM)
    qtbot.waitUntil(lambda: len(failures) == 3)
    assert dump_model(model) == text and enabled(view) == (False, False)
    assert diagram.path == ("b1",) * MAX_DEPTH
    assert_in_step(view, diagram.model)


def test_missing_selection_and_menu(view, qtbot):
    view.set_model(cascade())
    canvas = view.canvas
    canvas.group()
    assert "先選取" in canvas.notice.text()

    def entries():
        return {a.text().split("\t")[0]: a for a in canvas.context_menu().actions()}

    assert not any(entries()[n].isEnabled() for n in ("進入子系統", "返回上一層", "建立子系統"))
    choose(view, "b2")
    entries()["進入子系統"].trigger()
    assert canvas.diagram.path == ("b2",)
    choose(view, "b2", "b3")
    assert not entries()["進入子系統"].isEnabled()
    entries()["建立子系統"].trigger()
    assert canvas.can_enter()
    entries()["返回上一層"].trigger()
    assert canvas.diagram.path == () and canvas.diagram.selection == ["b2"]
    canvas.leave()
    assert canvas.diagram.path == ()
    choose(view, "b1")
    canvas.enter()  # 不是子系統
    assert canvas.diagram.path == ()


def test_while_running_levels_can_be_viewed_and_blocks_moved(window, tmp_path, qtbot):
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), SimulationSettings("rk4", "0.01", "1000"))
    window.open_file(path)
    choose(window.diagram, "b1")
    assert window.diagram.group_button.isEnabled()
    window.run_action.trigger()
    execution, view = window._execution, window.diagram
    assert not view.group_button.isEnabled()
    canvas = view.canvas
    double_click(view, "b2")
    assert canvas.diagram.path == ("b2",)
    choose(view, "b3")
    text = dump_model(window._opened.model)
    qtbot.keyClick(canvas, Qt.Key.Key_Down)
    assert dump_model(window._opened.model) != text and window._model_modified
    assert view.undo_button.isEnabled()
    canvas.leave()
    undo(view, qtbot)  # 只移動位置，執行中也可以復原
    assert canvas.diagram.path == ("b2",) and dump_model(window._opened.model) == text
    assert not view.group_button.isEnabled()
    choose(view, "b3")
    canvas.group()
    assert "須先停止" in canvas.notice.text() and dump_model(window._opened.model) == text
    assert window._execution is execution and window._active
    window.stop_action.trigger()
    qtbot.waitUntil(lambda: execution.status.state is RunState.STOPPED, timeout=10000)


def test_panel_adjustment_of_an_inner_block(window, tmp_path, qtbot, monkeypatch):
    """面板調整內層的參數；屬性會提示目前的值，在內層修改後以模型的值為準。"""
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), SimulationSettings("rk4", "0.01", "4"))
    window.open_file(path)
    window.tabs.setCurrentWidget(window.panel)
    number = add(window.panel, monkeypatch, "number", "b2/b3", "gain").item
    number.field.selectAll()
    qtbot.keyClicks(number.field, "5")
    qtbot.keyClick(number.field, Qt.Key.Key_Return)
    window.diagram.canvas.diagram.open_level(("b2",))
    choose(window.diagram, "b3")
    seen = []

    def look(dialog):
        seen.append(dialog.form.hints["gain"].text())
        dialog.form.fields["gain"].setText("8")
        dialog.accept()
        return 1

    monkeypatch.setattr(BlockDialog, "exec", look)
    window.diagram.canvas.request_edit()
    assert "目前調整為 5" in seen[0]
    assert window._execution.params("b2/b3")["gain"] == 8.0
    assert window._execution.params("b3/b3")["gain"] == 2.0
    assert "不再使用操作面板" in window.messages.text


def test_panel_items_keep_their_block_when_grouped(window, tmp_path, qtbot, monkeypatch):
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), SimulationSettings("rk4", "0.01", "4"))
    window.open_file(path)
    window.tabs.setCurrentWidget(window.panel)
    item = add(window.panel, monkeypatch, "number", "b1", "value")
    choose(window.diagram, "b1", "b2")
    window.diagram.canvas.group()
    (system,) = window.diagram.canvas.diagram.selection
    assert window._runnable and item.linked and item.binding.block_id == f"{system}/b1"
    undo(window.diagram, qtbot)
    assert item.note.full == "" and item.item.value == 3.0


def test_simulation_settings_check_the_whole_model_from_inside(window, tmp_path, monkeypatch):
    from labcontrol.gui import diagram_view

    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), SimulationSettings("rk4", "0.01", "4"))
    window.open_file(path)
    window.diagram.canvas.diagram.open_level(("b2",))
    seen = []

    class Dialog:
        def __init__(self, settings, plan, apply, parent):
            seen.append(plan)

        exec = deleteLater = lambda self: None

    monkeypatch.setattr(diagram_view, "SimulationDialog", Dialog)
    window.settings_action.trigger()
    assert {s.block_id for s in seen[0].steps} >= {"b1", "b2/b3", "b3/b3"}


def test_entering_and_leaving_shows_all_blocks(view):
    view.set_model(cascade())
    canvas = view.canvas
    area = canvas.viewport().rect()
    for path in (("b2",), ()):
        canvas.zoom_by(4)
        canvas._scroll(5000, 5000)
        assert not area.contains(middle(view, next(iter(canvas.diagram.blocks))))
        canvas.diagram.open_level(path)
        assert all(area.contains(middle(view, i)) for i in canvas.diagram.blocks)


def test_long_port_names_leave_no_squeezed_title(view):
    """埠的名稱占滿寬度時，中央不畫類型，只有底色；放得下時仍畫出來。"""
    for crowded in (True, False):
        inner = Model(LIBRARY)
        for i in range(3 if crowded else 1):
            inner.add(IN, f"很長的輸入名稱 {i}")
            inner.add(OUT, f"很長的輸出名稱 {i}")
        model = Model(LIBRARY)
        system = model.add_subsystem(inner)
        view.set_model(model)
        image = view.canvas.viewport().grab().toImage()
        ratio, center = image.devicePixelRatio(), middle(view, system)
        colors = {
            image.pixelColor(
                round((center.x() + x) * ratio), round((center.y() + y) * ratio)
            ).name()
            for x in range(-1, 2)
            for y in range(-25, 26)
        }
        assert view.canvas.zoom == 1 and (len(colors) == 1) is crowded


@pytest.mark.parametrize("label", ["壓", "壓縮機"])
def test_other_blocks_wrap_or_omit_the_title(view, label):
    """子系統以外的模組：放得下一個字時換行，連一個字都放不下時省略，不畫出被截斷的字。"""

    def dark(caption):
        class Wide(Block):
            spec = BlockSpec(
                "test.wide", label, "測試", "測試用", (PortSpec("u", caption),), (PortSpec("y", caption),)
            )

            def port_mark(self, port):
                return caption

        registry = BlockRegistry()
        registry.register((Wide,), "測試")
        model = Model(registry)
        block = model.add("test.wide")
        view.set_model(model)
        image = view.canvas.viewport().grab().toImage()
        ratio, center = image.devicePixelRatio(), middle(view, block)
        return len(
            {
                image.pixelColor(
                    round((center.x() + x) * ratio), round((center.y() + y) * ratio)
                ).name()
                for x in range(-3, 4)
                for y in range(-25, 26)
            }
        )

    assert dark("短") > 1
    assert dark("很長的埠名稱") == 1


def test_unusable_subsystem_is_kept_and_cannot_be_entered(view, monkeypatch):
    """較新版本的子系統仍可開啟，雙擊時說明原因，內容不變。"""
    data = json.loads(dump_model(cascade()))
    saved = next(block for block in data["blocks"] if block["type"] == SYSTEM)
    saved["type_version"] = 99
    model = parse_model(json.dumps(data), LIBRARY).model
    view.set_model(model)
    before = dump_model(model)
    choose(view, saved["id"])
    assert not view.enter_button.isEnabled()
    asked = []
    view.edit_requested.connect(asked.append)
    double_click(view, saved["id"])
    assert asked == [saved["id"]] and view.canvas.diagram.path == ()
    assert dump_model(model) == before


def test_new_file_returns_to_the_outermost_level(window, tmp_path):
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade())
    window.open_file(path)
    assert not window._model_modified  # 內層的自動排列不算使用者的改變
    window.diagram.canvas.diagram.open_level(("b2",))
    assert not window._model_modified
    window.open_file(path)
    assert window.diagram.canvas.diagram.path == ()
    assert window.diagram.level_label.text() == "位置：最上層"
