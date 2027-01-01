"""方塊圖的複製與貼上：以鍵盤與右鍵選單操作，和預期的模型及解析解比對。"""

import json
import math
import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QMimeData, QPoint, Qt
from PySide6.QtGui import QContextMenuEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QMenu
from test_diagram_undo import drag, enabled, redo, selected, undo
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    CLOCK,
    CTRL,
    EXAMPLES,
    GAIN,
    INTEGRATOR,
    LEFT,
    LIBRARY,
    PLAIN,
    SCOPE,
    SINE,
    assert_in_step,
    build,
    click,
    finish,
    links,
    middle,
    move,
    port,
    press,
    release,
    view,
    window,
    wire,
)

from labcontrol.apps.clipboard import MIME
from labcontrol.apps.diagram import GAP_X, GAP_Y, WIDTH, block_height
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model, save_model
from labcontrol.gui.diagram_view import DiagramView

CODE = "labcontrol.custom.python_function"


@pytest.fixture(autouse=True)
def empty_clipboard(qapp):
    QApplication.clipboard().clear()
    yield
    QApplication.clipboard().clear()


def key(view, qtbot, name):
    qtbot.keyClick(view.canvas, getattr(Qt.Key, f"Key_{name}"), CTRL)


def chain(*types):
    """依序相連的模組。"""
    model, *ids = build(*types)
    for a, b in zip(ids, ids[1:], strict=False):
        source, target = model.node(a).block.output_ports[0], model.node(b).block.input_ports[0]
        model.connect((a, source.name), (b, target.name))
    return model, *ids


def choose(view, *ids):
    view.canvas.diagram.clearSelection()
    for block_id in ids:
        view.canvas.diagram.blocks[block_id].setSelected(True)


def apart(model):
    """模組之間都留有自動排列的間隔。"""
    boxes = [(*model.position(n.id), block_height(n.block)) for n in model.nodes]
    return all(
        abs(x - a) >= WIDTH + GAP_X or b >= y + h + GAP_Y or y >= b + k + GAP_Y
        for i, (x, y, h) in enumerate(boxes)
        for a, b, k in boxes[:i]
    )


def shown(view, block_id):
    area = view.canvas.viewport().rect()
    return area.contains(middle(view, block_id))


def test_paste_adds_the_blocks_and_their_links_in_a_free_place(view, qtbot):
    model, a, b, c = chain(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    edits = []
    view.edited.connect(lambda: edits.append(len(model.nodes)))
    text = dump_model(model)
    choose(view, a, b)
    key(view, qtbot, "C")
    assert dump_model(model) == text and enabled(view) == (False, False)  # 複製不是編輯
    key(view, qtbot, "V")
    d, e = (node.id for node in model.nodes[3:])
    assert links(model)[2:] == [((d, "y"), (e, "u"))]  # 接到示波器的連線不在選取範圍內
    assert selected(view) == ([d, e], [])
    assert_in_step(view, model)
    assert edits == [5] and apart(model)
    # 相對位置不變，往下移到空位：60 高的方塊加上 40 的間隔。
    assert (model.position(d), model.position(e)) == ((0, 100), (200, 100))
    assert "貼上 2 個模組" in view.undo_button.toolTip()
    key(view, qtbot, "V")
    assert model.position(model.nodes[5].id) == (0, 200) and apart(model)
    undo(view, qtbot)
    undo(view, qtbot)
    assert dump_model(model) == text and enabled(view) == (False, True)
    redo(view, qtbot)
    assert [node.id for node in model.nodes] == [a, b, c, d, e]


def test_paste_comes_to_where_the_user_is_looking(view, qtbot):
    model, a = build(GAIN)
    view.set_model(model)
    choose(view, a)
    key(view, qtbot, "C")
    view.canvas._scroll(5000, 3000)
    assert not shown(view, a)
    key(view, qtbot, "V")
    first = model.nodes[-1].id
    center = view.canvas.viewport().rect().center()
    assert (middle(view, first) - center).manhattanLength() <= 15  # 對齊格線的誤差
    for _ in range(9):  # 往下排，超出畫面時跟著移動
        key(view, qtbot, "V")
        assert shown(view, model.nodes[-1].id)
    assert apart(model) and len(model.nodes) == 11
    view.canvas.fit()
    view.resize(900, 600)
    assert view.canvas._fitted
    key(view, qtbot, "V")
    zoom = view.canvas.zoom
    view.resize(1000, 700)
    assert view.canvas.zoom == zoom  # 貼上後，視窗大小改變時不再重新縮放


def test_other_windows_can_paste_and_code_needs_consent_again(view, qtbot):
    model, a, b = build(CODE, GAIN)
    model.approve_code(model.pending_code)
    view.set_model(model)
    choose(view, a, b)
    key(view, qtbot, "C")
    other = DiagramView(LIBRARY)
    qtbot.addWidget(other)
    target = Model(LIBRARY)
    other.set_model(target)
    other.show()
    view.set_model(None)  # 原本的模型關閉後仍可貼上
    key(other, qtbot, "V")
    assert [n.type_id for n in target.nodes] == [CODE, GAIN]
    assert list(target.pending_code) == [target.nodes[0].id]
    assert_in_step(other, target)


def test_cut_removes_only_what_can_be_pasted_back(view, qtbot):
    model, a, b, c, d = chain(CLOCK, GAIN, GAIN, SCOPE)
    view.set_model(model)
    text = dump_model(model)
    choose(view, a, b)
    view.canvas.diagram.links[2].setSelected(True)  # c → d，沒有被複製
    key(view, qtbot, "X")
    assert [node.id for node in model.nodes] == [c, d]
    assert links(model) == [((c, "y"), (d, model.connections[0].target.port))]
    assert "剪下 2 個模組與 2 條連線" in view.undo_button.toolTip()
    key(view, qtbot, "V")
    e, f = (node.id for node in model.nodes[2:])
    assert model.position(e) == (0, 0)  # 原本的位置已經空出來
    assert ((e, "y"), (f, "u")) in links(model) and len(links(model)) == 2
    assert_in_step(view, model)
    undo(view, qtbot)
    undo(view, qtbot)
    assert dump_model(model) == text


def test_nothing_to_copy_or_paste_is_explained(view, qtbot):
    errors = []
    view.failed.connect(lambda title, error: errors.append((title, str(error))))
    for name in "CXV":  # 還沒有模型
        key(view, qtbot, name)
    model, a, b = chain(CLOCK, GAIN)
    view.set_model(model)
    text, notice = dump_model(model), view.canvas.notice
    assert notice.isHidden()
    clipboard = QApplication.clipboard()
    clipboard.setText("保留")
    key(view, qtbot, "V")
    assert "剪貼簿沒有模組" in notice.text() and notice.isVisible()
    view.canvas.diagram.links[0].setSelected(True)
    for name in "CX":
        key(view, qtbot, name)
        assert "先選取要複製的模組" in notice.text() and notice.isVisible()
    assert clipboard.text() == "保留" and not errors
    assert view.canvas._notice_timer.isActive()  # 一段時間後自動收起
    data = QMimeData()
    data.setData(MIME, b"\xff\xfe{")
    clipboard.setMimeData(data)
    key(view, qtbot, "V")
    ((title, reason),) = errors
    assert title == "無法貼上" and "JSON" in reason
    assert notice.isHidden()
    assert dump_model(model) == text and enabled(view) == (False, False)


def test_parameter_that_cannot_be_saved_is_reported(view, qtbot):
    model, a = build(GAIN)
    view.set_model(model)
    errors = []
    view.failed.connect(lambda title, error: errors.append(title))
    QApplication.clipboard().setText("保留")
    model._nodes[a].block.name = "甲"
    object.__setattr__(model._nodes[a], "params", {"gain": object()})
    choose(view, a)
    for name in "CX":
        key(view, qtbot, name)
    assert errors == ["無法複製"] * 2
    assert QApplication.clipboard().text() == "保留" and len(model.nodes) == 1


def test_running_model_can_be_copied_but_not_changed(view, qtbot):
    model, a = build(GAIN)
    view.set_model(model)
    view.set_editable(False)
    choose(view, a)
    key(view, qtbot, "X")
    assert "執行中不能剪下" in view.canvas.notice.text()
    data = QApplication.clipboard().mimeData()
    assert data is None or not data.hasFormat(MIME)
    key(view, qtbot, "C")
    assert view.canvas.notice.isHidden()
    key(view, qtbot, "V")
    assert "執行中不能貼上" in view.canvas.notice.text()
    assert len(model.nodes) == 1
    state = {action.text(): action.isEnabled() for action in view.canvas.context_menu().actions()}
    assert [name for name, on in state.items() if on] == [
        "修改…\tEnter",
        "複製\tCtrl+C",
        "元件規格…",
        "加上探針\tP",
        "斷點…\tB",
        "加到面板…\tM",
    ]
    view.set_editable(True)
    key(view, qtbot, "V")
    assert len(model.nodes) == 2


def test_ignored_while_dragging(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    choose(view, a)
    key(view, qtbot, "C")
    for kind in ("移動", "連線", "框選"):
        start = middle(view, a) + QPoint(0, 150 if kind == "框選" else 0)
        if kind == "連線":
            start = port(view, a, "y", output=True)
        press(view, start)
        move(view, start + QPoint(30, 30))
        wired = view.canvas._wire is not None
        assert (view.canvas.diagram.moving, wired) == (kind == "移動", kind == "連線")
        choose(view, a)  # 框選途中沒有選取
        for name in "XV":
            key(view, qtbot, name)
        context(view, middle(view, b))
        assert popup() is None
        release(view, start + QPoint(30, 30))
        assert len(model.nodes) == 2


def test_holding_the_keys_pastes_once(view, qtbot):
    model, a = build(GAIN)
    view.set_model(model)
    choose(view, a)
    key(view, qtbot, "C")
    for name in (Qt.Key.Key_V, Qt.Key.Key_X):
        for repeated in (False, True, True):
            event = QKeyEvent(QEvent.Type.KeyPress, name, CTRL, "", repeated)
            QApplication.sendEvent(view.canvas, event)
            if repeated and name == Qt.Key.Key_X:
                assert len(model.nodes) == 1  # 剪下了貼上的那一個
                choose(view, a)
    assert [node.id for node in model.nodes] == [a]


# --- 右鍵選單 ---


def context(view, at, reason=QContextMenuEvent.Reason.Mouse):
    target = view.canvas.viewport()
    at = QPoint(at)
    QApplication.sendEvent(target, QContextMenuEvent(reason, at, target.mapToGlobal(at)))


def popup():
    menu = QApplication.activePopupWidget()
    return menu if isinstance(menu, QMenu) else None


def pick(name):
    menu = popup()
    action = next(a for a in menu.actions() if a.text().startswith(name))
    assert action.isEnabled()
    action.trigger()
    menu.close()


def names():
    """開啟中的選單可以使用的項目。"""
    menu = popup()
    found = [a.text().split("\t")[0] for a in menu.actions() if a.isEnabled()]
    menu.close()
    return found


def test_menu_selects_what_is_pointed_at(view, qtbot):
    model, a, b, c = chain(CLOCK, GAIN, SCOPE)
    view.set_model(model)
    first = model.connections[0]
    choose(view, a, b)
    context(view, middle(view, a))  # 已經選取，保留全部
    assert view.canvas.diagram.selection == [a, b]
    assert names() == ["剪下", "複製", "刪除", "建立子系統", "加上探針", "斷點…"]
    context(view, middle(view, c))
    assert view.canvas.diagram.selection == [c]
    assert names() == ["修改…", "剪下", "複製", "刪除", "建立子系統", "元件規格…", "加到面板…"]
    ends = port(view, a, "y", output=True), port(view, b, "u")
    context(view, (ends[0] + ends[1]) / 2)
    assert selected(view) == ([], [first])
    assert names() == ["刪除", "加上探針", "斷點…", "加到面板…"]
    context(view, middle(view, a) + QPoint(0, 150))
    assert selected(view) == ([], [])
    assert names() == []
    choose(view, a)
    context(view, middle(view, c), QContextMenuEvent.Reason.Keyboard)
    assert view.canvas.diagram.selection == [a]  # 以鍵盤開啟時不看滑鼠的位置
    popup().close()


def test_menu_pastes_where_it_was_opened(view, qtbot):
    model, a, b = chain(CLOCK, GAIN)
    view.set_model(model)
    choose(view, a, b)
    context(view, middle(view, b))
    pick("複製")
    view.canvas.zoom_by(0.8)
    at = QPoint(300, 420)
    context(view, at)
    pick("貼上")
    c, d = view.canvas.diagram.selection
    ends = middle(view, c), middle(view, d)
    assert (ends[0] + ends[1] - 2 * at).manhattanLength() <= 30
    assert model.position(d).x - model.position(c).x == 200
    assert model.position(c).x % 10 == model.position(c).y % 10 == 0
    choose(view, d)
    context(view, middle(view, d))
    pick("刪除")
    assert len(model.nodes) == 3
    context(view, middle(view, c))
    pick("剪下")
    assert [node.id for node in model.nodes] == [a, b]
    asked = []
    view.edit_requested.connect(asked.append)
    context(view, middle(view, a))
    pick("修改")
    assert asked == [a]


# --- 組合 ---


def test_random_copying_undoes_to_the_original_and_redoes(view, qtbot):
    model = load_model(EXAMPLES / "mass_spring_damper.lcmodel", LIBRARY).model
    view.set_model(model)
    texts, rng = [dump_model(model)], random.Random(23)
    diagram = view.canvas.diagram
    kinds = dict.fromkeys("CVX", 0) | {"drag": 0}
    while len(texts) <= 45:
        kind = rng.choice([*kinds, "drag"] if len(diagram.blocks) < 25 else ["X", "drag"])
        ids = list(diagram.blocks)
        view.canvas.fit()
        if kind == "drag" and ids:
            at = middle(view, rng.choice(ids))
            drag(view, at, at + QPoint(rng.randint(-90, 90), rng.randint(-90, 90)))
        elif kind in "CVX":
            choose(view, *rng.sample(ids, min(3, len(ids))))
            key(view, qtbot, kind)
        assert_in_step(view, model)
        if (text := dump_model(model)) != texts[-1]:
            texts.append(text)
            kinds[kind] += 1
    assert min(kinds["V"], kinds["X"], kinds["drag"]) >= 5
    for step, wanted in ((undo, texts[-2::-1]), (redo, texts[1:])):
        for text in wanted:
            step(view, qtbot)
            assert dump_model(model) == text
            assert_in_step(view, model)


def test_pasted_part_runs_and_is_saved(window, qtbot, tmp_path):  # noqa: F811
    """正弦 → 積分 → 示波器，複製後把其中一份的振幅改成 3 倍。"""
    model, a, b, c = chain(SINE, INTEGRATOR, SCOPE)
    path = tmp_path / "sine.lcmodel"
    save_model(path, model, SimulationSettings(stop_time="1"))
    assert window.open_file(path)
    view, model = window.diagram, window._opened.model
    window._execution.tune(a, {"amplitude": 5.0})  # 操作面板的調整不在模型中，不會複製
    window.panel._show_adjusted()
    view.canvas.diagram.select_all()
    key(view, qtbot, "C")
    key(view, qtbot, "V")
    assert window._model_modified and window.run_action.isEnabled()
    d = model.nodes[3].id
    assert model.node(d).params == model.node(a).params
    assert [item.block_id for item in window.panel.adjusted] == [a]
    view.canvas.diagram.configure(d, "三倍", {**model.node(d).params, "amplitude": 3.0})
    finish(window, qtbot)
    omega = 2 * math.pi * model.node(a).block.params["frequency"]
    found = window._execution.simulation.result.records
    assert len(found) == 2
    for record, amplitude in zip(found, (5, 3), strict=True):
        exact = amplitude * (1 - np.cos(omega * record.time)) / omega
        assert np.max(np.abs(np.ravel(record.values) - exact)) < 1e-6
    assert window.save()
    again = load_model(path, LIBRARY).model
    assert (
        dump_model(again) == dump_model(model) and len(json.loads(dump_model(again))["blocks"]) == 6
    )
