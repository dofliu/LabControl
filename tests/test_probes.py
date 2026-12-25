"""線上探針：數值和解析的步進公式及另外編譯的結果比對，並以滑鼠與鍵盤操作。"""

import itertools
import math
import random

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QKeyEvent
from PySide6.QtWidgets import QApplication
from test_diagram_copy import choose
from test_diagram_undo import drag
from test_subsystem import CONSTANT, EXAMPLES, IN, OUT, cascade, group
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    CTRL,
    GAIN,
    LIBRARY,
    PLAIN,
    SCOPE,
    build,
    click,
    middle,
    port,
    view,
    window,
)

from labcontrol.core.hierarchy import SEPARATOR, expand, origin
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import PortSpec
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import RunState
from labcontrol.gui.display_base import sized_font
from labcontrol.gui.probe_item import NO_VALUE, ProbeItem, fitted, short_texts
from labcontrol.gui.signal_table import format_value

RK4 = SimulationSettings("rk4", "0.1", "0.5")
NUMBER = PortSpec("y", "輸出", SignalKind.NUMBER, shape=None)
P = Qt.Key.Key_P


def show(window, tmp_path, model, settings=RK4):
    save_model(tmp_path / "a.lcmodel", model, settings)
    assert window.open_file(tmp_path / "a.lcmodel")


def scene(view):
    return view.canvas.diagram


def texts(view):
    """目前這一層的探針：（模組，埠）→ 完整的內容。"""
    return {tuple(ref): item.text for ref, item in scene(view)._probe_items.items()}


def key(view, code, modifiers=PLAIN, *, repeat=False):
    event = QKeyEvent(QEvent.Type.KeyPress, code, modifiers, "", repeat)
    QApplication.sendEvent(view.canvas, event)


def undo(view):
    key(view, Qt.Key.Key_Z, CTRL)


def redo(view):
    key(view, Qt.Key.Key_Y, CTRL)


def step(window):
    window.step_action.trigger()
    assert window._execution.wait(5)
    window._refresh()


def stop(window):
    window.stop_action.trigger()
    assert window._execution.stop(5)
    window._refresh()


def response(steps):
    """cascade() 兩個輸出在 RK4 每步 0.1 秒後的值：狀態矩陣的步進公式，和引擎無關。"""
    a = np.array([[-2.0, 0.0], [2.0, -2.0]])
    h = 0.1 * a
    stepper = sum(np.linalg.matrix_power(h, k) / math.factorial(k) for k in range(5))
    settled = np.array([3.0, 3.0])
    return settled - np.linalg.matrix_power(stepper, steps) @ settled


# --- 訊號的來源 ---


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_origin_agrees_with_the_compiler_at_every_level(path):
    """在每一層的每個輸出接上示波器後重新編譯，示波器實際讀取的訊號就是來源。"""
    model = load_model(path, LIBRARY).model
    model.approve_code(model.pending_code)
    source = random.Random(path.stem)
    for level in range(3):
        ids = [node.id for node in model.nodes]
        model = group(model, set(source.sample(ids, max(1, len(ids) // 2))), f"子系統 {level}")
    tree = expand(model)
    checked = crossed = 0
    for full, _, node in model.walk():
        *level, block_id = full.split(SEPARATOR)
        for spec in node.block.output_ports:
            changed = model.copy()
            layers = [changed]
            for outer in level:
                layers.append(layers[-1].inner(outer))
            scope = layers[-1].add(SCOPE, "加上的示波器")
            layers[-1].connect((block_id, spec.name), (scope, "u1"))
            for depth in range(len(level) - 1, -1, -1):
                layers[depth].set_inner(level[depth], layers[depth + 1])
            plan = compile_model(changed)
            name = SEPARATOR.join([*level, scope])
            reader = next(s for s in plan.steps if s.block_id == name)
            found = origin(tree, PortRef(full, spec.name))
            assert found == plan.signals[reader.sources[0]].ref
            checked += 1
            crossed += found.block_id != full
    assert checked > crossed > 0


def test_origin_of_open_or_circular_ports_is_none():
    inner = Model(LIBRARY)
    inner.connect((inner.add(IN), "y"), (inner.add(OUT), "u"))
    model = Model(LIBRARY)
    system = model.add_subsystem(inner)
    assert origin(expand(model), PortRef(system, "b2")) is None  # 外側沒有接上
    model.connect((system, "b2"), (system, "b1"))
    assert origin(expand(model), PortRef(system, "b2")) is None  # 只在埠之間繞圈
    assert origin(expand(model), PortRef("b99", "y")) is None


# --- 單步與數值 ---


def test_stepping_shows_the_value_of_every_step(window, tmp_path):
    """點選連線後按 P，再逐步執行；子系統的輸出、內層的輸入與輸出都顯示正確的數值。"""
    show(window, tmp_path, cascade())
    view = window.diagram
    click(view, port(view, "b2", "b5", output=True, shift=(40, 0)))
    key(view, P)
    click(view, middle(view, "b3"))
    view.probe_button.click()
    assert texts(view) == {("b2", "b5"): NO_VALUE, ("b3", "b5"): NO_VALUE}
    for count in range(6):
        step(window)
        first, second = response(count)
        assert texts(view) == {
            ("b2", "b5"): f"{first:.6g}",
            ("b3", "b5"): f"{second:.6g}",
        }
    assert window._execution.status.state is RunState.FINISHED

    # 結束後仍可換層與加上探針，顯示最後的數值。
    view.canvas.enter()
    assert scene(view).path == ("b3",) and not texts(view)
    scene(view).select_all()
    key(view, P)
    shown = texts(view)
    assert shown["b1", "y"] == f"{first:.6g}"  # 子系統輸入：上一個子系統的輸出
    assert shown["b4", "y"] == f"{second:.6g}"
    assert shown["b2", "y"] == f"{first - second:.6g}"
    assert shown["b3", "y"] == f"{2 * (first - second):.6g}"
    view.canvas.leave()
    assert set(texts(view)) == {("b2", "b5"), ("b3", "b5")}
    view.canvas.enter()
    assert texts(view) == shown


def test_values_are_updated_while_running(window, tmp_path, qtbot):
    show(window, tmp_path, cascade(), SimulationSettings("rk4", "0.01", "1000"))
    view = window.diagram
    window.run_action.trigger()
    click(view, port(view, "b2", "b5", output=True, shift=(40, 0)))  # 執行中也可以加上探針
    key(view, P)
    seen = {texts(view)["b2", "b5"]}
    for _ in range(3):
        qtbot.waitUntil(lambda: texts(view)["b2", "b5"] not in seen, timeout=5000)
        seen.add(texts(view)["b2", "b5"])
    window.pause_action.trigger()
    assert window._execution.wait(5)
    window._refresh()
    time, values = window._execution.latest
    assert float(texts(view)["b2", "b5"]) == pytest.approx(3 * (1 - math.exp(-2 * time)), abs=1e-5)


def test_a_new_run_and_an_edit_clear_old_values(window, tmp_path):
    show(window, tmp_path, cascade())
    view = window.diagram
    choose(view, "b1")
    key(view, P)
    step(window)
    assert texts(view) == {("b1", "y"): "3"}
    stop(window)
    assert texts(view) == {("b1", "y"): "3"}  # 停止後保留最後的數值
    scene(view).configure("b1", "設定", {"value": 4.0})
    assert texts(view) == {("b1", "y"): NO_VALUE}  # 不再對應修改後的模型
    step(window)
    assert texts(view) == {("b1", "y"): "4"}


def test_stepping_after_tuning_shows_the_new_parameter(window, tmp_path):
    """暫停中由操作面板調整參數時，探針顯示重算後的數值。"""
    show(window, tmp_path, cascade())
    view = window.diagram
    choose(view, "b1")
    key(view, P)
    step(window)
    window._execution.tune("b1", {"value": 7.0})
    assert window._execution.wait(5)
    window._refresh()
    assert texts(view) == {("b1", "y"): "7"}


def test_a_model_with_errors_shows_no_values(window):
    window.new_model()
    view = window.diagram
    view.canvas.add_block(GAIN)
    key(view, P)
    assert texts(view) == {("b1", "y"): NO_VALUE}


def test_breaking_the_model_clears_the_value(window, tmp_path):
    show(window, tmp_path, cascade())
    view = window.diagram
    choose(view, "b1", "b2")
    key(view, P)
    step(window)
    assert texts(view) == {("b1", "y"): "3", ("b2", "b5"): "0"}
    stop(window)
    link = next(item for item in scene(view).links if item.link.target.block_id == "b4")
    scene(view).clearSelection()
    link.setSelected(True)
    key(view, Qt.Key.Key_Delete)
    assert window._execution is None
    assert texts(view) == {("b1", "y"): NO_VALUE, ("b2", "b5"): NO_VALUE}


def test_rewiring_inside_a_subsystem_changes_the_source(window, tmp_path):
    """改接內層的輸出後，外側的探針跟著改為另一個訊號。"""
    show(window, tmp_path, cascade())
    view = window.diagram
    choose(view, "b2")
    key(view, P)
    step(window)
    assert texts(view) == {("b2", "b5"): "0"}
    stop(window)
    scene(view).open_level(("b2",))
    next(item for item in scene(view).links if item.link.target.block_id == "b5").setSelected(True)
    key(view, Qt.Key.Key_Delete)
    scene(view).connect_ports(PortRef("b1", "y"), PortRef("b5", "u"))
    view.canvas.leave()
    step(window)
    assert texts(view) == {("b2", "b5"): "3"}


def test_another_plan_starts_blank(view):  # noqa: F811
    model, a = build(CONSTANT)
    view.set_model(model)
    choose(view, a)
    key(view, P)
    plan = compile_model(model)
    view.set_plan(plan)
    view.show_values([5.0])
    assert texts(view) == {(a, "y"): "5"}
    view.set_plan(plan)
    assert texts(view) == {(a, "y"): NO_VALUE}
    key(view, P)
    key(view, P)  # 新加上的也沒有先前的數值
    assert texts(view) == {(a, "y"): NO_VALUE}


# --- 加上與移除 ---


def test_toggle_adds_the_missing_ones_first(view):  # noqa: F811
    model, a, b, s = build(CONSTANT, CONSTANT, SCOPE)
    model.connect((a, "y"), (s, "u1"))
    view.set_model(model)
    choose(view, a)
    key(view, P)
    choose(view, a, b, s)
    key(view, P)
    assert set(texts(view)) == {(a, "y"), (b, "y")}
    key(view, P)
    assert not texts(view) and not scene(view).probes


def test_wires_of_one_output_share_a_probe(view):  # noqa: F811
    model, a, s, t = build(CONSTANT, SCOPE, SCOPE)
    model.connect((a, "y"), (s, "u1"))
    model.connect((a, "y"), (t, "u1"))
    view.set_model(model)
    click(view, port(view, s, "u1", shift=(-12, 0)))
    key(view, P)
    assert set(texts(view)) == {(a, "y")}
    click(view, port(view, t, "u1", shift=(-12, 0)))
    key(view, P)
    assert not texts(view)


def test_removing_one_keeps_the_others(view):  # noqa: F811
    model, a, b = build(CONSTANT, CONSTANT)
    view.set_model(model)
    scene(view).select_all()
    key(view, P)
    choose(view, a)
    key(view, P)
    assert set(texts(view)) == {(b, "y")}
    assert [x.source for x in scene(view).items() if isinstance(x, ProbeItem)] == [(b, "y")]


def test_holding_the_key_toggles_once(view):  # noqa: F811
    model, a = build(CONSTANT)
    view.set_model(model)
    choose(view, a)
    key(view, P)
    key(view, P, repeat=True)
    assert texts(view)


def test_nothing_to_probe_explains_why(view):  # noqa: F811
    model, s = build(SCOPE)
    view.set_model(model)
    for chosen in ((), (s,)):
        scene(view).clearSelection()
        choose(view, *chosen)
        key(view, P)
        assert "先選取" in view.canvas.notice.text() and view.canvas.notice.isVisible()
        view.canvas.notice.hide()
    view.set_model(None)
    key(view, P)
    assert not view.canvas.notice.isVisible()


def test_menu_says_what_will_happen(view):  # noqa: F811
    model, a, s = build(CONSTANT, SCOPE)
    view.set_model(model)

    def entry():
        return next(x for x in view.canvas.context_menu().actions() if "探針" in x.text())

    choose(view, s)
    assert not entry().isEnabled()
    choose(view, a)
    assert entry().text() == "加上探針\tP" and entry().isEnabled()
    entry().trigger()
    assert entry().text() == "移除探針\tP"
    entry().trigger()
    assert not texts(view)


def test_ports_that_no_longer_exist_are_skipped(view):  # noqa: F811
    model, c, d, s = build(CONSTANT, "labcontrol.logic.split", SCOPE)
    model.set_params(d, {"sizes": [1, 1, 1]})
    names = [p.name for p in model.node(d).block.output_ports]
    model.connect((d, names[2]), (s, "u1"))
    view.set_model(model)
    choose(view, d)
    key(view, P)
    assert set(texts(view)) == {(d, name) for name in names}
    scene(view).configure(d, "分解", {"sizes": [1, 1]})
    assert set(texts(view)) == {(d, name) for name in names[:2]}
    scene(view).clearSelection()
    (broken,) = scene(view).links
    assert broken.broken
    broken.setSelected(True)
    assert not scene(view).probe_targets()


def test_undo_brings_probes_back_and_other_models_start_without(view):  # noqa: F811
    model, a, b = build(CONSTANT, GAIN)
    view.set_model(model)
    choose(view, a)
    key(view, P)
    key(view, Qt.Key.Key_Delete)
    assert not texts(view)
    undo(view)
    assert set(texts(view)) == {(a, "y")}
    redo(view)
    assert not texts(view)
    view.set_model(build(CONSTANT)[0])
    assert not texts(view)


# --- 畫面 ---


def at_port(view, ref):
    item = scene(view)._probe_items[PortRef(*ref)]
    return item.pos() == scene(view).port_position(PortRef(*ref), output=True)


def test_probe_follows_its_block(view):  # noqa: F811
    model, a = build(CONSTANT)
    view.set_model(model)
    choose(view, a)
    key(view, P)
    before = scene(view)._probe_items[PortRef(a, "y")].pos()
    drag(view, middle(view, a), middle(view, a) + QPoint(60, 40))
    assert at_port(view, (a, "y"))
    assert scene(view)._probe_items[PortRef(a, "y")].pos() != before
    undo(view)
    assert at_port(view, (a, "y"))


def test_probe_stays_above_other_blocks(view):  # noqa: F811
    model, a, b = build(CONSTANT, GAIN)
    corner = model.position(a)
    model.place({b: (corner.x + 105, corner.y)})
    view.set_model(model)
    choose(view, a)
    key(view, P)
    view.grab()
    (item,) = scene(view)._probe_items.values()
    assert scene(view).items(item.mapToScene(item.shape().boundingRect().center()))[0] is item


def test_probe_does_not_block_the_wire(view):  # noqa: F811
    model, a, g = build(CONSTANT, GAIN)
    model.connect((a, "y"), (g, "u"))
    view.set_model(model)
    choose(view, a)
    key(view, P)
    view.grab()
    at = port(view, a, "y", output=True, shift=(12, -4))
    item = scene(view)._probe_items[PortRef(a, "y")]
    assert item.contains(item.mapFromScene(view.canvas.mapToScene(at)))
    click(view, at)
    assert [link.isSelected() for link in scene(view).links] == [True]


def test_tooltip_has_the_full_value_and_plain_names(window, tmp_path):
    model = Model(LIBRARY)
    model.add(CONSTANT, "<b>粗", {"value": [1.23456789e-5, 2.0, -3.3e7]})
    show(window, tmp_path, model)
    view = window.diagram
    choose(view, "b1")
    key(view, P)
    (item,) = scene(view)._probe_items.values()
    assert "還沒有數值" in item.toolTip()
    step(window)
    assert "[1.23457e-05, 2, -3.3e+07]" in item.toolTip()
    assert "&lt;b&gt;粗" in item.toolTip() and "<b>" not in item.toolTip()


def test_unit_is_part_of_the_full_text(window, tmp_path):
    model = Model(LIBRARY)
    model.add("labcontrol.sources.clock")
    show(window, tmp_path, model)
    view = window.diagram
    choose(view, "b1")
    key(view, P)
    step(window)
    step(window)
    assert texts(view) == {("b1", "y"): "0.1 s"}


def name_area(item):
    """名稱實際占用的範圍，依 ``BlockItem.paint`` 的字型與位置。"""
    zoom = item.scene().views()[0].zoom
    metrics = QFontMetricsF(sized_font(QApplication.font(), min(max(12, 10 / zoom), 30)))
    width = min(metrics.horizontalAdvance(item._name), 170)
    middle = item.body.center().x()
    return item.mapRectToScene(
        QRectF(middle - width / 2, item.body.bottom() + 2, width, metrics.ascent())
    )


@pytest.mark.parametrize("zoom", [0.26, 0.4, 0.54, 0.56, 0.8, 1.0, 2.0])
def test_tags_do_not_overlap_names_or_each_other(window, zoom):
    """最長的數值，在自動排列的馬達範例。"""
    path = next(p for p in EXAMPLES if "motor" in p.stem)
    window.open_file(path)
    view, diagram = window.diagram, scene(window.diagram)
    diagram.select_all()
    key(view, P)
    plan = window._execution.simulation.plan
    diagram.show_values([-1.23456e-10] * len(plan.signals))
    view.canvas.resize(3000, 2000)
    view.canvas.zoom_by(zoom / view.canvas.zoom)
    view.canvas.centerOn(diagram.itemsBoundingRect().center())
    view.canvas.grab()
    items = [*diagram._probe_items.values()]
    assert len(items) > 10 and all(item.shown for item in items)
    for item in items:
        assert item.boundingRect().contains(item.shape().boundingRect())
    tags = [item.mapRectToScene(item.shape().boundingRect()) for item in items]
    assert not any(a.intersects(b) for a, b in itertools.combinations(tags, 2))
    assert not any(t.intersects(name_area(b)) for t in tags for b in diagram.blocks.values())
    for item, tag in zip(items, tags, strict=True):
        for block_id, block in diagram.blocks.items():
            body = block.mapRectToScene(block.body)
            assert not tag.intersects(body) or (
                zoom < 0.55 and block_id == item.source.block_id  # 方塊內沒有文字時畫在裡面
            )


def test_several_outputs_do_not_overlap(view):  # noqa: F811
    model, d = build("labcontrol.logic.split")
    model.set_params(d, {"sizes": [1] * 5})
    view.set_model(model)
    choose(view, d)
    key(view, P)
    for zoom, readable in ((1.0, True), (0.6, True), (0.3, False)):
        view.canvas.zoom_by(zoom / view.canvas.zoom)
        view.canvas.grab()
        items = [*scene(view)._probe_items.values()]
        assert [bool(item.shown) for item in items] == [readable] * 5
        tags = [item.mapRectToScene(item.shape().boundingRect()) for item in items]
        assert not any(a.intersects(b) for a, b in itertools.combinations(tags, 2))


# --- 縮短的寫法 ---


def test_short_numbers_are_rounded_not_cut():
    source = random.Random(1)
    for _ in range(300):
        value = source.choice([-1, 1]) * 10 ** source.uniform(-120, 120)
        width = source.randrange(4, 14)
        text = fitted(value, NUMBER, width, len)
        assert float(text) == pytest.approx(value, rel=0.051)
        longer = [format_value(value, NUMBER, digits) for digits in (6, 5, 4, 3, 2)]
        assert text == next((t for t in longer if len(t) <= width), longer[-1])


def test_short_arrays_keep_whole_elements():
    value = np.array([0.123456, 22.0, 333.0])
    assert fitted(value, NUMBER, 40, len) == "[0.123456, 22, 333]"
    assert fitted(value, NUMBER, 17, len) == "[0.1235, 22, 333]"
    assert fitted(value, NUMBER, 14, len) == "[0.123, 22, …]"
    assert fitted(value, NUMBER, 10, len) == "[0.123, …]"
    assert fitted(value, NUMBER, 9, len) == "3 個元素"
    assert [*short_texts(np.ones((2, 3)), NUMBER)][-1] == "2×3 個元素"


def test_booleans_and_choices():
    boolean = PortSpec("y", "輸出", SignalKind.BOOLEAN)
    assert fitted(True, boolean, 1, len) == "真"
    enum = EnumSpec("模式", {0: "停止", 1: "執行"})
    choice = PortSpec("y", "輸出", SignalKind.ENUM, enum=enum)
    assert fitted(1, choice, 1, len) == "執行"
