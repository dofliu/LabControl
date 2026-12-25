"""由方塊圖的模組或連線加入面板元件、由面板找到模組，以及並排檢視。"""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from test_diagram_copy import choose
from test_probes import RK4, key, response, scene, show, step, stop
from test_subsystem import CONSTANT, OUT, cascade
from test_wiring import (  # noqa: F401  window 是 fixture
    INTEGRATOR,
    LIBRARY,
    SCOPE,
    build,
    window,
)

from labcontrol.apps.binding import ParamBinding, SignalBinding
from labcontrol.core.modelfile import save_model
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.engine.execution import RunState
from labcontrol.gui.item_dialog import ItemDialog

M = Qt.Key.Key_M
LEFT = Qt.MouseButton.LeftButton
COMPARE, LOGIC = "labcontrol.logic.compare", "labcontrol.logic.logic"


@pytest.fixture
def dialogs(monkeypatch):
    """依序處理開啟的對話框；沒有指定時取消。回傳開啟時的（元件、模組、對象）。"""
    seen, actions = [], []

    def run(dialog):
        group = dialog._is_group
        seen.append(
            (
                dialog.type_box.currentData(),
                None if group else dialog.block_box.currentData(),
                None if group else dialog.target_box.currentData(),
            )
        )
        if actions:
            actions.pop(0)(dialog)
        return dialog.result()

    monkeypatch.setattr(ItemDialog, "exec", run)
    return SimpleNamespace(seen=seen, actions=actions)


def notice(window):  # noqa: F811
    label = window.diagram.canvas.notice
    return "" if label.isHidden() else label.text()


def link(window, source, port="y"):  # noqa: F811
    """只選取由 ``source`` 拉出的連線。"""
    diagram = scene(window.diagram)
    diagram.clearSelection()
    found = [i for i in diagram.links if i.link.source == (source, port)]
    assert found
    for item in found:
        item.setSelected(True)


def test_tune_and_watch_side_by_side(window, tmp_path, qtbot, dialogs):  # noqa: F811
    """只用方塊圖加入滑桿與數值顯示，拖動後的數值和矩陣的 RK4 步進公式相同。"""
    show(window, tmp_path, cascade())
    window.side_action.trigger()
    view, panel = window.diagram, window.panel
    choose(view, "b1")
    dialogs.actions.append(lambda dialog: dialog.accept())
    key(view, M)
    link(window, "b3", "b5")  # 子系統「乙」的輸出，實際由內層的積分產生
    dialogs.actions.append(lambda dialog: dialog.accept())
    view.panel_button.click()
    assert dialogs.seen == [("slider", "b1", "value"), ("number_display", "b3/b4", "y")]
    slider, display = panel.panel.items
    assert slider.binding == ParamBinding("b1", "value")
    assert display.binding == SignalBinding("b3/b4", "y")
    assert slider.linked and display.linked

    bar = slider.item.slider
    panel._scroll.ensureWidgetVisible(slider)
    at = QPoint(round(bar.width() * slider.item.value / slider.item.properties["maximum"]), 0)
    at.setY(bar.height() // 2)
    qtbot.mousePress(bar, LEFT, pos=at)
    qtbot.mouseMove(bar, QPoint(bar.width() - 1, at.y()))
    qtbot.mouseRelease(bar, LEFT, pos=QPoint(bar.width() - 1, at.y()))
    value = slider.item.value
    assert value == slider.item.properties["maximum"] > 3.0
    for steps in range(4):
        step(window)
        wanted = response(steps)[1] * value / 3
        assert display.item.value == pytest.approx(wanted, rel=1e-12, abs=1e-15)
    window.waveform.refresh(force=True)
    curve = window.waveform._curves[0].getData()
    assert curve[1][-1] == pytest.approx(response(3)[1] * value / 3, rel=1e-6)
    stop(window)


@pytest.mark.parametrize(
    ("type_id", "expected"),
    [
        (CONSTANT, ("slider", "b1", "value")),
        ("labcontrol.sources.clock", ("number_display", "b1", "y")),  # 只有輸出
        ("labcontrol.sources.sine", ("slider", "b1", "amplitude")),
    ],
)
def test_suggested_item_fits_the_block(window, tmp_path, dialogs, type_id, expected):  # noqa: F811
    model, _ = build(type_id)
    show(window, tmp_path, model, RK4)
    choose(window.diagram, "b1")
    key(window.diagram, M)
    assert dialogs.seen == [expected]
    assert window.tabs.currentWidget() is window.panel
    assert not window.panel.panel.items  # 取消


@pytest.mark.parametrize("cls", list(LIBRARY), ids=lambda cls: cls.spec.type_id)
def test_every_block_gets_an_item_that_can_be_added(window, tmp_path, dialogs, cls):  # noqa: F811
    """模組庫的每個模組：有參數或輸出的都能以預設內容加入，其餘說明原因。"""
    model, block, number, boolean = build(cls.spec.type_id, CONSTANT, COMPARE)
    for port in model.node(boolean).block.input_ports:
        model.connect((number, "y"), (boolean, port.name))
    if cls.spec.type_id == "labcontrol.logic.split":
        model.set_params(number, {"value": [1.0, 2.0]})
    for port in model.node(block).block.input_ports:
        source = boolean if port.kind is SignalKind.BOOLEAN else number
        model.connect((source, "y"), (block, port.name))
    show(window, tmp_path, model)
    if codes := dict(window._opened.model.pending_code):
        window._opened.model.approve_code(codes)
        window._prepare_early()
    assert window._execution is not None, window.messages.text
    choose(window.diagram, block)
    dialogs.actions.append(lambda dialog: dialog.accept())
    key(window.diagram, M)
    made = model.node(block).block
    if made.output_ports or any(spec.tunable for spec in made.spec.params):
        (item,) = window.panel.panel.items
        assert item.linked and item.binding.block_id == block
        assert item.note.full == ""
    else:
        assert "沒有可調整的參數或輸出" in notice(window) and not dialogs.seen


def test_wire_from_a_boolean_uses_an_indicator(window, tmp_path, dialogs):  # noqa: F811
    model, a, b = build(CONSTANT, COMPARE)
    for port in model.node(b).block.input_ports:
        model.connect((a, "y"), (b, port.name))
    c = model.add(LOGIC)
    for port in model.node(c).block.input_ports:
        model.connect((b, "y"), (c, port.name))
    show(window, tmp_path, model)
    link(window, b)
    key(window.diagram, M)
    assert dialogs.seen == [("indicator", b, "y")]


def test_wire_chooses_its_own_output(window, tmp_path, dialogs):  # noqa: F811
    """「分解」有兩個輸出：由第二個輸出的連線加入時，選的是第二個。"""
    model, a, b, c = build(CONSTANT, "labcontrol.logic.split", SCOPE)
    model.set_params(a, {"value": [1.0, 2.0]})
    model.connect((a, "y"), (b, "u"))
    port = model.node(b).block.output_ports[1].name
    model.connect((b, port), (c, "u1"))
    show(window, tmp_path, model)
    link(window, b, port)
    key(window.diagram, M)
    assert dialogs.seen == [("number_display", b, port)]


def test_boolean_parameter_uses_a_switch():
    """內建模組沒有可調整的布林參數，外掛可能有。"""
    params = (ParamSpec("on", "啟用", True, ParamKind.BOOLEAN, tunable=True),)
    block = SimpleNamespace(spec=SimpleNamespace(params=params), output_ports=())
    simulation = SimpleNamespace(block=lambda block_id: block)
    dialog = SimpleNamespace(_execution=SimpleNamespace(simulation=simulation))
    assert ItemDialog._suitable_type(dialog, "b1", None) == "switch"


def test_unusable_block_says_so(window, tmp_path, monkeypatch, dialogs):  # noqa: F811
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), RK4)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(CONSTANT, "other.package.constant"), encoding="utf-8")
    assert window.open_file(path)
    choose(window.diagram, "b1")
    key(window.diagram, M)
    assert "模組無法使用" in notice(window) and not dialogs.seen


def test_ports_of_a_subsystem_use_the_real_source(window, tmp_path, dialogs):  # noqa: F811
    show(window, tmp_path, cascade())
    scene(window.diagram).open_level(("b3",))
    choose(window.diagram, "b1")  # 子系統輸入，外側接到「甲」的積分
    key(window.diagram, M)
    assert dialogs.seen == [("number_display", "b2/b4", "y")]
    choose(window.diagram, "b3")
    key(window.diagram, M)
    assert dialogs.seen[1] == ("slider", "b3/b3", "gain")


def test_reasons_when_nothing_can_be_added(window, tmp_path, dialogs):  # noqa: F811
    view = window.diagram
    show(window, tmp_path, cascade())
    scene(view).clearSelection()
    key(view, M)
    assert "只選取一個模組，或一條連線" in notice(window)
    choose(view, "b1", "b2")
    key(view, M)
    assert "只選取一個模組" in notice(window)
    for item in scene(view).links:
        item.setSelected(item.link.source == ("b1", "y"))
    key(view, M)  # 另外選取了一條連線，仍然不知道要用哪一個
    assert "只選取一個模組" in notice(window)
    choose(view, "b2")
    key(view, M)
    assert "進入子系統" in notice(window)
    choose(view, "b4")
    key(view, M)
    assert "沒有可調整的參數或輸出" in notice(window)
    scene(view).open_level(("b2",))
    choose(view, "b5")
    assert scene(view).model.node("b5").type_id == OUT
    key(view, M)
    assert "子系統輸出沒有可以調整的參數" in notice(window)
    scene(view).open_level(())
    link(window, "b1")
    scene(view).delete_selection()  # 「甲」的輸入漏接，模型不能執行
    choose(view, "b1")
    key(view, M)
    assert "模型無法執行" in notice(window)
    scene(view).open_level(("b2",))
    link(window, "b1")
    key(view, M)
    assert "還沒有接到訊號來源" in notice(window)
    assert dialogs.seen == [] and not window.panel.panel.items


def test_holding_the_key_opens_one_dialog_and_running_is_allowed(
    window, tmp_path, dialogs  # noqa: F811
):
    show(window, tmp_path, cascade())
    step(window)
    assert window._execution.status.state is RunState.PAUSED
    choose(window.diagram, "b1")
    dialogs.actions.append(lambda dialog: dialog.accept())
    key(window.diagram, M)
    key(window.diagram, M, repeat=True)
    assert len(dialogs.seen) == 1
    assert window.panel.panel.items[0].item.value == 3.0
    stop(window)


def test_changing_the_kind_returns_to_the_same_block(window, tmp_path, dialogs):  # noqa: F811
    """時鐘沒有參數：改成滑桿時須選別的模組，換回顯示元件仍是時鐘。"""
    model, _, clock = build(CONSTANT, "labcontrol.sources.clock")
    show(window, tmp_path, model)
    seen = []

    def change(dialog):
        for type_id in ("slider", "gauge"):
            dialog.type_box.setCurrentIndex(dialog.type_box.findData(type_id))
            seen.append(dialog.block_box.currentData())

    dialogs.actions.append(change)
    choose(window.diagram, clock)
    key(window.diagram, M)
    assert seen == ["b1", clock]

    def choose_other(dialog):
        index = dialog.block_box.findData("b1")
        dialog.block_box.setCurrentIndex(index)
        dialog.block_box.activated.emit(index)  # 使用者自行改選後，不再換回時鐘
        change(dialog)

    dialogs.actions.append(choose_other)
    key(window.diagram, M)
    assert seen[2:] == ["b1", "b1"]


def test_new_item_is_visible_even_if_the_panel_was_never_shown(
    window, tmp_path, dialogs  # noqa: F811
):
    show(window, tmp_path, cascade())
    assert window.tabs.currentWidget() is not window.panel
    for block in ("b1", "b1"):
        choose(window.diagram, block)
        dialogs.actions.append(lambda dialog: dialog.accept())
        key(window.diagram, M)
    first, second = window.panel.panel.items
    shown = window.panel._scroll.viewport().width()
    assert first.place.right <= shown and second.place.right <= shown
    assert first.place.y == second.place.y  # 寬度足夠排成兩欄


def test_find_the_blocks_of_an_item(window, tmp_path, dialogs):  # noqa: F811
    show(window, tmp_path, cascade())
    scene(window.diagram).open_level(("b2",))
    choose(window.diagram, "b3")
    dialogs.actions.append(lambda dialog: dialog.accept())
    key(window.diagram, M)
    scene(window.diagram).open_level(())
    window.views.setCurrentWidget(window.waveform)
    panel = window.panel
    panel.edit_button.click()
    assert not panel.locate_button.isEnabled()
    panel.panel.editor.select(panel.panel.items)
    panel.locate_button.click()
    assert window.views.currentWidget() is window.diagram
    assert scene(window.diagram).path == ("b2",) and scene(window.diagram).selection == ["b3"]


# --- 並排檢視 ---


def area(window, widget):  # noqa: F811
    corner = widget.mapTo(window, QPoint(0, 0))
    return widget.rect().translated(corner)


def test_side_by_side_shows_all_three_and_returns(window, tmp_path, qtbot):  # noqa: F811
    window.side_action.trigger()  # 開啟模型之前也可以
    show(window, tmp_path, cascade())
    qtbot.wait(50)
    three = (window.diagram, window.panel, window.waveform)
    for _ in range(2):  # 反覆切換後相同
        assert all(widget.isVisible() for widget in three)
        areas = [area(window, widget) for widget in three]
        assert all(a.width() > 200 and a.height() > 100 for a in areas)
        assert abs(window.tabs.height() - window.waveform.height()) < 10
        for i, one in enumerate(areas):
            assert not any(one.intersects(other) for other in areas[i + 1 :])
        window.side_action.trigger()
        assert [window.views.widget(i) for i in range(2)] == [window.waveform, window.diagram]
        assert [window.views.tabText(i) for i in range(2)] == ["波形圖", "方塊圖"]
        assert window.side.count() == 1
        window.views.setCurrentWidget(window.waveform)
        assert window.waveform.isVisible() and not window.diagram.isVisible()
        window.side_action.trigger()
        qtbot.wait(50)


def test_switching_the_layout_while_running_changes_nothing(window, tmp_path):  # noqa: F811
    show(window, tmp_path, cascade())
    for steps in range(5):
        step(window)
        window.side_action.trigger()
        window.waveform.refresh(force=True)
        data = window.waveform._curves[0].getData()
        assert len(data[0]) == steps + 1
        assert data[1][-1] == pytest.approx(response(steps)[1], rel=1e-6, abs=1e-12)
    stop(window)


def test_adding_keeps_the_model_and_the_results(window, tmp_path, dialogs):  # noqa: F811
    """加到面板不改變模型，也不清除執行結果。"""
    model, a, b, c = build(CONSTANT, INTEGRATOR, SCOPE)
    model.connect((a, "y"), (b, "u"))
    model.connect((b, "y"), (c, "u1"))
    show(window, tmp_path, model)
    step(window)
    execution = window._execution
    choose(window.diagram, b)
    dialogs.actions.append(lambda dialog: dialog.accept())
    key(window.diagram, M)
    assert window._execution is execution and not window._model_modified
    stop(window)
