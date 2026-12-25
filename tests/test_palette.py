"""模組面板：搜尋、拖放與加入方塊圖，以及編輯後主視窗的更新。"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDrag, QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from labcontrol.apps.binding import ParamBinding
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block
from labcontrol.core.errors import MissingDependencyError
from labcontrol.core.hierarchy import STRUCTURE
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.core.registry import PluginProblem
from labcontrol.core.spec import BlockSpec
from labcontrol.engine.execution import RunState
from labcontrol.gui.diagram_view import DiagramView
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.palette import BLOCK_MIME, BlockPalette

# 較新的 PySide6 把以整數座標建立拖放事件標為過時，最低版本卻只有這種寫法。
pytestmark = pytest.mark.filterwarnings("ignore:Function. 'QDrag:DeprecationWarning")
LIBRARY = load_library()
EXAMPLES = Path(__file__).parents[1] / "examples"
CLOCK, GAIN, SCOPE = "labcontrol.sources.clock", "labcontrol.math.gain", "labcontrol.output.scope"
COPY, LEFT, PLAIN = (
    Qt.DropAction.CopyAction,
    Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier,
)


@pytest.fixture
def palette(qtbot):
    palette = BlockPalette(LIBRARY)
    qtbot.addWidget(palette)
    palette.show()
    return palette


@pytest.fixture
def view(qtbot):
    view = DiagramView(LIBRARY)
    qtbot.addWidget(view)
    view.resize(1000, 700)
    view.show()
    view.set_model(Model(LIBRARY))
    return view


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


def mime(content=GAIN, kind=BLOCK_MIME):
    data = QMimeData()
    data.setData(kind, content.encode())
    return data


def drag_event(view, cls, at, data):
    """把拖放事件送到畫布，回傳是否接受。"""
    place = QPointF(at) if cls is QDropEvent else QPoint(at)
    event = cls(place, COPY, data, LEFT, PLAIN)
    event.ignore()
    QApplication.sendEvent(view.canvas.viewport(), event)
    return event.isAccepted()


def drop(view, at, content=GAIN):
    data = mime(content)
    assert drag_event(view, QDragEnterEvent, at, data)
    assert drag_event(view, QDragMoveEvent, at, data)
    assert drag_event(view, QDropEvent, at, data)


def item_of(palette, type_id):
    return palette._items[type_id]


# --- 清單與搜尋 ---


def test_palette_lists_every_block_and_describes_the_selected_one(palette):
    assert palette.shown == [*(cls.spec.type_id for cls in LIBRARY), *STRUCTURE]
    assert "拖曳" in palette.details.toPlainText()
    palette.tree.setCurrentItem(item_of(palette, GAIN))
    spec = LIBRARY.get(GAIN).spec
    assert palette.details.toPlainText() == f"{spec.label}\n{spec.description}"
    assert not any("停用" in group.text(0) for group in palette._groups)


def test_search_filters_selects_the_best_match_and_enter_adds_it(palette, qtbot):
    added = []
    palette.chosen.connect(added.append)
    math = item_of(palette, GAIN).parent()
    math.setExpanded(False)
    qtbot.keyClicks(palette.search_box, "gain")
    assert palette.shown == [GAIN]
    assert math.isExpanded()
    assert [g for g in palette._groups if not g.isHidden()] == [math]
    qtbot.keyClick(palette.search_box, Qt.Key.Key_Return)
    assert added == [GAIN]
    palette.search_box.setText("沒有這種模組")
    assert palette.shown == [] and "沒有符合" in palette.details.toPlainText()
    qtbot.keyClick(palette.search_box, Qt.Key.Key_Return)
    assert added == [GAIN]
    palette.search_box.clear()
    assert len(palette.shown) == len(LIBRARY) + len(STRUCTURE)
    assert not math.isExpanded()  # 恢復搜尋前收起的類別
    assert item_of(palette, CLOCK).parent().isExpanded()
    math.setExpanded(True)
    palette.search_box.setText("gain")
    palette.search_box.clear()
    assert math.isExpanded()  # 每次搜尋各自記住
    qtbot.keyClick(palette.search_box, Qt.Key.Key_Return)  # 沒有搜尋時不加入
    assert added == [GAIN]


def test_only_blocks_can_be_chosen_or_dragged(palette, qtbot, monkeypatch):
    added, dragged = [], []
    palette.chosen.connect(added.append)
    monkeypatch.setattr(
        QDrag, "exec", lambda drag, _: dragged.append(bytes(drag.mimeData().data(BLOCK_MIME)))
    )
    item = item_of(palette, GAIN)
    for one in (item.parent(), item):
        palette.tree.setCurrentItem(one)
        palette.tree.startDrag(COPY)
        qtbot.keyClick(palette.tree, Qt.Key.Key_Return)
        palette.tree.itemDoubleClicked.emit(one, 0)
    assert added == [GAIN, GAIN]
    assert dragged == [GAIN.encode()]


def test_disabled_plugins_are_listed_with_the_reason(qtbot):
    registry = load_library()
    error = MissingDependencyError("缺少 Python 套件「<b>foo</b>」", fix="安裝這個套件")
    registry.problems = (PluginProblem("工具：main", error),)
    palette = BlockPalette(registry)
    qtbot.addWidget(palette)
    assert "1 個外掛停用" in palette.details.toPlainText()
    group = palette._groups[-1]
    assert group.text(0) == "停用的外掛（1）"
    item = group.child(0)
    palette.tree.setCurrentItem(item)
    assert palette.details.toPlainText() == str(registry.problems[0])
    assert "<b>" not in item.toolTip(0)
    added = []
    palette.chosen.connect(added.append)
    palette.tree.choose(item)
    assert added == []
    palette.search_box.setText("gain")
    assert group.isHidden()
    palette.search_box.setText("foo")
    assert not group.isHidden() and palette.shown == []


# --- 拖放到畫布 ---


def test_dropping_places_the_block_under_the_mouse(view):
    model = view.canvas.diagram.model
    edits = []
    view.edited.connect(lambda: edits.append(len(model.nodes)))
    view.canvas.zoom_by(0.5)
    at = QPoint(212, 147)
    drop(view, at)
    (node,) = model.nodes
    assert node.type_id == GAIN and edits == [1]
    where = view.canvas.mapToScene(at)
    corner = model.position(node.id)
    assert corner.x % 10 == corner.y % 10 == 0
    assert abs(corner.x + 50 - where.x()) <= 5 and abs(corner.y + 30 - where.y()) <= 5
    item = view.canvas.diagram.blocks[node.id]
    assert (item.pos().x(), item.pos().y()) == corner
    drop(view, at + QPoint(150, 0), CLOCK)
    assert view.canvas.diagram.selection == [model.nodes[1].id]  # 只選取剛加入的
    assert view.canvas.zoom == pytest.approx(0.5)  # 畫面不跳動


def test_outline_shows_where_the_block_will_land(view):
    canvas = view.canvas
    background = canvas.viewport().grab().toImage()
    at = QPoint(203, 151)
    assert drag_event(view, QDragEnterEvent, QPoint(50, 50), mime())
    assert drag_event(view, QDragMoveEvent, at, mime())
    outlined = canvas.viewport().grab().toImage()
    changed = [
        (x, y)
        for x in range(outlined.width())
        for y in range(outlined.height())
        if outlined.pixel(x, y) != background.pixel(x, y)
    ]
    drop(view, at)
    (item,) = canvas.diagram.blocks.values()
    area = canvas.mapFromScene(item.mapToScene(item.body)).boundingRect()
    xs, ys = zip(*changed, strict=True)
    edges = (min(xs), min(ys), max(xs), max(ys))
    expected = (area.left(), area.top(), area.right(), area.bottom())
    assert np.allclose(edges, expected, atol=2)
    assert canvas._ghost is None


def test_leaving_removes_the_outline(view):
    assert drag_event(view, QDragEnterEvent, QPoint(50, 50), mime())
    assert view.canvas._ghost is not None
    QApplication.sendEvent(view.canvas.viewport(), QDragLeaveEvent())
    assert view.canvas._ghost is None


@pytest.mark.parametrize(
    "data",
    [mime("other.unknown"), mime("", BLOCK_MIME), mime(GAIN, "text/plain")],
    ids=["unknown", "empty", "text"],
)
def test_other_content_is_refused(view, data):
    for cls in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
        assert not drag_event(view, cls, QPoint(100, 100), data)
    assert view.canvas.diagram.model.nodes == ()


def test_nothing_can_be_added_without_a_model_or_while_running(view):
    model = view.canvas.diagram.model
    assert "執行中" not in view.hint.text()
    view.set_editable(False)
    assert "執行中不能修改" in view.hint.text()
    for cls in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
        assert not drag_event(view, cls, QPoint(100, 100), mime())
    view.palette_view.chosen.emit(GAIN)
    assert model.nodes == ()
    view.set_editable(True)
    assert "執行中" not in view.hint.text()
    view.set_model(None)
    assert not drag_event(view, QDropEvent, QPoint(100, 100), mime())
    view.palette_view.chosen.emit(GAIN)


def test_choosing_repeatedly_never_covers_other_blocks(view):
    model, canvas = view.canvas.diagram.model, view.canvas
    for type_id in (GAIN, SCOPE, "labcontrol.control.pid") * 5:
        view.palette_view.chosen.emit(type_id)
        item = canvas.diagram.blocks[model.nodes[-1].id]
        shown = canvas.mapFromScene(item.mapToScene(item.body)).boundingRect()
        assert canvas.viewport().rect().contains(shown)  # 一定看得到剛加入的模組
    items = list(canvas.diagram.blocks.values())
    assert len(items) == 15
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            assert not a.sceneBoundingRect().intersects(b.sceneBoundingRect())


def test_adding_during_a_move_cancels_the_move(view):
    diagram = view.canvas.diagram
    first = diagram.add_block(GAIN, QPointF(50, 30))
    diagram.press(first, QPointF(50, 30))
    diagram.drag_to(QPointF(150, 30), True)
    assert first.pos() == QPointF(100, 0)
    view.palette_view.chosen.emit(CLOCK)
    assert first.pos() == QPointF(0, 0)
    diagram.release()
    assert diagram.model.position(first.block_id) == (0, 0)


def test_resizing_after_adding_keeps_the_view(view):
    drop(view, QPoint(30, 40))
    before = view.canvas.mapToScene(QPoint(0, 0))
    view.resize(900, 600)
    QApplication.processEvents()
    assert view.canvas.mapToScene(QPoint(0, 0)) == before


def test_palette_can_be_hidden(view):
    before = view.canvas.width()
    view.palette_button.click()
    QApplication.processEvents()
    assert not view.palette_view.isVisible() and view.canvas.width() > before
    view.palette_button.click()
    assert view.palette_view.isVisible()


def test_crashing_plugin_block_is_reported(qtbot):
    class Broken(Block):
        spec = BlockSpec("other.broken", "壞掉的模組", "測試", "說明")

        def prepare(self):
            raise ZeroDivisionError("oops")

    registry = load_library()
    registry.register([Broken], "外掛")
    view = DiagramView(registry)
    qtbot.addWidget(view)
    view.set_model(Model(registry))
    failures = []
    view.failed.connect(lambda title, error: failures.append((title, str(error))))
    drop(view, QPoint(100, 100), "other.broken")
    qtbot.waitUntil(lambda: bool(failures))
    ((title, text),) = failures
    assert title == "無法加入模組" and "oops" in text and "修正方式" in text
    assert view.canvas.diagram.blocks == {}


# --- 主視窗 ---


def finish(window, qtbot):
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    window.run_model()
    qtbot.waitUntil(lambda: not window._timer.isActive(), timeout=20_000)
    assert window._execution.status.state is RunState.FINISHED


def test_adding_a_block_checks_the_model_again(window, qtbot):
    assert window.open_file(EXAMPLES / "rc_circuit.lcmodel")
    count = len(window._opened.model.nodes)
    finish(window, qtbot)
    window.diagram.palette_view.chosen.emit(CLOCK)  # 沒有輸入，模型仍可執行
    assert f"{count + 1} 個模組" in window.summary.text()
    assert "模組「時鐘」的埠「y」：輸出沒有使用" in window.messages.toPlainText()
    assert window.run_action.isEnabled()
    assert window._execution.status.state is RunState.IDLE  # 先前的結果已清除
    finish(window, qtbot)
    signals = window._execution.simulation.plan.signals
    clock = window._opened.model.nodes[-1].id
    index = [signal.ref.block_id for signal in signals].index(clock)
    stop = float(window._opened.settings.stop_time)
    assert window._execution.latest[1][index] == pytest.approx(stop)
    window.diagram.palette_view.chosen.emit(GAIN)  # 輸入沒有連接
    assert not window.run_action.isEnabled()
    assert "輸入沒有連接" in window.messages.toPlainText()
    assert window.open_file(EXAMPLES / "rc_circuit.lcmodel")
    assert len(window._opened.model.nodes) == count
    assert window.run_action.isEnabled()


def test_adding_is_disabled_until_the_run_stops(window, qtbot):
    window.open_file(EXAMPLES / "rc_circuit.lcmodel")
    model = window._opened.model
    count = len(model.nodes)
    window.endless_box.setChecked(True)
    window.run_model()
    window.diagram.palette_view.chosen.emit(CLOCK)
    window.pause_model()
    window.diagram.palette_view.chosen.emit(CLOCK)
    assert len(model.nodes) == count
    window.stop_model()
    qtbot.waitUntil(lambda: not window._timer.isActive(), timeout=20_000)
    window.diagram.palette_view.chosen.emit(CLOCK)
    assert len(model.nodes) == count + 1


def test_adjusted_parameters_and_panel_survive_adding_blocks(window, qtbot, tmp_path):
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "常數", {"value": 2.0})
    scope = model.add(SCOPE, "示波器")
    model.connect((source, "y"), (scope, "u1"))
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="0.1"))
    window.open_file(path)
    item = window.panel.panel.add("number", {}, ParamBinding(source, "value"))
    window._execution.tune(source, {"value": 7.0})
    window.panel.panel.sync()
    window.panel._show_adjusted()
    for _ in range(2):
        window.diagram.palette_view.chosen.emit(CLOCK)
        assert item.linked
        assert window._execution.params(source)["value"] == 7.0
        assert [a.current for a in window.panel.adjusted] == [7.0]
    window.diagram.palette_view.chosen.emit(GAIN)
    assert window._execution is None and not item.linked
    window.diagram.palette_view.chosen.emit(CLOCK)  # 無法執行時再次編輯，調整仍要保留
    gain = next(n.id for n in window._opened.model.nodes if n.type_id == GAIN)
    window._opened.model.connect((source, "y"), (gain, "u"))
    window._model_edited()
    assert window._execution.params(source)["value"] == 7.0
    assert item.linked
    window.panel._restore(window.panel.adjusted)
    window.diagram.palette_view.chosen.emit(CLOCK)
    assert window._execution.params(source)["value"] == 2.0  # 還原後不再套用先前的調整
    window._execution.tune(source, {"value": 7.0})
    window.panel._show_adjusted()
    window.diagram.palette_view.chosen.emit(GAIN)
    assert window._execution is None
    window.open_file(path)  # 重新開啟時回到檔案的值
    assert window._execution.params(source)["value"] == 2.0


def test_upgrade_notice_stays_after_editing(window):
    old = next((Path(__file__).parent / "data" / "models" / "v1").glob("*.lcmodel"))
    window.open_file(old)
    assert "已在記憶體中升級" in window.messages.toPlainText()
    window.diagram.palette_view.chosen.emit(CLOCK)
    assert "已在記憶體中升級" in window.messages.toPlainText()
    window.open_file(EXAMPLES / "rc_circuit.lcmodel")
    assert "已在記憶體中升級" not in window.messages.toPlainText()


def test_plugin_error_is_shown_by_the_window(window, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()) or 0)
    window.diagram.failed.emit("無法加入模組", MissingDependencyError("原因", fix="做法"))
    assert "原因" in shown[0]
