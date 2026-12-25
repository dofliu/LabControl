"""模型檢查的清單：列出的順序與個數，並由訊息跳到方塊圖中的模組。"""

import gc
import random
import weakref

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMessageBox
from test_subsystem import (
    CONSTANT,
    DELAY,
    GAIN,
    IN,
    LIBRARY,
    OUT,
    SCOPE,
    cascade,
    with_code,
)
from test_wiring import click, middle, port, press, release, wire
from test_wiring import move as move_mouse

from labcontrol.apps.checking import Notice, describe, describe_error, examine
from labcontrol.apps.levels import common_level
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.message_panel import MessagePanel

ERROR, WARNING, HINT = Severity.ERROR, Severity.WARNING, Severity.HINT
LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def panel(qtbot):
    panel = MessagePanel()
    qtbot.addWidget(panel)
    panel.resize(700, 300)
    panel.show()
    panel.jumps = []
    panel.located.connect(panel.jumps.append)
    return panel


def show(window, tmp_path, model, settings=None):
    save_model(tmp_path / "a.lcmodel", model, settings or SimulationSettings("rk4", "0.01", "4"))
    assert window.open_file(tmp_path / "a.lcmodel")


def click_item(qtbot, window, word):
    """以滑鼠點選含有 ``word`` 的唯一一項。"""
    messages = getattr(window, "messages", window)
    (row,) = [i for i, notice in enumerate(messages.notices) if word in notice.text]
    item = messages.list.item(row)
    messages.list.scrollToItem(item)
    at = messages.list.visualItemRect(item).center()
    qtbot.mouseClick(messages.list.viewport(), LEFT, pos=at)


def where(window):
    diagram = window.diagram.canvas.diagram
    return diagram.path, diagram.selection


def looped(*, open_input=True):
    """兩個子系統與一個增益繞成代數迴路；另有一個沒有接線的增益。"""
    inner = Model(LIBRARY)
    u, gain, y = inner.add(IN), inner.add(GAIN, "內"), inner.add(OUT)
    inner.connect((u, "y"), (gain, "u"))
    inner.connect((gain, "y"), (y, "u"))
    model = Model(LIBRARY)
    a, b = model.add_subsystem(inner, "左"), model.add_subsystem(inner, "右")
    c = model.add(GAIN, "外")
    model.connect((a, y), (b, u))
    model.connect((b, y), (c, "u"))
    model.connect((c, "y"), (a, u))
    if open_input:
        model.add(GAIN, "漏接")
    return model


# --- 檢查的內容 ---


def test_every_problem_names_its_block():
    model = cascade()
    inner = model.inner("b2")
    inner.disconnect(("b3", "u"))
    model.set_inner("b2", inner)
    notices = examine(model, SimulationSettings())
    assert [(n.severity, n.blocks) for n in notices] == [
        (WARNING, ("b2/b2",)),
        (ERROR, ("b2/b3",)),
    ]


def test_loops_variables_and_settings_are_listed_with_other_errors():
    """有漏接的輸入時不能編譯，仍要一次列出其他錯誤。"""
    model = looped()
    for _ in range(2):
        source, record = model.add(CONSTANT), model.add("labcontrol.output.to_workspace")
        model.connect((source, "y"), (record, "u"))
        model.set_params(record, {"variable": "同名"})
    wrong = SimulationSettings(step="0.3", stop_time="1")
    errors = [n for n in examine(model, wrong) if n.severity is ERROR]
    words = ["輸入沒有連接", "變數名稱「同名」", "代數迴路", "結束時間"]
    assert len(errors) == len(words)
    for word, error in zip(words, errors, strict=True):
        assert word in error.text
    assert errors[0].blocks == ("b4",) and errors[1].blocks == ("b8",)
    assert set(errors[2].blocks) == {"b1/b2", "b2/b2", "b3"} and len(errors[2].blocks) == 3
    assert errors[3].blocks == ()
    # 修正漏接之後，同一個迴路仍只列出一次。
    fixed = [n for n in examine(looped(open_input=False), SimulationSettings())]
    assert [n.blocks for n in fixed if "代數迴路" in n.text] == [errors[2].blocks]


def test_errors_without_a_path_are_found_by_name():
    model = cascade()
    error = LabControlError("原因", fix="方法", block="乙 › 增益")
    assert describe_error(model, error).blocks == ("b3/b3",)
    assert describe_error(model, LabControlError("原因", fix="方法")).blocks == ()
    gone = LabControlError("原因", fix="方法", block="沒有這個模組")
    assert describe_error(model, gone).blocks == ()


def test_sampling_problem_points_to_the_block():
    inner = Model(LIBRARY)
    source, delay = inner.add(CONSTANT), inner.add(DELAY, "延遲", {"period": 0.02})
    scope = inner.add(SCOPE)
    inner.connect((source, "y"), (delay, "u"))
    inner.connect((delay, "y"), (scope, "u1"))
    model = Model(LIBRARY)
    model.add_subsystem(inner, "取樣")
    (notice,) = examine(model, SimulationSettings("rk4", "0.05", "1"))
    assert "取樣週期 0.02 秒" in notice.text and notice.blocks == ("b1/b2",)


def test_common_level_matches_a_direct_search():
    source = random.Random(5)
    for _ in range(400):
        depth = source.randrange(1, 5)
        paths = [
            "/".join(f"b{source.randrange(1, 3)}" for _ in range(source.randrange(1, depth + 1)))
            for _ in range(source.randrange(1, 4))
        ]
        level, ids = common_level(paths)
        # 逐一嘗試每一層：能同時看見的最深一層。
        parts = [path.split("/") for path in paths]
        best = max(
            k for k in range(depth) if all(len(p) > k and p[:k] == parts[0][:k] for p in parts)
        )
        assert level == tuple(parts[0][:best])
        assert ids == list(dict.fromkeys(p[best] for p in parts))


# --- 清單 ---


def test_errors_come_first_and_are_counted(panel):
    panel.show_notices([])
    assert panel.text == "檢查完成，沒有發現問題" and not panel.next_button.isEnabled()
    notices = [
        Notice(HINT, "一"),
        Notice(WARNING, "二", ("b1",)),
        Notice(ERROR, "三", ("b2",)),
        Notice(WARNING, "四"),
        Notice(ERROR, "五"),
    ]
    panel.show_notices(notices, "不能執行")
    assert panel.text.split("\n") == [
        "2 個錯誤、2 個警告、1 個提示；不能執行",
        "[錯誤] 三",
        "[錯誤] 五",
        "[警告] 二",
        "[警告] 四",
        "[提示] 一",
    ]
    assert [panel.list.item(i).text() for i in range(5)] == panel.text.split("\n")[1:]
    assert panel.next_button.isEnabled() and panel.previous_button.isEnabled()
    panel.show_notices(notices[:1])
    assert panel.summary.text() == "1 個提示" and not panel.previous_button.isEnabled()


def test_only_located_messages_jump(panel, qtbot):
    panel.show_notices([Notice(ERROR, "甲", ("b1", "b2")), Notice(ERROR, "乙")])
    click_item(qtbot, panel, "乙")
    assert panel.jumps == []
    assert panel.list.viewport().cursor().shape() == Qt.CursorShape.ArrowCursor
    click_item(qtbot, panel, "甲")
    assert panel.jumps == [("b1", "b2")]
    for row, shape in ((0, Qt.CursorShape.PointingHandCursor), (1, Qt.CursorShape.ArrowCursor)):
        at = panel.list.visualItemRect(panel.list.item(row)).center()
        qtbot.mouseMove(panel.list.viewport(), at + QPoint(1, 0))
        qtbot.mouseMove(panel.list.viewport(), at)
        assert panel.list.viewport().cursor().shape() == shape
    # 方向鍵只移動選取，按 Enter 才跳。
    panel.show_notices([Notice(ERROR, "甲", ("b1",)), Notice(ERROR, "乙", ("b2",))])
    panel.jumps.clear()
    panel.list.setCurrentRow(0)
    qtbot.keyClick(panel.list, Qt.Key.Key_Down)
    assert panel.jumps == []
    qtbot.keyClick(panel.list, Qt.Key.Key_Return)
    assert panel.jumps == [("b2",)]


def test_next_and_previous_skip_and_wrap(panel):
    names = ["a", None, "b", None, "c"]
    panel.show_notices([Notice(ERROR, str(i), (n,) if n else ()) for i, n in enumerate(names)])
    for _ in range(4):
        panel.next_button.click()
    assert panel.jumps == [("a",), ("b",), ("c",), ("a",)]
    panel.jumps.clear()
    for _ in range(3):
        panel.previous_button.click()
    assert panel.jumps == [("c",), ("b",), ("a",)]


def test_going_on_after_the_current_problem_is_fixed(panel):
    notices = [Notice(ERROR, str(i), (f"b{i}",)) for i in range(5)]
    panel.show_notices(notices)
    for _ in range(3):
        panel.go_on()
    assert panel.jumps[-1] == ("b2",)
    del notices[2]
    panel.show_notices(notices)  # 修正了第 3 項
    assert panel.list.currentRow() == -1
    panel.go_on()
    assert panel.jumps[-1] == ("b3",)
    del notices[2]
    panel.show_notices(notices)
    panel.go_back()
    assert panel.jumps[-1] == ("b1",)
    # 目前的一項還在時，即使位置改變也維持選取。
    panel.show_notices([Notice(ERROR, "新的", ("b9",)), *notices])
    assert panel.list.currentRow() == 2
    panel.go_on()
    assert panel.jumps[-1] == ("b4",)


def test_unchanged_messages_keep_the_scroll_position(panel):
    notices = [Notice(ERROR, f"第 {i} 項", ("b1",)) for i in range(60)]
    panel.show_notices(notices)
    bar = panel.list.verticalScrollBar()
    panel.list.scrollToItem(panel.list.item(30))
    at = bar.value()
    assert at > 0
    first = panel.list.item(0)
    panel.show_notices(list(notices), "另一個結論")
    assert panel.list.item(0) is first and bar.value() == at
    assert panel.summary.text().endswith("另一個結論")
    panel.show_notices(notices[:-1])
    QGuiApplication.processEvents()
    assert bar.value() == at


def test_long_messages_wrap_when_narrow(panel, qtbot):
    panel.show_notices([Notice(ERROR, "很長的說明" * 60), Notice(ERROR, "短")])
    tall = panel.list.visualItemRect(panel.list.item(0)).height()
    short = panel.list.visualItemRect(panel.list.item(1)).height()
    assert tall > 3 * short
    panel.resize(350, 300)
    qtbot.waitUntil(lambda: panel.list.visualItemRect(panel.list.item(0)).height() > 1.5 * tall)
    assert panel.list.visualItemRect(panel.list.item(0)).width() <= panel.list.viewport().width()


def test_copying_messages(panel):
    panel.show_notices([Notice(ERROR, "甲\n修正方式：一"), Notice(HINT, "乙")])
    panel.list.setCurrentRow(0)
    panel.list.setFocus()
    panel.copy_action.trigger()
    assert QGuiApplication.clipboard().text() == "[錯誤] 甲\n修正方式：一"
    menu = panel.context_menu(panel.list.visualItemRect(panel.list.item(1)).center())
    assert menu.actions() == [panel.copy_action, panel.copy_all_action]
    blank = panel.context_menu(QPoint(10, panel.list.viewport().height() - 5))
    assert blank.actions() == [panel.copy_all_action]
    panel.copy_all_action.trigger()
    assert QGuiApplication.clipboard().text() == panel.text


# --- 主視窗 ---


def test_clicking_opens_the_level_and_selects_the_block(window, tmp_path, qtbot):
    model = cascade()
    inner = model.inner("b3")
    inner.disconnect(("b3", "u"))
    model.set_inner("b3", inner)
    model.add(GAIN, "外面")
    show(window, tmp_path, model)
    window.views.setCurrentWidget(window.waveform)
    click_item(qtbot, window, "「乙 › 增益」的埠「u」")
    assert window.views.currentWidget() is window.diagram
    assert where(window) == (("b3",), ["b3"])
    click_item(qtbot, window, "「外面」的埠「u」")
    assert where(window) == ((), ["b5"])  # 先前的選取取消
    assert not window._model_modified  # 跳過去不是編輯


def test_loop_selects_every_block_where_all_are_visible(window, tmp_path, qtbot):
    show(window, tmp_path, looped())
    window.diagram.canvas.diagram.open_level(("b1",))
    click_item(qtbot, window, "代數迴路")
    assert where(window) == ((), ["b1", "b2", "b3"])
    # 「漏接」有一個錯誤與一個警告，代數迴路排在兩者之間。
    window.activateWindow()
    qtbot.keyClick(window, Qt.Key.Key_F8, Qt.KeyboardModifier.ShiftModifier)
    assert where(window) == ((), ["b4"]) and window.messages.list.currentRow() == 0


def test_fixing_problems_one_after_another(window, tmp_path, qtbot):
    """F8 跳到問題，以滑鼠接線修正，再按 F8 到下一個，直到可以執行。"""
    model = Model(LIBRARY)
    model.add(CONSTANT, "來源")
    for name in ("一", "二", "三"):
        model.add(SCOPE, name)
    show(window, tmp_path, model)
    assert window.messages.summary.text().startswith("3 個錯誤、1 個警告；模型有錯誤")
    window.activateWindow()
    view = window.diagram
    for target in ("b2", "b3", "b4"):
        assert not window.run_action.isEnabled()
        qtbot.keyClick(window, Qt.Key.Key_F8)
        assert where(window) == ((), [target])
        wire(view, port(view, "b1", "y", output=True), port(view, target, "u1"))
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert window.run_action.isEnabled()
    qtbot.keyClick(window, Qt.Key.Key_F8)  # 沒有問題時不做任何事
    assert not window.messages.next_button.isEnabled()


def test_far_blocks_are_scrolled_into_view(window, tmp_path):
    model = Model(LIBRARY)
    near, far = model.add(GAIN, "近"), model.add(GAIN, "遠")
    model.place({near: (0, 0), far: (6000, 4000)})
    show(window, tmp_path, model)
    window.views.setCurrentWidget(window.diagram)
    canvas = window.diagram.canvas

    def visible_area():
        return canvas.mapToScene(canvas.viewport().rect()).boundingRect()

    canvas.zoom_by(1 / canvas.zoom)
    canvas.centerOn(0, 0)
    before = visible_area()
    canvas.reveal([near])
    assert visible_area() == before  # 已經看得見，畫面不動
    canvas.reveal([far])
    assert visible_area().contains(canvas.diagram.blocks[far].sceneBoundingRect())
    assert canvas.zoom == pytest.approx(1)
    canvas.reveal([near, far])  # 一個畫面放不下時縮小
    for block_id in (near, far):
        assert visible_area().contains(canvas.diagram.blocks[block_id].sceneBoundingRect())
    assert canvas.diagram.selection == [near, far]


def test_scrolling_works_before_the_diagram_was_ever_shown(window, tmp_path, qtbot):
    model = Model(LIBRARY)
    for i in range(40):
        model.add(GAIN, f"增益 {i}")
    model.place({f"b{i + 1}": (i * 1000, 0) for i in range(40)})
    show(window, tmp_path, model)
    window.views.setCurrentWidget(window.waveform)
    click_item(qtbot, window, "「增益 39」的埠「u」")
    canvas = window.diagram.canvas
    QGuiApplication.processEvents()
    area = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    assert area.contains(canvas.diagram.blocks["b40"].sceneBoundingRect())


def test_nothing_happens_while_dragging_and_deleted_blocks_are_explained(window, tmp_path):
    show(window, tmp_path, looped())
    window.views.setCurrentWidget(window.diagram)
    view, canvas = window.diagram, window.diagram.canvas
    canvas.fit()
    at = middle(view, "b4")
    press(view, at)
    move_mouse(view, at + QPoint(60, 40))
    assert canvas.diagram.moving
    canvas.reveal(["b1/b2"])
    assert canvas.diagram.path == () and canvas.diagram.moving
    release(view, at + QPoint(60, 40))
    click(view, middle(view, "b4"))
    canvas.reveal(["b99", "b1/b77"])
    assert where(window) == ((), ["b4"])
    canvas.reveal(["b99", "b1/b2"])
    assert where(window) == (("b1",), ["b2"])


def test_custom_code_can_be_located(window, tmp_path, qtbot):
    model, *_ = with_code()
    show(window, tmp_path, model)
    (code,) = window._opened.model.pending_code
    assert "[提示] 含有自訂程式碼" in window.messages.text
    click_item(qtbot, window, "含有自訂程式碼")
    level, ids = where(window)
    assert "/".join((*level, *ids)) == code and level


def test_error_while_running_can_be_located(window, tmp_path, qtbot):
    """指數發散：y' = 1000·y 超出浮點數的範圍後停止。"""
    inner = Model(LIBRARY)
    state = inner.add("labcontrol.continuous.integrator", "發散", {"initial_value": 1.0})
    gain, scope = inner.add(GAIN, None, {"gain": 1000.0}), inner.add(SCOPE)
    inner.connect((state, "y"), (gain, "u"))
    inner.connect((gain, "y"), (state, "u"))
    inner.connect((state, "y"), (scope, "u1"))
    model = Model(LIBRARY)
    model.add_subsystem(inner, "內層")
    show(window, tmp_path, model, SimulationSettings("rk4", "0.01", "100"))
    window.speed_box.setCurrentIndex(window.speed_box.count() - 1)
    window.run_action.trigger()
    qtbot.waitUntil(lambda: not window._timer.isActive(), timeout=20000)
    (error,) = [n for n in window.messages.notices if n.severity is ERROR]
    assert error.blocks and error.blocks[0].startswith("b1/")
    assert "模型有錯誤" not in window.messages.summary.text()  # 可以調整參數後再執行
    window.activateWindow()
    qtbot.keyClick(window, Qt.Key.Key_F8)
    assert where(window) == (("b1",), [error.blocks[0].split("/")[1]])


def test_closed_windows_are_released(qtbot, tmp_path, monkeypatch):
    """按鈕與選單不可讓關閉的視窗一直留在記憶體。"""
    monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
    window = MainWindow()
    show(window, tmp_path, looped())
    window.close()
    gone = weakref.ref(window)
    gc.disable()
    try:
        del window
        assert gone() is None
    finally:
        gc.enable()


def test_describe_keeps_the_text_of_the_problem():
    for problem in looped().check().problems:
        notice = describe(problem)
        assert notice.text == str(problem.error) and notice.blocks == (problem.block_id,)
