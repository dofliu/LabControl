"""工作區視窗中的線性系統：以鍵盤與滑鼠建立、檢視、修改、存檔，並在主控台取用。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLineEdit, QToolBar
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_ode_gui import fill_line
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401
from test_table_gui import during

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import (
    Form,
    LinearSystem,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.system_dialog import SystemDialog
from labcontrol.gui.workspace_window import WorkspaceWindow

MOTOR = NamedSystem("馬達", transfer_function([10], [0.5, 1]), "轉速對電壓")
WAVE = Variable("x", [1.0, 2.0], "V", [0.0, 1.0])


@pytest.fixture
def opened(qtbot):
    def make(**options):
        dialog = SystemDialog(**options)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitUntil(dialog.isActiveWindow)
        settled(qtbot, dialog)
        return dialog

    return make


def pick(qtbot, dialog, box, text):
    choose(qtbot, box, text)
    qtbot.waitUntil(lambda: not box.view().isVisible())
    settled(qtbot, dialog)


def write(qtbot, dialog, key, text):
    """以鍵盤輸入，取代原本的內容。"""
    field = dialog.fields[key]
    if isinstance(field, QLineEdit):
        fill_line(qtbot, dialog, field, text)
        return
    click(qtbot, field.viewport())
    field.selectAll()
    qtbot.keyClick(field, Qt.Key.Key_Delete)
    for i, line in enumerate(text.split("\n")):
        if i:
            qtbot.keyClick(field, Qt.Key.Key_Return)
        qtbot.keyClicks(field, line)
    settled(qtbot, dialog)


def fill_chinese(qtbot, dialog, line, text):
    """QTest 不能以按鍵輸入中文字，因此直接填入，再按 Enter。"""
    line.setText(text)
    qtbot.keyClick(line, Qt.Key.Key_Return)
    settled(qtbot, dialog)


def visible_fields(dialog):
    return {key for key, field in dialog.fields.items() if field.isVisible()}


def pages(window):
    tabs = window.tabs
    return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]


# --- 完整的流程 ---


def test_three_forms_are_typed_saved_and_used_in_the_console(
    qtbot,
    space,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """由空白的工作區開始，不寫程式建立三種系統；存檔再開啟後相同，並在主控台得到相同的結果。"""

    def polynomials(dialog):
        assert not dialog.add_button.isEnabled()
        assert "還沒有填寫分子" in dialog.message.text()
        write(qtbot, dialog, "numerator", "2")
        write(qtbot, dialog, "denominator", "1 2 5")
        found = rows(dialog)
        assert found[0][5] == "穩定" and found[1][:2] == ["穩態增益", "0.4"]
        assert found[2][:4] == ["極點", "-1 ± 2j", "2.23607", "0.447214"]
        click(qtbot, dialog.add_button)

    def roots(dialog):
        assert dialog.name.text() == "G_2"  # 不和已有的名稱重複
        pick(qtbot, dialog, dialog.kind, "零點與極點")
        pick(qtbot, dialog, dialog.time, "離散（z）")
        fill_line(qtbot, dialog, dialog.period, "0.1")
        write(qtbot, dialog, "zeros", "-0.5")
        write(qtbot, dialog, "poles", "0.8, 0.5")
        write(qtbot, dialog, "gain", "0.5")
        assert rows(dialog)[1][:2] == ["穩態增益", "7.5"]
        click(qtbot, dialog.add_button)

    def matrices(dialog):
        fill_chinese(qtbot, dialog, dialog.name, "雙輸入")
        pick(qtbot, dialog, dialog.kind, "狀態空間")
        write(qtbot, dialog, "a", "0 1\n-2 -3")
        write(qtbot, dialog, "b", "0 1\n1 0")
        write(qtbot, dialog, "c", "1 0")
        assert [r[1] for r in rows(dialog) if r[0] == "極點"] == ["-2", "-1"]
        assert [r[1] for r in rows(dialog) if r[0] == "穩態增益"] == ["0.5", "1.5"]
        click(qtbot, dialog.add_button)

    assert space.empty.isVisible()
    for act in (polynomials, roots, matrices):
        during(qtbot, space.system_action, act)
    expected = [
        transfer_function([2], [1, 2, 5]),
        zero_pole_gain([-0.5], [0.8, 0.5], 0.5, 0.1),
        state_space([[0, 1], [-2, -3]], [[0, 1], [1, 0]], [[1, 0]]),
    ]
    assert [s.name for s in space.workspace.systems] == ["G", "G_2", "雙輸入"]
    for wanted, item in zip(expected, space.workspace.systems, strict=True):
        same_system(wanted, item.system)

    path = tmp_path / "設計.lcwork"
    monkeypatch.setattr(space, "_choose_path", lambda *_: path)
    assert space.save_as() and not space.modified
    assert space.new() and len(space.workspace) == 0
    assert space.open_file(path)
    for wanted, item in zip(expected, space.workspace.systems, strict=True):
        same_system(wanted, item.system)

    # 送入主控台後直接交給分析的函式，結果取回工作區
    console = space.console
    space.console_action.setChecked(True)
    space.select({"G"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    code = "from labcontrol.analysis.interconnection import feedback; T = feedback(G)"
    qtbot.keyClicks(console.input, code)
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    items = []

    def listed():
        items[:] = [console.names.item(i) for i in range(console.names.count())]
        items[:] = [i for i in items if i.data(Qt.ItemDataRole.UserRole) == "T"]
        return not console.busy and bool(items)

    qtbot.waitUntil(listed, timeout=30_000)
    items[0].setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: "T" in space.workspace, timeout=30_000)
    closed = space.workspace["T"].system
    # 1 + G = 0：s² + 2 s + 7，極點是 -1 ± j√6
    assert np.allclose(closed.poles, [-1 - 6**0.5 * 1j, -1 + 6**0.5 * 1j])
    assert space.shown == []


def test_displayed_program_gives_the_same_system(qtbot, opened):
    dialog = opened(old=NamedSystem("print", zero_pole_gain([-1], [-2 + 1j, -2 - 1j], 0.1, 0.5)))
    found = {}
    exec(dialog.code.toPlainText().split("\nprint(")[0], found)
    same_system(dialog._old.system, found["print"])
    assert dialog.windowTitle() == "修改系統" and dialog.add_button.text() == "套用"


# --- 對話框 ---


def test_only_related_fields_are_shown(qtbot, opened):
    dialog = opened()
    assert visible_fields(dialog) == {"numerator", "denominator"}
    assert not dialog.period.isVisible() and not dialog.source.isVisible()
    pick(qtbot, dialog, dialog.kind, "零點與極點")
    assert visible_fields(dialog) == {"zeros", "poles", "gain"}
    pick(qtbot, dialog, dialog.kind, "狀態空間")
    assert visible_fields(dialog) == {"a", "b", "c", "d"}
    pick(qtbot, dialog, dialog.time, "離散（z）")
    assert dialog.period.isVisible()


def test_errors_clear_the_result(qtbot, opened):
    dialog = opened()
    write(qtbot, dialog, "numerator", "1")
    write(qtbot, dialog, "denominator", "1 1")
    assert dialog.add_button.isEnabled() and dialog.chart.items
    write(qtbot, dialog, "denominator", "1 a")
    assert "「a」不是數字" in dialog.message.text()
    assert not dialog.add_button.isEnabled() and not dialog.chart.items and rows(dialog) == []
    write(qtbot, dialog, "denominator", "1 0 0")
    assert "重複 2 次" in dialog.message.text()


def test_poles_are_crosses_and_zeros_are_dots(qtbot, opened):
    dialog = opened(old=NamedSystem("G", zero_pole_gain([-1], [-2, -3], 1)))
    view: ChartView = dialog.chart
    assert [item.opts["symbol"] for item in view.items] == ["x", "o", None]
    assert view.items[0].getData()[0].tolist() == [-3, -2]
    low, high = view.plot.getPlotItem().getViewBox().viewRange()[0]
    assert low < -3 and high > 0  # 邊緣的記號看得到全部


# --- 工作區視窗 ---


def test_pages_follow_the_selection(qtbot, space):  # noqa: F811
    space.add_variables((MOTOR, WAVE, NamedSystem("P", transfer_function([1], [1, 1]))))
    assert space.statusBar().currentMessage() == "已加入 1 個變數、2 個系統"
    space.select({"馬達"})
    assert pages(space) == ["系統"] and space.system_view.isVisible()
    assert space.system_view.title.text() == "馬達：連續系統，轉移函數，1 階"
    assert rows(space.system_view)[1][:2] == ["穩態增益", "10"]
    space.select({"x"})
    assert pages(space) == ["圖形", "數值"] and not space.system_view.chart.items
    space.select({"馬達", "x", "P"})
    assert pages(space) == ["圖形", "數值", "系統"]
    assert "另有 1 個" in space.system_view.note.text()
    assert space.values.title.text().startswith("x：")
    space.select(set())
    assert pages(space) == ["圖形", "數值"]


def test_gain_without_poles_has_no_chart(space):  # noqa: F811
    space.add_variables((NamedSystem("K", transfer_function([5], [2])), MOTOR))
    space.select({"K"})
    assert not space.system_view.chart.isVisible() and rows(space.system_view)[1][1] == "2.5"
    space.select({"馬達"})
    assert space.system_view.chart.isVisible()


def test_editing_keeps_exact_coefficients_and_can_be_undone(qtbot, space):  # noqa: F811
    system = transfer_function([0.1], [1 / 3, 1, 0.7])
    space.add_variables((NamedSystem("G", system), WAVE))
    space.select({"G"})

    def rename(dialog):
        assert dialog.fields["denominator"].text() == "0.3333333333333333  1  0.7"
        fill_line(qtbot, dialog, dialog.name, "x")  # 已經有這個變數
        fill_chinese(qtbot, dialog, dialog.note, "量測得到")
        click(qtbot, dialog.add_button)

    def another(dialog):
        assert dialog.note.text() == "量測得到"  # 先前填寫的內容還在
        fill_line(qtbot, dialog, dialog.name, "P")
        click(qtbot, dialog.add_button)

    failures = []

    def second():
        try:
            dialog = QApplication.activeModalWidget()
            settled(qtbot, dialog)
            another(dialog)
        except BaseException as error:
            failures.append(error)
            QApplication.activeModalWidget().reject()

    def first(dialog):
        rename(dialog)
        QTimer.singleShot(0, second)

    during(qtbot, space.edit_action, first)
    assert not failures
    assert len(space.shown) == 1 and "已經有變數「x」" in str(space.shown[0])
    assert [v.name for v in space.workspace] == ["P", "x"]  # 順序不變
    item = space.workspace["P"]
    assert item.system is system and item.note == "量測得到"
    space.undo()
    assert [v.name for v in space.workspace] == ["G", "x"]


def test_editing_the_coefficients(qtbot, space):  # noqa: F811
    space.add_variables((MOTOR,))
    space.select({"馬達"})

    def slower(dialog):
        write(qtbot, dialog, "denominator", "2 1")
        click(qtbot, dialog.add_button)

    during(qtbot, space.edit_action, slower)
    item = space.workspace["馬達"]
    assert item.system.poles.tolist() == [-0.5] and item.note == "轉速對電壓"
    assert item.system.form is Form.POLYNOMIALS


def test_double_click_and_delete(qtbot, space):  # noqa: F811
    space.add_variables((MOTOR, WAVE))
    place = space.table.visualItemRect(space.table.item(0, 0)).center()

    seen = []

    def close():
        dialog = QApplication.activeModalWidget()
        seen.append(type(dialog))
        dialog.reject()

    click_at(qtbot, space, place)
    QTimer.singleShot(0, close)
    qtbot.mouseDClick(space.table.viewport(), Qt.MouseButton.LeftButton, pos=place)
    assert seen == [SystemDialog]
    space.remove_action.trigger()
    assert [v.name for v in space.workspace] == ["x"]
    assert space.statusBar().currentMessage() == "已刪除 1 個系統，可以復原"


def click_at(qtbot, window, place):
    qtbot.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton, pos=place)


def test_systems_are_not_offered_to_the_analyses_of_variables(qtbot, space):  # noqa: F811
    """只有系統時說明需要變數；同時選取時，由變數開始。"""
    space.add_variables((MOTOR,))
    space.select({"馬達"})
    actions = (
        space.time_action,
        space.spectrum_action,
        space.filter_action,
        space.fit_action,
        space.table_action,
        space.linear_action,
        space.compare_action,
        space.positioning_action,
    )
    for count, action in enumerate(actions, 1):
        action.trigger()
        assert len(space.shown) == count and "沒有可以分析的變數" in str(space.shown[-1])
    space.add_variables(
        (Variable("A", np.eye(2)), Variable("y", np.sin(np.arange(50)), "V", np.arange(50.0)))
    )
    space.select({"馬達", "y", "A"})
    names = []

    def look(dialog):
        source = getattr(dialog, "source", None)
        if source is not None:
            names.append([source.itemText(i) for i in range(source.count())])
        dialog.reject()

    for action in (*actions, space.ode_action, space.optimize_action):
        during(qtbot, action, look)
    assert len(names) == 10 and all("馬達" not in every for every in names)


def test_emergency_stop_stays_visible_in_a_narrow_window(qtbot, errors):  # noqa: F811
    pressed = []
    window = WorkspaceWindow(lambda: None, lambda: pressed.append(1))
    qtbot.addWidget(window)
    window.show()
    control = next(b for b in window.findChildren(QToolBar) if b.windowTitle() == "控制")
    for number in range(10):  # 之後的項目會加入更多按鈕
        control.addAction(f"控制設計 {number}")
    window.resize(window.minimumSizeHint().width(), 400)
    qtbot.waitUntil(lambda: window.width() < 700)
    qtbot.wait(50)
    button = window.stop_button
    corner = button.mapTo(window, QPoint(button.width(), 0))
    assert button.isVisible() and corner.x() <= window.width()
    assert button.width() >= button.sizeHint().width()
    click(qtbot, button)
    assert pressed == [1]
    window.shut_down()


def test_gain_with_several_inputs_can_be_renamed(opened, qtbot):
    """沒有狀態的系統以 D 表示，A、B、C 空白。"""
    d = np.array([[1.0, 2.0], [3.0, -4.0]])
    empty = np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0))
    old = NamedSystem("K", LinearSystem(*empty, d, 0.1))
    dialog = opened(old=old)
    assert dialog.add_button.isEnabled()
    fill_chinese(qtbot, dialog, dialog.name, "混合")
    (found,) = dialog._outcome.variables
    assert found.name == "混合" and found.system is old.system
    write(qtbot, dialog, "d", "1 2; 3 5".replace("; ", "\n"))
    (found,) = dialog._outcome.variables
    assert found.system.d.tolist() == [[1, 2], [3, 5]] and found.system.order == 0
    names = {}
    exec(dialog.code.toPlainText(), names)
    same_system(names["混合"], found.system)
