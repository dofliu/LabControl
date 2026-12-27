"""工作區視窗：由模擬結果到存檔與重新開啟，修改、復原、繪圖與檢視數值，以及未儲存的提示。"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QStyleOptionViewItem
from test_main_window import errors, ramp, save, unlimited, wait_for  # noqa: F401

from labcontrol.analysis.workspace import Variable, Workspace
from labcontrol.analysis.workspacefile import load_workspace, save_workspace
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature
from labcontrol.engine.execution import RunState
from labcontrol.gui.file_prompts import FilePrompts
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.value_table import ValueModel
from labcontrol.gui.variable_dialog import VariableDialog
from labcontrol.gui.variable_plot import Line, thinned
from labcontrol.gui.workspace_window import WorkspaceWindow

Button = QMessageBox.StandardButton
T = np.linspace(0, 1, 11)


@pytest.fixture
def pressed():
    return []


@pytest.fixture
def space(qtbot, errors, pressed):  # noqa: F811
    window = WorkspaceWindow(lambda: None, lambda: pressed.append(True))
    window.shown = errors
    qtbot.addWidget(window)
    window.show()
    return window


@pytest.fixture
def main(qtbot, errors):  # noqa: F811
    window = MainWindow()
    window.shown = errors
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def asked(monkeypatch):
    """依序回答；記下問的內容。"""
    asked = SimpleNamespace(replies=[], seen=[])

    def reply(self, *args):
        asked.seen.append(args)
        return asked.replies.pop(0) if asked.replies else Button.Discard

    monkeypatch.setattr(FilePrompts, "_ask_to_save", reply)
    monkeypatch.setattr(WorkspaceWindow, "_ask_to_overwrite", reply)
    monkeypatch.setattr(FilePrompts, "_ask_to_replace", reply)
    return asked


def names(space):
    rows = range(space.table.rowCount())
    shown = [space.table.item(row, 0).text() for row in rows]
    assert shown == [v.name for v in space.workspace]
    return shown


def choose_paths(monkeypatch, path):
    def execute(dialog):
        dialog.selectFile(str(path))
        return QFileDialog.DialogCode.Accepted

    monkeypatch.setattr(QFileDialog, "exec", execute)


# --- 完整的流程 ---


def test_result_is_saved_and_reopened_with_the_same_curve(qtbot, main, tmp_path, monkeypatch):
    main.open_file(save(tmp_path / "a.lcmodel", ramp))
    main.workspace_action.trigger()
    space = main._workspace
    assert not space.result_action.isEnabled()  # 還沒執行
    unlimited(main)
    main.run_model()
    wait_for(qtbot, main, RunState.FINISHED)
    assert space.result_action.isEnabled()
    space.result_action.trigger()
    assert names(space) == ["示波器_積分"]
    (item,) = space.plot._items
    x, y = item.getData()
    assert y == pytest.approx(2 * x, abs=1e-12)  # 解析解 y = 2t
    assert (x[0], x[-1], len(x)) == (0.0, 1.0, 101)

    path = tmp_path / "結果.lcwork"
    choose_paths(monkeypatch, path)
    assert " *" in space.windowTitle()
    space.save_action.trigger()
    assert " *" not in space.windowTitle() and not space.save_action.isEnabled()
    space.new_action.trigger()
    assert names(space) == [] and space.empty.isVisible()
    assert space.open_file(path)
    space.select({"示波器_積分"})
    again = space.plot._items[0].getData()
    assert np.array_equal(again[0], x) and np.array_equal(again[1], y)
    assert main.shown == []


def test_result_disappears_when_the_model_is_edited(qtbot, main, tmp_path):
    main.open_file(save(tmp_path / "a.lcmodel", ramp))
    main.show_workspace()
    unlimited(main)
    main.run_model()
    wait_for(qtbot, main, RunState.FINISHED)
    block = main._opened.model.nodes[0]
    main.diagram.canvas.diagram.configure(block.id, "改名", block.params)
    assert not main._workspace.result_action.isEnabled()
    assert not main._workspace.take_result()


def test_model_without_records_is_explained(qtbot, main, tmp_path):
    main.open_file(
        save(tmp_path / "a.lcmodel", lambda m: m.add("labcontrol.sources.constant", "常數"))
    )
    main.show_workspace()
    unlimited(main)
    main.run_model()
    wait_for(qtbot, main, RunState.FINISHED)
    assert not main._workspace.take_result()
    assert "沒有記錄任何訊號" in main.shown[-1]


# --- 關閉 ---


def test_closing_the_window_keeps_variables_and_the_program_asks(main, asked):
    main.show_workspace()
    space = main._workspace
    space.add_variables((Variable("a", 1),))
    space.close()
    assert asked.seen == [] and names(space) == ["a"]
    asked.replies = [Button.Cancel]
    assert not main.close()
    assert asked.seen == [("工作區",)]
    assert main.isVisible() and space.isVisible()
    main.show_workspace()
    assert main._workspace is space
    assert main.close()
    assert not space.isVisible()


def test_saving_while_closing(main, asked, tmp_path, monkeypatch):
    main.show_workspace()
    main._workspace.add_variables((Variable("a", 1),))
    asked.replies = [Button.Save]
    choose_paths(monkeypatch, tmp_path / "x.lcwork")
    assert main.close()
    assert [v.name for v in load_workspace(tmp_path / "x.lcwork")] == ["a"]


def test_emergency_stop_works_in_this_window(qtbot, main):
    main.show_workspace()
    space = main._workspace
    space.activateWindow()
    qtbot.keyClick(space, Qt.Key.Key_F12)
    assert main.device_bar.stopped
    main.device_bar.reset()
    space.resize(space.minimumSizeHint())
    assert space.stop_button.isVisible()
    qtbot.mouseClick(space.stop_button, Qt.MouseButton.LeftButton)
    assert main.device_bar.stopped


def test_emergency_stop_key_belongs_to_this_window(qtbot, space, pressed):
    qtbot.keyClick(space.table, Qt.Key.Key_F12)  # 沒有主視窗，因此一定是這個視窗的快速鍵
    assert pressed == [True]


# --- 修改與復原 ---


def test_undo_returns_to_the_saved_state(space, tmp_path, monkeypatch):
    space.add_variables((Variable("a", 1), Variable("b", [1, 2])))
    choose_paths(monkeypatch, tmp_path / "x.lcwork")
    space.save_action.trigger()
    space.select({"a"})
    space.remove_action.trigger()
    assert names(space) == ["b"] and space.modified
    space.undo_action.trigger()
    assert names(space) == ["a", "b"] and not space.modified
    space.redo_action.trigger()
    assert names(space) == ["b"] and not space.redo_action.isEnabled()
    space.undo_action.trigger()
    space.add_variables((Variable("c", 1),))
    assert not space.redo_action.isEnabled()  # 重做會蓋掉新的修改


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (Button.Yes, {"a": 5.0, "a_2": 2.0, "c": 6.0}),
        (Button.No, {"a": 1.0, "a_2": 2.0, "a_3": 5.0, "c": 6.0}),
        (Button.Cancel, {"a": 1.0, "a_2": 2.0}),
    ],
)
def test_repeated_names(space, asked, reply, expected):
    space.add_variables((Variable("a", 1), Variable("a_2", 2)))
    asked.replies = [reply]
    space.add_variables((Variable("a", 5), Variable("c", 6)))
    assert asked.seen == [(["a"],)]
    assert {v.name: v.values.item() for v in space.workspace} == expected


def test_new_names_do_not_collide_with_each_other(space, asked):
    space.add_variables((Variable("a", 1), Variable("a_", 2)))
    asked.replies = [Button.No]
    space.add_variables((Variable("a", 3), Variable("a_", 4), Variable("a_2", 5)))
    assert names(space) == ["a", "a_", "a_3", "a_4", "a_2"]


def change(space, monkeypatch, **fields):
    """在對話框填寫後按「套用」；回傳沒有套用時的錯誤。"""
    seen = []

    def execute(dialog):
        for name, value in fields.items():
            field = getattr(dialog, name)
            if hasattr(field, "findData"):
                field.setCurrentIndex(field.findData(value))
            else:
                field.clear()
                field.insert(value)  # 和鍵盤輸入相同，會送出 textEdited
                field.textEdited.emit(value)
        dialog.apply_button.click()
        seen.append(dialog.message.text())
        assert dialog.result() == (0 if seen[-1] else 1)

    monkeypatch.setattr(VariableDialog, "exec", execute)
    space.edit_action.trigger()
    return seen[0]


def test_editing_a_unit_asks_whether_to_convert(space, monkeypatch):
    space.add_variables((Variable("w", [10.0, 20.0], "rad/s"),))
    space._saved = tuple(space.workspace)  # 視為已存檔，個數相同時也要發現改變
    assert "還沒有選擇數值是否換算" in change(space, monkeypatch, unit="rpm")
    assert change(space, monkeypatch, unit="rpm", how="convert", name="轉速", note="新") == ""
    (w,) = space.workspace
    assert (w.name, w.unit, w.note) == ("轉速", "rpm", "新")
    assert space.modified
    assert w.values == pytest.approx(np.array([10, 20]) * 30 / np.pi)
    assert space.selected() == [w]
    assert change(space, monkeypatch, unit="Hz", how="relabel") == ""
    assert np.array_equal(space.workspace["轉速"].values, w.values)
    assert "不能換算" in change(space, monkeypatch, unit="V", how="convert")
    assert change(space, monkeypatch, unit="") == ""
    assert space.workspace["轉速"].unit is None


def test_temperature_must_be_chosen(space, monkeypatch):
    space.add_variables((Variable("T", [25.0]),))
    assert "溫度或溫差" in change(space, monkeypatch, unit="degC")
    assert change(space, monkeypatch, unit="degC", temperature=Temperature.ABSOLUTE) == ""
    assert space.table.item(0, 2).text() == "degC（溫度）"
    assert change(space, monkeypatch, unit="K", how="convert") == ""
    assert space.workspace["T"].values.tolist() == [298.15]


def test_name_that_exists_is_refused_and_nothing_changes(space, monkeypatch):
    space.add_variables((Variable("a", 1), Variable("b", 2)))
    before = tuple(space.workspace)
    space.select({"a"})
    assert "已經有變數" in change(space, monkeypatch, name="b")
    assert "不能當成變數名稱" in change(space, monkeypatch, name="1x")
    assert tuple(space.workspace) == before


# --- 檔案 ---


def test_damaged_file_keeps_the_variables_without_asking(space, asked, tmp_path):
    space.add_variables((Variable("a", 1),))
    path = tmp_path / "壞.lcwork"
    path.write_bytes(b"PK\x03\x04")
    assert not space.open_file(path)
    assert names(space) == ["a"] and asked.seen == []
    assert "壞.lcwork" in space.shown[-1]


def test_file_changed_by_others_is_not_replaced_silently(space, asked, tmp_path):
    path = tmp_path / "x.lcwork"
    save_workspace(path, Workspace([Variable("a", 1)]))
    space.open_file(path)
    save_workspace(path, Workspace([Variable("別人", 2)]))
    space.add_variables((Variable("b", 1),))
    asked.replies = [False]
    assert not space.save()
    assert [v.name for v in load_workspace(path)] == ["別人"]
    asked.replies = [True]
    assert space.save()
    assert [v.name for v in load_workspace(path)] == ["a", "b"]


# --- 圖形 ---


def test_program_selection_does_not_depend_on_held_keys(qtbot, space):
    qtbot.mousePress(space.tabs, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier)
    assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.ShiftModifier
    space.add_variables(tuple(Variable(name, [1, 2]) for name in "abcd"))
    space.select({"a", "c"})
    assert [v.name for v in space.selected()] == ["a", "c"]
    qtbot.mouseRelease(space.tabs, Qt.MouseButton.LeftButton)


def test_selection_axis_and_line_style(space):
    space.add_variables(
        (
            Variable("x", np.cos(T), "m", T),
            Variable("y", np.sin(T), "V", T),
            Variable("s", [0, 1] * 5 + [0], time=T, enum=EnumSpec("e", {0: "關", 1: "開"})),
        )
    )
    plot = space.plot
    model = space.table.selectionModel()
    flags = QItemSelectionModel.SelectionFlag
    model.select(space.table.model().index(0, 0), flags.ClearAndSelect | flags.Rows)
    model.select(space.table.model().index(1, 0), flags.Select | flags.Rows)
    assert [c.name for c in plot._curves] == ["x", "y"]
    left = plot.plot.getPlotItem().getAxis("left")
    assert left.labelText == "單位不同，見下表"
    plot.legend.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert left.labelText == "數值 (V)" and not plot._items[0].isVisible()
    assert [plot.legend.item(1, c).text() for c in (1, 2)] == ["0", f"{np.sin(1):.6g}"]

    space.select({"y"})
    plot.axis_box.setCurrentIndex(plot.axis_box.findText("x"))
    x, y = plot._items[0].getData()
    assert np.array_equal(x, np.cos(T)) and np.array_equal(y, np.sin(T))
    space.select({"s"})
    assert plot.axis_box.currentText() == "x"  # 換變數時沿用橫軸
    plot.axis_box.setCurrentIndex(0)
    x, y = plot._items[0].getData()  # 列舉不連成斜線
    assert np.all((np.diff(x) == 0) | (np.diff(y) == 0))
    plot.line_box.setCurrentIndex(plot.line_box.findData(Line.POINTS))
    assert np.array_equal(plot._items[0].getData()[0], T)


def test_name_column_fits_the_names_until_dragged(space):
    """分析結果的開頭相同，截斷後會分不出是哪一個。"""
    table = space.table
    space.add_variables((Variable("甲", 1),))
    narrow = table.columnWidth(0)
    space.add_variables((Variable("電壓_重取樣_單一讀值下限", 1),))
    assert narrow < table.sizeHintForColumn(0) <= table.columnWidth(0)
    space.add_variables((Variable("很長的名稱" * 20, 1),))
    assert table.columnWidth(0) == 220
    option = QStyleOptionViewItem()
    table.itemDelegateForColumn(0).initStyleOption(option, table.model().index(2, 0))
    assert option.textElideMode is Qt.TextElideMode.ElideMiddle
    space.undo()
    space.undo()
    assert table.columnWidth(0) == narrow
    table.setColumnWidth(0, 150)  # 使用者拖曳
    space.add_variables((Variable("很長的名稱" * 20, 1),))
    assert table.columnWidth(0) == 150


def test_names_from_files_are_not_treated_as_html(space):
    space.add_variables((Variable("a", [1, 2], note="<img src=x>&"),))
    assert space.table.item(0, 3).toolTip() == "&lt;img src=x>&amp;"


def test_infinite_and_missing_values_do_not_break_the_plot(space):
    values = np.where(T == 0.5, np.inf, np.where(T == T[3], np.nan, T))
    space.add_variables((Variable("v", values, time=T), Variable("n", np.full(11, np.nan), time=T)))
    y = space.plot._items[0].getData()[1]
    assert np.isnan(y[[3, 5]]).all() and np.isfinite(np.delete(y, [3, 5])).all()
    assert space.plot.legend.item(1, 1).text() == ""


def test_thinned_keeps_extremes_and_order():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, 100_010))
    x[77], y[50_000], x[100_009], y[5] = 99, -99, -88, np.nan
    a, b = thinned(x, y)
    assert len(a) <= 20_010
    ok = np.isfinite(y)
    assert (a.min(), a.max(), b.min(), b.max()) == (-88, 99, -99, y[ok].max())
    position = {pair: i for i, pair in enumerate(zip(x.tolist(), y.tolist(), strict=True))}
    found = [position[pair] for pair in zip(a.tolist(), b.tolist(), strict=True)]
    assert found == sorted(set(found))  # 都是原有的點，先後不變
    few = thinned(np.array([1.0, np.nan]), np.array([2.0, 3.0]))
    assert np.isnan(few).tolist() == [[False, True], [False, True]]


# --- 數值 ---


def cells(variable):
    model = ValueModel()
    model.show(variable)
    rows, columns = model.rowCount(), model.columnCount()
    horizontal = Qt.Orientation.Horizontal
    return (
        [model.headerData(c, horizontal) for c in range(columns)],
        [[model.data(model.index(r, c)) for c in range(columns)] for r in range(rows)],
    )


@pytest.mark.parametrize(
    ("variable", "titles", "rows"),
    [
        (Variable("a", 1.5), ["值"], [["1.5"]]),
        (Variable("a", [True, False]), ["值"], [["真"], ["假"]]),
        (Variable("a", [[1, 2], [3, np.nan]]), ["1", "2"], [["1", "2"], ["3", "nan"]]),
        (Variable("a", [1 - 2j, 3 + 4j]), ["值"], [["1-2j"], ["3+4j"]]),
        (Variable("a", [7, 8], time=[0, 0.5]), ["時間 (s)", "值"], [["0", "7"], ["0.5", "8"]]),
        (
            Variable("a", [[[1, 2], [3, 4]]], time=[0]),
            ["時間 (s)", "1,1", "1,2", "2,1", "2,2"],
            [["0", "1", "2", "3", "4"]],
        ),
        (Variable("a", [1], enum=EnumSpec("e", {1: "開"})), ["值"], [["開"]]),
        (Variable("a", []), ["值"], []),
    ],
)
def test_value_table(variable, titles, rows):
    assert cells(variable) == (titles, rows)


def test_wide_data_is_limited_and_explained(space):
    space.add_variables((Variable("寬", np.zeros((2, 1500))), Variable("z", 1)))
    assert space.values.model.columnCount() == 1000
    assert "500 欄" in space.values.note.text()
    assert "另有 1 個" in space.values.note.text()
