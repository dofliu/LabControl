"""匯入精靈：預覽、格式與各欄的設定、時間的處理、有問題的行，以及加入工作區與畫圖。"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QMessageBox, QStyleOptionViewItem
from test_main_window import errors  # noqa: F401

from labcontrol.analysis.importing import BadData, Backward, FieldKind, Repeated
from labcontrol.core.units import Temperature
from labcontrol.gui import import_dialog, workspace_window
from labcontrol.gui.import_dialog import ImportDialog
from labcontrol.gui.import_tables import FieldModel, PreviewModel
from labcontrol.gui.workspace_window import WorkspaceWindow

Button = QMessageBox.StandardButton
Role = Qt.ItemDataRole
USE, TITLE, NAME, KIND, UNIT, TEMPERATURE = range(6)

# 第 5 行缺值、第 7 行少一欄、第 9 行時間倒退、第 11 行不是數值。
MESSY = """儀器,溫度記錄器
時間(毫秒),溫度(°C),狀態
0,20.0,加熱
100,20.5,加熱
200,-,加熱
300,21.5,加熱
400,22
500,22.5,保溫
250,99,保溫
600,23.0,保溫
700,壞,保溫
"""


@pytest.fixture
def opened(qtbot, tmp_path):
    def make(content, name="量測.csv", encoding="utf-8", settle=True):
        path = tmp_path / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode(encoding))
        dialog = ImportDialog(path)
        qtbot.addWidget(dialog)
        dialog.show()
        if settle:
            settled(qtbot, dialog)
        return dialog

    return make


@pytest.fixture
def space(qtbot, errors):  # noqa: F811
    window = WorkspaceWindow(lambda: None, lambda: None)
    window.shown = errors
    qtbot.addWidget(window)
    window.show()
    return window


def settled(qtbot, dialog):
    qtbot.waitUntil(lambda: dialog._job is None, timeout=10_000)


def details(dialog):
    return [dialog.details.item(i).text() for i in range(dialog.details.count())]


def edit(dialog, row, column, value, role=Role.EditRole):
    return dialog.columns.setData(dialog.columns.index(row, column), value, role)


def shown(dialog, row, column):
    return dialog.columns.index(row, column).data()


def choose(box: QComboBox, value):
    """和使用者由選單選擇相同；``activated`` 只有使用者操作時才發出。"""
    index = box.findData(value)
    assert index >= 0
    box.setCurrentIndex(index)
    box.activated.emit(index)


def type_text(line, text):
    line.setFocus()
    line.selectAll()
    line.insert(text)  # keyClicks 不能輸入中文
    line.editingFinished.emit()


# --- 驗收：不寫程式匯入 Big5、缺值與時間倒退的檔案並畫圖 ---


def test_messy_big5_file_is_imported_and_plotted(qtbot, space, tmp_path, monkeypatch):
    path = tmp_path / "量測.csv"
    path.write_bytes(MESSY.encode("cp950"))
    steps = []

    def operate(dialog):
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        assert dialog.encoding.currentData() == "cp950"
        assert (dialog.header_line.value(), dialog.data_line.value()) == (2, 3)
        assert "溫度的種類" in dialog.message.text()
        steps.append("溫度")
        edit(dialog, 1, TEMPERATURE, Temperature.ABSOLUTE)
        settled(qtbot, dialog)
        assert details(dialog) == [
            "第 7 行有 2 欄，應為 3 欄：400,22",
            "第 11 行的「溫度(°C)」：「壞」不是數值",
        ]
        assert not dialog.import_button.isEnabled()
        steps.append("錯誤的行")
        choose(dialog.bad, BadData.SKIP)
        settled(qtbot, dialog)
        assert details(dialog) == ["第 9 行的時間早於前面的資料"]
        steps.append("倒退")
        choose(dialog.backward, Backward.DROP)
        settled(qtbot, dialog)
        assert dialog.import_button.isEnabled()
        assert "7 筆，由 0 到 0.7 秒" in dialog.message.text()
        assert any("第 7 行" in x for x in details(dialog))
        qtbot.mouseClick(dialog.import_button, Qt.MouseButton.LeftButton)
        return dialog.result()

    monkeypatch.setattr(ImportDialog, "exec", operate)
    assert space.import_file(path)
    assert steps == ["溫度", "錯誤的行", "倒退"]
    temperature, state = space.workspace
    assert (temperature.name, temperature.unit) == ("溫度", "°C")
    assert temperature.temperature is Temperature.ABSOLUTE
    np.testing.assert_allclose(temperature.time, [0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7], rtol=1e-15)
    np.testing.assert_array_equal(temperature.values, [20, 20.5, np.nan, 21.5, 22.5, 23, np.nan])
    assert [state.enum.members[x] for x in state.values.tolist()] == ["加熱"] * 4 + ["保溫"] * 3
    assert space.modified
    space.select({"溫度"})
    (item,) = space.plot._items
    x, y = item.getData()
    np.testing.assert_allclose(x, temperature.time)
    np.testing.assert_array_equal(y, temperature.values)
    space.undo()
    assert len(space.workspace) == 0


# --- 預覽與問題 ---


def test_preview_uses_line_numbers_and_marks_problems(qtbot, opened):
    dialog = opened(MESSY)
    edit(dialog, 1, TEMPERATURE, Temperature.ABSOLUTE)
    settled(qtbot, dialog)
    model = dialog.preview
    heads = [model.headerData(r, Qt.Orientation.Vertical) for r in range(model.rowCount())]
    assert heads == ["3", "4", "5", "6", "8", "9", "10", "11"]  # 第 7 行沒有收入表格
    assert model.headerData(1, Qt.Orientation.Horizontal) == "溫度(°C)"
    colored = [
        heads[r]
        for r in range(model.rowCount())
        if model.index(r, 0).data(Role.ForegroundRole) is not None
    ]
    assert colored == ["11"]

    def selected():
        return [heads[i.row()] for i in dialog.preview_view.selectionModel().selectedRows()]

    dialog.details.itemClicked.emit(dialog.details.item(1))
    assert selected() == ["11"]
    dialog.details.itemClicked.emit(dialog.details.item(0))
    assert selected() == ["8"]  # 第 7 行之後的一列


def test_notes_are_not_links_and_long_lists_are_cut(qtbot, opened, monkeypatch):
    monkeypatch.setattr(import_dialog, "_LISTED", 2)
    dialog = opened("t [s],x\n0,1\n1,a\n2,b\n3,c\n4,5\n")
    assert details(dialog)[-1] == "另有 1 處沒有列出" and len(details(dialog)) == 3
    dialog._go_to(dialog.details.item(2))
    assert not dialog.preview_view.selectionModel().hasSelection()


def test_empty_preview_has_no_row():
    assert PreviewModel().row_of(3) == -1


# --- 格式 ---


def test_wrong_encoding_is_corrected(qtbot, opened):
    dialog = opened("t [s],größe\n0,1\n1,2\n", encoding="cp1252")
    choose(dialog.encoding, "cp1252")
    settled(qtbot, dialog)
    assert shown(dialog, 1, TITLE) == "größe"
    assert dialog.import_button.isEnabled()
    dialog.detect_button.click()
    settled(qtbot, dialog)
    assert dialog.encoding.currentData() != "cp1252"


def test_changing_the_delimiter_finds_the_lines_again(qtbot, opened):
    dialog = opened("說明\nt [s];x\n0,0;1,5\n0,1;2,5\n")
    assert dialog.delimiter.currentData() == ";" and dialog.decimal.currentData() == ","
    assert any("小數點推測為逗號" in x for x in details(dialog))
    choose(dialog.decimal, ".")
    settled(qtbot, dialog)
    assert dialog.decimal.currentData() == "."
    choose(dialog.delimiter, "|")  # 不改回推測的結果
    settled(qtbot, dialog)
    assert dialog.delimiter.currentData() == "|"


def test_invalid_line_numbers_are_explained_and_recover(qtbot, opened):
    dialog = opened("t [s],x\n0,1\n1,2\n2,3\n")
    edit(dialog, 1, NAME, "位置")
    settled(qtbot, dialog)
    dialog.data_line.setValue(1)
    settled(qtbot, dialog)
    assert "行號順序不正確" in dialog.message.text()
    assert not dialog.import_button.isEnabled() and not dialog.column_view.isEnabled()
    dialog.data_line.setValue(3)
    settled(qtbot, dialog)
    assert dialog.import_button.isEnabled() and dialog.column_view.isEnabled()
    dialog.accept()
    (x,) = dialog.variables
    assert (x.name, x.values.tolist(), x.time.tolist()) == ("位置", [2, 3], [1, 2])


def test_unit_line_updates_the_time_unit_but_keeps_other_choices(qtbot, opened):
    dialog = opened("t,x\nms,V\n0,1\n1,2\n")
    assert dialog.unit_line.value() == 2 and dialog.time_unit.text() == "ms"
    edit(dialog, 1, USE, Qt.CheckState.Checked.value, Role.CheckStateRole)
    dialog.unit_line.setValue(0)
    settled(qtbot, dialog)
    assert dialog.time_unit.text() == "" and "沒有單位" in dialog.message.text()
    type_text(dialog.time_unit, "毫秒")
    settled(qtbot, dialog)
    dialog.data_line.setValue(4)
    settled(qtbot, dialog)
    assert dialog.time_unit.text() == "毫秒"  # 檔案的單位沒有改變，保留輸入的內容
    dialog.accept()
    assert dialog.variables[0].time.tolist() == [0.001]


def test_format_is_shown_when_the_content_cannot_be_split(qtbot, opened):
    dialog = opened('t [s];x\n0;1\n1;"2\n2;3\n')
    assert "雙引號" in dialog.message.text()
    assert dialog.delimiter.currentData() == ";"
    assert details(dialog)[0].startswith("第 3 行")
    assert not dialog.import_button.isEnabled()


# --- 各欄 ---


def test_fields_are_edited(qtbot, opened):
    dialog = opened("t [s],a,b,說明\n0,1,0,甲\n1,2,1,乙\n")
    edit(dialog, 1, NAME, "電壓")
    edit(dialog, 1, UNIT, "伏特")
    edit(dialog, 2, KIND, FieldKind.BOOLEAN)
    edit(dialog, 3, USE, Qt.CheckState.Unchecked.value, Role.CheckStateRole)
    settled(qtbot, dialog)
    dialog.accept()
    voltage, switch = dialog.variables
    assert (voltage.name, voltage.unit) == ("電壓", "V")
    assert switch.values.tolist() == [False, True] and switch.values.dtype == bool


@pytest.mark.parametrize(
    ("column", "value", "part"),
    [(NAME, "b", "變數名稱都是「b」"), (NAME, "1a", "1a"), (UNIT, "不是單位", "不是單位")],
)
def test_wrong_fields_are_explained(qtbot, opened, column, value, part):
    dialog = opened("t [s],a,b\n0,1,2\n1,2,3\n")
    edit(dialog, 1, column, value)
    settled(qtbot, dialog)
    assert part in dialog.message.text() and not dialog.import_button.isEnabled()
    assert dialog.columns.fields[1] in dialog.columns.selected  # 沒有丟掉輸入的內容


def test_nothing_selected(qtbot, opened):
    dialog = opened("t [s],a\n0,1\n1,2\n")
    edit(dialog, 1, USE, Qt.CheckState.Unchecked.value, Role.CheckStateRole)
    settled(qtbot, dialog)
    assert "沒有選擇要匯入的欄" in dialog.message.text()
    dialog.accept()
    assert dialog.variables == () and dialog.isVisible()


def test_changing_the_kind_or_unit_removes_what_no_longer_applies(qtbot, opened):
    dialog = opened("t [s],a [V],T [K]\n0,1,2\n1,0,3\n")
    edit(dialog, 2, TEMPERATURE, Temperature.ABSOLUTE)
    edit(dialog, 1, KIND, FieldKind.BOOLEAN)
    edit(dialog, 2, UNIT, "Pa")
    settled(qtbot, dialog)
    dialog.accept()
    switch, pressure = dialog.variables
    assert (switch.unit, switch.values.tolist()) == (None, [True, False])
    assert (pressure.unit, pressure.temperature) == ("Pa", None)


def test_which_cells_can_be_edited(opened):
    dialog = opened("t [s],T [K],mode,time2\n0,1,a,10:00:00\n1,2,b,10:00:01\n")
    model: FieldModel = dialog.columns

    def editable(row):
        flag = Qt.ItemFlag.ItemIsEditable
        return [c for c in range(6) if model.flags(model.index(row, c)) & flag]

    assert editable(0) == []  # 時間欄
    assert editable(1) == [NAME, KIND, UNIT, TEMPERATURE]
    assert editable(2) == [NAME, KIND]
    assert model.used == (True, True, True, False)  # 時刻不能放進工作區
    assert shown(dialog, 1, TEMPERATURE) == "請選擇"
    edit(dialog, 1, UNIT, "V")
    assert shown(dialog, 1, TEMPERATURE) is None


def test_choices_are_made_with_a_menu(qtbot, opened):
    dialog = opened("t [s],T [K]\n0,1\n1,2\n")
    view, index = dialog.column_view, dialog.columns.index(1, TEMPERATURE)
    editor = view.itemDelegate().createEditor(view, QStyleOptionViewItem(), index)
    qtbot.addWidget(editor)
    view.itemDelegate().setEditorData(editor, index)
    assert editor.currentText() == "請選擇"
    editor.setCurrentText("溫差")
    view.itemDelegate().setModelData(editor, dialog.columns, index)
    settled(qtbot, dialog)
    dialog.accept()
    assert dialog.variables[0].temperature is Temperature.DIFFERENCE


# --- 時間 ---


def test_time_choices(qtbot, opened):
    dialog = opened("t,x\n5,1\n5,2\n6,3\n")
    type_text(dialog.time_unit, "min")
    choose(dialog.repeated, Repeated.LAST)
    dialog.from_zero.click()
    settled(qtbot, dialog)
    dialog.accept()
    (x,) = dialog.variables
    assert (x.time.tolist(), x.values.tolist()) == ([0, 60], [2, 3])


def test_clock_needs_no_unit(qtbot, opened):
    dialog = opened("時刻,x\n10:00:00,1\n10:00:01.5,2\n")
    assert not dialog.time_unit.isEnabled() and dialog.from_zero.isChecked()
    dialog.accept()
    assert dialog.variables[0].time.tolist() == [0, 1.5]


def test_without_time_every_column_is_an_array(qtbot, opened):
    dialog = opened("t [s],x\n0,1\n1,2\n")
    choose(dialog.time, None)
    settled(qtbot, dialog)
    assert "沒有時間" in dialog.message.text() and not dialog.backward.isEnabled()
    dialog.accept()
    assert [(v.name, v.time) for v in dialog.variables] == [("t", None), ("x", None)]


@pytest.mark.parametrize("column", [0, 1])
def test_time_with_a_repeated_title(qtbot, opened, column):
    """變數名稱 x_2 同時是另一欄的標題，不可選錯。"""
    other = [[9, 10], [0, 1]][column == 0]
    dialog = opened("x,x,x_2\n9,0,5\n10,1,6\n")
    choose(dialog.time, column)
    type_text(dialog.time_unit, "s")
    settled(qtbot, dialog)
    dialog.data_line.setValue(3)  # 重新讀取後仍是同一欄
    settled(qtbot, dialog)
    dialog.data_line.setValue(2)
    settled(qtbot, dialog)
    dialog.accept()
    assert [v.values.tolist() for v in dialog.variables] == [other, [5, 6]]
    assert dialog.variables[0].time.tolist() == [[9, 10], [0, 1]][column]


def test_missing_text(qtbot, opened):
    dialog = opened("t [s],x\n0,1\n1,-999\n")
    type_text(dialog.missing, "-999")
    settled(qtbot, dialog)
    assert any("1 個缺值" in x for x in details(dialog))
    dialog.accept()
    np.testing.assert_array_equal(dialog.variables[0].values, [1, np.nan])


# --- 背景工作 ---


def test_window_responds_while_working_and_only_the_last_request_counts(qtbot, opened, monkeypatch):
    dialog = opened("t [s],x\n0,1\n1,2\n")
    release, calls, real = threading.Event(), [], import_dialog.import_table

    def slow(*args, **options):
        calls.append(args[2][0].name)
        release.wait(10)
        return real(*args, **options)

    monkeypatch.setattr(import_dialog, "import_table", slow)
    for name in ("甲", "乙", "丙"):
        edit(dialog, 1, NAME, name)
    assert "正在檢查" in dialog.message.text()
    assert not dialog.import_button.isEnabled()
    dialog.accept()
    assert dialog.isVisible() and dialog.variables == ()  # 還沒檢查完，不能匯入
    release.set()
    settled(qtbot, dialog)
    assert calls == ["甲", "丙"]
    dialog.accept()
    assert dialog.variables[0].name == "丙"


def test_closing_while_working(qtbot, opened, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(import_dialog, "read_data", lambda path: release.wait(10) and b"")
    dialog = opened("t,x\n0,1\n", settle=False)
    box = dialog.findChild(QDialogButtonBox)
    cancel = next(b for b in box.buttons() if b.text() == "取消")
    qtbot.mouseClick(cancel, Qt.MouseButton.LeftButton)
    release.set()
    assert not dialog.isVisible() and not dialog._timer.isActive()


@pytest.mark.parametrize(
    ("error", "part"),
    [(MemoryError(), "記憶體不足"), (RuntimeError("缺陷"), "RuntimeError：缺陷")],
)
def test_other_failures_are_shown(opened, monkeypatch, error, part):
    def fail(*args):
        raise error

    monkeypatch.setattr(import_dialog, "parse_table", fail)
    dialog = opened("t [s],x\n0,1\n")
    assert part in dialog.message.text() and not dialog.import_button.isEnabled()


def test_missing_file_and_excel(qtbot, opened, tmp_path):
    dialog = ImportDialog(tmp_path / "沒有.csv")
    qtbot.addWidget(dialog)
    settled(qtbot, dialog)
    assert "無法讀取" in dialog.message.text()
    choose(dialog.encoding, "cp950")  # 沒有內容可以重新讀取
    assert dialog._job is None
    assert "Excel" in opened(b"PK\x03\x04abc", "a.xlsx").message.text()


# --- 工作區視窗 ---


def test_repeated_names_return_to_the_dialog(qtbot, space, tmp_path, monkeypatch):
    path = tmp_path / "a.csv"
    path.write_text("t [s],x\n0,1\n1,2\n")
    replies, seen = [Button.Cancel, Button.No], []
    monkeypatch.setattr(space, "_ask_to_overwrite", lambda names: replies.pop(0))

    def operate(dialog):
        seen.append(dialog)
        settled(qtbot, dialog)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ImportDialog, "exec", operate)
    assert space.import_file(path)
    seen.clear()
    assert space.import_file(path)
    assert seen[0] is seen[1] and len(seen) == 2
    assert [v.name for v in space.workspace] == ["x", "x_2"]


def test_large_file_is_confirmed_first(space, tmp_path, monkeypatch):
    path = tmp_path / "a.csv"
    path.write_text("t [s],x\n0,1\n1,2\n")
    monkeypatch.setattr(workspace_window, "_LARGE", 5)
    asked, opened = [], []
    answer = SimpleNamespace(value=Button.Cancel)
    monkeypatch.setattr(space, "_ask", lambda *args: asked.append(args) or answer.value)
    monkeypatch.setattr(
        ImportDialog, "exec", lambda self: opened.append(self) or ImportDialog.DialogCode.Rejected
    )
    assert not space.import_file(path)
    assert "緊急停止" in asked[0][1] and opened == []
    answer.value = Button.Yes
    assert not space.import_file(path)  # 在精靈中取消
    assert len(opened) == 1 and len(space.workspace) == 0


def test_menu_chooses_a_file(space, monkeypatch):
    used = []
    monkeypatch.setattr(
        workspace_window.QFileDialog, "getOpenFileName", lambda *args: ("/a/b.csv", "")
    )
    monkeypatch.setattr(space, "import_file", used.append)
    space.import_action.trigger()
    assert used == ["/a/b.csv"]
