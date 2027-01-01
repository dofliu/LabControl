"""由模型線性化的介面：以滑鼠與鍵盤操作後和手算比對，顯示的程式在主控台中得到相同的結果。"""

import math
import re
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit
from test_linearization import A1, A2, K1, K2, M, Net, m, motor_loop, pendulum_model, tanks
from test_main_window import custom, errors, save, window  # noqa: F401
from test_namedsystem import same_system
from test_panel_view import add, view  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled
from test_table_gui import during
from test_time_response_gui import in_console

from labcontrol.apps.linearize_tool import (
    LinearizeSettings,
    ModelSource,
    PointKind,
    Role,
    analyse,
    parse_text,
    program,
    value_text,
)
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.errors import LabControlError
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.engine.linearization import (
    choices,
    equilibrium,
    linearize,
    operating_point,
)
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.linearize_dialog import LinearizeDialog

NAME, INPUT, OUTPUT, ROLE, VALUE, UNIT = range(6)
SETTINGS = SimulationSettings(step="0.01", stop_time="2")


def source_of(model, title="模型", **options):
    return ModelSource(model, SETTINGS, title, **options)


@pytest.fixture
def opened(qtbot):
    def make(model, entries=None, title="模型", **options):
        dialog = LinearizeDialog(source_of(model, title, **options), "P", entries)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def place(table, name):
    found = [r for r in range(table.rowCount()) if table.item(r, NAME).text() == name]
    assert len(found) == 1
    return found[0]


def mark(qtbot, dialog, name, column):
    """以滑鼠按核取方塊。"""
    table = dialog.signals
    item = table.item(place(table, name), column)
    before = item.checkState()
    table.scrollToItem(item)
    box = table.visualItemRect(item)
    where = box.topLeft()
    where.setX(box.left() + 10)
    where.setY(box.center().y())
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=where)
    assert item.checkState() is not before
    settled(qtbot, dialog)


def role(qtbot, dialog, name, chosen):
    table = dialog.signals
    row = place(table, name)
    table.scrollToItem(table.item(row, NAME))
    choose(qtbot, table.cellWidget(row, ROLE), chosen.value)
    settled(qtbot, dialog)


def write(qtbot, dialog, table, name, column, text):
    """以滑鼠點選欄位後，由鍵盤取代內容。"""
    item = table.item(place(table, name), column)
    table.scrollToItem(item)
    where = table.visualItemRect(item).center()
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=where)
    # 前一次的編輯框可能已經隱藏但還沒刪除
    (editor,) = (e for e in table.viewport().findChildren(QLineEdit) if e.isVisible())
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    editor.insert(text)  # 中文與分號以輸入法輸入
    QTest.keyClick(editor, Qt.Key.Key_Return)
    # 按下 Enter 之後，內容在下一個事件才寫入表格
    qtbot.waitUntil(lambda: table.item(place(table, name), column).text() == text)
    settled(qtbot, dialog)


def listed(dialog):
    return {row[0]: row[1:] for row in rows(dialog)}


# --- 完整的流程 ---


def test_from_the_diagram_to_the_console(qtbot, window, errors, tmp_path):  # noqa: F811
    """在主視窗開啟雙水槽，求出水位要停在 0.25 m 的進水量與該處的線性系統。"""
    path = tmp_path / "雙水槽.lcmodel"
    save_model(path, tanks(), SETTINGS)
    assert window.open_file(path)
    window.show_workspace()
    space = window._workspace

    def act(dialog):
        assert "雙水槽" in dialog.windowTitle()
        assert "還沒有選擇輸入" in dialog.message.text() and not dialog.add_button.isEnabled()
        mark(qtbot, dialog, "進水", INPUT)
        assert "還沒有選擇輸出" in dialog.message.text()
        mark(qtbot, dialog, "水位二", OUTPUT)
        role(qtbot, dialog, "進水", Role.FREE)
        assert dialog.signals.item(place(dialog.signals, "進水"), VALUE).text() == "0.0002"
        role(qtbot, dialog, "水位二", Role.WANTED)
        write(qtbot, dialog, dialog.signals, "水位二", VALUE, "0.25")
        found = listed(dialog)
        assert float(found["輸入 1"][0]) == pytest.approx(K2 * 0.5, rel=1e-5)
        assert found["輸入 1"][-1] == "進水" and found["輸出 1"][0] == "0.25"
        assert float(found["狀態 1"][0]) == pytest.approx((K2 * 0.5 / K1) ** 2, rel=1e-5)
        assert "由程式決定" not in found  # 已經列在輸入
        assert found["整個系統"][-1] == "穩定"
        assert float(found["穩態增益"][0]) == pytest.approx(2 * 0.5 / K2, rel=1e-5)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.linearize_action, act)
    assert not errors
    item = space.workspace["P"]
    s1, s2 = K1**2 / (2 * K2 * 0.5), K2 / (2 * 0.5)
    assert np.allclose(item.system.a, [[-s1 / A1, 0], [s1 / A2, -s2 / A2]], rtol=1e-7)
    assert np.allclose(item.system.b, [[1 / A1], [0]], rtol=1e-9)
    assert np.array_equal(item.system.c, [[0, 1]])
    assert "雙水槽" in item.note and "輸出：水位二 = 0.25" in item.note
    assert "狀態：水位一 = " in item.note
    # 程式由存檔的模型開始，不需要工作區的變數；選取一個變數只是為了開啟主控台
    in_console(qtbot, space, {"P"}, (item,))
    # 找到的工作點沒有寫入模型
    assert not window._model_modified


def test_selection_is_kept_after_the_model_changes(qtbot, window, tmp_path):  # noqa: F811
    path = tmp_path / "a.lcmodel"
    save_model(path, tanks(), SETTINGS)
    window.open_file(path)
    window.show_workspace()
    space = window._workspace

    def first(dialog):
        mark(qtbot, dialog, "進水", INPUT)
        mark(qtbot, dialog, "水位一", OUTPUT)
        write(qtbot, dialog, dialog.states, "水位一", 2, "0.3")
        dialog.reject()

    during(qtbot, space.linearize_action, first)
    assert len(space.workspace) == 0
    model = window._opened.model
    model.set_params(model.nodes[0].id, {"value": 4e-4})
    window._model_edited()
    window._check_modified()

    def second(dialog):
        assert dialog.states.item(0, 2).text() == "0.3"
        found = listed(dialog)
        assert float(found["輸出 1"][0]) == pytest.approx((4e-4 / K1) ** 2, rel=1e-5)
        assert "還沒有儲存的修改" in dialog.code.toPlainText()
        click(qtbot, dialog.add_button)

    during(qtbot, space.linearize_action, second)
    assert "P" in space.workspace
    during(qtbot, space.linearize_action, lambda d: (check_name(d, "P_2"), d.reject()))


def check_name(dialog, name):
    assert dialog.name.text() == name


# --- 工作點 ---


def test_start_of_the_states_decides_which_equilibrium(qtbot, opened):
    dialog = opened(pendulum_model())
    mark(qtbot, dialog, "推力", INPUT)
    mark(qtbot, dialog, "角度", OUTPUT)
    assert listed(dialog)["整個系統"][-1] == "不穩定"
    write(qtbot, dialog, dialog.states, "角度", 2, "3")
    found = listed(dialog)
    assert float(found["輸出 1"][0]) == pytest.approx(math.pi, rel=1e-5)
    assert found["整個系統"][-1] != "不穩定"
    # 清空後恢復模組的初始值
    write(qtbot, dialog, dialog.states, "角度", 2, "")
    assert listed(dialog)["輸出 1"][0] == "0"


def test_simulated_point_hides_the_conditions(qtbot, opened):
    model = tanks()
    dialog = opened(model)
    mark(qtbot, dialog, "進水", INPUT)
    mark(qtbot, dialog, "水位二", OUTPUT)
    role(qtbot, dialog, "水位二", Role.WANTED)
    write(qtbot, dialog, dialog.signals, "水位二", VALUE, "不是數字")
    assert "水位二" in dialog.message.text() and not dialog.add_button.isEnabled()
    choose(qtbot, dialog.point, PointKind.SIMULATED.value)
    settled(qtbot, dialog)
    # 沒有顯示的欄位填錯時不影響結果
    assert dialog.signals.isColumnHidden(ROLE) and dialog.signals.isColumnHidden(VALUE)
    assert not dialog.states.isVisible() and not dialog.moment.isVisible()
    assert dialog.until.text() == "2" and dialog.add_button.isEnabled()
    point = operating_point(model, "2", SETTINGS)
    wanted = linearize(model, "進水", "水位二", point)
    same_system(wanted.system, dialog._outcome.variables[0].system)
    assert "不是平衡點" in dialog.message.text()
    dialog.until.setFocus()
    dialog.until.selectAll()
    qtbot.keyClicks(dialog.until, "0.015")
    qtbot.keyClick(dialog.until, Qt.Key.Key_Return)
    settled(qtbot, dialog)
    assert "整數倍" in dialog.message.text() and not dialog.add_button.isEnabled()
    choose(qtbot, dialog.point, PointKind.BALANCED.value)
    settled(qtbot, dialog)
    assert dialog.states.isVisible() and "不是數字" in dialog.message.text()


def test_closing_stops_the_simulation(qtbot, opened):
    settings = SimulationSettings(step="0.001", stop_time="1000000")
    dialog = LinearizeDialog(ModelSource(tanks(), settings, "模型"))
    qtbot.addWidget(dialog)
    dialog.show()
    mark(qtbot, dialog, "進水", INPUT)
    mark(qtbot, dialog, "水位二", OUTPUT)
    choose(qtbot, dialog.point, PointKind.SIMULATED.value)
    job = dialog._job
    assert dialog.busy and not job.done
    dialog.reject()
    assert job.wait(10)


def test_time_of_the_sources(qtbot, opened):
    net = Net()
    step = net.add("sources.step", "命令", {"step_time": 1.0, "final_value": 3.0})
    plant = {"numerator": [2], "denominator": [1, 1]}
    net.add("continuous.transfer_function", "馬達", plant, u=step)
    dialog = opened(net.model)
    mark(qtbot, dialog, "命令", INPUT)
    mark(qtbot, dialog, "馬達", OUTPUT)
    assert listed(dialog)["輸出 1"][0] == "0"
    dialog.moment.setFocus()
    qtbot.keyClicks(dialog.moment, "5")
    qtbot.keyClick(dialog.moment, Qt.Key.Key_Return)
    settled(qtbot, dialog)
    assert listed(dialog)["輸出 1"][0] == "6"


def test_loop_can_be_opened_or_kept(qtbot, opened):
    """馬達 3 / (0.5 s + 1) 與 PI 控制器 0.8 + 2 / s。"""
    dialog = opened(motor_loop())
    mark(qtbot, dialog, "控制器", INPUT)
    mark(qtbot, dialog, "馬達", OUTPUT)
    system = dialog._outcome.variables[0].system
    assert np.allclose(system.poles, [-2]) and system.steady_gain[0, 0] == pytest.approx(3)
    choose(qtbot, dialog.closed, "加在原本的訊號上，迴路保持連接")
    settled(qtbot, dialog)
    system = dialog._outcome.variables[0].system
    # 干擾到輸出：3 s / (0.5 s² + (1 + 2.4) s + 6)
    assert np.allclose(np.sort(system.poles), np.sort(np.roots([0.5, 3.4, 6])))
    assert system.steady_gain[0, 0] == pytest.approx(0, abs=1e-12)
    assert "closed=True" in dialog.code.toPlainText()


# --- 沒有圖形介面的部分 ---


def test_every_condition_gives_the_same_as_the_functions():
    net = Net()
    q = net.const(0.2, "流量")
    level = net.integral("水位", 0.1)
    other = net.integral("累計")
    net.feed(level, other)  # 累計一直增加，不可能平衡
    net.feed(net.sum("+-", q, level), level)
    source = source_of(net.model)
    common = {"name": "P", "inputs": ("流量",), "outputs": ("水位",)}
    with pytest.raises(LabControlError, match="找不到平衡點"):
        analyse(source, LinearizeSettings(**common))
    settings = LinearizeSettings(**common, fixed={"流量": 0.7}, wanted={"水位": None})
    found = analyse(source, settings)
    point = equilibrium(net.model, inputs={"流量": 0.7}, outputs={"水位": None})
    same_system(linearize(net.model, "流量", "水位", point).system, found.variables[0].system)
    table = {row[0]: row[1] for row in found.rows}
    assert table["輸出 1"] == "0.7"
    assert any("累計" in note for note in found.notes)
    assert "'水位': None" in program(source, settings)


def _growing():
    net = Net()
    net.feed(net.const(1.0, "流量"), net.integral("水量"))
    return net.model


def _singular():
    net = Net()
    level = net.integral("水位", 0.0)
    net.feed(net.fn("log", level), level)
    return net.model


def _switching():
    net = Net()
    level = net.integral("水位")
    output = {"low_output": 1.0, "high_output": -1.0}
    relay = net.add("nonlinear.hysteresis", "開關", output, u=level)
    net.feed(net.gain(5.0, net.sum("+-", relay, level)), level)  # 兩種輸出的平衡點都超過切換點
    return net.model


def _servo():
    net = Net()
    net.feed(net.const(1.5e-3, "脈寬"), net.add("actuators.position_servo", "伺服"))
    return net.model


def _crowded():
    net = Net()
    net.feed(net.const(np.zeros(501)), net.integral("水位", np.zeros(501)))
    return net.model


@pytest.mark.parametrize(
    ("make", "chosen", "options", "message", "label"),
    [
        (_growing, "水量", {}, "找不到平衡點，這些", "「由程式決定」"),
        (_growing, "水量", {}, "找不到平衡點，這些", "「只算相關部分」"),
        (_singular, "水位", {}, "無限大或 NaN", "起始值"),
        (_switching, "水位", {}, "來回切換", "模擬到某個時刻"),
        (_servo, "伺服", {}, "自行決定更新的時刻", "模擬到穩定之後的時刻"),
        (_crowded, "水位", {}, "超過上限", "「只算相關部分」"),
        (
            _growing,
            "水量",
            {"fixed": {"流量": 0.0}, "closed": True, "inputs": ("流量",)},
            "迴路是斷開的",
            "取代原本的訊號",
        ),
    ],
)
def test_explanations_use_the_names_on_the_screen(make, chosen, options, message, label):
    """使用者只看得到畫面上的名稱，說明中不能出現 Python 的參數或函式名稱。"""
    settings = LinearizeSettings(
        **{"name": "P", "inputs": (chosen,), "outputs": (chosen,), **options}
    )
    with pytest.raises(LabControlError, match=message) as caught:
        analyse(source_of(make()), settings)
    text = caught.value.reason + caught.value.fix
    assert label in text
    assert not re.findall("[a-z_]{3,}", text)
    names = {*(role.value for role in Role), PointKind.BALANCED.value}
    quoted = set(re.findall("「([^」]*)」", caught.value.fix))
    assert quoted <= names


def test_only_a_part_needs_to_balance(qtbot, opened):
    net = Net()
    level = net.integral("水位", 0.1)
    net.feed(net.sum("+-", net.const(0.2, "流量"), level), level)
    net.feed(level, net.integral("累計"))
    dialog = opened(net.model)
    mark(qtbot, dialog, "流量", INPUT)
    mark(qtbot, dialog, "水位", OUTPUT)
    assert "找不到平衡點" in dialog.message.text() and not dialog.add_button.isEnabled()
    role(qtbot, dialog, "水位", Role.PART)
    assert listed(dialog)["輸出 1"][0] == "0.2" and dialog.add_button.isEnabled()


def test_free_signal_that_is_not_an_input_is_listed():
    source = source_of(tanks())
    settings = LinearizeSettings(
        "P", ("水位一",), ("水位二",), free={"進水": 1e-4}, wanted={"水位二": 0.25}
    )
    row = next(r for r in analyse(source, settings).rows if r[0] == "由程式決定")
    assert float(row[1]) == pytest.approx(K2 * 0.5, rel=1e-5) and row[-1] == "進水"


def test_vectors_and_units():
    """兩個元素的向量：每個元素各是一個輸入。"""
    net = Net()
    u = net.const([1.0, 2.0], "命令")
    plant = {
        "a": [[-1, 0], [0, -4]],
        "b": [[1, 0], [0, 1]],
        "c": [[1, 0], [0, 1]],
        "d": [[0, 0], [0, 0]],
        "initial_state": [0, 0],
    }
    net.add("continuous.state_space", "受控體", plant, u=u)
    source = source_of(net.model)
    chosen = next(s for s in source.signals if s.label == "命令")
    assert chosen.shape == (2,) and value_text(chosen.start) == "1 2"
    fixed = {"命令": parse_text("命令", "3；8", (2,))}
    found = analyse(source, LinearizeSettings("P", ("命令",), ("受控體",), fixed=fixed))
    table = [row[:2] + row[-1:] for row in found.rows]
    assert table[:4] == [
        ("輸入 1", "3", "命令[0]"),
        ("輸入 2", "8", "命令[1]"),
        ("輸出 1", "3", "受控體[0]"),
        ("輸出 2", "2", "受控體[1]"),
    ]


def test_choices_identify_every_signal():
    """名稱重複的訊號改用識別碼；布林訊號不列出。初始值是模型在 0 秒的數值。"""
    model = motor_loop()
    signals, states = choices(model)
    assert [(s.key, s.label) for s in signals] == [(s.label, s.label) for s in signals]
    assert {s.label: float(s.start) for s in signals}["命令"] == 2
    assert {s.key for s in states} >= {"馬達", "控制器"}
    for state in states:  # 每個都可以指定
        equilibrium(model, states={state.key: state.start})
    # 有兩個輸出的模組，標示剛好和另一個模組的名稱相同
    net = Net()
    parts = net.add("logic.split", "分解", {"sizes": [1, 1]}, u=net.const([3.0, 4.0], "向量"))
    label = next(s.label for s in choices(net.model)[0] if s.ref.block_id == parts[0])
    net.const(5.0, label)
    keys = {s.key: float(s.start) for s in choices(net.model)[0] if s.label == label}
    assert sorted(keys.values()) == [3, 5] and all(isinstance(key, tuple) for key in keys)
    for key, value in keys.items():
        assert float(equilibrium(net.model).value(key)) == value
    net = Net()
    net.add("logic.compare", "比較", u1=net.const(1.0, "一"), u2=net.const(0.0, "二"))
    assert {s.label for s in choices(net.model)[0]} == {"一", "二"}


@pytest.mark.parametrize(
    ("text", "shape", "wanted"),
    [
        ("0.5", (), 0.5),
        ("−2", (3,), -2.0),
        ("1 2 3", (3,), [1, 2, 3]),
        ("1 2; 3 4", (2, 2), [[1, 2], [3, 4]]),
        ("1; 2", (2, 1), [[1], [2]]),
    ],
)
def test_values_in_the_table(text, shape, wanted):
    found = parse_text("訊號", text, shape)
    assert found == wanted
    if np.ndim(found):
        assert parse_text("訊號", value_text(np.array(found)), shape) == wanted


@pytest.mark.parametrize("text", ["", "abc", "1 2", "1+2j", "nan", "inf"])
def test_wrong_values_name_the_signal(text):
    with pytest.raises(SettingsError, match="水位"):
        parse_text("水位", text, (3,))


def test_starting_values_are_exact():
    for value in (0.1, 1 / 3, 1e-300, 2.0, -5e20):
        assert float(value_text(np.array(value))) == value
    assert value_text(np.array([np.nan, 1])) == "" and value_text(np.array(-0.0)) == "0"


@pytest.mark.parametrize("text", ["-1", "abc", "inf", "nan"])
def test_wrong_time_is_explained(qtbot, opened, text):
    dialog = opened(tanks())
    dialog.moment.setText(text)
    dialog.moment.editingFinished.emit()
    settled(qtbot, dialog)
    assert "時刻" in dialog.message.text()


def test_other_model_does_not_use_the_previous_selection(qtbot, opened):
    dialog = opened(tanks(), title="甲")
    mark(qtbot, dialog, "進水", INPUT)
    kept = dialog.entries
    assert opened(tanks(), kept, "甲").signals.marked(INPUT) == ("進水",)
    assert opened(tanks(), kept, "乙").signals.marked(INPUT) == ()
    # 同一個檔案中，識別碼相同但名稱不同的訊號不沿用
    assert opened(pendulum_model(), kept, "甲").signals.marked(INPUT) == ()


def test_source_is_a_copy():
    model = tanks()
    source = source_of(model)
    model.set_params(model.nodes[0].id, {"value": 9.0})
    found = analyse(source, LinearizeSettings("P", ("進水",), ("水位一",)))
    assert float(found.rows[0][1]) == pytest.approx(2e-4)


def test_program_of_an_unsaved_model(tmp_path):
    settings = LinearizeSettings("P", ("進水",), ("水位二",))
    text = program(source_of(tanks()), settings)
    assert "還沒有存檔" in text and "'模型.lcmodel'" in text
    path = tmp_path / "引號'.lcmodel"
    save_model(path, tanks(), SETTINGS)
    saved = program(source_of(tanks(), path=path), settings)
    assert "儲存" not in saved
    space = {}
    exec(compile(saved, "程式", "exec"), space)
    same_system(analyse(source_of(tanks()), settings).variables[0].system, space["P"])


def test_simulated_point_in_the_program(tmp_path):
    """程式使用模型檔中的模擬設定；以很大的步長確認它有作用。"""
    path = tmp_path / "a.lcmodel"
    rough = SimulationSettings(step="0.5", solver="euler", stop_time="2")
    save_model(path, tanks(), rough)
    settings = LinearizeSettings(
        "equilibrium", ("進水",), ("水位二",), point=PointKind.SIMULATED, time="1.5"
    )
    source = ModelSource(tanks(), rough, "模型", path)
    space = {}
    exec(compile(program(source, settings), "程式", "exec"), space)
    same_system(analyse(source, settings).variables[0].system, space["equilibrium"])


# --- 主視窗 ---


def test_without_a_usable_model(window, errors):  # noqa: F811
    window.show_workspace()
    window._workspace.linearize_action.trigger()
    assert "還沒有模型" in errors.pop()
    window.new_model()
    model = window._opened.model
    model.add("labcontrol.math.gain", "增益")  # 沒有接上輸入
    window._model_edited()
    window._workspace.linearize_action.trigger()
    assert "模型有錯誤" in errors.pop() and not errors


CODE = "def outputs(t, u, p):\n    return u[0] ** 2\n"


def test_custom_code_needs_consent(qtbot, window, errors, tmp_path, monkeypatch):  # noqa: F811
    path = save(tmp_path / "a.lcmodel", custom(CODE))
    window.open_file(path)
    window.show_workspace()
    space, asked = window._workspace, []

    def answer(result):
        def run(dialog):
            asked.append(dialog.parent())
            return result

        monkeypatch.setattr(CodeDialog, "exec", run)

    answer(CodeDialog.DialogCode.Rejected)
    space.linearize_action.trigger()
    assert asked == [space] and QApplication.activeModalWidget() is None
    assert window._opened.model.pending_code
    with pytest.raises(SettingsError, match="還沒有同意"):
        source_of(window._opened.model)
    answer(CodeDialog.DialogCode.Accepted)

    def act(dialog):
        mark(qtbot, dialog, "時鐘", INPUT)
        mark(qtbot, dialog, "自訂", OUTPUT)
        role(qtbot, dialog, "時鐘", Role.FIXED)
        write(qtbot, dialog, dialog.signals, "時鐘", VALUE, "3")
        assert float(listed(dialog)["穩態增益"][0]) == pytest.approx(6)
        text = dialog.code.toPlainText()
        assert "approve_code" in text
        found = {}
        exec(compile(text, "程式", "exec"), found)
        same_system(dialog._outcome.variables[0].system, found["P"])
        dialog.reject()

    during(qtbot, space.linearize_action, act)
    assert not errors


def test_adjusted_parameters_are_mentioned(qtbot, window, view, monkeypatch):  # noqa: F811
    number = add(view, monkeypatch, "number", "b1", "value").item
    number.field.stepBy(1)
    assert len(view.adjusted) == 1
    window.show_workspace()

    def act(dialog):
        mark(qtbot, dialog, "常數", INPUT)
        mark(qtbot, dialog, "積分", OUTPUT)
        # 模型模擬到 100000 秒；改成較短的時間後，不必等先前的模擬完成
        choose(qtbot, dialog.point, PointKind.SIMULATED.value)
        assert dialog.until.text() == "100000" and dialog.busy
        dialog.until.setText("0.5")
        dialog.until.editingFinished.emit()
        begin = time.monotonic()
        settled(qtbot, dialog)
        assert time.monotonic() - begin < 5
        assert float(listed(dialog)["輸出 1"][0]) == pytest.approx(1)
        assert listed(dialog)["輸入 1"][0] == "2"  # 模型的值，不是調整後的
        assert "操作面板調整過的 1 個" in dialog.message.text()
        dialog.reject()

    during(qtbot, window._workspace.linearize_action, act)


def test_pendulum_with_two_outputs(qtbot, opened):
    dialog = opened(pendulum_model())
    mark(qtbot, dialog, "推力", INPUT)
    mark(qtbot, dialog, "角度", OUTPUT)
    mark(qtbot, dialog, "位置", OUTPUT)
    system = dialog._outcome.variables[0].system
    # 依表格的順序，不依勾選的先後
    assert np.array_equal(system.c, [[1, 0, 0, 0], [0, 0, 1, 0]])
    assert system.b[1, 0] == pytest.approx(1 / M, rel=1e-9)
    assert system.a[1, 2] == pytest.approx(-m * 9.81 / M, rel=1e-7)
    mark(qtbot, dialog, "位置", OUTPUT)
    # 位置與速度不影響角度，沒有列入
    assert np.array_equal(dialog._outcome.variables[0].system.c, [[1, 0]])
    assert "「位置」" in dialog.message.text()


def test_transposed_matrix_is_refused():
    assert parse_text("矩陣", "1 2 3; 4 5 6", (2, 3)) == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(SettingsError, match="3 列、2 行.*應為 2 列、3 行"):
        parse_text("矩陣", "1 2; 3 4; 5 6", (2, 3))
