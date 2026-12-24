"""加入元件的對話框：可選的對象、建議值、屬性表單與錯誤說明。"""

import math

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QPlainTextEdit
from test_binding import Plant

from labcontrol.apps.binding import ParamBinding, SignalBinding, ValueKind, link_param
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec, SpecError
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.controls import CONTROLS
from labcontrol.gui.displays import DISPLAYS
from labcontrol.gui.item_dialog import ItemDialog, suggest_range
from labcontrol.gui.property_form import PropertyForm

DIALOG = ItemDialog.DialogCode


def execution_of(model):
    return Execution(Simulation(compile_model(model), "0.1"), speed=None)


@pytest.fixture
def plant():
    registry = BlockRegistry()
    registry.register([Plant])
    model = Model(registry)
    model.add("test.plant", "受控體")
    return execution_of(model), model


@pytest.fixture
def dialog(qtbot, plant):
    return opened(qtbot, *plant)


def opened(qtbot, execution, model):
    dialog = ItemDialog(execution, model)
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


def pick(box, data):
    index = box.findData(data)
    assert index >= 0, data
    box.setCurrentIndex(index)


def choices(box):
    return [box.itemData(i) for i in range(box.count())]


def write(qtbot, field, text):
    field.selectAll()
    qtbot.keyClick(field, Qt.Key.Key_Delete)
    event = QInputMethodEvent()  # 模擬按鍵不支援中文，因此以輸入法的方式送出
    event.setCommitString(text)
    QApplication.sendEvent(field, event)
    qtbot.keyClick(field, Qt.Key.Key_Tab)


# --- 屬性表單 ---


@pytest.mark.parametrize("type_id", [*CONTROLS, *DISPLAYS])
def test_the_form_of_every_item_starts_with_valid_defaults(qtbot, type_id):
    cls = CONTROLS.get(type_id) or DISPLAYS[type_id]
    form = PropertyForm(cls.specs)
    qtbot.addWidget(form)
    values = form.values()
    assert values == {spec.name: spec.default for spec in cls.specs}
    qtbot.addWidget(cls(values))
    assert form.touched == set()


def test_edits_are_returned_and_not_overwritten(qtbot):
    specs = (
        ParamSpec("size", "大小", 1.0, unit="m", minimum=0.0),
        ParamSpec("count", "個數", 2, ParamKind.INTEGER),
        ParamSpec("on", "啟用", False, ParamKind.BOOLEAN),
        ParamSpec("mode", "模式", "a", ParamKind.CHOICE, choices={"a": "甲", "b": "乙"}),
        ParamSpec("note", "說明", "", ParamKind.TEXT, multiline=True),
    )
    form = PropertyForm(specs)
    qtbot.addWidget(form)
    form.show()
    assert isinstance(form.fields["note"], QPlainTextEdit)
    write(qtbot, form.fields["size"], "１．５")  # 全形數字
    write(qtbot, form.fields["count"], "4")
    assert isinstance(form.fields["on"], QCheckBox)
    form.fields["on"].click()
    assert isinstance(form.fields["mode"], QComboBox)
    qtbot.keyClick(form.fields["mode"], Qt.Key.Key_Down)
    form.fields["note"].insertPlainText("一\n二")
    expected = {"size": 1.5, "count": 4, "on": True, "mode": "b", "note": "一\n二"}
    assert form.values() == expected
    assert form.touched == set(expected)
    form.fill({"size": 3.0, "count": 5, "on": False, "mode": "a", "note": "", "other": 1})
    assert form.values() == expected

    other = PropertyForm((specs[0], ParamSpec("count", "個數", "x", ParamKind.TEXT)))
    qtbot.addWidget(other)
    other.adopt(form)
    assert other.values() == {"size": 1.5, "count": "x"}  # 種類不同的屬性不沿用


@pytest.mark.parametrize(
    ("text", "message"),
    [("abc", "「大小」的值「abc」不是數值"), ("", "不是數值"), ("-1", "超出範圍"), ("nan", "有限")],
)
def test_invalid_numbers_are_explained(qtbot, text, message):
    form = PropertyForm((ParamSpec("size", "大小", 1.0, minimum=0.0),))
    qtbot.addWidget(form)
    write(qtbot, form.fields["size"], text)
    with pytest.raises(ParameterError, match=message):
        form.values()


def test_integers_do_not_accept_fractions(qtbot):
    form = PropertyForm((ParamSpec("count", "個數", 1, ParamKind.INTEGER),))
    qtbot.addWidget(form)
    write(qtbot, form.fields["count"], "1.5")
    with pytest.raises(ParameterError, match="整數"):
        form.values()


def test_only_text_can_be_multiline():
    with pytest.raises(SpecError, match="多行"):
        ParamSpec("a", "甲", 1.0, multiline=True)


# --- 可選的對象 ---


def test_only_usable_targets_are_offered(dialog):
    numeric = ["speed", "heat", "rise", "ratio", "count", "matrix"]
    every = ["speed", "heat", "rise", "ratio", "count", "enabled", "mode", "matrix"]
    outputs = [port.name for port in Plant.spec.outputs]
    expected = dict.fromkeys(("slider", "knob", "number"), numeric)
    expected |= dict.fromkeys(("switch", "button"), every)
    expected["dropdown"] = [name for name in every if name != "enabled"]
    expected |= dict.fromkeys(
        ("gauge", "level", "indicator"), [name for name in outputs if name != "state"]
    )
    expected["number_display"] = outputs
    assert set(expected) == set(choices(dialog.type_box))
    for type_id, names in expected.items():
        pick(dialog.type_box, type_id)
        assert choices(dialog.target_box) == names, type_id


def test_every_offered_combination_can_be_added_with_the_defaults(dialog):
    for type_id in choices(dialog.type_box):
        pick(dialog.type_box, type_id)
        for name in choices(dialog.target_box):
            pick(dialog.target_box, name)
            dialog.chosen = None
            dialog.accept()
            assert dialog.chosen, (type_id, name, dialog.message.text())


def test_checking_does_not_change_the_model(dialog, plant):
    execution, _ = plant
    before = execution.params("b1")["speed"]
    pick(dialog.type_box, "button")
    pick(dialog.target_box, "speed")
    dialog.accept()
    assert dialog.result() == DIALOG.Accepted
    assert execution.params("b1")["speed"] == before


def test_modules_are_listed_in_model_order_and_kept_when_the_type_changes(qtbot):
    model = Model(load_library())
    gain = model.add("labcontrol.math.gain", "放大")
    source = model.add("labcontrol.sources.constant", "輸入")
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (gain, "u"))
    model.connect((gain, "y"), (scope, "u1"))
    dialog = opened(qtbot, execution_of(model), model)
    assert choices(dialog.block_box) == [gain, source]  # 計算順序相反；示波器沒有可用的參數
    pick(dialog.block_box, source)
    pick(dialog.type_box, "gauge")
    assert dialog.block_box.currentData() == source


def test_a_model_without_targets_is_explained(qtbot):
    model = Model(load_library())
    model.add("labcontrol.sources.clock", "時鐘")
    dialog = opened(qtbot, execution_of(model), model)
    pick(dialog.type_box, "slider")
    assert not dialog.add_button.isEnabled()
    assert "可調整的參數" in dialog.message.text()
    pick(dialog.type_box, "gauge")
    assert dialog.add_button.isEnabled() and dialog.message.text() == ""


# --- 欄位與結果 ---


def test_matrix_elements_and_units_reach_the_binding(dialog, qtbot):
    pick(dialog.type_box, "slider")
    pick(dialog.target_box, "matrix")
    assert [spin.maximum() for spin in dialog.indexes] == [2, 3]
    assert all(spin.isVisible() for spin in dialog.indexes)
    dialog.indexes[0].setValue(2)
    dialog.indexes[1].setValue(3)
    assert dialog.form.values()["maximum"] == 20.0  # 換元素後重新建議；目前值 6 m
    write(qtbot, dialog.unit_edit, "cm")
    values = dialog.form.values()
    assert values["title"] == "受控體 矩陣(2,3)"
    assert (values["minimum"], values["maximum"]) == (0.0, 2000.0)
    dialog.accept()
    assert dialog.chosen[0] == "slider"
    assert dialog.chosen[2] == ParamBinding("b1", "matrix", unit="cm", element=(2, 3))


def test_changing_the_type_keeps_the_target_and_changing_the_target_clears_the_unit(dialog, qtbot):
    pick(dialog.type_box, "slider")
    pick(dialog.target_box, "ratio")
    pick(dialog.type_box, "knob")
    assert dialog.target_box.currentData() == "ratio"
    pick(dialog.target_box, "speed")
    write(qtbot, dialog.unit_edit, "rpm")
    pick(dialog.target_box, "heat")
    dialog.accept()
    assert dialog.chosen[2] == ParamBinding("b1", "heat")


def test_vectors_need_one_index(dialog):
    pick(dialog.type_box, "indicator")
    pick(dialog.target_box, "flags")
    assert [spin.isVisible() for spin in dialog.indexes] == [True, False]
    assert not dialog.unit_edit.isVisible()  # 布林沒有單位
    dialog.indexes[0].setValue(2)
    dialog.accept()
    assert dialog.chosen[2] == SignalBinding("b1", "flags", element=(2,))
    pick(dialog.target_box, "ok")
    assert not dialog.indexes[0].isVisible()


def test_switch_values_follow_the_parameter(dialog, qtbot):
    pick(dialog.type_box, "switch")
    pick(dialog.target_box, "enabled")
    assert not dialog.on_field.isVisible()
    dialog.accept()
    assert dialog.chosen[2] == ParamBinding("b1", "enabled")
    pick(dialog.target_box, "mode")
    dialog.accept()
    assert dialog.chosen[2] == ParamBinding("b1", "mode", on="b", off="a")
    pick(dialog.target_box, "speed")
    write(qtbot, dialog.on_field.edit, "60")
    write(qtbot, dialog.off_field.edit, "30")
    write(qtbot, dialog.unit_edit, "rpm")
    dialog.accept()
    assert dialog.chosen[2] == ParamBinding("b1", "speed", unit="rpm", on=60.0, off=30.0)


@pytest.mark.parametrize(
    ("field", "text", "message"),
    [
        ("on", "0", "開與關對應相同的值"),
        ("on", "-3", "超出範圍"),
        ("on", "快", "「開的值」的值「快」不是數值"),
        ("unit", "kg", "不能換算"),
        ("unit", "abc", "無法辨識單位"),
    ],
)
def test_problems_keep_the_dialog_open(dialog, qtbot, field, text, message):
    pick(dialog.type_box, "switch")
    pick(dialog.target_box, "speed")
    write(qtbot, dialog.on_field.edit if field == "on" else dialog.unit_edit, text)
    dialog.accept()
    assert message in dialog.message.text()
    assert dialog.isVisible() and dialog.chosen is None


def test_problems_with_properties_keep_the_dialog_open(dialog, qtbot):
    pick(dialog.type_box, "gauge")
    write(qtbot, dialog.form.fields["minimum"], "10")
    dialog.accept()
    assert "最小值必須小於最大值" in dialog.message.text()
    assert dialog.isVisible() and dialog.chosen is None


def test_dropdown_options_come_from_the_parameter(dialog):
    pick(dialog.type_box, "dropdown")
    pick(dialog.target_box, "mode")
    values = dialog.form.values()
    assert (values["value_type"], values["options"]) == ("text", "a = 甲\nb = 乙")
    pick(dialog.target_box, "speed")
    values = dialog.form.values()
    assert values["value_type"] == "number" and values["options"].startswith("1 = ")


def test_suggestions_never_replace_what_the_user_typed(dialog, qtbot):
    pick(dialog.type_box, "slider")
    write(qtbot, dialog.form.fields["title"], "我的滑桿")
    write(qtbot, dialog.form.fields["maximum"], "7")
    pick(dialog.target_box, "heat")
    pick(dialog.type_box, "knob")
    values = dialog.form.values()
    assert (values["title"], values["maximum"]) == ("我的滑桿", 7.0)


# --- 建議範圍 ---


def suggested(value, shown=None, **limits):
    kind = limits.pop("kind", ParamKind.REAL)

    class Part(Plant):
        spec = type(Plant.spec)(
            type_id="test.part",
            label="零件",
            category="測試",
            description="測試用",
            params=(ParamSpec("x", "值", value, kind, tunable=True, **limits),),
            sample_time=Plant.spec.sample_time,
        )

    registry = BlockRegistry()
    registry.register([Part])
    model = Model(registry)
    model.add("test.part", "零件")
    link = link_param(execution_of(model), ParamBinding("b1", "x", shown), ValueKind.NUMBER)
    found = suggest_range(link)
    # 兩端都必須是參數接受的值，且包含目前的值。
    assert link.problem(found["minimum"]) == link.problem(found["maximum"]) == ""
    assert found["minimum"] <= link.read() <= found["maximum"]
    return found["minimum"], found["maximum"], found["step"]


def test_suggested_ranges_suit_the_current_value():
    assert suggested(0.0) == (0.0, 10.0, 0.0)
    assert suggested(24.0) == (0.0, 50.0, 0.0)
    assert suggested(-0.03) == (-0.1, 0.0, 0.0)
    assert suggested(4, kind=ParamKind.INTEGER, minimum=0) == (0.0, 10.0, 1.0)


def test_suggested_ranges_respect_the_limits():
    assert suggested(0.4, minimum=0.1, maximum=0.7) == (0.1, 0.7, 0.0)
    assert suggested(0.0, maximum=0.0) == (-10.0, 0.0, 0.0)
    low, high, _ = suggested(1.0, minimum=0.0, exclusive_minimum=True)
    assert (low, high) == (0.002, 2.0)
    low, high, _ = suggested(1.0, maximum=1.5, exclusive_maximum=True)
    assert (low, high) == (0.0, pytest.approx(1.4985))
    low, high, _ = suggested(math.pi, "rpm", unit="rad/s", maximum=2 * math.pi)
    assert (low, high) == (0.0, pytest.approx(60.0))  # 目前 30 rpm
