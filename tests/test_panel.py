"""操作面板：元件與執行中的模型互相更新，綁定失效時停用並說明。"""

import math

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from test_binding import Plant

from labcontrol.apps.binding import BindingError, ParamBinding, SignalBinding, SignalsBinding
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.panel import Panel

LEFT = Qt.MouseButton.LeftButton


def constant_model(value=2.0):
    model = Model(load_library())
    source = model.add("labcontrol.sources.constant", "輸入", {"value": value})
    record = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (record, "u1"))
    return Execution(Simulation(compile_model(model), "0.1"), speed=None)


def plant_model():
    registry = BlockRegistry()
    registry.register([Plant])
    model = Model(registry)
    model.add("test.plant", "受控體")
    return Execution(Simulation(compile_model(model), "0.1"), speed=None)


@pytest.fixture
def running():
    made = []

    def start(execution):
        made.append(execution)
        execution.start(paused=True)
        settle(execution)
        return execution

    yield start
    for execution in made:
        execution.stop()


@pytest.fixture
def panel(qtbot):
    panel = Panel()
    qtbot.addWidget(panel)
    panel.show()
    return panel


def settle(execution, state=RunState.PAUSED):
    assert execution.wait(20)
    assert execution.status.state is state, execution.status.error


def step(execution, count=1):
    for _ in range(count):
        execution.step()
    settle(execution)


def enter(qtbot, item, text):
    line = item.item.field.lineEdit()
    line.selectAll()
    qtbot.keyClicks(line, text)
    qtbot.keyClick(line, Qt.Key.Key_Return)


def test_controls_and_displays_follow_the_model(panel, qtbot, running):
    execution = running(constant_model())
    knob = panel.add("number", {"maximum": 5000}, ParamBinding("b1", "value", unit="rpm"))
    twin = panel.add("slider", {"maximum": 1000.0}, ParamBinding("b1", "value"))
    gauge = panel.add("gauge", {"maximum": 5000}, SignalBinding("b1", "y", unit="rpm"))
    assert not knob.linked and not knob.item.isEnabled()
    panel.set_execution(execution)
    assert knob.item.value == pytest.approx(60 / math.pi)  # 2 rad/s
    assert twin.item.value == 2.0
    assert gauge.item.value == pytest.approx(60 / math.pi)
    enter(qtbot, knob, "3000")
    settle(execution)
    panel.refresh()
    assert execution.latest[1][0] == pytest.approx(100 * math.pi)
    assert gauge.item.value == pytest.approx(3000.0)
    assert twin.item.value == pytest.approx(100 * math.pi)  # 綁定相同參數的元件一起更新
    assert knob.note.full == twin.note.full == gauge.note.full == ""


def test_a_quick_press_is_seen_by_the_simulation(panel, qtbot, running):
    execution = running(constant_model(0.0))
    button = panel.add("button", None, ParamBinding("b1", "value", on=5.0, off=0.0))
    panel.set_execution(execution)
    qtbot.mouseClick(button.item.button, LEFT)
    step(execution, 3)
    values = execution.simulation.result.records[0].series[0].values.tolist()
    assert values == [0.0, 5.0, 0.0, 0.0]


@pytest.mark.parametrize("action", ["remove", "unlink", "other"])
def test_a_held_button_is_released_when_the_binding_ends(panel, qtbot, running, action):
    execution = running(constant_model(0.0))
    button = panel.add("button", None, ParamBinding("b1", "value", on=5.0, off=0.0))
    panel.set_execution(execution)
    qtbot.mousePress(button.item.button, LEFT)
    assert execution.params("b1")["value"] == 5.0
    other = constant_model(9.0)
    if action == "remove":
        panel.remove(button)
        assert panel.items == []
    else:
        panel.set_execution(other if action == "other" else None)
    assert execution.params("b1")["value"] == 0.0
    assert other.params("b1")["value"] == 9.0  # 新的模型不受影響


def test_refused_values_return_to_the_actual_value(panel, qtbot, running):
    execution = running(plant_model())
    item = panel.add("number", {"minimum": -10}, ParamBinding("b1", "speed"))
    panel.set_execution(execution)
    assert "參數不接受 -10" in item.note.full and item.linked  # 連結時先提醒
    enter(qtbot, item, "-5")
    assert item.item.value == 1.0 == execution.params("b1")["speed"]
    assert "沒有套用" in item.note.full and "超出範圍" in item.note.full
    enter(qtbot, item, "5")
    assert execution.params("b1")["speed"] == 5.0
    assert "沒有套用" not in item.note.full and "參數不接受 -10" in item.note.full


def test_broken_bindings_disable_only_their_own_item(panel, running):
    execution = running(plant_model())
    gone = panel.add("knob", None, ParamBinding("b7", "gain"))
    text = panel.add("gauge", None, SignalBinding("b1", "state"))
    good = panel.add("number_display", None, SignalBinding("b1", "state"))
    lamp = panel.add("indicator", None, SignalBinding("b1", "ok"))
    panel.set_execution(execution)
    assert not gone.item.isEnabled() and "b7" in gone.note.full
    assert not text.item.isEnabled() and "數值顯示" in text.note.full
    assert text.item.value is None
    assert good.item.isEnabled() and good.item.value == "走"
    assert lamp.item.value is False
    panel.set_execution(None)
    assert good.item.value is None and lamp.item.value is None
    assert gone.note.full == good.note.full == ""


def test_the_unit_text_comes_from_the_binding_or_the_model(panel, running):
    execution = running(plant_model())
    items = [
        panel.add("gauge", properties, SignalBinding("b1", port, unit=unit))
        for properties, port, unit in (
            (None, "speed", None),
            (None, "speed", "rpm"),
            ({"unit": "轉／分"}, "speed", "rpm"),
            ({"unit": "rpm"}, "speed", None),
            (None, "plain", None),
        )
    ]
    panel.set_execution(execution)
    assert [i.item.properties["unit"] for i in items] == ["rad/s", "rpm", "轉／分", "rpm", ""]
    assert [bool(i.note.full) for i in items] == [False, False, False, True, False]
    assert "rad/s" in items[3].note.full
    # 換成另一個模型時重新決定，不可留下前一個模型的單位。
    items[0].binding = SignalBinding("b1", "y")
    panel.set_execution(running(constant_model()))
    assert items[0].item.properties["unit"] == "" and items[0].item.value == 2.0


def test_switches_and_buttons_report_values_that_are_neither(panel, qtbot, running):
    execution = running(constant_model(3.0))
    binding = ParamBinding("b1", "value", on=1.0, off=0.0)
    switch, button = (panel.add(kind, None, binding) for kind in ("switch", "button"))
    panel.set_execution(execution)
    assert "開或關" in switch.note.full and "放開" in button.note.full
    qtbot.mouseClick(switch.item.button, LEFT)
    assert execution.params("b1")["value"] == 1.0
    assert switch.note.full == "" and "放開" in button.note.full  # 參數是按下的值，但沒有人按著
    qtbot.mouseClick(button.item.button, LEFT)
    assert execution.params("b1")["value"] == 0.0
    assert button.note.full == switch.note.full == "" and switch.item.value is False


def test_dropdowns_offer_numbers_or_texts(panel, qtbot, running):
    execution = running(plant_model())
    speed = panel.add(
        "dropdown", {"options": "60 = 低\n120 = 高"}, ParamBinding("b1", "speed", "rpm")
    )
    options = {"options": "a = 甲\nb = 乙\nc = 丙", "value_type": "text"}
    mode = panel.add("dropdown", options, ParamBinding("b1", "mode"))
    panel.set_execution(execution)
    assert "參數不接受 c" in mode.note.full and mode.item.box.currentText() == "甲"
    speed.item.box.setCurrentIndex(1)
    speed.item.box.activated.emit(1)
    mode.item.box.activated.emit(2)
    assert execution.params("b1")["speed"] == pytest.approx(4 * math.pi)
    assert execution.params("b1")["mode"] == "a" and mode.item.value == "a"
    assert "沒有套用" in mode.note.full


def test_adding_to_a_linked_panel_links_at_once(panel, running):
    panel.set_execution(running(constant_model()))
    panel.add("knob", None, ParamBinding("b1", "value"))
    item = panel.add("number_display", None, SignalBinding("b1", "y"))
    assert panel.items[0].item.value == 2.0
    panel.refresh()
    assert item.item.value == 2.0


def test_wrong_kinds_of_binding_are_refused(panel):
    with pytest.raises(BindingError, match="只能綁定參數"):
        panel.add("knob", None, SignalBinding("b1", "y"))
    with pytest.raises(BindingError, match="只能綁定訊號"):
        panel.add("gauge", None, ParamBinding("b1", "value"))
    with pytest.raises(BindingError, match="只能綁定一組訊號"):
        panel.add("animation", None, SignalBinding("b1", "y"))
    with pytest.raises(BindingError, match="只能綁定訊號"):
        panel.add("gauge", None, SignalsBinding())
    with pytest.raises(BindingError, match="沒有「radar」"):
        panel.add("radar", None, SignalBinding("b1", "y"))
    assert panel.items == []
