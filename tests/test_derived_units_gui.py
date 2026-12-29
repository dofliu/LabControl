"""以 °C 輸入溫度，並在波形圖、工作區與面板看到推導得到的單位。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_block_dialog import change, fill, opened
from test_derived_units import TAU, cooling
from test_wiring import finish, window  # noqa: F401  window 是 fixture

from labcontrol.apps.binding import ParamBinding, SignalBinding, SignalsBinding
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.item_dialog import ItemDialog


def show(window, tmp_path, model):  # noqa: F811
    save_model(tmp_path / "a.lcmodel", model, SimulationSettings(step="0.01", stop_time="5"))
    assert window.open_file(tmp_path / "a.lcmodel")


@pytest.mark.parametrize(
    ("unit", "text"),
    [
        ("degC", "等於 298.15 K（溫度）"),
        ("delta_degC", "等於 25 K（溫差）"),
        ("K", "無法分辨溫度或溫差"),
        ("V", "等於 25（SI 單位）"),
    ],
)
def test_the_dialog_tells_how_a_temperature_is_understood(qtbot, unit, text):
    model = Model(load_library())
    block = model.add("labcontrol.sources.constant")
    dialog = opened(qtbot, model, block)
    fill(dialog, "value", "25", unit)
    assert text in dialog.form.hints["value"].text()
    change("value", "25", unit)(dialog)
    assert model.node(block).params["value"] == Quantity(25, unit)


def test_an_amplitude_in_celsius_is_a_difference(qtbot):
    model = Model(load_library())
    dialog = opened(qtbot, model, model.add("labcontrol.sources.sine"))
    fill(dialog, "amplitude", "5", "°C")
    assert "等於 5 K（溫差）" in dialog.form.hints["amplitude"].text()


def test_plots_workspace_and_panel_show_the_derived_units(window, qtbot, tmp_path):  # noqa: F811
    model, ids = cooling()
    show(window, tmp_path, model)
    panel = window.panel.panel
    shown = panel.add("number_display", {"title": "物體"}, SignalBinding(ids["body"], "y", "degC"))
    plain = panel.add("number_display", {"title": "變化率"}, SignalBinding(ids["rate"], "y"))
    slider = panel.add(
        "slider",
        {"title": "環境", "minimum": 0, "maximum": 50},
        ParamBinding(ids["ambient"], "value", "degC"),
    )
    finish(window, qtbot)
    assert window.waveform.legend.item(0, 4).text() == "K"
    assert "(K)" in window.waveform.plot.getPlotItem().getAxis("left").labelText
    expected = 25 + 55 * np.exp(-5 / TAU)
    assert shown.item.canvas.unit == "degC"
    assert float(shown.item.canvas.text) == pytest.approx(expected, abs=0.01)
    assert plain.item.canvas.unit == "K/s"
    assert slider._link.read() == pytest.approx(25.0)
    assert not any(item.note.full for item in (shown, plain, slider))


def test_a_doubtful_unit_on_the_panel_is_explained_but_usable(window, qtbot, tmp_path):  # noqa: F811
    model, ids = cooling()
    show(window, tmp_path, model)
    item = window.panel.panel.add("number_display", {}, SignalBinding(ids["rate"], "y", "V"))
    finish(window, qtbot)
    assert item.linked
    assert "由模型推導是「K/s」" in item.note.full


def test_the_item_dialog_shows_the_unit_of_signals_and_parameters(qtbot):
    model, ids = cooling()
    volts = model.add("labcontrol.sources.constant", params={"value": Quantity(2, "V")})
    execution = Execution(Simulation(compile_model(model), 0.01), speed=None)
    dialog = ItemDialog(execution, model)
    qtbot.addWidget(dialog)

    def choose(kind, block, target):
        for box, wanted in (
            (dialog.type_box, kind),
            (dialog.block_box, block),
            (dialog.target_box, target),
        ):
            assert box.findData(wanted) >= 0
            box.setCurrentIndex(box.findData(wanted))
        return dialog.unit_edit.placeholderText()

    assert choose("slider", ids["ambient"], "value") == "與模型相同（K）"
    dialog.unit_edit.setText("degC")
    # 換成另一種物理量時，先前填的單位不適用。
    assert choose("slider", ids["rate"], "gain") == "與模型相同（1/s）"
    assert dialog.unit_edit.text() == ""
    dialog.unit_edit.setText("1/ms")
    assert choose("slider", volts, "value") == "與模型相同（V）"
    assert dialog.unit_edit.text() == ""
    assert choose("number_display", ids["rate"], "y") == "與模型相同（K/s）"


def test_a_doubtful_unit_in_a_drawing_is_explained(window, qtbot, tmp_path):  # noqa: F811
    model, ids = cooling()
    show(window, tmp_path, model)
    group = SignalsBinding((("x", SignalBinding(ids["rate"], "y", "V")),))
    item = window.panel.panel.add("animation", None, group)
    finish(window, qtbot)
    assert item.linked
    assert item.note.full.startswith("訊號 x：") and "K/s" in item.note.full
