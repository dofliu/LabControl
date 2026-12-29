"""以 °C 輸入的訊號源，以及記錄、CSV、工作區與面板使用推導得到的單位。"""

import csv

import numpy as np
import pytest

from labcontrol.apps.binding import (
    BindingError,
    ParamBinding,
    SignalBinding,
    SignalsBinding,
    ValueKind,
    link_param,
    link_signal,
    link_signals,
)
from labcontrol.apps.export import write_csv
from labcontrol.apps.results import result_variables
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.spec import ParameterError, ParamSpec
from labcontrol.core.units import Quantity, Temperature, entered_temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.linearization import choices
from labcontrol.engine.simulation import Simulation

ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE
Q = Quantity
TAU = 2.0


def cooling():
    """80 °C 的物體在 25 °C 的環境中冷卻；只用基本模組。"""
    model = Model(load_library())
    ambient = model.add("labcontrol.sources.constant", "環境", {"value": Q(25, "degC")})
    body = model.add("labcontrol.continuous.integrator", "物體", {"initial_value": Q(80, "degC")})
    gap = model.add("labcontrol.math.sum", "溫差", {"signs": "+-"})
    rate = model.add("labcontrol.math.gain", "散熱", {"gain": Q(-1 / TAU, "1/s")})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    model.connect((body, "y"), (gap, "u1"))
    model.connect((ambient, "y"), (gap, "u2"))
    model.connect((gap, "y"), (rate, "u"))
    model.connect((rate, "y"), (body, "u"))
    first, second = (p.name for p in model.node(scope).block.input_ports)
    model.connect((body, "y"), (scope, first))
    model.connect((gap, "y"), (scope, second))
    return model, {
        "ambient": ambient,
        "body": body,
        "gap": gap,
        "rate": rate,
        "scope": scope,
    }


def run(model, stop=3.0):
    with Simulation(compile_model(model), 0.01) as simulation:
        simulation.run(stop)
        return simulation.result


def source(type_id, **params):
    model = Model(load_library())
    block = model.add(f"labcontrol.{type_id}", "來源", params)
    if model.node(block).block.input_ports:
        model.connect((model.add("labcontrol.sources.constant"), "y"), (block, "u"))
    sink = model.add("labcontrol.output.terminator")
    model.connect((block, "y"), (sink, model.node(sink).block.input_ports[0].name))
    return model, block


def unit_of(model, block):
    signal = next(s for s in compile_model(model).signals if s.ref == (block, "y"))
    return signal.port.unit, signal.port.temperature


def warnings(model):
    return [p.error for p in model.check().problems if "只填數字" in p.error.reason]


# --- 輸入溫度 ---


@pytest.mark.parametrize(
    ("unit", "kind"),
    [
        ("degC", ABSOLUTE),
        ("°C", ABSOLUTE),
        ("℃", ABSOLUTE),
        ("degF", ABSOLUTE),
        ("delta_degC", DIFFERENCE),
        ("Δ°C", DIFFERENCE),
        ("K", None),
        ("mK", None),
        ("degC/s", None),
        ("V", None),
    ],
)
def test_the_way_a_unit_is_written_tells_the_kind_of_temperature(unit, kind):
    assert entered_temperature(unit) is kind


@pytest.mark.parametrize(
    ("type_id", "params", "kind", "value"),
    [
        ("sources.constant", {"value": Q(25, "°C")}, ABSOLUTE, 298.15),
        ("sources.constant", {"value": Q(77, "degF")}, ABSOLUTE, 298.15),
        ("sources.constant", {"value": Q(25, "delta_degC")}, DIFFERENCE, 25.0),
        ("sources.constant", {"value": Q(25, "K")}, None, 25.0),
        (
            "sources.step",
            {"initial_value": Q(20, "degC"), "final_value": Q(300, "K")},
            ABSOLUTE,
            293.15,
        ),
        (
            "sources.ramp",
            {"initial_value": Q(20, "degC"), "slope": Q(2, "K/s")},
            ABSOLUTE,
            293.15,
        ),
        (
            "sources.sine",
            {"bias": Q(20, "degC"), "amplitude": Q(5, "degC")},
            ABSOLUTE,
            293.15,
        ),
        (
            "sources.square",
            {"bias": Q(20, "degC"), "amplitude": Q(5, "K")},
            ABSOLUTE,
            298.15,
        ),
        (
            "sources.pulse",
            {"low": Q(20, "degC"), "high": Q(30, "degC")},
            ABSOLUTE,
            303.15,
        ),
        ("continuous.integrator", {"initial_value": Q(20, "degC")}, ABSOLUTE, 293.15),
        ("discrete.unit_delay", {"initial_value": Q(20, "degC")}, ABSOLUTE, 293.15),
        (
            "nonlinear.saturation",
            {"lower": Q(20, "degC"), "upper": Q(30, "degC"), "limit": "both"},
            ABSOLUTE,
            293.15,
        ),
        (
            "nonlinear.hysteresis",
            {"low_output": Q(20, "degC"), "high_output": Q(30, "degC")},
            ABSOLUTE,
            None,
        ),
    ],
)
def test_temperatures_are_entered_in_celsius(type_id, params, kind, value):
    model, block = source(type_id, **params)
    assert unit_of(model, block) == ("K", kind)
    assert not warnings(model)
    plan = compile_model(model)
    with Simulation(plan, 0.01) as simulation:
        simulation.run(0.0)
        at = next(i for i, s in enumerate(plan.signals) if s.ref == (block, "y"))
        if value is not None:
            assert simulation.signals[at] == pytest.approx(value, rel=1e-14)


def test_amplitudes_are_always_differences():
    model, block = source("sources.sine", amplitude=Q(9, "degF"), bias=Q(300, "K"))
    # 偏移的 300 K 看不出是溫度，因此輸出也不指明。
    assert unit_of(model, block) == ("K", None)
    assert model.node(block).block.params["amplitude"] == pytest.approx(5.0)


def test_temperatures_below_absolute_zero_are_refused():
    model = Model(load_library())
    for value in (Q(-273.16, "degC"), Q([20, -300], "degC"), Q(-460, "degF")):
        with pytest.raises(ParameterError, match="低於絕對零度"):
            model.add("labcontrol.sources.constant", params={"value": value})
    for value in (Q(-273.15, "degC"), Q(-459.67, "degF")):
        block = model.add("labcontrol.sources.constant", params={"value": value})
        assert model.node(block).block.params["value"] == 0.0
    # 溫差與其他單位可以是負的。
    model.add("labcontrol.sources.constant", params={"value": Q(-300, "delta_degC")})
    model.add("labcontrol.sources.constant", params={"value": Q(-300, "K")})


def test_factors_still_refuse_celsius():
    model = Model(load_library())
    with pytest.raises(ParameterError, match="無法判斷"):
        model.add("labcontrol.math.gain", params={"gain": Q(2, "degC")})


@pytest.mark.parametrize(
    ("type_id", "params", "names"),
    [
        ("sources.step", {"final_value": Q(25, "degC")}, "初始值"),
        ("sources.pulse", {"high": Q(25, "degC")}, "低位"),
        (
            "continuous.integrator",
            {"initial_value": Q(25, "degC"), "limit": "upper"},
            "上限",
        ),
        ("nonlinear.saturation", {"upper": Q(25, "degC"), "limit": "both"}, "下限"),
        ("nonlinear.dead_zone", {"upper": Q(25, "degC")}, "死區下限"),
        ("nonlinear.hysteresis", {"upper": Q(25, "degC")}, "下門檻"),
        ("nonlinear.hysteresis", {"high_output": Q(25, "degC")}, "低位輸出"),
    ],
)
def test_a_plain_number_next_to_a_temperature_is_pointed_out(type_id, params, names):
    model, _ = source(type_id, **params)
    (error,) = warnings(model)
    assert f"參數「{names}」只填數字" in error.reason
    assert model.check().ok  # 只是警告


def test_unused_limits_are_not_pointed_out():
    model, _ = source("continuous.integrator", initial_value=Q(25, "degC"))
    assert not warnings(model)
    model, _ = source("sources.step", final_value=Q(25, "V"))  # 0 V 和 0 相同
    assert not warnings(model)


def test_celsius_survives_saving():
    model, _ = cooling()
    again = parse_model(dump_model(model), load_library()).model
    assert dump_model(again) == dump_model(model)
    first, second = (run(m)["示波器"].series[0] for m in (model, again))
    assert np.array_equal(first.values, second.values)
    assert (second.unit, second.temperature) == ("K", ABSOLUTE)


# --- 記錄 ---


def test_records_use_the_derived_units_and_match_the_analytic_solution():
    model, _ = cooling()
    assert not model.check().problems
    record = run(model)["示波器"]
    body, gap = record.series
    assert (body.unit, body.temperature) == ("K", ABSOLUTE)
    assert (gap.unit, gap.temperature) == ("K", DIFFERENCE)
    expected = 55 * np.exp(-record.time / TAU)
    assert body.to("degC") == pytest.approx(25 + expected, abs=1e-5)
    assert gap.to("delta_degF") == pytest.approx(1.8 * expected, abs=1e-5)


def test_units_do_not_change_the_numbers():
    model, ids = cooling()
    plain = model.copy()
    plain.set_params(ids["ambient"], {"value": 298.15})
    plain.set_params(ids["body"], {"initial_value": 353.15})
    plain.set_params(ids["rate"], {"gain": -1 / TAU})
    a, b = run(model)["示波器"], run(plain)["示波器"]
    assert [s.unit for s in b.series] == [None, None]
    for one, other in zip(a.series, b.series, strict=True):
        assert np.array_equal(one.values, other.values)


def test_csv_headers_and_workspace_variables_have_the_units(tmp_path):
    model, _ = cooling()
    result = run(model)
    record = result["示波器"]
    write_csv(tmp_path / "a.csv", record)
    with open(tmp_path / "a.csv", encoding="utf-8-sig", newline="") as file:
        assert next(csv.reader(file)) == ["時間 [s]", "物體 [K]", "溫差 [K]"]
    body, gap = result_variables(result)
    assert (body.unit, body.temperature) == ("K", ABSOLUTE)
    assert gap.temperature is DIFFERENCE


def test_boolean_signals_have_no_derived_unit():
    model = Model(load_library())
    compare = model.add("labcontrol.logic.compare")
    for port in ("u1", "u2"):
        one = model.add("labcontrol.sources.constant", params={"value": Q(1, "V")})
        model.connect((one, "y"), (compare, port))
    signal = next(s for s in compile_model(model).signals if s.ref == (compare, "y"))
    assert (signal.port.unit, signal.derived) == (None, False)


def test_a_boolean_delay_ignores_the_unit_of_its_initial_value():
    model = Model(load_library())
    true = model.add("labcontrol.logic.compare")
    for port in ("u1", "u2"):
        model.connect((model.add("labcontrol.sources.constant"), "y"), (true, port))
    block = model.add(
        "labcontrol.discrete.unit_delay", params={"kind": "boolean", "initial_value": Q(1, "V")}
    )
    model.connect((true, "y"), (block, "u"))
    assert unit_of(model, block) == (None, None)


def test_only_missing_units_are_marked_as_derived():
    model, ids = cooling()
    clock = model.add("labcontrol.sources.clock")
    signals = {s.ref.block_id: s for s in compile_model(model).signals}
    assert not signals[clock].derived
    assert signals[ids["body"]].derived
    assert {c.ref.block_id: c.unit for c in choices(model)[0]}[ids["rate"]] == "K/s"


# --- 面板 ---


@pytest.fixture
def execution():
    model, ids = cooling()
    volts = model.add("labcontrol.sources.constant", "電壓", {"value": Q(2, "V")})
    kelvin = model.add("labcontrol.sources.constant", "不明", {"value": Q(300, "K")})
    execution = Execution(Simulation(compile_model(model), 0.01))
    execution.ids = {**ids, "volts": volts, "kelvin": kelvin}
    return execution


def signal_link(execution, name, unit=None):
    return link_signal(execution.simulation.plan, SignalBinding(execution.ids[name], "y", unit))


def param_link(execution, name, param, unit=None):
    binding = ParamBinding(execution.ids[name], param, unit)
    return link_param(execution, binding, ValueKind.NUMBER)


def test_displays_show_the_derived_unit_or_convert_it(execution):
    assert signal_link(execution, "body").unit == "K"
    celsius = signal_link(execution, "body", "degC")
    assert (celsius.unit, celsius.temperature, celsius.warning) == (
        "degC",
        ABSOLUTE,
        "",
    )
    values = [298.15] * len(execution.simulation.plan.signals)
    assert celsius.read(values) == pytest.approx(25.0)
    assert signal_link(execution, "gap", "degC").read(values) == pytest.approx(298.15)  # 溫差


def test_a_wrong_unit_for_a_derived_signal_is_only_a_warning(execution):
    link = signal_link(execution, "volts", "mA")
    assert "由模型推導是「V」" in link.warning
    values = [2.0] * len(execution.simulation.plan.signals)
    assert link.read(values) == pytest.approx(2000.0)  # 和先前的行為相同
    group = SignalsBinding((("x", SignalBinding(execution.ids["volts"], "y", "mA")),))
    assert link_signals(execution.simulation.plan, group).warning.startswith("訊號 x：")
    with pytest.raises(BindingError, match="無法辨識"):
        signal_link(execution, "volts", "nonsense")


def test_an_ambiguous_kelvin_signal_cannot_be_shown_in_celsius(execution):
    with pytest.raises(BindingError, match="無法判斷"):
        signal_link(execution, "kelvin", "degC")


def test_controls_use_the_unit_that_was_entered(execution):
    assert param_link(execution, "volts", "value").unit == "V"
    link = param_link(execution, "ambient", "value", "degC")
    assert link.read() == pytest.approx(25.0)
    link.write(30.0)
    assert link.read() == pytest.approx(30.0)
    assert execution.params(execution.ids["ambient"])["value"] == pytest.approx(303.15)
    assert "由模型推導是「V」" in param_link(execution, "volts", "value", "mA").warning
    assert not param_link(execution, "volts", "value", "mV").warning
    # 只寫 K 的參數，以 °C 調整時視為溫度。
    assert param_link(execution, "kelvin", "value", "degC").read() == pytest.approx(26.85)
    assert "溫差" in param_link(execution, "ambient", "value", "delta_degC").warning


@pytest.mark.parametrize("unit", ["degC", "K", "delta_degC"])
def test_an_amplitude_stays_a_difference_on_the_panel(unit):
    model, block = source("sources.sine", amplitude=Q(5, unit))
    execution = Execution(Simulation(compile_model(model), 0.01))
    link = link_param(execution, ParamBinding(block, "amplitude", "degC"), ValueKind.NUMBER)
    assert link.temperature is DIFFERENCE
    assert link.read() == pytest.approx(5.0)
    link.write(7.0)
    assert execution.params(block)["amplitude"] == pytest.approx(7.0)


def test_free_parameters_may_say_what_celsius_means():
    spec = ParamSpec("x", "名稱", 0.0, temperature=ABSOLUTE)
    assert spec.minimum is None  # 其他單位可以是負的
    assert spec.check(-5.0) == -5.0
    assert ParamSpec("x", "名稱", 1.0, unit="K", temperature=ABSOLUTE).minimum == 0.0
