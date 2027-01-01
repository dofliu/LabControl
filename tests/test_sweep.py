"""參數掃描：和逐一手動模擬、解析解與手算比對，以及失敗、中斷與不完整的紀錄。"""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from labcontrol.apps.checking import prepare
from labcontrol.apps.levels import group
from labcontrol.apps.sweep import (
    MAX_CASES,
    Measure,
    Metric,
    Parameter,
    SweepError,
    Trace,
    grid,
    run_sweep,
)
from labcontrol.blocks.library import load_library
from labcontrol.blocks.sources import Constant
from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, load_model, parse_model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, ParamSpec, PortSpec
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError
from labcontrol.engine.recording import ResultError

ROOT = Path(__file__).parents[1]
LIBRARY = load_library()
SCOPE = "labcontrol.output.scope"


def example(name):
    opened = load_model(ROOT / "examples" / f"{name}.lcmodel", LIBRARY)
    return opened.model, opened.settings


def by_name(model, name):
    return next(path for path, found, _ in model.walk() if found == name)


def signal_model(type_id, params=None, scope=None):
    """一個訊號源直接接到示波器。"""
    model = Model(LIBRARY)
    source = model.add(f"labcontrol.{type_id}", "來源", params)
    recorder = model.add(SCOPE, "示波器", scope)
    model.connect((source, "y"), (recorder, "u1"))
    return model, source, recorder


def custom_model(code):
    model = Model(LIBRARY)
    gain = model.add("labcontrol.sources.constant", "常數", {"value": 1})
    block = model.add("labcontrol.custom.python_function", "自訂", {"code": code, "values": [1]})
    recorder = model.add(SCOPE, "示波器")
    model.connect((gain, "y"), (block, "u1"))
    model.connect((block, "y1"), (recorder, "u1"))
    return model, gain, block, recorder


def values_of(result, metric=0):
    return [case.readings[metric].value for case in result.cases]


# --- 和手動模擬相同 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_every_case_is_bitwise_equal_to_a_manual_simulation(solver):
    model, _ = example("dc_motor_speed")
    settings = SimulationSettings(solver, "0.001", "0.2")
    kp, load = by_name(model, "速度控制器"), by_name(model, "電阻壓降")
    speed = Trace(by_name(model, "示波器"), "轉速")
    rows = grid([0.1, 0.2], [Quantity(1, "ohm"), Quantity(2500, "mohm")])
    before, records = dump_model(model, settings), []
    found = run_sweep(
        model,
        settings,
        [(kp, "kp"), (load, "gain")],
        rows,
        [Metric(Measure.MAXIMUM, speed), Metric(Measure.FINAL, speed)],
        on_case=lambda case, result: records.append(result),
    )
    assert dump_model(model, settings) == before
    assert len(found.cases) == len(records) == 4 and not found.interrupted
    for row, case, result in zip(rows, found.cases, records, strict=True):
        manual, _ = example("dc_motor_speed")
        manual.set_params(kp, {"kp": row[0]})
        manual.set_params(load, {"gain": row[1]})
        with prepare(manual, settings) as simulation:
            simulation.run(settings.stop_time)
        expected = simulation.result.records[0]
        assert np.array_equal(result.records[0].time, expected.time)
        for a, b in zip(result.records[0].series, expected.series, strict=True):
            assert np.array_equal(a.values, b.values)
        y = next(s.values for s in expected.series if s.name == "轉速")
        assert case.values == row
        assert [r.value for r in case.readings] == [y.max(), y[-1]]


def test_order_of_cases_does_not_matter():
    model, settings = example("rc_circuit")
    trace = Trace(by_name(model, "示波器"), "電容電壓")
    key = Parameter(by_name(model, "電阻"), "value")
    metrics = [Metric(Measure.FINAL, trace)]
    rows = [(Quantity(r, "ohm"),) for r in (500, 1000, 2000)]
    forward = values_of(run_sweep(model, settings, [key], rows, metrics))
    backward = values_of(run_sweep(model, settings, [key], rows[::-1], metrics))
    assert forward == backward[::-1] and len(set(forward)) == 3


def test_parameter_inside_nested_subsystems():
    model, settings = example("rc_circuit")
    flat = values_of(_sweep_resistance(model, settings))
    inner = group(model, [by_name(model, "電阻")])
    outer = group(model, [inner])
    path = by_name(model, next(n for p, n, _ in model.walk() if n.endswith("› 電阻")))
    assert path.count("/") == 2 and path.startswith(outer)
    before = dump_model(model)
    assert values_of(_sweep_resistance(model, settings)) == flat
    assert dump_model(model) == before


def _sweep_resistance(model, settings):
    path = next(p for p, name, _ in model.walk() if name.split(" › ")[-1] == "電阻")
    trace = Trace(by_name(model, "示波器"), "電容電壓")
    rows = [(Quantity(r, "kohm"),) for r in (1, 2)]
    return run_sweep(model, settings, [(path, "value")], rows, [Metric(Measure.FINAL, trace)])


# --- 解析解 ---


def test_rc_circuit_matches_the_analytic_solution():
    model, _ = example("rc_circuit")
    settings = SimulationSettings(step="0.0001", stop_time="0.2")
    scope = by_name(model, "示波器")
    voltage, current = Trace(scope, "電容電壓"), Trace(scope, "電流")
    resistances = [500.0, 1000.0]
    found = run_sweep(
        model,
        settings,
        [(by_name(model, "電阻"), "value")],
        [(Quantity(r, "ohm"),) for r in resistances],
        [
            Metric(Measure.FINAL, voltage, "mV"),
            Metric(Measure.RISE_TIME, voltage, "ms", start=0.01),
            Metric(Measure.SETTLING_TIME, voltage, start=0.01),
            Metric(Measure.OVERSHOOT, voltage, "%", start=0.01, maximum=1),
            Metric(Measure.MAXIMUM, current, "mA"),
            Metric(Measure.MEAN, current, start=0.01, stop=0.05),
            Metric(Measure.RMS, current, start=0.01, stop=0.05),
        ],
    )
    for r, case in zip(resistances, found.cases, strict=True):
        tau, peak = r * 10e-6, 5 / r
        value = [reading.value for reading in case.readings]
        assert value[0] == pytest.approx(5000 * (1 - math.exp(-0.19 / tau)), rel=1e-8)
        assert value[1] == pytest.approx(1000 * tau * math.log(9), rel=2e-3)
        assert value[2] == pytest.approx(tau * math.log(50), rel=2e-3)
        # 最終值是最後 10% 的平均，比最後一筆略小，因此不是剛好 0。
        assert value[3] == pytest.approx(0, abs=1e-3) and case.readings[3].passed is True
        assert value[4] == pytest.approx(1000 * peak, rel=1e-12)
        mean = peak * tau / 0.04 * (1 - math.exp(-0.04 / tau))
        square = peak**2 * tau / 2 / 0.04 * (1 - math.exp(-0.08 / tau))
        # 梯形法的相對誤差約為 (h/τ)²/12，h = 0.1 ms。
        assert value[5] == pytest.approx(mean, rel=1e-4)
        assert value[6] == pytest.approx(math.sqrt(square), rel=1e-3)


def test_mass_spring_damper_overshoot_and_limits():
    model, _ = example("mass_spring_damper")
    settings = SimulationSettings("rk4", "0.001", "8")
    scope = by_name(model, "示波器")
    names = [s.name for s in prepare(model, settings).result.records[0].series]
    position = next(n for n in names if "位置" in n or "位移" in n)
    dampings = [2.0, 6.0, 12.0]
    limit = 20
    found = run_sweep(
        model,
        settings,
        [(by_name(model, "阻尼"), "damping")],
        [(Quantity(c, "N*s/m"),) for c in dampings],
        [
            Metric(Measure.OVERSHOOT, Trace(scope, position), "%", maximum=limit, start=0.5),
            Metric(Measure.FINAL, Trace(scope, position), "mm", minimum=99, maximum=101),
        ],
    )
    for c, case in zip(dampings, found.cases, strict=True):
        zeta = c / 20  # m = 1 kg、k = 100 N/m
        expected = 100 * math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2))
        # 起始值與最終值由紀錄估計，因此容許 0.1 個百分點。
        assert case.readings[0].value == pytest.approx(expected, abs=0.1)
        assert case.readings[0].passed is (expected <= limit)
        assert case.readings[1].value == pytest.approx(100, abs=0.1)
        assert case.readings[1].passed is True
    assert [c.readings[0].passed for c in found.cases] == [False, False, True]
    assert np.array_equal(found.column(0), values_of(found))


def test_paired_rows_change_together():
    model, settings = example("rc_circuit")
    trace = Trace(by_name(model, "示波器"), "電容電壓")
    found = run_sweep(
        model,
        settings,
        [(by_name(model, "電阻"), "value"), (by_name(model, "電容"), "value")],
        [(Quantity(1, "kohm"), Quantity(10, "uF")), (Quantity(2, "kohm"), Quantity(5, "uF"))],
        [Metric(Measure.FINAL, trace)],
    )
    a, b = values_of(found)  # RC 相同
    assert a == pytest.approx(b, rel=1e-12)
    assert found.cases[1].text == "「電阻」的數值 = 2 kohm、「電容」的數值 = 5 uF"


# --- 指標 ---


def test_measures_of_a_sine_wave_by_hand():
    # 3 + 2 sin(2π t)，兩個週期
    model, source, scope = signal_model("sources.sine", {"amplitude": 2, "frequency": 1, "bias": 3})
    settings = SimulationSettings(step="0.001", stop_time="2")
    trace = Trace(scope)
    kinds = ("FINAL", "MAXIMUM", "MINIMUM", "MAGNITUDE", "RANGE", "MEAN", "RMS")
    found = run_sweep(
        model,
        settings,
        [(source, "bias")],
        [(3,), (-3,)],
        [Metric(Measure[k], trace) for k in kinds],
    )
    for bias, case in zip((3, -3), found.cases, strict=True):
        expected = [bias, bias + 2, bias - 2, 5, 4, bias, math.sqrt(bias**2 + 2)]
        assert [r.value for r in case.readings] == pytest.approx(expected, abs=1e-5)
        assert all(r.passed is None and r.error is None for r in case.readings)


def test_mean_is_weighted_by_time_when_the_step_varies():
    # 斜坡在 0.95 秒才開始；紀錄在那一刻多一筆，因此間隔不固定
    model, source, scope = signal_model("sources.ramp", {"slope": 1, "start_time": 0.95})
    settings = SimulationSettings("rk45", "0.1", "1")
    found = run_sweep(
        model, settings, [(source, "slope")], [(2,)], [Metric(Measure.MEAN, Trace(scope))]
    )
    assert values_of(found)[0] == pytest.approx(2 * 0.05**2 / 2, rel=1e-9)


def test_window_includes_both_ends_and_single_point():
    model, source, scope = signal_model("sources.ramp", {"slope": 1})
    settings = SimulationSettings(step="0.1", stop_time="1")
    trace = Trace(scope)
    found = run_sweep(
        model,
        settings,
        [(source, "slope")],
        [(1,)],
        [
            Metric(Measure.MINIMUM, trace, start=0.1 + 0.2, stop=0.7),  # 比 0.3 略大
            Metric(Measure.MAXIMUM, trace, start=0.3, stop=math.nextafter(0.7, 0)),
            Metric(Measure.FINAL, trace, stop=0.7),
            Metric(Measure.MEAN, trace, start=0.3, stop=0.3),
            Metric(Measure.MEAN, trace, start=0.31, stop=0.39),
        ],
    )
    readings = found.cases[0].readings
    assert [r.value for r in readings[:4]] == pytest.approx([0.3, 0.7, 0.7, 0.3])
    assert math.isnan(readings[4].value) and "沒有資料" in readings[4].error.reason


def test_temperature_is_measured_in_the_chosen_unit():
    model, source, scope = signal_model("sources.constant", {"value": Quantity(25, "degC")})
    trace, settings = Trace(scope), SimulationSettings(stop_time="1")
    found = run_sweep(
        model,
        settings,
        [(source, "value")],
        [(Quantity(25, "degC"),), (Quantity(-10, "degC"),)],
        [
            Metric(Measure.FINAL, trace, "degC"),
            Metric(Measure.MAGNITUDE, trace, "degC"),
            Metric(Measure.RANGE, trace, "degC"),
            Metric(Measure.FINAL, trace),
        ],
    )
    first, second = ([r.value for r in c.readings] for c in found.cases)
    assert first == pytest.approx([25, 25, 0, 298.15])
    assert second == pytest.approx([-10, 10, 0, 263.15])


def test_command_gives_the_step_time_and_steady_error():
    model = Model(LIBRARY)
    step = model.add("labcontrol.sources.step", "命令", {"final_value": 2, "step_time": 1})
    plant = model.add(
        "labcontrol.continuous.transfer_function",
        "受控體",
        {"numerator": [0.9], "denominator": [0.1, 1]},
    )
    scope = model.add(SCOPE, "示波器", {"inputs": 2})
    model.connect((step, "y"), (plant, "u"))
    model.connect((step, "y"), (scope, "u1"))
    model.connect((plant, "y"), (scope, "u2"))
    command, output = Trace(scope, "命令"), Trace(scope, "受控體")
    found = run_sweep(
        model,
        SimulationSettings(step="0.001", stop_time="4"),
        [(step, "final_value")],
        [(2,), (4,), (0,)],
        [
            Metric(Measure.STEADY_ERROR, output, command=command),
            Metric(Measure.RISE_TIME, output, command=command, maximum=1),
        ],
    )
    assert values_of(found)[:2] == pytest.approx([0.2, 0.4], rel=1e-6)
    assert values_of(found, 1)[:2] == pytest.approx([0.1 * math.log(9)] * 2, rel=1e-3)
    last = found.cases[2]  # 命令沒有改變：模擬完成，但沒有步階可以分析
    assert last.error is None and math.isnan(last.readings[1].value)
    assert last.readings[1].passed is False and "沒有改變" in last.readings[1].error.reason


def test_step_metric_without_a_steady_value_fails_the_limit():
    model, source, scope = signal_model("sources.ramp", {"slope": 1})
    metric = Metric(Measure.RISE_TIME, Trace(scope), start=0, maximum=5)
    found = run_sweep(
        model, SimulationSettings(stop_time="1"), [(source, "slope")], [(1,)], [metric]
    )
    reading = found.cases[0].readings[0]
    assert math.isnan(reading.value) and reading.passed is False  # 仍在上升，沒有最終值
    assert found.cases[0].error is None and reading.error is not None


@pytest.mark.parametrize(
    ("value", "passed"), [(1, True), (2, True), (0.999, False), (2.001, False)]
)
def test_limits_include_the_ends(value, passed):
    model, source, scope = signal_model("sources.constant")
    metric = Metric(Measure.FINAL, Trace(scope), minimum=1, maximum=2)
    found = run_sweep(
        model, SimulationSettings(stop_time="1"), [(source, "value")], [(value,)], [metric]
    )
    assert found.cases[0].readings[0].passed is passed


def test_vector_elements_and_boolean_signals():
    model = Model(LIBRARY)
    vector = model.add("labcontrol.sources.constant", "向量", {"value": [1, 2]})
    clock = model.add("labcontrol.sources.clock", "時鐘")
    level = model.add("labcontrol.sources.constant", "界線", {"value": 0.5})
    compare = model.add("labcontrol.logic.compare", "比較")
    scope = model.add(SCOPE, "示波器", {"inputs": 2})
    model.connect((vector, "y"), (scope, "u1"))
    model.connect((clock, "y"), (compare, "u1"))
    model.connect((level, "y"), (compare, "u2"))
    model.connect((compare, "y"), (scope, "u2"))
    settings = SimulationSettings(step="0.1", stop_time="1")
    metrics = [
        Metric(Measure.FINAL, Trace(scope, "向量(2)")),
        Metric(Measure.RANGE, Trace(scope, "比較")),
    ]
    found = run_sweep(model, settings, [(vector, "value")], [([3, 4],), ([5, 6],)], metrics)
    assert values_of(found) == [4, 6] and values_of(found, 1) == [1, 1]
    with pytest.raises(SweepError, match=re.escape("向量(1)")):
        run_sweep(
            model, settings, [(vector, "value")], [([3, 4],)], [Metric(Measure.FINAL, Trace(scope))]
        )


# --- 失敗時繼續 ---


def test_bad_values_are_reported_and_the_rest_continue():
    model, settings = example("mass_spring_damper")
    mass = by_name(model, "滑車")
    scope = by_name(model, "示波器")
    name = prepare(model, settings).result.records[0].series[0].name
    rows = [(Quantity(1, "kg"),), (Quantity(-1, "kg"),), (Quantity(1, "m"),), ("重",), (2,)]
    found = run_sweep(
        model, settings, [(mass, "mass")], rows, [Metric(Measure.FINAL, Trace(scope, name))]
    )
    assert [case.error is None for case in found.cases] == [True, False, False, False, True]
    assert found.failures == found.cases[1:4] and not found.interrupted
    assert found.cases[1].text == "「滑車」的質量 = -1 kg"
    for case in found.failures:
        assert case.error.block == "滑車"
        assert math.isnan(case.readings[0].value) and case.readings[0].error is case.error
    assert np.isnan(found.column(0)).tolist() == [False, True, True, True, False]


def test_divergence_keeps_the_partial_record():
    model = Model(LIBRARY)
    plant = model.add("labcontrol.continuous.integrator", "積分", {"initial_value": 1})
    gain = model.add("labcontrol.math.gain", "回授", {"gain": -1})
    scope = model.add(SCOPE, "示波器")
    model.connect((plant, "y"), (gain, "u"))
    model.connect((gain, "y"), (plant, "u"))
    model.connect((plant, "y"), (scope, "u1"))
    seen = []
    found = run_sweep(
        model,
        SimulationSettings("euler", "0.1", "100"),
        [(gain, "gain")],
        [(1e6,), (-1,)],
        [Metric(Measure.FINAL, Trace(scope), minimum=-1)],
        on_case=lambda case, result: seen.append(len(result.records[0].time)),
    )
    bad, good = found.cases
    assert bad.error is not None and bad.readings[0].passed is False
    assert 1 < seen[0] < 1001 and seen[1] == 1001
    assert good.readings[0].value == pytest.approx(0.9**1000, abs=1e-12)
    assert good.readings[0].passed is True


def test_exception_in_custom_code_does_not_stop_the_others():
    model, gain, _, scope = custom_model("def outputs(t, u, p):\n    return [1, 2, 3][int(u[0])]\n")
    model.approve_code(model.pending_code)
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(gain, "value")],
        [(7,), (1,)],
        [Metric(Measure.FINAL, Trace(scope))],
    )
    assert found.cases[0].error is not None
    assert values_of(found)[1] == 2


def test_unexpected_exception_in_a_block_does_not_stop_the_others(monkeypatch):
    model, source, scope = signal_model("sources.constant")
    original = Constant.outputs

    def outputs(self, t, u, xc, xd):
        if self.params["value"] == 7:
            raise RuntimeError("外掛的缺陷")
        return original(self, t, u, xc, xd)

    monkeypatch.setattr(Constant, "outputs", outputs)
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(source, "value")],
        [(7,), (8,)],
        [Metric(Measure.FINAL, Trace(scope))],
    )
    assert "RuntimeError：外掛的缺陷" in found.cases[0].error.reason
    assert values_of(found)[1] == 8


def test_code_without_consent_is_never_run(tmp_path):
    marker = tmp_path / "執行過"
    code = f"open({str(marker)!r}, 'w').close()\ndef outputs(t, u, p):\n    return u[0]\n"
    model, gain, _, scope = custom_model(code)
    with pytest.raises(CompileError, match="尚未同意執行"):
        run_sweep(
            model,
            SimulationSettings(stop_time="1"),
            [(gain, "value")],
            [(1,)],
            [Metric(Measure.FINAL, Trace(scope))],
        )
    assert not marker.exists() and model.pending_code


def test_parameters_of_one_block_are_changed_together():
    model, source, scope = signal_model("sources.constant", {"value": 50})
    limiter = model.add("labcontrol.nonlinear.saturation", "飽和", {"lower": 0, "upper": 1})
    model.disconnect((scope, "u1"))
    model.connect((source, "y"), (limiter, "u"))
    model.connect((limiter, "y"), (scope, "u1"))
    # 先改下限會暫時大於原本的上限
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(limiter, "lower"), (limiter, "upper")],
        [(10, 20), (20, 10)],
        [Metric(Measure.FINAL, Trace(scope))],
    )
    assert values_of(found)[0] == 20
    assert found.cases[1].error.block == "飽和"


def test_missing_unit_in_a_swept_value_is_reported():
    model, source, scope = signal_model("sources.constant", {"value": Quantity(1, "V")})
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(source, "value")],
        [(Quantity(2, "V"),), (3,)],
        [Metric(Measure.FINAL, Trace(scope), "mV", maximum=5000)],
    )
    good, bad = (case.readings[0] for case in found.cases)
    assert good.value == pytest.approx(2000) and good.passed
    assert math.isnan(bad.value) and "沒有單位" in bad.error.reason and bad.passed is False


def test_nan_in_the_signal_is_not_ignored():
    model = Model(LIBRARY)
    top = model.add("labcontrol.sources.clock", "時鐘")
    bottom = model.add("labcontrol.sources.clock", "分母")
    ratio = model.add("labcontrol.math.product", "相除", {"operations": "*/"})
    scope = model.add(SCOPE, "示波器")
    ports = [p.name for p in model.node(ratio).block.input_ports]
    model.connect((top, "y"), (ratio, ports[0]))
    model.connect((bottom, "y"), (ratio, ports[1]))
    model.connect((ratio, "y"), (scope, "u1"))
    metrics = [Metric(m, Trace(scope)) for m in (Measure.MAXIMUM, Measure.FINAL)]
    metrics.append(Metric(Measure.OVERSHOOT, Trace(scope), start=0))
    found = run_sweep(model, SimulationSettings(stop_time="1"), [(scope, "every")], [(1,)], metrics)
    worst, final, step = found.cases[0].readings
    assert "NaN" in worst.error.reason and "NaN" in step.error.reason
    assert final.value == 1  # 只有時刻 0 是 0/0


# --- 不完整的紀錄 ---


def test_dropped_records_never_give_a_wrong_maximum(recwarn):
    # 1 − t：最大值在時刻 0，只保留最新的資料時已經遺失
    limits = {"limit": 20}
    model, source, scope = signal_model("sources.ramp", {"slope": -1, "initial_value": 1}, limits)
    trace, settings = Trace(scope), SimulationSettings(step="0.01", stop_time="1")
    metrics = [
        Metric(Measure.MAXIMUM, trace),
        Metric(Measure.MAXIMUM, trace, start=0.5),
        Metric(Measure.MAXIMUM, trace, start=0.9),
        Metric(Measure.FINAL, trace),
        Metric(Measure.OVERSHOOT, trace, start=0.9),
    ]
    keep = [("latest",), ("first",)]
    found = run_sweep(model, settings, [(scope, "keep")], keep, metrics)
    latest, first = (case.readings for case in found.cases)
    assert [r.error is None for r in latest] == [False, False, True, True, False]
    assert all("筆數上限" in r.error.reason for r in latest if r.error is not None)
    assert latest[2].value == pytest.approx(0.1) and latest[3].value == pytest.approx(0, abs=1e-12)
    assert all(r.error is not None and "筆數上限" in r.error.reason for r in first)
    early = [Metric(Measure.MINIMUM, trace, stop=0.1), Metric(Measure.FINAL, trace, stop=0.5)]
    found = run_sweep(model, settings, [(scope, "keep")], keep[1:], early)
    assert found.cases[0].readings[0].value == pytest.approx(0.9)
    assert found.cases[0].readings[1].error is not None
    assert not recwarn.list


def test_final_value_notes_an_earlier_last_record():
    model, source, _ = signal_model("sources.ramp", {"slope": 1}, {"every": 3})
    full = model.add(SCOPE, "完整")
    model.connect((source, "y"), (full, "u1"))
    sparse = by_name(model, "示波器")
    found = run_sweep(
        model,
        SimulationSettings(step="0.1", stop_time="1"),
        [(source, "slope")],
        [(1,)],
        [Metric(Measure.FINAL, Trace(sparse)), Metric(Measure.FINAL, Trace(full))],
    )
    early, last = found.cases[0].readings
    assert early.value == pytest.approx(0.9) and "0.9 秒" in early.notes[0]
    assert last.value == pytest.approx(1) and last.notes == ()


# --- 中斷 ---


def test_cancel_in_the_middle_keeps_finished_cases():
    model, source, scope = signal_model("sources.constant")
    settings = SimulationSettings(step="0.01", stop_time="1")  # 每次查詢 1 + 101 次
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls > 250

    found = run_sweep(
        model,
        settings,
        [(source, "value")],
        [(v,) for v in range(5)],
        [Metric(Measure.FINAL, Trace(scope))],
        cancelled=cancelled,
    )
    assert values_of(found) == [0, 1] and found.interrupted and found.total == 5
    assert calls == 251  # 立即停止，不會算完剩下的


def test_cancel_before_the_first_case():
    model, source, scope = signal_model("sources.constant")
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(source, "value")],
        [(1,)],
        [Metric(Measure.FINAL, Trace(scope))],
        cancelled=lambda: True,
    )
    assert found.cases == () and found.interrupted and len(found.column(0)) == 0


def test_cancel_works_when_no_case_can_start():
    model, settings = example("mass_spring_damper")
    name = prepare(model, settings).result.records[0].series[0].name
    done = []
    found = run_sweep(
        model,
        settings,
        [(by_name(model, "滑車"), "mass")],
        [(-1,)] * 5,
        [Metric(Measure.FINAL, Trace(by_name(model, "示波器"), name))],
        cancelled=lambda: len(done) == 2,
        on_case=lambda case, result: done.append(result),
    )
    assert len(found.cases) == 2 and done == [None, None] and found.interrupted


def test_editing_the_model_while_running_has_no_effect():
    model, source, scope = signal_model("sources.constant", {"value": 1})
    gain = model.add("labcontrol.math.gain", "增益", {"gain": 2})
    model.disconnect((scope, "u1"))
    model.connect((source, "y"), (gain, "u"))
    model.connect((gain, "y"), (scope, "u1"))
    found = run_sweep(
        model,
        SimulationSettings(stop_time="1"),
        [(source, "value")],
        [(1,), (2,)],
        [Metric(Measure.FINAL, Trace(scope))],
        on_case=lambda *_: model.set_params(gain, {"gain": 100}),
    )
    assert values_of(found) == [2, 4]


# --- 設定有誤時立即拒絕 ---


def refused(match, error=LabControlError, **changes):
    model, source, scope = signal_model("sources.constant", {"value": Quantity(1, "V")})
    options = {
        "parameters": [(source, "value")],
        "rows": [(Quantity(1, "V"),)],
        "metrics": [Metric(Measure.FINAL, Trace(scope))],
        "settings": SimulationSettings(stop_time="1"),
    } | {k: v(source, scope) if callable(v) else v for k, v in changes.items()}
    with pytest.raises(error, match=f"(?s){match}"):
        run_sweep(
            model,
            options["settings"],
            options["parameters"],
            options["rows"],
            options["metrics"],
            on_case=lambda *_: pytest.fail("不應開始模擬"),
        )


def test_wrong_settings_are_refused_before_simulating():
    refused("至少指定一個參數", parameters=[])
    refused("指定了兩次", parameters=lambda s, r: [(s, "value")] * 2, rows=[(1, 1)])
    refused("沒有識別碼", parameters=[("b99", "value")])
    refused("沒有參數「gain」.*value", parameters=lambda s, r: [(s, "gain")])
    refused("沒有要模擬的數值", rows=[])
    refused("第 2 次有 2 個數值", rows=[(1,), (1, 2)])
    refused("超過上限", rows=[(1,)] * (MAX_CASES + 1))
    refused("沒有指定指標", metrics=[])
    refused("沒有記錄模組", metrics=lambda s, r: [Metric(Measure.FINAL, Trace(s))])
    refused("沒有訊號「無」.*來源", metrics=lambda s, r: [Metric(Measure.FINAL, Trace(r, "無"))])
    refused("不能換算", metrics=lambda s, r: [Metric(Measure.FINAL, Trace(r), "A")])
    refused("不能換算", metrics=lambda s, r: [Metric(Measure.RISE_TIME, Trace(r), "V", start=0)])
    refused("2 秒不在模擬的", metrics=lambda s, r: [Metric(Measure.FINAL, Trace(r), stop=2)])
    refused("整數倍", settings=SimulationSettings(step="0.3", stop_time="1"))


def test_unit_needs_a_signal_with_a_unit():
    model, source, scope = signal_model("sources.constant", {"value": 1})
    settings = SimulationSettings(stop_time="1")
    with pytest.raises(ResultError, match="沒有指定單位"):
        run_sweep(
            model, settings, [(source, "value")], [(1,)], [Metric(Measure.FINAL, Trace(scope), "V")]
        )


def test_text_parameters_cannot_be_swept():
    model, _, block, scope = custom_model("def outputs(t, u, p):\n    return u[0]\n")
    model.approve_code(model.pending_code)
    with pytest.raises(SweepError, match="是文字"):
        run_sweep(
            model,
            SimulationSettings(stop_time="1"),
            [(block, "code")],
            [("def outputs(t, u, p):\n    return 2\n",)],
            [Metric(Measure.FINAL, Trace(scope))],
        )


def test_metric_settings_are_checked():
    trace = Trace("b1")
    for match, options in (
        ("下限大於上限", {"measure": Measure.FINAL, "minimum": 2, "maximum": 1}),
        ("有限的數值", {"measure": Measure.FINAL, "maximum": math.nan}),
        ("晚於", {"measure": Measure.FINAL, "start": 2, "stop": 1}),
        ("不使用命令", {"measure": Measure.FINAL, "command": trace}),
        ("不知道步階的時刻", {"measure": Measure.OVERSHOOT}),
        ("需要命令", {"measure": Measure.STEADY_ERROR, "start": 0}),
    ):
        with pytest.raises(SweepError, match=match):
            Metric(signal=trace, **options)


def test_grid_lists_every_combination_and_has_a_limit():
    assert grid([1, 2], "ab") == ((1, "a"), (1, "b"), (2, "a"), (2, "b"))
    with pytest.raises(SweepError, match="沒有要模擬的數值"):
        grid([1], [])
    with pytest.raises(SweepError, match="沒有要模擬的數值"):
        grid()
    with pytest.raises(SweepError, match="超過上限"):  # 先檢查個數，不會用盡記憶體
        grid(*[range(1000)] * 5)


def test_step_metrics_stop_before_a_later_change():
    # 0.2 秒到 1；0.6 秒再加 1。只分析第一段時沒有超越量
    model = Model(LIBRARY)
    steps = [
        model.add("labcontrol.sources.step", f"步階 {i}", {"step_time": t})
        for i, t in enumerate((0.2, 0.6), 1)
    ]
    total = model.add("labcontrol.math.sum", "相加", {"signs": "++"})
    scope = model.add(SCOPE, "示波器")
    for i, step in enumerate(steps, 1):
        model.connect((step, "y"), (total, f"u{i}"))
    model.connect((total, "y"), (scope, "u1"))
    found = run_sweep(
        model,
        SimulationSettings(step="0.01", stop_time="1"),
        [(steps[0], "final_value")],
        [(1,), (3,)],
        [
            Metric(Measure.SETTLING_TIME, Trace(scope), start=0.2, stop=0.5),
            Metric(Measure.SETTLING_TIME, Trace(scope), start=0.2),
        ],
    )
    for case in found.cases:
        first, whole = (r.value for r in case.readings)
        assert first < 0.02 and whole == pytest.approx(0.4, abs=0.011)


def test_unknown_command_signal_is_refused_before_simulating():
    refused(
        "沒有訊號「無」",
        metrics=lambda s, r: [Metric(Measure.RISE_TIME, Trace(r), command=Trace(r, "無"))],
    )


def test_unusable_block_reports_its_own_reason():
    model, source, scope = signal_model("sources.constant")
    text = dump_model(model).replace("labcontrol.sources.constant", "other.plugin.source")
    opened = parse_model(text, LIBRARY).model
    reason = opened.node(source).problem.reason
    with pytest.raises(LabControlError, match=re.escape(reason)) as caught:
        run_sweep(
            opened,
            SimulationSettings(stop_time="1"),
            [(source, "value")],
            [(1,)],
            [Metric(Measure.FINAL, Trace(scope))],
        )
    assert caught.value is not None and not isinstance(caught.value, SweepError)


def test_enum_signals_are_refused():
    mode = EnumSpec("模式", {0: "停止", 1: "運轉"})

    class ModeSource(Block):
        spec = BlockSpec(
            "test.sweep.mode",
            "模式",
            "測試",
            "固定的列舉",
            outputs=(PortSpec("y", "模式", SignalKind.ENUM, enum=mode),),
            params=(ParamSpec("value", "數值", 1.0),),
        )

        def outputs(self, t, u, xc, xd):
            return (1,)

    registry = load_library()
    registry.register([ModeSource])
    model = Model(registry)
    source, scope = model.add("test.sweep.mode", "來源"), model.add(SCOPE, "示波器")
    model.connect((source, "y"), (scope, "u1"))
    with pytest.raises(SweepError, match="是列舉"):
        run_sweep(
            model,
            SimulationSettings(stop_time="1"),
            [(source, "value")],
            [(1,)],
            [Metric(Measure.FINAL, Trace(scope))],
        )


# --- 使用說明 ---


def test_user_guide_example_prints_what_it_says(capsys):
    text = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    section = text.split("\n## 參數掃描\n")[1].split("\n## ")[0]
    code, output = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", section, re.S).groups()
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
