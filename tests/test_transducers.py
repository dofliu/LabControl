"""輸出電壓或電流的感測器與換算。

預期值由 IEC 60751 的電阻表、係數公式的數值求根、分壓電路與手算取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.optimize import brentq
from test_mechanical import LIBRARY, Net

from labcontrol.blocks.transducers import (
    AnalogScaling,
    LoadCell,
    ResistanceThermometer,
    ThermometerReading,
    Transmitter,
)
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import PortRef, Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.linearization import linearize, operating_point

Q = Quantity
EMPTY = np.empty(0)
ICE = 273.15
LOOP = {"signal": "current", "low": 0, "high": Q(10, "bar")}  # 4–20 mA，0–10 bar
# 3.8 與 20.5 mA
NAMUR = {"under": 0.2 / 16, "over": 0.5 / 16}
PT100 = {"element": "platinum", "resistance": 100, "series": 1000, "supply": 3.3}
STEINHART = {"element": "steinhart"}
PT_RANGE = {"lower": Q(-200, "degC"), "upper": Q(850, "degC")}


def out(kind, value, **params):
    return kind("甲", params).outputs(0.0, (np.float64(value),), EMPTY, EMPTY)


def warnings(net):
    return [str(p.error) for p in net.model.check().problems if p.severity is Severity.WARNING]


# --- 線性傳送器與換算 ---


@pytest.mark.parametrize(
    ("bar", "milliamp"),
    [(0, 4), (2.5, 8), (10, 20), (-0.1, 3.84), (10.2, 20.32), (-5, 3.8), (99, 20.5)],
)
def test_current_loop_by_hand(bar, milliamp):
    """每 bar 是 1.6 mA；超出量程時停在 3.8 與 20.5 mA。"""
    (current,) = out(Transmitter, bar * 1e5, **LOOP, **NAMUR)
    assert current == pytest.approx(milliamp / 1000, rel=1e-12)


def test_without_margin_the_output_stops_at_the_ends():
    for value, volt in ((-1, 0.5), (0, 0.5), (3, 2.5), (6, 4.5), (1e9, 4.5)):
        (y,) = out(Transmitter, value, high=6, voltage_low=0.5, voltage_high=4.5)
        assert y == pytest.approx(volt, rel=1e-14)


def test_scaling_by_hand():
    """1–5 V 對應 −50 到 150 °C，每伏特 50 °C。"""
    span = {"low": Q(-50, "degC"), "high": Q(150, "degC"), "voltage_low": 1}
    for volt, celsius, outside in (
        (1, -50, False),
        (2.5, 25, False),
        (5, 150, False),
        (0, -50, True),
        (0.99, -50, True),
        (5.01, 150, True),
    ):
        y, flag = out(AnalogScaling, volt, **span)
        assert y == pytest.approx(ICE + celsius, abs=1e-10)
        assert flag == outside


def test_reading_outside_the_margin_is_reported():
    """餘裕以內的讀值繼續換算，不算超出；斷線的 0 mA 一定會超出。"""
    for milliamp, bar, outside in (
        (3.9, -0.0625, False),
        (20.4, 10.25, False),
        (3.6, -0.125, True),
        (21, 10.3125, True),
        (0, -0.125, True),
    ):
        y, flag = out(AnalogScaling, milliamp / 1000, **LOOP, **NAMUR)
        assert y == pytest.approx(bar * 1e5, abs=1e-6)
        assert flag == outside


@pytest.mark.parametrize("seed", range(30))
def test_transmitter_and_scaling_are_inverse(seed):
    """包含反向的量程與輸出；停在上下限的訊號換算後也停在量程的上下限，而且不算超出。"""
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(["voltage", "current"]))
    low, high, start, end = rng.normal(0, 10 ** rng.uniform(-3, 6), 4)
    params = {"low": low, "high": high, "signal": kind, "under": 0.1, "over": 0.3}
    params |= {f"{kind}_low": start, f"{kind}_high": end}
    for place in (-0.5, -0.1, -0.05, *rng.uniform(0, 1, 5), 1.2, 1.3, 7):
        (signal,) = out(Transmitter, low + place * (high - low), **params)
        back, outside = out(AnalogScaling, signal, **params)
        expected = low + min(max(place, -0.1), 1.3) * (high - low)
        assert back == pytest.approx(expected, abs=1e-9 * max(abs(low), abs(high)))
        assert not outside


def test_current_loop_to_analog_input():
    """壓力 → 4–20 mA → 250 Ω → 類比輸入 → 換算；0–10 bar 對應 1–5 V。"""
    net = Net()
    pressure = net.add(
        "sources.ramp", "壓力", {"slope": Q(2, "bar/s"), "initial_value": Q(1, "bar")}
    )
    sensor = net.add("sensors.transmitter", "傳送器", LOOP, u=(pressure, "y"))
    load = net.add("math.gain", "250 Ω", {"gain": Q(250, "ohm")}, u=(sensor, "y"))
    board = net.add("hardware.analog_input", "類比輸入", {"period": 0.1}, u=(load, "y"))
    scale = {"low": 0, "high": Q(10, "bar"), "voltage_low": 1}
    reading = net.add("sensors.analog_scaling", "換算", scale, u=(board, "y"))
    net.add("output.scope", "紀錄", {"inputs": 1}, u1=(reading, "y"))
    assert warnings(net) == []
    t, volt, value, outside = net.run((load, "y"), (reading, "y"), (reading, "outside"), stop=6)
    expected = np.minimum(1e5 * (1 + 2 * t), 1e6)
    assert volt == pytest.approx(1 + 4 * expected / 1e6, rel=1e-12)
    held = np.minimum(1e5 * (1 + 2 * np.floor(t * 10 + 1e-6) / 10), 1e6)
    assert value == pytest.approx(held, rel=1e-9)
    assert not outside.any()


def test_units_are_checked():
    net = Net()
    level = net.add("sources.constant", "水位", {"value": Q(1, "m")})
    net.add("sensors.transmitter", "傳送器", {"low": 0, "high": Q(2, "bar")}, u=(level, "y"))
    assert any("單位" in text for text in warnings(net))
    net = Net()
    net.add("sensors.analog_scaling", "換算", {"low": 0, "high": Q(100, "degC")}, u=Q(1, "V"))
    assert any("-273.15" in text for text in warnings(net))  # 起點只填 0 時是 0 K
    net = Net()
    scale = net.add(
        "sensors.analog_scaling",
        "換算",
        {"low": Q(0, "L/min"), "high": Q(30, "L/min")},
        u=Q(1, "V"),
    )
    assert net.model.check().units[PortRef(scale, "y")].text == "m**3/s"


def test_signal_kind_decides_the_ports():
    for kind, unit in (("voltage", "V"), ("current", "A")):
        assert Transmitter("甲", {"signal": kind}).output_ports[0].unit == unit
        assert AnalogScaling("甲", {"signal": kind}).input_ports[0].unit == unit


# --- 荷重元 ---


def test_load_cell_by_hand():
    """2 mV/V、5 V：滿載時 10 mV，放大 400 倍是 4 V。"""
    cell = {"capacity": Q(5, "kgf"), "sensitivity": Q(2, "mV/V")}
    full = 5 * 9.80665
    for force, volt in ((0, 0), (full / 2, 2), (full, 4), (1.25 * full, 5), (9 * full, 5), (-1, 0)):
        assert out(LoadCell, force, **cell) == pytest.approx((volt,), abs=1e-12)
    bridge = out(LoadCell, full, **cell, gain=1, lower=-1)
    assert bridge == pytest.approx((0.01,), rel=1e-12)
    # 參考電壓 2.5 V、零點 0.1 mV/V（0.2 V）、受壓為負
    both = cell | {"reference": 2.5, "zero": Q(0.1, "mV/V"), "sensitivity": Q(-2, "mV/V")}
    assert out(LoadCell, full / 4, **both) == pytest.approx((2.5 + 0.2 - 1,), rel=1e-12)
    assert out(LoadCell, full / 4, **both, excitation=10) == pytest.approx((0.9,), rel=1e-12)


def test_load_cell_reading_is_converted_by_two_points():
    """以沒有受力與已知重量時的電壓校正，換算包含零點輸出。"""
    cell = {"capacity": 50, "zero": 1e-4}
    (empty,), (loaded,) = (out(LoadCell, f, **cell) for f in (0, 20))
    scale = {"low": 0, "high": 20, "voltage_low": empty, "voltage_high": loaded, "over": 1}
    for force in (0, 3.7, 20, 33):
        (volt,) = out(LoadCell, force, **cell)
        assert out(AnalogScaling, volt, **scale)[0] == pytest.approx(force, abs=1e-9)


# --- 熱敏電阻與白金電阻 ---


# IEC 60751 的 Pt100 電阻表，準確到 0.01 Ω
@pytest.mark.parametrize(
    ("celsius", "ohm"),
    [
        (-200, 18.52),
        (-100, 60.26),
        (-50, 80.31),
        (0, 100.0),
        (25, 109.73),
        (100, 138.51),
        (200, 175.86),
        (400, 247.09),
        (850, 390.48),
    ],
)
def test_pt100_follows_the_standard_table(celsius, ohm):
    _, resistance = out(ResistanceThermometer, ICE + celsius, **PT100, **PT_RANGE)
    assert resistance == pytest.approx(ohm, abs=0.0051)


def test_beta_thermistor_by_hand():
    """B 的定義：兩個溫度的電阻比取對數，除以溫度倒數的差。"""
    _, cold = out(ResistanceThermometer, ICE + 25)
    _, hot = out(ResistanceThermometer, ICE + 85)
    assert cold == pytest.approx(1e4, rel=1e-14)
    assert math.log(cold / hot) / (1 / 298.15 - 1 / 358.15) == pytest.approx(3950, rel=1e-12)
    assert hot == pytest.approx(1086, abs=1)


@pytest.mark.parametrize("c", [8.76741e-8, 1e-12, 0.0, 3e-6])
def test_coefficients_follow_the_equation(c):
    """以數值求根由 1/T = A + B ln R + C (ln R)³ 找電阻。"""
    a, b = 1.129148e-3, 2.34125e-4
    for kelvin in np.linspace(ICE - 40, ICE + 125, 12):
        x = brentq(lambda x, k=kelvin: a + b * x + c * x**3 - 1 / k, -50, 50, xtol=1e-14)
        _, resistance = out(ResistanceThermometer, kelvin, **STEINHART, c=c)
        assert resistance == pytest.approx(math.exp(x), rel=1e-10)
    if c == 8.76741e-8:
        assert out(ResistanceThermometer, 298.15, **STEINHART)[1] == pytest.approx(1e4, rel=1e-3)


@pytest.mark.parametrize("params", [{}, STEINHART, PT100])
def test_divider_voltage_satisfies_the_circuit(params):
    """兩個電阻的電流相同，電壓的和是電源電壓。"""
    supply, series = params.get("supply", 5), params.get("series", 1e4)
    for celsius in (-40, 0, 30, 125):
        ground, r = out(ResistanceThermometer, ICE + celsius, **params)
        high, same = out(ResistanceThermometer, ICE + celsius, **params, position="supply")
        assert r == same
        assert ground / r == pytest.approx((supply - ground) / series, rel=1e-12)
        assert high / series == pytest.approx((supply - high) / r, rel=1e-12)


@pytest.mark.parametrize("position", ["ground", "supply"])
@pytest.mark.parametrize("params", [{}, STEINHART, {**STEINHART, "c": 0}, {**PT100, **PT_RANGE}])
def test_temperature_and_voltage_are_inverse(params, position):
    params = params | {"position": position}
    block = ResistanceThermometer("甲", params)
    lower, upper = block.params["lower"], block.params["upper"]
    for kelvin in np.linspace(lower, upper, 41):
        volt, _ = out(ResistanceThermometer, kelvin, **params)
        back, outside = out(ThermometerReading, volt, **params)
        assert back == pytest.approx(kelvin, abs=1e-8)
        assert not outside


@pytest.mark.parametrize("position", ["ground", "supply"])
@pytest.mark.parametrize("params", [{}, STEINHART, PT100])
def test_outside_the_range_it_stops_at_the_limits(params, position):
    params = params | {"position": position, "lower": Q(-20, "degC"), "upper": Q(80, "degC")}
    lower, upper = ICE - 20, ICE + 80
    at = {x: out(ResistanceThermometer, x, **params) for x in (lower, upper)}
    assert out(ResistanceThermometer, 1, **params) == at[lower]
    assert out(ResistanceThermometer, 5000, **params) == at[upper]
    # 熱敏電阻受熱時電阻下降，白金電阻上升；換到另一側時電壓的方向相反。
    rising = (params.get("element") == "platinum") == (position == "ground")
    supply = params.get("supply", 5)
    for volt, celsius in ((0, -20), (supply, 80)) if rising else ((0, 80), (supply, -20)):
        kelvin, outside = out(ThermometerReading, volt, **params)
        assert kelvin == pytest.approx(ICE + celsius, abs=1e-9)
        assert outside


def test_not_a_number_is_passed_on():
    for params in ({}, STEINHART, PT100):
        assert np.isnan(out(ResistanceThermometer, math.nan, **params)).all()
        value, outside = out(ThermometerReading, math.nan, **params)
        assert math.isnan(value)
        assert not outside


# --- 在模型中使用 ---


@pytest.mark.parametrize("solver", ["rk45", "radau"])
def test_variable_step_stops_where_the_output_saturates(solver):
    """正弦波超過上下限的時刻由 asin 手算。"""
    net = Net()
    wave = net.add("sources.sine", "波", {"amplitude": 2, "frequency": 1 / math.tau})
    sensor = net.add("sensors.transmitter", "甲", {"low": -1, "over": 0.25}, u=(wave, "y"))
    lag = net.add("continuous.integrator", "積分", u=(sensor, "y"))
    t, _ = net.run((lag, "y"), stop=3, step="0.2", solver=solver, rtol=1e-8, atol=1e-10)
    first = math.asin(1.5 / 2)
    assert np.abs(t - first).min() < 1e-8
    assert np.abs(t - (math.pi - first)).min() < 1e-8


@pytest.mark.parametrize(
    ("kind", "ends"),
    [
        (AnalogScaling, (0, 5)),
        (LoadCell, (0, 62.5)),
        (ResistanceThermometer, (ICE - 40, ICE + 125)),
        (ThermometerReading, tuple(out(ResistanceThermometer, ICE + c)[0] for c in (125, -40))),
    ],
)
def test_every_bend_is_a_zero_crossing(kind, ends):
    """經過每個上下限時，至少有一個值變號；範圍以內都不變號。"""
    block = kind("甲")
    h = 1e-3 * (ends[1] - ends[0])
    at = [
        np.sign(block.zero_crossings(0.0, (np.float64(x),), EMPTY, EMPTY))
        for x in (ends[0] - h, ends[0] + h, ends[1] - h, ends[1] + h)
    ]
    assert (at[0] != at[1]).any()
    assert (at[1] == at[2]).all()
    assert (at[2] != at[3]).any()


def test_rounding_at_the_limits_is_not_reported():
    """電壓只因捨入誤差超過上下限時不算超出，溫度也不會超過上下限。"""
    for element in ({}, STEINHART, PT100):
        for celsius in np.linspace(-37.3, 121.7, 60):
            for side, step in (("lower", 1), ("upper", -1)):
                other = "upper" if side == "lower" else "lower"
                limit = ICE + celsius
                params = element | {side: limit, other: limit + 7 * step}
                volt, _ = out(ResistanceThermometer, limit, **params)
                for error, outside in ((1e-9, False), (-1e-9, False), (1e-3, None), (-1e-3, None)):
                    kelvin, flag = out(ThermometerReading, volt + error, **params)
                    assert (kelvin - limit) * step >= 0
                    assert outside is None or not flag
                flags = [out(ThermometerReading, volt + e, **params)[1] for e in (1e-3, -1e-3)]
                assert sorted(flags) == [False, True]


def test_slopes():
    """25 °C 的分壓斜率：−Vs Rs R B / (T² (R + Rs)²)。"""
    net = Net()
    source = net.add("sources.constant", "溫度", {"value": Q(25, "degC")})
    sensor = net.add("sensors.resistance_thermometer", "熱敏", t=(source, "y"))
    point = operating_point(net.model, 0)
    for wanted, slope in (("v", -5 * 3950 / 4 / 298.15**2), ("r", -1e4 * 3950 / 298.15**2)):
        system = linearize(net.model, (source, "y"), [(sensor, wanted)], point).system
        assert system.d[0, 0] == pytest.approx(slope, rel=1e-6)


def test_tuning_and_saving():
    net = Net()
    source = net.add("sources.constant", "溫度", {"value": Q(60, "degC")})
    sensor = net.add("sensors.resistance_thermometer", "熱敏", t=(source, "y"))
    reading = net.add("sensors.thermometer_reading", "換算", v=(sensor, "v"))

    def change(simulation):
        simulation.tune(reading, {"supply": 4.0})

    _, value = net.run((reading, "t"), stop=0.1, then=change)
    assert value[0] == pytest.approx(ICE + 60, abs=1e-9)
    # 換算使用的電源電壓偏低時，電壓的比例是 1.25 倍
    ratio = 1.25 * out(ResistanceThermometer, ICE + 60)[0] / 5
    r = 1e4 * ratio / (1 - ratio)
    expected = 1 / (1 / 298.15 + math.log(r / 1e4) / 3950)
    assert value[-1] == pytest.approx(expected, abs=1e-9)
    text = dump_model(net.model)
    assert dump_model(parse_model(text, LIBRARY).model) == text


@pytest.mark.parametrize(
    ("kind", "params", "word"),
    [
        (Transmitter, {"low": 1}, "量程"),
        (AnalogScaling, {"voltage_low": 5}, "電壓"),
        (AnalogScaling, {"signal": "current", "current_low": 0.02}, "電流"),
        (Transmitter, {"over": 1.5}, "終點以外的餘裕"),
        (LoadCell, {"capacity": 0}, "額定荷重"),
        (LoadCell, {"capacity": Q(5, "kg")}, "額定荷重"),
        (LoadCell, {"lower": 5}, "輸出下限"),
        (ResistanceThermometer, {"lower": 500}, "沒有小於"),
        (ResistanceThermometer, {"lower": 300, "upper": 300}, "沒有小於"),
        (ResistanceThermometer, {"beta": 1e-14}, "太大或太小"),
        (ThermometerReading, {"beta": 1e6, "reference_temperature": 233.15}, "太大或太小"),
        (ThermometerReading, {"element": "platinum", "lower": 70}, "白金電阻"),
        (ThermometerReading, {"element": "platinum", "upper": 1200}, "白金電阻"),
        (ResistanceThermometer, {"lower": 1}, "太大或太小"),
        (ResistanceThermometer, {"lower": 25, "beta": 4000}, "太大或太小"),
        (ResistanceThermometer, {"b": 0}, "係數 B"),
        (ThermometerReading, {"series": 0}, "分壓電阻"),
    ],
)
def test_wrong_parameters_are_explained(kind, params, word):
    with pytest.raises(LabControlError) as error:
        kind("甲", params)
    assert word in str(error.value)


def test_unused_parameters_do_not_matter():
    """沒有使用的參數即使不合理，也不會被拒絕。"""
    assert out(Transmitter, 0.5, current_low=1, current_high=1) == pytest.approx((2.5,))
    assert out(ResistanceThermometer, 298.15, a=5)[1] == pytest.approx(1e4)
