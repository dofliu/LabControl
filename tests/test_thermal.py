"""熱容、熱阻、對流與輻射，以及加熱器。

預期值由解析解、矩陣指數、SciPy 獨立積分或手算取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.constants import Stefan_Boltzmann
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq
from test_mechanical import SOLVERS, Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.blocks.thermal import Convection, HeatCapacity, Heater, ThermalResistance
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity, Temperature
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize

LIBRARY = load_library()
CAPACITY, RESISTANCE, CONVECTION, HEATER = (
    f"thermal.{x}" for x in ("capacity", "resistance", "convection", "heater")
)
NONE = np.empty(0)
Q = Quantity


def link(kind, params, a, b, *more):
    """一個連接元件的熱流。"""
    return kind("元件", params).outputs(0.0, (a, b, *more), NONE, NONE)[0]


def heated(signs="+-", *, capacity=200.0, resistance=2.5, start=20, room=20, **heater):
    """加熱器加熱一個物體，經熱阻散到室溫。"""
    net = Net()
    body = net.add(
        CAPACITY,
        "物體",
        {"capacity": capacity, "signs": signs, "initial_temperature": Q(start, "degC")},
    )
    drive = heater.pop("drive", 1.0)
    source = net.add(HEATER, "加熱器", {"rated_power": 20, **heater}, drive=drive)
    loss = net.add(RESISTANCE, "散熱", {"resistance": resistance}, a=(body, "t"), b=Q(room, "degC"))
    net.join(body, q1=(source, "q"), q2=(loss, "q"))
    return net, body, source, loss


# --- 解析解 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_one_body_follows_the_exponential(solver):
    """20 W、2.5 K/W：由 35 °C 趨近 25 + 50 = 75 °C，時間常數 200 × 2.5 = 500 s。"""
    net, body, _, loss = heated(start=35, room=25)
    refs = [(body, "t"), (loss, "q")]
    t, temperature, q = net.run(*refs, stop=2000, step="2", solver=solver, **tight(solver))
    exact = 75 - 40 * np.exp(-t / 500)
    error = 0.05 if solver == "euler" else 1e-6
    assert temperature - 273.15 == pytest.approx(exact, abs=error)
    assert q == pytest.approx((exact - 25) / 2.5, abs=error)


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
def test_two_bodies_exchange_heat(solver):
    """隔熱的兩個物體：溫差以 R C1 C2 / (C1 + C2) = 200 s 衰減，最後的溫度是加權平均。"""
    net = Net()
    one = net.add(
        CAPACITY, "甲", {"capacity": 300, "signs": "-", "initial_temperature": Q(90, "degC")}
    )
    two = net.add(
        CAPACITY, "乙", {"capacity": 600, "signs": "+", "initial_temperature": Q(30, "degC")}
    )
    wall = net.add(RESISTANCE, "接觸", {"resistance": 1}, a=(one, "t"), b=(two, "t"))
    net.join(one, q1=(wall, "q"))
    net.join(two, q1=(wall, "q"))
    t, hot, cold = net.run(
        (one, "t"), (two, "t"), stop=1000, step="1", solver=solver, **tight(solver)
    )
    gap = 60 * np.exp(-t / 200)
    assert hot - 273.15 == pytest.approx(50 + gap * 2 / 3, abs=1e-6)
    assert cold - 273.15 == pytest.approx(50 - gap / 3, abs=1e-6)
    assert 300 * hot + 600 * cold == pytest.approx(
        np.full(len(t), 300 * 363.15 + 600 * 303.15), rel=1e-13
    )


def test_heater_case_and_room_follow_the_matrix_exponential():
    """加熱器本身、外殼與室溫：兩個熱容串接。"""
    net, core, _, inner = heated("+-", capacity=50, resistance=0.5, start=22)
    case = net.add(CAPACITY, "外殼", {"capacity": 400, "initial_temperature": Q(15, "degC")})
    # 內部的熱阻改接到外殼。
    wire = next(
        c for c in net.model.connections if (c.target.block_id, c.target.port) == (inner, "b")
    )
    net.model.disconnect(wire.target)
    net.join(inner, b=(case, "t"))
    outer = net.add(
        CONVECTION, "對流", {"coefficient": 12.5, "area": 0.04}, a=(case, "t"), b=Q(10, "degC")
    )
    net.join(case, q1=(inner, "q"), q2=(outer, "q"))
    t, first, second = net.run((core, "t"), (case, "t"), stop=12000, step="2")
    a = np.zeros((3, 3))  # 最後一個狀態固定是 1
    a[0] = np.array([-2, 2, 20]) / 50
    a[1] = np.array([2, -2.5, 0.5 * 10]) / 400
    exact = np.array([expm(a * s) @ [22, 15, 1] for s in t[::100]]).T[:2]
    assert first[::100] - 273.15 == pytest.approx(exact[0], abs=1e-6)
    assert second[::100] - 273.15 == pytest.approx(exact[1], abs=1e-6)
    # 穩態：20 W 流過 2 K/W 與 0.5 K/W。
    assert (first[-1] - 273.15, second[-1] - 273.15) == pytest.approx((60, 50), abs=1e-3)


def test_constant_heat_raises_the_temperature_linearly():
    """1 L 的水以 1 kW 加熱 60 s：60000 / 4180 = 14.354 K；多個熱流依符號相加。"""
    net = Net()
    water = net.add(
        CAPACITY,
        "水",
        {"sizing": "mass", "mass": 1, "specific_heat": 4180, "signs": "+-+"},
    )
    net.join(water, q1=1200.0, q2=300.0, q3=100.0)
    t, temperature = net.run((water, "t"), stop=60, step="0.5")
    assert temperature == pytest.approx(293.15 + t * 1000 / 4180, rel=1e-13)
    assert temperature[-1] - 293.15 == pytest.approx(14.354, abs=5e-4)


# --- 輻射 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_radiation_and_convection_match_scipy(solver):
    net = Net()
    body = net.add(
        CAPACITY, "板", {"capacity": 90, "signs": "-", "initial_temperature": Q(300, "degC")}
    )
    loss = net.add(
        CONVECTION,
        "散熱",
        {"coefficient": 8, "area": 0.03, "emissivity": 0.85},
        a=(body, "t"),
        b=Q(25, "degC"),
    )
    net.join(body, q1=(loss, "q"))
    t, found = net.run((body, "t"), stop=1500, step="1", solver=solver, **tight(solver))

    def slope(_, y):
        radiated = 0.85 * Stefan_Boltzmann * (y[0] ** 4 - 298.15**4)
        return [-0.03 * (8 * (y[0] - 298.15) + radiated) / 90]

    exact = solve_ivp(slope, (0, 1500), [573.15], "DOP853", t, rtol=1e-12, atol=1e-10).y[0]
    assert found == pytest.approx(exact, abs=1e-6)
    assert found[0] - found[-1] > 200


def test_radiation_to_absolute_zero_follows_the_closed_form():
    """只有輻射、周圍是 0 K：1/T³ 隨時間線性增加。"""
    net = Net()
    start = {"capacity": 50, "signs": "-", "initial_temperature": 800}
    body = net.add(CAPACITY, "物體", start)
    params = {"coefficient": 0, "area": 0.1, "emissivity": 1}
    loss = net.add(CONVECTION, "輻射", params, a=(body, "t"), b=0.0)
    net.join(body, q1=(loss, "q"))
    t, found = net.run((body, "t"), stop=500, step="0.5")
    exact = (800.0**-3 + 3 * Stefan_Boltzmann * 0.1 * t / 50) ** (-1 / 3)
    assert found == pytest.approx(exact, rel=1e-8)


def test_heat_flow_of_the_links_by_hand():
    # 牆：0.6 W/(m·K)、12 m²、0.24 m、溫差 20 K → 600 W
    wall = {"sizing": "plate", "conductivity": 0.6, "area": 12, "thickness": 0.24}
    assert link(ThermalResistance, wall, 293.15, 273.15) == pytest.approx(600, rel=1e-12)
    assert link(ThermalResistance, {"resistance": 4}, 300.0, 310.0) == -2.5
    assert link(Convection, {"coefficient": 25, "area": 0.2}, 330.0, 300.0) == 150
    # 黑體 400 K 對 300 K：5.670374e-8 × (2.56e10 − 8.1e9) = 992.32 W/m²
    black = {"coefficient": 0, "area": 1, "emissivity": 1}
    assert link(Convection, black, 400.0, 300.0) == pytest.approx(992.32, abs=0.01)
    assert link(Convection, black, 300.0, 400.0) == -link(Convection, black, 400.0, 300.0)
    # 對流係數由輸入決定時，不使用參數
    assert link(Convection, {"external": True, "area": 0.5}, 310.0, 300.0, 40.0) == 200


# --- 加熱器 ---


@pytest.mark.parametrize(
    ("drive", "heat", "current", "limited"),
    [(0, 0, 0, False), (0.25, 15, 0.625, False), (1, 60, 2.5, False)]
    + [(1.2, 60, 2.5, True), (-0.1, 0, 0, True)],
)
def test_heater_with_a_ratio(drive, heat, current, limited):
    block = Heater("加熱器", {"rated_power": 60, "rated_voltage": 24})
    found = block.outputs(0.0, (float(drive),), NONE, NONE)
    assert found[:2] == pytest.approx((heat, current), rel=1e-14)
    assert bool(found[2]) is limited
    assert math.isnan(block.outputs(0.0, (math.nan,), NONE, NONE)[0])


def test_heater_with_a_voltage():
    """60 W、24 V 是 9.6 Ω：12 V 時是 1.25 A 與 15 W，反接時電流相反、仍是發熱。"""
    block = Heater("加熱器", {"mode": "voltage", "rated_power": 60, "rated_voltage": 24})
    assert block.outputs(0.0, (12.0,), NONE, NONE) == pytest.approx((15, 1.25), rel=1e-14)
    assert block.outputs(0.0, (-12.0,), NONE, NONE) == pytest.approx((15, -1.25), rel=1e-14)
    assert [p.name for p in block.output_ports] == ["q", "i"]
    assert [p.unit for p in (*block.input_ports, *Heater("甲").input_ports)] == ["V", "1"]


def test_pwm_gives_the_same_mean_temperature_as_the_ratio():
    """說明文件的提醒：PWM 的平均功率是比例乘以額定功率，不是平均電壓的平方。"""
    pulse = {"period": 10, "duty": 0.3}
    net, body, source, _ = heated(drive=0.0)
    wire = next(c for c in net.model.connections if c.target.block_id == source)
    net.model.disconnect(wire.target)
    net.join(source, drive=(net.add("sources.pulse", "PWM", pulse), "y"))
    t, found = net.run((body, "t"), stop=5000, step="0.5")
    last = found[(t >= 4980) & (t < 5000)].mean() - 273.15
    assert last == pytest.approx(20 + 0.3 * 20 * 2.5, abs=0.02)
    average, warm, *_ = heated(mode="voltage", drive=0.3 * 12)
    _, found = average.run((warm, "t"), stop=5000, step="0.5")
    assert found[-1] - 273.15 == pytest.approx(20 + 0.09 * 50, abs=0.01)


def test_variable_step_stops_where_the_ratio_is_limited():
    net, _, source, _ = heated(drive=0.0)
    wire = next(c for c in net.model.connections if c.target.block_id == source)
    net.model.disconnect(wire.target)
    ramp = net.add("sources.ramp", "斜坡", {"slope": 0.1, "initial_value": -0.3})
    net.join(source, drive=(ramp, "y"))
    t, limited, q = net.run((source, "limited"), (source, "q"), stop=21, step="7", solver="rk45")
    # 比例在 3 s 到 0、13 s 到 1。
    assert np.abs(t - 3).min() < 1e-6 and np.abs(t - 13).min() < 1e-6
    assert np.array_equal(limited[np.abs(t - 3) > 1e-6][[0, -1]], [1, 1])
    assert q == pytest.approx(20 * np.clip(0.1 * t - 0.3, 0, 1), abs=1e-9)


# --- 收支與穩態 ---


def test_heat_is_conserved():
    net, body, source, loss = heated(drive=0.7, start=5, room=-10)
    t, temperature, given, lost = net.run(
        (body, "t"), (source, "q"), (loss, "q"), stop=1500, step="1"
    )
    stored = 200 * (temperature - temperature[0])
    balance = cumulative_simpson(given - lost, x=t, initial=0)
    assert stored[-1] > 1000
    assert stored == pytest.approx(balance, abs=1e-5)


def test_steady_temperature_with_radiation():
    """平衡點和以數值法求得的能量平衡相同；線性化的增益和差分相同。"""
    net = Net()
    source = net.add(HEATER, "加熱器", {"rated_power": 20}, drive=0.6)
    body = net.add(CAPACITY, "物體", {"capacity": 80})
    params = {"coefficient": 9, "area": 0.02, "emissivity": 0.9}
    loss = net.add(CONVECTION, "散熱", params, a=(body, "t"), b=Q(20, "degC"))
    net.join(body, q1=(source, "q"), q2=(loss, "q"))

    def balance(value, power=12.0):
        radiated = 0.9 * Stefan_Boltzmann * (value**4 - 293.15**4)
        return power - 0.02 * (9 * (value - 293.15) + radiated)

    steady = brentq(balance, 293.15, 600, xtol=1e-12)
    constant = next(c.source for c in net.model.connections if c.target.block_id == source)
    result = linearize(net.model, [constant], [(body, "t")], equilibrium(net.model))
    assert result.state_values[0] == pytest.approx(steady, abs=1e-6)
    slope = 0.02 * (9 + 4 * 0.9 * Stefan_Boltzmann * steady**3)
    assert result.system.a[0, 0] == pytest.approx(-slope / 80, rel=1e-5)
    gain = (result.system.c @ np.linalg.solve(-result.system.a, result.system.b))[0, 0]
    assert gain == pytest.approx(20 / slope, rel=1e-5)


def test_resistor_heat_warms_a_body():
    """電路的發熱功率可以直接接到熱容：5 V、10 Ω 是 2.5 W。"""
    net = Net()
    r = net.add("electrical.resistor", "R", {"resistance": 10, "heat": True}, a=5.0)
    body = net.add(CAPACITY, "本體", {"capacity": 5, "signs": "+-"}, q1=(r, "power"))
    loss = net.add(RESISTANCE, "熱阻", {"resistance": 20}, a=(body, "t"), b=Q(25, "degC"))
    net.join(body, q2=(loss, "q"))
    _, found = net.run((body, "t"), stop=2000, step="1")
    assert found[-1] - 273.15 == pytest.approx(75, abs=1e-6)
    assert not [p for p in net.model.check().problems if p.severity is not Severity.HINT]


# --- 單位、代數迴路與錯誤的接法 ---


def test_celsius_is_converted_on_the_way_in_and_out():
    net, body, _, loss = heated(start=35, room=25)
    assert net.model.node(body).block.params["initial_temperature"] == pytest.approx(308.15)
    signal = next(s for s in compile_model(net.model).signals if s.ref == (body, "t"))
    assert (signal.port.unit, signal.port.temperature) == ("K", Temperature.ABSOLUTE)
    assert HeatCapacity("甲", {"initial_temperature": Q(77, "degF")}).params[
        "initial_temperature"
    ] == pytest.approx(298.15)
    # 熱阻以每 °C 表示時是溫差，沒有零點。
    for unit in ("K/W", "delta_degC/W"):
        assert ThermalResistance("甲", {"resistance": Q(3, unit)}).params["resistance"] == 3
    # 溫差不能當成溫度
    gap = net.add("sources.constant", "溫差", {"value": Q(5, "delta_degC")})
    other = net.add(RESISTANCE, "另一個", b=(body, "t"))
    with pytest.raises(LabControlError, match="溫差"):
        net.join(other, a=(gap, "y"))
        report = net.model.check()
        raise next(p.error for p in report.problems if p.block_id == other and p.error.port == "a")


def test_a_loop_of_bodies_and_links_is_not_algebraic_but_two_links_are():
    net, *_ = heated()
    compile_model(net.model)
    assert not any(p.feedthrough for p in HeatCapacity("甲").input_ports)
    assert all(p.required for p in ThermalResistance("甲").input_ports)
    assert all(p.required for p in Convection("甲", {"external": True}).input_ports)
    # 熱流不能接到溫度的埠，因此兩個熱阻無法直接串聯。
    one = net.add(RESISTANCE, "甲", None, a=Q(30, "degC"), b=Q(20, "degC"))
    two = net.add(RESISTANCE, "乙", None, b=Q(20, "degC"))
    with pytest.raises(LabControlError, match="單位"):
        net.join(two, a=(one, "q"))
    with pytest.raises(CompileError):  # a 沒有連接
        compile_model(net.model)


@pytest.mark.parametrize(
    ("kind", "params", "more"),
    [(RESISTANCE, None, {}), (CONVECTION, None, {}), (CONVECTION, {"external": True}, {"h": 5.0})],
)
def test_temperature_without_a_unit_is_explained(kind, params, more):
    net = Net()
    block = net.add(kind, "元件", params, a=Q(20, "degC"), b=-5.0, **more)
    hints = [p.error for p in net.model.check().problems if p.severity is Severity.HINT]
    assert "b" in [e.port for e in hints if "沒有指定單位" in e.reason]
    with pytest.raises(LabControlError, match="低於絕對零度") as caught:
        net.run((block, "q"), stop=0.1)
    assert "degC" in caught.value.fix and caught.value.port == "b"


def test_taking_too_much_heat_is_explained():
    net = Net()
    net.add(CAPACITY, "物體", {"capacity": 10, "signs": "-"}, q1=1000.0)
    with pytest.raises(LabControlError, match="低於絕對零度") as caught:
        net.run(stop=5)
    assert caught.value.fix and caught.value.block == "物體"


def test_negative_coefficient_is_explained():
    net = Net()
    ends = {"a": Q(30, "degC"), "b": Q(20, "degC")}
    net.add(CONVECTION, "風扇", {"external": True}, h=-1.0, **ends)
    with pytest.raises(LabControlError, match="對流係數") as caught:
        net.run(stop=0.1)
    assert caught.value.port == "h"


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (HeatCapacity, {"capacity": 0}, "熱容值"),
        (HeatCapacity, {"mass": -1}, "質量"),
        (HeatCapacity, {"specific_heat": 0}, "比熱"),
        (HeatCapacity, {"signs": "+x"}, "正負號"),
        (HeatCapacity, {"initial_temperature": 0}, "初始溫度"),
        (HeatCapacity, {"initial_temperature": Q(-300, "degC")}, "初始溫度"),
        (HeatCapacity, {"initial_temperature": Q(20, "delta_degC")}, "初始溫度"),
        (ThermalResistance, {"resistance": 0}, "熱阻值"),
        (ThermalResistance, {"resistance": Q(1, "ohm")}, "熱阻值"),
        (ThermalResistance, {"thickness": 0}, "厚度"),
        (ThermalResistance, {"conductivity": math.inf}, "熱傳導係數"),
        (Convection, {"coefficient": -1}, "對流係數"),
        (Convection, {"area": 0}, "表面積"),
        (Convection, {"emissivity": 1.1}, "放射率"),
        (Heater, {"rated_power": 0}, "額定功率"),
        (Heater, {"rated_voltage": 0}, "額定電壓"),
        (Heater, {"mode": "current"}, "驅動方式"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_ports_and_marks():
    def marks(block):
        return [block.port_mark(p.name) for p in (*block.input_ports, *block.output_ports)]

    assert marks(HeatCapacity("甲", {"signs": "+-"}))[:2] == ["+", "−"]
    assert HeatCapacity("甲", {"signs": ""}).input_ports == ()
    assert marks(Convection("甲", {"external": True}))[:3] == ["a", "b", "h"]
    assert marks(Heater("甲")) == ["比例", "q", "i", "受限"]
    assert marks(Heater("甲", {"mode": "voltage"})) == ["V", "q", "i"]


# --- 執行中調整與存檔 ---


def test_parameters_can_be_changed_while_running():
    net, body, source, loss = heated()

    def then(simulation):
        simulation.tune(source, {"rated_power": 10})
        simulation.tune(loss, {"resistance": 4})
        simulation.tune(body, {"capacity": 25})
        with pytest.raises(LabControlError, match="不能在執行中"):
            simulation.tune(body, {"initial_temperature": 300})

    t, found = net.run((body, "t"), stop=1000, step="1", then=then)
    k = np.flatnonzero(t == 1000)[0]
    middle = 70 - 50 * math.exp(-2)
    assert found[k] - 273.15 == pytest.approx(middle, abs=1e-6)
    later = 60 + (middle - 60) * np.exp(-(t[k + 1 :] - 1000) / 100)
    assert found[k + 1 :] - 273.15 == pytest.approx(later, abs=1e-6)


def test_file_round_trip_gives_the_same_result():
    net, body, source, loss = heated(start=35, room=25, drive=0.4)
    refs = [(body, "t"), (source, "i"), (loss, "q")]
    before = net.run(*refs, stop=100, step="1")
    text = dump_model(net.model)
    assert "degC" in text
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=100, step="1"), before)
