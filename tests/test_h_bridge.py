"""H 橋的平均值模型。

預期值由手算、矩陣指數，或逐次切換的電路（每一段都是解析解）取得，不使用被測的算式。"""

import math
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson
from scipy.linalg import expm
from test_electrical import LIBRARY, RL, SOURCE, C, R
from test_mechanical import SOLVERS, Net, tight

from labcontrol.blocks.electrical import HBridge
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize

BRIDGE = "electrical.h_bridge"
NONE = np.zeros(0)


def drive(duty, *, supply=12.0, internal=0.0, on=0.2, coil=1.0, emf=0.0, start=0.0, **params):
    """電源、H 橋、線圈與反電動勢接成一圈。電感 2 mH。"""
    net = Net()
    source = net.add(SOURCE, "電源", {"voltage": supply, "resistance": internal})
    bridge = net.add(BRIDGE, "H 橋", {"resistance": on, "heat": True, **params}, duty=duty)
    net.join(bridge, supply=(source, "v"))
    winding = net.add(
        RL,
        "線圈",
        {"resistance": coil, "inductance": 2e-3, "initial_current": start, "heat": True},
        a=(bridge, "v"),
        b=emf,
    )
    net.join(bridge, i=(winding, "i"))
    net.join(source, i1=(bridge, "i_supply"))
    return net, source, bridge, winding


def read(block, duty, supply, current):
    return block.outputs(0.0, (duty, supply, current), NONE, NONE)


# --- 和手算比對 ---


@pytest.mark.parametrize(
    ("duty", "current", "voltage", "drawn"),
    [
        (0.5, 10.0, 11.0, 5.0),  # 正轉驅動：12 V 減去 1 V 的壓降
        (-0.5, -10.0, -11.0, 5.0),  # 反轉驅動，同樣向電源取電
        (0.5, -10.0, 13.0, -5.0),  # 煞車，電流送回電源
        (0.0, 10.0, -1.0, 0.0),  # 占空比 0：負載短路，只剩開關的壓降
        (1.0, 10.0, 23.0, 10.0),
    ],
)
def test_four_quadrants(duty, current, voltage, drawn):
    """24 V、導通電阻 0.1 Ω。"""
    found = read(HBridge("甲", {"heat": True}), duty, 24.0, current)
    assert found[:2] == pytest.approx((voltage, drawn), abs=1e-14)
    assert not found[2] and found[3] == pytest.approx(10.0)


@pytest.mark.parametrize("seed", range(20))
def test_supplied_power_is_the_output_and_the_loss(seed):
    rng = np.random.default_rng(seed)
    params = {"resistance": rng.uniform(0, 2), "maximum": rng.uniform(0.2, 1), "heat": True}
    duty, supply, i = rng.uniform(-1.5, 1.5), rng.uniform(3, 50), rng.uniform(-20, 20)
    v, drawn, _, heat = read(HBridge("甲", params), duty, supply, i)
    assert supply * drawn == pytest.approx(v * i + heat, rel=1e-12, abs=1e-10)
    assert heat >= 0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("duty", [0.75, -0.4])
def test_current_rises_with_the_reflected_source_resistance(duty, solver):
    """電源的內阻由負載側看是 d² 倍，和理想變壓器相同。"""
    net, source, _, winding = drive(duty, internal=0.8)
    refs = [(winding, "i"), (source, "v")]
    t, i, terminal = net.run(*refs, stop=0.01, step="0.00002", solver=solver, **tight(solver))
    total = 1.0 + 0.2 + duty**2 * 0.8
    exact = 12 * duty / total * (1 - np.exp(-total / 2e-3 * t))
    near = 5e-2 if solver == "euler" else 1e-7
    assert i == pytest.approx(exact, abs=near)
    assert terminal == pytest.approx(12 - 0.8 * duty * exact, abs=near)


# --- 和逐次切換的電路比對 ---


def switched(duty, period, *, supply=12.0, resistance=1.2, inductance=2e-3, emf=0.0, stop=0.01):
    """逐次切換：驅動時接電源，其餘時間短路。回傳每個週期的平均負載電流與平均電源電流。"""
    on = abs(duty) * period
    sign = math.copysign(1, duty)
    tau = inductance / resistance
    i, load, drawn = 0.0, [], []
    for _ in range(round(stop / period)):
        charge = []
        for width, voltage in ((on, sign * supply), (period - on, 0.0)):
            final = (voltage - emf) / resistance
            after = final + (i - final) * math.exp(-width / tau)
            charge.append(final * width - tau * (after - i))  # 電流的積分
            i = after
        load.append(sum(charge) / period)
        drawn.append(sign * charge[0] / period)
    return np.array(load), np.array(drawn)


@pytest.mark.parametrize(("duty", "emf"), [(0.6, 0.0), (0.6, 4.0), (-0.3, -2.0), (0.25, 9.0)])
def test_average_of_the_switched_circuit(duty, emf):
    """20 kHz 的切換取每個週期的平均；最後一項的反電動勢較高，電流送回電源。"""
    net, _, bridge, winding = drive(duty, emf=emf)
    refs = [(winding, "i"), (bridge, "i_supply")]
    _, i, drawn = net.run(*refs, stop=0.01, step="0.000025")
    slow, slow_drawn = switched(duty, 5e-5, emf=emf)
    middle = slice(1, None, 2)  # 每個週期的中點
    ripple = 12 * abs(duty) * (1 - abs(duty)) * 5e-5 / 2e-3  # 漣波的峰對峰值
    assert ripple < 0.08
    assert i[middle] == pytest.approx(slow, abs=ripple)
    assert drawn[middle] == pytest.approx(slow_drawn, abs=ripple)
    # 切換愈快愈接近：週期變成 1/10 時，誤差降為約 1/100。
    final = (12 * duty - emf) / 1.2
    slower, faster = (
        abs(switched(duty, p, emf=emf, stop=0.03)[1][-1] - duty * final) for p in (1e-3, 1e-4)
    )
    assert faster < 0.02 * slower
    if emf == 9.0:
        assert drawn[-1] < 0


# --- 能量 ---


def test_energy_from_the_source_is_stored_turned_into_work_or_heat():
    net, source, bridge, winding = drive(0.8, internal=0.5, emf=3.0, start=-4.0)
    refs = [(source, "v"), (bridge, "i_supply"), (bridge, "power"), (winding, "power")]
    t, vs, drawn, lost, copper, i = net.run(*refs, (winding, "i"), stop=0.02, step="0.00001")

    def total(values):
        return cumulative_simpson(values, x=t, initial=0)

    stored = 2e-3 * i**2 / 2
    assert drawn[0] < 0 < drawn[-1]  # 先送回電源，再向電源取電
    assert total(vs * drawn) == pytest.approx(
        stored - stored[0] + total(lost + copper + 3 * i), abs=1e-9
    )


def test_braking_charges_the_bus_capacitor():
    """減速時電流送回電容，電壓上升；和兩個狀態的矩陣指數比對。"""
    net = Net()
    bus = net.add(C, "電容", {"capacitance": 1e-3, "signs": "-", "initial_voltage": 12})
    bridge = net.add(BRIDGE, "H 橋", {"resistance": 0.2}, duty=0.5, supply=(bus, "v"))
    coil = net.add(RL, "線圈", {"resistance": 1, "inductance": 2e-3}, a=(bridge, "v"), b=20.0)
    net.join(bridge, i=(coil, "i"))
    net.join(bus, i1=(bridge, "i_supply"))
    t, v, i = net.run((bus, "v"), (coil, "i"), stop=0.01, step="0.00001")
    a = np.array([[0, -0.5 / 1e-3, 0], [0.5 / 2e-3, -1.2 / 2e-3, -20 / 2e-3], [0, 0, 0]])
    exact = np.array([expm(a * s) @ [12, 0, 1] for s in t[::50]]).T
    assert v[::50] == pytest.approx(exact[0], abs=1e-7)
    assert i[::50] == pytest.approx(exact[1], abs=1e-7)
    assert v[-1] > 20 and i[1] < 0


# --- 占空比的限制 ---


def test_duty_stops_at_the_limit_and_says_so():
    block = HBridge("甲", {"resistance": 0, "maximum": 0.9})
    found = {d: read(block, d, 10.0, 2.0) for d in (-3, -0.91, -0.9, 0.0, 0.9, 0.91, 3)}
    assert [float(x[0]) for x in found.values()] == pytest.approx([-9, -9, -9, 0, 9, 9, 9])
    assert [float(x[1]) for x in found.values()] == pytest.approx([-1.8] * 3 + [0] + [1.8] * 3)
    assert [bool(x[2]) for x in found.values()] == [True, True, False, False, False, True, True]


@pytest.mark.parametrize("solver", ["rk45", "dop853", "radau"])
def test_variable_step_stops_where_the_limit_begins(solver):
    """占空比由 0 以 100 /s 增加，10 ms 時到達 1。主要時間步很大，仍須找到轉折的時刻。"""
    net = Net()
    ramp = net.add("sources.ramp", "斜坡", {"slope": 100})
    bridge = net.add(BRIDGE, "H 橋", {"resistance": 0}, duty=(ramp, "y"), supply=10.0, i=0.0)
    flux = net.add("electrical.inductor", "電感", {"inductance": 1}, a=(bridge, "v"))
    refs = [(flux, "i"), (bridge, "limited")]
    t, i, limited = net.run(*refs, stop=0.021, step="0.007", solver=solver, **tight(solver))
    late = t > 0.0100001
    assert limited[late].all() and not limited[t < 0.0099999].any()
    exact = np.where(t > 0.01, 0.05 + 10 * (t - 0.01), 500 * t**2)
    assert i == pytest.approx(exact, abs=1e-9)


def test_both_limits_are_events():
    """占空比經過任一個限制時，都剛好有一個事件的值變號。"""
    block = HBridge("甲", {"maximum": 0.9})

    def signs(duty):
        return np.sign(block.zero_crossings(0.0, (duty, 12.0, 0.0), NONE, NONE))

    levels = [signs(d) for d in (-0.91, -0.89, 0.89, 0.91)]
    assert [int(np.sum(a != b)) for a, b in pairwise(levels)] == [1, 0, 1]


# --- 代數迴路 ---


def test_source_resistance_and_an_inductive_load_are_not_a_loop():
    compile_model(drive(0.5, internal=0.3)[0].model)


def resistive(on, internal):
    net = Net()
    source = net.add(SOURCE, "電源", {"voltage": 12, "resistance": internal})
    bridge = net.add(BRIDGE, "H 橋", {"resistance": on}, duty=0.5, supply=(source, "v"))
    load = net.add(R, "負載", {"resistance": 3}, a=(bridge, "v"))
    net.join(bridge, i=(load, "i"))
    net.join(source, i1=(bridge, "i_supply"))
    return net, bridge, load


@pytest.mark.parametrize(("on", "internal"), [(0.1, 0), (0, 0.1)])
def test_resistive_load_with_any_drop_is_a_real_loop(on, internal):
    with pytest.raises(CompileError, match="代數迴路") as caught:
        compile_model(resistive(on, internal)[0].model)
    assert "H 橋" in str(caught.value) and "負載" in str(caught.value)


def test_ideal_switches_can_feed_a_resistor():
    net, bridge, load = resistive(0, 0)
    _, i, drawn = net.run((load, "i"), (bridge, "i_supply"), stop=0.02)
    assert np.all(i == 2) and np.all(drawn == 1)


def test_each_output_uses_only_what_it_needs():
    block = HBridge("甲", {"heat": True})
    names = [p.name for p in block.input_ports]
    found = {
        block.output_ports[k].name: [names[i] for i in group.inputs]
        for group in block.output_groups
        for k in group.outputs
    }
    assert found == {
        "v": ["duty", "supply", "i"],
        "i_supply": ["duty", "i"],
        "limited": ["duty"],
        "power": ["i"],
    }
    # 缺少的輸入以 None 表示，算得出的部分和一次算完相同。
    whole = read(block, 0.3, 12.0, 2.0)
    assert read(block, 0.3, None, 2.0)[1] == whole[1]
    assert read(block, 0.3, 12.0, None) == (None, None, whole[2], None)
    assert read(block, 0.3, None, None) == (None, None, whole[2], None)
    assert read(block, None, None, 2.0) == (None, None, None, whole[3])


# --- 參數、埠、線性化與存檔 ---


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"resistance": -0.1}, "導通電阻"),
        ({"resistance": Quantity(1, "V")}, "導通電阻"),
        ({"resistance": math.nan}, "導通電阻"),
        ({"maximum": 0}, "最大占空比"),
        ({"maximum": 1.01}, "最大占空比"),
        ({"maximum": Quantity(95, "V")}, "最大占空比"),
    ],
)
def test_wrong_parameters(params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        HBridge("甲", params)
    assert caught.value.fix


def test_every_input_must_be_connected():
    net = Net()
    block = net.add(BRIDGE, "H 橋")
    found = [p for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert [(p.block_id, p.error.port) for p in found] == [
        (block, name) for name in ("duty", "supply", "i")
    ]


def test_marks_on_the_diagram():
    block = HBridge("甲", {"heat": True})
    assert [block.port_mark(p.name) for p in block.output_ports] == ["", "", "受限", ""]


def test_unused_readings_are_not_reported():
    net = drive(0.5)[0]
    found = [p for p in net.model.check().problems if p.severity is not Severity.HINT]
    assert not found  # 占空比來自沒有單位的常數，只有提示


def test_parameters_can_be_changed_while_running():
    """執行中把最大占空比降到 0.5：電流由目前的值趨近新的穩態。"""
    net, _, bridge, winding = drive(1.0)
    t, i, limited = net.run(
        (winding, "i"),
        (bridge, "limited"),
        stop=0.01,
        step="0.00005",
        then=lambda s: s.tune(bridge, {"maximum": 0.5}),
    )
    before = 10 * (1 - math.exp(-6))
    late = t > 0.01
    assert i[late] == pytest.approx(5 + (before - 5) * np.exp(-600 * (t[late] - 0.01)), abs=1e-6)
    assert limited[late].all() and not limited[t < 0.01].any()


def test_drop_cannot_disappear_while_running():
    block = HBridge("甲")
    with pytest.raises(LabControlError, match="直接饋通"):
        block.tune({"resistance": 0})
    block.tune({"resistance": 0.5})
    assert read(block, 0.5, 12.0, 2.0)[0] == pytest.approx(5.0)


def test_linearized_gain_is_the_supply_voltage():
    net, _, _, winding = drive(0.5)
    duty = next(n.id for n in net.model.nodes if n.block.params.get("value") == 0.5)
    system = linearize(net.model, [(duty, "y")], [(winding, "i")], equilibrium(net.model)).system
    assert system.a == pytest.approx(np.array([[-600.0]]))
    gain = (system.d - system.c @ np.linalg.solve(system.a, system.b)).item()
    assert gain == pytest.approx(10.0)  # 12 V / 1.2 Ω


def test_file_round_trip_gives_the_same_result():
    net, source, bridge, winding = drive(0.7, internal=0.3, maximum=0.6)
    refs = [(source, "v"), (winding, "i"), (bridge, "limited"), (bridge, "power")]
    before = net.run(*refs, stop=0.005, step="0.0001")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.005, step="0.0001"), before)
