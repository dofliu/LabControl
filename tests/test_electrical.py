"""電阻、電感、串聯的電阻與電感、電容，以及有內阻的電源。

預期值由解析解、矩陣指數或手算取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.linalg import expm
from test_mechanical import SOLVERS, Net, tight

from labcontrol.blocks.electrical import Capacitor, Inductor, Resistor, SeriesRL, Source
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
R, L, C, RL, SOURCE = (
    f"electrical.{x}" for x in ("resistor", "inductor", "capacitor", "series_rl", "source")
)


def near(solver):
    """定步長 Euler 只檢查趨勢，其餘比對到求解器的精度。"""
    return 2e-2 if solver == "euler" else 1e-7


# --- 一階與二階電路的解析解 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_rc_charging(solver):
    """1 kΩ、10 µF：時間常數 10 ms，由 -2 V 充電到 5 V。"""
    net = Net()
    r = net.add(R, "R", {"resistance": Quantity(1, "kohm"), "heat": True}, a=5.0)
    params = {"capacitance": Quantity(10, "uF"), "initial_voltage": -2}
    c = net.add(C, "C", params, i1=(r, "i"))
    net.join(r, b=(c, "v"))
    refs = [(c, "v"), (r, "i"), (r, "power")]
    t, v, i, power = net.run(*refs, stop=0.05, step="0.0001", solver=solver, **tight(solver))
    left = np.exp(-t / 0.01)
    assert v == pytest.approx(5 - 7 * left, abs=5 * near(solver))
    assert i == pytest.approx(7e-3 * left, abs=5e-3 * near(solver))
    assert power == pytest.approx(49e-3 * left**2, abs=5e-2 * near(solver))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("joined", [True, False])
def test_rl_current(joined, solver):
    """2 Ω、10 mH，兩端 3 V 與 -1 V：由 0.5 A 趨近 2 A，時間常數 5 ms。"""
    net = Net()
    current = {"initial_current": 0.5}
    if joined:
        coil = net.add(RL, "線圈", {"resistance": 2, "inductance": 0.01, **current}, a=3.0, b=-1.0)
    else:  # 分開的電阻：電流流過電阻的壓降由沒有電壓的電源表示
        coil = net.add(L, "電感", {"inductance": 0.01, **current}, a=3.0)
        drop = net.add(SOURCE, "電阻", {"voltage": -1, "resistance": 2, "signs": "+"})
        net.join(drop, i1=(coil, "i"))
        net.join(coil, b=(drop, "v"))
    t, i = net.run((coil, "i"), stop=0.02, step="0.00005", solver=solver, **tight(solver))
    assert i == pytest.approx(2 - 1.5 * np.exp(-t / 0.005), abs=near(solver))


def rlc(resistance, *, inductance=0.01, capacitance=1e-4, supply=5.0, internal=0.0, **start):
    """電源、串聯的電阻與電感、電容接成一圈。"""
    net = Net()
    source = net.add(SOURCE, "電源", {"voltage": supply, "resistance": internal})
    coil = net.add(
        RL,
        "線圈",
        {
            "resistance": resistance,
            "inductance": inductance,
            "initial_current": start.get("current", 0.0),
            "heat": True,
        },
        a=(source, "v"),
    )
    cap = net.add(
        C,
        "電容",
        {"capacitance": capacitance, "initial_voltage": start.get("voltage", 0.0)},
        i1=(coil, "i"),
    )
    net.join(coil, b=(cap, "v"))
    net.join(source, i1=(coil, "i"))
    return net, source, coil, cap


@pytest.mark.parametrize("solver", ["rk4", "rk45", "dop853", "radau"])
@pytest.mark.parametrize(
    ("resistance", "internal"), [(4, 0), (3.5, 0.5), (20, 0), (30, 20)]
)  # 欠阻尼、加上內阻後相同的欠阻尼、臨界阻尼、過阻尼
def test_rlc_follows_the_exact_solution(resistance, internal, solver):
    net, _, coil, cap = rlc(resistance, internal=internal, current=0.1, voltage=-1)
    refs = [(cap, "v"), (coil, "i")]
    t, v, i = net.run(*refs, stop=0.02, step="0.00002", solver=solver, **tight(solver))
    w, alpha = 1000.0, (resistance + internal) / 0.02
    start, slope = -6.0, 0.1 / 1e-4  # 相對於終值 5 V 的電壓與其變化率
    if alpha < w:
        d = math.sqrt(w**2 - alpha**2)
        k = (slope + alpha * start) / d
        shape = np.exp(-alpha * t) * (start * np.cos(d * t) + k * np.sin(d * t))
    elif alpha == w:
        shape = np.exp(-w * t) * (start + (slope + w * start) * t)
    else:
        p, q = -alpha + math.sqrt(alpha**2 - w**2), -alpha - math.sqrt(alpha**2 - w**2)
        one = (slope - q * start) / (p - q)
        shape = one * np.exp(p * t) + (start - one) * np.exp(q * t)
    assert v == pytest.approx(5 + shape, abs=2e-6)
    # 電流是電容電壓的變化率，以矩陣指數另外計算。
    a = np.array([[0, 1e4], [-100, -(resistance + internal) * 100]])
    exact = [(expm(a * s) @ [start, 0.1])[1] for s in t[::100]]
    assert i[::100] == pytest.approx(exact, abs=2e-7)


def test_lossless_circuit_keeps_its_energy_and_frequency():
    net, _, coil, cap = rlc(0, supply=0, voltage=3)
    t, v, i = net.run(
        (cap, "v"),
        (coil, "i"),
        stop=0.05,
        step="0.00002",
        solver="dop853",
        rtol=1e-11,
        atol=1e-13,
    )
    energy = 1e-4 * v**2 / 2 + 0.01 * i**2 / 2
    assert energy == pytest.approx(np.full(len(t), 4.5e-4), rel=1e-8)
    assert v == pytest.approx(3 * np.cos(1000 * t), abs=1e-7)


# --- 收支 ---


def test_energy_from_the_source_is_stored_or_turned_into_heat():
    net, source, coil, cap = rlc(4, internal=0.7, current=0.3, voltage=1)
    refs = [(source, "v"), (coil, "i"), (coil, "power"), (cap, "v")]
    t, terminal, i, heat, v = net.run(*refs, stop=0.03, step="0.00001")

    def total(values):
        return cumulative_simpson(values, x=t, initial=0)

    stored = 0.01 * i**2 / 2 + 1e-4 * v**2 / 2
    # 電源內部的發熱是電動勢與端電壓的功率差，不使用內阻的數值。
    inside = total((5 - terminal) * i)
    assert inside[-1] > 0
    assert total(5 * i) == pytest.approx(stored - stored[0] + total(heat) + inside, abs=1e-10)
    assert total(i) == pytest.approx(1e-4 * (v - v[0]), abs=1e-12)  # 電荷


def test_two_capacitors_share_the_charge():
    """電容經電阻互相充電：電荷不變，失去的能量和電阻值無關。"""
    for resistance in (10, 47):
        net = Net()
        first = net.add(C, "甲", {"capacitance": 2e-4, "signs": "-", "initial_voltage": 9})
        second = net.add(C, "乙", {"capacitance": 1e-4})
        bridge = net.add(R, "R", {"resistance": resistance, "heat": True})
        net.join(bridge, a=(first, "v"), b=(second, "v"))
        net.join(first, i1=(bridge, "i"))
        net.join(second, i1=(bridge, "i"))
        refs = [(first, "v"), (second, "v"), (bridge, "power")]
        t, v1, v2, heat = net.run(*refs, stop=0.1, step="0.00001")
        assert 2e-4 * v1 + 1e-4 * v2 == pytest.approx(np.full(len(t), 1.8e-3), abs=1e-14)
        assert v1[-1] == pytest.approx(6, abs=1e-6) and v2[-1] == pytest.approx(6, abs=1e-6)
        # 8.1 mJ 變成 5.4 mJ。
        assert cumulative_simpson(heat, x=t)[-1] == pytest.approx(2.7e-3, rel=1e-6)


# --- 多個分支與電源 ---


def test_ladder_with_several_branches_follows_the_matrix_exponential():
    """兩節濾波器：每個電容有流入與流出的電流，第二節另有接地的負載。"""
    net = Net()
    source = net.add(SOURCE, "電源", {"voltage": 10, "resistance": 0.5, "signs": "-"})
    one = net.add(RL, "L1", {"resistance": 1, "inductance": 2e-3}, a=(source, "v"))
    c1 = net.add(C, "C1", {"capacitance": 1e-4, "signs": "+-"}, i1=(one, "i"))
    two = net.add(R, "R2", {"resistance": 8}, a=(c1, "v"))
    c2 = net.add(C, "C2", {"capacitance": 3e-5, "signs": "-+"}, i2=(two, "i"))
    load = net.add(R, "負載", {"resistance": 20}, a=(c2, "v"))
    net.join(source, i1=(one, "i"))
    net.join(one, b=(c1, "v"))
    net.join(c1, i2=(two, "i"))
    net.join(two, b=(c2, "v"))
    net.join(c2, i1=(load, "i"))
    refs = [(one, "i"), (c1, "v"), (c2, "v")]
    t, *found = net.run(*refs, stop=0.01, step="0.00001")
    a = np.zeros((4, 4))  # 最後一個狀態固定是 1
    a[0] = np.array([-1.5, -1, 0, 10]) / 2e-3
    a[1] = np.array([1, -1 / 8, 1 / 8, 0]) / 1e-4
    a[2] = np.array([0, 1 / 8, -1 / 8 - 1 / 20, 0]) / 3e-5
    exact = np.array([expm(a * s) @ [0, 0, 0, 1] for s in t[::50]]).T[:3]
    assert np.array(found)[:, ::50] == pytest.approx(exact, abs=1e-6)


def test_source_voltage_follows_the_load():
    net = Net()
    battery = net.add(SOURCE, "電池", {"voltage": 12, "resistance": 0.2, "signs": "--+"})
    net.join(battery, i1=5.0, i2=1.5, i3=0.5)  # 淨輸出 6 A
    _, v = net.run((battery, "v"), stop=0.02)
    assert v == pytest.approx(np.full(3, 10.8), rel=1e-14)


def test_source_with_a_given_waveform():
    """正弦的電壓經內阻與電感：和 SciPy 獨立積分比對，並檢查穩態的振幅。"""
    net = Net()
    wave = net.add("sources.sine", "波形", {"amplitude": 10, "frequency": 50})
    source = net.add(SOURCE, "電源", {"external": True, "resistance": 1.5}, e=(wave, "y"))
    coil = net.add(RL, "線圈", {"resistance": 2.5, "inductance": 0.02}, a=(source, "v"))
    net.join(source, i1=(coil, "i"))
    t, i, v = net.run((coil, "i"), (source, "v"), stop=0.1, step="0.00005")
    w = 2 * math.pi * 50
    exact = solve_ivp(
        lambda s, y: [(10 * math.sin(w * s) - 4 * y[0]) / 0.02],
        (0, 0.1),
        [0],
        "DOP853",
        t,
        rtol=1e-12,
        atol=1e-14,
    ).y[0]
    assert i == pytest.approx(exact, abs=1e-8)
    assert v == pytest.approx(10 * np.sin(w * t) - 1.5 * exact, abs=1e-7)
    assert i[t > 0.08].max() == pytest.approx(10 / math.hypot(4, w * 0.02), rel=1e-4)


def test_voltage_divider_as_an_equivalent_source():
    """說明文件的替代做法：12 V 經 10 Ω 與 5 Ω 分壓，再接 2 Ω 與電感。"""
    net = Net()
    source = net.add(SOURCE, "分壓", {"voltage": 12 * 5 / 15, "resistance": 10 * 5 / 15})
    coil = net.add(RL, "線圈", {"resistance": 2, "inductance": 1e-3}, a=(source, "v"))
    net.join(source, i1=(coil, "i"))
    _, v, i = net.run((source, "v"), (coil, "i"), stop=0.01, step="0.00001")
    # 節點的電流收支：流過 10 Ω 的等於 5 Ω 與線圈的和；5 Ω 與 2 Ω 並聯是 10/7 Ω。
    assert (12 - v) / 10 == pytest.approx(v / 5 + i, abs=1e-12)
    assert v[-1] == pytest.approx(12 * (10 / 7) / (10 + 10 / 7), rel=1e-9)


# --- 代數迴路 ---


def test_two_resistors_in_series_are_a_real_loop():
    net = Net()
    source = net.add(SOURCE, "電源", {"resistance": 1})
    load = net.add(R, "負載", {"resistance": 5}, a=(source, "v"))
    net.join(source, i1=(load, "i"))
    with pytest.raises(CompileError, match="代數迴路") as caught:
        compile_model(net.model)
    assert "電源" in str(caught.value) and "負載" in str(caught.value)


def test_ideal_source_with_a_resistor_is_not_a_loop():
    net = Net()
    source = net.add(SOURCE, "電源", {"resistance": 0, "voltage": 10})
    load = net.add(R, "負載", {"resistance": 5}, a=(source, "v"))
    net.join(source, i1=(load, "i"))
    _, v, i = net.run((source, "v"), (load, "i"), stop=0.02)
    assert np.all(v == 10) and np.all(i == 2)


def test_feedthrough_is_declared_only_where_it_exists():
    def direct(block):
        return [p.name for p in block.input_ports if p.feedthrough]

    assert direct(Resistor("甲")) == ["a", "b"]
    assert direct(Source("甲")) == ["i1"]
    assert direct(Source("甲", {"external": True, "signs": "--"})) == ["e", "i1", "i2"]
    assert direct(Source("甲", {"external": True, "resistance": 0})) == ["e"]
    heated = SeriesRL("甲", {"heat": True})
    assert [direct(b) for b in (Inductor("甲"), SeriesRL("甲"), heated, Capacitor("甲"))] == [
        []
    ] * 4


# --- 參數與埠 ---


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (Resistor, {"resistance": 0}, "電阻值"),
        (Resistor, {"resistance": -1}, "電阻值"),
        (Resistor, {"resistance": Quantity(1, "V")}, "電阻值"),
        (Inductor, {"inductance": 0}, "電感值"),
        (Inductor, {"initial_current": math.nan}, "初始電流"),
        (SeriesRL, {"resistance": -0.1}, "電阻值"),
        (SeriesRL, {"inductance": 0}, "電感值"),
        (Capacitor, {"capacitance": 0}, "電容值"),
        (Capacitor, {"capacitance": Quantity(1, "mH")}, "電容值"),
        (Capacitor, {"signs": "+ -"}, "正負號"),
        (Source, {"resistance": -1}, "內阻"),
        (Source, {"signs": "*"}, "正負號"),
        (Source, {"voltage": math.inf}, "沒有負載時的電壓"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("元件", params)
    assert caught.value.fix


def test_wrong_wiring_is_pointed_out():
    """電流接到電壓的埠：單位不同。"""
    net = Net()
    one, two = net.add(R, "甲", None, a=1.0), net.add(R, "乙")
    with pytest.raises(LabControlError, match="單位|A"):
        net.join(two, a=(one, "i"))
        compile_model(net.model)


def test_only_the_far_end_may_be_left_open():
    net = Net()
    block = net.add(L, "電感")
    found = [p for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert [(p.block_id, p.error.port) for p in found] == [(block, "a")]
    for kind in (Capacitor, Source):
        assert all(p.required for p in kind("甲", {"signs": "+-"}).input_ports)
        assert not kind("甲", {"signs": ""}).input_ports


def test_marks_on_the_diagram():
    source = Source("電源", {"signs": "-+", "external": True})
    assert [source.port_mark(p.name) for p in source.input_ports] == ["E", "−", "+"]
    cap = Capacitor("電容", {"signs": "+-"})
    assert [cap.port_mark(p.name) for p in cap.input_ports] == ["+", "−"]
    for block in (cap, source):
        assert block.port_mark("v") == ""
    assert [Resistor("電阻").port_mark(x) for x in ("a", "b", "i")] == ["a", "b", ""]


def test_parameters_can_be_changed_while_running():
    """執行中把電阻加倍：電容電壓連續，之後的時間常數加倍。"""
    net = Net()
    r = net.add(R, "R", {"resistance": 100}, a=5.0)
    c = net.add(C, "C", {"capacitance": 1e-4}, i1=(r, "i"))
    net.join(r, b=(c, "v"))
    t, v = net.run(
        (c, "v"),
        stop=0.01,
        step="0.0001",
        then=lambda s: s.tune(r, {"resistance": 200}),
    )
    middle = 5 * (1 - math.exp(-1))
    late = t >= 0.01
    exact = 5 - (5 - middle) * np.exp(-(t[late] - 0.01) / 0.02)
    assert v[late] == pytest.approx(exact, abs=1e-6)


def test_internal_resistance_cannot_become_zero_while_running():
    source = Source("電源", {"resistance": 1})
    with pytest.raises(LabControlError, match="直接饋通"):
        source.tune({"resistance": 0})
    source.tune({"resistance": 2, "voltage": 9, "signs": "+"})
    assert source.outputs(0.0, (1.5,), np.zeros(0), np.zeros(0)) == (12.0,)


# --- 線性化與存檔 ---


def test_linearized_rlc_matches_the_hand_calculation():
    net, source, coil, cap = rlc(4)
    net.model.remove(source)
    supply = net.add("sources.constant", "電源", {"value": 5})
    net.join(coil, a=(supply, "y"))
    point = equilibrium(net.model)
    result = linearize(net.model, "電源", [(cap, "v")], point)
    assert sorted(result.state_values) == pytest.approx([0, 5], abs=1e-9)
    poles = sorted(np.linalg.eigvals(result.system.a), key=lambda z: z.imag)
    swing = math.sqrt(1e6 - 200**2)
    assert poles == pytest.approx([complex(-200, -swing), complex(-200, swing)], rel=1e-9)
    assert result.system.b.max() == pytest.approx(100)  # 1 / L


def test_file_round_trip_gives_the_same_result():
    net, source, coil, cap = rlc(4, internal=0.3, current=0.1)
    refs = [(source, "v"), (coil, "i"), (cap, "v")]
    before = net.run(*refs, stop=0.01, step="0.0001")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.01, step="0.0001"), before)


def test_same_result_as_the_example_made_of_basic_blocks():
    """以電路元件取代 RLC 範例的加減、乘除與積分，結果相同。"""
    from pathlib import Path

    loaded = load_model(Path(__file__).parents[1] / "examples" / "rlc_circuit.lcmodel", LIBRARY)
    with Simulation(compile_model(loaded.model), loaded.settings.step) as simulation:
        simulation.run(loaded.settings.stop_time)
    _, old_v, old_i = (s.values for s in simulation.result["示波器"].series)
    net = Net()
    step = net.add("sources.step", "電源", {"final_value": 5, "step_time": Quantity(10, "ms")})
    coil = net.add(RL, "線圈", {"resistance": 4, "inductance": 0.01}, a=(step, "y"))
    cap = net.add(C, "電容", {"capacitance": 1e-4}, i1=(coil, "i"))
    net.join(coil, b=(cap, "v"))
    _, v, i = net.run((cap, "v"), (coil, "i"), stop=0.05, step=loaded.settings.step)
    assert v == pytest.approx(old_v, abs=1e-12) and i == pytest.approx(old_i, abs=1e-12)
