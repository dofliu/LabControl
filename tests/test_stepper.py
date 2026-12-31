"""步進馬達。

預期值由手算、線性化的二階系統或 SciPy 的分段積分取得，不使用被測的算式。"""

import math
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import cumulative_simpson, solve_ivp
from test_mechanical import LIBRARY, SOLVERS, Net, tight

from labcontrol.blocks.motors import Stepper
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize

STEPPER = "motors.stepper"
STEP = math.radians(1.8)
TH, J, B = 0.4, 5.4e-6, 1e-3  # 預設值：保持力矩、慣量、黏滯係數


def single(steps=0.0, load=0.0, **params):
    net = Net()
    return net, net.add(STEPPER, "馬達", params, steps=steps, t1=load)


def ramp(net, rate, start=0.0):
    """由 ``start`` 開始、每秒 ``rate`` 步的命令。"""
    return net.add("sources.ramp", "命令", {"slope": rate, "start_time": start}), "y"


def ports(block, *names):
    return [(block, name) for name in names]


# --- 平衡位置與振盪 ---


@pytest.mark.parametrize("load", [0.0, 0.1, -0.3, 0.39])
def test_rest_position_under_a_load(load):
    """負載使轉子落後 asin(T / Th) 的電氣角，除以 50 是機械角。"""
    rest = STEP - math.asin(load / 0.4) / 50
    net, block = single(1.0, load, torque=True, viscous=5e-3, initial_angle=rest + 1e-3)
    refs = ports(block, "angle", "lost", "torque")
    _, angle, lost, torque = net.run(*refs, stop=0.2, step="2e-5")
    assert angle[-1] == pytest.approx(rest, abs=1e-10)
    assert torque[-1] == pytest.approx(load, abs=1e-8)
    assert lost[-1] == 0


@pytest.mark.parametrize("load", [0.0, 0.2])
def test_small_oscillation_frequency(load):
    """ω² = 50 × Th × cos δ / J；沒有負載時是 306.3 Hz。"""
    rest = -math.asin(load / 0.4) / 50
    net, block = single(0.0, load, viscous=0, initial_angle=rest + 1e-5)
    t, angle = net.run((block, "angle"), stop=0.05, step="1e-5")
    omega = math.sqrt(50 * 0.4 * math.sqrt(1 - (load / 0.4) ** 2) / 5.4e-6)
    if not load:
        assert omega / 2 / math.pi == pytest.approx(306.3, abs=0.05)
    assert angle - rest == pytest.approx(1e-5 * np.cos(omega * t), abs=2e-8)


def test_damped_ringing_after_a_small_displacement():
    net, block = single(0.0, initial_angle=1e-5)
    t, angle = net.run((block, "angle"), stop=0.03, step="1e-5")
    decay = B / (2 * J)
    omega = math.sqrt(50 * TH / J - decay**2)
    exact = 1e-5 * np.exp(-decay * t) * (np.cos(omega * t) + decay / omega * np.sin(omega * t))
    assert angle == pytest.approx(exact, abs=1e-9)


def test_energy_of_a_full_step_is_conserved():
    """沒有摩擦時跨一步：最大速度由位能差 Th / 50 決定，並過衝到第 2 步。"""
    net, block = single(1.0, viscous=0)
    _, w, angle = net.run(*ports(block, "w", "angle"), stop=0.05, step="2e-6")
    assert w.max() == pytest.approx(math.sqrt(2 * TH / 50 / J), rel=1e-5)
    assert angle.max() == pytest.approx(2 * STEP, rel=1e-5)
    energy = J * w**2 / 2 - TH / 50 * np.cos(50 * (STEP - angle))
    assert np.ptp(energy[1:]) < 1e-6 * TH / 50


def test_work_of_the_field_is_load_friction_and_kinetic_energy():
    """跨一步的過程，包含負載、折算慣量與黏滯摩擦。"""
    net, block = single(1.0, 0.1, torque=True)
    net.join(block, added=2e-5)
    t, w, torque = net.run(*ports(block, "w", "torque"), stop=0.05, step="1e-5")
    # 第一筆的力矩是命令改變之前的值。
    work = cumulative_simpson(((torque - 0.1 - B * w) * w)[1:], x=t[1:], initial=0)
    kinetic = 2.54e-5 * w[1:] ** 2 / 2
    assert np.abs(work - (kinetic - kinetic[0])).max() < 1e-5 * kinetic.max()


# --- 失步 ---


@pytest.mark.parametrize(("load", "holds"), [(0.396, True), (0.404, False)])
@pytest.mark.parametrize("way", [1, -1])
def test_load_above_the_holding_torque_slips(load, holds, way):
    """慢慢加上負載，才不會因為衝過平衡位置而提早失步。"""
    net = Net()
    slow = net.add("sources.ramp", "負載", {"slope": way})
    limit = net.add("nonlinear.saturation", "上限", {"lower": -load, "upper": load}, u=(slow, "y"))
    block = net.add(STEPPER, "馬達", steps=0.0, t1=(limit, "y"))
    _, angle, lost = net.run(*ports(block, "angle", "lost"), stop=1.2, step="5e-5")
    if holds:
        assert not lost.any()
        assert angle[-1] == pytest.approx(-way * math.asin(load / 0.4) / 50, abs=1e-6)
    else:
        assert way * lost[-1] > 100  # 往負載的方向一直轉


@pytest.mark.parametrize(
    ("jump", "arrives", "lost"),
    [(1, 1, 0), (-1, -1, 0), (3, -1, 4), (5, 1, 4), (100, 0, 100), (-7, 1, -8)],
)
def test_sudden_command_only_moves_to_the_nearest_position(jump, arrives, lost):
    """磁場每 4 步重複；一次改變太多時，轉子只到最近的平衡位置，差 4 的倍數。"""
    net, block = single(jump, viscous=5e-3)
    _, angle, missed = net.run(*ports(block, "angle", "lost"), stop=0.1, step="2e-5")
    assert angle[-1] / STEP == pytest.approx(arrives, abs=1e-6)
    assert missed[-1] == lost


def independent(rate, stop, times, *, micro=1, load=0.0, total=J, viscous=B):
    """每個微步是一段平滑的運動，逐段積分。命令是 rate × t，在微步的中點切換。"""
    edges = [0.0, *(np.arange(0.5, rate * micro * stop) / (rate * micro)), stop]
    y, found = np.zeros(2), np.zeros((2, len(times)))
    for k, (a, b) in enumerate(pairwise(edges)):

        def rates(t, y, field=k / micro * STEP):
            return [y[1], (TH * math.sin(50 * (field - y[0])) - load - viscous * y[1]) / total]

        part = solve_ivp(rates, (a, b), y, "DOP853", dense_output=True, rtol=1e-11, atol=1e-13)
        inside = (times >= a) & (times <= b)
        if inside.any():
            found[:, inside] = part.sol(times[inside])
        y = part.y[:, -1]
    return found


@pytest.mark.parametrize("solver", SOLVERS[1:])
@pytest.mark.parametrize(("rate", "micro", "load"), [(400, 1, 0.1), (-250, 4, 0.05)])
def test_running_follows_an_independent_integration(solver, rate, micro, load):
    net = Net()
    block = net.add(STEPPER, "馬達", {"microsteps": micro}, t1=load, steps=ramp(net, rate))
    step = "1e-5" if solver == "rk4" else "1e-3"
    refs = ports(block, "angle", "w")
    t, *found = net.run(*refs, stop=0.05, step=step, solver=solver, **tight(solver))
    if rate > 0:
        exact = independent(rate, 0.05, t, micro=micro, load=load)
    else:
        exact = -independent(-rate, 0.05, t, micro=micro, load=-load)
    near = 3e-2 if solver == "rk4" else 1e-6  # RK4 最多晚一步讀到命令
    for values, wanted in zip(found, exact, strict=True):
        assert values == pytest.approx(wanted, abs=near * np.abs(wanted).max())


@pytest.mark.parametrize("wheel", [0.0, 5e-5])
def test_starting_rate_limit_agrees_with_an_independent_integration(wheel):
    """由靜止直接以固定的步率起動：太快或慣量太大時失步。結果和獨立積分相同。"""
    kept = []
    for rate in (200, 600, 1000, 2000, 5000, 20000):
        net = Net()
        block = net.add(STEPPER, "馬達", t1=0.05, added=wheel, steps=ramp(net, rate))
        t, angle, lost = net.run(
            *ports(block, "angle", "lost"), stop=0.05, step="1e-3", solver="dop853", rtol=1e-9
        )
        exact = independent(rate, 0.05, t[-1:], load=0.05, total=J + wheel)[0, -1]
        assert angle[-1] == pytest.approx(exact, abs=1e-3 * STEP)
        assert abs(rate * 0.05 - lost[-1] - exact / STEP) <= 2.5  # 命令、失步與角度相符
        kept.append(abs(lost[-1]) < 1)
    assert kept[0] and not kept[-1]


# --- 微步、電流比例、摩擦 ---


@pytest.mark.parametrize(
    ("micro", "command", "position"),
    [(1, 0.4, 0), (1, 0.6, 1), (2, 0.7, 0.5), (8, 0.7, 0.75), (8, -0.7, -0.75), (16, 1.03, 1.0)],
)
def test_command_is_rounded_to_a_microstep(micro, command, position):
    net, block = single(command, microsteps=micro, viscous=5e-3)
    _, angle = net.run((block, "angle"), stop=0.15, step="2e-5")
    assert angle[-1] / STEP == pytest.approx(position, abs=1e-8)


def test_command_at_a_midpoint_does_not_chatter():
    """剛好在兩個微步的中點時維持原來的位置；變步長不會反覆停下。"""
    net, block = single(0.5)
    t, angle = net.run((block, "angle"), stop=0.01, step="0.001", solver="rk45")
    assert not angle.any() and len(t) == 11


@pytest.mark.parametrize("scale", [1.0, 0.5, 0.0])
def test_current_scales_the_torque(scale):
    """負載 0.1 N·m：半電流時落後增加；沒有通電時由負載帶動。"""
    net = Net()
    block = net.add(STEPPER, "馬達", steps=0.0, current=scale, t1=0.1)
    _, w, angle = net.run(*ports(block, "w", "angle"), stop=0.2, step="2e-5")
    if scale:
        assert angle[-1] == pytest.approx(-math.asin(0.1 / (0.4 * scale)) / 50, abs=1e-9)
    else:
        assert w[-1] == pytest.approx(-0.1 / B, rel=1e-9)


@pytest.mark.parametrize(("command", "moves"), [(0.16, False), (0.17, True)])
@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_static_friction_holds_small_microsteps(command, moves, solver):
    """靜摩擦 0.1 N·m 需要 asin(0.25) / 90° = 0.1609 步；較小的命令完全不動。"""
    net, block = single(command, microsteps=100, static=0.1, kinetic=0.08)
    _, w, angle = net.run(*ports(block, "w", "angle"), stop=0.05, step="2e-5", solver=solver)
    assert angle.any() == moves
    assert w[-1] == 0  # 停住


def test_variable_step_starts_moving_at_the_exact_time():
    """負載每秒增加 1 N·m，0.0534 秒超過靜摩擦；主要時間步是 0.1 秒，仍停在開始滑動的時刻。"""
    net = Net()
    slow = net.add("sources.ramp", "負載", {"slope": 1.0})
    block = net.add(STEPPER, "馬達", {"static": 0.0534, "kinetic": 0.05}, steps=0.0, t1=(slow, "y"))
    t, angle = net.run((block, "angle"), stop=0.1, step="0.1", solver="rk45")
    assert np.abs(t - 0.0534).min() < 1e-6
    assert not angle[t < 0.0534].any() and angle[-1] < 0


def test_dry_friction_stops_inside_the_band():
    """乾摩擦下停住的位置，磁場的力矩不超過靜摩擦；停下後不再移動。"""
    net, block = single(1.0, static=0.05, kinetic=0.05, viscous=0, torque=True)
    refs = ports(block, "w", "angle", "torque")
    _, w, angle, torque = net.run(*refs, stop=0.1, step="1e-5")
    assert w[-1] == 0 and np.ptp(angle[-1000:]) == 0
    assert abs(torque[-1]) <= 0.05


@pytest.mark.parametrize(("lag", "lost"), [(1.9, 0), (-1.9, 0), (2.1, 4), (-5.9, -4), (6.1, 8)])
def test_lost_steps_belong_to_the_nearest_rest_position(lag, lost):
    """落後不到 2 步時會回到原來的位置，不算失步。"""
    found = Stepper("甲").outputs(0.0, (None,) * 4, np.array([-lag * STEP, 0]), np.array([0, 0.0]))
    assert found[2] == lost


def test_driver_starts_at_the_microstep_nearest_to_the_rotor():
    """初始角度是 5.25 步，命令相同時一開始就在平衡位置。"""
    net, block = single(5.25, microsteps=4, initial_angle=5.25 * STEP)
    _, angle, lost = net.run(*ports(block, "angle", "lost"), stop=0.01, step="1e-4")
    assert angle == pytest.approx(np.full(101, 5.25 * STEP), abs=1e-12) and not lost.any()


def test_new_command_and_start_of_motion_are_decided_together():
    """停住時命令改變一步：磁場的力矩 0.4 超過靜摩擦，同一次更新就開始滑動。"""
    block = Stepper("甲", {"static": 0.1, "kinetic": 0.1})
    found = block.update(0.0, (1.0, 1.0, 0.0, 0.0), np.zeros(2), np.array([0.0, 0.0]))
    assert found == pytest.approx([1, 1])


def test_step_that_passes_zero_speed_uses_the_new_command():
    """速度剛反向時命令改變一步。摩擦 0.1：新的力矩往正方向，因此停在 0 後往回，不是繼續反向。"""
    block = Stepper("甲", {"static": 0.1, "kinetic": 0.1, "viscous": 0})
    state = np.array([0.5 * STEP, -0.5])  # 原來的磁場往負方向拉 0.283，新的往正方向拉 0.283
    found = block.reset(0.0, (1.0, 1.0, 0.0, 0.0), state, np.array([1.0, 0.0]))
    after = block.update(0.0, (1.0, 1.0, 0.0, 0.0), state, np.array([1.0, 0.0]))
    assert found[1] == 0 and after[0] == 1


# --- 和傳動相接、代數迴路 ---


def test_screw_table_reaches_the_commanded_position():
    """導程 8 mm 的螺桿推動 2 kg：200 步是一圈。停下後的誤差不超過負載與摩擦造成的落後。"""
    net = Net()
    command = net.add("nonlinear.saturation", "目標", {"lower": 0, "upper": 200}, u=ramp(net, 1000))
    block = net.add(STEPPER, "馬達", {"microsteps": 16, "outside": True}, steps=(command, "y"))
    drive = net.add(
        "mechanical.screw",
        "螺桿",
        {"lead": 8e-3, "efficiency": 0.5, "load": 2.0},
        w1=(block, "w"),
        angle1=(block, "angle"),
        f2=10.0,
    )
    net.join(block, **{to: (drive, port) for to, port in
                       (("t1", "t1"), ("added", "added"), ("friction", "friction"))})  # fmt: skip
    refs = [(drive, "x2"), *ports(block, "w", "lost")]
    t, x, w, lost = net.run(*refs, stop=0.4, step="2e-5")
    arm = 8e-3 / (2 * math.pi)
    slack = arm * math.asin(2 * 10 * arm / 0.4) / 50
    assert not lost.any() and w[-1] == 0
    assert 8e-3 - slack <= x[-1] <= 8e-3 + slack
    middle = (t > 0.1) & (t < 0.19)
    assert w[middle].mean() == pytest.approx(1000 * STEP, rel=0.01)


def test_only_the_optional_outputs_use_the_inputs():
    block = Stepper("甲", {"acceleration": True, "outside": True, "torque": True})
    outputs = [p.name for p in block.output_ports]
    inputs = [p.name for p in block.input_ports]
    assert outputs == ["w", "angle", "lost", "acceleration", "torque"]
    assert inputs == ["steps", "current", "t1", "added", "friction"]
    groups = {
        tuple(outputs[k] for k in g.outputs): [inputs[k] for k in g.inputs]
        for g in block.output_groups
    }
    assert groups == {
        ("w", "angle", "lost"): [],
        ("acceleration",): inputs[1:],
        ("torque",): ["current"],
    }


def test_command_from_the_position_is_not_a_loop_but_acceleration_is():
    net = Net()
    block = net.add(STEPPER, "馬達", {"acceleration": True, "torque": True})
    for port, source in (("steps", "angle"), ("t1", "torque")):
        net.join(block, **{port: (net.add("math.gain", None, u=(block, source)), "y")})
    compile_model(net.model)
    net = Net()
    block = net.add(STEPPER, "馬達", {"acceleration": True}, steps=0.0)
    net.join(block, t1=(net.add("math.gain", None, u=(block, "acceleration")), "y"))
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(net.model)


def test_acceleration_is_the_slope_of_the_speed():
    net, block = single(1.0, 0.1, acceleration=True)
    t, w, rate = net.run(*ports(block, "w", "acceleration"), stop=0.01, step="1e-6")
    slope = np.gradient(w, t)
    assert rate[2:-2] == pytest.approx(slope[2:-2], abs=1e-4 * np.abs(rate).max())


# --- 參數、線性化與存檔 ---


def test_linearized_stiffness():
    """極點是 J s² + B s + 50 Th cos δ 的根；命令是一格一格的，斜率是 0。"""
    net, block = single(0.0, 0.2)
    load = next(n.id for n in net.model.nodes if n.block.params.get("value") == 0.2)
    system = linearize(net.model, [(load, "y")], [(block, "angle")], equilibrium(net.model)).system
    stiffness = 50 * TH * math.sqrt(0.75)
    exact = np.roots([J, B, stiffness])
    assert np.sort_complex(np.linalg.eigvals(system.a)) == pytest.approx(
        np.sort_complex(exact), rel=1e-5
    )
    gain = system.d - system.c @ np.linalg.solve(system.a, system.b)
    assert gain.item() == pytest.approx(-1 / stiffness, rel=1e-5)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"step_angle": 0}, "步距角"),
        ({"microsteps": 0}, "每步的微步數"),
        ({"microsteps": 1.5}, "每步的微步數"),
        ({"holding": 0}, "保持力矩"),
        ({"holding": Quantity(1, "A")}, "保持力矩"),
        ({"inertia": math.nan}, "轉子慣量"),
        ({"viscous": -1}, "黏滯係數"),
        ({"static": 0.1, "kinetic": 0.2}, "靜摩擦力矩"),
        ({"signs": "x"}, "正負號"),
    ],
)
def test_wrong_parameters(params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        Stepper("甲", params)
    assert caught.value.fix


@pytest.mark.parametrize("port", ["current", "added"])
def test_negative_current_or_inertia_is_explained(port):
    net = Net()
    block = net.add(STEPPER, "馬達", steps=0.0, t1=0.0, **{port: -0.1})
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run((block, "w"), stop=0.01, step="0.001")
    assert caught.value.port == port and caught.value.fix


def test_required_inputs_and_marks():
    net = Net()
    block = net.add(STEPPER, "馬達", {"signs": "-+", "outside": True, "torque": True})
    found = [p.error.port for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert found == ["steps", "t1", "t2", "friction"]
    motor = net.model.node(block).block
    marks = [motor.port_mark(p.name) for p in motor.input_ports]
    assert marks == ["步", "I", "T−", "T+", "J", "Tf"]
    assert [motor.port_mark(p.name) for p in motor.output_ports] == ["", "", "失步", "T"]


def test_holding_torque_can_be_changed_while_running():
    net, block = single(0.0, 0.1, viscous=5e-3)
    _, angle = net.run(
        (block, "angle"), stop=0.1, step="2e-5", then=lambda s: s.tune(block, {"holding": 0.2})
    )
    assert angle[5000] == pytest.approx(-math.asin(0.25) / 50, abs=1e-8)
    assert angle[-1] == pytest.approx(-math.asin(0.5) / 50, abs=1e-8)


def test_file_round_trip_gives_the_same_result():
    net, block = single(1.0, 0.1, microsteps=16, static=0.02, kinetic=0.01, torque=True)
    refs = ports(block, "w", "angle", "lost", "torque")
    before = net.run(*refs, stop=0.02, step="2e-5")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.02, step="2e-5"), before)
