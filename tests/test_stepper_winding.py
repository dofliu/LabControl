"""步進馬達的線圈與驅動器。

預期值由手算（相量）、SciPy 的逐段積分或電流固定的步進馬達取得，不使用被測的算式。"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from test_mechanical import LIBRARY, SOLVERS, Net, tight

from labcontrol.blocks.motors import StepperDriver, StepperWinding
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize, operating_point

MOTOR, DRIVER, STEPPER = "motors.stepper_winding", "motors.stepper_driver", "motors.stepper"
STEP = math.radians(1.8)
K, R, L, J, B = 0.2, 1.5, 3e-3, 5.4e-6, 1e-4  # 馬達的預設值
PEAK, GAIN = 2.0, 100.0  # 驅動器的預設值
N = 50  # 1.8° 的馬達，一圈有 50 個電氣週期


def ports(block, *names):
    return [(block, name) for name in names]


def ramp(net, rate, start=0.0):
    return net.add("sources.ramp", None, {"slope": rate, "initial_value": start}), "y"


def drive(net, steps, motor=None, driver=None, supply=24.0, current=None, **inputs):
    """馬達與驅動器接成的組合。"""
    inputs = {"t1": 0.0, **inputs}
    block = net.add(MOTOR, "馬達", motor, **inputs)
    chip = net.add(DRIVER, "驅動器", driver, steps=steps, supply=supply)
    if current is not None:
        net.join(chip, current=current)
    net.join(chip, ia=(block, "ia"), ib=(block, "ib"))
    net.join(block, va=(chip, "va"), vb=(chip, "vb"))
    return block, chip


def test_undefined_supply_is_not_unlimited():
    """NaN 的電源要傳到引擎，才會指出來源，不可以當成電壓足夠。"""
    va, vb, drawn, _ = StepperDriver("驅動器", {}).outputs(
        0.0, (0.0, 1.0, math.nan, 0.1, 0.0), np.zeros(0), np.zeros(1)
    )
    assert math.isnan(va) and math.isnan(vb) and math.isnan(drawn)


# --- 線圈與力矩的手算 ---


def test_current_rises_with_the_electrical_time_constant():
    """轉子幾乎不動：i = V/R (1 − e^(−t R/L))，兩相互不影響。"""
    net = Net()
    block = net.add(MOTOR, "馬達", {"inertia": 1e6, "heat": True}, va=3.0, vb=-6.0, t1=0.0)
    t, a, b, heat = net.run(*ports(block, "ia", "ib", "power"), stop=0.01, step="1e-5")
    rise = 1 - np.exp(-t * 500)
    assert a == pytest.approx(2 * rise, abs=1e-9)
    assert b == pytest.approx(-4 * rise, abs=1e-9)
    assert heat == pytest.approx(1.5 * 20 * rise**2, abs=1e-8)


@pytest.mark.parametrize(("load", "holds"), [(0.56, True), (0.57, False)])
def test_both_phases_on_hold_more_by_root_two(load, holds):
    """兩相都通 2 A：平衡位置在半步，保持力矩 √2 × 0.2 × 2 = 0.5657 N·m。"""
    net = Net()
    slow = net.add("sources.ramp", "負載", {"slope": load})
    limit = net.add("nonlinear.saturation", "上限", {"lower": 0, "upper": load}, u=(slow, "y"))
    params = {"initial_ia": 2, "initial_ib": 2, "initial_angle": STEP / 2, "viscous": 2e-3}
    block = net.add(MOTOR, "馬達", params, va=3.0, vb=3.0, t1=(limit, "y"))
    _, angle = net.run((block, "angle"), stop=1.3, step="5e-5")
    if holds:
        rest = STEP / 2 - math.asin(load / (0.4 * math.sqrt(2))) / N
        assert angle[-1] == pytest.approx(rest, abs=1e-5)
    else:
        assert angle[-1] < -4 * STEP


@pytest.mark.parametrize("load", [0.0, 0.1, -0.3, 0.39])
def test_standstill_agrees_with_the_constant_current_motor(load):
    """電流等於目標時，保持力矩是 0.2 × 2 = 0.4 N·m，落後 asin(T / 0.4) / 50。"""
    rest = STEP - math.asin(load / 0.4) / N
    motor = {"torque": True, "viscous": 5e-3, "initial_angle": rest + 1e-3}
    net = Net()
    block, chip = drive(net, 1.0, motor, t1=load)
    net.join(block, added=1e-5)
    _, angle, torque, a, b = net.run(
        *ports(block, "angle", "torque", "ia", "ib"), stop=0.6, step="4e-5"
    )
    assert angle[-1] == pytest.approx(rest, abs=1e-8)
    assert torque[-1] == pytest.approx(load, abs=1e-6)
    assert (a[-1], b[-1]) == pytest.approx((0, 2), abs=1e-6)


@pytest.mark.parametrize("way", [1, -1])
def test_slow_running_agrees_with_the_constant_current_motor(way):
    """每秒 200 步，1/16 微步：轉子的位置和「步進馬達」相差不到 0.02 步。"""
    found = []
    for kind in ("winding", "constant"):
        net = Net()
        steps = ramp(net, 200 * way)
        params = {"viscous": 2e-3, "inertia": 2e-5}
        if kind == "winding":
            block, _ = drive(net, steps, params, {"microsteps": 16}, t1=0.1 * way)
        else:
            params |= {"microsteps": 16}
            block = net.add(STEPPER, "馬達", params, steps=steps, t1=0.1 * way)
        found.append(net.run((block, "angle"), stop=0.2, step="4e-5")[1] / STEP)
    late = len(found[0]) // 4  # 起動時線圈的電流還沒有建立
    assert found[0][late:] == pytest.approx(found[1][late:], abs=0.02)
    assert way * found[0][-1] > 39


# --- 力矩隨轉速下降 ---


def period_of(step, count):
    """每個電氣週期 count 個時間步時的角速度。"""
    return 2 * math.pi / (N * count * float(step))


@pytest.mark.parametrize("lead", [0.3, 1.2, 2.2, -0.8])
def test_steady_torque_with_sinusoidal_voltages(lead):
    """相量手算：I = (V e^(jδ) − jKω) / (R + jNωL)，力矩 = K × I 和 q 軸同相的分量。"""
    w, volts = period_of("5e-6", 200), 20.0
    reactance = N * w * L
    current = (volts * np.exp(1j * lead) - 1j * K * w) / (R + 1j * reactance)
    net = Net()
    phases = [
        net.add(
            "sources.sine",
            None,
            {"amplitude": volts, "frequency": N * w / 2 / math.pi, "phase": lead + shift},
        )
        for shift in (math.pi / 2, 0)
    ]
    motor = {"inertia": 1e6, "initial_speed": w, "viscous": 0, "torque": True}
    motor |= {"initial_ia": current.real, "initial_ib": current.imag}
    block = net.add(MOTOR, "馬達", motor, t1=0.0, va=(phases[0], "y"), vb=(phases[1], "y"))
    t, torque, a, b = net.run(*ports(block, "torque", "ia", "ib"), stop=0.003, step="5e-6")
    assert torque == pytest.approx(np.full(len(t), K * current.imag), abs=1e-6)
    exact = current * np.exp(1j * N * w * t)
    assert a == pytest.approx(exact.real, abs=1e-5)
    assert b == pytest.approx(exact.imag, abs=1e-5)


def mean_torque(lead, step, supply, driver, cycles, count=200):
    """轉速固定，命令比轉子超前 lead 步時，最後一個電氣週期的平均力矩。"""
    w = period_of(step, count)
    net = Net()
    motor = {"inertia": 1e6, "initial_speed": w, "viscous": 0, "torque": True}
    driver = {"microsteps": 256, **driver}
    block, chip = drive(net, ramp(net, w / STEP, lead), motor, driver, supply)
    stop = repr(round(float(step) * count * cycles, 9))
    _, torque, limited = net.run((block, "torque"), (chip, "limited"), stop=stop, step=step)
    return torque[-count - 1 : -1].mean(), limited[-count - 1 : -1].mean()


def largest(values):
    """每隔 1/8 週期的力矩，配合成常數加上弦波，取最大值。"""
    parts = np.fft.rfft(values) / len(values)
    assert np.abs(parts[2:]).max() < 0.02 * abs(parts[1])  # 確實是弦波
    return parts[0].real + 2 * abs(parts[1])


def by_hand(volts, resistance, w):
    impedance = math.hypot(resistance, N * w * L)
    return K * (volts / impedance - K * w * resistance / impedance**2)


@pytest.mark.parametrize("step", ["1e-5", "4e-6"])
def test_largest_torque_while_the_voltage_is_sufficient(step):
    """電壓足夠時，驅動器相當於 (增益 + 電阻) × 目標的弦波電壓和「增益」這麼大的電阻。"""
    w = period_of(step, 200)
    found = [mean_torque(x, step, 1000.0, {}, 4) for x in np.arange(0, 4, 0.5)]
    assert not any(limited for _, limited in found)
    exact = by_hand((GAIN + R) * PEAK, GAIN + R, w)
    assert largest([x for x, _ in found]) == pytest.approx(exact, rel=1e-3)


@pytest.mark.parametrize("step", ["3e-6", "2e-6"])
def test_largest_torque_when_the_supply_is_the_limit(step):
    """電壓完全受限時是方波，基本波是 4/π × 電源電壓；諧波電流的平均力矩是 0。"""
    w = period_of(step, 200)
    cycles = math.ceil(0.012 / (200 * float(step)))  # 等直流的電流衰減
    driver = {"peak": 200}
    found = [mean_torque(x, step, 24.0, driver, cycles) for x in np.arange(0, 4, 0.5)]
    assert all(limited == 1 for _, limited in found)
    exact = by_hand(4 / math.pi * 24, R, w)
    assert exact < 0.2  # 不到保持力矩的一半
    # 步長在換向時的誤差約 1%，步長減半時誤差也減半。
    assert largest([x for x, _ in found]) == pytest.approx(exact, rel=0.012)


def accelerate(net, rate, seconds):
    """等加速到每秒 rate 步，之後維持。"""
    speed = net.add("sources.ramp", None, {"slope": rate / seconds})
    limit = net.add("nonlinear.saturation", None, {"lower": 0, "upper": rate}, u=(speed, "y"))
    return net.add("continuous.integrator", None, u=(limit, "y")), "y"


@pytest.mark.parametrize(("supply", "keeps"), [(24.0, False), (60.0, True)])
def test_higher_supply_voltage_keeps_the_torque_at_high_speed(supply, keeps):
    """每秒 8000 步、負載 0.12 N·m：24 V 時失步，60 V 時跟得上；電流固定的模型看不出差別。"""
    net = Net()
    steps = accelerate(net, 8000, 0.2)
    motor = {"inertia": 2.5e-5}
    block, _ = drive(net, steps, motor, {"microsteps": 16}, supply, t1=0.12)
    ideal = net.add(
        STEPPER, "比較", {"microsteps": 16, "inertia": 2.5e-5, "viscous": 1e-3}, steps=steps, t1=0.1
    )
    _, angle, wanted, lost = net.run(
        (block, "angle"), steps, (ideal, "lost"), stop=0.3, step="2e-5"
    )
    assert not lost.any()
    assert (abs(wanted[-1] - angle[-1] / STEP) < 2) == keeps


# --- 功率與獨立積分 ---


@pytest.mark.parametrize("supply", [24.0, 300.0])
def test_energy_from_the_supply_is_work_heat_and_stored_energy(supply):
    """加速、負載與電壓受限的過程；功率由同一個求解器積分。"""
    net = Net()
    block, chip = drive(
        net, accelerate(net, 4000, 0.02), {"heat": True}, {"microsteps": 8}, supply, t1=0.05
    )
    load = net.add("math.gain", None, {"gain": 0.05}, u=(block, "w"))
    drag = net.add("math.product", None, u1=(block, "w"), u2=(block, "w"))
    source = net.add("math.gain", None, {"gain": supply}, u=(chip, "i_supply"))
    powers = [(source, "y"), (load, "y"), (drag, "y"), (block, "power")]
    totals = [(net.add("continuous.integrator", None, u=p), "y") for p in powers]
    refs = [*totals, *ports(block, "w", "ia", "ib"), (chip, "limited")]
    _, given, work, square, heat, w, a, b, limited = net.run(*refs, stop=0.04, step="5e-6")
    stored = J * w**2 / 2 + L * (a**2 + b**2) / 2
    assert given == pytest.approx(work + B * square + heat + stored, abs=2e-5 * given.max())
    assert limited[-2000:].any() == (supply == 24)


def independent(rate, micro, supply, load, times):
    """逐個微步積分；命令是 rate × t，在微步的中點切換。"""
    flips = np.arange(0.5, rate * micro * times[-1]) / (rate * micro)
    edges = [0.0, *flips, times[-1]]
    y, found = np.zeros(4), np.zeros((4, len(times)))
    for k in range(len(edges) - 1):
        target = PEAK * np.exp(1j * math.pi / 2 * k / micro)

        def rates(t, y, target=target):
            angle, w, a, b = y
            field = np.exp(1j * N * angle)
            now = complex(a, b)
            want = R * target + GAIN * (target - now)
            volts = complex(
                np.clip(want.real, -supply, supply), np.clip(want.imag, -supply, supply)
            )
            slope = (volts - R * now - 1j * K * w * field) / L
            torque = K * (now * field.conjugate()).imag
            return [w, (torque - load - B * w) / J, slope.real, slope.imag]

        a, b = edges[k], edges[k + 1]
        inside = (times >= a) & (times <= b)
        part = solve_ivp(rates, (a, b), y, "LSODA", dense_output=True, rtol=1e-10, atol=1e-12)
        found[:, inside] = part.sol(times[inside])
        y = part.y[:, -1]
    return found


@pytest.mark.parametrize("solver", SOLVERS[1:])
def test_running_follows_an_independent_integration(solver):
    """12 V 時每次換步都有一段電壓受限；包含開始與停止受限的轉折。"""
    net = Net()
    block, chip = drive(net, ramp(net, 500), None, {"microsteps": 4}, 12.0, t1=0.05)
    step = "2e-6" if solver == "rk4" else "1e-3"
    refs = [*ports(block, "angle", "w", "ia", "ib"), (chip, "limited")]
    t, *found, limited = net.run(*refs, stop=0.02, step=step, solver=solver, **tight(solver))
    assert limited.any() and not limited.all()
    assert solver == "rk4" or len(t) < 1000  # 沒有反覆停下
    near = 1e-2 if solver == "rk4" else 1e-5  # RK4 最多晚一步讀到命令
    for values, wanted in zip(found, independent(500, 4, 12.0, 0.05, t), strict=True):
        assert values == pytest.approx(wanted, abs=near * np.abs(wanted).max())


# --- 驅動器 ---


def outputs(steps, supply=24.0, a=0.0, b=0.0, ratio=1.0, **params):
    chip = StepperDriver("甲", params)
    count = chip.update(0.0, (steps, ratio, supply, a, b), np.zeros(0), np.zeros(1))
    return chip.outputs(0.0, (None, ratio, supply, a, b), np.zeros(0), count)


@pytest.mark.parametrize(
    ("steps", "a", "b", "va", "vb", "limited"),
    [
        (0, 2, 0, 3, 0, False),  # 電流等於目標：只剩電阻的壓降
        (0, 1.9, 0.1, 13, -10, False),
        (1, 0.1, 1, -10, 24, True),
        (2, 0, 0, -24, 0, True),
        (3, 0, -2.1, 0, 7, False),
        (0.5, math.sqrt(2), math.sqrt(2), 1.5 * math.sqrt(2), 1.5 * math.sqrt(2), False),
        (4e9 + 1, 0, 2, 0, 3, False),
        (-1, 0, -2, 0, -3, False),
    ],
)
def test_driver_voltage_by_hand(steps, a, b, va, vb, limited):
    """V = 1.5 × 目標 + 100 × (目標 − 電流)，限制在 ±24 V；電源的功率等於兩相的功率。"""
    found = outputs(steps, a=a, b=b, microsteps=2)
    assert found[:2] == pytest.approx((va, vb), abs=1e-9)
    assert found[2] * 24 == pytest.approx(va * a + vb * b, abs=1e-9)
    assert found[3] == limited


@pytest.mark.parametrize(("steps", "count"), [(0.4, 0), (0.7, 3), (-0.7, -3), (0.625, 2)])
def test_driver_rounds_to_a_microstep(steps, count):
    """剛好在中點時維持原來的位置。"""
    chip = StepperDriver("甲", {"microsteps": 4})
    held = np.array([0.0 if count == 0 else math.copysign(2, count)])
    if count == 0:
        steps = 0.1
    assert chip.update(0.0, (steps, 1, 24, 0, 0), np.zeros(0), held) == [count]


@pytest.mark.parametrize(("steps", "port"), [(0, "ia"), (2, "ia"), (1, "ib"), (3, "ib")])
def test_variable_step_stops_where_the_limit_ends(steps, port):
    """電流到 1.79 A 時 3 + 100 (2 − i) = 24 V，不再受限；主要時間步是 1 ms，仍停在這個時刻。"""
    net = Net()
    block, chip = drive(net, steps, {"inertia": 1e6})
    t, current, limited = net.run(
        (block, port), (chip, "limited"), stop=0.001, step="0.001", solver="dop853", rtol=1e-10
    )
    k = np.abs(np.abs(current) - 1.79).argmin()
    assert abs(current[k]) == pytest.approx(1.79, abs=1e-6)
    assert t[k] == pytest.approx(-L / R * math.log(1 - 1.79 * R / 24), abs=1e-8)
    assert limited[1:k].all() and not limited[k + 1 :].any()


def test_driver_without_supply_gives_no_voltage():
    assert [float(x) for x in outputs(0, supply=0.0, a=1.0)] == [0, 0, 0, 1]


def test_current_ratio_reduces_the_torque():
    """電流減半，0.1 N·m 的落後由 asin(1/4) 增加到 asin(1/2)；0 時由負載帶動。"""
    for ratio in (0.5, 0.0):
        net = Net()
        motor = {"viscous": 5e-3, "inertia": 1e-5}
        block, _ = drive(net, 0.0, motor, current=ratio, t1=0.1)
        _, w, angle = net.run(*ports(block, "w", "angle"), stop=0.5, step="4e-5")
        if ratio:
            assert angle[-1] == pytest.approx(-math.asin(0.5) / N, abs=1e-7)
        else:
            assert w[-1] < -1


def test_driver_reads_the_command_at_the_start():
    """由 5.25 步開始，電流的初始值也相符時完全不動。"""
    phase = math.pi / 2 * 5.25
    motor = {"initial_angle": 5.25 * STEP, "initial_ia": 2 * math.cos(phase)}
    motor["initial_ib"] = 2 * math.sin(phase)
    net = Net()
    block, _ = drive(net, 5.25, motor, {"microsteps": 4})
    _, angle = net.run((block, "angle"), stop=0.01, step="4e-5")
    assert angle == pytest.approx(np.full(len(angle), 5.25 * STEP), abs=1e-12)


def test_supply_with_internal_resistance_needs_a_capacitor():
    """直接接有內阻的電源是代數迴路；加上電容後，電容的電壓因取用電流而下降。"""
    net = Net()
    source = net.add("electrical.source", "電源", {"voltage": 24, "resistance": 0.5})
    _, chip = drive(net, 0.0, supply=(source, "v"))
    net.join(source, i1=(chip, "i_supply"))
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(net.model)

    net = Net()
    store = net.add("electrical.capacitor", "電容", {"capacitance": 1e-3, "initial_voltage": 24})
    feed = net.add("electrical.resistor", "內阻", {"resistance": 0.5}, a=24.0, b=(store, "v"))
    block, chip = drive(net, 0.0, supply=(store, "v"))
    balance = net.add("math.sum", None, {"signs": "+-"}, u1=(feed, "i"), u2=(chip, "i_supply"))
    net.join(store, i1=(balance, "y"))
    _, v, a = net.run((store, "v"), (block, "ia"), stop=0.05, step="2e-5")
    # 穩態的功率 1.5 × 2² = 6 W：(24 − v) / 0.5 × v = 6。
    assert v[-1] == pytest.approx(12 + math.sqrt(144 - 3), rel=1e-6)
    assert v.min() < v[-1] and a[-1] == pytest.approx(2, abs=1e-6)


# --- 埠、線性化、參數與存檔 ---


def test_static_friction_holds_the_rotor():
    """1/8 微步的力矩 0.4 sin(11.25°) = 0.078 N·m：小於靜摩擦時不動，折算慣量不影響。"""
    for static, moves in ((0.08, False), (0.075, True)):
        net = Net()
        motor = {"static": static, "kinetic": 0.05}
        block, _ = drive(net, 0.125, motor, {"microsteps": 8}, added=1e-5)
        _, w, angle = net.run(*ports(block, "w", "angle"), stop=0.03, step="2e-5")
        assert angle.any() == moves and w[-1] == 0


def test_only_the_acceleration_uses_the_torques():
    block = StepperWinding("甲", {"acceleration": True, "heat": True, "torque": True})
    outs, ins = ([p.name for p in x] for x in (block.output_ports, block.input_ports))
    assert outs == ["w", "angle", "ia", "ib", "acceleration", "power", "torque"]
    groups = {
        tuple(outs[k] for k in g.outputs): [ins[k] for k in g.inputs] for g in block.output_groups
    }
    assert groups[("acceleration",)] == ["t1", "added"]
    assert [v for k, v in groups.items() if k != ("acceleration",)] == [[]]


def test_position_can_be_fed_back_to_the_command():
    net = Net()
    block = net.add(MOTOR, "馬達", t1=0.0)
    back = net.add("math.gain", None, {"gain": 1 / STEP}, u=(block, "angle"))
    chip = net.add(DRIVER, "驅動器", steps=(back, "y"), supply=24.0)
    net.join(chip, ia=(block, "ia"), ib=(block, "ib"))
    net.join(block, va=(chip, "va"), vb=(chip, "vb"))
    compile_model(net.model)


def test_acceleration_is_the_slope_of_the_speed():
    net = Net()
    block, _ = drive(net, 1.0, {"acceleration": True}, t1=0.05)
    t, w, rate = net.run(*ports(block, "w", "acceleration"), stop=0.005, step="1e-6")
    assert rate[2:-2] == pytest.approx(np.gradient(w, t)[2:-2], abs=1e-3 * np.abs(rate).max())


def test_command_has_no_slope_in_the_linearized_model():
    net = Net()
    block, _ = drive(net, ramp(net, 0.0))
    command = next(n.id for n in net.model.nodes if n.block.spec.type_id.endswith("ramp"))
    point = operating_point(net.model, "0.01")
    system = linearize(net.model, [(command, "y")], [(block, "angle")], point).system
    assert not (system.d - system.c @ np.linalg.solve(system.a, system.b)).any()


def test_linearized_poles_by_hand():
    """平衡位置在 0、沒有負載：A 相與轉子互不影響，B 相、角度與轉速互相耦合。"""
    net = Net()
    block, _ = drive(net, 0.0)
    load = next(n.id for n in net.model.nodes if n.block.params.get("value") == 0.0)
    system = linearize(net.model, [(load, "y")], [(block, "angle")], equilibrium(net.model)).system
    coupled = [
        [0, 1, 0],
        [-K * PEAK * N / J, -B / J, K / J],
        [0, -K / L, -(R + GAIN) / L],
    ]
    exact = [*np.linalg.eigvals(np.array(coupled)), -(R + GAIN) / L]
    assert np.sort_complex(np.linalg.eigvals(system.a)) == pytest.approx(
        np.sort_complex(exact), rel=1e-4
    )


@pytest.mark.parametrize(
    ("kind", "params", "words"),
    [
        (StepperWinding, {"step_angle": 0}, "步距角"),
        (StepperWinding, {"resistance": 0}, "相電阻"),
        (StepperWinding, {"inductance": -1}, "相電感"),
        (StepperWinding, {"constant": Quantity(1, "A")}, "馬達常數"),
        (StepperWinding, {"inertia": math.nan}, "轉子慣量"),
        (StepperWinding, {"static": 0.1, "kinetic": 0.2}, "靜摩擦力矩"),
        (StepperWinding, {"signs": "x"}, "正負號"),
        (StepperDriver, {"microsteps": 0}, "每步的微步數"),
        (StepperDriver, {"peak": 0}, "電流峰值"),
        (StepperDriver, {"gain": 0}, "電流控制增益"),
        (StepperDriver, {"resistance": -1}, "補償的電阻"),
    ],
)
def test_wrong_parameters(kind, params, words):
    with pytest.raises(LabControlError, match=words) as caught:
        kind("甲", params)
    assert caught.value.fix


@pytest.mark.parametrize("port", ["supply", "current"])
def test_negative_supply_or_current_is_explained(port):
    net = Net()
    drive(net, 0.0, **{port: -1.0})
    with pytest.raises(LabControlError, match="不可小於 0") as caught:
        net.run(stop=0.01, step="0.001")
    assert caught.value.port == port and caught.value.fix


def test_required_inputs_and_marks():
    net = Net()
    blocks = [net.add(MOTOR, "馬達", {"torque": True}), net.add(DRIVER, "驅動器")]
    found = [p.error.port for p in net.model.check().problems if p.severity is Severity.ERROR]
    assert found == ["va", "vb", "t1", "steps", "supply", "ia", "ib"]
    marks = []
    for block in (net.model.node(b).block for b in blocks):
        marks += [
            [block.port_mark(p.name) for p in side]
            for side in (block.input_ports, block.output_ports)
        ]
    assert marks == [
        ["Va", "Vb", "T−", "J"],
        ["", "", "ia", "ib", "T"],
        ["步", "I", "Vs", "ia", "ib"],
        ["Va", "Vb", "Is", "受限"],
    ]


def test_current_and_motor_constant_can_be_changed_while_running():
    net = Net()
    motor = {"viscous": 5e-3, "inertia": 1e-5}
    block, chip = drive(net, 0.0, motor, t1=0.1)

    def change(simulation):
        simulation.tune(chip, {"peak": 1})
        simulation.tune(block, {"constant": 0.3})

    _, angle = net.run((block, "angle"), stop=0.4, step="4e-5", then=change)
    assert angle[10000] == pytest.approx(-math.asin(0.1 / 0.4) / N, abs=1e-6)
    assert angle[-1] == pytest.approx(-math.asin(0.1 / 0.3) / N, abs=1e-6)


def test_file_round_trip_gives_the_same_result():
    net = Net()
    block, chip = drive(net, 1.0, {"torque": True, "static": 0.02}, {"microsteps": 16}, t1=0.1)
    refs = [*ports(block, "w", "angle", "ia", "torque"), *ports(chip, "i_supply", "limited")]
    before = net.run(*refs, stop=0.02, step="2e-5")
    text = dump_model(net.model)
    net.model = parse_model(text, LIBRARY).model
    assert dump_model(net.model) == text
    assert np.array_equal(net.run(*refs, stop=0.02, step="2e-5"), before)
