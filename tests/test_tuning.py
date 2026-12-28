"""PID 整定：和手算的增益、python-control 及 PID 模組的模擬比對。"""

import cmath
import math
from pathlib import Path

import control
import numpy as np
import pytest

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.systems import (
    LinearSystemError,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.analysis.timeresponse import TimeResponseError, measure_step, step_response
from labcontrol.analysis.tuning import ControllerKind, StepModel, fit_step_model, tune_pid
from labcontrol.analysis.workspace import Variable
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

tf = transfer_function
P, PI, PD, PID = ControllerKind
MOTOR = tf([8], [1, 2, 0])
LAG = tf([2], [10, 1])
THIRD = tf([1], [1, 3, 3, 1])


def value(g, w, h=None):
    """依使用說明的公式計算 PID 模組在一個頻率的值。"""
    s = 1j * w
    if h is None:
        return g.kp + g.ki / s + (g.kd * s / (g.filter_time * s + 1) if g.kd else 0)
    z = cmath.exp(s * h)
    lag = g.filter_time
    return g.kp + g.ki * h / (z - 1) + g.kd * (z - 1) / ((lag + h) * z - lag)


# --- 和手算比對 ---


def test_pi_for_first_order_plant_matches_hand_calculation():
    found = tune_pid(LAG, PI, crossover=0.5, phase_margin=70)
    # C = -e^(j70°) / P(j0.5) = -e^(j70°) (1 + 5j) / 2
    wanted = -cmath.exp(1j * math.radians(70)) * (1 + 5j) / 2
    assert found.kp == pytest.approx(wanted.real, rel=1e-12)
    assert found.ki == pytest.approx(-wanted.imag * 0.5, rel=1e-12)
    assert found.kd == 0 and found.derivative_time == 0
    assert found.integral_time == pytest.approx(found.kp / found.ki)
    assert found.margins.phase_margin == pytest.approx(70, abs=1e-9)
    assert found.margins.phases[0].frequency == pytest.approx(0.5, rel=1e-12)


def test_pid_times_match_the_quadratic_formula():
    # 濾波時間極短時，Ti = 4 Td 的相位是 tan φ = ω Td - 1 / (4 ω Td)
    w, margin = 1.2, 55
    found = tune_pid(THIRD, PID, crossover=w, phase_margin=margin, filter_time=1e-9)
    phase = math.radians(margin - 180) + 3 * math.atan(w)
    t = math.tan(phase)
    assert found.derivative_time == pytest.approx((t + math.hypot(t, 1)) / (2 * w), rel=1e-7)
    assert found.integral_time == pytest.approx(4 * found.derivative_time, rel=1e-12)


def test_p_controller():
    found = tune_pid(MOTOR, P, crossover=2)
    assert found.kp == pytest.approx(2 * math.hypot(2, 2) / 8, rel=1e-13)
    assert found.phase_margin == pytest.approx(45, abs=1e-10)
    # 只指定相位裕度：-90° - atan(ω / 2) = -180° + 60°
    found = tune_pid(MOTOR, P, phase_margin=60)
    assert found.crossover == pytest.approx(2 * math.tan(math.radians(30)), rel=1e-10)
    # 靈敏度超過 2 時仍保持指定的裕度，只提醒
    found = tune_pid(tf([1], [1, 4, 6, 4, 1]), P, phase_margin=60)
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-8)
    assert any("靈敏度" in n for n in found.notes)


# --- 裕度符合指定值，並和 python-control 比對 ---


@pytest.mark.parametrize("period", [None, 0.05])
@pytest.mark.parametrize("kind", [PI, PD, PID])
@pytest.mark.parametrize("margin", [40, 60, 75])
@pytest.mark.parametrize(
    ("plant", "at"),
    [
        (MOTOR, {PI: 0.3, PD: 3, PID: 2}),
        (THIRD, {PI: 0.4, PD: 1.3, PID: 1}),
        (tf([-3], [5, 6, 1]), {PI: 0.4, PD: 1.6, PID: 1}),
        (state_space([[0, 1], [-4, -0.8]], [0, 4], [1, 0]), {PI: 1.95, PD: 2.6, PID: 2.6}),
    ],
)
def test_margins_are_as_requested(plant, at, kind, margin, period):
    found = tune_pid(plant, kind, crossover=at[kind], phase_margin=margin, sample_time=period)
    w = found.crossover
    assert w == at[kind]
    point = 1j * w if period is None else cmath.exp(1j * w * period)
    process = plant if period is None else discretize(plant, period).system
    loop = value(found, w, period) * process.evaluate(point)[0, 0]
    assert abs(loop) == pytest.approx(1, rel=1e-9)
    assert math.degrees(cmath.phase(loop)) == pytest.approx(margin - 180, abs=1e-7)
    assert found.phase_margin == pytest.approx(margin, abs=1e-7)
    assert any(
        p.frequency == pytest.approx(w, rel=1e-8) and p.margin == pytest.approx(margin, abs=1e-6)
        for p in found.margins.phases
    )
    # 閉迴路的極點由 python-control 另外計算
    c = found.controller
    dt = period or 0
    outside = control.feedback(
        control.ss(process.a, process.b, process.c, process.d, dt)
        * control.ss(c.a, c.b, c.c, c.d, dt)
    ).poles()
    assert (outside.real.max() if period is None else np.abs(outside).max()) < (period and 1 or 0)
    # 控制器的線性系統和模組的公式相同
    for v in (0.1, 1, 20):
        z = 1j * v if period is None else cmath.exp(1j * v * period)
        assert c.evaluate(z)[0, 0] == pytest.approx(value(found, v, period), rel=1e-9)


@pytest.mark.parametrize("period", [None, 0.02])
@pytest.mark.parametrize("kind", [P, PI, PID])
def test_bandwidth_is_as_requested(kind, period):
    width = 1.25
    found = tune_pid(THIRD, kind, bandwidth=width, sample_time=period)
    assert found.bandwidth.frequency == pytest.approx(width, rel=1e-6)
    if kind is not P:
        assert found.margins.phase_margin == pytest.approx(60, abs=1e-6)
    process = THIRD if period is None else discretize(THIRD, period).system
    points = [0, 1j * width] if period is None else [1, cmath.exp(1j * width * period)]
    if kind is P:
        low, high = (found.kp * process.evaluate(z)[0, 0] for z in points)
        steady = abs(low / (1 + low))
    else:
        high = value(found, width, period) * process.evaluate(points[1])[0, 0]
        steady = 1
    assert abs(high / (1 + high)) == pytest.approx(steady / math.sqrt(2), rel=1e-6)


@pytest.mark.parametrize("kind", [P, PI, PD, PID])
def test_random_plants(kind):
    random = np.random.default_rng(20261228)
    done = 0
    for _ in range(40):
        poles = -np.exp(random.uniform(-3, 3, 3))
        plant = zero_pole_gain([], poles, float(np.exp(random.uniform(-5, 5))))
        period = [None, 0.1 / -poles.min()][int(random.integers(2))]
        found = tune_pid(plant, kind, sample_time=period, phase_margin=55)
        assert found.closed_loop.stable
        assert found.margins.phase_margin == pytest.approx(55, abs=1e-5)
        if kind is not P:
            assert found.margins.sensitivity_peak <= 2
        assert found.kp > 0 and found.ki >= 0 and found.kd >= 0
        done += 1
    assert done == 40


def test_gain_units_do_not_matter():
    one = tune_pid(THIRD, PID, phase_margin=50)
    other = tune_pid(tf([1e9], [1, 3, 3, 1]), PID, phase_margin=50)
    assert other.kp * 1e9 == pytest.approx(one.kp, rel=1e-9)
    slow = tune_pid(tf([1], [1e9, 3e6, 3e3, 1]), PID, phase_margin=50)  # 時間慢 1000 倍
    assert slow.derivative_time == pytest.approx(1000 * one.derivative_time, rel=1e-6)


def test_reversed_and_unstable_plants():
    direct = tune_pid(THIRD, PID)
    reverse = tune_pid(series(THIRD, -1), PID)
    assert (reverse.kp, reverse.ki, reverse.kd) == pytest.approx(
        (-direct.kp, -direct.ki, -direct.kd), rel=1e-9
    )
    assert reverse.step.overshoot == pytest.approx(direct.step.overshoot, rel=1e-6)
    # 1 / (s - 1) 穩態的倍率是負值，但增益須是正值
    found = tune_pid(tf([1], [1, -1]), PI, crossover=3)
    assert found.kp > 0 and found.closed_loop.stable
    assert any("降到" in n for n in found.notes)


# --- 延遲 ---


@pytest.mark.parametrize("kind", [PI, PID])
def test_delay_with_continuous_controller(kind):
    found = tune_pid(StepModel(2, 10, 1), kind, crossover=0.4)
    w = 0.4
    loop = value(found, w) * 2 / (10j * w + 1) * cmath.exp(-1j * w)
    assert loop == pytest.approx(cmath.exp(1j * math.radians(-120)), abs=1e-10)
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-5)
    # 增益裕度和準確的延遲比對
    g = found.margins.gains[0]
    exact = value(found, g.frequency) * 2 / (10j * g.frequency + 1) * cmath.exp(-1j * g.frequency)
    assert exact * g.factor == pytest.approx(-1, abs=1e-4)


@pytest.mark.parametrize("model", [StepModel(2, 10, 1), StepModel(2, 1, 2), StepModel(5, 3, 0.05)])
@pytest.mark.parametrize("kind", [PI, PID])
def test_delayed_metrics_match_an_independent_simulation(kind, model):
    crossover = 2 if model.delay < 0.1 else None
    found = tune_pid(model, kind, crossover=crossover)
    dt = min(model.delay / 50, 0.001)
    lag, steps = round(model.delay / dt), round((25 if crossover else 40) / dt)
    decay = math.exp(-dt / model.time_constant)
    y = integral = filtered = 0.0
    commands, outputs = [0.0] * lag, []
    for k in range(steps):  # 前向差分
        outputs.append(y)
        error = 1 - y
        slope = (error - filtered) / found.filter_time if found.kd else 0.0
        commands.append(found.kp * error + integral + found.kd * slope)
        integral += dt * found.ki * error
        filtered += dt * slope
        target = model.gain * commands[k]
        y = target + (y - target) * decay
    record = Variable("輸出", np.array(outputs), time=np.arange(steps) * dt)
    wanted = measure_step(record, at=0, initial=0, final=1)
    for name in ("rise_time", "settling_time", "peak_time"):
        assert getattr(found.step, name) == pytest.approx(getattr(wanted, name), rel=0.01), name
    assert found.step.overshoot == pytest.approx(wanted.overshoot, abs=3e-3)
    assert found.step.undershoot == 0
    assert found.step.steady_error == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("delay", [1e-12, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3])
@pytest.mark.parametrize("plant", [THIRD, LAG, MOTOR])
def test_very_short_delay(plant, delay):
    without = tune_pid(plant, PID, crossover=1)
    short = tune_pid(plant, PID, crossover=1, delay=delay)
    assert short.margins.phase_margin == pytest.approx(60, abs=1e-6)
    assert short.kp == pytest.approx(without.kp, rel=3e-3)
    assert short.step.rise_time == pytest.approx(without.step.rise_time, rel=5e-3)
    assert short.step.overshoot == pytest.approx(without.step.overshoot, abs=3e-3)
    # 增益裕度代回準確的延遲確認
    for g in short.margins.gains[:1]:
        s = 1j * g.frequency
        loop = value(short, g.frequency) * plant.evaluate(s)[0, 0] * cmath.exp(-s * delay)
        assert loop * g.factor == pytest.approx(-1, abs=1e-4)
    assert short.margins.gains or delay < 1e-7  # 極短時忽略
    assert short.bandwidth.frequency == pytest.approx(without.bandwidth.frequency, rel=0.01)


def test_delayed_metrics_with_direct_feedthrough():
    plant = tf([-0.2, 1], [1, 1])
    found = tune_pid(plant, PI, crossover=0.8, delay=0.3)
    sampled = tune_pid(plant, PI, crossover=0.8, delay=0.3, sample_time=0.005)
    assert found.step.undershoot == pytest.approx(sampled.step.undershoot, rel=0.02)
    assert found.step.undershoot > 0.05
    assert found.step.settling_time == pytest.approx(sampled.step.settling_time, rel=0.02)


@pytest.mark.parametrize("delay", [0.03, 0.1, 0.17, 0.2, 0.4567])
def test_delay_with_sampled_controller_matches_exact_simulation(delay):
    """取樣時刻的閉迴路，和逐段以指數公式計算的一階受控體比對。"""
    h, tau, gain = 0.1, 2.0, 3.0
    found = tune_pid(StepModel(gain, tau, delay), PID, sample_time=h, crossover=0.8)
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-6)
    count = 100
    commands, outputs = [], []
    integral = filtered = y = 0.0
    lag = found.filter_time + h
    for k in range(count):
        outputs.append(y)
        error = 1 - y
        slope = (error - filtered) / lag
        commands.append(found.kp * error + integral + found.kd * slope)
        integral += h * found.ki * error
        filtered += h * slope
        # 下一個週期內，輸入在延遲過後改變一次
        start = k * h
        edges = [start] + [n * h + delay for n in range(count) if start < n * h + delay < start + h]
        for a, b in zip(edges, [*edges[1:], start + h], strict=True):
            n = math.floor(((a + b) / 2 - delay) / h)
            u = commands[n] if n >= 0 else 0.0
            y = gain * u + (y - gain * u) * math.exp(-(b - a) / tau)
    predicted = step_response(found.closed_loop, np.arange(count) * h).values
    assert predicted == pytest.approx(np.array(outputs), abs=1e-9)


@pytest.mark.parametrize("delay", [0.1, 0.13, 0.3])
def test_delayed_plant_with_direct_feedthrough(delay):
    h, w = 0.1, 2.0
    found = tune_pid(tf([0.5, 3], [1, 1]), PI, crossover=w, sample_time=h, delay=delay)
    z = cmath.exp(1j * w * h)
    # 0.5 + 2.5 / (s + 1)：輸入晚 count 個週期，其中 rest 秒已經換成較新的輸入
    count = math.ceil(delay / h - 1e-9)
    rest = count * h - delay
    newer = 1 - math.exp(-rest)
    older = 1 - math.exp(-h) - newer
    lagged = 2.5 * (older * z**-count + newer * z ** (1 - count)) / (z - math.exp(-h))
    plant = 0.5 * z**-count + lagged
    assert value(found, w, h) * plant == pytest.approx(cmath.exp(-2j * math.pi / 3), abs=1e-9)


def test_small_phase_margin_can_be_chosen_automatically():
    found = tune_pid(THIRD, PI, phase_margin=20)
    assert found.margins.phase_margin == pytest.approx(20, abs=1e-6)
    assert found.margins.sensitivity_peak > 2


def test_long_delay_is_slowed_down_until_robust():
    found = tune_pid(StepModel(2, 1, 5), PI)
    assert found.margins.sensitivity_peak <= 2
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-5)


def test_delay_in_a_discrete_plant():
    plant = discretize(LAG, 0.5).system
    one = tune_pid(plant, PI, delay=1, crossover=0.3)
    other = tune_pid(LAG, PI, delay=1, sample_time=Quantity(500, "ms"), crossover=0.3)
    assert (one.kp, one.ki) == pytest.approx((other.kp, other.ki), rel=1e-9)
    with pytest.raises(LinearSystemError, match="整數倍"):
        tune_pid(plant, PI, delay=0.7)


# --- 直接填入 PID 模組 ---


def simulate(found, plant, step, stop, delays=0):
    model = Model(load_library())
    target = model.add("labcontrol.sources.step", "命令", {"step_time": 0, "final_value": 1})
    pid = model.add("labcontrol.control.pid", "控制器", found.parameters)
    numerator, denominator = plant.as_transfer_function()
    process = model.add(
        "labcontrol.continuous.transfer_function",
        "受控體",
        {"numerator": list(numerator), "denominator": list(denominator)},
    )
    scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
    model.connect((target, "y"), (pid, "setpoint"))
    model.connect((process, "y"), (pid, "measurement"))
    source = pid
    for k in range(delays):
        wait = model.add(
            "labcontrol.discrete.unit_delay", f"延遲{k}", {"period": found.sample_time}
        )
        model.connect((source, "y"), (wait, "u"))
        source = wait
    model.connect((source, "y"), (process, "u"))
    model.connect((process, "y"), (scope, "u1"))
    model.connect((pid, "y"), (scope, "u2"))
    with Simulation(compile_model(model), step=step) as simulation:
        simulation.run(stop)
    record = simulation.result["紀錄"]
    return record.time, record.series[0].values, record.series[1].values


@pytest.mark.parametrize("kind", [P, PI, PD, PID])
def test_simulated_block_matches_prediction(kind):
    found = tune_pid(MOTOR, kind)
    time, output, command = simulate(found, MOTOR, "0.002", 30)
    assert output == pytest.approx(step_response(found.closed_loop, time).values, abs=1e-6)
    assert command[0] == pytest.approx(found.first_output, rel=1e-12)
    measured = measure_step(Variable("輸出", output, time=time), at=0, initial=0, final=1)
    assert measured.overshoot == pytest.approx(found.step.overshoot, abs=1e-4)
    assert measured.settling_time == pytest.approx(found.step.settling_time, abs=0.01)
    assert measured.rise_time == pytest.approx(found.step.rise_time, abs=0.005)


@pytest.mark.parametrize("delays", [0, 1, 3])
@pytest.mark.parametrize("kind", [PI, PID])
def test_simulated_discrete_block_matches_prediction(kind, delays):
    h = 0.1
    found = tune_pid(LAG, kind, crossover=0.4, sample_time=h, delay=delays * h)
    assert found.parameters["timing"] == "discrete" and found.parameters["period"] == h
    time, output, command = simulate(found, LAG, "0.02", 30, delays)
    assert output[::5] == pytest.approx(
        step_response(found.closed_loop, time[::5]).values, abs=1e-8
    )
    assert command[0] == pytest.approx(found.first_output, rel=1e-12)


def test_first_output_with_direct_feedthrough():
    plant = tf([0.5, 3], [1, 1])
    found = tune_pid(plant, PI, crossover=1, phase_margin=100)
    assert found.first_output == pytest.approx(found.kp / (1 + 0.5 * found.kp))
    first = step_response(feedback(found.controller, plant), [0]).values[0]
    assert found.first_output == pytest.approx(first)


# --- 步階響應的模型 ---


def recorded(gain=2.0, tau=3.0, delay=0.8, noise=0.0, change=0.5, dt=0.05, stop=30.0, start=2.0):
    time = np.arange(0, stop + dt / 2, dt)
    since = np.maximum(time - start - delay, 0)
    values = 20 + gain * change * -np.expm1(-since / tau)
    values += noise * np.random.default_rng(3).standard_normal(len(time))
    command = np.where(time < start - 1e-9, 1.0, 1.0 + change)
    return Variable("溫度", values, time=time), Variable("電壓", command, time=time)


@pytest.mark.parametrize(
    ("gain", "tau", "delay"), [(2, 3, 0.8), (-0.4, 5, 0), (100, 0.7, 6.03), (1e-6, 2, 0.02)]
)
def test_step_model_from_exact_data(gain, tau, delay):
    found = fit_step_model(*recorded(gain, tau, delay))
    assert found.gain == pytest.approx(gain, rel=1e-6)
    assert found.time_constant == pytest.approx(tau, rel=1e-5)
    assert found.delay == pytest.approx(delay, abs=1e-5)
    assert found.residual < 1e-6
    # 延遲比取樣間隔 0.05 秒短時提醒，整定的結果也保留提醒
    assert len(found.notes) == (delay < 0.05)
    if found.notes:
        assert tune_pid(found, PI, crossover=1 / tau).notes[0] == found.notes[0]
    if not delay:
        assert found.delay == 0


def test_step_model_with_noise_and_missing_values():
    output, command = recorded(noise=0.02)
    values = output.values.copy()
    values[100:110] = np.nan
    found = fit_step_model(Variable("溫度", values, time=output.time), command)
    assert found.gain == pytest.approx(2, rel=0.01)
    assert found.time_constant == pytest.approx(3, rel=0.03)
    assert found.delay == pytest.approx(0.8, abs=0.05)
    assert found.residual == pytest.approx(0.02, rel=0.1)


def test_step_model_uses_only_the_chosen_step():
    output, command = recorded(stop=60)
    time = output.time
    again = np.maximum(time - 40 - 0.8, 0)
    values = output.values - 6 * -np.expm1(-again / 3)
    voltage = np.where(time >= 40 - 1e-9, -1.5, command.values)
    pair = Variable("溫度", values, time=time), Variable("電壓", voltage, time=time)
    for at in (2, 40):
        found = fit_step_model(*pair, at=at)
        assert (found.gain, found.time_constant, found.delay) == pytest.approx(
            (2, 3, 0.8), abs=1e-3
        )
    assert fit_step_model(*pair, at=2, stop=20).gain == pytest.approx(2, rel=1e-4)
    # 指定的時刻可以在輸入改變前後的兩筆之間
    assert fit_step_model(*pair, at=1.95).gain == pytest.approx(2, rel=1e-3)
    with pytest.raises(TimeResponseError, match="晚於"):
        fit_step_model(*pair, at=2, stop=50)


def test_step_model_ignores_data_before_the_previous_step():
    time = np.arange(0, 60, 0.05)
    voltage = np.where(time < 39 - 1e-9, 9.0, np.where(time < 40 - 1e-9, 0.0, 1.0))
    values = np.where(time < 39 - 1e-9, 18.0, 2 * -np.expm1(-np.maximum(time - 40, 0) / 3))
    pair = Variable("y", values, time=time), Variable("u", voltage, time=time)
    assert fit_step_model(*pair, at=40).gain == pytest.approx(2, rel=1e-4)


def test_tuning_from_a_recorded_step():
    model = fit_step_model(*recorded())
    found = tune_pid(model, PI)
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-5)
    exact = tune_pid(tf([2], [3, 1]), PI, delay=0.8)
    assert (found.kp, found.ki) == pytest.approx((exact.kp, exact.ki), rel=1e-4)


def test_step_model_explains_doubtful_results():
    output, command = recorded(tau=12, stop=30)
    assert any("推估" in n for n in fit_step_model(output, command).notes)
    time = output.time
    ringing = step_response(tf([1], [1, 0.3, 1]), np.maximum(time - 2, 0)[40:]).values
    values = np.concatenate([np.zeros(40), ringing])
    assert any(
        "不適合" in n for n in fit_step_model(Variable("y", values, time=time), command).notes
    )
    fast = recorded(tau=0.01)
    assert any("時間常數比取樣間隔" in n for n in fit_step_model(*fast).notes)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: np.maximum(t - 2, 0), "往同一個方向"),
        (lambda t: np.zeros(len(t)), "沒有改變"),
        (lambda t: np.random.default_rng(1).standard_normal(len(t)), "和雜訊"),
    ],
)
def test_step_model_refuses(change, message):
    output, command = recorded()
    with pytest.raises(TimeResponseError, match=message) as caught:
        fit_step_model(Variable("y", change(output.time), time=output.time), command)
    assert caught.value.fix


def test_step_model_needs_enough_data():
    output, command = recorded(dt=0.5, stop=5)
    with pytest.raises(TimeResponseError, match="只有"):
        fit_step_model(output, command)


# --- 說明與錯誤的輸入 ---


def test_notes():
    # 交越頻率之後另有共振，倍率再次經過 1，那裡的裕度較小
    plant = series(tf([1], [0.2, 1, 0]), tf([1, 0.05, 16], [1, 0.05, 25]))
    found = tune_pid(plant, PI, crossover=0.5, phase_margin=70)
    assert found.phase_margin == pytest.approx(70)
    assert 0 < found.margins.phase_margin < 60
    assert any("rad/s 的相位裕度只有" in n for n in found.notes)
    assert any("取樣太慢" in n for n in tune_pid(THIRD, PI, sample_time=1).notes)
    assert tune_pid(MOTOR, PID).notes == ()


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: tune_pid(LAG, "PI"), "沒有控制器"),
        (lambda: tune_pid(3, PI), "不是線性系統"),
        (lambda: tune_pid(state_space([[-1]], [[1, 1]], [1]), PI), "2 個輸入"),
        (lambda: tune_pid(tf([0], [1, 1]), PI), "輸出和輸入無關"),
        (lambda: tune_pid(LAG, PI, crossover=1, bandwidth=1), "同時指定"),
        (lambda: tune_pid(LAG, P, crossover=1, phase_margin=60), "只有一個增益"),
        (lambda: tune_pid(LAG, PI, crossover=0), "大於 0"),
        (lambda: tune_pid(LAG, PI, crossover=[1, 2]), "大於 0"),
        (lambda: tune_pid(LAG, PI, crossover=1, phase_margin=180), "180 度不合規定"),
        (lambda: tune_pid(LAG, PI, crossover=1, delay=-1), "延遲不合規定"),
        (lambda: tune_pid(LAG, PID, crossover=1, time_ratio=-1), "大於 0"),
        (lambda: tune_pid(LAG, PID, crossover=1, filter_time=0), "無法計算微分"),
        (lambda: tune_pid(StepModel(1, 1, 1), PI, delay=1), "已經包含"),
        (lambda: tune_pid(LAG, PI, crossover=40, sample_time=0.1), "取樣頻率的一半"),
        (lambda: tune_pid(StepModel(1, 1, 1), PI, crossover=4), "超過 180 度"),
        (lambda: tune_pid(discretize(LAG, 0.1).system, PI, sample_time=0.2), "不同"),
        (lambda: tune_pid(LAG, PI), "沒有限制速度"),
        (lambda: tune_pid(MOTOR, PI, phase_margin=80), "已經超過自動選擇"),
        (lambda: tune_pid(series(tf([1], [1, 0, 0]), -1), PID), "提供 60 度"),
        (lambda: tune_pid(THIRD, PI, crossover=1.5), "最多只有 11.07 度"),
        (lambda: tune_pid(tf([1], [1, 1]), PD, crossover=1), "至少有 135 度"),
        (lambda: tune_pid(series(LAG, -1), PD, crossover=1), "至少有 95.71 度"),
        (
            lambda: tune_pid(tf([1], [1, -1]), PI, crossover=0.5),
            "最多只有 26.56 度[^。]*\n.*提高交越頻率",
        ),
        (lambda: tune_pid(THIRD, PD, bandwidth=0.01), "不能使頻寬"),
        (lambda: tune_pid(StepModel(2, 10, 1), PID, bandwidth=2), "不能使頻寬"),  # 共振使它跳過
        (lambda: tune_pid(tf([1], [1, 0, 0]), PI, crossover=1), "最多只有 0 度"),
        (lambda: tune_pid(THIRD, P, bandwidth=0.8), "倍率須超過 1"),
        (lambda: tune_pid(tf([1, 0], [1, 3, 1]), PI, crossover=5), "不穩定"),
        (lambda: tune_pid(StepModel(2, 1, 2), PD), "逐次降低"),
        (lambda: tune_pid(StepModel(1, 1, 10), PI, sample_time=0.01), "狀態"),
        (lambda: tune_pid(tf([1, 0, 1], [1, 3, 3, 1]), PI, crossover=1), "倍率是 0"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_discrete_controller_may_have_no_filter():
    found = tune_pid(MOTOR, PID, sample_time=0.05, filter_time=0)
    assert found.parameters["filter_time"] == 0
    assert found.margins.phase_margin == pytest.approx(60, abs=1e-6)


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## PID 整定\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
