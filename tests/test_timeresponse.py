"""時域分析：和二階系統的公式、python-control、模擬及直接計算的結果比對。"""

import math
import warnings
from pathlib import Path

import control
import numpy as np
import pytest
import scipy.optimize

from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.systems import (
    LinearSystemError,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.analysis.timeresponse import (
    TimeResponseError,
    impulse_response,
    measure_step,
    steady_errors,
    step_metrics,
    step_response,
)
from labcontrol.analysis.workspace import Variable, Workspace
from labcontrol.apps.results import result_variables
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

tf = transfer_function
zpk = zero_pole_gain


def second(size, damping):
    return tf([size**2], [1, 2 * damping * size, size**2])


def second_step(t, size, damping):
    """二階系統步階響應的公式。"""
    fast = size * math.sqrt(1 - damping**2)
    wave = np.cos(fast * t) + damping * size / fast * np.sin(fast * t)
    return 1 - np.exp(-damping * size * t) * wave


# --- 曲線 ---


def test_first_order_curves():
    t = np.array([0, 0.1, 0.5, 2, 7])
    system = tf([6], [0.5, 1])
    assert np.allclose(step_response(system, t).values, 6 * (1 - np.exp(-2 * t)), atol=1e-13)
    assert np.allclose(impulse_response(system, t).values, 12 * np.exp(-2 * t), atol=1e-13)


def test_curves_can_start_later_and_have_irregular_times():
    t = np.sort(np.random.default_rng(3).uniform(0.4, 9, 300))
    assert np.allclose(step_response(second(3, 0.2), t).values, second_step(t, 3, 0.2), atol=1e-12)


@pytest.mark.parametrize("damping", [1e-3, 0.05, 0.3, 0.9])
def test_automatic_times_follow_the_oscillation(damping):
    found = step_response(second(20, damping))
    assert np.allclose(found.values, second_step(found.time, 20, damping), atol=1e-9)
    assert np.diff(found.time).max() <= 0.1 / 20 * (1 + 1e-9)
    assert found.time[0] == 0 and found.time[-1] == pytest.approx(8 / (20 * damping))
    assert not found.notes


def test_automatic_times_resolve_both_fast_and_slow_parts():
    found = step_response(zpk([], [-1e6, -1], 1e6))
    exact = 1 - np.exp(-found.time) - (np.exp(-1e6 * found.time) - np.exp(-found.time)) / (1 - 1e6)
    assert np.allclose(found.values, exact, atol=1e-9)
    assert np.count_nonzero(found.time < 2e-6) > 10 and len(found.time) < 2000


def test_curves_without_a_steady_value():
    t = np.linspace(0, 3, 31)
    assert np.allclose(step_response(tf([1], [1, 0, 0]), t).values, t**2 / 2, atol=1e-12)
    assert np.allclose(impulse_response(tf([1], [1, 0, 0]), t).values, t, atol=1e-12)
    found = step_response(tf([1], [1, -1]), t)
    assert np.allclose(found.values, np.exp(t) - 1, rtol=1e-12)
    assert "不穩定" in found.notes[0]
    assert step_response(tf([1], [1, -2])).time[-1] == pytest.approx(3.5)
    assert step_response(tf([1], [1, 0, 4])).time[-1] == pytest.approx(5 * math.pi)
    assert step_response(tf([1], [1, 0])).time[-1] == 10
    assert step_response(tf([2], [1])).values.tolist() == [2] * 21


def test_direct_term_of_the_impulse_is_reported_separately():
    found = impulse_response(tf([2, 3], [1, 1]), [0, 1])  # 2 + 1 / (s + 1)
    assert found.impulse == 2 and "面積 2" in found.notes[0]
    assert np.allclose(found.values, [1, math.exp(-1)])
    assert impulse_response(tf([1], [1, 1])).impulse == 0


def test_discrete_curves():
    system = tf([1, 0.5], [1, -0.8, 0.1], 0.1)
    k = np.arange(300)
    u, y = np.zeros(300), np.zeros(300)
    for wanted, found in (
        (np.ones(300), step_response(system, 0.1 * k)),
        (np.eye(300)[0], impulse_response(system, 0.1 * k)),
    ):
        u[:] = wanted
        for i in k:
            y[i] = 0.8 * y[i - 1] * (i > 0) - 0.1 * y[i - 2] * (i > 1)
            y[i] += u[i - 1] * (i > 0) + 0.5 * u[i - 2] * (i > 1)
        assert np.allclose(found.values, y, atol=1e-13)
    assert impulse_response(tf([2, 1], [1, 0], 1), [0, 1, 2]).values.tolist() == [2, 1, 0]
    assert step_response(system, [0.2, 0.5]).values == pytest.approx(
        step_response(system, 0.5).values[[2, 5]]
    )
    assert np.allclose(step_response(tf([1], [1, 0, 0], 0.1)).values[:4], [0, 0, 1, 1])


def test_end_time_only():
    assert step_response(second(2, 0.5), 3).time[-1] == 3
    assert step_response(tf([1], [1, -0.5], 0.1), 0.3).time == pytest.approx([0, 0.1, 0.2, 0.3])


def test_state_units_do_not_matter():
    a = np.array([[0, 1e9], [-4e-9, -0.4]])
    found = step_response(state_space(a, [0, 1e-9], [4, 0]), np.linspace(0, 20, 200))
    assert np.allclose(found.values, second_step(found.time, 2, 0.1), atol=1e-11)


def test_very_low_damping_shows_only_the_beginning():
    found = step_response(second(1, 1e-5))
    assert len(found.time) <= 200_001 and "阻尼很小" in found.notes[0]
    assert np.diff(found.time).max() <= 0.1 * (1 + 1e-9) and found.time[-1] > 1000
    slow = step_response(tf([1e-7], [1, 1e-7 - 1], 1))
    assert "取樣週期" in slow.notes[0] and len(slow.time) == 200_001


# --- 線性系統的指標 ---


@pytest.mark.parametrize("size", [1e-3, 2, 1e4])
@pytest.mark.parametrize("damping", [1e-3, 0.05, 0.3, 0.5, 0.7, 0.78])
def test_second_order_formulas(size, damping):
    found = step_metrics(second(size, damping))
    fast = size * math.sqrt(1 - damping**2)
    assert found.peak_time == pytest.approx(math.pi / fast, rel=1e-10)
    over = math.exp(-math.pi * damping / math.sqrt(1 - damping**2))
    assert found.overshoot == pytest.approx(over, rel=1e-9)
    assert found.peak == pytest.approx(1 + over)

    def first(level):
        return scipy.optimize.brentq(
            lambda t: second_step(t, size, damping) - level, 0, math.pi / fast, xtol=1e-15 / size
        )

    assert found.rise_time == pytest.approx(first(0.9) - first(0.1), rel=1e-9)
    # 由各個轉向處的公式找出最後一個超出範圍的，再求解它之後進入範圍的時刻
    k = 0
    while over ** (k + 1) > 0.02:
        k += 1
    level = 1 - (-1) ** k * 0.02
    begin = k * math.pi / fast
    settling = scipy.optimize.brentq(
        lambda t: second_step(t, size, damping) - level, begin, begin + math.pi / fast
    )
    assert found.settling_time == pytest.approx(settling, rel=1e-9)
    assert (found.initial, found.undershoot, found.notes) == (0, 0, ())


def test_no_overshoot():
    found = step_metrics(tf([3], [2, 1]))
    assert found.rise_time == pytest.approx(2 * math.log(9))
    assert found.settling_time == pytest.approx(2 * math.log(50))
    assert found.final == 3 and found.steady_error == -2 and found.overshoot == 0
    assert math.isnan(found.peak) and math.isnan(found.peak_time)
    found = step_metrics(tf([3], [2, 1]), band=0.05, levels=(0.2, 0.5))
    assert found.settling_time == pytest.approx(2 * math.log(20)) and found.band == 0.05
    assert found.rise_time == pytest.approx(2 * math.log(0.8 / 0.5))
    # 重根：1 - (1 + t) exp(-t)
    critical = step_metrics(tf([1], [1, 2, 1])).settling_time
    assert (1 + critical) * math.exp(-critical) == pytest.approx(0.02)


def test_negative_gain_and_wrong_way_start():
    normal, reverse = step_metrics(second(2, 0.3)), step_metrics(tf([-8], [1, 1.2, 4]))
    assert reverse.final == -2 and reverse.peak == pytest.approx(-2 * normal.peak)
    assert reverse.overshoot == pytest.approx(normal.overshoot)
    assert reverse.settling_time == pytest.approx(normal.settling_time)
    # (1 - s) / (s + 1)²：y = 1 - exp(-t) - 2 t exp(-t)，t = 1/2 時最低
    found = step_metrics(tf([-1, 1], [1, 2, 1]))
    assert found.undershoot == pytest.approx(2 * math.exp(-0.5) - 1)
    # 一開始就往反方向跳：(1 - s) / (s + 1)
    assert step_metrics(tf([-1, 1], [1, 1])).undershoot == pytest.approx(1)


def test_direct_term():
    found = step_metrics(tf([2, 1], [1, 1]))  # 1 + exp(-t)
    assert (found.rise_time, found.peak, found.peak_time, found.overshoot) == (0, 2, 0, 1)
    assert found.settling_time == pytest.approx(math.log(50))
    assert step_metrics(tf([0.5, 1], [1, 1])).rise_time == pytest.approx(math.log(5))
    flat = step_metrics(tf([3], [1]))
    assert (flat.final, flat.rise_time, flat.settling_time, flat.overshoot) == (3, 0, 0, 0)


def test_slow_tail_with_a_small_share():
    """很小而很慢的成分會決定安定時間；很快的成分不能漏掉。"""
    share = 0.03
    system = zpk([-(1e-3 / (1 - share + 1e-3 * share))], [-1, -1e-3], 1 - share + 1e-3 * share)
    found = step_metrics(system)  # 1 - 0.97 exp(-t) - 0.03 exp(-t / 1000)
    assert found.settling_time == pytest.approx(1000 * math.log(share / 0.02), rel=1e-6)
    spike = step_metrics(state_space([[-1, 0], [0, -1e5]], [1, 1e5], [1, 0.5], 0))
    t = np.linspace(0, 1e-3, 200_001)
    y = 1 - np.exp(-t) + 0.5 * (1 - np.exp(-1e5 * t))
    assert spike.final == pytest.approx(1.5) and spike.overshoot == 0
    assert np.interp(0.15, y, t) + spike.rise_time == pytest.approx(math.log(1 / 0.15), rel=1e-6)


def test_peak_that_barely_leaves_the_band():
    """第一個轉向處只超出範圍一點點，在兩個計算的時刻之間也不能漏掉。"""
    for more, times in ((1e-6, 1), (-1e-6, 0)):
        part = math.log(0.02 + more) / math.pi
        damping = -part / math.sqrt(1 + part**2)
        found = step_metrics(second(1, damping))
        half = math.pi / math.sqrt(1 - damping**2)
        assert found.overshoot == pytest.approx(0.02 + more, rel=1e-9)
        assert (found.settling_time > half) == bool(times)


def test_transient_much_larger_than_the_final_value():
    found = step_metrics(tf([1, 1e-8], [1, 1]))  # 1e-8 + (1 - 1e-8) exp(-t)
    assert found.settling_time == pytest.approx(math.log((1 - 1e-8) / 2e-10), rel=1e-9)
    assert found.overshoot == pytest.approx(1e8 - 1)


def test_random_systems_match_python_control():
    rng = np.random.default_rng(12)
    np.random.seed(12)
    compared = 0
    for _ in range(60):
        given = control.rss(int(rng.integers(1, 7)), 1, 1, strictly_proper=bool(rng.integers(2)))
        system = state_space(given.A, given.B, given.C, given.D)
        if not system.stable or abs(system.steady_gain[0, 0]) < 1e-6:
            continue
        found = step_metrics(system)
        length = 1.3 * max(found.settling_time, np.nan_to_num(found.peak_time), 1e-3)
        t = np.linspace(0, length, 8001)
        y = np.array(control.step_response(given, t).outputs).ravel() / found.final
        assert np.allclose(step_response(system, t).values / found.final, y, atol=1e-7)
        outside = np.flatnonzero(abs(y - 1) > 0.02)
        settling = t[outside[-1]] if len(outside) else 0
        assert found.settling_time == pytest.approx(settling, abs=1.5 * t[1])
        rise = t[np.argmax(y >= 0.9)] - t[np.argmax(y >= 0.1)]
        assert found.rise_time == pytest.approx(rise, abs=2 * t[1])
        assert found.overshoot == pytest.approx(max(0, y.max() - 1), abs=1e-5 * abs(y).max())
        assert found.undershoot == pytest.approx(max(0, -y.min()), abs=1e-4 * abs(y).max())
        compared += 1
    assert compared > 40


def test_discrete_metrics_use_sampling_times():
    found = step_metrics(tf([0.5], [1, -0.5], 0.1))  # 1 - 0.5^k
    assert found.settling_time == pytest.approx(0.6) and found.rise_time == pytest.approx(0.3)
    dead = step_metrics(tf([1], [1, 0, 0], 0.1))
    assert (dead.rise_time, dead.settling_time) == (0, 0.2)
    rng = np.random.default_rng(5)
    for _ in range(40):
        size, angle = rng.uniform(0.3, 0.98), rng.uniform(0.05, 3)
        root = size * np.exp(1j * angle)
        system = zpk([rng.uniform(-1, 0.9)], [root, root.conjugate()], 1, 0.5)
        found = step_metrics(system)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = control.step_response(
                control.tf(system.numerator, system.denominator, 0.5), 0.5 * np.arange(1500)
            ).outputs.ravel()
        y = y / found.final
        outside = np.flatnonzero(abs(y - 1) > 0.02)
        assert found.settling_time == pytest.approx(0.5 * (outside[-1] + 1))
        assert found.rise_time == pytest.approx(
            0.5 * (np.argmax(y >= 0.9) - np.argmax(y >= 0.1)), abs=1e-9
        )
        assert found.overshoot == pytest.approx(max(0, y.max() - 1), abs=1e-9)
        if found.overshoot:
            assert found.peak_time == pytest.approx(0.5 * np.argmax(y))


# --- 穩態誤差 ---


@pytest.mark.parametrize(
    ("loop", "kind", "constant", "errors"),
    [
        (tf([10], [1, 3, 2]), 0, 5, (1 / 6, math.inf, math.inf)),
        (tf([10], [1, 2, 0]), 1, 5, (0, 0.2, math.inf)),
        (tf([3, 4], [1, 2, 0, 0]), 2, 2, (0, 0, 0.5)),
        (tf([3, 3, 1], [1, 0, 0, 0]), 3, 1, (0, 0, 0)),
        (tf([1, 0], [1, 1]), 0, 0, (1, math.inf, math.inf)),
        (tf([0], [1, 1]), 0, 0, (1, math.inf, math.inf)),
        (tf([-0.5], [1, 1]), 0, -0.5, (2, math.inf, math.inf)),
    ],
)
def test_error_constants(loop, kind, constant, errors):
    found = steady_errors(loop)
    assert found.type == kind and found.constant == pytest.approx(constant)
    assert (found.step, found.ramp, found.parabola) == pytest.approx(errors)
    if constant and kind < 2:  # 沒有積分以外的零點時，和閉迴路的步階響應相同
        closed = step_metrics(feedback(loop))
        assert closed.steady_error == pytest.approx(errors[0], abs=1e-12)


def test_discrete_error_constants_match_the_recursion():
    period = 0.1
    one, two = tf([0.5], [1, -1], period), tf([0.5, -0.4], [1, -2, 1], period)
    assert steady_errors(one).ramp == pytest.approx(0.2)
    for loop, command, error in (
        (one, lambda t: t, steady_errors(one).ramp),
        (two, lambda t: t**2 / 2, steady_errors(two).parabola),
    ):
        x, output = np.zeros(loop.order), 0.0
        for k in range(600):
            output = float((loop.c @ x)[0])
            difference = command(k * period) - output
            x = loop.a @ x + loop.b[:, 0] * difference
        assert difference == pytest.approx(error, rel=1e-6)


# --- 時間序列 ---


def recorded(size=2.0, damping=0.3, noise=0.0, step=0.01, length=15.0, begin=1.0):
    t = np.arange(0, begin + length, step)
    y = 20 + 5 * np.where(t > begin, second_step(np.maximum(t - begin, 0), size, damping), 0)
    y += noise * np.random.default_rng(1).normal(size=len(t))
    u = Variable("命令", np.where(t >= begin - 1e-9, 25.0, 20.0), "mm", t)
    return Variable("位置", y, "mm", t), u


def test_time_series_matches_the_formula():
    output, command = recorded()
    found, exact = measure_step(output, command), step_metrics(second(2, 0.3))
    assert found.initial == 20 and found.final == pytest.approx(25, abs=1e-3)
    assert found.rise_time == pytest.approx(exact.rise_time, abs=2e-3)
    assert found.settling_time == pytest.approx(exact.settling_time, abs=0.02)
    assert found.overshoot == pytest.approx(exact.overshoot, abs=5e-4)
    assert found.peak_time == pytest.approx(exact.peak_time, abs=0.011)
    assert found.peak == pytest.approx(25 + 5 * exact.overshoot, abs=1e-3)
    assert found.steady_error == pytest.approx(0, abs=1e-3) and found.undershoot == 0
    assert found.notes == ()
    given = measure_step(output, at=1, final=25, initial=20)
    assert given.rise_time == pytest.approx(found.rise_time, abs=1e-3)
    assert math.isnan(given.steady_error)


def test_falling_step_and_other_units():
    output, command = recorded()
    down = Variable("位置", 45 - output.values, "mm", output.time)
    order = Variable("命令", (45 - command.values) / 1000 + 0.0005, "m", command.time)
    found, up = measure_step(down, order), measure_step(output, command)
    assert found.overshoot == pytest.approx(up.overshoot)
    assert found.settling_time == pytest.approx(up.settling_time)
    assert found.steady_error == pytest.approx(0.5, abs=1e-3)
    volts = measure_step(output, Variable("電壓", command.values, "V", command.time))
    assert math.isnan(volts.steady_error) and "沒有計算穩態誤差" in volts.notes[0]
    assert volts.settling_time == up.settling_time


def test_temperature_and_missing_values():
    t = np.arange(0, 100.0)
    y = 25 + 40 * (1 - np.exp(-np.maximum(t - 10, 0) / 8))
    y[[20, 50]] = np.nan
    found = measure_step(Variable("溫度", y, "degC", t, Temperature.ABSOLUTE), at=10)
    assert found.settling_time == pytest.approx(8 * math.log(50), abs=0.3)
    assert found.rise_time == pytest.approx(8 * math.log(9), abs=0.3)
    assert "2 筆缺值" in found.notes[0]


def test_noise():
    output, command = recorded(damping=0.5, noise=0.01)
    found, exact = measure_step(output, command), step_metrics(second(2, 0.5))
    assert found.settling_time == pytest.approx(exact.settling_time, abs=0.1)
    assert found.overshoot == pytest.approx(exact.overshoot, abs=0.01)
    slow, order = recorded(damping=0.99, noise=0.01)
    assert any("可能只是雜訊" in note for note in measure_step(slow, order).notes)
    with pytest.raises(TimeResponseError, match="起伏"):
        measure_step(*recorded(noise=0.1))
    # 指定最終值時照常計算；雜訊使輸出離開範圍，安定時間因此變長
    noisy = measure_step(*recorded(noise=0.1), final=25)
    assert noisy.settling_time > 14


def test_several_steps_are_analyzed_one_at_a_time():
    t = np.arange(0, 30, 0.01)
    y = 1 - np.exp(-np.maximum(t - 1, 0)) + 2 * (1 - np.exp(-2 * np.maximum(t - 15, 0)))
    output = Variable("y", y, None, t)
    command = Variable("u", 1.0 * (t >= 1) + 2.0 * (t >= 15), None, t)
    with pytest.raises(TimeResponseError, match=r"改變了 2 次（1、15 秒）"):
        measure_step(output, command)
    first, later = measure_step(output, command, at=1), measure_step(output, command, at=15)
    assert first.final == pytest.approx(1, abs=1e-4) and first.steady_error < 1e-4
    assert first.settling_time == pytest.approx(math.log(50), abs=0.01)
    assert later.initial == pytest.approx(1, abs=1e-4) and later.final == pytest.approx(3)
    assert later.settling_time == pytest.approx(math.log(50) / 2, abs=0.01)
    with pytest.raises(TimeResponseError, match="沒有改變，它在 1、15 秒改變"):
        measure_step(output, command, at=5)
    with pytest.raises(TimeResponseError, match="晚於命令下一次改變"):
        measure_step(output, command, at=1, stop=20)


def test_output_that_jumps_with_the_next_command():
    t = np.arange(0, 20, 0.01)
    u = 1.0 * (t >= 1) + 2.0 * (t >= 1.2) - 1.0 * (t >= 10)
    y = np.where(t < 1.1, 0.0, np.where(t < 1.15, 0.5, u))
    found = measure_step(Variable("y", y, None, t), Variable("u", u, None, t), at=1.2)
    # 只平均兩次改變之間的輸出：10 筆是 0，5 筆是 0.5，5 筆是 1
    assert found.initial == pytest.approx((10 * 0 + 5 * 0.5 + 5 * 1) / 20)
    assert (found.final, found.steady_error, found.overshoot) == (3, 0, 0)


def test_small_changes_at_the_end_are_tolerated():
    t = np.linspace(0, 100, 1001)
    drift = measure_step(Variable("y", 1 - np.exp(-t) + 1e-4 * t / 10, None, t), at=0, initial=0)
    assert drift.final == pytest.approx(1.00095, abs=1e-5) and "稍微改變" in drift.notes[0]
    t = np.linspace(0, 10, 101)
    for seed in range(100):
        noise = np.random.default_rng(seed).normal(0, 0.004, len(t))
        measure_step(Variable("y", 1 - np.exp(-3 * t) + noise, None, t), at=0, initial=0)


def test_no_steady_value_is_explained():
    t = np.linspace(0, 20, 2001)
    for y, message in (
        (t, "沒有變慢"),
        (np.exp(t / 4), "沒有變慢"),
        (np.sin(3 * t), "起伏"),
        (1 - np.exp(-t / 8), "估計還會再改變約"),
        (1 - np.exp(-t / 5), "估計還會再改變約"),
    ):
        with pytest.raises(TimeResponseError, match=message) as caught:
            measure_step(Variable("y", y, None, t), at=0)
        assert "延長紀錄" in caught.value.fix
    # 只剩一點變化時可以計算，但會提醒
    near = measure_step(Variable("y", 1 - np.exp(-t / 4), None, t), at=0, initial=0)
    assert "稍微改變" in near.notes[0] and near.final == pytest.approx(1, abs=0.01)
    long = np.linspace(0, 60, 2001)
    assert not measure_step(Variable("y", 1 - np.exp(-long / 4), None, long), at=0, initial=0).notes


def test_given_final_value_that_is_not_reached():
    t = np.linspace(0, 1, 101)
    found = measure_step(Variable("y", 0.5 * t, None, t), at=0, initial=0, final=1)
    assert math.isinf(found.rise_time) and math.isinf(found.settling_time)
    assert len(found.notes) == 2


def test_sparse_data():
    t = np.arange(0, 20.0)
    found = measure_step(Variable("y", np.where(t < 5.5, 0, 2.0), None, t), at=5)
    assert found.initial == 0 and found.rise_time == pytest.approx(0.8)
    assert found.settling_time == pytest.approx(0.98)
    assert any("取樣間隔" in note for note in found.notes)
    assert any("筆資料平均" in note for note in found.notes)
    # 步階的時刻在兩筆資料之間：這一刻的輸出是起始值
    late = measure_step(Variable("y", np.where(t < 5.5, 0, 2.0), None, t), at=5.5)
    assert late.rise_time == pytest.approx(0.4)


def test_simulation_of_a_model_matches_the_linear_system():
    """由模組組成的閉迴路，模擬的結果和線性系統的指標相同。"""
    model = Model(load_library())
    step = {"step_time": 0.5, "initial_value": 0, "final_value": 3}
    command = model.add("labcontrol.sources.step", "命令", step)
    error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    motor = model.add(
        "labcontrol.continuous.transfer_function",
        "馬達",
        {"numerator": [8], "denominator": [1, 2, 0]},
    )
    scopes = [
        model.add("labcontrol.output.to_workspace", name, {"variable": name}) for name in "ru"
    ]
    model.connect((command, "y"), (error, "u1"))
    model.connect((error, "y"), (motor, "u"))
    model.connect((motor, "y"), (error, "u2"))
    model.connect((motor, "y"), (scopes[1], "u"))
    model.connect((command, "y"), (scopes[0], "u"))
    with Simulation(compile_model(model), "0.005") as simulation:
        simulation.run(12)
    space = Workspace(result_variables(simulation.result))
    found = measure_step(space["u"], space["r"])
    exact = step_metrics(feedback(tf([8], [1, 2, 0])))
    assert found.rise_time == pytest.approx(exact.rise_time, abs=1e-3)
    assert found.settling_time == pytest.approx(exact.settling_time, abs=5e-3)
    assert found.overshoot == pytest.approx(exact.overshoot, abs=1e-4)
    assert found.peak_time == pytest.approx(exact.peak_time, abs=5e-3)
    assert found.steady_error == pytest.approx(0, abs=1e-3) and not found.notes


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: step_metrics(tf([1], [1, 0])), "臨界（極點 0）"),
        (lambda: step_metrics(tf([1], [1, -1, 4])), "不穩定（極點 0.5 ± 1.93649j）"),
        (lambda: step_metrics(tf([1, -1], [1, 0, -1])), "內部的狀態不會停止"),
        (lambda: step_metrics(tf([1, 0], [1, 1])), "穩態的倍率是 0"),
        (lambda: step_metrics(tf([0], [1, 1])), "穩態的倍率是 0"),
        (lambda: step_metrics(second(1, 1e-7)), "超過上限"),
        (lambda: step_metrics(tf([1e-7], [1, 1e-7 - 1], 1)), "超過上限"),
        (lambda: step_metrics(state_space(-1, [[1, 1]], 1)), "2 個輸入"),
        (lambda: step_metrics(3), "不是線性系統"),
        (lambda: step_metrics(tf([1], [1, 1]), band=0), "安定的範圍"),
        (lambda: step_metrics(tf([1], [1, 1]), band=True), "安定的範圍"),
        (lambda: step_metrics(tf([1], [1, 1]), levels=(0.9, 0.1)), "由小到大"),
        (lambda: step_metrics(tf([1], [1, 1]), levels=(0.1, 1)), "上升的比例"),
        (lambda: step_metrics(tf([1], [1, 1]), levels=0.1), "上升的比例"),
        (lambda: step_response(tf([1], [1, 1]), [-1, 1]), "負值"),
        (lambda: step_response(tf([1], [1, 1]), [1, 1]), "沒有遞增"),
        (lambda: step_response(tf([1], [1, 1]), "x"), "不是一列數字"),
        (lambda: step_response(tf([1], [1, 1]), []), "不是一列數字"),
        (lambda: step_response(tf([1], [1, 1]), 0), "是 0"),
        (lambda: step_response(tf([1], [1, 0.5], 0.1), [0.1, 0.25]), "0.25 秒不是取樣週期"),
        (lambda: step_response(tf([1], [1, 0.5], 1e-9), 1), "超過上限"),
        (lambda: step_response(tf([1], [1, -1]), 1000), "縮短時間|超出"),
        (lambda: impulse_response(state_space(-1, [[1, 1]], 1)), "2 個輸入"),
        (lambda: steady_errors(tf([1], [1, -3])), "閉迴路是不穩定"),
        (lambda: steady_errors(series(1, tf([1, 0], [1, 1, 0]))), "閉迴路是臨界"),
    ],
)
def test_wrong_systems_are_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


T = np.linspace(0, 10, 101)
Y = Variable("y", np.minimum(T, 1), None, T)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: measure_step(Y), "由哪個時刻開始"),
        (lambda: measure_step(Y, at=math.nan), "步階的時刻"),
        (lambda: measure_step(Y, at=0, final="1"), "最終值"),
        (lambda: measure_step(Y, at=11), "只有 0 筆資料"),
        (lambda: measure_step(Y, at=-1), "不知道起始值"),
        (lambda: measure_step(Y, at=5), "沒有變化量"),
        (lambda: measure_step(Y, at=0, band=2), "安定的範圍"),
        (lambda: measure_step(Variable("y", 1.0), at=0), "「y」不是時間序列"),
        (lambda: measure_step([1, 2], at=0), "不是時間序列"),
        (lambda: measure_step(Variable("y", T > 1, None, T), at=0), "不是一個實數"),
        (lambda: measure_step(Variable("y", [], None, []), at=0), "沒有資料"),
        (lambda: measure_step(Variable("y", T * np.nan, None, T), at=0), "都是缺值"),
        (lambda: measure_step(Variable("y", np.where(T > 3, np.inf, 0), None, T), at=0), "無限大"),
        (lambda: measure_step(Y, Variable("u", T * 0, None, T)), "沒有改變"),
        (lambda: measure_step(Y, Variable("u", T, None, T)), "改變了 100 次"),
        (lambda: measure_step(Y, Variable("u", np.where(T > 3, np.nan, 0), None, T)), "有缺值"),
    ],
)
def test_wrong_series_are_explained(make, message):
    with pytest.raises(TimeResponseError, match=message) as caught:
        make()
    assert caught.value.fix


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 時域分析\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output


def test_span_uses_the_time_of_the_record():
    time = np.arange(0, 2000) / 100
    output = Variable("y", 1 - np.exp(-3 * np.maximum(time - 4, 0)), None, time)
    assert measure_step(output, at=4.0, stop=15.0).span == (4.0, 15.0)
    assert measure_step(output, at=3.995).span == (3.995, time[-1])  # 沒有剛好在步階時刻的資料
    assert step_metrics(tf([1], [1, 1])).span == (0.0, math.inf)


@pytest.mark.parametrize(
    "poles",
    [
        [-4, -4 + 8j, -4 - 8j, -1.2 + 2.4j, -1.2 - 2.4j],
        [-1, -1.5, -2, -2.5],
    ],
)
def test_clustered_poles_near_one_match_the_difference_equation(poles):
    """極點都接近 1 的轉移函數，A 的高次方有很大的捨入誤差，不能用來推進。"""
    z = np.exp(0.01 * np.array(poles, complex))
    bottom = np.poly(z).real
    system = tf([bottom.sum()], bottom, 0.01)
    found = step_response(system, 20.0)
    y = np.zeros(2001)
    for k in range(len(z), 2001):
        y[k] = bottom.sum() - bottom[1:] @ y[k - 1 :: -1][: len(z)]
    assert np.allclose(found.values, y, atol=1e-7)
    assert found.values[-1] == pytest.approx(1, abs=1e-6)
    outside = np.flatnonzero(np.abs(y - 1) > 0.02)
    metrics = step_metrics(system)
    assert metrics.final == pytest.approx(1, abs=1e-6)
    assert metrics.settling_time == pytest.approx(0.01 * (outside[-1] + 1))
    assert np.allclose(np.cumsum(impulse_response(system, 20.0).values)[:-1], y[:-1], atol=1e-7)
