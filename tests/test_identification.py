"""系統識別：由已知的系統加上固定亂數的雜訊產生資料，估計值須在標示的不確定度內。

資料以 ``scipy.signal`` 產生，不使用被測程式的模擬。估計值與標準差另外和 SciPy 的通用最小平方比對。
"""

import math
import tracemalloc
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import scipy.signal
import scipy.stats

from labcontrol.analysis.identification import (
    IdentificationError,
    _deviation,
    _spread,
    identify_state_space,
    identify_transfer_function,
    validate,
)
from labcontrol.analysis.systems import state_space, transfer_function
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError

STEP = 0.05
# 4 / (s² + 1.2 s + 4)，零階保持
TOP, BOTTOM = (v.ravel() for v in scipy.signal.cont2discrete(([4.0], [1.0, 1.2, 4.0]), STEP)[:2])


def series(name, values, step=STEP, unit=None):
    values = np.asarray(values, float)
    return Variable(name, values, unit, np.arange(len(values)) * step)


def square(random, count, hold=8):
    return np.repeat(random.choice([-1.0, 1.0], count // hold + 1), hold)[:count]


def record(seed, count=1000, noise=0.05, offset=3.0, lag=0, top=TOP, bottom=BOTTOM, start=0.0):
    """已知系統的輸出與輸入；``start`` 是一開始的輸出離開平衡多少。"""
    random = np.random.default_rng(seed)
    u = square(random, count)
    late = np.concatenate([np.zeros(lag), u[: count - lag]])
    initial = start * scipy.signal.lfilter_zi(top, bottom) if start else np.zeros(len(bottom) - 1)
    y = scipy.signal.lfilter(top, bottom, late, zi=initial)[0]
    return series("y", y + offset + random.normal(0, noise, count)), series("u", u)


def inside(scores):
    """標準化的誤差的平方和是否在卡方分布的 99.99% 範圍內。"""
    scores = np.asarray(scores)
    low, high = scipy.stats.chi2.interval(0.9999, len(scores))
    return low < np.square(scores).sum() < high


# --- 不確定度 ---


@cache
def many():
    return [identify_transfer_function(*record(seed, start=0.5), 2) for seed in range(100)]


def test_transfer_function_errors_match_the_stated_deviations():
    found = many()
    top = np.array([(r.system.numerator - TOP[1:]) / r.numerator_deviation for r in found])
    bottom = np.array(
        [((r.system.denominator - BOTTOM) / np.where(r.denominator_deviation, r.denominator_deviation, 1))[1:]
         for r in found]
    )  # fmt: skip
    for column in (*top.T, *bottom.T):
        assert inside(column)
        assert abs(column.mean()) < 0.4  # 100 次平均的標準差是 0.1
    assert inside([(r.steady_gain[0, 0] - 1) / r.steady_gain_deviation[0, 0] for r in found])
    assert np.mean([r.residual_std[0] for r in found]) == pytest.approx(0.05, rel=0.01)


def test_pole_errors_match_the_stated_deviations():
    true = -0.6 + 1j * math.sqrt(4 - 0.36)
    found = [r.poles[1] for r in many()]
    assert inside([(p.equivalent.real - true.real) / p.equivalent_real_deviation for p in found])
    assert inside([(p.equivalent.imag - true.imag) / p.equivalent_imag_deviation for p in found])
    z = np.exp(true * STEP)
    assert inside([(p.pole.real - z.real) / p.real_deviation for p in found])
    assert inside([(p.pole.imag - z.imag) / p.imag_deviation for p in found])


def test_frequency_response_errors_match_the_stated_deviations():
    w = np.array([0.5, 2.0, 6.0])
    points = np.exp(1j * w * STEP)
    true = np.polyval(TOP, points) / np.polyval(BOTTOM, points)
    scores = []
    for r in many():
        value, deviation = r.frequency_response(w)
        assert value.shape == deviation.shape == (3, 1, 1)
        scores.append(np.abs(value.ravel() - true) / deviation.ravel())
    mean = np.square(scores).mean(axis=0)  # 複數誤差的平方和，平均是 1
    assert np.all((mean > 0.6) & (mean < 1.6))


def test_ordinary_data_give_no_warnings():
    # 每項檢定誤判的機率約千分之一
    assert sum(bool(r.notes) for r in many()) <= 3


@pytest.mark.parametrize(("poles", "zeros"), [(1, 0), (2, 1), (2, 0), (2, 2), (3, 1)])
def test_agrees_with_a_general_least_squares_solver(poles, zeros):
    """直接以 lfilter 計算殘差，由 SciPy 以數值微分求解；估計值與標準差都應相同。"""
    bottom = np.real(np.poly([0.8, 0.6 + 0.3j, 0.6 - 0.3j][-poles:] if poles > 1 else [0.8]))
    top = np.array([0.5, 0.3, 0.2])[: zeros + 1]
    padded = np.concatenate([np.zeros(poles - zeros), top])
    y, u = record(7, 500, 0.1, top=padded, bottom=bottom)
    mine = identify_transfer_function(y, u, poles, zeros)

    def rest(p):
        f = np.concatenate([[1.0], p[:poles]])
        b = np.concatenate([np.zeros(poles - zeros), p[poles : poles + zeros + 1]])
        state = p[poles + zeros + 1 : -1]
        return y.values - p[-1] - scipy.signal.lfilter(b, f, u.values, zi=state)[0]

    first = np.concatenate([bottom[1:], top, np.zeros(poles), [3.0]])
    other = scipy.optimize.least_squares(
        rest, first, jac="3-point", x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14
    )
    freedom = 500 - len(first)
    spread = np.sqrt(np.diag(np.linalg.inv(other.jac.T @ other.jac)) * 2 * other.cost / freedom)
    assert mine.residual_std[0] == pytest.approx(math.sqrt(2 * other.cost / freedom), rel=1e-8)
    size = zeros + 1
    assert mine.system.denominator[1:] == pytest.approx(other.x[:poles], abs=1e-3 * spread.min())
    assert mine.system.numerator == pytest.approx(
        other.x[poles : poles + size], abs=1e-3 * spread.min()
    )
    assert mine.denominator_deviation[0] == 0
    assert mine.denominator_deviation[1:] == pytest.approx(spread[:poles], rel=1e-4)
    assert mine.numerator_deviation == pytest.approx(spread[poles : poles + size], rel=1e-4)
    assert mine.offset[0] == pytest.approx(other.x[-1], abs=1e-3 * spread[-1])


def test_random_systems_reach_a_result_as_good_as_the_true_system():
    """估計的誤差平方和不應大於真實系統的；較大表示停在不是最好的結果。"""
    random = np.random.default_rng(5)
    for _ in range(40):
        rate = 10 ** random.uniform(-2, -0.5)  # 最快的變化，每次取樣幾 rad
        slow = np.exp(-rate * random.uniform(0.1, 1))
        zeta = random.uniform(0.1, 0.9)
        pair = np.exp(rate * random.uniform(0.3, 1) * (-zeta + 1j * math.sqrt(1 - zeta**2)))
        bottom = np.real(np.poly([slow, pair, pair.conjugate()]))
        top = np.concatenate([[0], random.normal(size=3)])
        u = np.repeat(random.normal(size=1000), max(1, int(1 / rate)))[:1000]
        y = scipy.signal.lfilter(top, bottom, u)
        noise = random.normal(0, 0.02 * y.std(), 1000)
        found = identify_transfer_function(series("y", y + noise), series("u", u), 3)
        assert np.sum(found.residual[0].values ** 2) <= np.sum(noise**2)


def test_a_fast_false_pole_does_not_hide_a_real_one():
    """四個相近的模態而且資料很短：由子空間法的起點會以很快的極點擬合雜訊，誤差大 1.6 倍。"""
    random = np.random.default_rng(18)
    bottom = np.real(np.poly(np.exp(0.02 * np.array([-0.3, -1, -0.3 + 1j, -0.3 - 1j]))))
    top = np.concatenate([[0], random.normal(size=4)]) * bottom.sum()
    u = np.repeat(random.normal(size=20), 20)
    y = scipy.signal.lfilter(top, bottom, u)
    noise = random.normal(0, 0.003 * y.std(), 400)
    found = identify_state_space(series("y", y + noise), series("u", u), 4)
    assert np.sum(found.residual[0].values ** 2) <= np.sum(noise**2)


def test_directions_without_information_are_unknown():
    """兩欄成比例時只能決定兩個參數的組合。"""
    x, z = np.array([1.0, 2, 2, 0]), np.array([0, 0, 0, 0.5])
    half, lost = _spread(np.column_stack([x, 2 * x, z]))
    wanted = np.array([[1.0, 0, 0], [0, 1, 0], [1, 2, 0], [0, 0, 1]])
    deviation = _deviation(wanted, half, lost)[0]
    assert np.isinf(deviation[:2]).all()
    assert deviation[2:] == pytest.approx([1 / 3, 2])


# --- 狀態空間 ---

A = np.array([[0.9, 0.2, 0], [-0.2, 0.9, 0.1], [0, 0, 0.6]])
B = np.array([[1, 0], [0, 1], [1, 0.5]])
C = np.array([[1.0, 0, 1], [0, 2000, 0]])  # 兩個輸出的單位相差很多


@cache
def coupled(seed, count=1000, direct=0.0):
    random = np.random.default_rng(seed)
    u = np.array([square(random, count, 3), 5 * square(random, count, 5)])
    d = direct * np.array([[1.0, 0], [0, 100]])
    y = scipy.signal.dlsim((A, B, C, d, 1), u.T)[1]
    y = y + random.normal(size=y.shape) * [0.5, 900] + [10, -5000]
    outputs = [series("a", y[:, 0], 1), series("b", y[:, 1], 1)]
    return outputs, [series("u", u[0], 1), series("v", u[1], 1)]


def test_state_space_errors_match_the_stated_deviations():
    gain = C @ np.linalg.solve(np.eye(3) - A, B)
    true = np.linalg.eigvals(A)
    gains, poles, noise = [], [], []
    for seed in range(25):
        found = identify_state_space(*coupled(seed), 3)
        gains.append((found.steady_gain - gain) / found.steady_gain_deviation)
        for p in found.poles:
            nearest = true[np.abs(true - p.pole).argmin()]
            poles.append((p.pole.real - nearest.real) / p.real_deviation)
        noise.append(found.residual_std)
        assert found.numerator_deviation is None and found.denominator_deviation is None
        # 各輸出的比重和最後的殘差一致；17 個未知數平均分給兩個輸出
        squares = [np.sum(v.values**2) for v in found.residual]
        freedom = 1000 - (3 * 2 + 3 * 2 + 9 + 3 + 2 - 9) / 2
        assert np.square(found.residual_std) * freedom == pytest.approx(squares, rel=1e-5)
    gains = np.array(gains)
    for row, column in np.ndindex(2, 2):
        assert inside(gains[:, row, column])
    # 共軛的兩個極點誤差相同，只計算一次
    assert inside(np.array(poles).reshape(25, 3)[:, 0])
    assert inside(np.array(poles).reshape(25, 3)[:, 1])
    assert np.mean(noise, axis=0) == pytest.approx([0.5, 900], rel=0.02)
    assert found.offset == pytest.approx((10, -5000), abs=300)


def test_state_space_and_transfer_function_agree():
    y, u = record(3)
    one = identify_transfer_function(y, u, 2)
    other = identify_state_space(y, u, 2)
    assert other.residual_std == pytest.approx(one.residual_std, rel=1e-9)
    assert other.criterion == pytest.approx(one.criterion, abs=1e-6)
    assert other.steady_gain_deviation == pytest.approx(one.steady_gain_deviation, rel=1e-4)
    for p, q in zip(one.poles, other.poles, strict=True):
        assert p.pole == pytest.approx(q.pole, abs=1e-7)
        assert p.real_deviation == pytest.approx(q.real_deviation, rel=1e-4)
        assert p.equivalent_imag_deviation == pytest.approx(q.equivalent_imag_deviation, rel=1e-4)


def test_direct_influence_is_found_only_when_asked():
    outputs, inputs = coupled(1, direct=5.0)
    found = identify_state_space(outputs, inputs, 3, feedthrough=True)
    assert found.system.d[0, 0] == pytest.approx(5, abs=0.2)
    assert found.notes == ()
    without = identify_state_space(outputs, inputs, 3)
    assert not without.system.d.any()
    assert without.residual_std[0] > 1.5 * found.residual_std[0]


# --- 使用資料的方式 ---


def test_noise_free_data_recover_the_system():
    y, u = record(1, noise=0.0, start=2.0)
    found = identify_transfer_function(y, u, 2)
    assert found.system.numerator == pytest.approx(TOP[1:], abs=1e-10)
    assert found.system.denominator == pytest.approx(BOTTOM, abs=1e-10)
    assert found.offset[0] == pytest.approx(3, abs=1e-9)
    assert "捨入誤差" in found.notes[0]
    whole = found.continuous()
    top, bottom = whole.as_transfer_function()
    assert whole.continuous
    assert bottom == pytest.approx([1, 1.2, 4], abs=1e-8)
    assert top == pytest.approx([0, 4], abs=1e-8) or top == pytest.approx([4], abs=1e-8)


def test_delay_is_removed_and_listed():
    y, u = record(2, lag=3)
    found = identify_transfer_function(y, u, 2, delay=3 * STEP)
    assert found.delay == pytest.approx(0.15)
    assert found.notes == ()
    assert found.steady_gain[0, 0] == pytest.approx(1, abs=5 * found.steady_gain_deviation[0, 0])
    assert found.delayed_system.order == 5
    w = np.array([1.0])
    late = found.delayed_system.evaluate(np.exp(1j * w * STEP))
    assert late == pytest.approx(found.frequency_response(w)[0] * np.exp(-0.15j), abs=1e-9)
    assert len(found.simulated[0].values) == 997
    assert found.simulated[0].time[0] == pytest.approx(0.15)
    assert found.simulated[0].values + found.residual[0].values == pytest.approx(y.values[3:])
    for wrong in (2, 4):
        assert identify_transfer_function(y, u, 2, delay=wrong * STEP).criterion > found.criterion
    assert identify_transfer_function(*record(2), 2).delayed_system.order == 2
    other = validate(found, *record(22, lag=3))  # 檢查時使用識別時的延遲
    assert other.notes == ()
    assert other.residual_std[0] == pytest.approx(0.05, rel=0.1)


def test_criterion_selects_the_true_order():
    y, u = record(4)
    trials = [identify_transfer_function(y, u, n) for n in (1, 2, 3)]
    assert min(trials, key=lambda r: r.criterion) is trials[1]
    n = 1000
    power = np.mean(trials[1].residual[0].values ** 2)
    assert trials[1].criterion == pytest.approx(n * math.log(power) + 7 * math.log(n))


def test_offset_can_be_left_out():
    y, u = record(5, offset=0.0)
    found = identify_transfer_function(y, u, 2, offset=False)
    assert found.offset == (0.0,)
    assert found.steady_gain[0, 0] == pytest.approx(1, abs=5 * found.steady_gain_deviation[0, 0])
    y, u = record(5, offset=3.0)
    assert identify_transfer_function(y, u, 2, offset=False).residual_std[0] > 0.1
    # 沒有估計偏移的模型，檢查時也不能補上
    assert validate(found, y, u).residual_std[0] > 1


def test_fast_sampling_keeps_the_same_poles():
    step = 0.001
    top, bottom, _ = scipy.signal.cont2discrete(([4.0], [1.0, 1.2, 4.0]), step)
    random = np.random.default_rng(6)
    u = square(random, 20000, 1000)
    y = scipy.signal.lfilter(top.ravel(), bottom, u) + random.normal(0, 0.05, 20000)
    found = identify_transfer_function(series("y", y, step), series("u", u, step), 2)
    p = found.poles[1]
    assert abs(p.equivalent.real + 0.6) < 4 * p.equivalent_real_deviation < 0.01


def test_long_records_use_a_reasonable_amount_of_memory():
    y, u = record(6, 40_000)
    tracemalloc.start()
    try:
        found = identify_transfer_function(y, u, 1)
        assert tracemalloc.get_traced_memory()[1] < 110e6  # 實際約 74 MB
    finally:
        tracemalloc.stop()
    assert found.residual_std[0] > 0.05


# --- 激發不足與不適合的模型 ---


def steady_sine(noise):
    random = np.random.default_rng(8)
    u = np.sin(0.1 * np.arange(3000))
    y = scipy.signal.lfilter(TOP, BOTTOM, u) + random.normal(0, noise, 3000)
    return series("y", y[1000:]), series("u", u[1000:])  # 一開始的變化已經消失


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_a_single_frequency_is_not_enough(noise):
    y, u = steady_sine(noise)
    with pytest.raises(IdentificationError, match="激發不足.*只有 2 種.*需要 4 種"):
        identify_transfer_function(y, u, 2)


def test_a_fixed_part_of_the_input_does_not_count_when_the_offset_is_unknown():
    """弦波加上固定值時，固定的部分和輸出的偏移無法分辨；沒有偏移時才多一種資訊。"""
    y, u = steady_sine(0.0)
    raised = series("u", u.values + 5)
    with pytest.raises(IdentificationError, match="只有 2 種.*需要 3 種"):
        identify_transfer_function(y, raised, 2, 0)
    moved = series("y", y.values + 5 * TOP.sum() / BOTTOM.sum())
    found = identify_transfer_function(moved, raised, 1, 1, offset=False)
    assert found.steady_gain[0, 0] == pytest.approx(1, abs=1e-6)


def test_a_noisy_single_frequency_input_is_reported():
    """輸入的雜訊使每種變化都存在，但不足以決定系統；沒有提醒時會誤用錯誤的極點。"""
    y, u = steady_sine(0.05)
    random = np.random.default_rng(1)
    found = identify_transfer_function(
        y, series("u", u.values + random.normal(0, 1e-3, len(u.values))), 2
    )
    assert any("明顯的變化只有 2 種，這個階數需要 4 種" in n for n in found.notes)


@pytest.mark.parametrize("step", [0.05, 0.002])
def test_slow_sweeps_and_a_single_step_are_enough(step):
    top, bottom, _ = scipy.signal.cont2discrete(([4.0], [1.0, 1.2, 4.0]), step)
    random = np.random.default_rng(2)
    time = np.arange(round(60 / step)) * step
    for u in (scipy.signal.chirp(time, 0.05, 60, 1.0), (time > 5) * 1.0):
        y = scipy.signal.lfilter(top.ravel(), bottom, u) + random.normal(0, 0.02, len(time))
        found = identify_transfer_function(series("y", y, step), series("u", u, step), 2)
        assert found.notes == ()
        p = found.poles[1]
        assert abs(p.equivalent.real + 0.6) < 4 * p.equivalent_real_deviation < 0.1


def test_constant_and_proportional_inputs_are_refused():
    y, u = record(1)
    with pytest.raises(IdentificationError, match="「k」沒有變化，激發不足"):
        identify_transfer_function(y, series("k", np.full(1000, 2.0)), 2)
    with pytest.raises(IdentificationError, match="激發不足.*只有 4 種.*需要 6 種"):
        identify_state_space(y, [u, series("w", 2 * u.values)], 2)
    with pytest.raises(IdentificationError, match="「y」沒有變化"):
        identify_transfer_function(series("y", np.ones(1000)), u, 2)


def test_too_low_an_order_is_reported():
    found = identify_transfer_function(*record(1), 1)
    assert any("前後的殘差互相關聯" in n for n in found.notes)
    assert any("還有「u」的作用" in n for n in found.notes)


def test_lasting_noise_is_reported_without_blaming_the_input():
    random = np.random.default_rng(9)
    y, u = record(9, noise=0.0)
    noise = scipy.signal.lfilter([1], [1, -0.9], random.normal(0, 0.05, 1000))
    found = identify_transfer_function(series("y", y.values + noise), u, 2)
    assert len(found.notes) == 1 and "雜訊本身會持續" in found.notes[0]


def test_slow_noise_and_slow_inputs_do_not_look_like_a_missing_influence():
    """兩者都變化緩慢時，彼此無關也會有較大的相關係數，須以 Bartlett 的公式放寬。"""
    count = 0
    for seed in range(12):
        random = np.random.default_rng(seed)
        u = square(random, 1000, 40)
        noise = scipy.signal.lfilter([1], [1, -0.97], random.normal(0, 0.05, 1000))
        y = scipy.signal.lfilter(TOP, BOTTOM, u) + noise
        plant = transfer_function(TOP, BOTTOM, STEP)
        notes = validate(plant, series("y", y), series("u", u)).notes
        assert any("前後的殘差互相關聯" in n for n in notes)
        count += any("的作用" in n for n in notes)
    assert count <= 1


def test_an_unnecessary_pole_is_reported():
    found = identify_transfer_function(*record(4), 3)
    assert any("的不確定度很大：階數可能太高" in n for n in found.notes)


def test_integrating_plant_is_reported():
    top, bottom, _ = scipy.signal.cont2discrete(([2.0], [1.0, 1.0, 0.0]), STEP)
    found = identify_transfer_function(*record(3, top=top.ravel(), bottom=bottom), 2)
    assert abs(found.poles[1].pole - 1) < 4 * found.poles[1].real_deviation < 1e-4
    assert found.poles[0].equivalent.real == pytest.approx(-1, abs=0.05)
    assert any("可能有積分作用" in n for n in found.notes)
    assert not any("不穩定" in n for n in found.notes)


def test_growing_plant_is_reported():
    y, u = record(3, count=200, top=np.array([0, 0.1]), bottom=np.array([1, -1.03]))
    found = identify_transfer_function(y, u, 1)
    assert found.system.denominator[1] == pytest.approx(-1.03, abs=1e-3)
    assert any("不穩定" in n for n in found.notes)


# --- 以另一組資料檢查 ---


def test_a_correct_model_passes_and_a_changed_plant_does_not():
    found = identify_transfer_function(*record(1), 2)
    y, u = record(20, offset=-2.0, start=3.0)  # 偏移與一開始的狀態不同
    good = validate(found, y, u)
    assert good.notes == ()
    assert good.residual_std[0] == pytest.approx(0.05, rel=0.1)
    error = good.residual[0].values
    moved = y.values - y.values.mean()
    assert good.fit[0] == pytest.approx(100 * (1 - np.linalg.norm(error) / np.linalg.norm(moved)))
    changed = validate(found, series("y", 1.2 * y.values), u)
    assert any("的誤差是識別時的" in n for n in changed.notes)
    assert changed.fit[0] < good.fit[0]


def test_formula_models_can_be_checked():
    y, u = record(21, lag=2)
    for plant in (transfer_function([4], [1, 1.2, 4]), transfer_function(TOP, BOTTOM, STEP)):
        found = validate(plant, y, u, delay=2 * STEP)
        assert found.residual_std[0] == pytest.approx(0.05, rel=0.1)
        assert found.notes == ()
        assert validate(plant, y, u).residual_std[0] > 0.08


def test_units_are_converted_when_checking():
    y, u = record(1)
    turned, driven = (Variable(v.name, v.values, w, v.time) for v, w in ((y, "rad"), (u, "V")))
    found = identify_transfer_function(turned, driven, 2)
    assert (found.simulated[0].unit, found.residual[0].unit) == ("rad", "rad")
    same = validate(found, turned.to("deg"), driven.to("mV"))
    assert same.residual_std[0] == pytest.approx(found.residual_std[0], rel=0.01)
    with pytest.raises(LabControlError, match="沒有指定單位"):
        validate(found, y, driven)


# --- 錯誤的輸入 ---


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda y, u: identify_transfer_function(y, u, 0), "極點的個數 0 不合規定"),
        (lambda y, u: identify_transfer_function(y, u, 11), "使用 1 到 10"),
        (lambda y, u: identify_transfer_function(y, u, True), "極點的個數 True"),
        (lambda y, u: identify_transfer_function(y, u, 2, 3), "零點的個數 3"),
        (lambda y, u: identify_transfer_function(y, u, 2, delay=0.07), "不是取樣間隔 0.05"),
        (lambda y, u: identify_transfer_function(y, u, 2, delay=-0.05), "延遲 -0.05"),
        (lambda y, u: identify_transfer_function(y, u, 2, delay=100), "延遲比資料的長度還長"),
        (lambda y, u: identify_state_space([], u, 2), "輸出不是變數"),
        (lambda y, u: identify_state_space(y, [u, 3], 2), "輸入不是變數"),
        (lambda y, u: identify_transfer_function(y, series("u", u.values[:-1]), 2), "999 筆"),
        (lambda y, u: identify_transfer_function(y, series("u", u.values, 0.1), 2), "時刻不同"),
        (lambda y, u: identify_transfer_function(Variable("y", y.values), u, 2), "不是時間序列"),
        (lambda y, u: validate("模型", y, u), "不是模型"),
        (lambda y, u: validate(transfer_function([1], [1, 1]), [y, y], u), "1 個輸入、2 個輸出"),
        (lambda y, u: validate(transfer_function([1], [1, 0.5], 0.1), y, u), "取樣週期是 0.1 秒"),
        (lambda y, u: validate(transfer_function([1], [1, -9], STEP), y, u), "模型不穩定"),
    ],
)  # fmt: skip
def test_wrong_requests_say_why(call, message):
    with pytest.raises(LabControlError, match=f"(?s){message}"):
        call(*record(1))


def test_unsuitable_data_say_why():
    y, u = record(1, 15)
    with pytest.raises(IdentificationError, match="只有 15 筆資料.*7 個未知數"):
        identify_transfer_function(y, u, 2)
    y, u = record(1)
    missing = y.values.copy()
    missing[5] = np.nan
    with pytest.raises(LabControlError, match="第 6 筆"):
        identify_transfer_function(series("y", missing), u, 2)
    uneven = np.arange(1000) * STEP
    uneven[500:] += 1
    with pytest.raises(LabControlError, match="間隔不固定"):
        identify_transfer_function(*(Variable(v.name, v.values, None, uneven) for v in (y, u)), 2)
    long = np.zeros(400_000)
    long[::7] = 1
    with pytest.raises(IdentificationError, match="超過這個階數可以處理的"):
        identify_state_space(series("y", long), series("u", long), 10)


def test_impossible_results_say_why():
    found = identify_transfer_function(*record(1), 2)
    with pytest.raises(IdentificationError, match="已經包含延遲"):
        validate(found, *record(1), delay=STEP)
    with pytest.raises(IdentificationError, match="超過取樣頻率的一半"):
        found.frequency_response(100)
    with pytest.raises(IdentificationError, match="頻率不是有限的實數"):
        found.frequency_response([1, math.nan])
    bottom = np.array([1, 0.5])  # 極點 -0.5：每次取樣改變正負號，連續系統不可能如此
    y, u = record(1, top=np.array([0, 1.0]), bottom=bottom)
    with pytest.raises(IdentificationError, match="極點 -0.* 是 0 或負的實數"):
        identify_transfer_function(y, u, 1).continuous()
    y, u = record(1, 4)
    with pytest.raises(IdentificationError, match="不足以檢查模型"):
        validate(state_space(np.eye(2) * 0.5, [1, 1], [1, 0], 0, STEP), y, u)


def test_results_are_read_only():
    found = many()[0]
    for value in (found.numerator_deviation, found.denominator_deviation):
        with pytest.raises(ValueError):
            value[0] = 1


def test_example_in_the_user_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 系統識別\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    shown = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == shown
