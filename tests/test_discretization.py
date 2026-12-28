"""離散化：和矩陣指數的解析解、手算的代換、SciPy 及逐步積分比對，並檢查取樣太慢的提醒。"""

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.integrate
from scipy.signal import cont2discrete

from labcontrol.analysis.discretization import Method, compare_response, discretize
from labcontrol.analysis.frequency import frequency_response, margins
from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.analysis.timeresponse import step_response
from labcontrol.core.units import Quantity

tf = transfer_function
zpk = zero_pole_gain
HOLD, BILINEAR, MATCHED = Method.HOLD, Method.BILINEAR, Method.MATCHED


def gain_of(system, points):
    return system.evaluate(points)[..., 0, 0]


def random_system(rng, scale=1.0):
    """1 到 4 個極點，包含共軛的一對與積分；傳回系統、零點、極點與倍率。"""
    n = int(rng.integers(1, 5))
    poles = []
    while len(poles) < n:
        size = scale * 10 ** rng.uniform(-0.7, 0.7)
        if len(poles) <= n - 2 and rng.random() < 0.4:
            pole = size * np.exp(1j * rng.uniform(1.7, 3.0))
            poles += [pole, pole.conjugate()]
        else:
            poles.append(0.0 if rng.random() < 0.15 else -size)
    count = int(rng.integers(0, n + 1))
    zeros = list(rng.choice([-1, 1], count) * scale * 10 ** rng.uniform(-0.7, 0.7, count))
    gain = float(rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 2))
    return zpk(zeros, poles, gain), zeros, poles, gain


# --- 零階保持 ---


@pytest.mark.parametrize("T", [1e-6, 0.05, 3.0])
def test_hold_of_first_order_matches_the_formula(T):
    found = discretize(tf([6], [1, 2]), T).system  # 3 / (0.5 s + 1)
    b, a = found.as_transfer_function()
    assert found.sample_time == T
    assert a == pytest.approx([1, -math.exp(-2 * T)], rel=1e-14)
    assert b == pytest.approx([-3 * math.expm1(-2 * T)], rel=1e-14)


@pytest.mark.parametrize("T", [1e-4, 0.1, 2.0])
def test_hold_of_double_integrator_matches_the_formula(T):
    found = discretize(state_space([[0, 1], [0, 0]], [0, 1], [1, 0]), T).system
    assert found.a == pytest.approx(np.array([[1, T], [0, 1]]), rel=1e-15)
    assert found.b[:, 0] == pytest.approx([T * T / 2, T], rel=1e-14)
    assert found.zeros == pytest.approx([-1], rel=1e-6)


def test_hold_of_oscillator_matches_the_formula():
    """x'' = -w² x - 2 a x' + w² u，欠阻尼。"""
    a, w, T = 0.7, 5.0, 0.13
    d = math.sqrt(w * w - a * a)
    decay, c, s = math.exp(-a * T), math.cos(d * T), math.sin(d * T)
    found = discretize(state_space([[0, 1], [-w * w, -2 * a]], [0, w * w], [1, 0]), T).system
    wanted = decay * np.array([[c + a / d * s, s / d], [-w * w / d * s, c - a / d * s]])
    assert found.a == pytest.approx(wanted, rel=1e-13)
    # 輸入固定的穩態是 x = [1, 0]，因此 B = (I - A) [1, 0]
    assert found.b[:, 0] == pytest.approx([1 - wanted[0, 0], -wanted[1, 0]], rel=1e-13)


def test_hold_equals_independent_integration_with_changing_input():
    """輸入在兩次取樣之間不變時，每個取樣時刻都和連續系統相同，包含多輸入多輸出與直接饋通。"""
    rng = np.random.default_rng(3)
    a = np.array([[-1.0, 2, 0], [-3, -0.5, 1], [0, 0, 0]])
    b, c, d = rng.normal(size=(3, 2)), rng.normal(size=(2, 3)), rng.normal(size=(2, 2))
    T = 0.3
    found = discretize(state_space(a, b, c, d), T).system
    assert found.c == pytest.approx(c) and found.d == pytest.approx(d)
    x = y = np.zeros(3)
    for u in rng.normal(size=(12, 2)):
        x = found.a @ x + found.b @ u
        y = scipy.integrate.solve_ivp(
            lambda t, y, u=u: a @ y + b @ u, (0, T), y, method="DOP853", rtol=1e-12, atol=1e-13
        ).y[:, -1]
        assert x == pytest.approx(y, abs=1e-9)


def test_input_without_effect_stays_without_effect():
    found = discretize(state_space([[-2]], [[1, 0]], [1]), 0.1).system
    assert found.b[0] == pytest.approx([-math.expm1(-0.2) / 2, 0], rel=1e-13)


def test_step_response_at_the_samples_does_not_change():
    system = tf([2, 3], [1, 1.2, 9, 0])
    found = discretize(system, 0.2).system
    after = step_response(found, np.arange(30) * 0.2)
    before = step_response(system, after.time)
    assert after.values == pytest.approx(before.values, abs=1e-10)


def test_result_does_not_depend_on_the_units_of_the_states_and_inputs():
    a = np.array([[-1.0, 40, 3], [0, -20, 5], [0, -2, -300]])
    b, c = np.array([[0.0, 1], [2, 0], [1, 1]]), np.array([[1.0, 0, 2]])
    size, units = np.array([1e-8, 1.0, 1e7]), np.array([1e9, 1e-9])
    scaled = state_space(a * size[:, None] / size, b * size[:, None] * units, c / size)
    for method in (HOLD, BILINEAR):
        plain = discretize(state_space(a, b, c), 0.01, method).system
        found = discretize(scaled, 0.01, method).system
        assert found.a * size / size[:, None] == pytest.approx(plain.a, rel=1e-10)
        assert found.b / size[:, None] / units == pytest.approx(plain.b, rel=1e-10)
        assert found.c * size == pytest.approx(plain.c, rel=1e-10)
        assert found.d / units == pytest.approx(plain.d, rel=1e-10)


# --- 雙線性 ---


def test_bilinear_of_first_order_matches_the_substitution():
    """1 / (s + 2)，s = k (z - 1) / (z + 1)：(z + 1) / ((k + 2) z - (k - 2))。"""
    T, w = 0.1, 7.0
    for matched, k in ((None, 2 / T), (w, w / math.tan(w * T / 2))):
        found = discretize(tf([1], [1, 2]), T, BILINEAR, matched)
        b, a = found.system.as_transfer_function()
        assert a == pytest.approx([1, -(k - 2) / (k + 2)], rel=1e-13)
        assert b == pytest.approx([1 / (k + 2)] * 2, rel=1e-13)
        assert found.match_frequency == matched


def test_bilinear_keeps_the_steady_states():
    """狀態的意義與單位不變：輸入固定時，每個狀態的穩態值和連續系統相同。"""
    a, b = np.array([[-1.0, 2], [-3, -4]]), np.array([1.0, 5])
    found = discretize(state_space(a, b, [1, 0], 0.5), 0.2, BILINEAR).system
    steady = np.linalg.solve(np.eye(2) - found.a, found.b[:, 0])
    assert steady == pytest.approx(np.linalg.solve(-a, b), rel=1e-13)
    assert found.steady_gain == pytest.approx(steady[0] + 0.5, rel=1e-13)


def test_random_systems():
    """雙線性和代換後的轉移函數、匹配極零點和換算後的根、零階保持與雙線性和 SciPy 比對。"""
    rng = np.random.default_rng(11)
    for _ in range(80):
        scale = 10 ** rng.uniform(-3, 4)
        system, zeros, poles, gain = random_system(rng, scale)
        T = 10 ** rng.uniform(-1.5, -0.3) / scale
        z = np.exp(1j * np.array([0.05, 0.4, 1.2, 2.5]))

        matched = rng.uniform(0.1, 0.9) * math.pi / T if rng.random() < 0.5 else None
        k = 2 / T if matched is None else matched / math.tan(matched * T / 2)
        found = discretize(system, T, BILINEAR, matched).system
        wanted = gain_of(system, k * (z - 1) / (z + 1))
        assert gain_of(found, z) == pytest.approx(wanted, rel=1e-6)

        for method, name in ((HOLD, "zoh"), (BILINEAR, "bilinear")):
            found = discretize(system, T, method).system
            # SciPy 不調整狀態的大小，大小懸殊時誤差達 1e-8，因此先換成相近的大小；
            # 換算後 SciPy 1.15 仍有 1.5e-11 的誤差（以 60 位數的運算確認）
            size = scale ** np.arange(system.order)
            matrices = (system.a * size / size[:, None], system.b / size[:, None], system.c * size)
            wanted = LinearSystem(*cont2discrete((*matrices, system.d), T, name)[:4], T)
            assert found.a * size / size[:, None] == pytest.approx(wanted.a, rel=1e-9, abs=1e-10)
            assert gain_of(found, z) == pytest.approx(gain_of(wanted, z), rel=1e-6)

        found = discretize(system, T, MATCHED).system
        extra = max(len(poles) - len(zeros) - 1, 0)
        low = 1e-7 * scale  # 頻率極低時倍率相同，有積分時也一樣
        assert gain_of(found, np.exp(1j * low * T)) == pytest.approx(
            gain_of(system, 1j * low), rel=1e-4
        )
        top = [np.exp(p * T) for p in poles]
        bottom = [np.exp(r * T) for r in zeros] + [-1] * extra
        ratio = [np.prod(p - np.array(bottom)) / np.prod(p - np.array(top)) for p in z]
        size = gain_of(found, z) / np.array(ratio)
        assert size == pytest.approx([size[0]] * 4, rel=1e-6)


@pytest.mark.parametrize("w", [0.5, 20.0, 60.0])
def test_response_is_exact_at_the_matched_frequency(w):
    controller = tf([0.4, 3, 5], [0.01, 1, 0])  # 含微分濾波的 PID
    found = discretize(controller, 0.05, BILINEAR, w).system
    at = gain_of(found, np.exp(1j * w * 0.05))
    assert at == pytest.approx(gain_of(controller, 1j * w), rel=1e-12)
    change = compare_response(controller, found, [w])
    assert change.decibels == pytest.approx([0], abs=1e-10)
    assert change.phase == pytest.approx([0], abs=1e-10)


def test_matching_a_notch_keeps_its_frequency():
    notch = tf([1, 0, 400], [1, 10, 400])
    plain, moved = (discretize(notch, 0.05, BILINEAR, w).system for w in (20, None))
    assert np.abs(np.angle(plain.zeros)) / 0.05 == pytest.approx([20, 20], rel=1e-7)
    assert np.abs(np.angle(moved.zeros)) / 0.05 == pytest.approx([2 / 0.05 * math.atan(0.5)] * 2)


def test_matching_changes_the_rate_of_integration_and_says_so():
    system = tf([3], [1, 0])
    T, w = 0.1, 20.0
    found = discretize(system, T, BILINEAR, w)
    k = w / math.tan(w * T / 2)
    rate = found.system.b[0, 0] * found.system.c[0, 0] / T
    assert rate == pytest.approx(3 * 2 / (k * T), rel=1e-12)
    (note,) = [n for n in found.notes if "積分" in n]
    assert f"{rate / 3:.4g} 倍" in note
    assert not any("積分" in n for n in discretize(system, T, BILINEAR, 0.5).notes)
    assert not any("積分" in n for n in discretize(tf([3], [1, 1]), T, BILINEAR, w).notes)


# --- 匹配極零點 ---


def test_matched_second_order_by_hand():
    """10 (s + 1) / (s (s + 5)²)：多一個極點以上時，補一個 z = -1 的零點。"""
    T = 0.1
    found = discretize(zpk([-1], [0, -5, -5], 10), T, MATCHED).system
    assert found.zeros == pytest.approx([-1, math.exp(-0.1)], rel=1e-14)
    assert found.poles == pytest.approx([math.exp(-0.5)] * 2 + [1], rel=1e-14)
    # 積分的速率相同：10 × 1 / 25 = gain × (1 - e^-0.1) × 2 / (1 - e^-0.5)² / T
    gain = 0.4 * T * (1 - math.exp(-0.5)) ** 2 / (2 * (1 - math.exp(-0.1)))
    assert found.numerator[0] == pytest.approx(gain, rel=1e-13)


def test_matched_is_not_misled_by_rounding():
    """矩陣有捨入誤差時，原點的兩個極點會分開約 1e-8，零點也不會剛好是 0。"""
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    a = turn @ np.array([[0, 1, 0], [0, 0, 1], [0, 0, -2]]) @ turn.T
    found = discretize(state_space(a, turn[:, 2], turn[:, 0]), 0.1, MATCHED).system
    assert np.sum(found.poles == 1) == 2 and found.stability is Stability.MARGINAL
    a = turn @ np.array([[0, 1, 0], [0, 0, 1], [-6, -11, -6]]) @ turn.T
    found = discretize(state_space(a, turn[:, 2], turn[:, 1]), 0.1, MATCHED).system
    assert found.steady_gain == 0


def test_matched_keeps_direct_feedthrough_and_differentiation():
    found = discretize(tf([1, 0], [0.1, 1]), 0.02, MATCHED).system  # s / (0.1 s + 1)
    assert found.zeros == pytest.approx([1]) and found.steady_gain == 0
    ramp = np.arange(400) * 0.02  # 斜坡輸入的輸出趨近斜率 1
    x = np.zeros(1)
    for u in ramp:
        y = found.c @ x + found.d[:, 0] * u
        x = found.a @ x + found.b[:, 0] * u
    assert y == pytest.approx([1], rel=1e-9)


def test_matched_high_order_with_fast_sampling():
    """極點都接近 1，展開成一個多項式會被拒絕；改以低階的部分串聯。"""
    zeros, poles = [-3, -1 + 2j, -1 - 2j], [-1, -2, -2.5, -4, -0.5 + 3j, -0.5 - 3j]
    system, T = zpk(zeros, poles, 7), 0.002
    with pytest.raises(LinearSystemError):
        zpk(np.exp(np.array(zeros) * T), np.exp(np.array(poles) * T), 1, T)
    found = discretize(system, T, MATCHED).system
    order = np.lexsort((np.imag(poles), np.real(poles)))
    assert found.poles == pytest.approx(np.exp(np.array(poles)[order] * T), rel=1e-14)
    assert np.sum(np.abs(found.zeros + 1) < 1e-12) == 2
    assert found.steady_gain == pytest.approx(system.steady_gain, rel=1e-9)
    z = np.exp(1j * np.array([0.001, 0.01, 1]))  # 狀態空間的矩陣也相同
    matrices = state_space(found.a, found.b, found.c, found.d, T)
    assert gain_of(matrices, z) == pytest.approx(gain_of(found, z), rel=1e-6)
    assert compare_response(system, found, [0.1, 1, 5]).decibels == pytest.approx(0, abs=1e-3)


# --- 用途 ---


def test_controller_designed_in_continuous_time_works_with_the_held_plant():
    """離散後的迴路和「連續受控體、逐次取樣的控制器」的模擬相同。"""
    T, plant, controller = 0.05, tf([8], [1, 2, 0]), tf([1.5, 1.5], [0.1, 1])
    g, k = discretize(plant, T).system, discretize(controller, T, BILINEAR, 3).system
    loop = series(k, g)
    assert margins(loop).closed_loop is Stability.STABLE
    wanted = step_response(feedback(loop), np.arange(40) * T).values
    x, held = np.zeros(2), np.zeros(k.order)
    for value in wanted:
        y = plant.c @ x
        assert y[0] == pytest.approx(value, abs=1e-8)
        error = 1 - y[0]
        u = (k.c @ held)[0] + k.d[0, 0] * error
        held = k.a @ held + k.b[:, 0] * error
        x = scipy.integrate.solve_ivp(
            lambda t, x, u=u: plant.a @ x + plant.b[:, 0] * u, (0, T), x, rtol=1e-11, atol=1e-12
        ).y[:, -1]


@pytest.mark.parametrize("method", list(Method))
def test_stability_is_kept(method):
    rng = np.random.default_rng(5)
    for _ in range(40):
        system, *_ = random_system(rng)
        assert discretize(system, 0.05, method).system.stability is system.stability
    assert discretize(tf([1], [1, -1]), 0.1, method).system.stability is Stability.UNSTABLE
    assert discretize(tf([1], [1, 0, 0]), 1e-3, method).system.stability is Stability.MARGINAL


@pytest.mark.parametrize("method", list(Method))
def test_gain_only(method):
    found = discretize(tf([5], [2]), 0.1, method)
    assert found.system.sample_time == 0.1 and found.system.d == [[2.5]] and found.notes == ()


def test_sample_time_accepts_units():
    assert discretize(tf([1], [1, 1]), Quantity(20, "ms")).system.sample_time == pytest.approx(0.02)


# --- 比較頻率響應 ---


def test_comparison_of_a_held_integrator_matches_the_formula():
    """1/s 保持後是 T / (z - 1)：倍率的比是 x / sin x，落後 x 弧度，x = w T / 2。"""
    T, w = 0.2, np.array([0.1, 1.0, 5.0, 15.0])
    system = tf([1], [1, 0])
    change = compare_response(system, discretize(system, T).system, w)
    x = w * T / 2
    assert change.frequency == pytest.approx(w)
    assert change.decibels == pytest.approx(20 * np.log10(x / np.sin(x)), rel=1e-9)
    assert change.phase == pytest.approx(np.degrees(-x), rel=1e-9)
    until = change.agreement(0.05)
    x = until * T / 2
    assert abs(x / math.sin(x) * np.exp(-1j * x) - 1) == pytest.approx(0.05, rel=1e-9)
    (note,) = change.notes
    assert f"{change.agreement():.4g}" in note and "15.71" in note


def test_agreement_covers_everything_below_it():
    rng = np.random.default_rng(8)
    for _ in range(25):
        system, *_ = random_system(rng)
        for method in Method:
            found = discretize(system, 0.03, method).system
            until = compare_response(system, found).agreement()
            assert 0 < until <= math.pi / 0.03
            inside = compare_response(system, found, np.linspace(1e-3, 0.999, 400) * until)
            ratio = inside.after.values / inside.before.values
            assert np.abs(ratio - 1).max() <= 0.1001
            if until < math.pi / 0.03 * 0.99:
                beyond = compare_response(system, found, [until * 1.001])
                assert abs(beyond.after.values / beyond.before.values - 1) > 0.0999


def test_agreement_at_both_ends():
    lag = tf([1], [1, 1])
    double = tf([2], [1, -0.9], 0.1)  # 頻率 0 的倍率就相差很多
    assert compare_response(lag, double).agreement() == 0
    lead = tf([1, 100], [1, 101])  # 倍率一直接近 1
    change = compare_response(lead, discretize(lead, 0.001, BILINEAR).system)
    assert change.agreement() == pytest.approx(math.pi / 0.001)
    assert change.notes == ()


def test_automatic_frequencies_avoid_poles_and_stay_below_half_the_rate():
    system = tf([1], [1, 0, 100])
    for method in Method:
        change = compare_response(system, discretize(system, 0.05, method).system)
        assert change.frequency.max() <= math.pi / 0.05
        assert np.isfinite(change.before.values).all() and np.isfinite(change.after.values).all()
    fast = tf([1], [0.0001, 1])  # 變化全部在取樣頻率的一半以上
    for T in (0.1, 0.01):
        change = compare_response(fast, discretize(fast, T).system)
        assert len(change.frequency) >= 50
        assert change.frequency.min() <= 0.011 * math.pi / T
        assert change.frequency.max() <= math.pi / T
        assert np.isfinite(change.after.values).all()
    tiny = tf([1e-15], [1, 0])  # 倍率是 1 的頻率極低，z 和 1 無法分辨
    change = compare_response(tiny, discretize(tiny, 0.1).system)
    assert np.isfinite(change.after.values).all()


# --- 提醒 ---


def slow_notes(system, T, method=HOLD, matched=None):
    return [n for n in discretize(system, T, method, matched).notes if "取樣太慢" in n]


def test_slow_sampling_is_reported():
    lag = tf([1], [0.1, 1])  # 10 rad/s，每個週期 10 次是 0.0628 秒
    for method in Method:
        assert slow_notes(lag, 0.062, method) == []
        (note,) = slow_notes(lag, 0.07, method)
        assert "極點 -10 " in note and "只取樣 9 次" in note and "0.06283 秒" in note
    (note,) = slow_notes(zpk([], [-0.1, -10, -20], 1), 0.07)  # 依最快的極點計算
    assert "極點 -20、-10 " in note and "0.1 " not in note
    assert "只取樣 4.5 次" in note and "0.03142 秒" in note
    zero = tf([0.1, 1], [1, 1])  # 零點較快；零階保持的零點不由原本的零點換算
    assert slow_notes(zero, 0.07) == []
    assert "零點 -10 " in slow_notes(zero, 0.07, BILINEAR)[0]


def test_folded_oscillation_is_reported():
    system = tf([100], [1, 0.2, 100])  # 約 10 rad/s
    (note,) = slow_notes(system, 0.32)
    assert "取樣後看起來是較低的頻率" in note and "不低於取樣頻率的一半" in note
    assert "0.3142 秒" in note
    found = discretize(system, 0.4).system
    assert np.abs(np.angle(found.poles)) / 0.4 == pytest.approx(
        [2 * math.pi / 0.4 - math.sqrt(99.99)] * 2
    )
    (note,) = slow_notes(system, 0.32, BILINEAR)
    assert "壓縮" in note
    pair = series(system, tf([400], [1, 0.4, 400]))
    assert "0.1571 秒" in slow_notes(pair, 0.4)[0]
    (note,) = slow_notes(system, 0.3)  # 還沒有折疊
    assert "一個週期最少只取樣 2.1 次" in note


def test_sampling_exactly_twice_per_cycle():
    """無阻尼振盪剛好在取樣頻率的一半：保持後失去一個可以控制的方向。"""
    system = tf([1], [1, 0, 100])
    found = discretize(system, math.pi / 10)
    assert "無法控制" in found.notes[0]
    assert len(found.system.cancelled) == 1  # 只有一個零點，不會和兩個極點都相消
    assert np.isfinite(frequency_response(found.system, [1, 5]).values).all()


def test_bilinear_reports_alternating_output():
    system = tf([1], [0.001, 1])
    found = discretize(system, 0.1, BILINEAR)
    (note,) = [n for n in found.notes if "正負交替" in n]
    assert "-0.9608" in note and found.system.poles == pytest.approx([-0.98 / 1.02])
    (note,) = [
        n for n in discretize(zpk([], [-30, -1000], 1), 0.1, BILINEAR).notes if "正負交替" in n
    ]
    assert "極點 -1000、-30 " in note and "-0.9608" in note
    for other in (discretize(system, 0.1), discretize(system, 0.0019, BILINEAR)):
        assert not any("正負交替" in n for n in other.notes)


def test_hold_reports_zeros_outside_the_unit_circle():
    """三個以上的極點取樣很快時，零點趨近 -2 - √3 = -3.732（Euler–Frobenius 多項式）。"""
    system = tf([1], [1, 3, 3, 1])
    found = discretize(system, 0.001)
    (note,) = found.notes
    assert "單位圓外的零點 -3.72" in note
    assert found.system.zeros.min() == pytest.approx(-2 - 3**0.5, rel=2e-3)
    assert discretize(tf([1], [1, 1, 0]), 0.1).notes == ()  # 在單位圓內
    assert not any("單位圓外" in n for n in discretize(tf([-1, 1], [1, 2, 1]), 0.1).notes)


def test_sampling_too_fast_to_tell_from_marginal():
    found = discretize(tf([1], [1, 1]), 1e-15)
    assert found.system.stability is Stability.MARGINAL
    assert "原本的系統穩定，離散化後判斷為臨界" in found.notes[-1]


# --- 錯誤的輸入 ---

LAG = tf([1], [1, 1])
WIDE = state_space([[-1]], [[1, 2]], [1])


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: discretize(1.0, 0.1), "不是線性系統"),
        (lambda: discretize(tf([1], [1, 0], 0.1), 0.1), "已經是離散的"),
        (lambda: discretize(LAG, 0), "取樣週期"),
        (lambda: discretize(LAG, None), "沒有填入取樣週期"),
        (lambda: discretize(LAG, 0.1, "zoh"), "沒有離散化的方法"),
        (lambda: discretize(LAG, 0.1, HOLD, 5), "零階保持不能指定對準的頻率"),
        (lambda: discretize(LAG, 0.1, MATCHED, 5), "匹配極零點不能指定對準的頻率"),
        (lambda: discretize(LAG, 0.1, BILINEAR, 0), "對準的頻率不在"),
        (lambda: discretize(LAG, 0.1, BILINEAR, 10 * math.pi), "對準的頻率不在"),
        (lambda: discretize(LAG, 0.1, BILINEAR, [1, 2]), "對準的頻率不在"),
        (lambda: discretize(tf([1], [1, -20]), 0.1, BILINEAR), "在無限遠"),
        (lambda: discretize(tf([1], [1, -20 - 1e-12]), 0.1, BILINEAR), "在無限遠"),
        (lambda: discretize(tf([1], [1, -2000]), 1), "超出可計算的範圍"),
        (lambda: discretize(tf([1], [1, -2000]), 1, MATCHED), "超出可計算的範圍"),
        (lambda: discretize(WIDE, 0.1, MATCHED), "只能用於一個輸入與一個輸出"),
        (lambda: discretize(tf([0], [1, 1]), 0.1, MATCHED), "輸出和輸入無關"),
        (lambda: discretize(tf([1], [1, 0, 100]), math.pi / 5, MATCHED), "整數倍"),
        (lambda: compare_response(LAG, LAG), "依序填入"),
        (lambda: compare_response(tf([1], [1, 0], 0.1), LAG), "依序填入"),
        (lambda: compare_response(tf([0], [1, 1]), tf([1], [1, 0], 0.1)), "輸出和輸入無關"),
        (lambda: compare_response(WIDE, tf([1], [1, 0], 0.1)), "2 個輸入"),
        (lambda: compare_response(LAG, discretize(LAG, 0.1).system, [40]), "取樣頻率的一半"),
        (lambda: compare_response(LAG, discretize(LAG, 0.1).system).agreement(1), "0 到 1"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 離散化\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
