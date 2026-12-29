"""頻域分析：和手算、閉迴路的極點、python-control 及直接代入的結果比對。"""

import math
import warnings
from pathlib import Path

import control
import numpy as np
import pytest

from labcontrol.analysis.frequency import bandwidth, frequency_response, margins, nyquist
from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.systems import (
    LinearSystemError,
    Stability,
    state_space,
    transfer_function,
    zero_pole_gain,
)

tf = transfer_function
zpk = zero_pole_gain


def pair(size, damping):
    root = size * complex(-damping, math.sqrt(1 - damping**2))
    return [root, root.conjugate()]


# 有彈性的機構，感測器和致動器在同一處：共振使倍率三次經過 1
FLEXIBLE = zpk(pair(9, 0.005), [0, *pair(10, 0.005)], 3)
TRIPLE = zpk([-2, -2], [0, 0, 0, -20], 50)


# --- 頻率響應 ---


def test_first_order_response():
    w = np.array([0, 0.5, 2, 20])
    found = frequency_response(tf([6], [0.5, 1]), w)
    assert np.allclose(found.magnitude, 6 / np.sqrt(1 + (w / 2) ** 2), rtol=1e-13)
    assert np.allclose(found.phase, -np.degrees(np.arctan(w / 2)), atol=1e-11)
    assert found.decibels[0] == pytest.approx(20 * math.log10(6))
    assert found.hertz[2] == pytest.approx(1 / math.pi)


@pytest.mark.parametrize(
    ("system", "low", "high"),
    [
        (tf([1], [1, 0]), -90, -90),
        (tf([1], [1, 0, 0]), -180, -180),
        (tf([1, 0], [1, 1]), 90, 0),
        (tf([-1], [1, 1]), -180, -270),
        (tf([1], [1, -1]), -180, -90),
        (tf([-1, 1], [1, 1]), 0, -180),  # 右半平面的零點使相位落後
        (tf([1], np.poly([-1, -2, -3, -4, -5])), 0, -450),  # 不折回 ±180 度
        (tf([1], [1, 0, 4]), 0, -180),
        (tf([1, 0, 4], [1, 3, 3, 1]), 0, -90),  # 虛軸上的零點使相位增加 180 度
        (zpk(pair(3, -0.1), pair(1, 0.1), 1), 0, -360),
        (zpk([], pair(1, -0.1), 1), 0, 180),
    ],
)
def test_phase_is_continuous_and_starts_where_expected(system, low, high):
    found = frequency_response(system, [1e-7, 1e7])
    assert np.allclose(found.phase, [low, high], atol=1e-3)


def test_discrete_phase_includes_the_delay():
    period = 0.1
    w = np.linspace(0.1, math.pi / period, 50)
    for n in (1, 3):
        found = frequency_response(tf([1], [1, *[0] * n], period), w)
        assert np.allclose(found.phase, -n * np.degrees(w * period), atol=1e-10)
    found = frequency_response(tf([1], [1, -1], period), w)
    assert np.allclose(found.phase, -90 - np.degrees(w * period / 2), atol=1e-10)
    assert np.allclose(found.magnitude, 1 / (2 * np.sin(w * period / 2)), rtol=1e-12)
    # 單位圓外、負的實根與剛好在單位圓上的一對
    for system in (tf([1], [1, -1.5], 1), tf([1], [1, 1.5], 1), zpk([1.2], [-0.5, 0], 1, 1)):
        found = frequency_response(system, np.linspace(1e-3, math.pi, 200))
        direct = np.degrees(np.unwrap(np.angle(found.values)))
        assert np.allclose(found.phase - direct, round((found.phase - direct)[0] / 360) * 360)
    found = frequency_response(zpk([], np.exp([1j, -1j]), 1, 1), [0.99, 1.01])
    assert np.diff(found.phase)[0] == pytest.approx(-180 - np.degrees(0.02), abs=1e-6)


def test_automatic_range_shows_a_narrow_resonance():
    system = tf([1], [1, 2e-5, 1])
    found = frequency_response(system)
    assert found.magnitude.max() == pytest.approx(1 / 2e-5, rel=1e-9)
    assert found.frequency[0] == pytest.approx(0.1) and found.frequency[-1] >= 10
    assert (np.diff(found.frequency) > 0).all()
    top = frequency_response(tf([1], [1, -0.5], 0.01)).frequency[-1]
    assert top == math.pi / 0.01
    assert frequency_response(tf([1000], [1, 0])).frequency[-1] == pytest.approx(10000)


def test_response_at_special_frequencies():
    notch = frequency_response(tf([1, 0, 4], [1, 1, 4]), [2])
    assert notch.values[0] == 0 and notch.decibels[0] == -math.inf and math.isnan(notch.phase[0])
    nothing = frequency_response(tf([0], [1, 1]), [1])
    assert nothing.values[0] == 0 and math.isnan(nothing.phase[0])
    assert np.allclose(frequency_response(tf([-3], [2])).values, -1.5)


# --- 裕度：手算 ---


def test_margins_of_a_type_one_loop():
    # K / (s (s+1) (s+2))：Routh 的臨界倍率是 6，頻率 √2
    found = margins(tf([2], [1, 3, 2, 0]))
    assert found.closed_loop is Stability.STABLE and not found.notes
    (gain,) = found.gains
    assert gain.frequency == pytest.approx(math.sqrt(2), rel=1e-12)
    assert found.gain_margin == pytest.approx(3, rel=1e-12) and found.lowest_gain == 0
    assert found.gain_margin_decibels == gain.decibels == pytest.approx(20 * math.log10(3))
    (phase,) = found.phases
    w = phase.frequency
    assert w * math.hypot(w, 1) * math.hypot(w, 2) == pytest.approx(2, rel=1e-12)
    expected = 90 - math.degrees(math.atan(w) + math.atan(w / 2))
    assert found.phase_margin == pytest.approx(expected, abs=1e-10)
    assert found.delay_margin == pytest.approx(math.radians(expected) / w, rel=1e-12)
    assert found.sensitivity_peak == pytest.approx(1 / found.distance)


def test_second_order_phase_margin_formula():
    for damping in (0.05, 0.3, 0.7, 1.5):
        found = margins(tf([9], [1, 6 * damping, 0]))
        inner = math.sqrt(math.sqrt(1 + 4 * damping**4) - 2 * damping**2)
        assert found.phases[0].frequency == pytest.approx(3 * inner, rel=1e-11)
        assert found.phase_margin == pytest.approx(math.degrees(math.atan(2 * damping / inner)))
        assert found.gain_margin == math.inf  # 相位在頻率無限大時才到 -180 度


def test_unstable_open_loop_needs_enough_gain():
    found = margins(tf([2], [1, -1]))
    assert found.closed_loop is Stability.STABLE
    assert (found.gains[0].frequency, found.lowest_gain) == (0, pytest.approx(0.5))
    assert found.gain_margin == math.inf and found.phase_margin == pytest.approx(60)
    assert any("0.5 倍以下" in note for note in found.notes)
    low = margins(tf([0.5], [1, -1]))
    assert low.closed_loop is Stability.UNSTABLE and "極點 0.5" in low.notes[0]


def test_conditionally_stable_loop():
    # 50 (s+2)² / (s³ (s+20))：s⁴+20s³+Ks²+4Ks+4K 的 Routh 臨界倍率是 25
    found = margins(zpk([-2, -2], [0, 0, 0, -20], 50))
    assert found.lowest_gain == pytest.approx(0.5) and found.gain_margin == math.inf
    assert found.gains[0].frequency == pytest.approx(math.sqrt(5))


def test_crossings_at_infinity_and_at_half_the_sampling_rate():
    # -k (s+1)/(s+2)：k = 1 時直接饋通形成代數迴路，因此界線在頻率無限大
    found = margins(tf([-0.5, -0.5], [1, 2]))
    assert [(g.frequency, g.factor) for g in found.gains] == [(0, 4), (math.inf, 2)]
    # k / (z - 1)：閉迴路極點 1 - k，在 k = 2 時是 -1
    found = margins(tf([0.5], [1, -1], 0.1))
    assert found.gain_margin == pytest.approx(4, rel=1e-13)
    assert found.gains[0].frequency == pytest.approx(math.pi / 0.1)
    assert margins(tf([-0.5], [1])).gain_margin == 2


def test_several_crossings_choose_the_closest():
    system = FLEXIBLE
    found = margins(system)
    assert found.closed_loop is Stability.STABLE
    assert len(found.phases) == 3 and any("3 次經過 1" in n for n in found.notes)
    for one in found.phases:
        assert abs(system.evaluate(1j * one.frequency)[0, 0]) == pytest.approx(1, rel=1e-9)
    assert abs(found.phase_margin) == min(abs(p.margin) for p in found.phases)


def test_narrow_resonance_is_not_missed():
    found = margins(zpk([], [-1, *pair(1000, 1e-8)], 0.1 * 1e6))
    assert len(found.phases) == 2 and found.closed_loop is Stability.UNSTABLE
    assert all(p.frequency == pytest.approx(1000, rel=1e-4) for p in found.phases)


def test_touching_one_without_crossing_counts_once():
    damping = 0.1
    peak = 1 / (2 * damping * math.sqrt(1 - damping**2))
    found = margins(tf([1 / peak], [1, 2 * damping, 1]))
    (only,) = found.phases
    assert only.frequency == pytest.approx(math.sqrt(1 - 2 * damping**2), rel=1e-6)


@pytest.mark.parametrize(
    ("system", "frequency"),
    [
        (tf([4], [1, 0, 0]), 2),
        (tf([1], [1, 0, 4]), math.sqrt(5)),
        (tf([6], [1, 3, 2, 0]), math.sqrt(2)),
        (tf([1], [1, 0], 0.1), math.pi / 0.1),
        (tf([2], [1, -1], 0.1), math.pi / 0.1),
    ],
)
def test_loop_on_the_boundary(system, frequency):
    found = margins(system)
    assert found.closed_loop is Stability.MARGINAL
    assert found.gain_margin == pytest.approx(1) == found.lowest_gain
    assert found.phase_margin == pytest.approx(0, abs=1e-6)
    assert found.delay_margin == pytest.approx(0, abs=1e-8)
    assert found.distance == pytest.approx(0, abs=1e-9)
    assert any(g.frequency == pytest.approx(frequency) for g in found.gains)
    assert nyquist(system).encirclements is None


def test_real_response_away_from_the_boundary():
    # 1/(ω²+4) 是正值，沒有界線；-1/(ω²+4) 是負值，倍率 4 時在頻率 0 到達界線
    assert margins(tf([-1], [1, 0, -4])).gains == ()
    found = margins(tf([1], [1, 0, -4]))
    assert found.lowest_gain == 0 and found.gain_margin == pytest.approx(4)
    assert found.gains[0].frequency == 0


def test_loops_on_the_boundary_have_no_room_for_delay():
    # K / (s (s+a) (s+b)) 的臨界倍率是 ab (a+b)；捨入誤差可能使相位落在 -180 度的任一側
    rng = np.random.default_rng(1)
    for a, b in 10 ** rng.uniform(-1, 1, (40, 2)):
        found = margins(zpk([], [0, -a, -b], a * b * (a + b)))
        assert found.delay_margin == pytest.approx(0, abs=1e-7)


def test_negative_margin_of_an_unstable_loop():
    found = margins(tf([12], [1, 3, 2, 0]))
    w = found.phases[0].frequency
    expected = 90 - math.degrees(math.atan(w) + math.atan(w / 2))
    assert found.closed_loop is Stability.UNSTABLE and expected < 0
    assert found.phase_margin == pytest.approx(expected)
    assert found.gain_margin == math.inf and found.lowest_gain == pytest.approx(0.5)


def test_gain_of_one_at_every_frequency():
    found = margins(tf([1], [1]))
    assert found.phase_margin == 180 and found.distance == 2 and found.gain_margin == math.inf


def test_resonance_next_to_an_antiresonance():
    # 兩者只差 0.1%，由 1 附近的倍率升高再降低，都在很窄的範圍內
    system = zpk(pair(1.001, 1e-6), [*pair(1, 1e-6), -1000], 500)
    found = margins(system)
    w = np.linspace(0.99, 1.01, 2_000_001)
    size = np.abs(system.evaluate(1j * w)[:, 0, 0])
    expected = np.flatnonzero((size[1:] > 1) != (size[:-1] > 1))
    assert len(expected) == 2
    assert np.allclose([p.frequency for p in found.phases], w[expected], atol=2e-8)


def test_very_fast_sampling_keeps_its_digits():
    period = 1e-6
    found = margins(zpk([], [1], period, period))
    exact = 2 / period * math.asin(period / 2)
    assert found.phases[0].frequency == pytest.approx(exact, rel=1e-14)
    # 1 rad/s 的無阻尼振盪，|z - p||z - p*| = 4 sin((θ-θ₀)/2) sin((θ+θ₀)/2)
    period = 1e-3
    found = margins(zpk([], np.exp([1j * period, -1j * period]), 1e-3 * period**2, period))
    for one in found.phases:
        turn = one.frequency * period
        size = 4 * math.sin((turn - period) / 2) * math.sin((turn + period) / 2)
        assert abs(size) == pytest.approx(1e-3 * period**2, rel=2e-12)


def test_noise_in_repeated_zeros_is_not_a_crossing():
    zeros, poles = [0] * 4, [*pair(2, 0.1), *pair(12, 0.01), -1]
    system = zpk(zeros, poles, 5)
    size = np.array([1e-3, 100, 0.02, 7, 300])
    matrices = state_space(
        system.a * size / size[:, None], system.b / size[:, None], system.c * size, system.d
    )
    one, two = margins(system), margins(matrices)
    assert [g.factor for g in two.gains] == pytest.approx([g.factor for g in one.gains])


def test_delay_margin():
    for k in (0.1, 1, 25):
        assert margins(tf([k], [1, 0])).delay_margin == pytest.approx(math.pi / 2 / k)
    assert margins(tf([1], [1, 1])).delay_margin == math.inf
    direct = margins(tf([2, 2], [1, 2]))
    assert (direct.distance, direct.distance_frequency) == (pytest.approx(2), 0)
    assert direct.delay_margin == 0 and any("任何微小的延遲" in n for n in direct.notes)
    assert margins(tf([0.5, 1], [1, 2])).delay_margin == math.inf


def test_delay_margin_agrees_with_poles_of_a_delayed_loop():
    for system in (tf([2], [1, 3, 2, 0]), tf([2], [1, -1]), FLEXIBLE):
        found = margins(system)
        assert found.closed_loop is Stability.STABLE
        for factor, expected in ((0.98, Stability.STABLE), (1.02, Stability.UNSTABLE)):
            delay = tf(*control.pade(found.delay_margin * factor, 6))
            assert feedback(series(system, delay)).stability is expected


def test_distance_warns_when_margins_look_better_than_they_are():
    # 0.38 (s²+0.1s+0.55) / (s (s+1) (s²+0.06s+0.5))：Åström 與 Murray《Feedback Systems》的例子，
    # 相位裕度約 70 度，和 -1 的距離卻只有 0.27
    system = tf([0.38, 0.038, 0.209], np.polymul([1, 1, 0], [1, 0.06, 0.5]))
    found = margins(system)
    w = np.linspace(0.01, 5, 200001)
    direct = np.abs(1 + system.evaluate(1j * w)[:, 0, 0]).min()
    assert found.distance == pytest.approx(direct, rel=1e-6) == pytest.approx(0.27, abs=0.01)
    assert found.phase_margin == pytest.approx(70, abs=1) and found.gain_margin > 2
    assert any("最短距離只有 0.27" in n for n in found.notes)


def test_hidden_unstable_pole_is_reported():
    system = tf([5, -5], np.poly([1, -3]))
    found, curve = margins(system), nyquist(system)
    for one in (found, curve):
        assert one.closed_loop is Stability.UNSTABLE
        assert any("曲線上看不到" in n for n in one.notes)
    assert curve.encirclements == 0 == curve.open_unstable


# --- 奈奎斯特圖 ---


@pytest.mark.parametrize(
    ("system", "around", "open_unstable"),
    [
        (tf([2], [1, 3, 2, 0]), 0, 0),
        (tf([12], [1, 3, 2, 0]), -2, 0),  # 超過臨界倍率，兩個極點到右半平面
        (tf([2], [1, -1]), 1, 1),
        (tf([0.5], [1, -1]), 0, 1),
        (zpk([-2, -2], [0, 0, 0, -20], 50), 0, 0),
        (zpk([-2, -2], [0, 0, 0, -20], 10), -2, 0),
        (tf([-1], [1, 0]), -1, 0),
        (tf([5, 5], [1, 0, 4]), 0, 0),
        (tf([0.5], [1, -1], 0.1), 0, 0),
        (tf([3], [1, -1], 0.1), -1, 0),
        (tf([1.5], [1, -2], 0.1), 1, 1),
        (tf([0.3], [1, 1], 0.1), -1, 0),
        (tf([-0.5], [1]), 0, 0),
        (tf([-3, -3], [1, 2]), 0, 0),  # 整條曲線都在 -1 的左側
    ],
)
def test_encirclements(system, around, open_unstable):
    found = nyquist(system)
    assert (found.encirclements, found.open_unstable) == (around, open_unstable)


def test_nyquist_curve_is_closed_and_symmetric():
    for system in (tf([2], [1, 3, 2, 0]), tf([1], [1, 0, 4]), tf([0.5], [1, -1], 0.1), TRIPLE):
        found = nyquist(system)
        finite = np.isfinite(found.points)
        points, values = found.points[finite], found.values[finite]
        assert np.allclose(points, points[::-1].conj()) and np.allclose(
            values, values[::-1].conj(), rtol=1e-9
        )
        assert np.allclose(values, system.evaluate(points)[:, 0, 0], rtol=1e-6)
        assert found.detour.any()
        inner = points[found.detour[finite]]
        if system.continuous:
            assert (inner.real >= 0).all() and found.points[-1] == math.inf
        else:
            assert (np.abs(inner) >= 1 - 1e-12).all()
        step = np.abs(np.angle(values[1:] / values[:-1]))
        assert step.max() < math.radians(16)


def test_small_loop_gain_does_not_hide_the_closed_loop_pole():
    # 閉迴路極點 1e-6 離原點很近，繞行的半徑須更小
    assert nyquist(tf([-1e-6], [1, 0])).encirclements == -1
    assert nyquist(tf([1e-6], [1, 0])).encirclements == 0


# --- 頻寬 ---


def test_bandwidth_of_simple_systems():
    first = bandwidth(tf([6], [0.5, 1]))
    assert first.frequency == pytest.approx(2, rel=1e-13) and first.peak == 1
    assert first.hertz == pytest.approx(1 / math.pi)
    for damping in (0.1, 0.5, 0.9):
        found = bandwidth(tf([4], [1, 4 * damping, 4]))
        inner = 1 - 2 * damping**2
        assert found.frequency == pytest.approx(2 * math.sqrt(inner + math.sqrt(inner**2 + 1)))
        if inner > 0:
            assert found.peak == pytest.approx(1 / (2 * damping * math.sqrt(1 - damping**2)))
            assert found.peak_frequency == pytest.approx(2 * math.sqrt(inner), rel=1e-6)
        else:
            assert (found.peak, found.peak_frequency) == (1, 0)
    # (1-a)/(z-a)：|z - a|² = 2 (1-a)²
    a = 0.8
    turn = math.acos((1 + a * a - 2 * (1 - a) ** 2) / (2 * a))
    assert bandwidth(tf([1 - a], [1, -a], 0.1)).frequency == pytest.approx(turn / 0.1)
    assert bandwidth(tf([6], [0.5, 1]), 0.5).frequency == pytest.approx(2 * math.sqrt(3))


def test_bandwidth_that_never_ends_or_repeats():
    assert bandwidth(tf([1, 2], [1, 2.1])).frequency == math.inf
    assert bandwidth(tf([-3], [1])).frequency == math.inf
    again = bandwidth(zpk([], [-1, *pair(10, 0.005)], 100))
    assert again.frequency == pytest.approx(1, rel=0.03) and "3 次" in again.notes[0]


# --- 隨機的系統 ---


def random_loop(rng, period):
    """取樣太快而不能以多項式表示時，建立時就會被拒絕，另外選一個。"""
    while True:
        try:
            return _random_loop(rng, period)
        except LinearSystemError:
            pass


def _random_loop(rng, period):
    def roots(count, unstable):
        found = []
        while count > 0:
            w, sign = 10 ** rng.uniform(-1.5, 1.5), 1 if rng.random() > unstable else -1
            kind = rng.random()
            if count >= 2 and kind < 0.5:
                one = pair(w, sign * 10 ** rng.uniform(-3, -0.01))
            else:
                one = [0.0] if kind < 0.65 else [-sign * w]
            found += one
            count -= len(one)
        found = np.array(found, complex)
        return found if period is None else np.exp(found * period)

    poles = roots(rng.integers(1, 6), 0.2)
    zeros = roots(rng.integers(0, len(poles)), 0.25)[: len(poles)]
    zeros = np.array([z for z in zeros if np.abs(poles - z).min() > 1e-4], complex)
    middle = 1j if period is None else np.exp(1j * period)
    size = abs(np.prod(middle - zeros) / np.prod(middle - poles))
    return zpk(zeros, poles, 10 ** rng.uniform(-1, 1) / size, period)


@pytest.mark.parametrize("period", [None, 0.02])
def test_stable_range_of_gain_agrees_with_closed_loop_poles(period):
    rng = np.random.default_rng(54)
    checked = 0
    for _ in range(150):
        system = random_loop(rng, period)
        found = margins(system)
        nyquist(system)  # 圈數和閉迴路的極點不一致時會丟出錯誤
        if found.closed_loop is not Stability.STABLE:
            continue
        low, high = found.lowest_gain, found.gain_margin
        inside = [math.sqrt(max(low, 1e-3) * min(high, 1e3))] if low < 1e3 and high > 1e-3 else []
        inside += [low * 1.001] if low else []
        inside += [high * 0.999] if high < 1e6 else []
        for factor in inside:
            assert feedback(series(factor, system)).stability is not Stability.UNSTABLE
            checked += 1
        for edge in (low, high):
            if 0 < edge < 1e6:
                # 界線上有閉迴路的極點剛好在虛軸（單位圓）上
                at = next(g.frequency for g in found.gains if g.factor == edge)
                if math.isfinite(at):
                    point = 1j * at if period is None else np.exp(1j * at * period)
                    assert abs(1 + edge * system.evaluate(point)[0, 0]) < 1e-6
    assert checked > 80


@pytest.mark.parametrize("period", [None, 0.02])
def test_margins_agree_with_python_control(period):
    # python-control 的離散系統以係數計算，交越處的倍率和 1 相差可達 1%；準確度由下一項測試確認。
    room = 1e-4 if period is None else 0.02
    rng = np.random.default_rng(7)
    compared = 0
    for _ in range(60):
        system = random_loop(rng, period)
        found = margins(system)
        if found.closed_loop is not Stability.STABLE or np.any(np.abs(system.poles) == 1):
            continue
        other = control.tf(system.numerator, system.denominator, period or 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gains, phases, _, at_gain, at_phase, _ = control.stability_margins(other, returnall=True)
        for w, factor in zip(at_gain, gains, strict=True):
            if 1e-4 < w < 1e4 and 0 < factor < 1e6:
                near = min(found.gains, key=lambda g: abs(g.frequency - w))
                assert near.frequency == pytest.approx(w, rel=room)
                assert near.factor == pytest.approx(factor, rel=room)
                compared += 1
        for w, phase in zip(at_phase, phases, strict=True):
            near = min(found.phases, key=lambda p: abs(p.frequency - w))
            assert near.frequency == pytest.approx(w, rel=room)
            assert (near.margin - phase + 180) % 360 == pytest.approx(180, abs=100 * room)
            compared += 1
    assert compared > 20


@pytest.mark.parametrize("period", [None, 0.02])
def test_crossings_satisfy_their_definition(period):
    rng = np.random.default_rng(11)
    for _ in range(100):
        system = random_loop(rng, period)
        found = margins(system)
        where = [(p.frequency, 1.0) for p in found.phases]
        where += [(g.frequency, g.factor) for g in found.gains if 0 < g.frequency < math.inf]
        for w, factor in where:
            point = 1j * w if period is None else np.exp(1j * w * period)
            value = factor * system.evaluate(point)[0, 0]
            # 倍率與相位的容許誤差隨附近的變化率放大
            assert abs(value) == pytest.approx(1, abs=1e-7)
            if factor != 1:
                assert abs(value + 1) < 1e-7


def test_result_does_not_depend_on_units_of_the_states():
    rng = np.random.default_rng(3)
    for _ in range(20):
        system = random_loop(rng, None)
        size = 10 ** rng.uniform(-4, 4, system.order)
        other = state_space(
            system.a * size / size[:, None], system.b / size[:, None], system.c * size, system.d
        )
        one, two = margins(system), margins(other)
        assert one.distance == pytest.approx(two.distance, rel=1e-5, abs=1e-9)
        assert one.phase_margin == pytest.approx(two.phase_margin, rel=1e-5, abs=1e-5)
        assert one.lowest_gain == pytest.approx(two.lowest_gain, rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("period", [0.01, 0.003])
def test_fast_sampled_double_integrator(period):
    # 質量的位置控制，由矩陣建立：兩個 z = 1 的極點附近還有一個極點
    system = zpk([1 - period], [1, 1, 1 - 10 * period], 3 * period**2, period)
    matrices = state_space(system.a, system.b, system.c, system.d, period)
    one, two = margins(system), margins(matrices)
    assert one.phase_margin == pytest.approx(two.phase_margin, rel=1e-5)
    assert one.gain_margin == pytest.approx(two.gain_margin, rel=1e-5)
    assert matrices.steady_gain[0, 0] == math.inf


# --- 錯誤的輸入 ---

G = tf([1], [1, 1])
MANY = state_space(-1, [[1, 2]], 1)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: margins(MANY), "2 個輸入"),
        (lambda: nyquist(MANY), "2 個輸入"),
        (lambda: bandwidth(MANY), "2 個輸入"),
        (lambda: frequency_response(MANY), "2 個輸入"),
        (lambda: margins(3), "不是線性系統"),
        (lambda: margins(tf([-1, 1], [1, 1])), "代數迴路"),
        (lambda: frequency_response(G, [-1]), "負值"),
        (lambda: frequency_response(G, [math.nan]), "有限"),
        (lambda: frequency_response(G, []), "有限"),
        (lambda: frequency_response(G, "1"), "有限"),
        (lambda: frequency_response(G, [[1]]), "一維"),
        (lambda: frequency_response(G, np.ones(1_000_001)), "超過上限"),
        (lambda: frequency_response(tf([1], [1, 0]), [0]), "剛好是極點"),
        (lambda: frequency_response(tf([1], [1, 0, 4]), [1, 2]), "是極點"),
        (lambda: frequency_response(tf([1], [1, 0], 0.1), [32]), "取樣頻率的一半"),
        (lambda: bandwidth(tf([1], [1, 0])), "臨界"),
        (lambda: bandwidth(tf([1], [1, -1])), "不穩定"),
        (lambda: bandwidth(tf([1, 0], [1, 1])), "穩態的倍率是 0"),
        (lambda: bandwidth(tf([0], [1, 1])), "穩態的倍率是 0"),
        (lambda: bandwidth(G, 1), "不合規定"),
        (lambda: bandwidth(G, "x"), "不是數字"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_no_loop_gain_has_no_limits():
    found = margins(tf([0], [1, 1]))
    assert (found.gains, found.phases, found.distance) == ((), (), 1)
    assert nyquist(tf([0], [1, 1])).encirclements == 0


def test_automatic_frequencies_when_everything_changes_above_half_the_rate():
    system = transfer_function([1], [1, -math.exp(-100)], 0.01)
    found = frequency_response(system)
    assert len(found.frequency) >= 50 and found.frequency[-1] == pytest.approx(math.pi / 0.01)
    assert found.magnitude == pytest.approx(1)


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 頻域分析\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output


def test_fast_sampling_with_a_delay_still_finds_every_crossing():
    """延遲是 z = 0 的極點，沒有對應的頻率；交越遠高於受控體的頻率時也要找到。"""
    h, a = 0.01, math.exp(-0.0001)
    for gain in (2000.0, 5000.0):
        numerator, denominator = [gain * (1 - a)], np.polymul([1, 0, 0, 0, 0, 0], [1, -a])
        found = margins(tf(numerator, denominator, h))
        # 相位交越以 python-control 比對
        expected, _, at, _ = control.margin(control.tf(numerator, denominator, h))
        near = np.argmin([abs(g.frequency - at) for g in found.gains])
        assert found.gains[near].frequency == pytest.approx(at, rel=1e-6)
        assert found.gains[near].factor == pytest.approx(expected, rel=1e-6)
        shown = frequency_response(tf(numerator, denominator, h)).frequency
        assert shown[-1] == pytest.approx(math.pi / h)  # 圖包含全部的交越
        # 倍率是 1 的頻率由 |1 - a e^(-jwh)| 直接求得
        cosine = (1 + a**2 - numerator[0] ** 2) / (2 * a)
        w = math.acos(cosine) / h
        phase = -5 * w * h - np.angle(np.exp(1j * w * h) - a)
        assert found.phases[0].frequency == pytest.approx(w, rel=1e-9)
        assert found.phases[0].margin == pytest.approx(180 + math.degrees(phase), abs=1e-6)


def test_slow_pole_with_fast_sampling():
    """z = 0.999：|e^(jx) - 0.999| = 1 時 cos x = 0.999 / 2。"""
    found = margins(tf([1], [1, -0.999], 0.01))
    x = math.acos(0.999 / 2)
    phase = 180 - math.degrees(np.angle(np.exp(1j * x) - 0.999))
    assert found.phase_margin == pytest.approx(phase, abs=1e-9)
    assert found.gain_margin == pytest.approx(1.999, rel=1e-9)  # z = -1
