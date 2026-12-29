"""根軌跡：和手算的分離點、Routh 準則、高階多項式的已知根及 python-control 比對。"""

import math
import warnings
from pathlib import Path

import control
import numpy as np
import pytest

from labcontrol.analysis.frequency import margins
from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.rootlocus import root_locus
from labcontrol.analysis.systems import (
    LinearSystemError,
    Stability,
    state_space,
    transfer_function,
    zero_pole_gain,
)

tf = transfer_function
zpk = zero_pole_gain
THIRD = tf([1], [1, 3, 2, 0])  # 1 / (s (s + 1) (s + 2))


def same(found, wanted, tolerance=1e-9):
    """兩組極點不論順序是否相同。"""
    rest = list(np.asarray(wanted, complex))
    assert len(found) == len(rest)
    for value in found:
        nearest = int(np.abs(np.array(rest) - value).argmin())
        assert abs(rest[nearest] - value) <= tolerance * max(1, abs(value))
        rest.pop(nearest)


# --- 和手算比對 ---


def test_third_order_locus_matches_hand_calculation():
    found = root_locus(THIRD)
    (point,) = found.breakpoints
    # 3 s² + 6 s + 2 = 0；另一個根 -1.577 的增益是負值
    assert point.point == pytest.approx(-1 + 1 / math.sqrt(3), rel=1e-13)
    assert point.gain == pytest.approx(2 / (3 * math.sqrt(3)), rel=1e-13)
    assert point.count == 2
    (crossing,) = found.crossings  # Routh：3 × 2 = K
    assert crossing.gain == pytest.approx(6, rel=1e-13)
    assert crossing.point == pytest.approx(1j * math.sqrt(2), rel=1e-13)
    assert crossing.frequency == pytest.approx(math.sqrt(2), rel=1e-13)
    assert found.stable_gains == ((0, crossing.gain),)
    assert found.center == pytest.approx(-1)
    assert found.asymptotes == pytest.approx((-60, 60, 180))
    assert found.fixed == () and found.notes == ()


@pytest.mark.parametrize(
    ("system", "wanted"),
    [
        # s (s + 4) (s² + 4 s + 20)：以 u = (s + 2)² 計算，另有一對複數的分離點
        (tf([1], np.polymul([1, 4, 0], [1, 4, 20])), [(-2, 64, 2), (-2 + 6**0.5 * 1j, 100, 2)]),
        # 分離後的軌跡是以零點為圓心、半徑 √2 的圓
        (zpk([-2], [0, -1], 1), [(-2 + 2**0.5, 3 - 8**0.5, 2), (-2 - 2**0.5, 3 + 8**0.5, 2)]),
        (zpk([-1], [0, 0, -9], 1), [(-3, 27, 3)]),  # 三個極點同時相遇
        (tf([1], np.polymul([1, 2, 0], [1, 2, 2])), [(-1, 1, 4)]),  # ((s + 1)² )² = 1 - K
        (tf([1], [1, 0, -1]), [(0, 1, 2)]),
        (tf([1], [1, 3, 3, 1]), []),  # 增益是 0 時就重複的不列入
        (tf([1], [1, 1]), []),
        (tf([1], [1, -0.5, 0], 0.1), [(0.25, 0.0625, 2)]),
        # 倍率是負值：1 + K (1 - s) / ((s + 1) (s + 2))
        (zpk([1], [-1, -2], -1), [(1 - 6**0.5, 5 - 24**0.5, 2), (1 + 6**0.5, 5 + 24**0.5, 2)]),
    ],
)
def test_breakpoints(system, wanted):
    found = root_locus(system).breakpoints
    assert [b.count for b in found] == [w[2] for w in wanted]
    for one, (point, gain, _) in zip(found, wanted, strict=True):
        assert one.point == pytest.approx(point, abs=1e-9)
        assert one.gain == pytest.approx(gain, rel=1e-10)


@pytest.mark.parametrize("d", [1e-4, 1e-6])
def test_almost_coinciding_breakpoints_stay_separate(d):
    """(s + 1) / (s² (s + 9 + d))：d > 0 時三重的分離點分成兩個。"""
    found = root_locus(zpk([-1], [0, 0, -9 - d], 1)).breakpoints
    # 2 s² + (12 + d) s + 2 (9 + d) = 0
    assert [b.point.real for b in found] == pytest.approx(
        [(-12 - d + sign * math.sqrt(8 * d + d * d)) / 4 for sign in (1, -1)], rel=1e-9
    )
    assert [b.count for b in found] == [2, 2]


@pytest.mark.parametrize("scale", [1e-15, 1, 1e15])
def test_routh_limit_of_a_general_third_order_system(scale):
    # s³ + a s² + b s + K：臨界增益 a b，頻率 √b；增益的單位不影響結果
    for a, b in ((3, 2), (0.01, 50), (400, 0.03)):
        (crossing,) = root_locus(tf([scale], [1, a, b, 0])).crossings
        assert crossing.gain * scale == pytest.approx(a * b, rel=1e-10)
        assert crossing.frequency == pytest.approx(math.sqrt(b), rel=1e-10)


def test_stable_only_between_two_gains():
    # s³ + 3 s² + (K - 4) s + K，由 Routh：3 (K - 4) > K
    found = root_locus(tf([1, 1], [1, 3, -4, 0]))
    assert found.stable_gains == ((pytest.approx(6, rel=1e-12), math.inf),)
    assert "低於 6 時不穩定" in found.notes[0]
    # 離散：(z - 1.1)(z - 0.2) + K 在 z = 1 與 |z| = 1 之間
    found = root_locus(tf([1], np.poly([1.1, 0.2]), 0.1))
    assert found.stable_gains == ((pytest.approx(0.08), pytest.approx(1 - 0.22)),)
    assert found.crossings[0].point == 1 and found.crossings[0].frequency == 0
    assert abs(found.crossings[1].point) == pytest.approx(1, rel=1e-14)


def test_discrete_crossing_at_half_the_sampling_frequency():
    # z - 0.5 + K：K = 1.5 時在 z = -1
    (crossing,) = root_locus(tf([1], [1, -0.5], 0.01)).crossings
    assert (crossing.point, crossing.frequency) == (-1, pytest.approx(100 * math.pi))
    assert crossing.gain == pytest.approx(1.5)


def test_direct_feedthrough_passes_through_infinity():
    # (1 - s) / (1 + s)：極點 (1 + K) / (K - 1)
    system = tf([-1, 1], [1, 1])
    found = root_locus(system)
    assert found.stable_gains == ((0, 1),)
    assert found.crossings[0].frequency == math.inf
    assert "代數迴路" in found.notes[0]
    row = found.poles[np.flatnonzero(found.gain == 1)[0]]
    assert np.isinf(row).all() and np.isinf(found.poles_at(1)).all()
    other = found.gain != 1
    gain = found.gain[other]
    assert np.allclose(found.poles[other, 0], (1 + gain) / (gain - 1), rtol=1e-9)
    # 離散：z = -0.5 / (1 - K)，K = 1 時經過無限遠，但穩定界線在 K = 0.5 與 1.5
    found = root_locus(tf([-1, 0], [1, 0.5], 0.1))
    assert np.isinf(found.poles[found.gain == 1]).all() and (found.gain == 1).any()
    assert np.ravel(found.stable_gains) == pytest.approx([0, 0.5, 1.5, math.inf])
    # 其餘的極點保持有限：s² + 3 s + 2 - K (s² - 1)，K = 1 時剩下 -1
    found = root_locus(tf([-1, 0, 1], [1, 3, 5]))
    row = found.poles_at(1)
    assert row[np.isfinite(row)] == pytest.approx([-2])  # 3 s + 6 = 0
    assert found.asymptotes == () and found.center is None


@pytest.mark.parametrize("size", [5, -5, 0.2, -0.2])
def test_pure_oscillators_never_become_stable(size):
    found = root_locus(tf([1], [1, 0, size]))
    assert found.stable_gains == ()
    assert "對稱於虛軸" in found.notes[0]
    assert all(c.frequency == 0 for c in found.crossings)
    assert len(found.crossings) == (size < 0)
    assert "單位圓" in root_locus(tf([1, 0], [1, -2, 1], 0.1)).notes[0]


def test_locus_without_a_stable_gain():
    found = root_locus(tf([1], [1, 1, 0, 0]))
    assert found.stable_gains == () and "沒有能使閉迴路穩定的增益" in found.notes[0]


# --- 曲線 ---


@pytest.mark.parametrize(
    "system",
    [
        THIRD,
        zpk([-2], [0, -1], 1),
        zpk([-2, -2], [0, 0, 0, -20], 50),
        zpk([-0.045 + 9j, -0.045 - 9j], [0, -0.05 + 10j, -0.05 - 10j], 3),
        tf([0.005, 0.005], [1, -2, 1], 0.1),
        zpk([], [0, -1, -1e5], 1e-8),
        tf([1], np.polymul([1, 2, 0], [1, 2, 2])),
    ],
)
def test_curves_satisfy_the_equation_and_are_continuous(system):
    found = root_locus(system)
    assert found.poles.shape == (len(found.gain), system.order)
    assert (np.diff(found.gain) > 0).all() and found.gain[0] == 0
    same(found.poles[0], system.poles, 1e-6)
    top, bottom = system.numerator, system.denominator
    for gain, row in zip(found.gain[1:], found.poles[1:], strict=True):
        value = np.polyval(bottom, row) + gain * np.polyval(top, row)
        size = np.polyval(np.abs(bottom), np.abs(row)) + gain * np.polyval(np.abs(top), np.abs(row))
        assert (np.abs(value) <= 1e-9 * size).all()
    # 相鄰兩點的移動量不超過和原點距離或整體範圍的一小部分
    special = [abs(b.point) for b in found.breakpoints]
    size = np.maximum(np.abs(found.poles[1:]), max(*np.abs(system.poles), *special))
    assert (np.abs(np.diff(found.poles, axis=0)) < 0.3 * size).all()
    for one in found.breakpoints:
        row = found.poles[found.gain == one.gain][0]
        assert np.count_nonzero(row == one.point) == one.count
    # 每個零點都有軌跡到達
    for zero in system.zeros:
        others = np.abs(system.poles - zero).min()
        assert np.abs(found.poles[-1] - zero).min() < 0.1 * others


def test_circular_part_of_the_locus():
    found = root_locus(zpk([-2], [0, -1], 1))
    curved = found.poles[np.abs(found.poles.imag) > 1e-6]
    upper = found.poles[:, found.poles.imag.max(axis=0) > 0][:, 0]
    upper = upper[upper.imag > 0]
    assert np.abs(np.diff(upper)).max() < 0.25 and len(upper) < 300
    assert np.allclose(np.abs(curved + 2), math.sqrt(2), rtol=1e-9)


def test_given_gains_keep_their_order_and_branches():
    gains = [5, 0, 0.1, 40]
    found = root_locus(THIRD, gains)
    assert found.gain.tolist() == gains
    for gain, row in zip(gains, found.poles, strict=True):
        same(row, np.roots([1, 3, 2, gain]), 1e-7)
    # 由 -2 開始的一條一直在實軸上，不論給定的增益相差多少
    (branch,) = np.flatnonzero(found.poles[1] == -2)
    assert (found.poles[:, branch].imag == 0).all()
    assert (np.diff(found.poles[[1, 2, 0, 3], branch].real) < 0).all()
    assert root_locus(THIRD, 0).poles.shape == (1, 3)
    assert len(root_locus(THIRD, gains).breakpoints) == 1


def test_poles_of_an_ill_scaled_realization_are_accurate():
    """B 與 C 很大時，直接求特徵值只有約 4 位有效數字。"""
    poles = np.array([-1 - 2j, -1 + 2j, -0.5 - 3.5j, -0.5 + 3.5j, 0.3 - 0.3j, 0.3 + 0.3j, 0.4])
    s = zpk([-1, -3], poles, 1)
    turn = np.linalg.qr(np.random.default_rng(3).normal(size=(7, 7)))[0]
    turned = state_space(turn @ s.a @ turn.T, turn @ s.b, s.c @ turn.T)
    exact = np.roots(np.polyadd(np.poly(poles), 1e8 * np.array([1, 4, 3])))
    same(root_locus(turned, [1e8]).poles_at(1e8), exact, 1e-8)


def test_high_order_poles_are_accurate():
    # ∏(s + k), k = 1…20，加上增益後的精確根以殘差確認
    poles = -np.arange(1, 21.0)
    found = root_locus(zpk([], poles, 1), [1e18])
    for value in found.poles_at(1e18):
        logs = np.log(value - poles).sum() - math.log(1e18)
        assert abs(np.exp(logs) + 1) < 1e-11


def test_real_poles_stay_exactly_real():
    found = root_locus(zpk([-0.045 + 9j, -0.045 - 9j], [0, -0.05 + 10j, -0.05 - 10j], 3))
    assert ((found.poles.imag == 0).sum(axis=1) == 1).all()


def test_direction_of_the_asymptotes():
    assert root_locus(zpk([1], [-1, -2], -1)).asymptotes == (0,)
    assert root_locus(zpk([], [-1, -2, -3], -1)).asymptotes == pytest.approx((-120, 0, 120))
    assert root_locus(zpk([-1], [0, 0, -9], 1)).asymptotes == pytest.approx((-90, 90))


# --- 相消的極點 ---


def test_cancelled_poles_do_not_move():
    found = root_locus(zpk([-3], [-3, 0, -1, -2], 1))
    assert found.fixed == (-3,) and found.poles.shape[1] == 3
    assert found.crossings[0].gain == pytest.approx(6, rel=1e-9)
    same(found.poles_at(1), [-3, *np.roots([1, 3, 2, 1])], 1e-8)
    assert "不隨增益移動" in found.notes[0] and found.stable_gains
    for fixed in (-1, -3, -9):
        found = root_locus(zpk([fixed], [fixed, 0, -5], 1))
        same(found.poles_at(4), [fixed, -1, -4], 1e-9)
    hidden = root_locus(zpk([1], [1, -2], 1))
    assert hidden.stable_gains == () and "任何增益都不能" in hidden.notes[1]


# --- 選擇位置 ---


def test_nearest_gives_the_gain_of_a_position():
    found = root_locus(THIRD)
    # 阻尼比 0.5：s = w (-1 + √3 j) / 2，手算得 w = 2/3，K = 28/27
    at = (-1 + math.sqrt(3) * 1j) / 3
    gain, pole = found.nearest(at)
    assert gain == pytest.approx(28 / 27, rel=1e-12) and pole == at
    gain, pole = found.nearest(at + 0.05)
    best = min(
        (np.abs(np.roots([1, 3, 2, k]) - at - 0.05).min(), k) for k in np.linspace(0.8, 1.3, 5001)
    )
    assert gain == pytest.approx(best[1], abs=2e-4)
    assert np.abs(found.poles_at(gain) - pole).min() < 1e-12
    assert found.nearest(5)[0] == 0  # 右側的實軸不在軌跡上，最近的是起點
    discrete = root_locus(tf([1], [1, -0.5, 0], 0.1))
    assert discrete.nearest(0.25 + 0.5j)[0] == pytest.approx(0.3125)


# --- 獨立比對 ---


def test_random_systems_agree_with_closed_loops():
    rng = np.random.default_rng(6)
    checked = stable = crossed = 0
    for _ in range(150):
        period = 0.1 if rng.random() < 0.4 else None

        def roots(count, period=period):
            found = []
            while len(found) < count:
                pair = count - len(found) > 1 and rng.random() < 0.5
                if period is None:
                    one = complex(-rng.normal(0.7, 1), rng.exponential(2) if pair else 0)
                else:
                    one = rng.uniform(0.1, 1.1) * np.exp(1j * rng.uniform(0.05, 3) * pair)
                found += [one, one.conjugate()] if pair else [one]
            return found

        n = int(rng.integers(1, 6))
        system = zpk(roots(int(rng.integers(0, n + 1))), roots(n), rng.choice([1, 9, -1]), period)
        found = root_locus(system)
        crossed += len(found.crossings)
        for gain in np.geomspace(found.gain[1], found.gain[-1], 7) * 1.01:
            closed = feedback(series(float(gain), system))
            if closed.stability is Stability.MARGINAL:
                continue
            assert any(low < gain < high for low, high in found.stable_gains) == closed.stable
            same(found.poles_at(gain), closed.poles, 1e-5)
            checked += 1
            stable += closed.stable
        for crossing in found.crossings:
            if np.isfinite(crossing.point):
                value = system.evaluate(crossing.point)[0, 0]
                assert crossing.gain * value == pytest.approx(-1, abs=1e-8)
        for one in found.breakpoints:  # 微分是 0，而且在軌跡上
            step = 1e-5 * np.abs(system.poles - one.point).min()
            values = system.evaluate([one.point - step, one.point, one.point + step])[:, 0, 0]
            assert one.gain * values[1] == pytest.approx(-1, abs=1e-7)
            slope = abs(values[2] - values[0]) / 2 / step
            assert slope * np.abs(system.poles - one.point).min() < 1e-5 * abs(values[1])
        if closed.stable:
            limits = margins(series(float(gain), system))
            upper = next(high for low, high in found.stable_gains if low < gain < high)
            assert limits.gain_margin * gain == pytest.approx(upper, rel=1e-6)
    assert checked > 900 and stable > 150 and crossed > 80


def test_no_breakpoint_on_the_real_axis_is_missed():
    """沿實軸計算 K = -1/L，每個極值都是分離點。"""
    rng = np.random.default_rng(8)
    seen = 0
    for _ in range(150):
        n = int(rng.integers(2, 7))
        poles = np.sort(rng.uniform(-9, 0, n))
        zeros = rng.uniform(-9, 0, int(rng.integers(0, n)))
        ends = np.sort([*poles, *zeros])
        if np.diff(ends).min() < 0.05:
            continue
        system = zpk(zeros, poles, 1)
        found = [b.point.real for b in root_locus(system).breakpoints if not b.point.imag]
        count = 0
        for low, high in zip([-200, *ends], ends, strict=False):
            x = np.linspace(low, high, 3003)[1:-1]
            gain = (-1 / system.evaluate(x)[:, 0, 0]).real
            if gain[0] > 0:
                turns = np.flatnonzero(np.diff(np.sign(np.diff(gain))))
                for i in turns:
                    assert min(abs(np.array(found) - x[i + 1])) < 2 * (x[1] - x[0])
                count += len(turns)
        assert count == len([f for f in found if f > -200])
        seen += count
    assert seen > 100


def test_poles_match_python_control():
    system = zpk([-2, -2], [0, 0, 0, -20], 50)
    gains = [0.1, 0.5, 3, 40]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = control.root_locus_map(
            control.tf(system.numerator, system.denominator), gains=gains
        ).loci
    for row, wanted in zip(root_locus(system, gains).poles, other, strict=True):
        same(row, wanted, 1e-7)


# --- 錯誤的輸入 ---


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: root_locus("s"), "不是線性系統"),
        (lambda: root_locus(state_space([[0]], [[1, 1]], [[1]])), "2 個輸入"),
        (lambda: root_locus(tf([2], [1])), "沒有會移動的極點"),
        (lambda: root_locus(zpk([-1], [-1], 2)), "沒有會移動的極點"),
        (lambda: root_locus(tf([0], [1, 1])), "和輸入無關"),
        (lambda: root_locus(THIRD, [1, -2]), "-2 是負值"),
        (lambda: root_locus(THIRD, []), "不是一維"),
        (lambda: root_locus(THIRD, "1"), "不是實數"),
        (lambda: root_locus(THIRD, [[1], [1, 2]]), "不是實數"),
        (lambda: root_locus(THIRD, [1, math.nan]), "NaN"),
        (lambda: root_locus(THIRD, np.ones(10_001)), "超過上限"),
        (lambda: root_locus(THIRD).poles_at(-1), "負值"),
        (lambda: root_locus(THIRD).nearest(math.inf), "不是有限的數字"),
        (lambda: root_locus(THIRD).nearest("a"), "不是有限的數字"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_results_cannot_be_changed():
    found = root_locus(THIRD)
    with pytest.raises(ValueError, match="read-only"):
        found.poles[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        found.gain[0] = 1


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 根軌跡\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output


def test_stable_gains_with_a_slow_plant_and_a_sampled_delay():
    """分別略低於與略高於界線，直接求特性多項式的根。"""
    a = math.exp(-0.0001)
    top, bottom = [1 - a], np.polymul([1, 0, 0, 0, 0, 0], [1, -a])
    ((low, high),) = root_locus(transfer_function(top, bottom, 0.01)).stable_gains
    assert low == 0 and math.isfinite(high)
    for k, stable in ((0.999 * high, True), (1.001 * high, False)):
        largest = np.abs(np.roots(np.polyadd(bottom, [k * top[0]]))).max()
        assert bool(largest < 1) is stable
