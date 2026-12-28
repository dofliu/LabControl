"""系統的組合、可控制性、可觀測性與最小實現：和手算、python-control 及已知的構造比對。"""

import math
from fractions import Fraction
from pathlib import Path

import control
import numpy as np
import pytest
import scipy.linalg

from labcontrol.analysis.interconnection import (
    feedback,
    minimal,
    parallel,
    series,
    structure,
)
from labcontrol.analysis.systems import (
    LinearSystemError,
    Stability,
    state_space,
    transfer_function,
    zero_pole_gain,
)

tf = transfer_function


def polynomials(system):
    """分子與分母，分母的最高次係數是 1。"""
    numerator, denominator = system.as_transfer_function()
    return numerator / denominator[0], denominator / denominator[0]


def same(system, numerator, denominator, tolerance=1e-12):
    found = polynomials(system)
    top = np.trim_zeros(np.where(np.abs(found[0]) < tolerance, 0, found[0]), "f")
    assert np.allclose(top, numerator, rtol=tolerance, atol=tolerance)
    assert np.allclose(found[1], denominator, rtol=tolerance, atol=tolerance)


def poles(modes):
    return [(complex(np.round(m.pole, 6)), m.count) for m in modes]


def orthogonal(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


# --- 手算 ---


def test_combinations_of_first_order_systems():
    g, h = tf([2], [1, 1]), tf([3], [1, 4])
    same(series(g, h), [6], [1, 5, 4])
    same(parallel(g, h), [5, 11], [1, 5, 4])  # 2(s+4) + 3(s+1)
    same(parallel(g, series(h, -1)), [-1, 5], [1, 5, 4])
    same(feedback(g, h), [2, 8], [1, 5, 10])  # 2(s+4) / ((s+1)(s+4) + 6)
    same(feedback(g, h, sign=1), [2, 8], [1, 5, -2])
    same(feedback(g), [2], [1, 3])
    same(feedback(g, 4), [2], [1, 9])
    same(feedback(series(10, g)), [20], [1, 21])


def test_states_keep_their_order_and_meaning():
    g, h = state_space(-1, 2, 3, 4), state_space(-5, 6, 7, 8)
    both = series(g, h)  # x2' = -5 x2 + 6 (3 x1 + 4 u)，y = 7 x2 + 8 (3 x1 + 4 u)
    assert both.a.tolist() == [[-1, 0], [18, -5]] and both.b.tolist() == [[2], [24]]
    assert both.c.tolist() == [[24, 7]] and both.d.tolist() == [[32]]
    side = parallel(g, h)
    assert side.a.tolist() == [[-1, 0], [0, -5]] and side.b.tolist() == [[2], [6]]
    assert side.c.tolist() == [[3, 7]] and side.d.tolist() == [[12]]


def test_direct_paths_in_both_directions():
    # u = r - 8 (4 u + 3 x1) - 7 x2，因此 33 u = r - 24 x1 - 7 x2
    loop = feedback(state_space(-1, 2, 3, 4), state_space(-5, 6, 7, 8))
    assert np.allclose(loop.a, [[-1 - 48 / 33, -14 / 33], [6 * 3 / 33, -5 - 6 * 28 / 33]])
    assert np.allclose(loop.b, [[2 / 33], [24 / 33]])
    assert np.allclose(loop.c, [[3 / 33, -28 / 33]]) and np.allclose(loop.d, 4 / 33)


def test_series_of_several_systems_with_different_numbers_of_signals():
    split = state_space(-1, 1, [[1], [2]])
    whole = series(split, [[0, 1], [1, 0]], [[1, 10]], 3)  # 3 (2 + 10) / (s + 1)
    assert (whole.inputs, whole.outputs, whole.order) == (1, 1, 1)
    same(whole, [36], [1, 1])
    assert series(split, 2).outputs == 2 and series(2, split).inputs == 1
    wide = state_space(-1, [[1, 2]], 1)
    assert series(2, wide).b.tolist() == [[2, 4]]
    assert parallel(split, [[1], [1]]).d.tolist() == [[1], [1]]


def test_combination_of_gains_only():
    assert series(2, 3).evaluate(0) == 6 and parallel(2, 3).evaluate(0) == 5
    assert feedback(4, 1).evaluate(0) == pytest.approx(0.8)
    assert series(5.0).order == 0


def test_gains_can_be_used_with_discrete_systems():
    g = tf([1], [1, -0.5], 0.1)
    for system in (series(2, g), series(g, 2), parallel(tf([2], [1]), g), feedback(g, 0.3)):
        assert system.sample_time == 0.1
    same(feedback(g, 0.3), [1], [1, -0.2])
    timed = tf([2], [1], 0.1)
    assert series(timed, 3).sample_time == 0.1


# --- 和 python-control 比對 ---


def random_system(rng, period, signals):
    n = int(rng.integers(1, 4))
    a = rng.normal(size=(n, n)) * 10 ** rng.uniform(-1, 1)
    if period:
        a *= rng.uniform(0.5, 1.1) / np.abs(np.linalg.eigvals(a)).max()
    d = rng.normal(size=(signals, signals)) * (rng.random() < 0.5)
    b, c = rng.normal(size=(n, signals)), rng.normal(size=(signals, n))
    return state_space(a, b, c, d, period), control.ss(a, b, c, d, period or 0)


@pytest.mark.parametrize("period", [None, 0.1])
def test_random_combinations_against_python_control(period):
    rng = np.random.default_rng(11)
    w = np.geomspace(0.01, 30, 9)
    points = np.exp(1j * w * period) if period else 1j * w
    for _ in range(100):
        signals = int(rng.integers(1, 4))
        (g, g2), (h, h2) = (random_system(rng, period, signals) for _ in range(2))
        for ours, theirs in (
            (series(g, h), h2 * g2),
            (parallel(g, h), g2 + h2),
            (feedback(g, h), control.feedback(g2, h2)),
            (feedback(g, h, 1), control.feedback(g2, h2, 1)),
        ):
            wanted = np.array([theirs(p, squeeze=False) for p in points])
            assert ours.order == g.order + h.order
            assert np.allclose(
                ours.evaluate(points), wanted, rtol=1e-7, atol=1e-9 * abs(wanted).max()
            )


# --- 可控制性、可觀測性與最小實現 ---


@pytest.mark.parametrize("change", [False, True])
def test_unstable_cancellation_is_hidden_but_not_forgotten(change):
    plant, controller = tf([1], [1, -1]), tf([1, -1], [1, 2])
    for order, side in (((controller, plant), 0), ((plant, controller), 1)):
        system = series(*order)
        if change:
            t = np.array([[1.0, 2], [0.3, -1]])
            back = np.linalg.inv(t)
            system = state_space(t @ system.a @ back, t @ system.b, system.c @ back)
        found = structure(system)
        # 控制器在前時，零點使輸入無法激發；控制器在後時，零點使輸出看不到。
        assert (found.controllable, found.observable) == (side == 1, side == 0)
        assert (found.stabilizable, found.detectable) == (side == 1, side == 0)
        assert poles(found.uncontrollable + found.unobservable) == [(1, 1)]
        result = minimal(system)
        assert poles((result.uncontrollable, result.unobservable)[side]) == [(1, 1)]
        same(result.system, [1], [1, 2])
        assert result.system.stable and system.stability is Stability.UNSTABLE
        assert any("不能以移除後的系統判斷穩定性" in note for note in result.notes)
        assert any("不會自行衰減" in note for note in found.notes)
    loop = feedback(series(controller, plant))
    assert loop.stability is Stability.UNSTABLE
    same(minimal(loop).system, [1], [1, 3])


def test_stable_cancellation_has_no_warning():
    system = tf(np.poly([-1, -4]), np.poly([-1, -2, -3]))
    found, result = structure(system), minimal(system)
    assert not found.controllable and found.stabilizable and found.observable
    assert len(found.notes) == 1 and "不會自行衰減" not in found.notes[0]
    assert len(result.notes) == 1 and "不再對應原本的物理量" in result.notes[0]
    same(result.system, [1, 4], np.poly([-2, -3]))
    assert result.difference == 0


@pytest.mark.parametrize(
    ("system", "removed", "order"),
    [
        (tf(np.poly([-1, -1]), np.poly([-1, -1, -1])), [(-1, 2)], 1),
        (series(tf([1], np.poly([-1] * 4)), tf(np.poly([-1] * 3), np.poly([-2] * 3))),
         [(-1, 3)], 4),
        (series(tf([1, 0, 4], [1, 3, 2]), tf([1], [1, 0, 4])), [(-2j, 1), (2j, 1)], 2),
        (series(tf([1], [1, 0, 0]), tf([1, 0], [1, 1])), [(0, 1)], 2),
        (parallel(tf([1], [1, 1]), tf([2], [1, 1])), [(-1, 1)], 1),
        (state_space(np.zeros((2, 2)), [1, 2], np.eye(2)), [(0, 1)], 1),
        (state_space(np.diag([-1.0, -2]), [1, 0], [0, 1]), [(-2, 1), (-1, 1)], 0),
        (zero_pole_gain([0.5], [0.5, 0.2, 0], 1, 0.1), [(0.5, 1)], 2),
    ],
)  # fmt: skip
def test_removed_poles(system, removed, order):
    result = minimal(system)
    assert poles(result.removed) == removed and result.system.order == order
    points = 0.7 + 0.4j, 3.0
    assert np.allclose(result.system.evaluate(points), system.evaluate(points), rtol=1e-10)
    assert minimal(result.system).system is result.system


def test_difference_of_the_same_system_is_nothing():
    g = tf([1], [1, 1.2, 4])
    result = minimal(parallel(g, series(g, -1), 3))
    assert result.system.order == 0 and result.system.evaluate(1j) == 3
    # 不能控制與看不到的各有一對相同的極點，說明中只列一次
    assert result.notes[0].startswith("移除極點 -0.6 ± 1.90788j；")
    assert result.system.steady_gain == 3 and result.system.stable
    numerator, denominator = result.system.as_transfer_function()
    assert numerator.tolist() == [3] and denominator.tolist() == [1]


def test_nothing_to_remove_keeps_the_system():
    for system in (tf([1], [1, 3, 2]), tf([3], [2]),
                   state_space(np.zeros((2, 2)), np.eye(2), np.eye(2)),
                   # 快慢與大小相差懸殊，但每一部分都有影響
                   state_space(np.diag([-1e-3, -1e9]), [1, 1e9], [1, 1]),
                   series(tf([1], [1, 0]), tf([1], [1e-9, 1])),
                   state_space(np.diag([-1.0, -2]), [1, 1e-9], [1, 1e9])):  # fmt: skip
        result, found = minimal(system), structure(system)
        assert result.system is system and result.removed == () == result.notes
        assert found.controllable and found.observable and found.notes == ()


@pytest.mark.parametrize("pole", [-2, 0])
def test_rounding_left_in_one_matrix_is_not_an_effect(pole):
    system = state_space(np.diag([-1.0, pole]), [1, 1], [1, 1e-14])
    assert structure(system).controllable and not structure(system).observable
    assert poles(minimal(system).unobservable) == [(pole, 1)]


@pytest.mark.parametrize("period", [None, 0.1])
def test_random_systems_with_known_hidden_parts(period):
    """在最小的系統加上已知個數的不可控制與不可觀測的部分，再換成另一組狀態與懸殊的單位。"""
    rng = np.random.default_rng(4)
    for _ in range(150):
        signals = int(rng.integers(1, 4))
        core, _ = random_system(rng, period, signals)
        n, hidden, unseen = core.order, *(int(v) for v in rng.integers(0, 4, 2))
        corner = scipy.linalg.block_diag(
            core.a, *(np.triu(rng.normal(size=(k, k))) * (0.4 if period else 1)
                      for k in (hidden, unseen))
        )[: n + hidden + unseen, : n + hidden + unseen]  # fmt: skip
        corner[:n, n : n + hidden] = rng.normal(size=(n, hidden))
        corner[n + hidden :, :n] = rng.normal(size=(unseen, n))
        b = np.vstack([core.b, np.zeros((hidden, signals)), rng.normal(size=(unseen, signals))])
        c = np.hstack([core.c, rng.normal(size=(signals, hidden)), np.zeros((signals, unseen))])
        q, units = orthogonal(rng, len(corner)), 10 ** rng.uniform(-3, 3, len(corner))
        system = state_space(
            q @ corner @ q.T * units[:, None] / units, q @ b * units[:, None], c @ q.T / units,
            core.d, period,
        )  # fmt: skip
        found, result = structure(system), minimal(system)
        assert sum(m.count for m in found.uncontrollable) == hidden
        assert sum(m.count for m in found.unobservable) == unseen
        assert result.system.order == n and result.difference < 1e-6
        points = [0.3 + 1j, 2.0]
        wanted = core.evaluate(points)
        assert np.allclose(result.system.evaluate(points), wanted, atol=1e-8 * abs(wanted).max())


def exact_rank(matrix):
    rows, rank = [[Fraction(int(v)) for v in row] for row in matrix], 0
    for column in range(len(rows[0])):
        pivot = next((r for r in rows[rank:] if r[column]), None)
        if pivot is None:
            continue
        rows.remove(pivot)
        rows = [[x - y * r[column] / pivot[column] for x, y in zip(r, pivot, strict=True)]
                if i >= rank else r for i, r in enumerate(rows)]  # fmt: skip
        rows.insert(rank, pivot)
        rank += 1
    return rank


def test_rank_agrees_with_the_controllability_matrix():
    # 整數矩陣的秩由 [B, AB, A²B] 以有理數計算，沒有捨入誤差。
    rng = np.random.default_rng(9)
    seen = set()
    for _ in range(150):
        a, b = rng.integers(-1, 2, (3, 3)), rng.integers(-1, 2, (3, 1))
        exact = exact_rank(np.hstack([b, a @ b, a @ a @ b]))
        lost = sum(m.count for m in structure(state_space(a, b, [1, 0, 0])).uncontrollable)
        lost2 = sum(m.count for m in structure(state_space(a.T, [1, 0, 0], b.T)).unobservable)
        assert lost == lost2 == 3 - exact
        seen.add(exact)
    assert seen == {0, 1, 2, 3}


# --- 接近相消 ---


def test_near_cancellation_is_removed_only_when_allowed():
    system = tf([1, 1.001], np.poly([-1, -2]))
    assert minimal(system).system is system
    result = minimal(system, 0.01)
    assert result.system.order == 1 and poles(result.removed) == [(-1, 1)]
    # 頻率是 0 時相差最大，不超過零點移動的比例
    assert 1e-6 < result.difference <= 1.1e-3
    points = 1j * np.geomspace(0.01, 100, 50)
    change = np.abs(result.system.evaluate(points) / system.evaluate(points) - 1).max()
    assert change == pytest.approx(result.difference, rel=0.05)
    assert "接近相消" in result.notes[-1]
    assert minimal(system, 1e-5).system is system


def test_only_the_allowed_part_of_several_near_cancellations_is_removed():
    # 第一組改變 0.1%，第二組改變 2.5%
    system = tf(np.poly([-1.001, -20.5]), np.poly([-1, -20, -300]))
    result = minimal(system, 0.005)
    assert poles(result.removed) == [(-1, 1)] and result.difference < 0.005
    assert poles(minimal(system, 0.05).removed) == [(-20, 1), (-1, 1)]


@pytest.mark.parametrize(
    "system",
    [tf([1, -1.001], np.poly([1, -2])), tf([1, 1e-4], [1, 1, 0]),
     tf([1, -1.001], [1, -1.2, 0.2], 1)],
)  # fmt: skip
def test_near_cancellation_that_does_not_decay_is_kept(system):
    assert minimal(system, 0.1).system is system


# --- 拒絕 ---

G = tf([1], [1, 1])
D = tf([1], [1, -0.5], 0.1)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: feedback(tf([1, 1], [1, 2]), -1), "代數迴路"),
        (lambda: feedback(1, 1, sign=1), "代數迴路"),
        (lambda: feedback(tf([1, 0], [1, 1]), 1 + 1e-12, sign=1), "代數迴路"),
        (lambda: feedback(state_space(-1, [[1, 1]], 1)), "2 個輸入、1 個輸出，不能以一個數字回授"),
        (lambda: feedback(G, [[1, 2]]), "應為 1 個輸入、1 個輸出"),
        (lambda: feedback(G, G, 2), "正負號是 2"),
        (lambda: feedback(G, G, True), "正負號是 True"),
        (lambda: series(state_space(-1, 1, [[1], [1]]), G), "第 2 個系統有 1 個輸入，前一個有 2"),
        (lambda: series(G, D), "連續與取樣週期 0.1 秒"),
        (lambda: feedback(D, tf([1], [1, 0], 0.2)), "取樣週期 0.1 秒與取樣週期 0.2 秒"),
        (lambda: series(G, tf([1], [1], 0.1)), "時間不同"),
        (lambda: parallel(G, [[1, 2]]), "第 2 個系統有 2 個輸入、1 個輸出"),
        (lambda: parallel(1, state_space(-np.eye(2), np.eye(2), np.eye(2))), "第 1 個是一個數字"),
        (lambda: series(), "沒有指定系統"),
        (lambda: parallel(), "沒有指定系統"),
        (lambda: series([1, 2]), "不是數字或矩陣"),
        (lambda: series("x"), "不是實數"),
        (lambda: series(math.nan), "NaN"),
        (lambda: series(*[tf([1], np.ones(35))] * 3), "102 個狀態，超過上限"),
        (lambda: series(1e200, 1e200), "範圍"),
        (lambda: feedback(1e200, 1e200), "範圍"),
        (lambda: minimal(G, 0), "允許的變化 0 不合規定"),
        (lambda: minimal(G, 1), "允許的變化 1 不合規定"),
        (lambda: minimal(G, [0.1]), "不合規定"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_loop_with_signals_in_very_different_units_is_accepted():
    # 兩個輸入的單位相差 10⁸ 倍；迴路的倍率和單位無關。
    d = np.array([[0.0, 1e8], [1e-8, 0]])
    loop = feedback(state_space(-np.eye(2), np.eye(2), np.zeros((2, 2)), d), 0.5)
    assert np.allclose(loop.d, d @ np.linalg.inv(np.eye(2) + 0.5 * d), rtol=1e-12)


def test_results_can_not_be_changed():
    system = series(G, tf([1, 1], [1, 2]))
    for one in (system, minimal(system).system):
        for array in (one.a, one.b, one.c, one.d):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 1


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 系統的組合\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
