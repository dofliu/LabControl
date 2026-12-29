"""狀態回授：和手算的增益、解析解、python-control 及獨立積分的成本比對，並檢查做不到時的說明。"""

import math
from pathlib import Path

import control
import numpy as np
import pytest
import scipy.integrate
from scipy.optimize import linear_sum_assignment

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.statefeedback import lqr, place_poles
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    state_space,
    transfer_function,
)

G, CART, BALL, LENGTH = 9.81, 0.5, 0.2, 0.3


def double_integrator(c=(1, 0)):
    return state_space([[0, 1], [0, 0]], [0, 1], c)


def pendulum():
    """倒單擺在直立位置的線性化；狀態是位置、速度、角度、角速度，輸出是位置與角度。"""
    a = np.zeros((4, 4))
    a[0, 1] = a[2, 3] = 1
    a[1, 2], a[3, 2] = -BALL * G / CART, (CART + BALL) * G / CART / LENGTH
    return state_space(a, [0, 1 / CART, 0, -1 / CART / LENGTH], np.eye(4)[[0, 2]])


def farthest(found, wanted):
    """最佳配對之後，兩組極點最大的差距。"""
    gap = np.abs(np.asarray(found)[:, None] - np.asarray(wanted))
    return gap[linear_sum_assignment(gap)].max()


def random_plant(rng, inputs, discrete):
    n = int(rng.integers(1, 7))
    a = rng.normal(size=(n, n)) / (0.8 * math.sqrt(n) if discrete else 1)
    b, c = rng.normal(size=(n, inputs)), rng.normal(size=(1, n))
    return state_space(a, b, c, 0, 0.1 if discrete else None)


def random_poles(rng, count, discrete):
    poles = []
    while len(poles) < count:
        size = rng.uniform(0, 0.9) if discrete else 10 ** rng.uniform(-1, 1)
        if len(poles) < count - 1 and rng.random() < 0.5:
            angle = rng.uniform(0.1, 3) if discrete else rng.uniform(1.7, 3)
            poles += [size * np.exp(1j * angle), size * np.exp(-1j * angle)]
        else:
            poles.append(size if discrete else -size)
    return poles


# --- 極點配置 ---


def test_gain_of_double_integrator_matches_the_coefficients():
    """x'' = u，u = -k1 x - k2 x'：特徵多項式是 s² + k2 s + k1。"""
    found = place_poles(double_integrator(), [-2 + 3j, -2 - 3j])
    assert found.gain == pytest.approx(np.array([[13, 4]]), rel=1e-14)
    assert found.reference_gain == pytest.approx(np.array([[13]]), rel=1e-13)
    assert found.tracked == (0,) and found.notes == ()
    b, a = found.closed_loop.as_transfer_function()
    assert a == pytest.approx([1, 4, 13]) and b[-1] == pytest.approx(13)


def test_gain_of_discrete_double_integrator_matches_the_formula():
    """k1 = (1 + a1 + a2) / T²，k2 = (3 + a1 - a2) / (2 T)，特徵多項式是 z² + a1 z + a2。"""
    T, p, q = 0.1, 0.8, 0.5
    a1, a2 = -(p + q), p * q
    found = place_poles(discretize(double_integrator(), T).system, [p, q])
    wanted = [(1 + a1 + a2) / T**2, (3 + a1 - a2) / (2 * T)]
    assert found.gain[0] == pytest.approx(wanted, rel=1e-12)


def test_deadbeat_reaches_the_command_in_as_many_samples_as_states():
    found = place_poles(discretize(double_integrator(), 0.1).system, [0, 0])
    loop, x = found.closed_loop, np.zeros(2)
    for _ in range(2):
        x = loop.a @ x + loop.b[:, 0]
    assert x == pytest.approx([1, 0], abs=1e-12)


@pytest.mark.parametrize("poles", [[-4] * 4, [-1, -1, -5, -5], [-3 + 1j, -3 - 1j] * 2])
def test_repeated_poles_with_one_input(poles):
    found = place_poles(pendulum(), poles, tracked=0)
    k = control.acker(pendulum().a, pendulum().b, poles)
    assert found.gain == pytest.approx(np.asarray(k).reshape(1, 4), rel=1e-9)
    assert np.poly(found.poles) == pytest.approx(np.poly(poles).real, rel=1e-9)


def test_repeated_integrators_keep_all_digits():
    n = 12
    chain = state_space(np.eye(n, k=1), np.eye(n)[-1], np.eye(n)[0])
    found = place_poles(chain, [-1] * n)
    assert found.gain[0] == pytest.approx([math.comb(n, k) for k in range(n)], rel=1e-12)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("inputs", [1, 2, 3])
def test_random_plants_get_the_poles_and_follow_the_command(inputs, discrete):
    rng = np.random.default_rng(10 * inputs + discrete)
    for integral in (False, True) * 15:
        plant = random_plant(rng, inputs, discrete)
        poles = random_poles(rng, plant.order + integral, discrete)
        found = place_poles(plant, poles, tracked=0, integral=integral)
        a, b = plant.a, plant.b
        if integral:  # 另外組成含積分的矩陣
            step = 0.1 if discrete else 1.0
            a = np.block([[a, np.zeros((len(a), 1))], [-step * plant.c, np.eye(1) * discrete]])
            b = np.vstack([b, np.zeros((1, inputs))])
            closed = a - b @ np.hstack([found.gain, -found.integral_gain])
        else:
            closed = a - b @ found.gain
        assert farthest(np.linalg.eigvals(closed), poles) < 1e-4
        assert farthest(found.poles, poles) < 1e-4
        assert found.closed_loop.steady_gain == pytest.approx(np.eye(1), abs=1e-6)


def test_inputs_with_the_same_effect_are_treated_as_one():
    """兩個輸入的作用成比例：只有一個獨立的輸入，極點仍可重複。"""
    plant = state_space([[0, 1], [0, 0]], [[0, 0], [1, 2]], [1, 0])
    found = place_poles(plant, [-1, -1])
    assert plant.b @ found.gain == pytest.approx(np.array([[0, 0], [1, 2]]), abs=1e-13)
    # 每個輸入分擔相同的作用，和輸入使用的單位無關
    assert found.gain[0] == pytest.approx(2 * found.gain[1])
    three = state_space([[0, 1], [0, 0]], [[1, 0, 1], [0, 1, 1]], [1, 0])
    assert farthest(place_poles(three, [-1, -2]).poles, [-1, -2]) < 1e-9


def test_result_does_not_depend_on_the_units():
    size, unit = np.array([1e-6, 1e3, 1e8, 1e-3]), 1e7
    plain = pendulum()
    scaled = state_space(
        plain.a * size[:, None] / size, plain.b * size[:, None] * unit, plain.c / size
    )
    poles = [-2, -3, -4, -5]
    weight = np.array([10, 1, 100, 1])
    for one, other in (
        (place_poles(plain, poles, tracked=0), place_poles(scaled, poles, tracked=0)),
        (lqr(plain, weight, 0.1, tracked=0), lqr(scaled, weight / size**2, 0.1 * unit**2, 0)),
    ):
        assert other.gain * size * unit == pytest.approx(one.gain, rel=1e-8)
        assert other.reference_gain * unit == pytest.approx(one.reference_gain, rel=1e-8)


# --- LQR ---


@pytest.mark.parametrize("a, b, q, r", [(-1, 2, 3, 0.5), (4, 0.1, 1, 10), (0, 1, 1, 1)])
def test_first_order_lqr_matches_the_quadratic_formula(a, b, q, r):
    """2 a p - p² b² / r + q = 0 的正根。"""
    p = r * (a + math.sqrt(a * a + b * b * q / r)) / b**2
    found = lqr(state_space(a, b, 1), q, r)
    assert found.cost_matrix[0, 0] == pytest.approx(p, rel=1e-12)
    assert found.gain[0, 0] == pytest.approx(b * p / r, rel=1e-12)
    assert found.poles == pytest.approx([-math.sqrt(a * a + b * b * q / r)], rel=1e-12)


def test_first_order_discrete_lqr_matches_the_quadratic_formula():
    """p = a² p - (a b p)² / (r + b² p) + q，也就是 b² p² + (r - a² r - b² q) p - q r = 0。"""
    a, b, q, r = 1.2, 0.5, 2.0, 3.0
    p = max(np.roots([b * b, r - a * a * r - b * b * q, -q * r]))
    found = lqr(state_space(a, b, 1, 0, 0.1), q, r)
    assert found.cost_matrix[0, 0] == pytest.approx(p, rel=1e-12)
    assert found.gain[0, 0] == pytest.approx(a * b * p / (r + b * b * p), rel=1e-12)


@pytest.mark.parametrize("q1, q2, r", [(1, 1, 1), (4, 0, 9), (100, 3, 0.01)])
def test_double_integrator_lqr_matches_the_hand_calculation(q1, q2, r):
    """k1 = √(q1/r)，k2 = √(q2/r + 2 k1)，P = r [[k1 k2, k1], [k1, k2]]。"""
    k1 = math.sqrt(q1 / r)
    k2 = math.sqrt(q2 / r + 2 * k1)
    found = lqr(double_integrator(), [q1, q2], r)
    assert found.gain[0] == pytest.approx([k1, k2], rel=1e-11)
    assert found.cost_matrix == pytest.approx(r * np.array([[k1 * k2, k1], [k1, k2]]), rel=1e-11)


@pytest.mark.parametrize("discrete", [False, True])
def test_riccati_equation_is_satisfied_and_matches_python_control(discrete):
    rng = np.random.default_rng(5 + discrete)
    for _ in range(25):
        m = int(rng.integers(1, 4))
        plant = random_plant(rng, m, discrete)
        n = plant.order
        f, h = rng.normal(size=(n, n)), rng.normal(size=(m, m))
        q, r = f.T @ f, h.T @ h + 0.1 * np.eye(m)
        found = lqr(plant, q, r, tracked=0)
        a, b, p, k = plant.a, plant.b, found.cost_matrix, found.gain
        if discrete:
            s = r + b.T @ p @ b
            left = a.T @ p @ a - p - a.T @ p @ b @ np.linalg.solve(s, b.T @ p @ a) + q
            other = control.dlqr(a, b, q, r)[0]
        else:
            left = a.T @ p + p @ a - p @ b @ np.linalg.solve(r, b.T @ p) + q
            other = control.lqr(a, b, q, r)[0]
        size = np.linalg.norm(p) * (1 + np.linalg.norm(a)) ** 2 + np.linalg.norm(q)
        assert np.linalg.norm(left) < 1e-9 * size
        assert found.residual < 1e-9
        assert k == pytest.approx(np.asarray(other), rel=1e-6, abs=1e-8)


def test_cost_equals_independent_integration_and_is_the_smallest():
    plant, q, r = pendulum(), np.diag([10.0, 1, 100, 1]), 0.1
    found = lqr(plant, np.diag(q), r)
    start = np.array([0.1, 0, 0.05, 0])

    def cost(k):
        def slope(_, z):
            x, u = z[:4], -k @ z[:4]
            return [*(plant.a @ x + plant.b @ u), x @ q @ x + r * u @ u]

        return scipy.integrate.solve_ivp(
            slope, (0, 30), [*start, 0], rtol=1e-10, atol=1e-13, method="DOP853"
        ).y[-1, -1]

    best = cost(found.gain)
    assert found.cost(start) == pytest.approx(best, rel=1e-7)
    for i in range(4):
        for change in (0.97, 1.03):
            other = found.gain.copy()
            other[0, i] *= change
            assert cost(other) > best


def test_discrete_cost_equals_the_sum_with_integral():
    plant = discretize(pendulum(), 0.02).system
    found = lqr(plant, [10, 1, 100, 1], 0.1, tracked=0, integral_weight=20)
    x, xi, total = np.array([0.1, 0, 0.05, 0]), 0.0, 0.0
    start = x
    for _ in range(3000):
        u = -found.gain @ x + found.integral_gain[:, 0] * xi
        total += x @ (np.array([10, 1, 100, 1]) * x) + 20 * xi * xi + 0.1 * u @ u
        xi -= 0.02 * x[0]
        x = plant.a @ x + plant.b @ u
    assert found.cost(start) == pytest.approx(total, rel=1e-9)
    assert found.cost([*start, 0]) == found.cost(start)


def test_continuous_lqr_has_the_guaranteed_margins():
    """單輸入連續 LQR：和 -1 的距離至少是 1，因此相位裕度至少 60 度，倍率可以減半或無限增加。"""
    for q in ([1, 1, 1, 1], [100, 0, 1, 0], [1, 0, 0, 0]):
        found = lqr(pendulum(), q, 1).margins
        assert found.closed_loop.value == "穩定"
        assert found.distance >= 1 - 1e-6
        assert found.phase_margin >= 60 - 1e-6
        assert found.gain_margin == math.inf and found.lowest_gain <= 0.5 + 1e-6


@pytest.mark.parametrize("scale", [1e-16, 1e-8, 1e8, 1e16])
def test_weights_far_from_the_size_of_the_input_are_solved(scale):
    """Q 與 R 同時改變時增益不變，成本跟著改變；和輸入的大小相差很多時也能求解。"""
    plant = discretize(pendulum(), 0.01).system
    one = lqr(plant, [25, 0, 100, 0], 0.01)
    other = lqr(plant, np.array([25, 0, 100, 0]) * scale, 0.01 * scale)
    assert other.gain == pytest.approx(one.gain, rel=1e-8)
    assert other.cost_matrix == pytest.approx(scale * one.cost_matrix, rel=1e-8)
    # 不需要準確控制：增益只要使系統穩定
    assert lqr(plant, 1e-14, 1).disturbance.stable


def test_conditionally_stable_margin_is_judged_by_its_size():
    """開迴路不穩定而使相位裕度是負值時，60 度以上不應提醒。"""
    found = lqr(state_space([[1, 1], [0, 1]], [0, 1], [1, 0]), np.ones((2, 2)), 1)
    assert found.margins.phase_margin < -60 and not found.notes


def test_unstable_mode_without_weight_is_mirrored():
    found = lqr(state_space(2, 1, 1), 0, 1)
    assert found.poles == pytest.approx([-2]) and found.gain[0, 0] == pytest.approx(4)


def test_zero_weight_on_a_stable_plant_needs_no_control():
    found = lqr(state_space(-1, 1, 1), 0, 1)
    assert not found.gain.any() and "增益全部是 0" in found.notes[0]


def test_stable_uncontrollable_pole_stays_with_lqr():
    found = lqr(state_space(np.diag([-1, -2]), [1, 0], [1, 0]), 1, 1)
    assert found.gain[0] == pytest.approx([math.sqrt(2) - 1, 0], abs=1e-14)
    assert -2 in found.poles and "極點 -2" in found.notes[0]


def test_weights_with_very_different_units_are_accepted():
    """Q = v vᵀ，v = [10⁶, 10⁻⁶]：最小的特徵值是 0，不受單位影響而誤判。"""
    found = lqr(double_integrator(), [[1e12, 1], [1, 1e-12]], 1)
    assert found.gain[0] == pytest.approx([1e6, math.sqrt(2e6)], rel=1e-9)
    # 兩個獨立的一階系統，輸入的單位相差 10⁷ 倍：換成相同的單位後，增益都是 √2 - 1
    unit = np.array([1, 1e-7])
    found = lqr(state_space(-np.eye(2), np.diag(unit), np.eye(2)), 1, unit**2)
    assert np.diag(found.gain) * unit == pytest.approx([math.sqrt(2) - 1] * 2, rel=1e-9)


# --- 命令、積分與干擾 ---


def test_integral_removes_the_error_of_a_wrong_model_and_a_disturbance():
    """受控體和設計時不同，另有固定的干擾：有積分時誤差是 0，沒有時不是。"""
    plant = state_space([[0, 1], [-4, -1]], [0, 2], [1, 0], 0.0)
    a, b = np.array([[0, 1], [-5, -0.8]]), np.array([0, 1.7])
    plain = lqr(plant, [10, 1], 1)
    fixed = lqr(plant, [10, 1], 1, integral_weight=30)
    ends = []
    for f in (plain, fixed):

        def slope(_, z, f=f):
            x, xi = z[:2], z[2]
            if f.integral_gain is None:
                u = -f.gain @ x + f.reference_gain[0]
            else:
                u = -f.gain @ x + f.integral_gain[0] * xi
            return [*(a @ x + b * (u[0] + 0.3)), 1 - x[0]]

        ends.append(scipy.integrate.solve_ivp(slope, (0, 60), [0, 0, 0], rtol=1e-9).y[0, -1])
    assert abs(ends[0] - 1) > 0.05
    assert ends[1] == pytest.approx(1, abs=1e-6)
    assert plain.disturbance.steady_gain[0, 0] != pytest.approx(0, abs=0.01)
    assert fixed.disturbance.steady_gain[0, 0] == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("T", [None, 0.05])
@pytest.mark.parametrize("integral", [False, True])
def test_reported_loops_match_step_by_step_calculation(T, integral):
    """有直接饋通、兩個輸入：``closed_loop``、``control`` 與 ``disturbance`` 和定義相同。"""
    a, b = np.array([[0, 1.0], [-3, -1]]), np.array([[0.0, 1], [2, 0.5]])
    c, d = np.array([[1.0, 0], [0, 1], [1, 1]]), np.array([[0.1, 0], [0, 0.2], [0.3, 0]])
    plant = state_space(a * (T or 1) + (0 if T is None else np.eye(2)), b * (T or 1), c, d, T)
    weight = [5, 7] if integral else None
    f = lqr(plant, 1, 1, tracked=[1, 0], integral_weight=weight)
    # 在任意的 s（或 z）直接解控制律與受控體的聯立方程式
    at = 0.3 + 0.7j
    g = plant.evaluate(at)
    states = np.linalg.solve(at * np.eye(2) - plant.a, plant.b)
    if integral:
        summed = f.integral_gain * ((T or 1) / (at - (0 if T is None else 1)))
        left = np.eye(2) + f.gain @ states + summed @ g[[1, 0]]
        u = np.linalg.solve(left, summed)
    else:
        left = np.eye(2) + f.gain @ states
        u = np.linalg.solve(left, f.reference_gain)
    assert f.control.evaluate(at) == pytest.approx(u, rel=1e-10)
    assert f.closed_loop.evaluate(at) == pytest.approx(g @ u, rel=1e-10)
    assert f.disturbance.evaluate(at) == pytest.approx(g @ np.linalg.inv(left), rel=1e-10)
    assert f.open_loop.evaluate(at) == pytest.approx(left - np.eye(2), rel=1e-10)
    assert f.closed_loop.steady_gain[[1, 0]] == pytest.approx(np.eye(2), abs=1e-9)
    assert farthest(feedback(f.open_loop).poles, f.poles) < 1e-8
    assert f.margins is None


def test_command_of_a_plant_with_an_integrator():
    """位置有積分，穩態增益是無限大，仍可求命令的倍率。"""
    found = lqr(transfer_function([8], [1, 2, 0]), 1, 1)
    assert found.closed_loop.steady_gain[0, 0] == pytest.approx(1, abs=1e-12)
    assert found.control.steady_gain[0, 0] == pytest.approx(0, abs=1e-12)


def test_command_is_skipped_with_a_reason_when_not_possible():
    found = place_poles(double_integrator([0, 1]), [-1, -2])  # 輸出是速度
    assert found.reference_gain is None and "頻率 0 有零點" in found.notes[0]
    with pytest.raises(LinearSystemError, match="tracked"):
        _ = found.closed_loop
    assert "輸入只有 1 個" in place_poles(pendulum(), [-1, -2, -3, -4]).notes[0]


def test_low_phase_margin_is_reported():
    found = place_poles(discretize(pendulum(), 0.01).system, [0] * 4, tracked=0)
    assert found.margins.phase_margin < 10 and "相位裕度只有" in found.notes[-1]


# --- 做不到或輸入錯誤 ---

DIAGONAL = np.diag([-1.0, 2.0])


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: place_poles(state_space(DIAGONAL, [1, 0], [1, 0]), [-1, -2]), "增加輸入"),
        (lambda: place_poles(state_space(DIAGONAL, [0, 1], [0, 1]), [-1, -2]), "先移除相消的部分"),
        (lambda: lqr(state_space(DIAGONAL, [1, 0], [1, 0]), 1, 1), "任何控制器都不能"),
        (lambda: lqr(double_integrator(), [0, 1], 1), "權重卻看不到"),
        (lambda: lqr(discretize(double_integrator(), 1).system, [0, 1], 1), "權重卻看不到"),
        (lambda: lqr(double_integrator(), 1, 1, integral_weight=0), "權重卻看不到"),
        (lambda: lqr(double_integrator([0, 1]), 1, 1, integral_weight=1), "頻率 0 有零點"),
        (lambda: lqr(pendulum(), 1, 1, integral_weight=1), "輸入只有 1 個"),
        (lambda: lqr(double_integrator(), [1, -1], 1), "負值"),
        (lambda: lqr(double_integrator(), [[1, 2], [2, 1]], 1), "負值"),
        (lambda: lqr(double_integrator(), [[0, 1], [1, 1]], 1), "負值"),
        (lambda: lqr(double_integrator(), [[1, 0.5], [0, 1]], 1), "對稱"),
        (lambda: lqr(double_integrator(), [[1e12, 2], [2, 1e-12]], 1), "負值"),
        (lambda: lqr(double_integrator(), 1, 0), "R 不合規定"),
        (lambda: lqr(state_space(-1, [[1, 1]], 1), 1, [[1, 1], [1, 1]]), "R 不合規定"),
        (
            lambda: lqr(state_space(DIAGONAL, np.eye(2), [[0.1, 0.7], [0.3, 2.1]]), 1, 1, [0, 1]),
            "互相有關",
        ),
        (lambda: lqr(double_integrator(), [1, 2, 3], 1), "3×3，應為 2×2"),
        (lambda: lqr(double_integrator(), 1, 1, tracked=1), "沒有編號 1"),
        (lambda: lqr(double_integrator(), 1, 1, tracked=[0, 0]), "不合規定"),
        (lambda: lqr(double_integrator(), 1, 1, tracked=[]), "不合規定"),
        (lambda: lqr(double_integrator(), 1, 1, tracked=True), "不合規定"),
        (lambda: lqr(transfer_function([2], [1]), 1, 1), "沒有狀態"),
        (lambda: lqr(3, 1, 1), "不是線性系統"),
        (lambda: place_poles(double_integrator(), [-1]), "填入 2 個極點"),
        (lambda: place_poles(double_integrator(), [-1, -2], integral=True), "誤差的積分"),
        (lambda: place_poles(double_integrator(), [-1, -2], integral=1), "True 或 False"),
        (lambda: place_poles(double_integrator(), [-1, 0]), "極點 0 不穩定"),
        (lambda: place_poles(double_integrator(), [-1 + 1j, -2]), "共軛"),
        (
            lambda: place_poles(discretize(double_integrator(), 1).system, [-1, 0.5]),
            r"exp\(s × 取樣週期\)",
        ),
        (
            lambda: place_poles(
                state_space(np.eye(3, k=1), [[0, 0], [1, 0], [0, 1]], [1, 0, 0]), [-1] * 3
            ),
            "重複 3 次",
        ),
        (
            lambda: place_poles(
                state_space(np.eye(12, k=1), np.eye(12)[-1], np.eye(12)[0]),
                -(10.0 ** np.linspace(-6, 6, 12)),
            ),
            "捨入誤差",
        ),
        (lambda: place_poles(double_integrator(), [-1, -2]).cost([1, 0]), "極點配置沒有成本"),
        (lambda: lqr(double_integrator(), 1, 1).cost([1, 0, 0]), "有 3 個數字"),
    ],
)
def test_impossible_requests_say_why(call, message):
    with pytest.raises(LinearSystemError, match=message):
        call()


def test_results_are_read_only_linear_systems():
    found = lqr(double_integrator(), 1, 1)
    assert isinstance(found.closed_loop, LinearSystem)
    with pytest.raises(ValueError):
        found.gain[0, 0] = 1


def test_example_in_the_user_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 狀態回授\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    shown = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == shown
