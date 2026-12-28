"""狀態估計：和手算的穩態增益、python-control 及固定亂數的模擬比對，並檢查做不到時的說明。"""

import math
from pathlib import Path

import control
import numpy as np
import pytest
import scipy.integrate
import scipy.linalg
import scipy.stats
from scipy.optimize import linear_sum_assignment

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.estimation import (
    kalman,
    output_feedback,
    place_observer,
    sampled_noise,
)
from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.statefeedback import lqr
from labcontrol.analysis.systems import LinearSystemError, state_space, transfer_function

G, CART, BALL, LENGTH = 9.81, 0.5, 0.2, 0.3


def double_integrator(c=(1, 0)):
    return state_space([[0, 1], [0, 0]], [0, 1], c)


def pendulum(outputs=(0, 2)):
    """倒單擺在直立位置的線性化；狀態是位置、速度、角度、角速度，預設量測位置與角度。"""
    a = np.zeros((4, 4))
    a[0, 1] = a[2, 3] = 1
    a[1, 2], a[3, 2] = -BALL * G / CART, (CART + BALL) * G / CART / LENGTH
    return state_space(a, [0, 1 / CART, 0, -1 / CART / LENGTH], np.eye(4)[list(outputs)])


def farthest(found, wanted):
    """最佳配對之後，兩組極點最大的差距。"""
    gap = np.abs(np.asarray(found)[:, None] - np.asarray(wanted))
    return gap[linear_sum_assignment(gap)].max()


def random_plant(rng, outputs, discrete, inputs=1):
    n = int(rng.integers(1, 7))
    a = rng.normal(size=(n, n)) / (0.8 * math.sqrt(n) if discrete else 1)
    return state_space(
        a, rng.normal(size=(n, inputs)), rng.normal(size=(outputs, n)), 0, 0.1 if discrete else None
    )


def random_covariance(rng, size, least=0.0):
    f = rng.normal(size=(size, size))
    whole = f @ f.T
    return (whole + whole.T) / 2 + least * np.eye(size)


# --- 觀測器 ---


def test_observer_of_double_integrator_matches_the_coefficients():
    """誤差的特徵多項式是 s² + l1 s + l2。"""
    found = place_observer(double_integrator(), [-3, -5])
    assert found.gain[:, 0] == pytest.approx([8, 15], rel=1e-13)
    assert found.update_gain is None and not found.current
    assert found.covariance is None and found.deviation is None and found.notes == ()


def test_discrete_observer_matches_the_hand_calculation():
    """A = [[1, T], [0, 1]]。只用之前的量測：l1 = 2 - p - q，l2 = (1 - p)(1 - q) / T。
    使用這一次的量測：m1 = 1 - p q，m2 = (1 - p)(1 - q) / T。"""
    T, p, q = 0.1, 0.6, 0.3
    plant = discretize(double_integrator(), T).system
    before = place_observer(plant, [p, q], current=False)
    assert before.gain[:, 0] == pytest.approx([2 - p - q, (1 - p) * (1 - q) / T], rel=1e-12)
    now = place_observer(plant, [p, q])
    assert now.update_gain[:, 0] == pytest.approx([1 - p * q, (1 - p) * (1 - q) / T], rel=1e-12)
    # A M 和只用之前的量測相同：一個量測時，符合極點的 L 只有一組
    assert now.gain == pytest.approx(before.gain, rel=1e-12)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("outputs", [1, 2, 3])
def test_random_observers_get_the_poles(outputs, discrete):
    rng = np.random.default_rng(20 * outputs + discrete)
    for number in range(20):
        plant = random_plant(rng, outputs, discrete)
        n = plant.order
        poles = rng.uniform(-0.9, 0.9, n) if discrete else -(10 ** rng.uniform(-1, 1, n))
        current = bool(number % 2) if discrete else None
        found = place_observer(plant, poles, current=current)
        assert found.current == bool(current)
        assert any("不只一組" in note for note in found.notes) == (outputs > 1)
        assert farthest(np.linalg.eigvals(plant.a - found.gain @ plant.c), poles) < 1e-5
        assert farthest(found.poles, poles) < 1e-5


@pytest.mark.parametrize("current", [False, True])
def test_filter_is_the_recursion_and_the_error_vanishes(current):
    """依定義逐步計算，和 ``filter`` 的輸出相同；有直接饋通與兩個輸入。"""
    rng = np.random.default_rng(3)
    a, b = np.array([[1.1, 0.2], [-0.3, 0.8]]), rng.normal(size=(2, 2))
    c, d = np.array([[1.0, 0.5], [9, 9], [0, 1]]), rng.normal(size=(3, 2))
    plant = state_space(a, b, c, d, 0.1)
    e = place_observer(plant, [0.2, 0.3], measured=[2, 0], current=current)
    assert e.measured == (2, 0)
    c, d = c[[2, 0]], d[[2, 0]]
    whole = e.filter
    x, guess, z = np.array([1.0, -2]), np.zeros(2), np.zeros(2)
    for _ in range(40):
        u = rng.normal(size=2)
        y = c @ x + d @ u
        surprise = y - c @ guess - d @ u
        estimate = guess + e.update_gain @ surprise if current else guess
        both = np.concatenate([u, y])
        assert whole.c @ z + whole.d @ both == pytest.approx(estimate, abs=1e-12)
        z = whole.a @ z + whole.b @ both
        guess = a @ estimate + b @ u
        if not current:
            guess = guess + e.gain @ surprise
        x = a @ x + b @ u
    assert guess == pytest.approx(x, abs=1e-12)


# --- 卡爾曼濾波：手算 ---


@pytest.mark.parametrize("a, c, q, r", [(-1, 2, 3, 0.5), (4, 0.1, 1, 10), (0, 1, 2, 3)])
def test_first_order_kalman_matches_the_quadratic_formula(a, c, q, r):
    """2 a p - p² c² / r + q = 0 的正根，L = p c / r。"""
    p = r * (a + math.sqrt(a * a + c * c * q / r)) / c**2
    found = kalman(state_space(a, 1, c), q, r)
    assert found.covariance[0, 0] == pytest.approx(p, rel=1e-12)
    assert found.deviation == pytest.approx([math.sqrt(p)], rel=1e-12)
    assert found.gain[0, 0] == pytest.approx(p * c / r, rel=1e-12)
    assert found.predicted_covariance == pytest.approx(found.covariance)


@pytest.mark.parametrize("current", [None, True, False])
@pytest.mark.parametrize("q, r", [(1, 1), (0.01, 4), (9, 0.1)])
def test_random_walk_matches_the_hand_calculation(q, r, current):
    """x 每次加上 q 的干擾：預測的變異數是 p = (q + √(q² + 4 q r)) / 2，修正後是 p r / (p + r)。"""
    p = (q + math.sqrt(q * q + 4 * q * r)) / 2
    found = kalman(state_space(1, 1, 1, 0, 0.1), q, r, current=current)
    assert found.predicted_covariance[0, 0] == pytest.approx(p, rel=1e-12)
    assert found.gain[0, 0] == pytest.approx(p / (p + r), rel=1e-12)
    if current is False:
        assert found.update_gain is None
        assert found.covariance[0, 0] == pytest.approx(p, rel=1e-12)
    else:
        assert found.update_gain[0, 0] == pytest.approx(p / (p + r), rel=1e-12)
        assert found.covariance[0, 0] == pytest.approx(p * r / (p + r), rel=1e-12)


@pytest.mark.parametrize("q, r", [(1, 1), (0.01, 4), (1e4, 1e-6)])
def test_continuous_double_integrator_matches_the_hand_calculation(q, r):
    """加速度的雜訊 q、位置的雜訊 r：L = [√2 (q/r)^¼, (q/r)^½]。"""
    w = (q / r) ** 0.25
    found = kalman(double_integrator(), q, r, noise_input=[0, 1])
    assert found.gain[:, 0] == pytest.approx([math.sqrt(2) * w, w * w], rel=1e-11)
    p = r * np.array([[math.sqrt(2) * w, w**2], [w**2, math.sqrt(2) * w**3]])
    assert found.covariance == pytest.approx(p, rel=1e-10)


@pytest.mark.parametrize("sigma", [0.01, 1, 300])
def test_position_and_velocity_filter_matches_the_tracking_index(sigma):
    """等加速度干擾下的 α-β 濾波器有封閉解（Kalata，1984），由追蹤指標 λ = T² σw / σv 決定。"""
    T, noise = 0.1, 0.02
    index = T * T * sigma / noise
    left = (4 + index - math.sqrt(8 * index + index * index)) / 4
    alpha = 1 - left**2
    beta = 2 * (2 - alpha) - 4 * math.sqrt(1 - alpha)
    plant = discretize(double_integrator(), T).system
    found = kalman(plant, sigma**2, noise**2, noise_input=[T * T / 2, T])
    assert found.update_gain[:, 0] == pytest.approx([alpha, beta / T], rel=1e-9)
    assert found.covariance[0, 0] == pytest.approx(alpha * noise**2, rel=1e-9)


# --- 卡爾曼濾波：獨立比對 ---


@pytest.mark.parametrize("discrete", [False, True])
def test_riccati_equation_is_satisfied_and_matches_python_control(discrete):
    rng = np.random.default_rng(7 + discrete)
    for _ in range(25):
        outputs, sources = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        plant = random_plant(rng, outputs, discrete)
        a, c, g = plant.a, plant.c, rng.normal(size=(plant.order, sources))
        q, r = random_covariance(rng, sources), random_covariance(rng, outputs, 0.1)
        found = kalman(plant, q, r, noise_input=g)
        p, spread = found.predicted_covariance, g @ q @ g.T
        spread, eye = (spread + spread.T) / 2, np.eye(plant.order)
        if discrete:
            s = r + c @ p @ c.T
            left = a @ p @ a.T - p - a @ p @ c.T @ np.linalg.solve(s, c @ p @ a.T) + spread
            # python-control 的 L 也包含 A
            other = control.dlqe(a, eye, c, spread, r)[0]
            after = np.linalg.inv(np.linalg.inv(p) + c.T @ np.linalg.solve(r, c))
            if np.linalg.cond(p) < 1e6:  # 資訊形式，和程式使用的公式不同
                assert found.covariance == pytest.approx(after, rel=1e-6, abs=1e-8)
        else:
            left = a @ p + p @ a.T - p @ c.T @ np.linalg.solve(r, c @ p) + spread
            other = control.lqe(a, eye, c, spread, r)[0]
        size = np.linalg.norm(p) * (1 + np.linalg.norm(a)) ** 2 + np.linalg.norm(spread)
        assert np.linalg.norm(left) < 1e-9 * size and found.residual < 1e-9
        assert found.gain == pytest.approx(np.asarray(other), rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("current", [True, False])
def test_errors_of_seeded_simulations_have_the_predicted_covariance(current):
    """倒單擺以估計的狀態控制，8000 次獨立的模擬：誤差的共變異數和預測相同。

    界線是統計的 99.99% 範圍：平方和依卡方分布，各元素的誤差依常態分布。
    """
    T, runs = 0.02, 8000
    plant = discretize(pendulum(), T).system
    q = sampled_noise(pendulum(), 0.05, T, noise_input=pendulum().b)
    r = np.diag(np.array([0.002, 0.01]) ** 2)
    e = kalman(plant, q, np.diag(r), current=current)
    k = lqr(plant, [25, 0, 100, 0], 0.01).gain
    rng = np.random.default_rng(2026)
    shake = scipy.linalg.sqrtm(q + 1e-18 * np.eye(4)).real
    x, guess = rng.normal(size=(runs, 4)) * 0.01, np.zeros((runs, 4))
    for _ in range(400):
        y = x @ plant.c.T + rng.normal(size=(runs, 2)) @ np.sqrt(r)
        surprise = y - guess @ plant.c.T
        estimate = guess + surprise @ e.update_gain.T if current else guess
        u = -estimate @ k.T
        wrong, before = x - estimate, x - guess
        guess = guess @ plant.a.T + u @ plant.b.T + surprise @ e.gain.T
        x = x @ plant.a.T + u @ plant.b.T + rng.normal(size=(runs, 4)) @ shake
    for error, wanted in ((wrong, e.covariance), (before, e.predicted_covariance)):
        whole = np.sum(error @ np.linalg.inv(wanted) * error)
        low, high = scipy.stats.chi2.ppf([5e-5, 1 - 5e-5], 4 * runs)
        assert low < whole < high
        found, size = error.T @ error / runs, np.diag(wanted)
        room = 4 * np.sqrt((np.outer(size, size) + wanted**2) / runs)
        assert (np.abs(found - wanted) < room).all()
    # 新息和過去無關：卡爾曼濾波已經用完量測中的資訊
    spread = surprise.T @ surprise / runs
    predicted = plant.c @ e.predicted_covariance @ plant.c.T + r
    assert spread == pytest.approx(predicted, rel=0.07, abs=4e-7)


def test_no_other_gain_has_a_smaller_error():
    T = 0.02
    plant = discretize(pendulum(), T).system
    noise = (sampled_noise(pendulum(), 0.05, T, noise_input=pendulum().b), [4e-6, 1e-4])
    best = kalman(plant, *noise)
    assert best.error_covariance(*noise) == pytest.approx(best.covariance, rel=1e-8)
    for poles in ([0.5, 0.55, 0.6, 0.65], [0.8, 0.85, 0.9, 0.95]):
        other = place_observer(plant, poles).error_covariance(*noise)
        assert (np.diag(other) > np.diag(best.covariance)).all()
        assert np.linalg.eigvalsh(other - best.covariance).min() > -1e-12


@pytest.mark.parametrize("current", [None, False])
def test_error_covariance_of_any_gain_equals_the_sum(current):
    """逐步累加誤差的共變異數，和直接求解相同。"""
    plant = discretize(pendulum(), 0.05).system
    e = place_observer(plant, [0.3, 0.4, 0.5, 0.6], current=current)
    q, r = np.diag([1.0, 2, 3, 4]), np.diag([0.5, 0.7])
    p = np.zeros((4, 4))
    move = plant.a - e.gain @ plant.c
    for _ in range(200):
        p = move @ p @ move.T + q + e.gain @ r @ e.gain.T
    if current is None:
        left = np.eye(4) - e.update_gain @ plant.c
        p = left @ p @ left.T + e.update_gain @ r @ e.update_gain.T
    assert e.error_covariance([1, 2, 3, 4], [0.5, 0.7]) == pytest.approx(p, rel=1e-10)


def test_continuous_error_covariance_matches_the_formula():
    """一階系統：誤差的變異數是 (q + l² r) / (2 × 衰減率)。"""
    e = place_observer(state_space(-1, 1, 2), [-5])
    assert e.gain[0, 0] == pytest.approx(2)
    assert e.error_covariance(3, 0.5)[0, 0] == pytest.approx((3 + 4 * 0.5) / 10, rel=1e-12)


def test_fast_sampling_approaches_the_continuous_filter():
    """感測器的變異數是頻譜密度除以取樣週期時，取樣愈快愈接近連續的結果。"""
    density, r = 0.05, 1e-6
    whole = kalman(double_integrator(), density, r, noise_input=[0, 1])
    gaps = []
    for T in (1e-3, 1e-4):
        q = sampled_noise(double_integrator(), density, T, noise_input=[0, 1])
        found = kalman(discretize(double_integrator(), T).system, q, r / T)
        gaps.append(np.abs(found.covariance / whole.covariance - 1).max())
        assert found.gain / T == pytest.approx(whole.gain, rel=40 * T)
    assert gaps[0] < 0.03 and gaps[1] == pytest.approx(gaps[0] / 10, rel=0.05)


def test_result_does_not_depend_on_the_units():
    size, unit = np.array([1e-3, 1e3, 1e4, 1e-3]), np.array([1e7, 1e-5])
    plain = discretize(pendulum(), 0.02).system
    scaled = state_space(
        plain.a * size[:, None] / size,
        plain.b * size[:, None],
        plain.c / size * unit[:, None],
        0,
        0.02,
    )
    noise, sensor = np.array([1e-8, 1e-5, 1e-8, 1e-4]), np.array([4e-6, 1e-4])
    poles = [0.5, 0.6, 0.7, 0.8]
    # 多個量測時符合極點的增益不只一組，選擇和單位有關，因此觀測器只使用位置
    for one, other in (
        (kalman(plain, noise, sensor), kalman(scaled, noise * size**2, sensor * unit**2)),
        (place_observer(plain, poles, 0), place_observer(scaled, poles, 0)),
    ):
        rows = list(one.measured)
        assert other.update_gain / size[:, None] * unit[rows] == pytest.approx(
            one.update_gain, rel=1e-6
        )
        first = one.error_covariance(noise, sensor[rows])
        second = other.error_covariance(noise * size**2, (sensor * unit**2)[rows])
        assert second / size[:, None] / size == pytest.approx(first, rel=1e-6)


@pytest.mark.parametrize("T", [None, 0.01, 0.0001])
@pytest.mark.parametrize("q", [1e-12, 1e-6, 1, 1e6])
def test_precise_and_noisy_sensors_are_both_solved(q, T):
    """干擾和量測雜訊相差很多倍時仍有可靠的結果；增益只和兩者的比值有關。"""
    plant = pendulum() if T is None else discretize(pendulum(), T).system
    b = pendulum().b
    process = q if T is None else sampled_noise(pendulum(), q, T, noise_input=b)
    enter = b if T is None else None
    r = np.array([1e-6, 2.5e-5]) / (T or 1)
    found = kalman(plant, process, r, noise_input=enter)
    twice = kalman(plant, np.asarray(process) * 1e8, r * 1e8, noise_input=enter)
    assert twice.gain == pytest.approx(found.gain, rel=1e-6)
    assert twice.covariance == pytest.approx(1e8 * found.covariance, rel=1e-6)
    given = (q * b @ b.T) if T is None else process
    assert found.error_covariance(given, r) == pytest.approx(found.covariance, rel=1e-5)


def test_unstable_part_without_noise_is_mirrored():
    """沒有干擾的不穩定系統 x' = 2 x：估計誤差的極點是 -2，誤差仍受量測雜訊影響。"""
    found = kalman(state_space(2, 1, 1), 0, 1)
    assert found.poles == pytest.approx([-2]) and found.covariance[0, 0] == pytest.approx(4)


def test_unseen_stable_part_relies_on_the_model():
    found = kalman(state_space(np.diag([-1.0, -2]), [1, 1], [1, 0]), 1, 1)
    assert found.gain[1, 0] == pytest.approx(0, abs=1e-14)
    assert found.covariance[1, 1] == pytest.approx(1 / 4)  # q / (2 × 2)
    assert "極點 -2" in found.notes[0] and "只依靠模型" in found.notes[0]


# --- 取樣的雜訊 ---


def test_sampled_noise_of_double_integrator_matches_the_integral():
    T, q = 0.3, 2.0
    found = sampled_noise(double_integrator(), q, T, noise_input=[0, 1])
    wanted = q * np.array([[T**3 / 3, T**2 / 2], [T**2 / 2, T]])
    assert found == pytest.approx(wanted, rel=1e-13)


@pytest.mark.parametrize("rate", [-1e6, -3, 0, 2, 40])
def test_sampled_noise_of_first_order_matches_the_formula(rate):
    """q (e^(2 a T) - 1) / (2 a)；衰減極快時沒有溢位，也不會失去有效位數。"""
    T, q = 0.5, 3.0
    wanted = q * T if rate == 0 else q * math.expm1(2 * rate * T) / (2 * rate)
    found = sampled_noise(state_space(rate, 1, 1), q, T)
    assert found[0, 0] == pytest.approx(wanted, rel=1e-11)


def test_sampled_noise_matches_independent_integration():
    rng = np.random.default_rng(9)
    for _ in range(10):
        plant = random_plant(rng, 1, False)
        n = plant.order
        q = random_covariance(rng, n)
        T = 10 ** rng.uniform(-2, 0.3)

        def slope(t, _, plant=plant, q=q):
            move = scipy.linalg.expm(plant.a * t)
            return (move @ q @ move.T).ravel()

        wanted = scipy.integrate.solve_ivp(
            slope, (0, T), np.zeros(n * n), rtol=1e-10, atol=1e-13, method="DOP853"
        ).y[:, -1]
        assert sampled_noise(plant, q, T).ravel() == pytest.approx(wanted, rel=1e-7, abs=1e-10)


# --- 以估計的狀態控制 ---


@pytest.mark.parametrize("weight", [1.0, 60.0, 1e4])
def test_margins_of_the_known_counterexample(weight):
    """Doyle（1978）的例子：K = f [1, 1]，L = d [1, 1]ᵀ，f = 2 + √(4 + q)，d = 2 + √(4 + σ)。
    權重與干擾愈大，裕度愈接近 0，因此以估計的狀態控制沒有保證的裕度。

    倍率乘上 m 後，特徵多項式的最後兩項是 d + f - 4 + 2 (m - 1) d f 與 1 + (1 - m) d f。"""
    plant = state_space([[1, 1], [0, 1]], [0, 1], [1, 0])
    ones = weight * np.ones((2, 2))
    f = 2 + math.sqrt(4 + weight)
    control_law, e = lqr(plant, ones, 1), kalman(plant, ones, 1)
    assert control_law.gain[0] == pytest.approx([f, f], rel=1e-7)
    assert e.gain[:, 0] == pytest.approx([f, f], rel=1e-7)
    whole = output_feedback(control_law, e)
    assert abs(control_law.margins.phase_margin) >= 60 - 1e-6 and not control_law.notes
    assert whole.margins.gain_margin == pytest.approx(1 + 1 / f**2, rel=1e-6)
    assert abs(whole.margins.phase_margin) < 25
    assert "直接使用狀態時是" in whole.notes[0]


@pytest.mark.parametrize("integral", [False, True])
@pytest.mark.parametrize("T, current", [(None, None), (0.05, True), (0.05, False)])
def test_controller_matches_step_by_step_equations(T, current, integral):
    """兩個輸入、量測的順序和輸出不同：在任意的 s（或 z）直接解全部的方程式。"""
    a, b = np.array([[0, 1.0], [-3, 1]]), np.array([[0.0, 1], [2, 0.5]])
    c = np.array([[1.0, 0], [0, 1], [1, 1]])
    d = np.zeros((3, 2)) if current else np.array([[0.1, 0], [0, 0.2], [0.3, 0]])
    plant = state_space(a * (T or 1) + (0 if T is None else np.eye(2)), b * (T or 1), c, d, T)
    f = lqr(plant, 1, 1, tracked=[1, 0], integral_weight=[5, 7] if integral else None)
    e = place_observer(plant, [-4, -5] if T is None else [0.3, 0.4], [2, 0, 1], current)
    whole = output_feedback(f, e)
    at, eye = 0.3 + 0.7j, np.eye(2)
    cm, dm = c[[2, 0, 1]], d[[2, 0, 1]]
    # 未知數：預測 g（2）、積分 i（2）、輸出 u（2）；已知命令 r 與量測 y（順序是 2、0、1）
    m = e.update_gain if current else np.zeros((2, 3))
    step, origin = T or 1.0, 0 if T is None else 1
    ki = f.integral_gain if integral else np.zeros((2, 2))
    n = np.zeros((2, 2)) if integral else f.reference_gain
    pick = np.array([[0, 0, 1.0], [0, 1, 0]])  # 命令依序是輸出 1 與 0
    seen = eye - m @ cm
    left = np.block(
        [
            [at * eye - plant.a + e.gain @ cm, np.zeros((2, 2)), -(plant.b - e.gain @ dm)],
            [np.zeros((2, 2)), (at - origin) * eye, np.zeros((2, 2))],
            [f.gain @ seen, -ki, eye - f.gain @ m @ dm],
        ]
    )
    right = np.block([[np.zeros((2, 2)), e.gain], [step * eye, -step * pick], [n, -f.gain @ m]])
    wanted = np.linalg.solve(left, right)[4:]
    assert whole.controller.evaluate(at) == pytest.approx(wanted, rel=1e-10)
    # 接上受控體：命令、干擾與切開的迴路
    plant_at = plant.evaluate(at)
    back, gm = wanted[:, 2:], plant_at[[2, 0, 1]]
    assert whole.open_loop.evaluate(at) == pytest.approx(-back @ gm, rel=1e-10)
    closed = np.linalg.inv(eye - back @ gm)
    assert whole.disturbance.evaluate(at) == pytest.approx(plant_at @ closed, rel=1e-9)
    # 命令的響應和直接使用狀態相同
    assert plant_at @ closed @ wanted[:, :2] == pytest.approx(f.closed_loop.evaluate(at), rel=1e-9)
    # 分離原理：極點是狀態回授與估計器的極點
    assert farthest(whole.poles, [*f.poles, *e.poles]) < 1e-6
    assert farthest(feedback(whole.open_loop).poles, whole.poles) < 1e-6
    assert whole.margins is None


def test_controller_balances_the_pendulum_with_only_two_sensors():
    """逐次取樣：控制器只看到位置與角度；受控體有固定的干擾，積分使位置回到命令。"""
    T = 0.01
    plant = discretize(pendulum(), T).system
    f = lqr(plant, [25, 0, 100, 0], 0.01, tracked=0, integral_weight=50)
    q = sampled_noise(pendulum(), 0.01, T, noise_input=pendulum().b)
    whole = output_feedback(f, kalman(plant, q, [1e-6, 2.5e-5]))
    k = whole.controller
    x, z = np.array([0, 0, 0.05, 0]), np.zeros(k.order)
    for _ in range(3000):
        enter = np.concatenate([[0.1], plant.c @ x])
        u = k.c @ z + k.d @ enter
        z = k.a @ z + k.b @ enter
        x = plant.a @ x + plant.b @ (u + 0.5)
    assert plant.c @ x == pytest.approx([0.1, 0], abs=1e-9)
    assert whole.disturbance.steady_gain[0, 0] == pytest.approx(0, abs=1e-9)
    assert 0 < whole.margins.phase_margin < 30 < f.margins.phase_margin
    assert whole.notes[0].startswith(f"相位裕度只有 {whole.margins.phase_margin:.3g} 度")


def test_feedback_without_a_command_still_forms_a_controller():
    """輸出是速度，不能跟隨任意的命令：控制器只有量測，沒有命令的輸入。"""
    plant = pendulum()
    whole = output_feedback(lqr(plant, 1, 1), kalman(plant, 1, 1))
    assert whole.controller.inputs == 2 and whole.disturbance.stable


def test_unstable_controller_is_reported():
    """極點 1、零點 0.5 的受控體沒有穩定的控制器（零點之間有奇數個實數極點）。"""
    plant = transfer_function([1, -0.5], [1, -1, 0.25 - 0.25])
    found = output_feedback(lqr(plant, 1, 1), kalman(plant, 1, 1))
    assert not found.controller.stable and found.disturbance.stable
    assert "控制器本身不穩定" in found.notes[-1]


def test_margins_that_cannot_be_calculated_are_explained(monkeypatch):
    def refuse(system):
        raise LinearSystemError("受捨入誤差影響", fix="略")

    monkeypatch.setattr("labcontrol.analysis.estimation.margins", refuse)
    whole = output_feedback(lqr(SAMPLED, 1, 1), kalman(SAMPLED, 1, 1))
    assert whole.notes == ("不能計算裕度：受捨入誤差影響",)


# --- 做不到或輸入錯誤 ---

SPLIT = state_space(np.diag([-1.0, 2.0]), [1, 1], np.eye(2))
SAMPLED = discretize(double_integrator(), 0.1).system
DELAYED = state_space([[0, 0], [1, 1]], [1, 0], [0, 1], 0, 0.1)  # 輸入晚一次取樣才累加
COUPLED = state_space([[-1, 1], [0, -2]], [0, 1], np.eye(2))
DIRECT = state_space([[1, 0.1], [0, 1]], [0, 0.1], [1, 0], 0.5, 0.1)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: place_observer(SPLIT, [-3, -4], measured=0), "極點 2，.*增加量測"),
        (lambda: place_observer(SPLIT, [-3, -4], measured=1), "極點 -1，.*改用 kalman"),
        (lambda: kalman(SPLIT, 1, 1, measured=0), "極點 2，它不會自行衰減"),
        (lambda: kalman(double_integrator([0, 1]), 1, 1), "極點 0，它不會自行衰減"),
        (lambda: kalman(double_integrator(), [1, 0], 1), "干擾不影響極點 0"),
        (lambda: kalman(SAMPLED, [1, 0], 1), "干擾不影響極點 1"),
        (lambda: kalman(double_integrator(), [1, -1], 1), "process_noise 不合規定，它不是變異數"),
        (lambda: kalman(double_integrator(), 1, 0), "變異數大於 0"),
        (lambda: kalman(double_integrator(), 1, [1, 1]), "2×2，應為 1×1"),
        (lambda: kalman(double_integrator(), 1, 1, noise_input=[1, 2, 3]), "應有 2 列"),
        (lambda: kalman(double_integrator(), 1, 1, noise_input=1), "一個數字，應有 2 列"),
        (lambda: kalman(double_integrator(), 1, 1, measured=1), "沒有編號 1"),
        (lambda: kalman(double_integrator(), 1, 1, measured=[]), "量測的輸出 .* 不合規定"),
        (lambda: kalman(double_integrator(), 1, 1, current=True), "連續系統沒有分成"),
        (lambda: kalman(SAMPLED, 1, 1, current=1), "current 是 1"),
        (lambda: kalman(transfer_function([2], [1]), 1, 1), "不能使用狀態估計"),
        (lambda: kalman(3, 1, 1), "不是線性系統"),
        (lambda: place_observer(double_integrator(), [-1]), "填入 2 個極點"),
        (lambda: place_observer(SAMPLED, [0.5, 1]), "不穩定"),
        (lambda: place_observer(DELAYED, [0.1, 0.2]), "current=False"),
        (lambda: place_observer(pendulum(), [-1] * 4), "獨立作用的量測個數 2"),
        (
            lambda: place_observer(
                state_space(np.eye(12, k=1), np.eye(12)[-1], np.eye(12)[0]),
                -(10.0 ** np.linspace(-8, 8, 12)),
            ),
            "捨入誤差",
        ),
        (lambda: sampled_noise(SAMPLED, 1, 0.1), "已經是離散的"),
        (lambda: sampled_noise(double_integrator(), 1, None), "沒有填入取樣週期"),
        (lambda: sampled_noise(state_space(2000, 1, 1), 1, 1), "超出可以表示的範圍"),
        (lambda: output_feedback(kalman(SAMPLED, 1, 1), lqr(SAMPLED, 1, 1)), "依序填入"),
        (
            lambda: output_feedback(lqr(SAMPLED, 1, 1), kalman(double_integrator(), 1, 1)),
            "受控體不同",
        ),
        (
            lambda: output_feedback(
                lqr(COUPLED, 1, 1, tracked=0, integral_weight=1),
                kalman(COUPLED, 1, 1, measured=1),
            ),
            "輸出 0 使用積分控制，卻沒有量測",
        ),
        (lambda: output_feedback(lqr(DIRECT, 1, 1), kalman(DIRECT, 1, 1)), "current=False"),
    ],
)
def test_impossible_requests_say_why(call, message):
    with pytest.raises(LinearSystemError, match=f"(?s){message}"):
        call()


def test_delayed_plant_works_with_the_suggested_settings():
    found = place_observer(DELAYED, [0.1, 0.2], current=False)
    assert farthest(found.poles, [0.1, 0.2]) < 1e-12
    assert kalman(DELAYED, 1, 1).filter.stable
    assert output_feedback(lqr(DIRECT, 1, 1), kalman(DIRECT, 1, 1, current=False)).poles.size == 4


def test_results_are_read_only():
    found = kalman(SAMPLED, 1, 1)
    for value in (found.gain, found.update_gain, found.covariance, found.predicted_covariance):
        with pytest.raises(ValueError):
            value[0, 0] = 1


def test_example_in_the_user_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 狀態估計\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    shown = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == shown
