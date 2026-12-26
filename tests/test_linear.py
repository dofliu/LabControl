"""線性代數：和有理數的精確解、解析解與其他方法比對，並確認不可靠的結果有說明。"""

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

from labcontrol.analysis.linear import (
    MatrixError,
    cholesky,
    eigen,
    least_squares,
    lu,
    qr,
    solve,
    svd,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature, UnitError, combined_unit, conversion

EPS = np.finfo(float).eps


def var(values, unit=None, name="A", **more):
    return Variable(name, np.asarray(values), unit, **more)


def exact_solve(a, b):
    """以有理數的高斯消去法求出精確解；輸入的浮點數本身就是有理數。"""
    rows = [
        [Fraction(float(x)) for x in row] + [Fraction(float(y))]
        for row, y in zip(a, b, strict=True)
    ]
    n = len(rows)
    for i in range(n):
        pivot = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for k in range(n):
            if k != i and rows[k][i]:
                rows[k] = [x - rows[k][i] * y for x, y in zip(rows[k], rows[i], strict=True)]
    return np.array([float(row[-1]) for row in rows])


# --- 單位 ---


@pytest.mark.parametrize(
    "terms, same_as",
    [
        ([("V", 1), ("ohm", -1)], "A"),
        ([("N/m", 0.5), ("kg", -0.5)], "1/s"),
        ([("mm", 1), ("m", -1)], "mm/m"),
        ([("rpm", 1), ("V", -1)], "rpm/V"),
        ([("kgf*cm", 1), ("deg", -1)], "kgf*cm/deg"),
        ([("degC", 1), ("W", -1)], "K/W"),
        ([("degF", 1), ("W", -1)], "delta_degF/W"),
        ([("℃", 2)], "K**2"),
        ([("µs", 1), ("Hz", 1)], "µs*Hz"),
        ([("%", 1), ("V", -1)], "%/V"),
    ],
)
def test_combined_unit(terms, same_as):
    assert conversion(combined_unit(*terms), same_as).factor == pytest.approx(1, rel=1e-14)


def test_combined_unit_of_ratio_and_too_complicated():
    assert combined_unit(("V", 1), ("V", -1)) == "1"
    assert combined_unit(("1", 1), ("1", -1)) == "1"
    assert combined_unit(("femtometer", 1)) == "femtometer"  # 縮寫 fm 會讀成 fermi
    with pytest.raises(UnitError, match="太複雜"):
        combined_unit(("m**99", 2))


# --- 聯立方程式 ---


def test_circuit_mesh_currents():
    """兩個網目：(1+2) i1 - 2 i2 = 10、-2 i1 + (2+3) i2 = 0，手算 i1 = 50/11、i2 = 20/11 A。"""
    result = solve(var([[3, -2], [-2, 5]], "ohm", "R"), var([10, 0], "V", "U"), "i")
    assert result.x.name == "i"
    assert result.x.to("A").values == pytest.approx([50 / 11, 20 / 11], rel=1e-15)
    assert (result.residual.name, result.residual.unit) == ("i_殘差", "V")
    assert abs(result.residual.values).max() < 1e-14
    assert result.rank == 2
    # 特徵值是 4 ± √5。
    assert result.condition == pytest.approx((4 + 5**0.5) / (4 - 5**0.5))
    assert result.notes == ()


def test_random_systems_match_rational_arithmetic():
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(1, 9))
        a, b = rng.normal(size=(n, n)), rng.normal(size=n)
        result = solve(var(a), var(b))
        exact = exact_solve(a, b)
        error = np.linalg.norm(result.x.values - exact) / np.linalg.norm(exact)
        assert error < 20 * n * EPS * result.condition
        assert result.condition == pytest.approx(np.linalg.cond(a))
        assert result.residual.values == pytest.approx(b - a @ result.x.values, abs=1e-12)


def test_units_of_very_different_size_are_not_ill_conditioned():
    """各未知數與方程式的單位改變時，解只跟著換算，也不會誤報條件數不佳。"""
    rng = np.random.default_rng(6)
    for _ in range(30):
        a, b = rng.normal(size=(5, 5)) + 3 * np.eye(5), rng.normal(size=5)
        rows, columns = 10.0 ** rng.integers(-60, 60, (2, 5))
        big = a * rows[:, None] * columns
        result = solve(var(big), var(b * rows))
        exact = exact_solve(big, b * rows)
        assert result.x.values == pytest.approx(exact, rel=1e-12, abs=0)
        assert result.condition > 1e12
        assert result.scaled_condition < 1e4
        assert result.notes == ()


def test_extreme_numbers_do_not_overflow():
    result = solve(var([[1e300, 0], [0, 1e-300]]), var([2e300, 3e-300]))
    assert result.x.values == pytest.approx([2, 3], rel=1e-15)
    with pytest.raises(MatrixError, match="超出浮點數的範圍"):
        solve(var([[1e-200]]), var([1e200]))


def test_ill_conditioned_warns_and_the_stated_error_is_a_bound():
    """希爾伯特矩陣的誤差遠大於捨入誤差，殘差卻很小；說明的放大倍數須能涵蓋實際誤差。"""
    noted = []
    for n in range(2, 12):
        a = scipy.linalg.hilbert(n)
        b = np.ones(n)
        result = solve(var(a), var(b))
        exact = exact_solve(a, b)
        error = np.abs(result.x.values - exact).max() / np.abs(exact).max()
        assert error <= n * EPS * result.scaled_condition
        assert np.abs(result.residual.values).max() <= 10 * n * EPS * np.abs(exact).max()
        noted.append(bool(result.notes))
        assert bool(result.notes) == (result.scaled_condition >= 1e6)
        if result.notes:
            assert "條件數不佳" in result.notes[0]
    assert noted[0] is False and noted[-1] is True
    digits = -math.log10(error)
    said = int(result.notes[0].split("約剩 ")[1].split(" ")[0])
    assert said <= digits


@pytest.mark.parametrize(
    "matrix, text",
    [
        ([[1, 2, 1], [2, 4, 1], [3, 6, 5]], "第 1、2 欄"),
        ([[1, 0], [2, 0]], "第 2 欄全部是 0"),
        ([[0, 0], [0, 0]], "秩 0"),
        ([[1, 1e30], [1e-30, 1]], "第 1、2 欄"),
        ([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], "第 1、2、3 欄"),  # 只差捨入
    ],
)
def test_singular_is_refused_with_the_columns(matrix, text):
    with pytest.raises(MatrixError, match="奇異矩陣") as caught:
        solve(var(matrix), var(np.ones(len(matrix)), name="b"))
    assert text in str(caught.value)


def test_many_dependent_columns_are_shortened():
    with pytest.raises(MatrixError, match="1、2、3、4、5、6、7、8 等 12 欄"):
        solve(var(np.ones((12, 12))), var(np.ones(12)))


def test_several_right_sides_and_time_series():
    a = np.array([[2.0, 1], [1, 3]])
    b = np.array([[1.0, 2, 3], [4, 5, 6]])
    together = solve(var(a), var(b)).x.values
    assert together.shape == (2, 3)
    for i in range(3):
        assert together[:, i] == pytest.approx(exact_solve(a, b[:, i]), rel=1e-15)
    single = solve(var(a), var(b[:, :1]))  # 只有一欄的矩陣仍是矩陣
    assert single.x.shape == single.residual.shape == (2, 1)
    time = [0.0, 0.5, 2.0]
    series = solve(var(a, "V/N"), var(b.T, "V", "讀值", time=time), "F")
    assert series.x.values == pytest.approx(together.T, rel=1e-15)
    assert series.x.time.tolist() == series.residual.time.tolist() == time
    assert series.x.shape == (2,)
    assert conversion(series.x.unit, "N").factor == 1


def test_time_series_as_long_as_the_matrix():
    """時刻數和未知數相同時，仍依時刻而不是依欄計算。"""
    a = np.array([[2.0, 1], [0, 1]])
    x = solve(var(a), var([[3.0, 1], [5, 3]], time=[0, 1])).x
    assert x.values.tolist() == [[1, 1], [1, 3]]


def test_complex_impedances():
    """1 V、角頻率 1000 rad/s 的 RLC 串聯：I = V / (R + jωL + 1/(jωC))。"""
    z = np.array([[10 + 1j * (1000 * 0.02 - 1 / (1000 * 1e-4))]])
    current = solve(var(z, "ohm"), var([1.0], "V")).x
    assert current.values[0] == pytest.approx(1 / (10 + 10j), rel=1e-15)
    rng = np.random.default_rng(7)
    imaginary = solve(var([[1e-30j, 0], [0, 1e30j]]), var([1e-30, 2e30]))
    assert imaginary.x.values == pytest.approx([-1j, -2j], rel=1e-15) and imaginary.notes == ()
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    x = rng.normal(size=4) + 1j * rng.normal(size=4)
    assert solve(var(a), var(a @ x)).x.values == pytest.approx(x, rel=1e-12)


def test_units_missing_or_temperature():
    result = solve(var([[2.0]], "ohm", "R"), var([4.0], name="U"))
    assert result.x.unit is None
    assert "「U」沒有指定單位" in result.notes[0]
    result = solve(var([[2.0]], name="R"), var([4.0], "V", "U"))
    assert "「R」沒有指定單位" in result.notes[0]

    # 熱導矩陣的解是溫度或溫差，不能得知，因此說明。
    rise = solve(var([[2.0]], "W/K"), var([4.0], "W"))
    assert rise.x.temperature is Temperature.DIFFERENCE
    assert rise.x.to("K").values == pytest.approx([2])
    assert "當成溫差" in rise.notes[0]

    absolute = var([300.0], "K", "T", temperature=Temperature.ABSOLUTE)
    mixed = solve(var([[2.0]], "1"), absolute)
    assert mixed.x.temperature is Temperature.ABSOLUTE and mixed.notes == ()
    assert mixed.residual.temperature is Temperature.DIFFERENCE
    drop = var([30.0], "degC", "T", temperature=Temperature.DIFFERENCE)
    assert solve(var([[2.0]], "1"), drop).x.to("K").values == pytest.approx([15])
    with pytest.raises(MatrixError, match="零點不是絕對零度"):
        solve(var([[2.0]], "1"), var([30.0], "degC", temperature=Temperature.ABSOLUTE))


def test_results_do_not_change_the_input():
    a, b = var([[3.0, 1], [1, 2]]), var([1.0, 2])
    before = a.values.copy(), b.values.copy()
    for run in (solve, least_squares):
        run(a, b)
    for run in (eigen, lu, qr, cholesky, svd):
        run(a)
    assert np.array_equal(a.values, before[0]) and np.array_equal(b.values, before[1])


# --- 最小平方 ---


def test_line_fit_by_hand():
    """(0,1)、(1,3)、(2,4)、(3,4) 的直線：斜率 1、截距 1.5，殘差 -0.5、0.5、0.5、-0.5。"""
    result = least_squares(var([[1, 0], [1, 1], [1, 2], [1, 3]]), var([1, 3, 4, 4]))
    assert result.x.values == pytest.approx([1.5, 1], rel=1e-14)
    assert result.residual.values == pytest.approx([-0.5, 0.5, 0.5, -0.5], abs=1e-14)
    assert result.rank == 2 and result.notes == ()


def test_least_squares_matches_exact_normal_equations():
    rng = np.random.default_rng(8)
    for _ in range(30):
        m, n = int(rng.integers(5, 12)), int(rng.integers(1, 5))
        a = rng.integers(-9, 10, (m, n)) / 8  # 乘積可以完整表示，正規方程式因此沒有捨入誤差
        b = rng.integers(-9, 10, m) / 8
        if np.linalg.matrix_rank(a) < n:
            continue
        result = least_squares(var(a), var(b))
        assert result.x.values == pytest.approx(exact_solve(a.T @ a, a.T @ b), abs=1e-12)
        assert a.T @ result.residual.values == pytest.approx(np.zeros(n), abs=1e-12)


def test_least_squares_columns_of_very_different_size():
    rng = np.random.default_rng(9)
    a, b = rng.normal(size=(20, 3)), rng.normal(size=20)
    columns = np.array([1e-150, 1.0, 1e150])
    plain = least_squares(var(a), var(b))
    big = least_squares(var(a * columns), var(b * 1e100))
    assert big.x.values * columns / 1e100 == pytest.approx(plain.x.values, rel=1e-12, abs=0)
    assert big.notes == () and big.rank == 3


def test_coefficients_from_time_series():
    """由加速度與速度估計質量 2 與阻尼 0.5：F = m a + c v。"""
    time = np.linspace(0, 3, 50)
    terms = np.column_stack([np.cos(time), np.sin(time)])
    force = terms @ [2.0, 0.5]
    result = least_squares(
        var(terms, "m/s**2", "項", time=time), var(force, "N", "F", time=time), "係數"
    )
    assert result.x.values == pytest.approx([2, 0.5], rel=1e-13)
    assert result.x.time is None and result.x.to("kg").values[0] == pytest.approx(2)
    assert result.residual.time.tolist() == time.tolist() and result.residual.shape == ()
    pair = least_squares(
        var(terms, time=time), var(np.column_stack([force, -force]), time=time)
    ).x.values
    assert pair == pytest.approx(np.array([[2, -2], [0.5, -0.5]]), rel=1e-13)
    # 每個時刻只有一個數值時，就是只有一個係數。
    one = least_squares(var(time, time=time), var(3 * time, time=time))
    assert one.x.values == pytest.approx([3])


def test_overdetermined_at_each_time():
    a = np.array([[1.0, 0], [1, 1], [1, 2]])
    b = np.array([[1.0, 2, 3], [0, 0, 3]])
    result = least_squares(var(a), var(b, time=[0, 1]))
    assert result.x.values == pytest.approx(np.array([[1, 1], [-0.5, 1.5]]), abs=1e-14)
    assert result.residual.values[1] == pytest.approx([0.5, -1, 0.5], abs=1e-14)


def test_insufficient_data_is_refused_unless_minimum_norm():
    a, b = var([[1, 2], [2, 4], [3, 6]]), var([1, 2, 4], name="b")
    with pytest.raises(MatrixError, match="秩只有 1。第 1、2 欄"):
        least_squares(a, b)
    # 方向 (1, 2) 上的係數是 17/14 除以 5。
    result = least_squares(a, b, minimum_norm=True)
    assert result.x.values == pytest.approx([17 / 70, 34 / 70], rel=1e-14)
    assert result.rank == 1 and "長度最小" in result.notes[0]
    with pytest.raises(MatrixError, match="有 3 個未知數"):
        least_squares(var([[1, 2, 3]]), var([14.0]))
    wide = least_squares(var([[1, 2, 3]]), var([14.0]), minimum_norm=True)
    assert wide.x.values == pytest.approx([1, 2, 3], rel=1e-14)
    zero = least_squares(var(np.zeros((3, 2))), var([1.0, 2, 3]), minimum_norm=True)
    assert zero.x.values.tolist() == [0, 0] and zero.rank == 0 and len(zero.notes) == 1


def test_minimum_norm_matches_the_pseudoinverse():
    rng = np.random.default_rng(10)
    for trial in range(60):
        m, n = rng.integers(2, 8, 2)
        r = int(rng.integers(1, min(m, n) + 1))
        a = rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) * 10.0 ** rng.integers(-2, 3, n)
        b = rng.normal(size=(m, 2)) * 10.0 ** rng.integers(-3, 3)
        if trial % 2:  # 各列乘上不同的相位，右側也是複數
            a = a * np.exp(1j * np.arange(m))[:, None] * np.exp(2j * np.arange(n) ** 2)
            b = b * (1 + 2j)
        result = least_squares(var(a), var(b), minimum_norm=True)
        expected = np.linalg.pinv(a, rcond=1e-11) @ b
        assert result.rank == r
        assert np.abs(result.x.values - expected).max() <= 1e-9 * np.abs(expected).max()


def test_nearly_dependent_columns_are_noted():
    time = np.linspace(0, 1, 30)
    a = np.column_stack([time, time + 1e-8 * np.cos(9 * time)])
    result = least_squares(var(a), var(time))
    assert "幾乎是其他欄的組合" in result.notes[0]


# --- 特徵值 ---


def test_eigenvalues_of_spring_chain():
    """兩端固定的 n 個質量：特徵值是 2 - 2cos(kπ/(n+1))，特徵向量是正弦。"""
    n = 6
    a = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    result = eigen(var(a, "N/m", "K"))
    k = np.arange(1, n + 1)
    assert result.symmetric and result.notes == ()
    assert result.values.values == pytest.approx(2 - 2 * np.cos(k * np.pi / (n + 1)), rel=1e-13)
    assert result.values.unit == "N/m" and result.vectors.unit == "1"
    shapes = np.sin(np.outer(k, k) * np.pi / (n + 1)) * math.sqrt(2 / (n + 1))
    vectors = result.vectors.values
    assert np.abs(np.sum(shapes * vectors, axis=0)) == pytest.approx(np.ones(n))
    # 左右對稱，最大的元素有兩個：以第一個為正，不受捨入誤差影響。
    for column, shape in zip(vectors.T, shapes.T, strict=True):
        first = np.flatnonzero(np.abs(shape) > np.abs(shape).max() - 1e-9)[0]
        assert column[first] > 0
    assert result.conditions.tolist() == [1] * n


def test_eigenvalues_of_damped_oscillator():
    """狀態矩陣的特徵值是 -ζω ± jω√(1-ζ²)；角頻率很大時也不誤報。"""
    for w in (1.0, 1e3, 1e8):
        result = eigen(var([[0, 1], [-w * w, -0.4 * w]], "1/s"))
        real, imag = -0.2 * w, w * math.sqrt(0.96)
        expected = np.array([real - 1j * imag, real + 1j * imag])
        assert result.values.values == pytest.approx(expected, rel=1e-13)
        assert result.notes == () and not result.symmetric
        assert result.uncertainty.max() < 1e-13 * w


def test_random_eigenproblems():
    rng = np.random.default_rng(11)
    for trial in range(40):
        n = int(rng.integers(1, 8))
        a = rng.normal(size=(n, n)) * 10.0 ** rng.integers(-5, 5)
        if trial % 4 == 1:
            a = a + a.T
        elif trial % 4 == 2:
            a = a + 1j * rng.normal(size=(n, n))
        elif trial % 4 == 3:
            a = a + 1j * rng.normal(size=(n, n))
            a = a + a.conj().T
        result = eigen(var(a))
        values, vectors = result.values.values, result.vectors.values
        size = np.linalg.norm(a)
        assert np.abs(a @ vectors - vectors * values).max() < 1e-13 * size * n
        assert np.linalg.norm(vectors, axis=0) == pytest.approx(np.ones(n))
        for column in vectors.T:
            largest = column[np.argmax(np.abs(column))]
            assert largest.real > 0 and abs(largest.imag) < 1e-15
        # 條件數另外由特徵向量的反矩陣計算：反矩陣的各列就是左特徵向量。
        balanced = scipy.linalg.matrix_balance(a, permute=False)[0]
        w, v = np.linalg.eig(balanced)
        expected = np.linalg.norm(np.linalg.inv(v), axis=1) * np.linalg.norm(v, axis=0)
        nearest = np.argmin(np.abs(w[:, None] - values), axis=0)
        assert result.conditions == pytest.approx(expected[nearest], rel=1e-9)
        assert values.sum() == pytest.approx(np.trace(a), abs=1e-12 * size)
        assert values.tolist() == sorted(values.tolist(), key=lambda v: (v.real, v.imag))
        assert result.symmetric == (n == 1 and trial % 4 != 2 or trial % 4 in (1, 3))


def test_eigenvalue_condition_by_perturbation():
    """二階矩陣的條件數是 √(1 + d²/Δ²)：Δ 是特徵值的差，d² 是元素平方和減去特徵值平方和。"""
    a = np.array([[0, 1], [-1, 2.5]])  # 特徵值 0.5 與 2，d² = 8.25 - 4.25
    result = eigen(var(a))
    assert result.values.values == pytest.approx([0.5, 2], rel=1e-14)
    assert result.conditions == pytest.approx([5 / 3, 5 / 3], rel=1e-13)
    assert result.uncertainty == pytest.approx([5 / 3 * EPS * 8.25**0.5] * 2, rel=1e-12, abs=0)
    # 加上不相干的 9 之後，條件數仍對應原本的特徵值。
    larger = eigen(var([[9, 0, 0], [0, 0, 1], [0, -1, 2.5]]))
    assert larger.conditions == pytest.approx([5 / 3, 5 / 3, 1], rel=1e-13)
    assert not larger.conditions.flags.writeable and not larger.uncertainty.flags.writeable
    # 隨機改變矩陣時，特徵值的變化不超過這個倍數，最大的變化也接近它。
    rng = np.random.default_rng(12)
    ratios = []
    for _ in range(300):
        noise = rng.normal(size=(2, 2))
        noise *= 1e-7 / np.linalg.norm(noise)
        moved = np.sort(np.linalg.eigvals(a + noise))
        ratios.append(np.abs(moved - [0.5, 2]).max() / 1e-7)
    assert 0.8 * 5 / 3 < max(ratios) <= 5 / 3 * (1 + 1e-5)


def test_repeated_eigenvalues_without_vectors_are_noted():
    """(s+1)³ 的伴隨矩陣：三個特徵值都是 -1，計算結果卻相差約 1e-5。"""
    result = eigen(var([[0, 1, 0], [0, 0, 1], [-1, -3, -3]]))
    error = np.abs(result.values.values + 1).max()
    assert 1e-7 < error < 1e-4
    assert result.uncertainty.max() > error / 10
    assert "很敏感" in result.notes[0]
    exact = eigen(var([[1.0, 1], [0, 1]]))
    assert exact.values.values.tolist() == [1, 1] and exact.notes
    # 重複但不缺少特徵向量時沒有問題。
    assert eigen(var(np.eye(3) * 2)).notes == ()


def test_almost_symmetric_is_noted():
    result = eigen(var([[2.0, 1], [1 + 1e-12, 2]]))
    assert not result.symmetric and "只差很小的量" in result.notes[0]
    assert eigen(var([[2.0, 1], [1.1, 2]])).notes == ()


def test_eigen_of_extreme_numbers():
    result = eigen(var([[2e300, 1e300], [1e300, 2e300]]))
    assert result.values.values == pytest.approx([1e300, 3e300], rel=1e-15)
    assert result.uncertainty == pytest.approx([3e300 * EPS] * 2)
    huge = var(np.full((2, 2), 1.7e308))
    for run in (eigen, qr):
        with pytest.raises(MatrixError, match="超出浮點數的範圍"):
            run(huge)


def test_real_eigenvalues_of_a_complex_matrix():
    result = eigen(var([[1, 1j], [0, 2]]))  # 特徵向量是 (1, 0) 與 (1j, 1)/√2
    assert result.values.values == pytest.approx([1, 2])
    a, v = np.array([[1, 1j], [0, 2]]), result.vectors.values
    assert a @ v == pytest.approx(v * result.values.values)


# --- 分解 ---


def matrices():
    rng = np.random.default_rng(13)
    for shape in ((4, 4), (6, 3), (3, 6), (1, 1)):
        yield rng.normal(size=shape)
        yield rng.normal(size=shape) + 1j * rng.normal(size=shape)


def test_decompositions_restore_the_matrix():
    for a in matrices():
        n = min(a.shape)
        p, lower, upper = (f.values for f in lu(var(a)).factors)
        assert p @ lower @ upper == pytest.approx(a, abs=1e-14)
        assert np.array_equal(p @ p.T, np.eye(len(a)))
        assert np.array_equal(lower, np.tril(lower)) and np.array_equal(upper, np.triu(upper))
        assert np.all(np.diagonal(lower) == 1)

        q, r = (f.values for f in qr(var(a)).factors)
        assert q @ r == pytest.approx(a, abs=1e-14)
        assert q.conj().T @ q == pytest.approx(np.eye(n), abs=1e-14)
        assert np.array_equal(r, np.triu(r))
        assert np.all(np.diagonal(r).real >= 0)
        assert np.abs(np.diagonal(r).imag).max() < 1e-15

        result = svd(var(a))
        u, s, v = (f.values for f in result.factors)
        assert u * s @ v.conj().T == pytest.approx(a, abs=1e-14)
        assert u.conj().T @ u == pytest.approx(np.eye(n), abs=1e-14)
        assert v.conj().T @ v == pytest.approx(np.eye(n), abs=1e-14)
        assert np.all(np.diff(s) <= 0) and np.all(s >= 0)
        assert result.condition == pytest.approx(s[0] / s[-1])
        assert result.rank == n and result.notes == ()

        if len(a) >= a.shape[1]:
            gram = a.conj().T @ a
            gram = (gram + gram.conj().T) / 2
            (factor,) = cholesky(var(gram)).factors
            assert factor.values @ factor.values.conj().T == pytest.approx(gram, abs=1e-13)
            assert factor.values.conj().T == pytest.approx(r, abs=1e-12)  # AᴴA = RᴴR


def test_decompositions_by_hand():
    (factor,) = cholesky(var([[4, 2], [2, 10]], "N/m")).factors
    assert factor.values == pytest.approx(np.array([[2, 0], [1, 3]]))
    assert conversion(factor.unit, "N**0.5/m**0.5").factor == pytest.approx(1)
    q, r = qr(var([[3, 1], [4, 2]], "V")).factors
    assert q.values == pytest.approx(np.array([[0.6, -0.8], [0.8, 0.6]]))
    assert r.values == pytest.approx(np.array([[5, 2.2], [0, 0.4]]))
    assert (q.unit, r.unit) == ("1", "V")
    p, lower, upper = lu(var([[1, 2], [4, 4]], "V")).factors
    assert p.values.tolist() == [[0, 1], [1, 0]]
    assert lower.values.tolist() == [[1, 0], [0.25, 1]]
    assert upper.values.tolist() == [[4, 4], [0, 1]]
    assert (p.unit, lower.unit, upper.unit) == ("1", "1", "V")
    u, s, v = svd(var([[0, 3], [2, 0]], "K", temperature=Temperature.ABSOLUTE)).factors
    assert s.values == pytest.approx([3, 2])
    assert s.temperature is Temperature.DIFFERENCE
    assert (u.unit, s.unit, v.unit) == ("1", "K", "1")
    assert svd(var([[1.0]])).factors[0].unit is None


def test_decomposition_notes():
    result = lu(var([[1, 2], [2, 4]]))
    assert result.rank == 1 and "秩是 1，少於 2" in result.notes[0]
    result = qr(var([[1, 0], [0, 1e-7]]))
    assert result.condition == pytest.approx(1e7) and "條件數不佳" in result.notes[0]
    assert svd(var(np.zeros((2, 2)))).rank == 0
    assert svd(var(np.zeros((2, 2)))).condition == math.inf


def test_cholesky_refuses():
    with pytest.raises(MatrixError, match="第 1 列第 2 欄和第 2 列第 1 欄不同"):
        cholesky(var([[1.0, 2], [3, 9]]))
    with pytest.raises(MatrixError, match="最小的特徵值約 -1"):
        cholesky(var([[1.0, 2], [2, 1]]))
    with pytest.raises(MatrixError, match="不對稱"):
        cholesky(var([[1.0, 1j], [1j, 9]]))  # 對稱但不是 Hermitian


# --- 不能計算的輸入 ---


@pytest.mark.parametrize(
    "a, b, text",
    [
        (var([[1.0, 2], [3, math.nan]]), var([1.0, 2]), "第一個在第 2 列、第 2 欄"),
        (var([[1.0]]), var([math.inf], name="b"), "「b」含有 1 個 NaN 或無限大，第一個在第 1 列"),
        (var([[1.0, 2]]), var([1.0]), "1 列 2 欄的矩陣，不是方陣"),
        (var([1.0, 2]), var([1.0]), "長度 2 的向量，不是矩陣"),
        (var(3.0), var([1.0]), "一個數值，不是矩陣"),
        (var([[1.0]], time=[0]), var([1.0]), "時間序列，不是矩陣"),
        (var([[True]]), var([1.0]), "不是數值"),
        (var([[1]], enum=EnumSpec("E", {1: "一"})), var([1.0]), "不是數值"),
        (var(np.zeros((0, 0))), var(np.zeros(0)), "沒有資料"),
        (var(np.eye(2)), var([1.0, 2, 3], name="b"), "「b」是長度 3 的向量，但「A」有 2 列"),
        (var(np.eye(2)), var(1.0, name="b"), "「b」是一個數值"),
        (
            var(np.eye(2)),
            var([1.0, 2], name="b", time=[0, 1]),
            "每個時刻是一個數值，但「A」有 2 列",
        ),
    ],
)
def test_refused_input(a, b, text):
    with pytest.raises(MatrixError) as caught:
        solve(a, b)
    assert text in str(caught.value) and caught.value.fix


def test_least_squares_refuses_unrelated_time():
    a = var([[1.0], [2]], time=[0, 1])
    for b in (var([1.0, 2]), var([1.0, 2], time=[0, 2]), var([1.0], time=[0])):
        with pytest.raises(MatrixError, match="不是時刻相同的時間序列"):
            least_squares(a, b)
    with pytest.raises(MatrixError, match="每個時刻是矩陣"):
        least_squares(var(np.ones((2, 1, 1)), time=[0, 1]), var([1.0, 2], time=[0, 1]))
    with pytest.raises(MatrixError, match="「b」每個時刻是矩陣"):
        least_squares(a, var(np.ones((2, 1, 1)), name="b", time=[0, 1]))


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 線性代數\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
