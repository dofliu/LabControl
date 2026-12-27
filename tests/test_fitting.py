"""曲線擬合：和 NIST 認證值、有理數的精確解比對，並以大量亂數資料確認信賴區間的涵蓋率。"""

import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.stats

from labcontrol.analysis.fitting import MAX_DEGREE, FitError, fit_linear, fit_polynomial
from labcontrol.analysis.interpolation import resample
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.core.units import Temperature, conversion

NIST = Path(__file__).parent / "data" / "nist"
ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE


def var(name, values, unit=None, **more):
    return Variable(name, np.asarray(values), unit, **more)


def numbers(fit):
    """係數與標準誤差。"""
    items = fit.coefficients.values()
    return (
        np.array([float(c.value.values) for c in items]),
        np.array([c.standard_error for c in items]),
    )


def exact_fit(design, y):
    """以有理數解正規方程式：係數、殘差平方和與 (AᵀA)⁻¹ 的對角線。"""
    a = [[Fraction(v) for v in row] for row in design]
    b = [Fraction(v) for v in y]
    n = len(a[0])
    rows = [
        [sum(row[i] * row[j] for row in a) for j in range(n)]
        + [sum(row[i] * v for row, v in zip(a, b, strict=True))]
        + [Fraction(int(i == j)) for j in range(n)]
        for i in range(n)
    ]
    for i in range(n):
        pivot = next(k for k in range(i, n) if rows[k][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i:
                rows[k] = [v - rows[k][i] * w for v, w in zip(rows[k], rows[i], strict=True)]
    x = [row[n] for row in rows]
    squares = sum(
        (v - sum(p * q for p, q in zip(row, x, strict=True))) ** 2
        for row, v in zip(a, b, strict=True)
    )
    inverse = [float(rows[i][n + 1 + i]) for i in range(n)]
    return np.array([float(v) for v in x]), float(squares), np.array(inverse)


# --- 和獨立的依據比對 ---


def read_nist(name):
    lines = (NIST / f"{name}.dat").read_text("ascii").splitlines()
    certified = [
        (float(m[1]), float(m[2]))
        for line in lines[30:60]
        if (m := re.match(r"\s+B\d+\s+(\S+)\s+(\S+)\s*$", line))
    ]
    text = "\n".join(lines[30:60])
    deviation = float(re.search(r"Standard Deviation\s+(\d\S+)", text)[1])
    r_squared = float(re.search(r"R-Squared\s+(\S+)", text)[1])
    start = max(i for i, line in enumerate(lines) if line.startswith("Data:")) + 1
    data = np.array([[float(v) for v in line.split()] for line in lines[start:] if line.strip()])
    return data[:, 0], data[:, 1:], certified, deviation, r_squared


@pytest.mark.parametrize("name", ["Norris", "Pontius", "Longley", "NoInt1", "Filip"])
def test_nist_certified_values(name):
    """認證值有 15 位；Filip 是十次多項式，直接計算時許多軟體連 1 位都不對。"""
    y, x, certified, deviation, r_squared = read_nist(name)
    if name == "Longley":
        terms = {f"b{i}": var(f"x{i}", column) for i, column in enumerate(x.T)}
        fit = fit_linear(var("y", y), terms, constant=True)
        certified = certified[1:] + certified[:1]
    elif name == "NoInt1":
        fit = fit_linear(var("y", y), {"b": var("x", x[:, 0])})
    else:
        fit = fit_polynomial(var("x", x[:, 0]), var("y", y), len(certified) - 1)
    values, errors = numbers(fit)
    expected = np.array(certified)
    assert values == pytest.approx(expected[:, 0], rel=1e-11, abs=0)
    assert errors == pytest.approx(expected[:, 1], rel=1e-11, abs=0)
    assert fit.residual_std == pytest.approx(deviation, rel=1e-11, abs=0)
    assert fit.r_squared == pytest.approx(r_squared, rel=1e-13, abs=0)
    assert fit.freedom == len(y) - len(certified)


def test_random_polynomials_match_rational_arithmetic():
    rng = np.random.default_rng(1)
    for _ in range(40):
        degree = int(rng.integers(0, 5))
        x = rng.uniform(-1, 1, degree + int(rng.integers(3, 20))) + rng.uniform(-3, 3)
        y = rng.normal(size=len(x)) * 10.0 ** rng.integers(-5, 5)
        fit = fit_polynomial(var("x", x), var("y", y), degree)
        powers = [[Fraction(v) ** k for k in range(degree + 1)] for v in x]
        exact, squares, inverse = exact_fit(powers, y)
        values, errors = numbers(fit)
        size = np.abs(exact).max()
        assert np.abs(values - exact).max() < 1e-9 * size
        std = math.sqrt(squares / fit.freedom)
        assert fit.residual_std == pytest.approx(std, rel=1e-11, abs=0)
        assert errors == pytest.approx(std * np.sqrt(inverse), rel=1e-9, abs=0)
        base = sum((Fraction(v) - sum(map(Fraction, y)) / len(y)) ** 2 for v in y)
        assert fit.r_squared == pytest.approx(1 - squares / float(base), rel=1e-11, abs=1e-12)


def test_random_combinations_match_rational_arithmetic():
    """有常數項與沒有常數項；各變數的大小與偏移相差很大。"""
    rng = np.random.default_rng(2)
    for case in range(60):
        count, unknowns = int(rng.integers(8, 30)), int(rng.integers(1, 5))
        x = rng.normal(size=(count, unknowns)) + rng.uniform(-5, 5, unknowns)
        x *= 10.0 ** rng.integers(-30, 30, unknowns)
        y = rng.normal(size=count) + 3
        constant = case % 2 == 0
        design = [[*row, 1.0] if constant else list(row) for row in x]
        exact, squares, inverse = exact_fit(design, y)
        terms = {f"k{i}": var(f"x{i}", column) for i, column in enumerate(x.T)}
        fit = fit_linear(var("y", y), terms, constant=constant)
        values, errors = numbers(fit)
        std = math.sqrt(squares / fit.freedom)
        assert (np.abs(values - exact) < 1e-10 * std * np.sqrt(inverse)).all()
        assert errors == pytest.approx(std * np.sqrt(inverse), rel=1e-10, abs=0)
        base = float(np.sum((y - y.mean()) ** 2 if constant else y**2))
        total = count - 1 if constant else count
        assert fit.r_squared == pytest.approx(1 - squares / base, rel=1e-10, abs=1e-12)
        adjusted = 1 - (squares / fit.freedom) / (base / total)
        assert fit.adjusted_r_squared == pytest.approx(adjusted, rel=1e-10, abs=1e-12)


def test_straight_line_by_hand():
    """x = 0…3、y = 1、3、4、8：斜率 11/5、截距 7/10，殘差平方和 9/5，自由度 2。"""
    fit = fit_polynomial(var("x", [0, 1, 2, 3]), var("y", [1, 3, 4, 8]), 1, confidence=0.9)
    values, errors = numbers(fit)
    assert list(fit.coefficients) == ["c0", "c1"]
    assert values == pytest.approx([0.7, 2.2], rel=1e-14)
    assert fit.fitted.values == pytest.approx([0.7, 2.9, 5.1, 7.3], rel=1e-14)
    assert fit.residual.values == pytest.approx([0.3, 0.1, -1.1, 0.7], abs=1e-14)
    assert fit.freedom == 2
    assert fit.residual_std == pytest.approx(math.sqrt(0.9))
    # Sxx = 5，x 的平均 1.5：截距的變異數是 0.9 (1/4 + 2.25/5)，斜率是 0.9/5。
    assert errors == pytest.approx([math.sqrt(0.63), math.sqrt(0.18)])
    # 自由度 2 的 t 分布有公式：t = (2p-1) √(2 / (1-(2p-1)²))，p = 0.95。
    t = 0.9 * math.sqrt(2 / (1 - 0.81))
    slope = fit["c1"]
    assert slope.low == pytest.approx(2.2 - t * math.sqrt(0.18))
    assert slope.high == pytest.approx(2.2 + t * math.sqrt(0.18))
    assert fit.r_squared == pytest.approx(1 - 1.8 / 26)
    assert fit.adjusted_r_squared == pytest.approx(1 - 0.9 / (26 / 3))
    # 截距與斜率的相關係數 = -平均 / √(x² 的平均)
    assert fit.correlation[0, 1] == pytest.approx(-1.5 / math.sqrt(3.5))
    assert np.diagonal(fit.correlation) == pytest.approx(1)
    assert fit.confidence == 0.9
    with pytest.raises(ValueError, match="read-only"):
        fit.correlation[0, 1] = 0


# --- 信賴區間的涵蓋率 ---


def covered(hits, count, level):
    """實際的涵蓋率和標示的相差在 4 倍標準差以內；正確時誤判的機率約萬分之一。"""
    return abs(hits / count - level) < 4 * math.sqrt(level * (1 - level) / count)


@pytest.mark.parametrize("level", [0.8, 0.95])
def test_coverage_of_polynomial(level):
    """只有 7 筆資料，因此誤用常態分布或錯誤的自由度都會明顯不符。"""
    rng = np.random.default_rng(3)
    x = np.array([10.0, 10.5, 11, 12, 13, 14.5, 15])
    true = np.array([2.0, -0.4, 0.05])
    at = np.array([10.2, 13.3])
    exact, exact_at = (np.polynomial.polynomial.polyval(v, true) for v in (x, at))
    count = 3000
    hits, inside, fresh = np.zeros(3), np.zeros(2), np.zeros(2)
    for _ in range(count):
        y = var("y", exact + rng.normal(0, 0.3, len(x)))
        fit = fit_polynomial(var("x", x), y, 2, confidence=level)
        items = fit.coefficients.values()
        hits += [c.low <= t <= c.high for c, t in zip(items, true, strict=True)]
        near = fit.predict(var("x", at))
        inside += (near.low.values <= exact_at) & (exact_at <= near.high.values)
        again = exact_at + rng.normal(0, 0.3, 2)
        fresh += (near.new_low.values <= again) & (again <= near.new_high.values)
    for total in (*hits, *inside, *fresh):
        assert covered(total, count, level), (hits, inside, fresh)


@pytest.mark.parametrize("constant", [False, True])
def test_coverage_of_mass_and_damping(constant):
    """由加速度與速度估計質量與阻尼；真實值是 2 kg、0.8 N·s/m，偏移 0.5 N。"""
    rng = np.random.default_rng(4)
    time = np.linspace(0, 3, 9)
    speed = var("v", np.sin(2 * time), "m/s", time=time)
    acceleration = var("a", 2 * np.cos(2 * time), "m/s**2", time=time)
    true = {"質量": 2.0, "阻尼": 0.8} | ({"常數": 0.5} if constant else {})
    exact = 2 * acceleration.values + 0.8 * speed.values + (0.5 if constant else 0)
    count, hits = 3000, dict.fromkeys(true, 0)
    for _ in range(count):
        force = var("F", exact + rng.normal(0, 0.2, len(time)), "N", time=time)
        fit = fit_linear(force, {"質量": acceleration, "阻尼": speed}, constant=constant)
        for name, value in true.items():
            hits[name] += fit[name].low <= value <= fit[name].high
    assert all(covered(h, count, 0.95) for h in hits.values()), hits


# --- 單位與溫度 ---


def test_units_of_mass_and_damping():
    time = [0, 0.1, 0.2, 0.3]
    fit = fit_linear(
        var("F", [2.0, 1, 0.5, 3], "N", time=time),
        {
            "質量": var("a", [100, 20, 30, 90], "cm/s**2", time=time),
            "阻尼": var("v", [0, 5, 1, 2], "m/s", time=time),
        },
        constant=True,
    )
    for name, unit in {"質量": "N/(cm/s**2)", "阻尼": "N*s/m", "常數": "N"}.items():
        assert conversion(fit[name].value.unit, unit).factor == pytest.approx(1, rel=1e-14)
    kilogram = fit["質量"].value.to("kg").values
    assert kilogram == pytest.approx(100 * fit["質量"].value.values, rel=1e-13)
    assert (fit.fitted.name, fit.fitted.unit) == ("F_擬合", "N")
    assert (fit.residual.name, fit.residual.unit) == ("F_殘差", "N")
    assert np.array_equal(fit.residual.time, time) and np.array_equal(fit.fitted.time, time)
    Workspace([fit.fitted, fit.residual, *(c.value for c in fit.coefficients.values())])


def test_units_of_polynomial_over_time():
    y = var("h", [0, 4.9, 19.6, 44.1], "m", time=[0, 1, 2, 3])
    fit = fit_polynomial(None, y, 2)
    assert conversion(fit["c1"].value.unit, "m/s").factor == 1
    assert conversion(fit["c2"].value.unit, "m/s**2").factor == 1
    assert fit["c2"].value.values == pytest.approx(4.9)
    at = fit.predict(var("t", [500, 1500], "ms"))
    assert at.value.values == pytest.approx([1.225, 11.025])
    assert at.value.unit == "m" and at.value.time is None


def test_temperature_calibration():
    """y 是溫度時，常數項是溫度，其餘的係數、殘差是溫差；x 是溫度時也可以有常數項。"""
    volt = var("U", [0.5, 1, 1.5, 2], "V")
    celsius = var("T", [0.1, 49.9, 100, 150], "degC", temperature=ABSOLUTE)
    fit = fit_polynomial(volt, celsius, 1)
    assert (fit["c0"].value.unit, fit["c0"].value.temperature) == ("degC", ABSOLUTE)
    assert conversion(fit["c1"].value.unit, "K/V").factor == pytest.approx(1)
    assert fit.residual.temperature is DIFFERENCE and fit.fitted.temperature is ABSOLUTE
    kelvin = fit_polynomial(volt, celsius.to("K"), 1)
    assert fit["c0"].value.to("K").values == pytest.approx(kelvin["c0"].value.values)
    assert fit["c0"].standard_error == pytest.approx(kelvin["c0"].standard_error, rel=1e-9)

    back = fit_polynomial(celsius, volt, 1)
    assert conversion(back["c1"].value.unit, "V/K").factor == pytest.approx(1)
    warm = var("T", [323.15], "K", temperature=ABSOLUTE)
    same = var("T", [50.0], "degC", temperature=ABSOLUTE)
    expected = back.predict(same).value.values
    assert back.predict(warm).value.values == pytest.approx(expected, rel=1e-12)
    both = fit_linear(volt, {"k": celsius}, constant=True)
    assert both["k"].value.values == pytest.approx(back["c1"].value.values)

    ratio = var("r", [1.0, 2, 3, 4], "1")
    assert fit_linear(celsius, {"k": ratio}, constant=True)["k"].value.temperature is DIFFERENCE
    scaled = fit_linear(celsius.to("K"), {"k": ratio})
    assert scaled["k"].value.temperature is ABSOLUTE
    for y, x in ((celsius, volt), (volt, celsius)):
        with pytest.raises(FitError, match="零點不是絕對零度"):
            fit_linear(y, {"k": x})


def test_missing_units():
    x, y = [1.0, 2, 4], [1.0, 3, 2]
    fit = fit_polynomial(var("x", x), var("y", y, "V"), 1)
    assert (fit["c0"].value.unit, fit["c1"].value.unit) == ("V", None)
    assert "「x」沒有指定單位" in fit.notes[0]
    fit = fit_polynomial(var("x", x, "s"), var("y", y), 1)
    assert (fit["c0"].value.unit, fit["c1"].value.unit) == (None, None)
    assert "「y」沒有指定單位" in fit.notes[0]
    assert fit_polynomial(var("x", x), var("y", y), 1).notes == ()


# --- 預測 ---


def test_prediction_matches_the_textbook_formula():
    x, y = np.array([1.0, 2, 4, 7, 8]), np.array([2.0, 3, 7, 9, 13])
    fit = fit_polynomial(var("x", x), var("y", y, "V"), 1)
    at = np.array([1.5, 8])
    result = fit.predict(var("x", at, time=[0, 1]))
    share = 1 / 5 + (at - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
    t = scipy.stats.t.ppf(0.975, 3)
    value = fit["c0"].value.values + fit["c1"].value.values * at
    assert result.value.values == pytest.approx(value)
    half, new = (t * fit.residual_std * np.sqrt(v) for v in (share, 1 + share))
    assert result.low.values == pytest.approx(value - half)
    assert result.high.values == pytest.approx(value + half)
    assert result.new_low.values == pytest.approx(value - new)
    assert result.new_high.values == pytest.approx(value + new)
    assert result.value.name == "y_預測"
    assert result.value.unit == result.new_low.unit == "V"
    assert list(result.high.time) == [0, 1]
    assert result.notes == ()
    outside = fit.predict(var("x", [0.9])), fit.predict(var("x", [8.1]))
    assert all("「x」超出擬合時的資料範圍" in p.notes[0] for p in outside)


def test_prediction_with_several_terms():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(2, 12))
    y = 2 * a - b + rng.normal(size=12)
    for constant in (False, True):
        terms = {"p": var("a", a), "q": var("b", b)}
        fit = fit_linear(var("y", y), terms, constant=constant)
        assert fit.predict(*terms.values()).value.values == pytest.approx(fit.fitted.values)
        with pytest.raises(FitError, match="需要 2 個變數，但提供了 1 個"):
            fit.predict(terms["p"])


def test_converted_range_is_not_extrapolation():
    x = var("x", [0.1, 0.7, 1.1], "m")
    fit = fit_polynomial(x, var("y", [1.0, 2, 4]), 1)
    for unit in ("mm", "inch", "ft", "km"):
        assert fit.predict(x.to(unit)).notes == ()
    rng = np.random.default_rng(12)
    changed = 0
    for _ in range(50):
        x = var("x", np.sort(rng.uniform(0.1, 1, 5)), "m")
        fit = fit_polynomial(x, var("y", rng.normal(size=5)), 1)
        changed += x.to("ft").to("m").values.max() > x.values.max()
        assert not any("超出" in note for note in fit.predict(x.to("ft")).notes)
    assert changed  # 確實有換算後略為超出的情形


def test_prediction_out_of_floating_point_range():
    fit = fit_polynomial(var("x", [1.0, 2, 3, 5]), var("y", np.array([1.0, 3, 4, 8]) * 1e300), 2)
    with pytest.raises(FitError, match="超出浮點數的範圍"):
        fit.predict(var("x", [1e10]))


def test_prediction_refuses_other_kinds_of_values():
    fit = fit_polynomial(var("x", [1.0, 2, 3], "s"), var("y", [1.0, 2, 4]), 1)
    with pytest.raises(WorkspaceError, match="「z」沒有指定單位"):
        fit.predict(var("z", [1.0]))
    with pytest.raises(LookupError):
        fit["沒有"]
    warm = var("T", [1.0, 2, 3], "K", temperature=ABSOLUTE)
    fit = fit_polynomial(warm, var("y", [1.0, 2, 4]), 1)
    with pytest.raises(WorkspaceError, match="一個是溫度，另一個是溫差"):
        fit.predict(var("T", [1.0], "K", temperature=DIFFERENCE))


# --- 不可靠的結果 ---


def test_values_far_from_zero():
    """x 在 100 萬附近：代入係數會損失有效位數，predict 不會。"""
    x = 1e6 + np.linspace(0, 1, 30)
    noise = np.random.default_rng(6).normal(0, 0.01, 30)
    y = 3 * (x - 1e6) ** 2 + noise
    fit = fit_polynomial(var("x", x), var("y", y), 2)
    near = np.polynomial.polynomial.polyfit(x - 1e6, y, 2)
    assert fit["c2"].value.values == pytest.approx(near[2], rel=1e-9)
    expected = np.polynomial.polynomial.polyval(x - 1e6, near)
    assert fit.predict(var("x", x)).value.values == pytest.approx(expected, abs=1e-10)
    assert "會損失約 12 位有效數字；改用 predict" in fit.notes[0]


def test_wrong_shape_of_curve_is_noted():
    x = np.linspace(0, 1, 50)
    y = np.exp(x) + np.random.default_rng(7).normal(0, 0.005, 50)
    order = np.random.default_rng(8).permutation(50)
    line = fit_polynomial(var("x", x[order]), var("y", y[order]), 1)
    assert "依「x」排列，相鄰的殘差有相同的趨勢" in line.notes[0]
    assert fit_polynomial(var("x", x[order]), var("y", y[order]), 3).notes == ()
    slow = fit_linear(var("y", y), {"k": var("x", x)}, constant=True)
    assert "依資料順序，相鄰的殘差" in slow.notes[0]


def test_independent_errors_are_seldom_noted():
    rng = np.random.default_rng(9)
    x = var("x", np.arange(40.0))
    noted = sum(
        bool(fit_polynomial(x, var("y", rng.normal(size=40)), 1).notes) for _ in range(2000)
    )
    assert noted <= 8  # 約千分之一，並容許亂數的變動


def test_exact_data_and_no_freedom():
    x = var("x", [1.0, 2, 3, 4, 5])
    fit = fit_polynomial(x, var("y", [3.0, 5, 7, 9, 11]), 1)
    assert "信賴區間沒有意義" in fit.notes[0]
    fit = fit_polynomial(x, var("y", np.array([3.0, 5, 7, 9, 11]) + [1e-9, -1e-9, 0, 1e-9, 0]), 1)
    assert fit.notes == ()
    fit = fit_polynomial(var("x", [1.0, 2]), var("y", [3.0, 5]), 1)
    assert numbers(fit)[0] == pytest.approx([1, 2])
    assert "無法估計誤差" in fit.notes[0]
    assert fit.freedom == 0 and math.isnan(fit.residual_std)
    slope = fit["c1"]
    assert all(map(math.isnan, (slope.standard_error, slope.low, slope.high)))
    assert math.isnan(fit.adjusted_r_squared)
    result = fit.predict(var("x", [1.5]))
    assert result.value.values == pytest.approx([4])
    assert np.isnan(result.low.values).all() and np.isnan(result.new_high.values).all()


def test_constant_data():
    y = var("y", [0.1, 0.1, 0.1])
    fit = fit_polynomial(var("x", [1.0, 2, 3]), y, 0)
    assert fit["c0"].value.values == pytest.approx(0.1)
    assert math.isnan(fit.r_squared) and math.isnan(fit.adjusted_r_squared)
    zero = fit_linear(var("y", [0.0, 0, 0]), {"k": var("x", [1.0, 2, 3])})
    assert zero["k"].value.values == 0 and math.isnan(zero.r_squared)
    average = fit_polynomial(var("x", [5.0, 5, 5]), var("y", [1.0, 2, 6]), 0)
    assert average["c0"].value.values == pytest.approx(3)
    assert average["c0"].standard_error == pytest.approx(math.sqrt(7 / 3))


def test_highest_degree_is_not_ill_conditioned():
    """資料足夠時，最高次也不誤報，x 的大小與位置都沒有影響。"""
    x = np.linspace(-1, 1, 200)
    y = var("y", np.random.default_rng(13).normal(size=200))
    results = []
    for size, center in ((1, 0), (0.501, 0), (3e-7, 1)):
        fit = fit_polynomial(var("x", center + size * x), y, MAX_DEGREE)
        assert not any("難以分辨" in note for note in fit.notes)
        results.append(fit.fitted.values)
    assert results[1] == pytest.approx(results[0], abs=1e-9)
    assert results[2] == pytest.approx(results[0], abs=1e-6)


def test_nearly_the_same_terms_are_noted():
    rng = np.random.default_rng(10)
    x = rng.normal(size=30)
    near = x + 1e-7 * rng.normal(size=30)
    y = var("y", x + rng.normal(0, 0.1, 30))
    fit = fit_linear(y, {"p": var("a", x), "q": var("b", near)}, constant=True)
    assert "難以分辨" in fit.notes[0]
    assert fit.correlation[0, 1] == pytest.approx(-1)
    assert fit["p"].standard_error > 1e4
    # 只是單位不同時不提醒。
    fit = fit_linear(
        y, {"p": var("a", x), "q": var("b", 1e-9 * rng.normal(size=30))}, constant=True
    )
    assert fit.notes == ()


@pytest.mark.parametrize("offset", [0, 300, 1e6])
def test_dependent_terms_are_refused(offset):
    """成比例的變數只剩捨入誤差的差別，即使離 0 很遠也不能當成有意義的資料。"""
    rng = np.random.default_rng(11)
    x = offset + rng.normal(size=20)
    y = var("y", rng.normal(size=20))
    terms = {"p": var("a", x), "其他": var("c", rng.normal(size=20)), "q": var("b", 3.3 * x)}
    for constant in (False, True):
        with pytest.raises(FitError, match="不能分辨係數「p、q」"):
            fit_linear(y, terms, constant=constant)


def test_terms_without_change_are_refused():
    y = var("y", [1.0, 2, 4])
    flat = {"k": var("x", [0.3, 0.1 + 0.2, 0.3])}
    with pytest.raises(FitError, match="「x」沒有變化，不能和常數項分辨，不能決定係數「k」"):
        fit_linear(y, flat, constant=True)
    assert fit_linear(y, flat)["k"].value.values == pytest.approx(7 / 0.9)
    with pytest.raises(FitError, match="「x」全部是 0，不能決定係數「k」"):
        fit_linear(y, {"k": var("x", [0.0, 0, 0])})
    with pytest.raises(FitError, match="只有 2 個不同的值，不能決定 2 次多項式的 3 個係數"):
        fit_polynomial(var("x", [1.0, 2, 2]), y, 2)
    with pytest.raises(FitError, match="「x」的值太集中"):
        fit_polynomial(var("x", [1.0, 1 + 2e-16, 1 + 5e-16]), y, 1)


def test_extreme_sizes():
    x, y = np.array([1.0, 2, 3, 5]), np.array([1.0, 3, 4, 8])
    plain = fit_polynomial(var("x", x), var("y", y), 2)
    huge = fit_polynomial(var("x", x * 2.0**100), var("y", y * 2.0**900), 2)
    values, errors = numbers(plain)
    powers = 2.0 ** (900 - 100 * np.arange(3))
    assert numbers(huge)[0] == pytest.approx(values * powers, rel=1e-12, abs=0)
    assert numbers(huge)[1] == pytest.approx(errors * powers, rel=1e-12, abs=0)
    assert huge.r_squared == pytest.approx(plain.r_squared)
    for x_size, y_size in ((1e-200, 1), (1e-150, 1e300), (1e200, 1)):
        with pytest.raises(FitError, match="超出浮點數的範圍"):
            fit_polynomial(var("x", x * x_size), var("y", y * y_size), 2)


# --- 不能使用的輸入 ---


@pytest.mark.parametrize(
    "x, y, text",
    [
        (var("x", [1.0, 2]), var("y", [1.0, 2, 3]), "「x」有 2 筆，「y」有 3 筆"),
        (
            var("x", [1.0, 2, 3]),
            var("y", [1, math.nan, math.inf]),
            "2 個 NaN 或無限大，第一個在第 2 筆",
        ),
        (var("x", [1j, 2, 3]), var("y", [1.0, 2, 3]), "「x」不是實數"),
        (var("x", [True, False]), var("y", [1.0, 2]), "「x」不是實數"),
        (var("x", 1.0), var("y", 1.0), "「x」每筆資料不是一個數值"),
        (var("x", [1.0, 2]), var("y", [[1.0], [2]]), "「y」每筆資料不是一個數值"),
        (var("x", np.empty(0)), var("y", np.empty(0)), "「x」沒有資料"),
        (var("x", [1.0, 2], time=[0, 1]), var("y", [1.0, 2]), "時刻不同"),
        (var("x", [1.0, 2]), var("y", [1.0, 2], time=[0, 1]), "時刻不同"),
        (var("x", [1.0, 2], time=[0, 2]), var("y", [1.0, 2], time=[0, 1]), "時刻不同"),
        (None, var("y", [1.0, 2]), "沒有時間可以當成 x"),
    ],
)
def test_refused_data(x, y, text):
    with pytest.raises(FitError) as caught:
        fit_polynomial(x, y, 1)
    assert text in str(caught.value) and caught.value.fix


def test_missing_values_explain_what_can_be_done():
    """有時間時可以內插；沒有時間的校正資料不能推測，須修正檔案。"""
    broken = [1.0, math.nan, 3.0]
    with pytest.raises(FitError) as caught:
        fit_polynomial(None, var("y", broken, time=[0, 1, 2]), 1)
    assert "時間整理" in caught.value.fix
    filled = resample(var("y", broken, time=[0, 1, 2]), step=1.0).variables[0]
    assert fit_polynomial(None, filled, 1)["c1"].value.values == pytest.approx(1)
    with pytest.raises(FitError) as caught:
        fit_polynomial(var("x", [1.0, 2, 3]), var("y", broken), 1)
    assert "刪除" in caught.value.fix and "時間整理" not in caught.value.fix


def test_refused_settings():
    x, y = var("x", np.arange(20.0)), var("y", np.arange(20.0) ** 2)
    for degree in (-1, MAX_DEGREE + 1, 1.0, True, "1"):
        with pytest.raises(FitError, match="多項式的次數"):
            fit_polynomial(x, y, degree)
    for confidence in (0, 1, 95, math.nan, "0.95"):
        with pytest.raises(FitError, match="信賴水準"):
            fit_polynomial(x, y, 1, confidence=confidence)
    with pytest.raises(FitError, match="沒有指定變數"):
        fit_linear(y, {})
    with pytest.raises(FitError, match="「常數」重複"):
        fit_linear(y, {"常數": x}, constant=True)
    with pytest.raises(FitError, match="「A」重複"):
        fit_linear(y, {"A": x, "Ａ": y})
    with pytest.raises(WorkspaceError, match="不能當成變數名稱"):
        fit_linear(y, {"1a": x})
    with pytest.raises(FitError, match="只有 1 筆資料，不能決定 2 個係數"):
        fit_linear(var("y", [1.0]), {"p": var("a", [1.0]), "q": var("b", [2.0])})


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 曲線擬合\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
