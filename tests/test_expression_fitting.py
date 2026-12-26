"""以自訂算式擬合：和 NIST 認證值、線性擬合及獨立的最佳化比對，並確認信賴區間的涵蓋率。"""

import math
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import scipy.stats

from labcontrol.analysis import expression_fitting
from labcontrol.analysis.expression_fitting import Start, fit_expression
from labcontrol.analysis.fitting import FitError, fit_polynomial
from labcontrol.analysis.workspace import Variable, WorkspaceError
from labcontrol.core.expression import ExpressionError
from labcontrol.core.units import Temperature

NIST = Path(__file__).parent / "data" / "nist" / "nonlinear"
DECAY = "a * exp(-t / tau) + c"


def var(name, values, unit=None, **more):
    return Variable(name, np.asarray(values), unit, **more)


def numbers(fit):
    items = fit.coefficients.values()
    return (
        np.array([float(c.value.values) for c in items]),
        np.array([c.standard_error for c in items]),
    )


def decay(count=50, noise=0.05, seed=3, unit=None):
    """真實值 a = 3、tau = 0.8、c = 0。"""
    t = np.linspace(0, 5, count)
    values = 3 * np.exp(-t / 0.8) + np.random.default_rng(seed).normal(0, noise, count)
    return var("y", values, unit, time=t)


# --- NIST 認證值 ---

_GAUSS = "b1*exp(-b2*x) + b3*exp(-(x-b4)**2/b5**2) + b6*exp(-(x-b7)**2/b8**2)"
_LANCZOS = "b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)"
_CUBIC = "(b1+b2*x+b3*x**2+b4*x**3) / (1+b5*x+b6*x**2+b7*x**3)"
_ENSO = (
    "b1 + b2*cos(2*pi*x/12) + b3*sin(2*pi*x/12) + b5*cos(2*pi*x/b4) + b6*sin(2*pi*x/b4)"
    " + b8*cos(2*pi*x/b7) + b9*sin(2*pi*x/b7)"
)
MODELS = {
    "Bennett5": "b1 * (b2+x)**(-1/b3)",
    "BoxBOD": "b1 * (1-exp(-b2*x))",
    "Chwirut1": "exp(-b1*x) / (b2+b3*x)",
    "Chwirut2": "exp(-b1*x) / (b2+b3*x)",
    "DanWood": "b1 * x**b2",
    "ENSO": _ENSO,
    "Eckerle4": "(b1/b2) * exp(-0.5*((x-b3)/b2)**2)",
    "Gauss1": _GAUSS,
    "Gauss2": _GAUSS,
    "Gauss3": _GAUSS,
    "Hahn1": _CUBIC,
    "Kirby2": "(b1+b2*x+b3*x**2) / (1+b4*x+b5*x**2)",
    "Lanczos1": _LANCZOS,
    "Lanczos2": _LANCZOS,
    "Lanczos3": _LANCZOS,
    "MGH09": "b1*(x**2+x*b2) / (x**2+x*b3+b4)",
    "MGH10": "b1 * exp(b2/(x+b3))",
    "MGH17": "b1 + b2*exp(-x*b4) + b3*exp(-x*b5)",
    "Misra1a": "b1 * (1-exp(-b2*x))",
    "Misra1b": "b1 * (1-(1+b2*x/2)**(-2))",
    "Misra1c": "b1 * (1-(1+2*b2*x)**(-.5))",
    "Misra1d": "b1*b2*x * ((1+b2*x)**(-1))",
    "Nelson": "b1 - b2*x1 * exp(-b3*x2)",  # 擬合 y 的對數
    "Rat42": "b1 / (1+exp(b2-b3*x))",
    "Rat43": "b1 / ((1+exp(b2-b3*x))**(1/b4))",
    "Roszman1": "b1 - b2*x - atan(b3/(x-b4))/pi",
    "Thurber": _CUBIC,
}


def read_nist(name):
    """每個係數的兩組起始值、認證值與標準誤差；殘差標準差；資料。"""
    lines = (NIST / f"{name}.dat").read_text("ascii").splitlines()
    pattern = r"\s+b\d+ =((?:\s+[-+.\dE]+){4})\s*$"
    table = [[float(v) for v in m[1].split()] for x in lines[30:60] if (m := re.match(pattern, x))]
    text = "\n".join(lines[30:60])
    deviation = float(re.search(r"Residual Standard Deviation:\s+(\S+)", text)[1])
    first = max(i for i, line in enumerate(lines) if line.startswith("Data:")) + 1
    data = np.array([[float(v) for v in line.split()] for line in lines[first:] if line.strip()])
    return np.array(table), deviation, data


def test_every_nist_data_set_is_used():
    assert {path.stem for path in NIST.glob("*.dat")} == set(MODELS)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("name", MODELS)
def test_nist_certified_values(name, which):
    """兩組起始值都由 NIST 指定，第一組離答案較遠。"""
    table, deviation, data = read_nist(name)
    y, x = data[:, 0], data[:, 1:].T
    if name == "Nelson":
        y, variables = np.log(y), {"x1": var("x1", x[0]), "x2": var("x2", x[1])}
    else:
        variables = {"x": var("x", x[0])}
    start = {f"b{i + 1}": row[which] for i, row in enumerate(table)}
    fit = fit_expression(var("y", y), MODELS[name], variables, start)
    values, errors = numbers(fit)
    assert values == pytest.approx(table[:, 2], rel=1e-8, abs=0)
    # Lanczos1 的殘差約 1e-13，y 本身的捨入誤差就會影響標準誤差的第 3 位。
    rel = 2e-3 if name == "Lanczos1" else 1e-8
    assert errors == pytest.approx(table[:, 3], rel=rel, abs=0)
    assert fit.residual_std == pytest.approx(deviation, rel=rel, abs=0)
    assert fit.freedom == len(y) - len(table)


# --- 和其他方法比對 ---


def test_linear_expression_matches_polynomial_fit():
    rng = np.random.default_rng(4)
    x = var("x", rng.uniform(2, 5, 30), "s")
    y = var("y", 3 - 2 * x.values + 0.5 * x.values**2 + rng.normal(0, 0.1, 30), "V")
    expected = fit_polynomial(x, y, 2, confidence=0.9)
    start = {"p": Start(0, "V"), "q": Start(0, "V/s"), "r": Start(0, "V/s**2")}
    fit = fit_expression(y, "p + q*x + r*x**2", {"x": x}, start, confidence=0.9)
    for mine, other in zip(fit.coefficients.values(), expected.coefficients.values(), strict=True):
        assert float(mine.value.values) == pytest.approx(float(other.value.values), rel=1e-9)
        assert mine.standard_error == pytest.approx(other.standard_error, rel=1e-9)
        assert (mine.low, mine.high) == pytest.approx((other.low, other.high), rel=1e-9)
    assert fit.r_squared == pytest.approx(expected.r_squared, rel=1e-12)
    assert fit.adjusted_r_squared == pytest.approx(expected.adjusted_r_squared, rel=1e-12)
    np.testing.assert_allclose(fit.correlation, expected.correlation, rtol=1e-8)
    np.testing.assert_allclose(fit.residual.values, expected.residual.values, atol=1e-12)
    assert fit.notes == ()
    new = var("新", [2500, 4000.0], "ms")
    mine, other = fit.predict(new), expected.predict(new)
    for name in ("value", "low", "high", "new_low", "new_high"):
        a, b = getattr(mine, name), getattr(other, name)
        np.testing.assert_allclose(a.values, b.values, rtol=1e-9)
        assert (a.name, a.unit) == (b.name, b.unit)


def test_limits_match_independent_minimization():
    """隨機的範圍；答案可能停在 0 到 3 個界限上。"""
    y = decay()
    t = y.time
    rng = np.random.default_rng(3)
    stopped = set()

    def squares(p):
        return np.sum((y.values - p[0] * np.exp(-t / p[1]) - p[2]) ** 2)

    for _ in range(60):
        low = rng.uniform([0, 0.3, -0.5], [4, 1.2, 0.5])
        high = low + rng.uniform(0.1, 3, 3)
        begin = rng.uniform(low, high)
        start = {
            name: Start(*row)
            for name, *row in zip(("a", "tau", "c"), begin, [None] * 3, low, high, strict=True)
        }
        fit = fit_expression(y, DECAY, {"t": None}, start)
        values, errors = numbers(fit)
        assert (values >= low).all() and (values <= high).all()
        best = min(
            scipy.optimize.minimize(
                squares, first, bounds=list(zip(low, high, strict=True)), options={"ftol": 1e-15}
            ).fun
            for first in (begin, (low + high) / 2)
        )
        assert squares(values) == pytest.approx(best, rel=1e-6)
        on_limit = (values == low) | (values == high)
        np.testing.assert_array_equal(np.isnan(errors), on_limit)
        assert any("界限" in note for note in fit.notes) == on_limit.any()
        stopped.add(int(on_limit.sum()))
    assert stopped == {0, 1, 2, 3}


def test_coefficient_on_a_limit_equals_a_fixed_number():
    y = decay()
    fit = fit_expression(y, "a * exp(-t/tau)", {"t": None}, {"a": 1, "tau": Start(1.5, low=1)})
    fixed = fit_expression(y, "a * exp(-t/1)", {"t": None}, {"a": 1})
    assert float(fit["tau"].value.values) == 1.0 and math.isnan(fit["tau"].low)
    assert float(fit["a"].value.values) == pytest.approx(float(fixed["a"].value.values), rel=1e-12)
    assert fit.freedom == 48 and fixed.freedom == 49  # 仍算是估計的係數，區間稍寬
    ratio = fit["a"].standard_error / fixed["a"].standard_error
    assert ratio == pytest.approx(math.sqrt(49 / 48), rel=1e-9)
    assert np.isnan(fit.correlation[1]).all() and fit.correlation[0, 0] == 1.0
    assert np.isfinite(fit.predict(var("t", [1.0], "s")).high.values).all()


@pytest.mark.parametrize("level", [0.8, 0.95])
def test_coverage(level):
    """真實值落在區間內的比例，和標示相差在 4 倍抽樣標準差以內。"""
    count = 1200
    t = np.linspace(0, 4, 40)
    truth = 3 * np.exp(-t / 0.8) + 1
    rng = np.random.default_rng(int(level * 100))
    hits = np.zeros(5)
    time, new = var("t", t), var("t", [1.3])
    exact = 3 * math.exp(-1.3 / 0.8) + 1
    for _ in range(count):
        y = var("y", truth + rng.normal(0, 0.1, 40))
        fit = fit_expression(
            y, DECAY, {"t": time}, {"a": 2, "tau": Start(1, low=0), "c": 0}, confidence=level
        )
        inside = [
            c.low <= real <= c.high
            for c, real in zip(fit.coefficients.values(), (3, 0.8, 1), strict=True)
        ]
        p = fit.predict(new)
        inside.append(p.low.values[0] <= exact <= p.high.values[0])
        inside.append(p.new_low.values[0] <= exact + rng.normal(0, 0.1) <= p.new_high.values[0])
        hits += inside
    margin = 4 * math.sqrt(level * (1 - level) / count)
    assert np.abs(hits / count - level).max() < margin


def test_wrong_shape_is_noted_in_any_order():
    """只有一個變數時依它排列再檢查，因此和資料的順序無關。"""
    x = np.random.default_rng(1).permutation(np.linspace(0, 3, 40))
    y = var("y", np.exp(-x) + 0.1 * np.sin(3 * x))
    fit = fit_expression(y, "a * exp(-x/k)", {"x": var("x", x)}, {"a": 1, "k": 1})
    assert any("依「x」排列" in note for note in fit.notes)


def test_poor_intervals_are_noted():
    """把 tau 固定在區間的端點、另外解出最適合的 a，平方和增加的量和理想的情形比對。"""
    start = {"a": 2, "tau": Start(1, low=0)}
    noted = 0
    for seed in range(40):
        y = decay(12, 0.1 + 0.02 * seed, seed)
        fit = fit_expression(y, "a*exp(-t/tau)", {"t": None}, start)

        def squares(tau, y=y):
            shape = np.exp(-y.time / tau)
            return np.sum((y.values - shape * (shape @ y.values) / (shape @ shape)) ** 2)

        tau = fit["tau"]
        reach = (tau.high - float(tau.value.values)) / tau.standard_error * fit.residual_std
        base = squares(float(tau.value.values))
        ends = [end for end in (tau.low, tau.high) if end > 0]
        ratios = [math.sqrt((squares(end) - base) / reach**2) for end in ends]
        poor = max(ratios) > 1.25 or min(ratios) < 1 / 1.25
        assert any("粗略的近似" in n and "tau" in n for n in fit.notes) == poor, seed
        noted += poor
    assert 5 < noted < 35


# --- 收斂 ---


def test_far_start_never_gives_a_wrong_time_constant():
    """不是答案就是拒絕；限制 tau 大於 0 時全部找到答案。"""
    y = decay()
    rng = np.random.default_rng(9)
    refused = 0
    for case in range(120):
        low = 0 if case % 2 else -math.inf
        start = {
            "a": rng.uniform(0.2, 20),
            "tau": Start(10 ** rng.uniform(-2.5, 2.5), low=low),
            "c": rng.uniform(-5, 5),
        }
        try:
            fit = fit_expression(y, DECAY, {"t": None}, start)
        except FitError as error:
            assert low < 0 and "tau = " in str(error) and error.fix
            refused += 1
        else:
            assert float(fit["tau"].value.values) == pytest.approx(0.8, abs=0.1)
    assert refused < 8  # 只用一種步長時是 11 與 15


def test_stopping_on_the_wrong_limit_is_refused(monkeypatch):
    """答案在 b 的上限、a 在範圍內；由指定的位置修正時，會先碰到 a 的下限而停在那裡。"""
    x = var("x", np.linspace(9, 10, 20))
    y = var("y", 1 + 0.5 * x.values + np.random.default_rng(1).normal(0, 0.01, 20))
    start = {"a": Start(1.2, low=1.1), "b": Start(0.3, high=0.48)}
    fit = fit_expression(y, "a + b*x", {"x": x}, start)
    assert float(fit["b"].value.values) == 0.48 and fit["a"].low > 1.1

    monkeypatch.setattr(expression_fitting, "_search", lambda problem, begin, *_: begin)
    with pytest.raises(FitError, match=r"沒有收斂.*停在 a = 1\.1、b = 0\.48"):
        fit_expression(y, "a + b*x", {"x": x}, start)


def test_no_convergence_is_refused():
    with pytest.raises(FitError, match="沒有收斂.*停在 a = "):
        fit_expression(decay(), "a * exp(-t/tau)", {"t": None}, {"a": 1, "tau": -1})
    with pytest.raises(FitError, match="沒有收斂"):  # 起始值處算式幾乎沒有變化
        fit_expression(decay(), "exp(1000*a*t)", {"t": None}, {"a": -1})


@pytest.mark.parametrize(
    ("text", "start", "names"),
    [
        ("a * b * exp(-t/tau)", {"a": 1, "tau": 1, "b": 1}, "a、b"),
        ("a * exp(-t/tau + b)", {"a": 1, "tau": 1, "b": 0}, "a、b"),
        ("a + 0 * b + t", {"a": 1, "b": 1}, "b"),
    ],
)
def test_undetermined_coefficients_are_refused(text, start, names):
    with pytest.raises(FitError, match=f"不能決定係數「{names}」"):
        fit_expression(decay(), text, {"t": None}, start)


def test_nearly_the_same_terms_are_noted():
    y = decay(noise=1e-9)
    fit = fit_expression(y, "a*exp(-t/0.8) + b*exp(-t/0.8000001)", {"t": None}, {"a": 1, "b": 1})
    assert any("難以分辨" in note for note in fit.notes)


def test_impossible_start_names_the_row():
    x = var("x", [1.0, 2.0, 3.0, 4.0])
    y = var("y", [1.0, 2.0, 3.0, 5.0])
    with pytest.raises(FitError, match=r"有 1 筆不能計算，第一筆是第 3 筆（x = 3）"):
        fit_expression(y, "a / (x - b)", {"x": x}, {"a": 1, "b": 3})
    with pytest.raises(FitError, match="第一筆是第 1 筆"):  # 值可以計算，但變化率是無限大
        fit_expression(y, "a * x + sqrt(b)", {"x": x}, {"a": 1, "b": 0})


def test_exact_data_and_no_freedom():
    x = var("x", [0.0, 1.0, 2.0, 3.0])
    y = var("y", 2 * np.exp(-x.values / 3))
    start = {"a": 1, "k": 1}
    fit = fit_expression(y, "a * exp(-x/k)", {"x": x}, start)
    assert numbers(fit)[0] == pytest.approx([2, 3], rel=1e-12)
    assert any("捨入誤差" in note for note in fit.notes)
    few = fit_expression(var("y", y.values[:2]), "a*exp(-x/k)", {"x": var("x", [0, 1.0])}, start)
    assert numbers(few)[0] == pytest.approx([2, 3], rel=1e-12)
    assert math.isnan(few["a"].low) and any("無法估計誤差" in note for note in few.notes)


@pytest.mark.parametrize("size", [1e-200, 1e-9, 1e9, 1e200])
def test_extreme_sizes(size):
    """改變 y 或 t 的大小，結果只等比例改變。"""
    y = decay()
    base = numbers(fit_expression(y, "a*exp(-t/tau)", {"t": None}, {"a": 1, "tau": 1}))
    big = fit_expression(
        var("y", y.values * size), "a*exp(-t/tau)", {"t": var("t", y.time)}, {"a": size, "tau": 1}
    )
    for mine, other in zip(numbers(big), base, strict=True):
        np.testing.assert_allclose(mine, other * [size, 1], rtol=1e-9)
    slow = fit_expression(
        var("y", y.values),
        "a*exp(-t/tau)",
        {"t": var("t", y.time * size)},
        {"a": 1, "tau": size},
    )
    for mine, other in zip(numbers(slow), base, strict=True):
        np.testing.assert_allclose(mine, other * [1, size], rtol=1e-9)


def test_several_variables_and_no_variable():
    rng = np.random.default_rng(1)
    p, q = var("p", rng.uniform(1, 3, 40)), var("q", rng.uniform(1, 3, 40))
    y = var("y", 2 * p.values**1.5 / q.values + rng.normal(0, 0.01, 40))
    fit = fit_expression(y, "k * p**n / q", {"p": p, "q": q}, {"k": 1, "n": 1})
    assert numbers(fit)[0] == pytest.approx([2, 1.5], abs=0.02)
    one = fit.predict(var("p", [2.0]), var("q", [1.5]))
    k, n = numbers(fit)[0]
    assert one.value.values[0] == pytest.approx(k * 2**n / 1.5, rel=1e-13)
    mean = fit_expression(y, "m", {}, {"m": 0})
    assert numbers(mean)[0][0] == pytest.approx(y.values.mean(), rel=1e-14)
    assert numbers(mean)[1][0] == pytest.approx(scipy.stats.sem(y.values), rel=1e-12)


# --- 單位 ---


def units_note(text, variables, start, y):
    fit = fit_expression(y, text, variables, start)
    return [n for n in fit.notes if "單位" in n]


def test_units_of_the_result():
    fit = fit_expression(
        decay(unit="V"),
        DECAY,
        {"t": None},
        {"a": Start(1, "V"), "tau": Start(1, "s"), "c": Start(0, "V")},
    )
    assert fit["tau"].value.unit == "s" and fit["a"].value.unit == "V"
    assert fit["tau"].value.to("ms").values == pytest.approx(800, abs=30)
    assert (fit.fitted.unit, fit.residual.name) == ("V", "y_殘差")
    np.testing.assert_array_equal(fit.fitted.time, decay().time)
    assert not any("單位" in note for note in fit.notes)


def test_unit_checks():
    text, y, t = "a * exp(-t/tau)", decay(unit="V"), {"t": None}

    def note(a, tau):
        found = units_note(text, t, {"a": Start(1, a), "tau": Start(1, tau)}, y)
        return found[0] if found else ""

    assert note("V", "s") == ""
    assert "不一致" in note("V", "m") and "不一致" in note("A", "s")
    assert "混用了大小不同" in note("V", "ms") and "混用了大小不同" in note("mV", "s")
    assert "「a」沒有指定單位" in note(None, "s")
    assert units_note(text, {"t": var("t", y.time)}, {"a": 1, "tau": 1}, var("y", y.values)) == []


def test_angles_must_be_in_radians():
    t = np.linspace(0, 1, 50)
    y = var("y", 2 * np.sin(6 * t), "V", time=t)
    good = {"a": Start(1, "V"), "w": Start(5, "rad/s")}
    assert units_note("a*sin(w*t)", {"t": None}, good, y) == []
    bad = {"a": Start(1, "V"), "w": Start(5, "deg/s")}
    assert "以度計算" in units_note("a*sin(w*t)", {"t": None}, bad, y)[0]


def test_temperatures():
    ohm = np.array([10000, 5970, 3680, 2340, 1530.0])
    kelvin = var("T", [298.15, 310.0, 322.0, 334.0, 346.0], "K", temperature=Temperature.ABSOLUTE)
    start = {
        "R0": Start(9000, "ohm"),
        "B": Start(3000, "K", temperature=Temperature.DIFFERENCE),
    }
    text = "R0 * exp(B * (1/T - 1/298.15))"
    fit = fit_expression(var("R", ohm, "ohm"), text, {"T": kelvin}, start)
    values = numbers(fit)[0]
    assert 9000 < values[0] < 11000 and 3500 < values[1] < 4500
    # 298.15 代表有單位的量，因此檢查會提醒，並說明這種情形不適用。
    assert any("並不適用" in note for note in fit.notes)
    other = fit_expression(
        var("R", ohm, "ohm"),
        "R0 * exp(B * (1/(T + 273.15) - 1/298.15))",
        {"T": kelvin.to("degC")},
        start,
    )
    np.testing.assert_allclose(numbers(other)[0], values, rtol=1e-9)
    assert any("零點不是絕對零度" in note for note in other.notes)


# --- 不合規定的輸入 ---


@pytest.mark.parametrize(
    ("text", "variables", "start", "message"),
    [
        ("a * x", {"x": None}, {}, "沒有指定係數"),
        ("a * x + b", {"x": None}, {"a": 1}, "「b」不是變數也不是係數"),
        ("a * x", {"x": None}, {"a": 1, "b": 1}, "沒有用到「b」"),
        ("a", {"x": None}, {"a": 1}, "沒有用到「x」"),
        ("a * x", {"x": None, "a": None}, {"a": 1}, "名稱「a」重複"),
        ("a * x", {"x": None}, {"a": 1, "ａ": 1}, "重複"),
        ("a * t", {"exp": None}, {"a": 1}, "函數或常數"),
        ("a * x", {"x": None}, {"a": True}, "不是數值"),
        ("a * x", {"x": None}, {"a": "1"}, "不是數值"),
        ("a * x", {"x": None}, {"a": math.nan}, "不是有限"),
        ("a * x", {"x": None}, {"a": Start(1, low=2)}, "不在範圍"),
        ("a * x", {"x": None}, {"a": Start(1, low=1, high=1)}, "下限沒有小於上限"),
        ("a * x", {"x": None}, {"a": Start(1, low=math.nan)}, "下限沒有小於上限"),
    ],
)
def test_refused_settings(text, variables, start, message):
    with pytest.raises(FitError, match=message) as caught:
        fit_expression(decay(), text, variables, start)
    assert caught.value.fix


def test_other_refused_input():
    y, t = decay(), {"t": None}
    with pytest.raises(ExpressionError, match="沒有函數"):
        fit_expression(y, "a * open(t)", t, {"a": 1})
    with pytest.raises(WorkspaceError, match="溫度或溫差"):
        fit_expression(y, "a * t", t, {"a": Start(1, "K")})
    with pytest.raises(FitError, match="不是時間序列"):
        fit_expression(var("y", [1, 2.0]), "a * t", t, {"a": 1})
    with pytest.raises(FitError, match="信賴水準"):
        fit_expression(y, "a * t", t, {"a": 1}, confidence=1)
    with pytest.raises(FitError, match="只有 2 筆"):
        x = var("t", [1, 2.0])
        fit_expression(var("y", [1, 2.0]), DECAY, {"t": x}, {"a": 1, "tau": 1, "c": 0})
    fit = fit_expression(y, "a / (t + b)", t, {"a": 1, "b": 1})
    b = float(fit["b"].value.values)
    with pytest.raises(FitError, match="這些條件下無法計算"):
        fit.predict(var("t", [-b], "s"))
    assert "超出擬合時的資料範圍" in fit.predict(var("t", [9.0], "s")).notes[0]


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n### 以自訂的算式擬合\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
