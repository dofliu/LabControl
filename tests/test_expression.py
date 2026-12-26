"""數學算式：和 Python 自己的計算比對，並確認不能執行其他程式碼。"""

import math
import random

import numpy as np
import pytest

from labcontrol.core.expression import FUNCTIONS, Expression, ExpressionError, is_variable_name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 + 2 * 3 - 4 / 8", 6.5),
        ("-(x + 1) ** 2", -9.0),
        ("-2 ** 2", -4.0),
        ("2 ** 3 ** 2", 512.0),
        ("+x - -x", 4.0),
        ("sin(pi / 6) + cos(0)", 1.5),
        ("tan(pi / 4) + asin(1) + acos(1) + atan(0)", 1 + math.pi / 2),
        ("atan2(1, -1)", 3 * math.pi / 4),
        ("hypot(3, 4) + sqrt(16) + abs(-x)", 11.0),
        ("min(x, 1, 5) + max(x, 1, 5)", 6.0),
        ("radians(180) + degrees(pi)", math.pi + 180),
        ("（ｘ＋１）＊２", 6.0),  # 全形
        ("x × 3 − 6 ÷ 角度", 4.0),
        ("1e-3", 0.001),
    ],
)
def test_values_match_hand_calculation(text, expected):
    assert Expression(text)({"x": 2.0, "角度": 3.0}) == pytest.approx(expected, rel=1e-14)


def test_random_expressions_match_python():
    rng = random.Random(3)

    def make(depth):
        if depth == 0:
            return rng.choice(["a", "b", str(rng.randrange(1, 9)), "0.25"])
        left, right = make(depth - 1), make(depth - 1)
        return rng.choice(
            [f"({left} {op} {right})" for op in "+-*/"] + [f"sin({left})", f"-{left}"]
        )

    values = {"a": 1.7, "b": -0.6}
    for _ in range(300):
        text = make(4)
        try:
            expected = eval(text, {"sin": math.sin}, values)  # 測試自己產生的文字
        except ZeroDivisionError:
            expected = math.nan
        assert Expression(text)(values) == pytest.approx(expected, rel=1e-12, nan_ok=True)


def test_every_function_is_usable():
    for name in FUNCTIONS:
        count = 2 if name in ("atan2", "hypot", "min", "max") else 1
        text = f"{name}({', '.join(['0.5'] * count)})"
        assert math.isfinite(Expression(text)({}))


@pytest.mark.parametrize(
    "text",
    ["1 / x", "sqrt(x - 1)", "(x - 1) ** 0.5", "10 ** (x + 400)", "asin(2)", "sin(1e999 * x)"]
    + ["min(1, n)", "max(n, 1)", "x * n"],
)
def test_impossible_results_are_not_numbers(text):
    if "1e999" in text:
        with pytest.raises(ExpressionError, match="太大"):
            Expression(text)
        return
    assert math.isnan(Expression(text)({"x": 0.0, "n": math.nan}))


def test_names_are_collected():
    assert Expression("x + 角度 * sin(x) + pi").names == {"x", "角度"}
    assert Expression("1").names == frozenset()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "空白"),
        ("  ", "空白"),
        ("1 +", "寫法不正確"),
        ("(1", "寫法不正確"),
        ("x y", "寫法不正確"),
        ("x = 1", "寫法不正確"),
        ("\0", "寫法不正確"),
        ("1" * 501, "超過"),
        ("(" * 240 + "1" + ")" * 240, "寫法不正確"),
        ("1" * 400, "太大"),
        ("sin", "沒有引數"),
        ("sin()", "引數個數"),
        ("sin(1, 2)", "引數個數"),
        ("min(1)", "引數個數"),
        ("atan2(1, 2, 3)", "引數個數"),
        ("open(1)", "沒有函數 open"),
        ("x(1)", "沒有函數 x"),
        ("sin(x=1)", "沒有函數|不支援"),
        ("min(*x)", "引數個數|不支援"),
        ("x.real", "不支援"),
        ("x[0]", "不支援"),
        ("(1).__class__()", "不支援"),
        ("'a'", "不支援"),
        ("True", "不支援"),
        ("1j", "不支援"),
        ("x if x else 1", "不支援"),
        ("x < 1", "不支援"),
        ("x // 1", "不支援"),
        ("x ^ 2", "不支援"),
        ("[1]", "不支援"),
        ("lambda: 1", "不支援"),
        ("(y := 1)", "不支援"),
    ],
)
def test_everything_else_is_refused(text, message):
    with pytest.raises(ExpressionError, match=message) as caught:
        Expression(text)
    assert caught.value.fix


@pytest.mark.parametrize("name", ["x", "x1", "角度", "_a"])
def test_usable_variable_names(name):
    assert is_variable_name(name)
    assert Expression(name)({name: 2.0}) == 2.0


@pytest.mark.parametrize(
    "name",
    ["", "1x", "x y", "a-b", "sin", "pi", "if", "None", "True", "ｘ", " x", "(x)", "x\n", "#"],
)
def test_unusable_variable_names(name):
    assert not is_variable_name(name)


# --- 整個陣列與導數 ---

NUMBERS = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -3.0, 40.0, 1e200, -1e200, 1e-200, 1e308]
EXTREME = [*NUMBERS, math.inf, -math.inf, math.nan]


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_every_function_gives_the_same_array(name):
    """包含超出定義域、溢位、無限大與 NaN；每個元素都和單獨計算相同。"""
    pair = name in ("atan2", "hypot", "min", "max")
    expression = Expression(f"{name}(x, y)" if pair else f"{name}(x)")
    x, y = (grid.ravel() for grid in np.meshgrid(EXTREME, EXTREME))
    one_by_one = [expression({"x": a, "y": b}) for a, b in zip(x.tolist(), y.tolist(), strict=True)]
    np.testing.assert_allclose(expression.array({"x": x, "y": y}), one_by_one, rtol=1e-14)


@pytest.mark.parametrize("op", ["+", "-", "*", "/", "**"])
def test_every_operator_gives_the_same_array(op):
    expression = Expression(f"x {op} y")
    x, y = (grid.ravel() for grid in np.meshgrid(EXTREME, EXTREME))
    one_by_one = [expression({"x": a, "y": b}) for a, b in zip(x.tolist(), y.tolist(), strict=True)]
    np.testing.assert_allclose(expression.array({"x": x, "y": y}), one_by_one, rtol=1e-14)


@pytest.mark.parametrize(
    "text",
    ["(1 / x) ** 0", "(1 / x) * 0 + 1", "atan(exp(x))", "min(1/x, 2)"] + ["sqrt(x - 0.5) ** 0"],
)
def test_failed_steps_are_not_hidden_by_later_steps(text):
    result = Expression(text).array({"x": np.array([0.0, 1000.0, 1.0])})
    one_by_one = [Expression(text)({"x": x}) for x in (0.0, 1000.0, 1.0)]
    np.testing.assert_allclose(result, one_by_one, rtol=1e-14)
    assert np.isnan(result).any() and np.isfinite(result[2])


def test_array_shapes():
    column, row = np.arange(3.0)[:, None], np.arange(4.0)
    result = Expression("a + 10 * b").array({"a": column, "b": row})
    np.testing.assert_array_equal(result, column + 10 * row)
    assert Expression("2 * pi").array({}).shape == ()
    value, slopes = Expression("a").derivatives({"a": 2.0}, ["a", "b"])
    assert value == 2.0 and slopes == {"a": 1.0, "b": 0.0}
    given = np.arange(3.0)
    Expression("a").array({"a": given})[0] = 9.0
    assert given[0] == 0.0  # 不是同一份資料


def random_text(rng, depth):
    if depth == 0:
        return rng.choice(["a", "b", "c", "a", "b", str(rng.randrange(1, 9)), "0.25", "pi"])
    left, right = random_text(rng, depth - 1), random_text(rng, depth - 1)
    name = rng.choice(sorted(FUNCTIONS))
    if name in ("atan2", "hypot", "min", "max"):
        call = f"{name}({left}, {right}{', a' if name in ('min', 'max') else ''})"
    else:
        call = f"{name}({left})"
    return rng.choice([f"({left} {op} {right})" for op in ("+", "-", "*", "/", "**")] + [call] * 5)


def test_random_derivatives_match_differences():
    """和單獨計算的中央差分比對；兩種步長不一致的地方是轉折點或變化太劇烈，不比對。"""
    rng = random.Random(5)
    checked = 0
    for _ in range(3000):
        text = random_text(rng, rng.choice([1, 2, 3]))
        point = {name: rng.uniform(0.2, 1.8) * rng.choice([1, 1, -1]) for name in "abc"}
        expression = Expression(text)
        value, slopes = expression.derivatives(point, "abc")
        assert value == pytest.approx(expression(point), rel=1e-12, nan_ok=True)
        for name in expression.names:

            def difference(step, name=name, point=point, expression=expression):
                ends = [expression(point | {name: point[name] + d}) for d in (step, -step)]
                return (ends[0] - ends[1]) / (2 * step)

            slope, other = difference(1e-5), difference(3e-5)
            if not abs(slope - other) < 1e-6 * abs(slope) or abs(value) > 1e3 * abs(slope):
                continue
            assert slopes[name] == pytest.approx(slope, rel=1e-5), text
            checked += 1
    assert checked > 2000


@pytest.mark.parametrize(
    ("text", "point", "expected"),
    [
        ("a ** b", (0.0, 2.0), (0.0, 0.0)),
        ("a ** b", (0.0, 1.0), (1.0, 0.0)),
        ("a ** b", (0.0, 0.0), (0.0, -math.inf)),
        ("a ** 2", (-3.0, 0.0), (-6.0, 0.0)),
        ("a ** 0", (0.0, 0.0), (0.0, 0.0)),
        ("abs(a)", (0.0, 0.0), (0.0, 0.0)),
        ("abs(a)", (-2.0, 0.0), (-1.0, 0.0)),
        ("min(a, b)", (1.0, 1.0), (1.0, 0.0)),
        ("max(a, b)", (1.0, 1.0), (1.0, 0.0)),
        ("hypot(a, b)", (3e200, 4e200), (0.6, 0.8)),
        ("atan2(a, b)", (3e200, 4e200), (1.6e-201, -1.2e-201)),
    ],
)
def test_derivatives_at_special_points(text, point, expected):
    _, slopes = Expression(text).derivatives(dict(zip("ab", point, strict=True)), "ab")
    assert (slopes["a"], slopes["b"]) == pytest.approx(expected, rel=1e-14, abs=0)
