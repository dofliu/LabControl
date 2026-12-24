"""數學算式：和 Python 自己的計算比對，並確認不能執行其他程式碼。"""

import math
import random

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
