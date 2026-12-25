"""參數值與文字的互換。期望值以手寫或 NumPy 的獨立解讀比對。"""

import random

import numpy as np
import pytest

from labcontrol.apps.paramtext import (
    describe_param,
    describe_range,
    parse_array,
    parse_param,
    value_text,
)
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.core.units import Quantity


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("3", 3),
        ("-2.5", -2.5),
        ("[3]", [3]),
        ("1, 2, 3", [1, 2, 3]),
        ("[1 2 3]", [1, 2, 3]),
        ("1,2;3,4", [[1, 2], [3, 4]]),
        ("[1 2; 3 4;]", [[1, 2], [3, 4]]),
        ("1 2\n3 4", [[1, 2], [3, 4]]),
        ("[[1, 2], [3, 4]]", [[1, 2], [3, 4]]),
        ("[[1, 2]]", [[1, 2]]),
        ("［１，２．５］", [1, 2.5]),
        ("−1、2e-3", [-1, 0.002]),
    ],
)
def test_arrays_can_be_written_in_several_ways(text, wanted):
    assert parse_array(text, "係數") == wanted


def test_ambiguous_text_uses_a_dimension_the_parameter_accepts():
    assert parse_array("3", "A", (1,)) == [3]
    assert parse_array("3", "A", (2,)) == [[3]]
    assert parse_array("[3]", "A", (0, 2)) == [[3]]
    assert parse_array("1, 2", "A", (0, 2)) == [[1, 2]]


@pytest.mark.parametrize(
    "text", ["", "[", "[1, 2", "1, 2]", "1,,2", "1, 2,", "[]", "[[1], 2]", "[[1][2", "[1] [2]", "a"]
)
def test_malformed_arrays_say_what_is_wrong(text):
    with pytest.raises(ParameterError, match="係數") as caught:
        parse_array(text, "係數")
    assert caught.value.fix
    if text in ("1,,2", "1, 2,"):
        assert "空白的元素" in str(caught.value)


def test_text_of_random_arrays_reads_back_exactly():
    rng = random.Random(5)
    for _ in range(300):
        shape = [(), (rng.randint(1, 5),), (rng.randint(1, 4), rng.randint(1, 4))][
            rng.randint(0, 2)
        ]
        size = int(np.prod(shape))
        numbers = [rng.uniform(-1, 1) * 10 ** rng.randint(-300, 300) for _ in range(size)]
        array = np.array(numbers).reshape(shape)
        for value in (array, array.tolist()):
            back = np.asarray(parse_array(value_text(value), "係數"), dtype=float)
            assert back.shape == shape and np.array_equal(back, array)
            assert np.array_equal(np.array(eval(value_text(value), {})), array)


def test_numbers_keep_the_type_the_file_needs():
    real, whole = ParamSpec("a", "甲", 0.0), ParamSpec("n", "乙", 1, ParamKind.INTEGER)
    assert type(parse_param(real, "3")) is int and type(parse_param(real, "3.0")) is float
    assert parse_param(whole, "1e3") == 1000 and type(parse_param(whole, "4.0")) is int
    with pytest.raises(ParameterError, match="型別不符"):
        whole.check(parse_param(whole, "2.5"))
    assert parse_param(real, "100", " ms ") == Quantity(100, "ms")
    assert parse_param(ParamSpec("t", "丙", "", ParamKind.TEXT), " 1 ") == " 1 "


def test_descriptions():
    period = ParamSpec("p", "週期", 1.0, unit="s", minimum=0, exclusive_minimum=True, maximum=2.5)
    assert describe_range(period) == "大於 0 s，且小於或等於 2.5 s"
    assert describe_range(ParamSpec("p", "週期", 1.0)) == ""
    assert describe_param(period, 0.1) == "0.1 s"
    array = ParamSpec("a", "甲", [1.0], ParamKind.ARRAY, ndim=(1, 2))
    assert describe_param(array, np.eye(2)) == "[[1, 0], [0, 1]]"
    assert describe_param(array, np.zeros((5, 4))).endswith("…]（共 5 × 4）")
    choice = ParamSpec("c", "乙", "x", ParamKind.CHOICE, choices={"x": "甲乙"})
    assert describe_param(choice, "x") == "甲乙"
