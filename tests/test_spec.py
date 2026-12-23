from fractions import Fraction

import numpy as np
import pytest

from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    SignalKind,
    SpecError,
)
from labcontrol.core.units import Quantity

PERIOD = ParamSpec("period", "週期", 0.1, unit="s", minimum=0, exclusive_minimum=True, maximum=10)
COUNT = ParamSpec("count", "次數", 3, ParamKind.INTEGER, minimum=1, maximum=5)
FLAG = ParamSpec("flag", "啟用", True, ParamKind.BOOLEAN)
TEXT = ParamSpec("text", "註解", "", ParamKind.TEXT)
MODE = ParamSpec("mode", "模式", "auto", ParamKind.CHOICE, choices={"auto": "自動", "manual": "手動"})
GAINS = ParamSpec("gains", "增益", [1.0], ParamKind.ARRAY, unit="s", ndim=(1, 2), minimum=0)


@pytest.mark.parametrize(
    ("spec", "value", "expected"),
    [
        (PERIOD, 2, 2.0),
        (PERIOD, 10, 10.0),
        (PERIOD, np.float32(0.5), 0.5),
        (PERIOD, Quantity(20, "ms"), 0.02),
        (COUNT, 1, 1),
        (COUNT, np.int64(5), 5),
        (FLAG, np.False_, False),
        (TEXT, "說明", "說明"),
        (MODE, "manual", "manual"),
    ],
)
def test_valid_values(spec, value, expected):
    result = spec.check(value)
    assert result == pytest.approx(expected) if spec is PERIOD else result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("spec", "value", "clue"),
    [
        # 型別
        (PERIOD, "1", "型別不符"),
        (PERIOD, True, "型別不符"),
        (PERIOD, 1j, "型別不符"),
        (PERIOD, None, "型別不符"),
        (COUNT, 2.0, "型別不符"),
        (COUNT, True, "型別不符"),
        (FLAG, 1, "型別不符"),
        (TEXT, 1, "型別不符"),
        (GAINS, ["1"], "型別不符"),
        (GAINS, [1.0, True], "型別不符"),
        # 範圍
        (PERIOD, 0, "大於 0 s"),
        (PERIOD, 10.001, "小於或等於 10 s"),
        (PERIOD, Quantity(0, "ms"), "0 ms"),
        (PERIOD, Quantity(11000, "ms"), "超出範圍"),
        (PERIOD, float("nan"), "有限"),
        (PERIOD, float("inf"), "有限"),
        (PERIOD, 10**400, "超出可計算"),
        (COUNT, 0, "超出範圍"),
        (COUNT, 6, "超出範圍"),
        (GAINS, [1.0, -1.0], "超出範圍"),
        (GAINS, [1.0, float("nan")], "有限"),
        # 選項
        (MODE, "其他", "manual（手動）"),
        (MODE, ["auto"], "選項"),
        # 單位
        (PERIOD, Quantity(1, "m"), "單位有誤"),
        (PERIOD, Quantity(1, "秒秒"), "單位有誤"),
        (FLAG, Quantity(True, "s"), "不能有單位"),
        (MODE, Quantity("auto", "s"), "不能有單位"),
        # 陣列形狀
        (GAINS, [], "空的"),
        (GAINS, 1.0, "向量或矩陣"),
        (GAINS, [[1, 2], [3]], "各列長度不同"),
    ],
)
def test_invalid_values_name_block_parameter_and_fix(spec, value, clue):
    with pytest.raises(ParameterError) as caught:
        spec.check(value, "模組甲")
    message = str(caught.value)
    assert caught.value.block == "模組甲"
    assert spec.label in message
    assert clue in message
    assert caught.value.fix


def test_array_is_converted_copied_and_read_only():
    source = np.array([[1, 2], [3, 4]])
    result = GAINS.check(Quantity(source, "ms"))
    source[0, 0] = 99
    np.testing.assert_allclose(result, [[1e-3, 2e-3], [3e-3, 4e-3]])
    with pytest.raises(ValueError):
        result[0, 0] = 0


@pytest.mark.parametrize(
    "build",
    [
        lambda: ParamSpec("Bad", "名稱", 1.0),
        lambda: ParamSpec("a", " ", 1.0),
        lambda: ParamSpec("a", "甲", 5.0, maximum=1),
        lambda: ParamSpec("a", "甲", 1.0, minimum=2, maximum=0),
        lambda: ParamSpec("a", "甲", True, ParamKind.BOOLEAN, unit="s"),
        lambda: ParamSpec("a", "甲", "x", ParamKind.CHOICE),
        lambda: ParamSpec("a", "甲", [1.0], ParamKind.ARRAY, ndim=(3,)),
        lambda: PortSpec("u", "輸入", shape=(0,)),
        lambda: PortSpec("u", "輸入", shape=(1, 2, 3)),
        lambda: PortSpec("u", "輸入", required=False),
        lambda: PortSpec("u", "輸入", default=0.0),
        lambda: PortSpec("u", "輸入", SignalKind.BOOLEAN, required=False, default=0.0),
        lambda: PortSpec("u", "輸入", required=False, default=float("nan")),
        lambda: PortSpec("u", "輸入", SignalKind.BOOLEAN, unit="V"),
        lambda: BlockSpec("nodot", "甲", "測試", "說明"),
        lambda: BlockSpec("a.b", "", "測試", "說明"),
        lambda: BlockSpec("a.b", "甲", "測試", "說明", version=0),
        lambda: BlockSpec("a.b", "甲", "測試", "說明", params=(PERIOD, PERIOD)),
        lambda: BlockSpec(
            "a.b", "甲", "測試", "說明", (PortSpec("x", "入"),), (PortSpec("x", "出"),)
        ),
    ],
)
def test_wrong_specs_are_rejected(build):
    with pytest.raises(SpecError):
        build()


def test_specs_must_use_si_units():
    BlockSpec("a.b", "甲", "測試", "說明", params=(PERIOD,)).check_units()
    for unit in ("ms", "沒有"):
        spec = BlockSpec("a.b", "甲", "測試", "說明", (PortSpec("u", "輸入", unit=unit),))
        with pytest.raises(SpecError, match=unit):
            spec.check_units()


def test_sample_time_keeps_exact_decimal():
    assert SampleTime.discrete("0.1").period == Fraction(1, 10)
    assert SampleTime.discrete(0.1, 0.05) == SampleTime.discrete("0.1", "0.05")
    # 9 * 0.001 的浮點結果是 0.009000000000000001。
    period = PERIOD.check(Quantity(9, "ms"))
    assert SampleTime.discrete(period).period == Fraction(9, 1000)


@pytest.mark.parametrize(
    "arguments",
    [(0,), (-1,), ("0.1", "0.1"), ("0.1", "-0.01"), ("快",), (float("nan"),), (True,)],
)
def test_invalid_sample_times_are_rejected(arguments):
    with pytest.raises(SpecError):
        SampleTime.discrete(*arguments)


def test_period_is_only_for_discrete():
    with pytest.raises(SpecError):
        SampleTime("continuous", Fraction(1))
