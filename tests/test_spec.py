from fractions import Fraction

import numpy as np
import pytest

from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    SpecError,
)
from labcontrol.core.units import Quantity, Temperature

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


AMBIENT = ParamSpec("ambient", "環境溫度", 293.15, unit="K", temperature=Temperature.ABSOLUTE)
RISE = ParamSpec("rise", "溫升", 10.0, unit="K", temperature=Temperature.DIFFERENCE)


def test_temperature_and_difference_parameters_convert_differently():
    assert AMBIENT.check(Quantity(25, "degC")) == pytest.approx(298.15, rel=1e-14)
    assert RISE.check(Quantity(25, "degC")) == 25.0
    assert RISE.check(Quantity(-5, "degC")) == -5.0
    assert AMBIENT.check(Quantity(-459.67, "degF")) == 0.0
    points = ParamSpec(
        "points", "溫度點", [300.0], ParamKind.ARRAY, unit="K", temperature=Temperature.ABSOLUTE
    )
    np.testing.assert_allclose(points.check(Quantity([0, 100], "degC")), [273.15, 373.15])


@pytest.mark.parametrize(
    ("spec", "value", "clue"),
    [
        (AMBIENT, Quantity(-300, "degC"), "大於或等於 0"),
        (AMBIENT, Quantity(5, "delta_degC"), "是溫差"),
        (ParamSpec("x", "溫度", 1.0, unit="K"), Quantity(5, "degC"), "溫度還是溫差"),
        (ParamSpec("x", "溫度", 1, ParamKind.INTEGER, "K"), Quantity(5, "degF"), "單位有誤"),
    ],
)
def test_wrong_temperatures_are_rejected(spec, value, clue):
    with pytest.raises(ParameterError, match=clue):
        spec.check(value, "加熱器")


def test_kelvin_must_state_temperature_or_difference():
    port = PortSpec("t", "溫度", unit="K", temperature=Temperature.ABSOLUTE)
    BlockSpec("a.b", "甲", "測試", "說明", (port,), params=(AMBIENT, RISE)).check_units()
    for unit, temperature in (("K", None), ("s", Temperature.ABSOLUTE)):
        wrong = PortSpec("t", "溫度", unit=unit, temperature=temperature)
        with pytest.raises(SpecError, match="temperature"):
            BlockSpec("a.b", "甲", "測試", "說明", (wrong,)).check_units()
    with pytest.raises(SpecError, match="temperature"):
        PortSpec("t", "溫度", temperature=Temperature.ABSOLUTE)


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


@pytest.mark.parametrize(
    "create",
    [
        lambda: PortSpec("u", "輸入", kind="number"),
        lambda: ParamSpec("k", "增益", 1.0, kind="real"),
        lambda: SampleTime("discrete", 0.1),
        lambda: BlockSpec("a.b", "甲", "測試", "說明", sample_time=0.1),
    ],
)
def test_wrong_types_in_spec_are_rejected(create):
    with pytest.raises(SpecError, match="型別不符"):
        create()
