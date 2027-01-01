import math

import numpy as np
import pytest

from labcontrol.core.units import (
    Temperature,
    UnitError,
    conversion,
    is_si,
    is_temperature,
    same_unit,
)

ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE


@pytest.mark.parametrize(
    ("unit", "target", "expected"),
    [
        ("ms", "s", 1e-3),
        ("rpm", "rad/s", 2 * math.pi / 60),
        ("deg", "rad", math.pi / 180),
        ("kgf*cm", "N*m", 9.80665e-2),
        ("V/rpm", "V*s/rad", 60 / (2 * math.pi)),
        ("kHz", "Hz", 1e3),
        ("L/min", "m**3/s", 1e-3 / 60),
        ("bar", "Pa", 1e5),
        ("g", None, 1e-3),
        ("percent", "1", 1e-2),
        ("1", "1", 1.0),
        # 複合單位中的 °C 一定是溫差，不需要指明。
        ("degC/W", "K/W", 1.0),
        ("mV/degF", "V/K", 1.8e-3),
        ("degC/min", "K/s", 1 / 60),
    ],
)
def test_factor_matches_hand_calculation(unit, target, expected):
    result = conversion(unit, target)
    assert result.factor == pytest.approx(expected, rel=1e-14)
    assert result.offset == 0.0


@pytest.mark.parametrize(
    ("value", "unit", "kind", "expected"),
    [
        (25, "degC", ABSOLUTE, 298.15),
        (25, "degC", DIFFERENCE, 25),
        (25, "℃", ABSOLUTE, 298.15),
        (25, "°C", DIFFERENCE, 25),
        (-40, "degC", ABSOLUTE, 233.15),
        (-40, "degF", ABSOLUTE, 233.15),
        (32, "degF", ABSOLUTE, 273.15),
        (212, "℉", ABSOLUTE, 373.15),
        (18, "degF", DIFFERENCE, 10),
        (18, "delta_degF", DIFFERENCE, 10),
        (25, "delta_degC", DIFFERENCE, 25),
        (300, "K", ABSOLUTE, 300),
        (300, "K", DIFFERENCE, 300),
        (500, "mK", DIFFERENCE, 0.5),
    ],
)
def test_temperature_matches_hand_calculation(value, unit, kind, expected):
    result = conversion(unit, "K", kind)
    assert result.apply(value) == pytest.approx(expected, rel=1e-14)
    assert result.invert(expected) == pytest.approx(value, rel=1e-13)


@pytest.mark.parametrize(("value", "unit"), [(-273.15, "degC"), (-459.67, "degF")])
def test_absolute_zero_is_exact(value, unit):
    assert conversion(unit, "K", ABSOLUTE).apply(value) == 0.0


def test_conversion_between_offset_units_and_arrays():
    result = conversion("degF", "degC", ABSOLUTE)
    np.testing.assert_allclose(result.apply(np.array([32.0, 212.0])), [0, 100], atol=1e-12)
    np.testing.assert_allclose(result.invert(np.array([0.0, 100.0])), [32, 212], atol=1e-12)


@pytest.mark.parametrize(
    ("unit", "kind", "clue"),
    [
        ("degC", None, "溫度還是溫差"),
        ("degF", None, "溫度還是溫差"),
        ("delta_degC", ABSOLUTE, "是溫差"),
        ("s", ABSOLUTE, "不能換算"),
    ],
)
def test_ambiguous_or_mixed_temperature_is_rejected(unit, kind, clue):
    with pytest.raises(UnitError, match=clue):
        conversion(unit, "K", kind)


@pytest.mark.parametrize(
    ("unit", "target"),
    [
        ("m", "s"),
        ("N*m", "N"),
        ("沒有", "s"),
        (")(", "s"),
        ("3 m", "m"),
        (" ", "1"),
        ("dB", "1"),
        ("dBm", "W"),
        ("dB/Hz", "s"),
    ],
)
def test_invalid_or_unsupported_units_are_rejected(unit, target):
    with pytest.raises(UnitError):
        conversion(unit, target)


@pytest.mark.parametrize(
    ("unit", "target"), [("Hz", "rad/s"), ("kHz", "rad/s"), ("rpm", "Hz"), ("V/Hz", "V*s/rad")]
)
def test_frequency_and_angular_velocity_are_not_mixed(unit, target):
    with pytest.raises(UnitError, match="2π"):
        conversion(unit, target)


def test_is_si():
    assert all(is_si(u) for u in ("s", "kg", "rad/s", "N*m", "V", "ohm", "Hz", "K", "K/W", "1"))
    assert not any(is_si(u) for u in ("ms", "g", "rpm", "deg", "%", "degC", "degF"))


def test_is_temperature():
    assert all(is_temperature(u) for u in ("K", "degC", "delta_degC", "degF"))
    assert not any(is_temperature(u) for u in ("K/W", "K**2", "s", "1"))


@pytest.mark.parametrize(
    "unit",
    [
        "2**9**9",
        "2^9^9**9",
        "9⁹⁹⁹⁹⁹⁹⁹⁹⁹",
        "9**999999999",
        "9**1e9",
        "9**9.0**9**9",
        "((((9*m)**99)**99)**99)**99",
        "9**(9**9*9**9)",
        "m*" * 60 + "m",
    ],
)
def test_huge_powers_are_refused_without_computing(unit):
    """pint 會實際計算次方，這些寫法能讓程式停住；檔案可能來自別人。"""
    with pytest.raises(UnitError, match="太長或次方太複雜"):
        conversion(unit)


@pytest.mark.parametrize(
    ("unit", "factor"),
    [
        ("kg*m**2/s**2", 1),
        ("kg m^2 s^-3 A^-1", 1),
        ("m²", 1),
        ("s⁻¹", 1),
        ("cm**-3", 1e6),
        ("(km/h)**2", 1 / 3.6**2),
        ("m**0.5", 1),
        ("m**(1/2)", 1),
        ("m ** (-2)", 1),
    ],
)
def test_ordinary_powers_still_work(unit, factor):
    assert conversion(unit).factor == pytest.approx(factor, rel=1e-12)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("K", "K", True),
        ("ohm", "Ω", True),
        ("N*m", "N·m", True),
        ("Pa", "N/m**2", True),
        ("1", "dimensionless", True),
        ("Hz", "1/s", True),
        ("Pa", "kPa", False),
        ("rad/s", "rpm", False),
        ("rad/s", "Hz", False),
        ("K", "degC", False),
        ("K", "1", False),
        ("V", "A", False),
        ("V", "亂碼", False),
        ("V", "", False),
    ],
)
def test_same_unit_needs_the_same_size(a, b, same):
    assert same_unit(a, b) is same_unit(b, a) is same
