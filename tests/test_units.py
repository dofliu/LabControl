import math

import pytest

from labcontrol.core.units import UnitError, is_si, si_factor


@pytest.mark.parametrize(
    ("unit", "target", "expected"),
    [
        ("ms", "s", 1e-3),
        ("rpm", "rad/s", 2 * math.pi / 60),
        ("deg", "rad", math.pi / 180),
        ("kgf*cm", "N*m", 9.80665e-2),
        ("V/rpm", "V*s/rad", 60 / (2 * math.pi)),
        ("kHz", "Hz", 1e3),
        ("g", None, 1e-3),
        ("1", "1", 1.0),
    ],
)
def test_factor_matches_hand_calculation(unit, target, expected):
    assert si_factor(unit, target) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(
    ("unit", "target"),
    [("m", "s"), ("沒有", "s"), (")(", "s"), ("3 m", "m"), (" ", "1"), ("degC", "K"), ("dB", "1")],
)
def test_invalid_or_unsupported_units_are_rejected(unit, target):
    with pytest.raises(UnitError):
        si_factor(unit, target)


@pytest.mark.parametrize(
    ("unit", "target"), [("Hz", "rad/s"), ("kHz", "rad/s"), ("rpm", "Hz"), ("V/Hz", "V*s/rad")]
)
def test_frequency_and_angular_velocity_are_not_mixed(unit, target):
    with pytest.raises(UnitError, match="2π"):
        si_factor(unit, target)


def test_is_si():
    assert all(is_si(u) for u in ("s", "kg", "rad/s", "N*m", "V", "ohm", "Hz", "K", "1"))
    assert not any(is_si(u) for u in ("ms", "g", "rpm", "deg", "%"))
