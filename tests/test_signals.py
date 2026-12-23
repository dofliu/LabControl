import dataclasses

import numpy as np
import pytest

from labcontrol.core.errors import SpecError
from labcontrol.core.signals import EnumSpec, SignalError, SignalKind, describe_shape
from labcontrol.core.spec import PortSpec

STATE = EnumSpec("test.state", {0: "停止", 1: "運轉", -1: "故障"})
NUMBER = PortSpec("u", "輸入", shape=None)
BOOLEAN = PortSpec("on", "啟用", SignalKind.BOOLEAN, shape=None)
ENUM = PortSpec("state", "狀態", SignalKind.ENUM, shape=None, enum=STATE)


@pytest.mark.parametrize(
    ("port", "value", "dtype"),
    [(NUMBER, 3, np.float64), (BOOLEAN, True, np.bool_), (ENUM, -1, np.int64)],
)
@pytest.mark.parametrize("shape", [(), (3,), (1,), (2, 3)])
def test_every_kind_supports_scalar_vector_matrix(port, value, dtype, shape):
    signal = np.full(shape, value)
    result = port.check(signal, shape)
    assert result.dtype == dtype
    assert result.shape == shape
    np.testing.assert_array_equal(result, signal)
    # 維度固定的埠不必另外指定。
    np.testing.assert_array_equal(dataclasses.replace(port, shape=shape).check(signal), signal)


@pytest.mark.parametrize(
    ("port", "value", "clue"),
    [
        (NUMBER, True, "需要數值"),
        (NUMBER, 1j, "需要數值"),
        (NUMBER, "1", "需要數值"),
        (NUMBER, None, "需要數值"),
        (BOOLEAN, 1, "需要布林"),
        (BOOLEAN, 0.0, "需要布林"),
        (ENUM, 1.0, "需要列舉"),
        (ENUM, True, "需要列舉"),
        (ENUM, 2, "沒有 2 這個值"),
        (ENUM, [0, 9, 5], "沒有 5、9 這個值"),
        (NUMBER, [[1, 2], [3]], "各列長度不同"),
    ],
)
def test_wrong_kind_names_block_port_and_fix(port, value, clue):
    with pytest.raises(SignalError, match=clue) as caught:
        port.check(value, block="模組甲")
    assert (caught.value.block, caught.value.port) == ("模組甲", port.name)
    with pytest.raises(SignalError, match=port.name):
        port.check(value)


@pytest.mark.parametrize(
    ("shape", "value", "clue"),
    [
        ((), [1.0], "需要純量，收到長度 1 的向量"),
        ((3,), [1.0, 2.0], "需要長度 3 的向量，收到長度 2 的向量"),
        ((2, 3), np.zeros((3, 2)), "需要2×3 的矩陣，收到3×2 的矩陣"),
        ((3,), 1.0, "收到純量"),
    ],
)
def test_wrong_shape_is_rejected_without_broadcasting(shape, value, clue):
    with pytest.raises(SignalError, match=clue):
        NUMBER.check(value, shape)


def test_non_finite_numbers_are_left_to_the_engine():
    assert np.isnan(NUMBER.check(float("nan")))


def test_enum_error_lists_members():
    with pytest.raises(SignalError) as caught:
        ENUM.check(7)
    assert "1（運轉）" in caught.value.fix


def test_enum_is_read_only_and_compared_by_content():
    source = {0: "停止", 1: "運轉", -1: "故障"}
    same = EnumSpec("test.state", source)
    source[2] = "其他"
    assert same == STATE
    assert same != EnumSpec("test.state", {0: "停止"})
    with pytest.raises(TypeError):
        same.members[0] = "改名"


@pytest.mark.parametrize(
    ("name", "members"),
    [
        ("", {0: "甲"}),
        ("a", {}),
        ("a", {True: "甲"}),
        ("a", {0.5: "甲"}),
        ("a", {2**63: "甲"}),
        ("a", {0: " "}),
        ("a", {0: "甲", 1: "甲"}),
    ],
)
def test_wrong_enums_are_rejected(name, members):
    with pytest.raises(SpecError):
        EnumSpec(name, members)


@pytest.mark.parametrize(
    "options",
    [
        {"kind": SignalKind.ENUM},
        {"enum": STATE},
        {"kind": SignalKind.ENUM, "enum": STATE, "unit": "V"},
        {"kind": SignalKind.ENUM, "enum": STATE, "required": False, "default": 9},
        {"required": False, "default": [1.0, 2.0]},
    ],
)
def test_wrong_ports_are_rejected(options):
    with pytest.raises(SpecError):
        PortSpec("u", "輸入", **options)


def test_enum_port_accepts_member_as_default():
    port = PortSpec("u", "輸入", SignalKind.ENUM, required=False, default=-1, enum=STATE)
    assert port.default == -1


def test_describe_shape():
    assert [describe_shape(s) for s in ((), (4,), (2, 3))] == [
        "純量",
        "長度 4 的向量",
        "2×3 的矩陣",
    ]
