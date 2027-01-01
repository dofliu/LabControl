"""校正與工程單位換算：和手算、有理數及 SciPy 比對，並確認送到裝置的命令不超過原本的限制。"""

import json
import math
import random
import re
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import interp1d
from scipy.stats import linregress
from test_hardware import LONG
from test_realtime import FakeClock, Manual

from labcontrol.apps.hardware import Choice, Connection, check, needs
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity, UnitError
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.calibration import (
    CalibratedDevice,
    Calibration,
    CalibrationError,
    Method,
    calibrate,
)
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Watchdog,
    WatchdogError,
)
from labcontrol.io.safety import OutputLimit, OutputState
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

DAY = date(2026, 12, 31)
TWO, LINEAR, TABLE = Method.TWO_POINT, Method.LINEAR, Method.TABLE
RECORD = {"day": DAY, "basis": "測試用的數值，不是實測"}


def make(method, raw, reference, raw_unit="V", unit="Pa", **options):
    return calibrate(method, raw, reference, raw_unit=raw_unit, unit=unit, **RECORD, **options)


# --- 換算 ---


def test_two_points_match_hand_calculation():
    """0.5 到 4.5 V 對應 0 到 10 bar：2 V 是 3.75 bar，4–20 mA 的做法相同。"""
    found = make(TWO, [4500, 500], [10, 0], "mV", "bar")
    assert (found.raw_unit, found.unit) == ("V", "Pa")
    assert found.raw == (4.5, 0.5) and found.reference == (1e6, 0)
    assert found.gain == 250_000 and found.offset == -125_000
    assert found.raw_range == (0.5, 4.5) and found.value_range == (0, 1e6)
    assert found.to_value(2) == 375_000
    assert found.to_raw(375_000) == 2
    assert found.deviation is None
    assert "只有兩個校正點" in found.notes[0]


@pytest.mark.parametrize(
    ("unit", "values", "expected"),
    [
        ("degC", [0, 100], [273.15, 373.15]),
        ("degF", [32, 212], [273.15, 373.15]),
        ("K", [273.15, 373.15], [273.15, 373.15]),
        ("delta_degC", [-5, 5], [-5, 5]),
        ("delta_degF", [-9, 9], [-5, 5]),
        ("rpm", [0, 30], [0, math.pi]),
        ("%", [0, 50], [0, 0.5]),
    ],
)
def test_units(unit, values, expected):
    assert make(TWO, [0, 1], values, unit=unit).reference == pytest.approx(expected, rel=1e-12)


def test_least_squares_by_hand():
    """(0,1)、(1,3)、(2,4)、(3,8)：斜率 2.2、截距 0.7，殘差平方和 1.8。"""
    found = make(LINEAR, [2, 0, 3, 1], [4, 1, 8, 3])
    assert (found.gain, found.offset) == pytest.approx((2.2, 0.7), rel=1e-14)
    assert found.residuals == pytest.approx((-1.1, 0.3, 0.7, 0.1), abs=1e-14)
    assert found.deviation == pytest.approx(math.sqrt(1.8 / 2), rel=1e-14)
    assert "可能不是直線" in found.notes[0]


@pytest.mark.parametrize("seed", range(20))
def test_least_squares_matches_scipy_and_fractions(seed):
    source = random.Random(seed)
    n = source.randint(3, 30)
    raw = [source.uniform(-5, 5) * 10 ** source.randint(-2, 3) for _ in range(n)]
    slope = source.choice([-1, 1]) * 10 ** source.uniform(-3, 4)
    reference = [slope * x + 300 + source.gauss(0, abs(slope)) for x in raw]
    found = make(LINEAR, raw, reference)
    expected = linregress(raw, reference)
    assert found.gain == pytest.approx(expected.slope, rel=1e-9)
    xs, ys = [list(map(Fraction, v)) for v in (raw, reference)]
    mx, my = sum(xs) / n, sum(ys) / n
    gain = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )
    offset = my - gain * mx
    assert found.gain == pytest.approx(float(gain), rel=1e-12)
    size = max(map(abs, reference))
    assert found.offset == pytest.approx(float(offset), rel=1e-12, abs=1e-13 * size)
    errors = [float(y - gain * x - offset) for x, y in zip(xs, ys, strict=True)]
    assert found.residuals == pytest.approx(errors, rel=1e-9, abs=1e-12 * size)
    assert found.deviation == pytest.approx(math.sqrt(sum(e * e for e in errors) / (n - 2)))


@pytest.mark.parametrize("size", [1e-200, 1e200])
def test_least_squares_with_extreme_sizes(size):
    found = make(LINEAR, [0, size, 2 * size, 3 * size], [1, 3, 4, 8])
    assert found.gain * size == pytest.approx(2.2, rel=1e-14)


@pytest.mark.parametrize("seed", range(20))
def test_table_matches_scipy_and_returns(seed):
    """查表在每一點剛好等於參考值；來回換算一致，遞增與遞減都可以。"""
    source = np.random.default_rng(seed)
    n = int(source.integers(2, 15))
    raw = np.cumsum(source.uniform(0.01, 1, n)) - 2
    reference = np.cumsum(source.uniform(0.01, 50, n)) * (-1 if seed % 2 else 1)
    order = source.permutation(n)
    found = make(TABLE, raw[order], reference[order])
    assert found.residuals == (0,) * n
    assert found.gain is None and found.offset is None and found.deviation is None
    other, back = interp1d(raw, reference), interp1d(reference, raw)
    for x in source.uniform(raw[0], raw[-1], 50):
        value = found.to_value(x)
        assert value == pytest.approx(float(other(x)), rel=1e-11, abs=1e-11)
        assert found.to_raw(value) == pytest.approx(x, rel=1e-10, abs=1e-10)
    for y in source.uniform(*sorted((reference[0], reference[-1])), 50):
        assert found.to_raw(y) == pytest.approx(float(back(y)), rel=1e-11, abs=1e-11)
        assert found.to_value(found.to_raw(y)) == pytest.approx(y, rel=1e-10, abs=1e-10)


def test_table_that_turns_back_is_only_for_inputs():
    """物理量先增加再減少：讀取時可以換算，反向不行；範圍包含中間的最高點。"""
    found = make(TABLE, [0, 1, 2], [0, 5, 1])
    assert found.to_value(1.5) == 3 and found.value_range == (0, 5)
    assert not found.invertible
    with pytest.raises(CalibrationError, match="不只一個原始值"):
        found.to_raw(3)
    device = CalibratedDevice(SimulatedDevice(), {"AI0": found})
    assert (device.channels[0].minimum, device.channels[0].maximum) == (0, 5)
    with pytest.raises(ChannelError, match="「AO0」：是輸出，但同一個物理量"):
        CalibratedDevice(SimulatedDevice(), {"AO0": found})
    # 中間持平的一段同樣不能反向換算。
    assert not make(TABLE, [0, 1, 2, 3], [0, 5, 5, 9]).invertible


# --- 範圍 ---


@pytest.mark.parametrize("method", Method)
def test_nothing_is_extrapolated(method):
    raw = [1, 4] if method is TWO else [1, 2, 4]
    found = make(method, raw, [10 * x for x in raw])
    for beyond in (0.999, 4.001, -math.inf, math.nan, True, "2"):
        with pytest.raises(CalibrationError, match="超出校正可以使用的範圍 1 到 4 V，不能換算"):
            found.to_value(beyond)
    for beyond in (9.99, 40.01, math.nan):
        with pytest.raises(CalibrationError, match="超出校正可以使用的範圍 10 到 40 Pa"):
            found.to_raw(beyond)
    with pytest.raises(CalibrationError, match="超出校正"):
        found.errors([5], [50])


def test_rounding_never_leaves_the_range():
    source = random.Random(3)
    for _ in range(500):
        raw = [source.uniform(0, 5) for _ in range(4)]
        found = make(LINEAR, raw, [source.uniform(-9, 9) for _ in raw])
        low, high = found.raw_range
        for value in found.value_range:
            assert low <= found.to_raw(value) <= high


def test_a_wider_range_must_be_given_and_is_reported():
    found = make(TWO, [1, 4], [10, 40], usable=(0, 5))
    assert found.to_value(0) == 0 and found.to_value(5) == 50
    assert found.calibrated == (1, 4) and found.raw_range == (0, 5)
    assert found.notes[1].startswith("0 到 1 V、4 到 5 V 在校正點之外，是外插的結果")
    assert make(TWO, [1, 4], [10, 40], usable=(1, 4)).notes == found.notes[:1]
    millivolts = make(TWO, [1000, 4000], [10, 40], "mV", usable=(0, 5000))
    assert millivolts.usable == (0, 5)
    for usable in ((2, 5), (0, 3), (5, 0), (0, 2, 5)):
        with pytest.raises(CalibrationError, match="沒有包含全部的校正點"):
            make(TWO, [1, 4], [10, 40], usable=usable)
    with pytest.raises(CalibrationError, match="查表不能在校正點之外使用"):
        make(TABLE, [1, 4], [10, 40], usable=(0, 5))


def test_checking_with_other_points():
    found = make(TWO, [0, 4], [0, 40])
    assert found.errors([1, 2], [11, 19]) == (1, -1)
    with pytest.raises(CalibrationError, match="原始值有 1 筆，參考值有 2 筆"):
        found.errors([1], [1, 2])


# --- 紀錄 ---


@pytest.mark.parametrize(
    ("method", "raw", "reference", "options", "words"),
    [
        (TWO, [1, 2, 3], [1, 2, 3], {}, "需要剛好 2 個校正點，目前有 3 個"),
        (LINEAR, [1, 2], [1, 2], {}, "需要至少 3 個校正點"),
        (TABLE, [1], [1], {}, "需要至少 2 個校正點"),
        (TWO, [1, 2], [1], {}, "原始值有 2 筆，參考值有 1 筆"),
        (LINEAR, [2, 2, 2], [1, 2, 3], {}, "每個校正點的原始值都是 2"),
        (TABLE, [1, 2, 2], [1, 2, 3], {}, "原始值 2 重複"),
        (TWO, [1, 2], [3, 3], {}, "物理量不隨原始值改變"),
        (TWO, [1, math.nan], [1, 2], {}, "原始值「nan」不是有限的數值"),
        (TWO, [1, 2], [1, True], {}, "參考值「True」不是有限"),
        (TWO, [1, 2], [1, 10**400], {}, "不是有限的數值"),
        (TWO, 3, [1, 2], {}, "原始值「3」不是有限"),
        (TWO, [0, 1e-300], [0, 1e300], {}, "超出浮點數的範圍"),
        (LINEAR, [0, 1e-300, 2e-300], [0, 1e300, 2e300], {}, "超出浮點數的範圍"),
        (TWO, [1, 2], [-300, 0], {"unit": "degC"}, "-300 degC 低於絕對零度"),
        (TWO, [1, 2], [-5, 5], {"unit": "K"}, "低於絕對零度"),
        ("linear", [1, 2, 3], [1, 2, 3], {}, "沒有校正方法"),
    ],
)
def test_bad_points(method, raw, reference, options, words):
    with pytest.raises(CalibrationError, match=words):
        make(method, raw, reference, **options)


def test_the_record_is_required():
    points = (TWO, [1, 2], [1, 2])
    units = {"raw_unit": "V", "unit": "Pa"}
    for basis in ("", "  ", None):
        with pytest.raises(CalibrationError, match="沒有校正的依據"):
            calibrate(*points, **units, day=DAY, basis=basis)
    with pytest.raises(CalibrationError, match="沒有校正的日期"):
        calibrate(*points, **units, day="2026-12-31", basis="電表")
    assert calibrate(*points, **units, day=datetime(2026, 1, 2, 3), basis="電表").day == date(
        2026, 1, 2
    )
    with pytest.raises(CalibrationError, match="單位「bar」不是 SI"):
        Calibration(TWO, (1, 2), (1, 2), "V", "bar", DAY, "電表")
    with pytest.raises(UnitError):
        make(TWO, [1, 2], [1, 2], unit="溫度")


def test_description():
    found = make(LINEAR, [0, 1, 2, 3], [1, 3, 4, 8], usable=(0, 4))
    assert found.describe() == (
        "方法：多點最小平方，4 個校正點",
        "換算：物理量 = 2.2 Pa/V × 原始值 + 0.7 Pa",
        "範圍：0 到 4 V 對應 0.7 到 9.5 Pa",
        "殘差：最大 1.1 Pa，標準差 0.948683 Pa",
        "日期：2026-12-31",
        "依據：測試用的數值，不是實測",
        "注意：最大的殘差 1.1 Pa 超過參考值變化範圍的 5%：可能不是直線，或有一點記錄錯誤",
        "注意：3 到 4 V 在校正點之外，是外插的結果，沒有量測的依據",
    )
    torque = make(TWO, [0, 1], [0, 2], unit="N*m")
    assert torque.describe()[1] == "換算：物理量 = 2 (N*m)/V × 原始值 + 0 N*m"
    hidden = calibrate(
        TABLE, [0, 1], [5, 0], raw_unit="1", unit="1", day=DAY, basis="電表\n\u202e假的"
    )
    lines = hidden.describe()
    assert lines[1] == "範圍：0 到 1 對應 0 到 5"
    assert lines[3] == "依據：電表 \\u202e假的"


@pytest.mark.parametrize("seed", range(10))
def test_saved_records_are_identical(seed):
    source = random.Random(seed)
    method = source.choice(list(Method))
    raw = [source.uniform(0, 5) for _ in range(2 if method is TWO else 6)]
    usable = None if method is TABLE or seed % 2 else (-1, 6)
    found = make(method, raw, [source.uniform(0, 99) for _ in raw], "mV", "degC", usable=usable)
    again = Calibration.from_dict(json.loads(json.dumps(found.to_dict())))
    assert again == found
    low, high = found.raw_range
    for x in (low, high, (low + high) / 2):
        assert again.to_value(x) == found.to_value(x)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (None, "不是物件"),
        ({"points": ...}, "缺少 points"),
        ({"password": "x"}, "不認得的欄位「password」"),
        ({"method": "cubic"}, "方法或日期"),
        ({"method": []}, "方法或日期"),
        ({"day": "昨天"}, "方法或日期"),
        ({"day": 5}, "方法或日期"),
        ({"points": [[1, 2], [3]]}, "校正點不是"),
        ({"points": "12"}, "校正點不是"),
        ({"points": [[1, "2"], [3, 4]]}, "參考值「2」不是有限"),
        ({"basis": 3}, "沒有校正的依據"),
        ({"unit": "bar"}, "不是 SI 單位"),
        ({"unit": []}, "單位是空白的"),
        ({"usable": "01"}, "可以使用的範圍「0」"),
    ],
)
def test_damaged_records(change, words):
    data = make(TWO, [1, 2], [3, 4]).to_dict()
    for key, value in (change or {}).items():
        data[key] = value
        if value is ...:
            del data[key]
    with pytest.raises(LabControlError, match=words):
        Calibration.from_dict(None if change is None else data)


# --- 裝置 ---


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def inner(clock):
    return SimulatedDevice(timeout=0.25, clock=clock, sleep=clock.sleep)


def channel(device, name):
    return next(c for c in device.channels if c.name == name)


PRESSURE = make(TWO, [0.5, 4.5], [0, 1e6])
# 馬達的轉速隨電壓下降的比例改變，接線相反，因此遞減。
SPEED = make(TABLE, [0, 1, 3, 5], [100, 60, -20, -40], unit="rad/s")


def test_channels(inner):
    device = CalibratedDevice(inner, {"AI1": PRESSURE, "AO0": SPEED, "PWM0": _duty()})
    assert [c.name for c in device.channels] == [c.name for c in inner.channels]
    assert channel(device, "AI1") == ChannelSpec(
        "AI1", ChannelKind.ANALOG, Direction.INPUT, 0, 1e6, "Pa"
    )
    found = channel(device, "AO0")
    assert (found.minimum, found.maximum, found.unit) == (-40, 100, "rad/s")
    duty = channel(device, "PWM0")
    assert (duty.kind, duty.minimum, duty.maximum, duty.unit) == (ChannelKind.ANALOG, 0, 12, "V")
    assert channel(device, "AI0") is channel(inner, "AI0")
    assert device.calibrations["AI1"] is PRESSURE
    assert device.simulated and device.verification_label() == "模擬裝置"
    assert (device.name, device.timeout) == (inner.name, inner.timeout)


def _duty():
    return make(TWO, [0, 1], [0, 12], "1", "V")


def test_readings(inner):
    """沒有校正的通道不變；超出校正範圍的讀值不可當成資料。"""
    inner.set_input("AI0", 2.5)
    inner.set_input("AI1", lambda t: 2.0 if t < 5 else 0.3)
    device = CalibratedDevice(inner, {"AI1": PRESSURE})
    with device.connect("AI0", "AI1", "DI0"):
        assert [c.name for c in inner.selected] == ["AI0", "AI1", "DI0"]
        found = device.read()
        assert found.values == {"AI0": 2.5, "AI1": 375_000, "DI0": False}
        assert found.time == 0
        assert device.read("DI0").values == {"DI0": False}
        inner._clock.now += 10
        with pytest.raises(DeviceDataError) as caught:
            device.read("AI1")
        assert str(caught.value).startswith(
            "裝置「模擬裝置」的通道「AI1」：的讀值 0.3 V 超出校正可以使用的範圍 0.5 到 4.5 V，不能換算"
        )
        assert device.read("AI0").values == {"AI0": 2.5}  # 連線仍然正常
    assert inner.state is DeviceState.CLOSED


def test_range_is_limited_by_both(inner):
    """校正在 5 V 的板子完成，通道只到 3.3 V：只有共同的部分可以使用。"""
    board = SimulatedDevice(
        channels=[ChannelSpec("A", ChannelKind.ANALOG, Direction.INPUT, 0, 3.3, "V")]
    )
    device = CalibratedDevice(board, {"A": PRESSURE})
    assert device.raw_range("A") == (0.5, 3.3)
    assert device.channels[0].maximum == pytest.approx(700_000, rel=1e-12)
    with board, device.connect("A"):
        board.set_input("A", 9)  # 讀值停在 3.3 V
        assert device.read().values["A"] == device.channels[0].maximum


@pytest.mark.parametrize(
    ("name", "found", "words"),
    [
        ("X", PRESSURE, "「X」：不存在"),
        ("DO0", PRESSURE, "是數位輸出，不能套用校正"),
        ("SERVO0", PRESSURE, "是伺服輸出，不能套用校正"),
        ("PWM0", PRESSURE, "的單位是 1，但校正的原始值是 V"),
        ("AI0", make(TWO, [0, 1], [0, 1], "A"), "的單位是 V，但校正的原始值是 A"),
        ("AI0", make(TWO, [6, 9], [0, 1]), "0 到 5 V 和校正的 6 到 9 V 沒有重疊"),
        ("AI0", make(TWO, [5, 9], [0, 1]), "沒有重疊"),
        ("AI0", make(TABLE, [0, 5, 9], [2, 2, 3]), "物理量沒有改變"),
    ],
)
def test_wrong_channels(inner, name, found, words):
    with pytest.raises(ChannelError, match=words):
        CalibratedDevice(inner, {name: found})


class Board(SimulatedDevice):
    """當成實際的裝置：沒有收到安全值時拒絕輸出，並記錄看門狗與每一次寫入。"""

    simulated = False
    watchdog = Watchdog("測試用的看門狗", 2.0, 0.25)

    def __init__(self, **options):
        super().__init__("板子", **options)
        self.fallback = None
        self.sent = []

    def _open(self, channels, fallback):
        if fallback is None and any(c.direction is Direction.OUTPUT for c in channels):
            raise self._error(ChannelError, "沒有安全值", "經由安全管理連線")
        self.fallback = fallback
        super()._open(channels, fallback)

    def _write(self, values):
        super()._write(values)
        self.sent.append((self._clock(), dict(values)))


def test_watchdog_and_safety_cannot_be_bypassed(clock):
    board = Board(clock=clock)
    device = CalibratedDevice(board, {"AO0": SPEED})
    assert device.verification_label() == "尚未實機驗證" and not device.simulated
    assert device.describe_watchdog(0.5) == board.describe_watchdog(0.5)
    assert device.max_command_timeout == 2
    with pytest.raises(ChannelError, match="沒有安全值"):
        device.connect("AO0")
    assert (device.state, board.state) == (DeviceState.CLOSED, DeviceState.CLOSED)
    device.connect("AO0", "DO0", fallback=Fallback({"AO0": 20, "DO0": True}, 0.5))
    assert board.fallback == Fallback({"AO0": 2, "DO0": True}, 0.5)  # 裝置收到的是電壓
    device.close()
    assert board.sent == []

    board.watchdog = None
    with pytest.raises(WatchdogError, match="沒有看門狗"):
        Manual(device, {"AO0": OutputLimit(0, rate=1)})
    with pytest.raises(WatchdogError):
        device.connect("AO0", fallback=Fallback({"AO0": 20}, 0.5))
    device.connect("AI0").close()  # 只讀取不受影響


def test_failures_are_passed_on(inner):
    device = CalibratedDevice(inner, {"AI1": PRESSURE})
    inner.inject(FaultKind.TIMEOUT, Operation.CONNECT)
    with pytest.raises(DeviceTimeoutError):
        device.connect("AI1")
    inner.set_input("AI1", 1)
    device.connect("AI1")
    inner.inject(FaultKind.TIMEOUT, Operation.READ)
    with pytest.raises(DeviceTimeoutError, match="「模擬裝置」"):
        device.read()
    assert device.state is DeviceState.OPEN
    assert device.read().values == {"AI1": 125_000}
    inner.unplug()
    with pytest.raises(DeviceLostError):
        device.read()
    assert (device.state, inner.state) == (DeviceState.LOST, DeviceState.LOST)
    device.close()
    assert inner.state is DeviceState.CLOSED
    inner.plug()
    device.connect("AI1").close()


# --- 輸出的限制 ---


def test_limits_by_hand(inner):
    """遞減的校正：上下限交換；變化率以範圍內最平緩的一段計算。"""
    device = CalibratedDevice(inner, {"AO0": SPEED, "AI1": PRESSURE})
    found = device.convert_limit("AO0", OutputLimit(2, 0.5, 2.5, 0.1))
    assert found == OutputLimit(20, 0, 80, 4)  # 每 V 改變 40 rad/s
    assert device.convert_limit("AO0", OutputLimit(2, 0.5, 4, 0.1)).rate == 1  # 3 V 以上是 10
    assert device.convert_limit("AO0", OutputLimit(2, 0.5, 3, 0.1)).rate == 4
    assert device.convert_limit("AO0", OutputLimit(2, None, 4, 0.1)) == OutputLimit(
        20, -30, None, 1
    )
    assert device.convert_limit("AO0", OutputLimit(2, rate=math.inf)).rate == math.inf
    for limit, words in (
        (OutputLimit(6, rate=1), "安全值 6 V 超出可以換算的範圍 0 到 5 V"),
        (OutputLimit(2, -1, rate=1), "下限 -1 V"),
        (OutputLimit(2, maximum=math.nan, rate=1), "上限 nan V"),
    ):
        with pytest.raises(ChannelError, match=words):
            device.convert_limit("AO0", limit)
    with pytest.raises(ChannelError, match="沒有套用校正"):
        device.convert_limit("AO1", OutputLimit(0, rate=1))
    with pytest.raises(ChannelError, match="沒有通道「X」"):
        device.convert_limit("X", OutputLimit(0, rate=1))
    with pytest.raises(ChannelError, match="是輸入"):
        device.convert_limit("AI1", OutputLimit(1, rate=1))


@pytest.mark.parametrize("seed", range(40))
def test_device_never_receives_more_than_the_raw_limits(seed):
    """以換算後的單位填寫限制與命令，裝置收到的原始值仍在原本的上下限與變化率之內。"""
    source = random.Random(seed)
    clock = FakeClock()
    board = Board(clock=clock, sleep=clock.sleep)
    sign = source.choice([-1, 1])
    raw = sorted(source.uniform(-0.5, 5.5) for _ in range(6))
    values = [sign * 50 * x + source.uniform(-1, 1) for x in raw]
    if seed % 2:
        steps = [source.uniform(0.1, 60) for _ in raw]
        values = [300 + sign * sum(steps[: i + 1]) for i in range(6)]
    found = make(TABLE if seed % 2 else LINEAR, raw, values)
    device = CalibratedDevice(board, {"AO0": found})
    a, b, low, high = sorted(source.uniform(*device.raw_range("AO0")) for _ in range(4))
    safe = source.choice([a, b, low, high])
    low, high = (a, high) if seed % 3 else (b, low)
    limit = OutputLimit(safe, low, high, source.uniform(0.5, 20))
    outputs = Manual(
        device, {"AO0": device.convert_limit("AO0", limit)}, command_timeout=0.5, clock=clock
    )
    span = channel(device, "AO0")
    outputs.connect()
    assert board.fallback.values["AO0"] == pytest.approx(safe, rel=1e-9, abs=1e-9)
    outputs.enable()
    board.sent.clear()
    before, last = clock(), min(max(safe, low), high)
    for _ in range(60):
        clock.now += source.uniform(0.001, 0.4)
        width = span.maximum - span.minimum
        command = source.uniform(span.minimum - width, span.maximum + width)
        outputs.write({"AO0": command})
        now, sent = board.sent[-1]
        sent = sent["AO0"]
        assert low - 1e-9 <= sent <= high + 1e-9
        assert abs(sent - last) <= limit.rate * (now - before) + 1e-9
        before, last = now, sent
    with pytest.raises(ChannelError):
        outputs.write({"AO0": math.nan})
    assert outputs.state is OutputState.DISABLED
    assert board.output("AO0") == pytest.approx(safe, rel=1e-9, abs=1e-9)
    outputs.close()


def test_the_whole_range_reaches_the_ends_exactly(clock):
    """端點的捨入誤差不可使裝置拒絕命令。"""
    source = random.Random(1)
    for _ in range(300):
        board = SimulatedDevice(clock=clock)
        raw = [source.uniform(-1, 1), source.uniform(4, 6)]
        found = make(TWO, raw, [source.uniform(-9, 9), source.uniform(10, 1e4)])
        device = CalibratedDevice(board, {"AO0": found, "AI0": found})
        span, (low, high) = channel(device, "AO0"), device.raw_range("AO0")
        with device.connect("AO0", "AI0", fallback=Fallback({"AO0": span.minimum}, 1)):
            for value, expected in ((span.minimum, low), (span.maximum, high)):
                device.write({"AO0": value})
                assert board.output("AO0") == pytest.approx(expected, rel=1e-9, abs=1e-9)
                board.set_input("AI0", expected)
                assert device.read().values["AI0"] == value


def test_a_reading_outside_the_calibration_turns_the_outputs_off(inner, clock):
    inner.set_input("AI1", lambda t: 2.0 if t < 1 else 4.9)
    device = CalibratedDevice(inner, {"AI1": PRESSURE, "AO0": SPEED})
    limit = device.convert_limit("AO0", OutputLimit(2.5, rate=math.inf))
    outputs = Manual(device, {"AO0": limit}, clock=clock)
    outputs.connect("AI1")
    outputs.enable()
    outputs.write({"AO0": 60})
    assert inner.output("AO0") == 1
    clock.now += 1
    with pytest.raises(DeviceDataError):
        outputs.read("AI1")
    assert outputs.state is OutputState.DISABLED and outputs.safe_confirmed
    assert "4.9 V 超出校正" in outputs.reason
    assert inner.output("AO0") == 2.5
    outputs.close()


# --- 和模型連接 ---


CALIBRATED = {
    "AI0": make(TWO, [0, 5], [0, 100], unit="degC"),
    "PWM0": make(TWO, [0, 1], [0, 40], "1", "W"),
}


def _controller():
    """比例控制：60 °C 減去讀值，乘上 2 W/K，限制在 0 到 40 W。"""
    model = Model(load_library())
    add = model.add
    target = add("labcontrol.sources.constant", "目標", {"value": Quantity(60, "degC")})
    error = add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    gain = add("labcontrol.math.gain", "比例", {"gain": Quantity(2, "W/K")})
    span = {"minimum": Quantity(0, "degC"), "maximum": Quantity(100, "degC")}
    timing = {"period": 1 / 64}  # 假時鐘沒有誤差，且不超過改用 sleep 的門檻
    sensor = add("labcontrol.hardware.value_input", "溫度", {"unit": "K", **span, **timing})
    heater = add("labcontrol.hardware.value_output", "功率", {"unit": "W", "maximum": 40, **timing})
    scope = add("labcontrol.output.scope", "示波器", {"inputs": 2})
    for source, port in [
        (target, (error, "u1")),
        (sensor, (error, "u2")),
        (error, (gain, "u")),
        (gain, (heater, "u")),
        (sensor, (scope, "u1")),
        (heater, (scope, "u2")),
    ]:
        model.connect((source, "y"), port)
    return compile_model(model)


def test_a_model_runs_in_calibrated_units():
    """電壓每秒增加 1 V（20 °C），占空比和手算相同：0 到 5 V 是 0 到 100 °C，1 是 40 W。"""
    clock = FakeClock()
    board = Board(clock=clock, sleep=clock.sleep)
    board.set_input("AI0", lambda t: 1.5 + t)
    device = CalibratedDevice(board, CALIBRATED)
    outputs = Manual(device, {"PWM0": OutputLimit(0, rate=math.inf)}, clock=clock)
    realtime = RealTime(outputs, {"IN0": "AI0", "OUT0": "PWM0"}, clock=clock, sleep=clock.sleep)
    simulation = Simulation(_controller(), step=1 / 64)
    execution = Execution(simulation, 2, realtime=realtime)
    outputs.connect(*realtime.inputs(simulation.plan))
    outputs.enable()
    board.sent.clear()
    with execution:
        execution.start()
        assert execution.wait(LONG)
    assert execution.status.state is RunState.FINISHED, execution.status.error
    record = simulation.result["示波器"]
    temperature, power = (s.values for s in record.series)
    volts = 1.5 + record.time
    np.testing.assert_allclose(temperature, 273.15 + 20 * volts, rtol=1e-12)
    expected = np.clip(2 * (60 - 20 * volts), 0, 40)
    np.testing.assert_allclose(power, expected, atol=1e-9)
    assert expected[0] == 40 and expected[-1] == 0 and 0 < expected[64] < 40
    sent = [values["PWM0"] for _, values in board.sent[: len(expected)]]
    np.testing.assert_allclose(sent, expected / 40, atol=1e-12)
    assert board.output("PWM0") == 0
    outputs.close()


def test_a_model_can_be_connected():
    """介面使用的 ``Connection`` 不必修改；通道列出換算後的單位與限制。"""
    board = SimulatedDevice()
    device = CalibratedDevice(board, CALIBRATED)
    found = needs(_controller())
    choices = {"IN0": Choice("AI0"), "OUT0": Choice("PWM0", OutputLimit(8, rate=100))}
    connection = Connection(device, found, choices)
    assert connection.describe_outputs() == (
        "PWM0（模型的「OUT0」）：0 到 40 W，安全值 8 W，每秒最多改變：100 W\n"
        "    換算後送到裝置的占空比：0 到 1，安全值 0.2（2026-12-31 校正，依據：測試用的數值，不是實測）",
    )
    connection.connect()
    assert connection.wait(LONG)
    assert connection.status.error is None and connection.status.link is DeviceState.OPEN
    assert board.output("PWM0") == 0.2
    connection.close()
    assert connection.wait(LONG)
    # 校正的範圍比模組的小時，連線前就說明。
    narrow = CalibratedDevice(board, CALIBRATED | {"AI0": make(TWO, [1, 4], [20, 80], unit="degC")})
    issues = check(found, narrow, choices, 0.5)
    assert len(issues) == 1 and "293.15 到 353.15 K，結果會和模擬不同" in str(issues[0])


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("### 校正與工程單位換算\n")[1].split("\n### ")[0]
    code = re.search(r"```python\n(.*?)```", section, re.S)[1]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == re.search(r"```text\n(.*?)```", section, re.S)[1]
