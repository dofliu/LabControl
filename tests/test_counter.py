"""計數通道與計數輸入：溢位、傳送整數、遺漏讀值後的位移，以及和編碼器換算接起來。

溢位和 C 語言的整數型別（ctypes）比對，傳送的內容直接以 struct 解讀，不使用被測試的程式。
"""

import ctypes
import math
import random
import struct
from datetime import date

import numpy as np
import pytest
from test_hardware import LONG, H, one_block, run
from test_realtime import FakeClock, Manual

from labcontrol.apps.hardware import (
    Choice,
    check,
    needs,
    propose,
    simulated_channels,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import SpecError
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.calibration import CalibratedDevice, Calibration, Method
from labcontrol.io.client import Client
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Reading,
)
from labcontrol.io.protocol import (
    PayloadError,
    pack_channel,
    pack_reading,
    unpack_channel,
    unpack_reading,
)
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

LIBRARY = load_library()
COUNTER, IN, OUT = ChannelKind.COUNTER, Direction.INPUT, Direction.OUTPUT
C_TYPES = {
    ("signed", 8): ctypes.c_int8,
    ("unsigned", 8): ctypes.c_uint8,
    ("signed", 16): ctypes.c_int16,
    ("unsigned", 16): ctypes.c_uint16,
    ("signed", 32): ctypes.c_int32,
    ("unsigned", 32): ctypes.c_uint32,
}


def channel(kind="signed", bits=16, name="CNT0", **options):
    low = -(2 ** (bits - 1)) if kind == "signed" else 0
    return ChannelSpec(name, COUNTER, IN, low, low + 2**bits - 1, **options)


def totals(rng, count=200):
    """各種大小的累計值，包含每種範圍的邊界。"""
    edges = [s * 2**b + d for b in (7, 8, 15, 16, 31, 32, 40) for d in (-1, 0, 1) for s in (-1, 1)]
    return edges + [rng.randint(-(2 ** rng.randint(1, 44)), 2**44) for _ in range(count)]


# --- 通道 ---


@pytest.mark.parametrize(("kind", "bits"), C_TYPES)
def test_wrapping_is_the_same_as_in_c(kind, bits):
    spec = channel(kind, bits)
    for total in totals(random.Random(bits)):
        value = spec.wrap(total)
        assert value == C_TYPES[kind, bits](total).value and type(value) is int
        assert spec.problem(value) is None


@pytest.mark.parametrize(
    ("direction", "low", "high", "unit", "message"),
    [
        (OUT, 0, 255, None, "不能當作輸出"),
        (IN, None, None, None, "範圍不合規定"),
        (IN, 0, 255.5, None, "範圍不合規定"),
        (IN, 1, 255, None, "範圍不合規定"),
        (IN, -255, -1, None, "範圍不合規定"),
        (IN, 0, 0, None, "範圍不合規定"),
        (IN, 0, math.inf, None, "範圍不合規定"),
        (IN, 0, 2**53 + 2, None, "範圍不合規定"),
        (IN, 0, 255, "V", "不能有單位"),
    ],
)
def test_wrong_channels_are_refused(direction, low, high, unit, message):
    with pytest.raises(SpecError, match=message):
        ChannelSpec("C0", COUNTER, direction, low, high, unit)


def test_readings_must_be_integers_within_the_range():
    spec = channel(bits=32)
    assert type(spec.minimum) is type(spec.maximum) is int
    assert type(channel().convert(np.float64(-7.0))) is int
    assert "1.5 不是整數" in spec.problem(1.5)[0]
    assert "布林" not in spec.label and spec.problem(True) is not None
    reason, fix = spec.problem(2**31)  # 不可顯示成 2.14748e+09
    assert "2147483648" in reason and "-2147483648 到 2147483647" in fix

    class Broken(SimulatedDevice):
        def _read(self, channels):
            return Reading({"CNT0": 0.5})

    with Broken(channels=[spec]).connect("CNT0") as device:
        with pytest.raises(DeviceDataError, match="不是整數"):
            device.read()


def test_simulated_counter_wraps_and_refuses_fractions():
    device = SimulatedDevice(channels=[channel(bits=8)])
    with device.connect("CNT0"):
        assert device.read().values == {"CNT0": 0}
        device.set_input("CNT0", 130)
        value = device.read().values["CNT0"]
        assert value == -126 and type(value) is int
        device.set_input("CNT0", lambda t: -129.0)
        assert device.read().values["CNT0"] == 127
        device.set_input("CNT0", lambda t: 0.25)
        with pytest.raises(ChannelError, match="0.25 不是整數"):
            device.read()
    with pytest.raises(ChannelError, match="不是整數"):
        device.set_input("CNT0", 1.5)
    with pytest.raises(ChannelError, match="不能加入雜訊"):
        device.set_noise("CNT0", 1.0)


def test_calibration_does_not_apply_to_counts():
    line = Calibration(Method.TWO_POINT, (0.0, 1.0), (0.0, 2.0), "1", "1", date(2027, 1, 1), "尺")
    with pytest.raises(ChannelError, match="計數輸入，不能套用校正"):
        CalibratedDevice(SimulatedDevice(channels=[channel()]), {"CNT0": line})


# --- 通訊協定 ---


@pytest.mark.parametrize(("kind", "bits"), C_TYPES)
def test_every_count_survives_the_protocol(kind, bits):
    """超過 2^24 的整數、單精度中代表 NaN 的位元，以及負數都不改變。"""
    spec = channel(kind, bits)
    assert unpack_channel(pack_channel(spec)) == spec
    patterns = [2**24 + 1, 2**31 - 1, 0x7FC00000, 0xFFC00001, 0x7F800000, -1]
    for total in totals(random.Random(bits)) + patterns:
        value = spec.wrap(total)
        payload = pack_reading(7, [2.5, value], {1})
        assert struct.unpack("<QfI", payload) == (7, 2.5, value % 2**32)
        assert unpack_reading(payload, 2, {1: spec.minimum}) == (7, (2.5, value))


def test_wider_counters_cannot_use_the_protocol():
    edges = [(-(2**31) - 1, 0), (0, 2**32)]  # 只超出一格
    specs = [ChannelSpec("C", COUNTER, IN, low, high) for low, high in edges]
    for spec in (channel("signed", 33), channel("unsigned", 33), *specs):
        with pytest.raises(PayloadError, match="32 位元"):
            pack_channel(spec)


@pytest.fixture
def board():
    clock = FakeClock()
    channels = [
        channel("signed", 32, "CNT0", pin="D2"),
        ChannelSpec("AI0", ChannelKind.ANALOG, IN, 0.0, 5.0, "V"),
        channel("unsigned", 32, "CNT1"),
        channel("signed", 16, "CNT2"),
        ChannelSpec("DO0", ChannelKind.DIGITAL, OUT),
    ]
    firmware = SimulatedFirmware(channels, clock=clock)
    client = Client(Loopback(firmware, sleep=clock.sleep), clock=clock)
    client.open()
    found = [client.describe(i) for i in range(len(channels))]
    assert found == channels
    client.setup(0.5, {0: 0, 1: 0, 2: 0, 3: 0})
    counters = {i: c.minimum for i, c in enumerate(found) if c.kind is COUNTER}
    return firmware, client, counters


def test_counts_and_voltages_are_read_together(board):
    firmware, client, counters = board
    firmware.inputs = {"CNT0": -(2**31) - 1, "CNT1": -1, "CNT2": 40_000, "AI0": 2.5}
    _, values = client.read([2, 1, 0, 3], counters)
    assert values == (2**32 - 1, 2.5, 2**31 - 1, 40_000 - 2**16)


# --- 讀值遺失 ---


def unwrapped(readings, modulus):
    """另外計算的展開：把每次的差移到正負半個範圍以內再累加。"""
    total = readings[0]
    for before, after in zip(readings, readings[1:], strict=False):
        total += (after - before + modulus // 2) % modulus - modulus // 2
    return total


def test_displacement_is_right_after_lost_readings():
    """計數留在裝置端，因此逾時的讀取不會遺失脈波；正反轉與溢位都包含在內。"""
    rng = random.Random(3)
    spec = channel(bits=16)
    device = SimulatedDevice(channels=[spec], timeout=0.5, sleep=lambda s: None)
    total, seen, lost = 0, [0], 0
    with device.connect("CNT0"):
        speed = 9000
        for _ in range(500):
            speed = max(-10_000, min(10_000, speed + rng.randint(-900, 900)))
            total += speed
            device.set_input("CNT0", total)
            # 連續遺失最多 2 次，因此兩次讀值之間不超過半個範圍（32768）。
            if lost < 2 and rng.random() < 0.4:
                device.inject(FaultKind.TIMEOUT, Operation.READ)
                with pytest.raises(DeviceTimeoutError):
                    device.read()
                lost += 1
                continue
            lost = 0
            seen.append(device.read().values["CNT0"])
            assert unwrapped(seen, 2**16) == total
    assert len(seen) < 400 and min(seen) < -30_000 and max(seen) > 30_000


def test_a_restarted_board_is_not_mistaken_for_motion(board):
    """重新開機後計數歸零；必須指出連線中斷，不可當成轉回原點。"""
    firmware, client, counters = board
    firmware.inputs = {"CNT0": 5000}
    assert client.read([0], counters)[1] == (5000,)
    firmware.reset()
    firmware.inputs = {}
    with pytest.raises(DeviceLostError):
        client.read([0], counters)


# --- 模組 ---


@pytest.mark.parametrize(("kind", "bits"), C_TYPES)
def test_simulated_value_wraps_like_the_device(kind, bits):
    model = one_block(
        "counter_input",
        {"range": kind, "bits": bits},
        ("labcontrol.sources.ramp", {"slope": 41.7 * 2 ** (bits - 8) / H, "initial_value": -900}),
    )
    record = run(model, 64 * H)
    given = [41.7 * 2 ** (bits - 8) * k - 900 for k in range(65)]
    expected = [C_TYPES[kind, bits](math.floor(x + 0.5)).value for x in given]
    assert list(record.values) == expected
    assert len({x < 0 for x in np.diff(expected)}) == 2  # 有溢位


# --- 和編碼器換算接起來 ---

DISC = {"pulses": 100, "bits": 8, "period": 4 * H}  # 每轉 400，8 位元一再溢位


def turning(**counter):
    """角度先正轉再反轉的軸 → 編碼器 → 計數輸入 → 編碼器換算。"""
    model = Model(LIBRARY)
    shaft = model.add(
        "labcontrol.sources.sine", "軸", {"amplitude": 9.0, "frequency": 1.0, "phase": -0.4}
    )
    encoder = model.add("labcontrol.sensors.encoder", "編碼器", DISC)
    options = {"bits": 8, "period": DISC["period"], **counter}
    counter = model.add("labcontrol.hardware.counter_input", "計數", options)
    reading = model.add("labcontrol.sensors.encoder_reading", "換算", DISC)
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 4})
    model.connect((shaft, "y"), (encoder, "angle"))
    model.connect((encoder, "count"), (counter, "u"))
    model.connect((counter, "y"), (reading, "count"))
    for i, source in enumerate(
        [(shaft, "y"), (counter, "y"), (reading, "angle"), (reading, "w")], 1
    ):
        model.connect(source, (scope, f"u{i}"))
    return model


def connected(model, device, clock, stop):
    outputs = Manual(device, {}, clock=clock)
    simulation = Simulation(compile_model(model), H)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    with outputs, Execution(simulation, stop, realtime=realtime) as execution:
        outputs.connect("CNT0")
        execution.start()
        assert execution.wait(LONG)
        assert execution.status.state is RunState.FINISHED, execution.status.error
        timing = execution.status.timing
    return simulation.result["示波器"].series, timing


def true_count(t):
    """軸在時刻 ``t`` 的累計計數，由角度直接計算；第一次取樣時是 0。"""

    def cell(time):
        angle = 9.0 * math.sin(math.tau * time - 0.4)
        return math.floor(angle * 400 / math.tau + 0.5)

    return cell(t) - cell(0.0)


def test_encoder_reading_is_the_same_on_a_device():
    """模擬時由模型的編碼器提供計數，連接裝置時由裝置提供；角度與轉速逐點相同。"""
    model = turning()
    with Simulation(compile_model(model), H) as simulation:
        simulation.run(1)
    expected = simulation.result["示波器"].series
    angle, count, seen, _ = (s.values for s in expected)
    travel = angle - angle[0]
    assert np.abs(seen - travel)[::4].max() <= math.tau / 400 * (1 + 1e-9)
    assert np.ptp(travel) * 400 / math.tau > 1000  # 遠超過 256，正轉與反轉都有溢位
    assert {x > 0 for x in np.diff(count)[np.abs(np.diff(count)) > 128]} == {True, False}

    clock = FakeClock()
    device = SimulatedDevice(
        channels=simulated_channels(needs(compile_model(model))), clock=clock, sleep=clock.sleep
    )
    begin = clock()
    device.set_input("CNT0", lambda t: true_count(clock() - begin))
    actual, timing = connected(model, device, clock, 1)
    assert timing.skipped == 0
    for a, b in zip(actual[1:], expected[1:], strict=True):
        assert np.array_equal(a.values, b.values)


def test_skipped_cycles_do_not_lose_counts():
    """通訊太慢而略過週期時，之後的角度仍是裝置實際轉過的角度。"""
    clock = FakeClock()
    device = SimulatedDevice(channels=[channel(bits=8)], clock=clock, sleep=clock.sleep)
    given = []

    def count(t):
        given.append(7 * round(t / H))  # 每個週期 28 格
        if len(given) in (5, 9):
            clock.now += 9 * H  # 超過兩個週期
        return given[-1]

    device.set_input("CNT0", count)
    (_, _, angle, _), timing = connected(turning(), device, clock, 64 * H)
    assert timing.skipped > 0 and max(np.diff(given)) > 28 and given[-1] > 256
    np.testing.assert_allclose(angle.values[::4], np.array(given) * math.tau / 400)


# --- 連接前的檢查 ---


def found_in(model):
    return needs(compile_model(model))


@pytest.mark.parametrize(
    ("other", "message"),
    [
        (channel("signed", 32), "範圍是 -128 到 127，但裝置的通道「CNT0」是 -2147483648 到"),
        (channel("unsigned", 8), "裝置的通道「CNT0」是 0 到 255"),
        (ChannelSpec("CNT0", ChannelKind.ANALOG, IN, -128, 127, "1"), "需要計數輸入"),
    ],
)
def test_a_different_counter_is_refused(other, message):
    """範圍較大也不行：溢位的位置不同，換算後的位移就不正確。"""
    model = turning()
    (need,) = found_in(model)
    device = SimulatedDevice(channels=[other])
    assert propose([need], device.channels) == {}
    (issue,) = check([need], device, {"CNT0": Choice("CNT0")}, 0.5)
    assert message in issue.reason
    with pytest.raises(SimulationError) as caught:
        RealTime(Manual(device, {})).link(Simulation(compile_model(model), H))
    assert message in str(caught.value) and caught.value.block == "計數"


def test_analog_block_cannot_read_a_counter():
    model = one_block("value_input", {"channel": "CNT0", "minimum": 0, "maximum": 100})
    device = SimulatedDevice(channels=[channel()])
    (issue,) = check(found_in(model), device, {"CNT0": Choice("CNT0")}, 0.5)
    assert "需要類比輸入，但裝置的通道「CNT0」是計數輸入" in issue.reason


def test_simulated_channels_follow_the_model():
    model = turning(range="unsigned")
    (need,) = found_in(model)
    made = simulated_channels([need])[-1]
    assert made == channel("unsigned", 8)
    assert propose([need], [made]) == {"CNT0": Choice("CNT0")}
    # 兩個模組以不同的位元數讀取同一個計數器：其中一個必定錯誤。
    model.add("labcontrol.hardware.counter_input", "另一個", {"range": "unsigned", "bits": 9})
    (need,) = found_in(model)
    channels = simulated_channels([need])
    assert channels[-1] == made
    (issue,) = check([need], SimulatedDevice(channels=channels), {"CNT0": Choice("CNT0")}, 0.5)
    assert "範圍是 0 到 511，但裝置的通道「CNT0」是 0 到 255" in issue.reason


# --- 使用兩支腳位的通道 ---

WIRED = (
    channel(pin="D2+D3"),
    ChannelSpec("DI2", ChannelKind.DIGITAL, IN, pin="D2"),
    ChannelSpec("DI3", ChannelKind.DIGITAL, IN, pin="D3"),
    ChannelSpec("DI4", ChannelKind.DIGITAL, IN, pin="D4"),
)


@pytest.mark.parametrize("names", [("CNT0", "DI2"), ("CNT0", "DI3"), ("DI3", "CNT0")])
def test_both_pins_are_reserved(names):
    assert WIRED[0].pins == ("D2", "D3") and WIRED[3].pins == ("D4",)
    with pytest.raises(ChannelError, match=f"同一支腳位「D{max(names)[-1]}」"):
        SimulatedDevice(channels=WIRED).connect(*names)
    SimulatedDevice(channels=WIRED).connect("CNT0", "DI4").close()


def test_both_pins_are_checked_before_connecting():
    model = Model(LIBRARY)
    model.add("labcontrol.hardware.counter_input", "計數")
    model.add("labcontrol.hardware.digital_input", "開關", {"channel": "DI3"})
    found = needs(compile_model(model))
    assert set(propose(found, WIRED)) == {"CNT0"}  # 第二個通道的腳位已經使用
    assert set(propose(found[::-1], WIRED)) == {"DI3"}
    device = SimulatedDevice(channels=WIRED)
    issues = check(found, device, {"CNT0": Choice("CNT0"), "DI3": Choice("DI3")}, 0.5)
    assert ["同一支腳位「D3」" in issue.reason for issue in issues] == [True]
    assert not check(found, device, {"CNT0": Choice("CNT0"), "DI3": Choice("DI4")}, 0.5)
