"""連續擷取：裝置以自己的時脈取樣，電腦分批取回。"""

import math
import re
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.spectrum import find_tones
from labcontrol.analysis.workspace import Workspace
from labcontrol.apps.acquired import acquired_variables
from labcontrol.core.errors import SpecError
from labcontrol.core.units import Temperature
from labcontrol.io import acquisition
from labcontrol.io.acquisition import Acquisition
from labcontrol.io.calibration import CalibratedDevice, Method, calibrate
from labcontrol.io.device import (
    AcquisitionSpec,
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
    Reading,
    SampleBatch,
    SampleLossError,
)
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

ANALOG, DIGITAL, COUNTER = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.COUNTER
IN = Direction.INPUT
AI0 = ChannelSpec("AI0", ANALOG, IN, 0.0, 5.0, "V")
CHANNELS = (
    AI0,
    ChannelSpec("AI1", ANALOG, IN, -10.0, 10.0, "V"),
    ChannelSpec("DI0", DIGITAL, IN),
    ChannelSpec("CNT0", COUNTER, IN, -4, 3),
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


def simulated(clock, *names, channels=CHANNELS, **options):
    device = SimulatedDevice(
        channels=channels, timeout=0.5, seed=1, clock=clock, sleep=clock.sleep, **options
    )
    return device.connect(*names)


def acquire(device, clock, rate, count, *names):
    return Acquisition(device, rate, count, *names, clock=clock, sleep=clock.sleep)


class Scripted(Device):
    """依序傳回指定內容的驅動，用來檢查不正確的資料。"""

    acquisition = AcquisitionSpec(1.0, 1000.0)

    def __init__(self, *batches, channels=(AI0,), actual=None):
        super().__init__("替身", channels, timeout=0.5)
        self.batches, self.actual, self.stops = list(batches), actual, 0

    def _open(self, channels, fallback): ...
    def _read(self, channels):
        return Reading({c.name: 1.0 for c in channels})

    def _write(self, values): ...
    def _close(self): ...
    def _start_acquisition(self, channels, rate):
        return rate if self.actual is None else self.actual

    def _fetch(self, channels):
        found = self.batches.pop(0)
        if isinstance(found, BaseException):
            raise found
        return found

    def _stop_acquisition(self):
        self.stops += 1


# 時刻與內容


def test_sample_times_come_from_the_rate_and_not_from_the_computer(clock):
    """取回的時刻不固定，結果仍和各取樣點時刻的函數值相同。"""
    device = simulated(clock, "AI0", "AI1", "DI0", "CNT0")
    clock.now += 0.37  # 連線後過一段時間才開始
    device.set_input("AI0", lambda t: 2.5 + 2 * math.sin(40 * t))
    device.set_input("AI1", 20.0)
    device.set_input("DI0", lambda t: t % 0.1 < 0.05)
    device.set_input("CNT0", lambda t: math.floor(t * 100))
    task = acquire(device, clock, 1000, 2000)
    task.start()
    delays = np.random.default_rng(3).uniform(0.0, 0.2, 500)
    for delay in delays:
        clock.now += delay
        task.poll()
        if not task.running:
            break
    samples = task.samples
    k = np.arange(2000)
    at = 0.37 + k / 1000
    assert samples.complete and samples.notes == ()
    np.testing.assert_array_equal(samples.time, k / 1000)
    np.testing.assert_allclose(samples.values["AI0"], 2.5 + 2 * np.sin(40 * at), atol=1e-12)
    np.testing.assert_array_equal(samples.values["AI1"], np.full(2000, 10.0))  # 停在上限
    safe = np.abs((at * 100) - np.round(at * 100)) > 1e-6  # 避開剛好在邊界的捨入
    np.testing.assert_array_equal(samples.values["DI0"][safe], (at % 0.1 < 0.05)[safe])
    expected = (np.floor(at * 100).astype(int) + 4) % 8 - 4
    np.testing.assert_array_equal(samples.values["CNT0"][safe], expected[safe])
    assert samples.values["DI0"].dtype == np.bool_ and samples.values["CNT0"].dtype == np.int64


@pytest.mark.parametrize("rate", [1000, 3000, 44_100, 0.5])
def test_known_frequency_is_found_by_the_spectrum_tool(clock, rate):
    """使用裝置實際的取樣率，頻率才正確；3000 Hz 不能由時脈整除，實際是 3000.3 Hz。"""
    device = simulated(clock, "AI0")
    frequency = 0.1234 * rate
    device.set_input("AI0", lambda t: 2.5 + 1.5 * math.cos(2 * math.pi * frequency * t))
    samples = acquire(device, clock, rate, 4000).run()
    (variable,) = acquired_variables(samples)
    tone = find_tones(variable, 1)
    assert tone.frequency.values[0] == pytest.approx(frequency, rel=1e-9)
    assert tone.amplitude.values[0] == pytest.approx(1.5, rel=1e-6)
    assert samples.rate == 10_000_000 / round(10_000_000 / rate)
    if rate == 3000:
        assert "3000.3" in samples.notes[0]


def test_noise_has_the_requested_size(clock):
    device = simulated(clock, "AI1")
    device.set_noise("AI1", 0.2)
    found = acquire(device, clock, 10_000, 50_000).run().values["AI1"]
    assert np.std(found) == pytest.approx(0.2, rel=0.02)
    assert abs(np.mean(found)) < 0.005


def test_earlier_samples_do_not_change_and_are_read_only(clock):
    device = simulated(clock, "AI0")
    device.set_input("AI0", lambda t: t)
    task = acquire(device, clock, 100, 300)
    task.start()
    clock.now += 1.0
    assert task.poll() == 101  # 時刻 0 到 1 秒，包含兩端
    early = task.samples
    clock.now += 1.0
    assert task.poll() == 100
    assert len(early) == 101 and len(task.samples) == 201
    with pytest.raises(ValueError, match="read-only"):
        early.values["AI0"][0] = 9


def test_real_clock_and_stop_from_another_thread():
    device = SimulatedDevice().connect("AI0")
    device.set_input("AI0", 1.0)
    task = Acquisition(device, 1000, 100_000)
    timer = threading.Timer(0.3, task.stop)
    timer.start()
    started = time.monotonic()
    samples = task.run()
    timer.join()
    assert time.monotonic() - started < 5
    assert not samples.complete and samples.problem is None and len(samples) > 50
    assert "提早停止" in samples.notes[0]
    assert device.read().values["AI0"] == 1.0  # 停止後可以逐點讀取


# 遺失、中斷與不正確的資料


def test_buffer_overflow_keeps_the_data_before_the_gap(clock):
    device = simulated(clock, "AI0", buffer=100)
    device.set_input("AI0", lambda t: t)
    task = acquire(device, clock, 1000, 1000)
    task.start()
    clock.now += 0.099
    assert task.poll() == 100
    clock.now += 0.1
    assert task.poll() == 100  # 剛好裝滿
    clock.now += 0.101  # 多一筆
    with pytest.raises(SampleLossError, match="第 201 筆到第 201 筆的取樣遺失"):
        task.poll()
    samples = task.samples
    np.testing.assert_allclose(samples.values["AI0"], np.arange(200) / 1000, atol=1e-12)
    assert isinstance(samples.problem, SampleLossError) and "遺失" in samples.notes[0]
    assert not task.running and task.poll() == 0
    assert device.state is DeviceState.OPEN
    assert acquire(device, clock, 1000, 10).run().complete  # 可以重新開始


def test_samples_lost_in_transit_are_reported(clock):
    device = simulated(clock, "AI0")
    task = acquire(device, clock, 1000, 1000)
    task.start()
    clock.now += 0.1
    task.poll()
    device.lose_samples(3)
    clock.now += 0.1
    with pytest.raises(SampleLossError, match="第 102 筆到第 104 筆"):
        task.poll()
    assert len(task.samples) == 101


def test_arranged_loss_does_not_carry_over(clock):
    device = simulated(clock, "AI0")
    task = acquire(device, clock, 1000, 100)
    task.start()
    device.lose_samples(500)
    with pytest.raises(SampleLossError):
        task.poll()
        clock.now += 0.1
        task.poll()
    assert acquire(device, clock, 1000, 100).run().complete


def test_loss_after_the_last_needed_sample_does_not_matter(clock):
    device = simulated(clock, "AI0", buffer=50)
    task = acquire(device, clock, 1000, 50)
    task.start()
    clock.now += 0.049
    task.poll()
    assert task.samples.complete and not task.running


def test_disconnection_keeps_the_data(clock):
    device = simulated(clock, "AI0")
    device.inject(FaultKind.DISCONNECT, Operation.FETCH, skip=3)
    task = acquire(device, clock, 1000, 1000)
    with pytest.raises(DeviceLostError, match="取回資料時連線中斷"):
        task.run()
    samples = task.samples
    assert len(samples) == 101  # 前三次在 0、0.05 與 0.1 秒
    assert isinstance(samples.problem, DeviceLostError) and not samples.complete
    assert device.state is DeviceState.LOST
    device.close()
    device.plug()
    device.connect("AI0")
    assert acquire(device, clock, 1000, 10).run().complete


@pytest.mark.parametrize("operation", [Operation.START, Operation.FETCH])
def test_timeout_keeps_the_connection(clock, operation):
    device = simulated(clock, "AI0")
    device.inject(FaultKind.TIMEOUT, operation)
    with pytest.raises(DeviceTimeoutError, match=r"0\.5 秒內沒有回應"):
        acquire(device, clock, 1000, 10).run()
    assert device.state is DeviceState.OPEN
    assert acquire(device, clock, 1000, 10).run().complete


def test_device_that_stops_sampling_is_reported(clock):
    """裝置有回應但沒有新的資料，例如外部時脈停止；慢速取樣時要等待較久。"""
    empty = SampleBatch(2, {"AI0": np.array([])})
    device = Scripted(SampleBatch(0, {"AI0": np.ones(2)}), *[empty] * 200).connect("AI0")
    started = clock.now
    task = acquire(device, clock, 1, 10)
    with pytest.raises(DeviceTimeoutError, match=r"1\.5 秒沒有新的資料"):
        task.run()
    assert clock.now - started == pytest.approx(1.5, abs=0.11)
    assert len(task.samples) == 2 and device.stops == 1


@pytest.mark.parametrize("bad", [5.1, -0.1, math.nan, math.inf])
def test_bad_value_keeps_what_came_before(clock, bad):
    device = Scripted(
        SampleBatch(0, {"AI0": [1.0, 2.0]}), SampleBatch(2, {"AI0": [3.0, bad, 4.0, bad]})
    ).connect("AI0")
    task = acquire(device, clock, 10, 100)
    with pytest.raises(DeviceDataError, match="通道「AI0」：第 4 筆的值"):
        task.run()
    assert task.samples.values["AI0"].tolist() == [1.0, 2.0, 3.0]


def test_data_after_a_bad_value_is_never_joined():
    device = Scripted(SampleBatch(0, {"AI0": [1.0, 9.0, 1.0]}), SampleBatch(3, {"AI0": [1.0]}))
    device.connect("AI0").start_acquisition(10)
    assert len(device.fetch()) == 1
    later = device.fetch()
    assert len(later) == 0 and "第 2 筆到第 3 筆" in later.problem.reason


def test_bad_value_after_the_last_needed_sample_does_not_matter(clock):
    device = Scripted(SampleBatch(0, {"AI0": [1.0, 2.0, 9.0]})).connect("AI0")
    samples = acquire(device, clock, 10, 2).run()
    assert samples.complete and samples.problem is None


def test_error_in_progress_stops_the_device(clock):
    device = simulated(clock, "AI0")
    with pytest.raises(ZeroDivisionError):
        acquire(device, clock, 10, 100).run(lambda count: 1 / 0)
    assert device.read().values == {"AI0": 0.0}  # 已經停止擷取


def test_the_earliest_bad_value_of_all_channels_decides(clock):
    batch = SampleBatch(0, {"AI0": [1, 1, 1, 9], "CNT0": [0, 1, 1.5, 9]})
    device = Scripted(batch, channels=(AI0, CHANNELS[3])).connect("AI0", "CNT0")
    device.acquisition = AcquisitionSpec(1, 1000, kinds={ANALOG, COUNTER})
    device.start_acquisition(10)
    found = device.fetch()
    assert found.problem.channel == "CNT0" and "第 3 筆" in found.problem.reason
    assert found.values["AI0"].tolist() == [1, 1]


@pytest.mark.parametrize(
    ("batch", "words"),
    [
        (SampleBatch(0, {}), "沒有傳回資料"),
        (SampleBatch(0, {"AI0": ["a"]}), "型別"),
        (SampleBatch(0, {"AI0": [True]}), "型別"),
        (SampleBatch(0, {"AI0": [[1.0]]}), "型別"),
        (SampleBatch(-1, {"AI0": [1.0]}), "編號"),
        (SampleBatch(0.5, {"AI0": [1.0]}), "編號"),
    ],
)
def test_driver_mistakes_are_refused(clock, batch, words):
    task = acquire(Scripted(batch).connect("AI0"), clock, 10, 10)
    with pytest.raises(DeviceDataError, match=words):
        task.run()
    assert len(task.samples) == 0


def test_repeated_numbers_and_unequal_lengths_are_refused():
    device = Scripted(SampleBatch(0, {"AI0": [1.0, 2.0]}), SampleBatch(1, {"AI0": [2.0]}))
    device.connect("AI0").start_acquisition(10)
    device.fetch()
    with pytest.raises(DeviceDataError, match="編號"):
        device.fetch()
    both = (AI0, CHANNELS[1])
    device = Scripted(SampleBatch(0, {"AI0": [1.0], "AI1": [1.0, 2.0]}), channels=both)
    device.connect("AI0", "AI1").start_acquisition(10)
    with pytest.raises(DeviceDataError, match="筆數不同"):
        device.fetch()


def test_driver_memory_is_copied():
    memory = np.ones(3)
    device = Scripted(SampleBatch(0, {"AI0": memory})).connect("AI0")
    device.start_acquisition(10)
    found = device.fetch()
    memory[:] = 4
    assert found.values["AI0"].tolist() == [1, 1, 1]


def test_driver_bug_is_raised_and_recorded(clock):
    device = Scripted(SampleBatch(0, {"AI0": [1.0]}), KeyError("x")).connect("AI0")
    task = acquire(device, clock, 10, 10)
    with pytest.raises(KeyError):
        task.run()
    assert "KeyError" in task.samples.problem.reason and len(task.samples) == 1
    assert device.state is DeviceState.LOST


@pytest.mark.parametrize("actual", [0.0, math.nan, "快"])
def test_bad_actual_rate_stops_the_device(actual):
    device = Scripted(actual=actual).connect("AI0")
    with pytest.raises(DeviceDataError, match="取樣率"):
        device.start_acquisition(10)
    assert device.stops == 1 and device.read().values["AI0"] == 1.0


# 使用的條件


@pytest.mark.parametrize("rate", [0, -1, 0.009, 100_001, math.nan, math.inf, "1", True])
def test_rates_the_device_cannot_use_are_refused(clock, rate):
    with pytest.raises(DeviceError, match="取樣率"):
        acquire(simulated(clock, "AI0"), clock, rate, 10).start()


def test_channels_share_the_total_rate(clock):
    device = simulated(clock, *(c.name for c in CHANNELS))
    with pytest.raises(DeviceError, match=r"4 個通道(.|\n)*0\.01 到 50000 Hz"):
        device.start_acquisition(50_001)
    device.start_acquisition(50_000)


@pytest.mark.parametrize("count", [0, -1, 1.5, True, math.inf])
def test_bad_counts_are_refused(clock, count):
    with pytest.raises(DeviceError, match="筆數"):
        acquire(simulated(clock, "AI0"), clock, 100, count)


def test_too_much_data_is_refused_before_starting(clock, monkeypatch):
    monkeypatch.setattr(acquisition, "MAX_VALUES", 100)
    device = simulated(clock, "AI0", "AI1")
    with pytest.raises(ChannelError, match="上限"):
        acquire(device, clock, 100, 51).start()
    assert acquire(device, clock, 100, 50).run().complete


def test_wrong_channels_are_refused(clock):
    device = SimulatedDevice(clock=clock, sleep=clock.sleep).connect("AI0", "DO0")
    for name, words in (("AI1", "沒有選用"), ("DO0", "不能讀取"), ("XX", "沒有通道")):
        with pytest.raises(ChannelError, match=words):
            device.start_acquisition(100, name)
    only_output = SimulatedDevice().connect("DO0")
    with pytest.raises(ChannelError, match="沒有選用輸入"):
        only_output.start_acquisition(100)
    digital = Scripted(channels=(CHANNELS[2],)).connect("DI0")
    with pytest.raises(ChannelError, match=r"不能連續擷取(.|\n)*類比"):
        digital.start_acquisition(100)


def test_device_without_its_own_clock_is_refused(clock):
    device = Scripted().connect("AI0")
    device.acquisition = None
    with pytest.raises(DeviceError, match="不能以自己的時脈"):
        acquire(device, clock, 10, 10).start()


def test_order_of_calls(clock):
    device = simulated(clock, "AI0", "AI1")
    task = acquire(device, clock, 100, 10, "AI0")
    for action in (task.poll, lambda: task.samples, device.fetch):
        with pytest.raises(DeviceStateError, match=r"開始|沒有在"):
            action()
    task.stop()  # 沒有作用
    device.stop_acquisition()
    task.start()
    assert [c.name for c in task.samples.channels] == ["AI0"]
    for action in (task.start, lambda: device.start_acquisition(100), device.read):
        with pytest.raises(DeviceStateError):
            action()
    device.close()
    with pytest.raises(DeviceStateError):
        device.start_acquisition(100)
    device.connect("AI0")
    assert device.read().values == {"AI0": 0.0}  # 重新連線後不再是擷取中


def test_outputs_still_work_while_acquiring(clock):
    """擷取不可妨礙送出安全值。"""
    device = SimulatedDevice(clock=clock, sleep=clock.sleep).connect("AI0", "AO0")
    device.start_acquisition(1000)
    device.write({"AO0": 1.5})
    assert device.output("AO0") == 1.5


@pytest.mark.parametrize("args", [(0, 1), (2, 1), (1, math.inf), (1, 2, 0.5), ("1", 2)])
def test_bad_specs_are_refused(args):
    with pytest.raises(SpecError):
        AcquisitionSpec(*args)


@pytest.mark.parametrize(("name", "value"), [("buffer", 0), ("buffer", 1.5)])
def test_bad_simulated_settings_are_refused(name, value):
    with pytest.raises(DeviceError):
        SimulatedDevice(**{name: value})
    with pytest.raises(DeviceError):
        SimulatedDevice().lose_samples(0)


# 校正


def calibration(method, raw, reference):
    return calibrate(
        method, raw, reference, raw_unit="V", unit="Pa", day=date(2027, 1, 2), basis="計算產生"
    )


@pytest.mark.parametrize(
    "scale",
    [
        calibration(Method.TWO_POINT, [1, 5], [0, 100]),
        calibration(Method.LINEAR, [0, 2, 5], [300, 201, 50]),
        calibration(Method.TABLE, [0, 1, 2, 5], [0, 7, 3, 11]),
    ],
)
def test_calibration_matches_single_readings(clock, scale):
    low, high = scale.raw_range
    device = CalibratedDevice(
        SimulatedDevice(channels=CHANNELS, clock=clock, sleep=clock.sleep), {"AI0": scale}
    )
    device._device.set_input("AI0", lambda t: min(low + (high - low) * t, high))
    device._device.set_input("AI1", 3.0)
    device.connect("AI0", "AI1")
    samples = acquire(device, clock, 1000, 1001).run()
    raw = [min(low + (high - low) * (k / 1000), high) for k in range(1001)]
    np.testing.assert_array_equal(samples.values["AI0"], [scale.to_value(x) for x in raw])
    assert set(samples.values["AI1"]) == {3.0}
    assert samples.channels[0].unit == "Pa"


def test_reading_outside_the_calibration_keeps_what_came_before(clock):
    inner = SimulatedDevice(channels=CHANNELS, clock=clock, sleep=clock.sleep)
    device = CalibratedDevice(inner, {"AI0": calibration(Method.TWO_POINT, [0, 2], [0, 100])})
    inner.set_input("AI0", lambda t: 2.5 * (t > 0.0295))
    device.connect("AI0", "AI1")
    task = acquire(device, clock, 1000, 1000)
    with pytest.raises(DeviceDataError, match="第 31 筆的讀值 2.5 V 超出校正"):
        task.run()
    assert len(task.samples) == 30
    assert inner.read().values["AI0"] == 2.5  # 裡面的裝置也已停止擷取
    inner.lose_samples(1)
    device.start_acquisition(1000)
    inner.lose_samples(1)
    assert isinstance(device.fetch().problem, SampleLossError)


# 工作區


def test_variables_keep_units_and_describe_the_source(clock):
    channels = (ChannelSpec("T", ANALOG, IN, 200.0, 400.0, "K"), *CHANNELS[2:])
    device = simulated(clock, "T", "DI0", "CNT0", channels=channels)
    device.set_input("T", 300.0)
    task = acquire(device, clock, 3000, 100)
    task.start()
    clock.now += 0.01
    task.poll()
    task.stop()
    variables = acquired_variables(task.samples)
    workspace = Workspace(variables)
    found = workspace["模擬裝置_T"]
    assert found.unit == "K" and found.temperature is Temperature.ABSOLUTE
    assert len(found.time) == 31 and found.time[1] == pytest.approx(1 / 3000, rel=1e-3)
    for words in ("模擬裝置", "3000.3", "只有 31 筆", "提早停止"):
        assert words in found.note
    assert workspace["模擬裝置_DI0"].values.dtype == np.bool_
    assert workspace["模擬裝置_CNT0"].unit == "1"


def test_unverified_hardware_is_marked(clock):
    device = Scripted(SampleBatch(0, {"AI0": [1.0, 2.0]})).connect("AI0")
    (variable,) = acquired_variables(acquire(device, clock, 10, 2).run())
    assert "尚未實機驗證" in variable.note


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("### 連續擷取\n")[1].split("\n### ")[0]
    code = re.search(r"```python\n(.*?)```", section, re.S)[1]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == re.search(r"```text\n(.*?)```", section, re.S)[1]
