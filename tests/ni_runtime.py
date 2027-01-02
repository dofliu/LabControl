"""NI 原廠驅動的替身：真正的 nidaqmx 套件在它上面執行，只取代呼叫原廠程式庫的最底層。

依 nidaqmx 1.7.0 的介面與 NI 的公開說明撰寫，沒有和原廠驅動比對過。沒有實作的功能會丟出
``AttributeError`` 或 ``KeyError``，因此驅動使用了新的功能時測試會失敗，而不是得到假的結果。
"""

import math
import threading
from dataclasses import dataclass, field

import numpy as np
from nidaqmx.constants import (
    AcquisitionType,
    ChannelType,
    TaskMode,
    TerminalConfiguration,
    UsageTypeAI,
    UsageTypeAO,
    WatchdogAOExpirState,
)
from nidaqmx.error_codes import DAQmxErrors as E
from nidaqmx.errors import DaqError, DaqReadError
from nidaqmx.types import DriverVersion
from nidaqmx.utils import unflatten_channel_string

RSE, NRSE, DIFF, PSEUDO = 1, 2, 4, 8  # 原廠驅動以位元列出支援的接線方式
BITS = {
    TerminalConfiguration.RSE.value: RSE,
    TerminalConfiguration.NRSE.value: NRSE,
    TerminalConfiguration.DIFF.value: DIFF,
    TerminalConfiguration.PSEUDO_DIFF.value: PSEUDO,
}
VOLTAGE = UsageTypeAI.VOLTAGE.value
BIPOLAR = (-0.2, 0.2, -1.0, 1.0, -5.0, 5.0, -10.0, 10.0)
TIMEBASE = 100_000_000


def multiplexed(count):
    """通道輪流使用一個轉換器的裝置：前一半可以差動，全部可以單端。"""
    return {f"ai{n}": (RSE | NRSE | (DIFF if n < count // 2 else 0)) for n in range(count)}


@dataclass
class Hardware:
    product: str = "PCIe-6321"
    analog: dict = field(default_factory=lambda: multiplexed(16))
    lines: tuple = tuple(f"port0/line{n}" for n in range(8))
    ranges: tuple = BIPOLAR
    rates: tuple | None = (0.1, 250_000.0, 250_000.0)  # 最低、單一通道、多個通道；None 是沒有時脈
    simultaneous: bool = False
    on_demand: bool = True
    simulated: bool = False
    measures: dict = field(default_factory=dict)  # 不是電壓的通道
    signals: dict = field(default_factory=dict)  # 腳位 → 時間的函數
    present: bool = True
    fault: E | None = None  # 下一次讀取時回報的錯誤
    analog_out: tuple = ()
    lines_out: tuple = ()
    out_ranges: tuple = (-10.0, 10.0)
    guards: str = ""  # 看門狗能保護的輸出：A 是類比，D 是數位
    chassis: str = ""  # 看門狗在機箱時，機箱的名稱
    write_fault: E | None = None  # 每次輸出時回報的錯誤
    silent: bool = True  # 看門狗動作後忽略命令而不回報錯誤；NI 的說明是「忽略」
    expired: bool = False  # 已經鎖定，須重設裝置
    levels: dict = field(default_factory=dict)  # 腳位 → 實際的輸出


@dataclass
class FakeTask:
    name: str
    channels: list = field(default_factory=list)  # (裝置名稱, 腳位, 種類, 接線方式, 下限, 上限)
    rate: float | None = None
    buffer: int = 0
    begin: float | None = None
    position: int = 0
    failed: E | None = None
    reserved: bool = False
    keeper: str = ""  # 看門狗所在的裝置；其他工作是空的
    seconds: float = 0.0
    states: dict = field(default_factory=dict)  # (裝置名稱, 腳位) → 安全值


class Runtime:
    """一台電腦上的原廠驅動。``clock`` 是秒數，測試自行前進。"""

    driver_version = DriverVersion(26, 5, 0)

    def __init__(self, **devices):
        self.devices = devices
        self.tasks = {}
        self.made = []  # 建立過的工作，供測試查看設定
        self.now = 0.0
        self.events = []  # 影響輸出與看門狗的呼叫，依順序
        self.lock = threading.RLock()

    def interpreter(self):
        return self

    def __getattr__(self, name):
        raise AttributeError(f"原廠驅動的替身沒有 {name}")

    def fail(self, code, text="說明"):
        raise DaqError(f"{text}\n\nDevice: 測試", code)

    # 系統與裝置

    def get_system_info_attribute_uint32(self, attribute):
        return {0x1272: 26, 0x1923: 5, 0x2F22: 0}[attribute]

    def get_system_info_attribute_string(self, attribute):
        assert attribute == 0x193B
        return ", ".join(self.devices)

    def _device(self, name):
        for known, hardware in self.devices.items():
            if known.casefold() == name.casefold():
                return hardware
        return self.fail(E.INVALID_DEVICE_ID)

    def get_device_attribute_string(self, name, attribute):
        hardware = self._device(name)
        return {
            0x631: hardware.product,
            0x231E: ", ".join(f"{name}/{pin}" for pin in [*hardware.analog, *hardware.measures]),
            0x2320: ", ".join(f"{name}/{line}" for line in hardware.lines),
            0x231F: ", ".join(f"{name}/{pin}" for pin in hardware.analog_out),
            0x2322: ", ".join(f"{name}/{line}" for line in hardware.lines_out),
            0x29B7: hardware.chassis or None,
        }[attribute] or self._empty(attribute)

    def _empty(self, attribute):
        return self.fail(E.ATTR_NOT_SUPPORTED) if attribute == 0x29B7 else ""

    def get_device_attribute_bool(self, name, attribute):
        hardware = self._device(name)
        return {0x22CA: hardware.simulated, 0x298F: hardware.simultaneous}[attribute]

    def get_device_attribute_double(self, name, attribute):
        rates = self._device(name).rates or self.fail(E.ATTR_NOT_SUPPORTED)
        return rates[{0x298E: 0, 0x298C: 1, 0x298D: 2}[attribute]]

    def get_device_attribute_double_array(self, name, attribute):
        hardware = self._device(name)
        if attribute == 0x299B:
            return list(hardware.out_ranges if hardware.analog_out else ())
        assert attribute == 0x2990
        return list(hardware.ranges)

    def get_device_attribute_int32_array(self, name, attribute):
        assert attribute == 0x2FDC
        if self._device(name).rates is None:
            self.fail(E.ATTR_NOT_SUPPORTED)
        return [AcquisitionType.FINITE.value, AcquisitionType.CONTINUOUS.value]

    def get_physical_chan_attribute_int32_array(self, name, attribute):
        if attribute == 0x2FD9:
            return [UsageTypeAO.VOLTAGE.value]
        assert attribute == 0x2FD7
        device, pin = name.split("/", 1)
        return [self._device(device).measures.get(pin, VOLTAGE)]

    def get_physical_chan_attribute_int32(self, name, attribute):
        assert attribute == 0x2342
        device, pin = name.split("/", 1)
        return self._device(device).analog.get(pin, DIFF)

    # 工作

    def create_task(self, name):
        with self.lock:
            handle = len(self.made) + 1
            self.tasks[handle] = FakeTask(name or f"_unnamedTask<{handle}>")
            self.made.append(self.tasks[handle])
            return handle, True

    def clear_task(self, handle):
        with self.lock:
            self._watch()
            task = self.tasks.pop(handle)
            failed = task.failed
            if task.keeper and task.begin is not None:
                self.events.append("停止看門狗")
        if failed is not None:
            self.fail(failed)

    def get_task_attribute_string(self, handle, attribute):
        task = self.tasks[handle]
        names = ", ".join(f"{c[0]}/{c[1]}" for c in task.channels)
        return {0x1276: task.name, 0x1273: names}[attribute]

    def internal_get_last_created_chan(self):
        raise NotImplementedError

    def _add(self, handle, place, kind, config=None, low=None, high=None):
        device, pin = place.split("/", 1)
        hardware = self._device(device)
        if pin not in {
            ChannelType.ANALOG_INPUT: hardware.analog,
            ChannelType.DIGITAL_INPUT: hardware.lines,
            ChannelType.ANALOG_OUTPUT: hardware.analog_out,
            ChannelType.DIGITAL_OUTPUT: hardware.lines_out,
        }[kind]:
            self.fail(E.PHYSICAL_CHAN_DOES_NOT_EXIST)
        if config is not None:
            pairs = zip(hardware.ranges[::2], hardware.ranges[1::2], strict=True)
            if not hardware.analog[pin] & BITS[config] or not any(
                a <= low and high <= b for a, b in pairs
            ):
                self.fail(E.INVALID_ATTRIBUTE_VALUE)
        self.tasks[handle].channels.append((device, pin, kind, config, low, high))

    def create_ai_voltage_chan(self, handle, place, name, config, low, high, units, scale):
        self._add(handle, place, ChannelType.ANALOG_INPUT, config, low, high)

    def create_di_chan(self, handle, lines, name, grouping):
        self._add(handle, lines, ChannelType.DIGITAL_INPUT)

    def create_ao_voltage_chan(self, handle, place, name, low, high, units, scale):
        self._add(handle, place, ChannelType.ANALOG_OUTPUT, None, low, high)

    def create_do_chan(self, handle, lines, name, grouping):
        self._add(handle, lines, ChannelType.DIGITAL_OUTPUT)

    def get_chan_attribute_int32(self, handle, names, attribute):
        assert attribute == 0x187F
        return self.tasks[handle].channels[0][2].value

    def _hardware(self, task):
        return self._device(task.channels[0][0])

    def _reserve(self, task):
        hardware = self._hardware(task)
        if not hardware.present:
            self.fail(E.DEV_ABSENT_OR_UNAVAILABLE)
        if task.channels[0][2] in (ChannelType.ANALOG_OUTPUT, ChannelType.DIGITAL_OUTPUT):
            task.reserved = True
            return
        analog = task.channels[0][2] is ChannelType.ANALOG_INPUT
        if analog and task.rate is None and not hardware.on_demand:
            self.fail(E.INVALID_ATTRIBUTE_VALUE, "On demand timing is not supported")
        for other in self.tasks.values():
            if other is not task and other.reserved and analog:
                if (task.channels[0][0], task.channels[0][2]) == (
                    other.channels[0][0],
                    other.channels[0][2],
                ):
                    self.fail(E.PAL_RESOURCE_RESERVED)
        task.reserved = True

    def cfg_samp_clk_timing(self, handle, rate, source, edge, mode, count):
        assert mode == AcquisitionType.CONTINUOUS.value
        task = self.tasks[handle]
        task.rate, task.buffer = TIMEBASE / math.floor(TIMEBASE / rate), count

    def get_timing_attribute_double(self, handle, attribute):
        task = self.tasks[handle]
        _, single, several = self._hardware(task).rates
        shared = several if self._hardware(task).simultaneous else several / len(task.channels)
        return {0x1344: task.rate, 0x22C8: min(single, shared)}[attribute]

    def start_task(self, handle):
        with self.lock:
            self._watch()
            task = self.tasks[handle]
            if task.keeper:
                self._start_watchdog(task)
                return
            self._reserve(task)
            task.begin = self.now

    # 看門狗

    def _inside(self, keeper):
        """看門狗保護的裝置：機箱的全部模組，或裝置本身。"""
        return [n for n, h in self.devices.items() if keeper in (n, h.chassis)]

    def create_watchdog_timer_task_ex(self, device, name, timeout):
        self._device(device)
        if not any(self.devices[n].guards for n in self._inside(device)):
            self.fail(E.WATCHDOG_TIMER_NOT_SUPPORTED, "Watchdog Timer is not supported")
        handle, new = self.create_task(name)
        self.tasks[handle].keeper, self.tasks[handle].seconds = device, timeout
        return handle, new

    def _states(self, handle, places, values, letter):
        task = self.tasks[handle]
        for place, value in zip(unflatten_channel_string(places), values, strict=True):
            device, pin = place.split("/", 1)
            assert device in self._inside(task.keeper)
            if letter not in self.devices[device].guards:
                self.fail(E.ATTR_NOT_SUPPORTED, "Requested states are not supported")
            task.states[device, pin] = value

    def cfg_watchdog_ao_expir_states(self, handle, places, values, kinds):
        assert set(kinds.tolist()) == {WatchdogAOExpirState.VOLTAGE.value}
        self._states(handle, places, values.tolist(), "A")

    def cfg_watchdog_do_expir_states(self, handle, places, values):
        self._states(handle, places, [{10192: True, 10214: False}[v] for v in values], "D")

    def task_control(self, handle, action):
        assert action == TaskMode.TASK_VERIFY.value and self.tasks[handle].keeper

    def _start_watchdog(self, task):
        inside = self._inside(task.keeper)
        if any(self.devices[name].expired for name in inside):
            self.fail(E.CONFIG_FAILED_BECAUSE_WATCHDOG_EXPIRED)
        if not all(self.devices[name].present for name in inside):
            self.fail(E.DEV_ABSENT_OR_UNAVAILABLE)
        for other in self.tasks.values():
            used = other.keeper in inside if other.keeper else other.channels[0][0] in inside
            if other is not task and (other.reserved or other.begin is not None) and used:
                self.fail(E.CANT_RESERVE_WATCHDOG_TASK_WHILE_OTHER_TASKS_RESERVED)
        task.begin = self.now
        self.events.append("開始看門狗")

    def _watch(self):
        """看門狗到期的裝置改為安全值並鎖定。"""
        for task in self.tasks.values():
            if task.keeper and task.begin is not None and self.now - task.begin > task.seconds:
                for name in self._inside(task.keeper):
                    if not self.devices[name].expired:
                        self.devices[name].expired = True
                        states = task.states.items()
                        self.devices[name].levels |= {p: v for (n, p), v in states if n == name}

    def _dog(self, handle):
        self._watch()
        task = self.tasks[handle]
        hardware = self.devices[self._inside(task.keeper)[-1]]
        if not hardware.present:
            self.fail(E.DEV_CANNOT_BE_ACCESSED)
        return task, hardware

    def control_watchdog_task(self, handle, action):
        assert action == 0  # 不可由程式解除鎖定
        with self.lock:
            task, hardware = self._dog(handle)
            if not hardware.expired:
                task.begin = self.now
                self.events.append("重設看門狗")
            elif not hardware.silent:
                self.fail(E.CANT_RESET_EXPIRED_WATCHDOG)

    def get_watchdog_attribute_bool(self, handle, lines, attribute):
        assert attribute == 0x21A8
        with self.lock:
            return self._dog(handle)[1].expired

    def get_watchdog_attribute_double(self, handle, lines, attribute):
        assert attribute == 0x21A9
        return self.tasks[handle].seconds

    # 輸出

    def get_write_attribute_uint32(self, handle, attribute):
        return {0x217E: len(self.tasks[handle].channels), 0x217F: 1}[attribute]

    def _send(self, handle, count, array):
        with self.lock:
            self._watch()
            task = self.tasks[handle]
            hardware = self._hardware(task)
            assert count == 1 and task.begin is not None
            if not hardware.present:
                self.fail(E.DEV_CANNOT_BE_ACCESSED)
            if hardware.write_fault is not None:
                self.fail(hardware.write_fault)
            if hardware.expired:
                if not hardware.silent:
                    self.fail(E.WRITE_FAILED_BECAUSE_WATCHDOG_EXPIRED)
                return count
            found = dict(zip([c[1] for c in task.channels], array.tolist(), strict=True))
            hardware.levels |= found
            self.events.append(found)
            return count

    def write_analog_f64(self, handle, count, auto_start, timeout, mode, array):
        return self._send(handle, count, array)

    def write_digital_lines(self, handle, count, auto_start, timeout, mode, array):
        return self._send(handle, count, array)

    # 讀取

    def _check(self, task):
        hardware = self._hardware(task)
        if task.failed is None and not hardware.present:
            task.failed = E.DEV_CANNOT_BE_ACCESSED
        if task.failed is None and hardware.fault is not None:
            task.failed, hardware.fault = hardware.fault, None
        if task.failed is None and self._acquired(task) - task.position > task.buffer:
            task.failed = E.SAMPLES_NO_LONGER_AVAILABLE
        if task.failed is not None:
            self.fail(task.failed)

    def _acquired(self, task):
        if task.rate is None or task.begin is None:
            return 0
        return math.floor((self.now - task.begin) * task.rate + 1e-6) + 1

    def is_task_done(self, handle):
        self._check(self.tasks[handle])
        return False

    def get_read_attribute_string(self, handle, attribute):
        assert attribute == 0x1823
        return self.get_task_attribute_string(handle, 0x1273)

    def get_read_attribute_uint32(self, handle, attribute):
        task = self.tasks[handle]
        if attribute == 0x1223:
            self._check(task)
            return self._acquired(task) - task.position
        return {0x217B: len(task.channels), 0x217C: 1}[attribute]

    def get_read_attribute_uint64(self, handle, attribute):
        assert attribute == 0x1221
        return self.tasks[handle].position

    def _values(self, channel, times):
        """超出量測範圍 5% 以上時停在該處，和轉換器飽和相同。"""
        device, pin, kind, _, low, high = channel
        signal = self._device(device).signals.get(pin, lambda t: 0.0)
        found = np.array([signal(t) for t in times], dtype=float)
        if kind is ChannelType.DIGITAL_INPUT:
            return found != 0
        extra = 0.05 * max(abs(low), abs(high))
        return np.clip(found, low - extra, high + extra)

    def _fill(self, handle, count, array):
        with self.lock:
            task = self.tasks[handle]
            self._reserve(task)
            self._check(task)
            if task.rate is None:
                assert count == 1
                times = [self.now]
            else:
                if count > self._acquired(task) - task.position:
                    raise DaqReadError("太少", E.SAMPLES_NOT_YET_AVAILABLE, 0)
                times = task.begin + (task.position + np.arange(count)) / task.rate
                task.position += count
            rows = array.reshape(len(task.channels), count)
            for row, channel in zip(rows, task.channels, strict=True):
                row[:] = self._values(channel, times)

    def read_analog_f64(self, handle, count, timeout, mode, array):
        self._fill(handle, count, array)
        return array, count

    def read_digital_lines(self, handle, count, timeout, mode, array):
        self._fill(handle, count, array)
        return array, count, 1


def install(monkeypatch, runtime):
    monkeypatch.setattr("nidaqmx._library_interpreter.LibraryInterpreter", runtime.interpreter)
    return runtime
