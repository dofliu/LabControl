"""NI-DAQmx 驅動：讀取 NI 擷取裝置的類比電壓與數位輸入，可以逐點讀取與連續擷取。

通道、量測範圍與取樣率都向原廠驅動查詢，不含任何型號的資料。目前只能讀取：輸出需要裝置的看門狗，
還沒有支援。

需要選用套件 nidaqmx，另外還需要 NI 的原廠驅動。只以模擬的原廠驅動測試過，尚未實機驗證。
"""

from __future__ import annotations

import contextlib
import math
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence

import numpy as np

from labcontrol.core.errors import MissingDependencyError, visible
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.io.device import (
    AcquisitionSpec,
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceLostError,
    DeviceStateError,
    Direction,
    Fallback,
    Reading,
    SampleBatch,
    SampleLossError,
)
from labcontrol.io.drivers import DeviceSetup, Driver, Setting, Target

try:
    from nidaqmx import Task
    from nidaqmx.constants import (
        AcquisitionType,
        LineGrouping,
        TerminalConfiguration,
        UsageTypeAI,
    )
    from nidaqmx.error_codes import DAQmxErrors
    from nidaqmx.errors import DaqError, DaqFunctionNotSupportedError, DaqNotFoundError, Error
    from nidaqmx.stream_readers import AnalogMultiChannelReader, DigitalMultiChannelReader
    from nidaqmx.system import Device as NiHardware
    from nidaqmx.system import System
except ImportError as error:
    raise MissingDependencyError(
        f"NI-DAQmx 需要的套件 nidaqmx 無法使用（{error}）",
        fix='執行 pip install "nidaqmx>=1.7,<2"，並另外安裝 NI 的原廠驅動 NI-DAQmx',
    ) from error

OVERRANGE = 0.05
"""讀值可以超出標稱範圍多少，以標稱上下限中較大的絕對值的倍數表示。

滿刻度附近的雜訊與誤差會使正確的讀值略為超出標稱範圍；原廠驅動的模擬裝置另外加上滿刻度 3% 的
雜訊。超出更多時視為錯誤的資料。這個比例是選定的值，不是任何型號的規格。
"""

BUFFER_SECONDS = 5.0
"""連續擷取時，原廠驅動在電腦中保留多久的資料；超過這段時間沒有取回就會遺失。"""

_LEAST_BUFFER, _MOST_BUFFER = 1_000, 10_000_000  # 每個通道的筆數

_E = DAQmxErrors
_LOST = {
    _E.DEV_CANNOT_BE_ACCESSED,
    _E.DEV_ABSENT_OR_UNAVAILABLE,
    _E.DEVICE_REMOVED,
    _E.INVALID_DEVICE_ID,
    _E.RUNTIME_ABORTED_ROUTING,
    _E.RUNTIME_ABORTING_ROUTING,
    _E.PAL_TRANSFER_ABORTED,
}
_OVERFLOWS = {
    _E.SAMPLES_NO_LONGER_AVAILABLE,
    _E.INPUT_FIFO_OVERFLOW,
    _E.INPUT_FIFO_OVERFLOW_2,
    _E.INPUT_FIFO_OVERFLOW_3,
    _E.ADC_OVERRUN,
    _E.ACQ_STOPPED_TO_PREVENT_INTERMEDIATE_BUFFER_OVERFLOW,
    _E.ACQ_STOPPED_DRIVER_CANT_XFER_DATA_FAST_ENOUGH,
}
_RESERVED = {
    _E.PAL_RESOURCE_RESERVED,
    _E.RESOURCE_ALREADY_RESERVED,
    _E.DIG_LINES_RESERVED_OR_UNAVAILABLE,
}
_UNSUPPORTED = {_E.ATTR_NOT_SUPPORTED, _E.ATTRIBUTE_NOT_SUPPORTED_IN_TASK_CONTEXT}

_WIRINGS = {
    "diff": (TerminalConfiguration.DIFF, "差動"),
    "pseudo_diff": (TerminalConfiguration.PSEUDO_DIFF, "偽差動"),
    "rse": (TerminalConfiguration.RSE, "單端，以裝置的接地為參考"),
    "nrse": (TerminalConfiguration.NRSE, "單端，以 AI SENSE 為參考"),
}


# 原廠驅動的錯誤


def _explain(error: Error) -> Exception:
    """換成 LabControl 的錯誤；沒有轉換的會被當成驅動的缺陷。"""
    if not isinstance(error, DaqError):
        return DeviceError(
            f"原廠驅動不能使用：{_first_part(error)}", fix="安裝或更新 NI 的原廠驅動 NI-DAQmx"
        )
    kind, code = error.error_type, error.error_code
    if kind is _E.SAMPLES_NOT_YET_AVAILABLE:
        return TimeoutError()
    if kind in _LOST:
        return DeviceLostError(
            f"原廠驅動找不到裝置，或裝置沒有回應（{code}）",
            fix="檢查接線與電源，並在 NI MAX 確認裝置可以使用，關閉後再重新連線",
        )
    if kind in _OVERFLOWS:
        return SampleLossError(
            f"電腦來不及取回，有取樣遺失（{code}）",
            fix="降低取樣率或減少通道；仍發生時關閉其他占用電腦的程式，並避免使用 USB 集線器",
        )
    if kind in _RESERVED:
        return DeviceError(
            f"其他程式或另一個連線正在使用這些通道（{code}）",
            fix="關閉使用這個裝置的程式（例如 NI MAX 的測試面板），或中斷另一個連線",
        )
    return DeviceError(
        f"原廠驅動回報錯誤 {code}：{_first_part(error)}",
        fix="依說明修改設定；在 NI MAX 以相同的設定測試，可以分辨是裝置還是軟體的問題",
    )


def _first_part(error: Error) -> str:
    """說明的第一段；後面是屬性與工作的名稱。"""
    text = " ".join(str(error).split("\n\n")[0].split())
    return visible(text if len(text) <= 300 else f"{text[:300]}…")


@contextlib.contextmanager
def _explained() -> Iterator[None]:
    try:
        yield
    except Error as error:
        raise _explain(error) from error


def _optional[T](get: Callable[[], T]) -> T | None:
    """裝置沒有這個屬性時是 None，例如沒有取樣時脈的裝置沒有取樣率；其他錯誤照常丟出。"""
    try:
        return get()
    except DaqFunctionNotSupportedError:
        return None
    except DaqError as error:
        if error.error_type in _UNSUPPORTED:
            return None
        raise


# 向原廠驅動查詢


def _channel_name(physical: str) -> tuple[str, str] | None:
    """``Dev1/ai0`` 是 ``AI0``，``Dev1/port0/line3`` 是 ``P0_3``；第二項是不含裝置名稱的腳位。"""
    pin = physical.partition("/")[2]
    if match := re.fullmatch(r"ai(\d+)", pin, re.ASCII):
        return f"AI{match[1]}", pin
    if match := re.fullmatch(r"port(\d+)/line(\d+)", pin, re.ASCII):
        return f"P{match[1]}_{match[2]}", pin
    return None


def _choose_range(flat: Sequence[float], wanted: float) -> tuple[float, float]:
    """能量測 ±``wanted`` 的最小範圍；0 是最大的範圍。沒有雙極性的範圍時使用單極性的。"""
    ranges = sorted({(float(a), float(b)) for a, b in zip(flat[::2], flat[1::2], strict=True)})
    if not ranges:
        raise DeviceError("沒有可以使用的電壓範圍", fix="改用能量測電壓的裝置或模組")
    if wanted == 0:
        return max(ranges, key=lambda r: r[1] - r[0])
    enough = [r for r in ranges if r[1] >= wanted]
    if not enough:
        known = "、".join(f"{low:g} 到 {high:g} V" for low, high in ranges)
        raise DeviceError(
            f"不能量測到 {wanted:g} V，裝置的範圍是 {known}",
            fix="改成裝置的範圍以內；要量測更高的電壓時，使用分壓或合適的模組",
        )
    return min(enough, key=lambda r: (r[0] > -wanted, r[1] - r[0]))


def _analog(
    hardware: NiHardware, wiring: str, wanted: float
) -> tuple[list[ChannelSpec], TerminalConfiguration, tuple[float, float]]:
    """能量測電壓的通道，以及實際使用的接線方式與標稱範圍；沒有這種通道時是空的。"""
    default = TerminalConfiguration.DEFAULT, (0.0, 0.0)
    supported: list[tuple[str, str, list[TerminalConfiguration]]] = []
    for channel in hardware.ai_physical_chans:
        named = _channel_name(channel.name)
        if named is not None and UsageTypeAI.VOLTAGE in channel.ai_meas_types:
            supported.append((*named, channel.ai_term_cfgs))
    if not supported:
        return [], *default
    offered = {config for *_, configs in supported for config in configs}
    if wiring == "auto":
        config = next((c for c, _ in _WIRINGS.values() if c in offered), None)
        if config is None:
            raise DeviceError("沒有支援的接線方式", fix="回報裝置的型號")
    else:
        config, label = _WIRINGS[wiring]
        if config not in offered:
            known = "、".join(text for c, text in _WIRINGS.values() if c in offered)
            raise DeviceError(f"不支援接線方式「{label}」", fix=f"改用其中一項：{known}")
    low, high = _choose_range(hardware.ai_voltage_rngs, wanted)
    extra = OVERRANGE * max(abs(low), abs(high))
    specs = [
        ChannelSpec(
            name,
            ChannelKind.ANALOG,
            Direction.INPUT,
            low,
            high,
            "V",
            pin,
            overrange=extra,
        )
        for name, pin, configs in supported
        if config in configs  # 差動時，負端使用的腳位不能另外量測
    ]
    return specs, config, (low, high)


def _acquisition(hardware: NiHardware) -> AcquisitionSpec | None:
    """類比輸入以裝置的時脈連續取樣的能力；沒有時是 None。"""
    modes = _optional(lambda: hardware.ai_samp_modes)
    if not modes or AcquisitionType.CONTINUOUS not in modes:
        return None
    lowest = _optional(lambda: hardware.ai_min_rate)
    single = _optional(lambda: hardware.ai_max_single_chan_rate)
    several = _optional(lambda: hardware.ai_max_multi_chan_rate)
    if not lowest or not single:
        return None
    # 每個通道各有轉換器時，通道之間不分享取樣率。
    shared = not _optional(lambda: hardware.ai_simultaneous_sampling_supported)
    return AcquisitionSpec(lowest, single, total_rate=several or None if shared else None)


class NiDevice(Device):
    """一個 NI 擷取裝置或模組，由 ``NiDriver`` 產生。只能讀取。

    原廠驅動以「工作」管理通道：逐點讀取時，類比與數位各用一個；連續擷取時另外建立由取樣時脈控制
    的工作。同一個裝置的類比輸入一次只能屬於一個工作，因此擷取之前先清除逐點讀取的工作。
    """

    def __init__(
        self,
        name: str,
        address: str,
        channels: Sequence[ChannelSpec],
        config: TerminalConfiguration,
        limits: tuple[float, float],
        acquisition: AcquisitionSpec | None,
        *,
        imitation: bool,
        timeout: float,
    ) -> None:
        super().__init__(name, channels, timeout=timeout)
        self.acquisition = acquisition
        self.address, self.imitation = address, imitation
        self._config, self._limits = config, limits
        self._tasks: dict[ChannelKind, Task] = {}  # 逐點讀取
        self._clocked: Task | None = None
        if imitation:
            # 不使用 ``simulated``：這仍是原廠驅動，和 LabControl 的模擬裝置不同，不可因此放寬檢查。
            self.verification_label = lambda: "NI 原廠驅動的模擬裝置，不是實測資料"

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        with _explained():
            if self.address not in System.local().devices.device_names:
                raise ConnectionError("找不到裝置")
            for kind in dict.fromkeys(c.kind for c in channels):
                task = self._single(kind, [c for c in channels if c.kind is kind])
                try:
                    task.start()  # 先開始，之後每次讀取不必重新保留與設定
                except DaqError as error:
                    if error.error_type in _LOST | _RESERVED:
                        raise
                    # 有些裝置只能連續擷取，因此等到實際逐點讀取時才說明。

    def _single(self, kind: ChannelKind, channels: Sequence[ChannelSpec]) -> Task:
        """逐點讀取這種通道的工作，沒有時建立。"""
        if kind not in self._tasks:
            self._tasks[kind] = self._task(channels)
        return self._tasks[kind]

    def _task(self, channels: Sequence[ChannelSpec]) -> Task:
        task = Task()
        try:
            for channel in channels:  # 讀值的順序和加入的順序相同
                place = f"{self.address}/{channel.pin}"
                if channel.kind is ChannelKind.ANALOG:
                    low, high = self._limits
                    task.ai_channels.add_ai_voltage_chan(
                        place, terminal_config=self._config, min_val=low, max_val=high
                    )
                else:
                    task.di_channels.add_di_chan(place, line_grouping=LineGrouping.CHAN_PER_LINE)
        except BaseException:
            _discard(task)
            raise
        return task

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        deadline = time.monotonic() + self.timeout
        values: dict[str, float | bool] = {}
        for kind in dict.fromkeys(c.kind for c in channels):
            members = [c for c in self.selected if c.kind is kind]
            with _explained():
                task = self._single(kind, members)
                left = max(0.0, deadline - time.monotonic())
                try:
                    if kind is ChannelKind.ANALOG:
                        found = np.zeros(len(members))
                        AnalogMultiChannelReader(task.in_stream).read_one_sample(found, left)
                    else:
                        found = np.zeros(len(members), dtype=bool)
                        DigitalMultiChannelReader(task.in_stream).read_one_sample_one_line(
                            found, left
                        )
                except BaseException:
                    self._forget(kind)  # 下一次讀取時重新建立
                    raise
            values |= zip((c.name for c in members), found.tolist(), strict=True)
        return Reading(values)

    def _forget(self, kind: ChannelKind) -> None:
        task = self._tasks.pop(kind, None)
        if task is not None:
            _discard(task)

    def _write(self, values: Mapping[str, float | bool]) -> None:
        raise ChannelError("這個驅動不能輸出", fix="改用有看門狗的裝置輸出")

    def _close(self) -> None:
        clocked, self._clocked = self._clocked, None
        tasks, self._tasks = [*self._tasks.values()], {}
        for task in (*tasks, clocked):
            if task is not None:
                _discard(task)

    # 連續擷取

    def _start_acquisition(self, channels: tuple[ChannelSpec, ...], rate: float) -> float:
        self._forget(ChannelKind.ANALOG)
        with _explained():
            self._clocked = task = self._task(channels)
            buffer = min(max(math.ceil(rate * BUFFER_SECONDS), _LEAST_BUFFER), _MOST_BUFFER)
            task.timing.cfg_samp_clk_timing(
                rate, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=buffer
            )
            highest = _optional(lambda: task.timing.samp_clk_max_rate)
            if highest is not None and rate > highest:
                raise DeviceError(
                    f"不能以取樣率「{rate:g}」Hz 擷取這 {len(channels)} 個通道",
                    fix=f"使用不超過 {highest:g} Hz 的取樣率，或減少通道",
                )
            task.start()
            return task.timing.samp_clk_rate

    def _fetch(self, channels: tuple[ChannelSpec, ...]) -> SampleBatch:
        task = self._clocked
        with _explained():
            stream = task.in_stream
            first, ready = stream.curr_read_pos, stream.avail_samp_per_chan
            if not ready and task.is_task_done():  # 裝置因錯誤停止時，由這裡丟出原因
                raise DeviceStateError("裝置自行停止取樣", fix="停止後重新擷取")
            data = np.zeros((len(channels), ready))
            count = 0
            if ready:
                # 這些資料已經在緩衝區，因此不等待。
                count = AnalogMultiChannelReader(stream).read_many_sample(data, ready, timeout=0)
        return SampleBatch(
            first, {c.name: row[:count] for c, row in zip(channels, data, strict=True)}
        )

    def _stop_acquisition(self) -> None:
        task, self._clocked = self._clocked, None
        if task is not None:
            _discard(task)


def _discard(task: Task) -> None:
    """清除工作並釋放裝置；清除會中止進行中的取樣，不會改變輸出。

    原廠驅動在清除時可能重複回報先前的錯誤，原因已經說明過；資源無論如何都會釋放。
    """
    with contextlib.suppress(Error):
        task.close()


class NiDriver(Driver):
    """NI 擷取裝置。原廠驅動不能使用時不能建立，因此只停用這個驅動並說明原因。"""

    type_id = "labcontrol.nidaqmx"
    name = "NI 擷取裝置（只能讀取）"
    device = NiDevice
    settings = (
        Setting(
            ParamSpec(
                "wiring",
                "類比輸入的接線方式",
                "auto",
                kind=ParamKind.CHOICE,
                choices={"auto": "自動，優先使用差動"}
                | {name: label for name, (_, label) in _WIRINGS.items()},
                description="須和實際的接線相同，否則讀值錯誤；差動時可以使用的通道較少",
            )
        ),
        Setting(
            ParamSpec(
                "largest",
                "最大的電壓",
                0.0,
                unit="V",
                minimum=0.0,
                description="訊號最大的絕對值，用來選擇最小而足夠的量測範圍；0 是最大的範圍",
            )
        ),
    )
    place = "裝置名稱"
    example = "Dev1"

    def __init__(self) -> None:
        try:
            self.version = ".".join(map(str, System.local().driver_version))
        except DaqNotFoundError as error:
            raise MissingDependencyError(
                "找不到 NI 的原廠驅動 NI-DAQmx",
                fix="由 NI 的網站安裝 NI-DAQmx（只安裝 Python 套件還不夠），再重新啟動",
            ) from error
        except (Error, OSError) as error:  # 也包含不支援的作業系統與損壞的程式庫
            raise MissingDependencyError(
                f"NI 的原廠驅動 NI-DAQmx 無法使用：{' '.join(str(error).split())}",
                fix="確認原廠驅動支援這個作業系統，並重新安裝",
            ) from error

    def targets(self) -> tuple[Target, ...]:
        with _explained():
            return tuple(
                Target(hardware.name, text)
                for hardware in System.local().devices
                if (text := self._describe(hardware)) is not None
            )

    @staticmethod
    def _describe(hardware: NiHardware) -> str | None:
        """型號；沒有輸入通道時是 None，例如機箱本身。"""
        try:
            if not (hardware.ai_physical_chans.channel_names or hardware.di_lines.channel_names):
                return None
            return f"{hardware.product_type}{'，原廠驅動的模擬裝置' * hardware.is_simulated}"
        except DaqError as error:  # 一個裝置有問題時，其他裝置仍然要列出
            return f"目前不能使用：{_first_part(error)}"

    def check_address(self, address: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", address.strip(), re.ASCII):
            raise DeviceError(
                f"裝置名稱「{visible(address)}」不合規定",
                fix="填入 NI MAX 顯示的裝置名稱，例如 Dev1 或 cDAQ1Mod1，不含通道",
            )

    def _create(self, setup: DeviceSetup) -> NiDevice:
        self.check_address(setup.address)
        with _explained():
            hardware = self._find(setup.address.strip())
            specs, config, limits = _analog(
                hardware, setup.settings["wiring"], setup.settings["largest"]
            )
            acquisition = _acquisition(hardware) if specs else None
            label = next((f"，{text}" for c, text in _WIRINGS.values() if c is config), "")
            for line in hardware.di_lines:
                named = _channel_name(line.name)
                if named is not None:
                    name, pin = named
                    specs.append(ChannelSpec(name, ChannelKind.DIGITAL, Direction.INPUT, pin=pin))
            if not specs:
                raise DeviceError(
                    f"裝置「{hardware.name}」沒有電壓或數位的輸入通道",
                    fix="機箱須填入其中模組的名稱，例如 cDAQ1Mod1；其他量測目前不支援",
                )
            return NiDevice(
                f"NI {hardware.product_type}（{hardware.name}{label}）",
                hardware.name,
                specs,
                config,
                limits,
                acquisition,
                imitation=hardware.is_simulated,
                timeout=setup.timeout,
            )

    @staticmethod
    def _find(address: str) -> NiHardware:
        devices = System.local().devices
        for hardware in devices:
            if hardware.name.casefold() == address.casefold():
                return hardware
        known = "、".join(devices.device_names) or "（沒有）"
        raise DeviceError(
            f"找不到 NI 裝置「{visible(address)}」", fix=f"接上裝置，或改用其中一個：{known}"
        )
