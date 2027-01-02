"""NI-DAQmx 驅動：NI 擷取裝置的類比電壓與數位訊號，可以逐點讀取、連續擷取與輸出。

通道、量測範圍與取樣率都向原廠驅動查詢，不含任何型號的資料。只有裝置的看門狗能保護的輸出才可以
使用：看門狗最先開始，電腦停止更新時由裝置自行改為安全值。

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
    Watchdog,
    WatchdogError,
)
from labcontrol.io.drivers import DeviceSetup, Driver, Setting, Target

try:
    from nidaqmx import Task
    from nidaqmx.constants import (
        AcquisitionType,
        Level,
        LineGrouping,
        TaskMode,
        TerminalConfiguration,
        UsageTypeAI,
        UsageTypeAO,
        WatchdogAOExpirState,
    )
    from nidaqmx.error_codes import DAQmxErrors
    from nidaqmx.errors import DaqError, DaqFunctionNotSupportedError, DaqNotFoundError, Error
    from nidaqmx.stream_readers import AnalogMultiChannelReader, DigitalMultiChannelReader
    from nidaqmx.stream_writers import AnalogMultiChannelWriter, DigitalMultiChannelWriter
    from nidaqmx.system import Device as NiHardware
    from nidaqmx.system import System
    from nidaqmx.system.watchdog import WatchdogTask
    from nidaqmx.types import AOExpirationState, DOExpirationState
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

WATCHDOG_MARGIN = 0.25
"""看門狗比電腦端的命令時限多幾秒，讓電腦先處理。"""

MAX_COMMAND_TIMEOUT = 10.0
"""命令時限的上限（秒），是選定的值：NI 的公開說明沒有列出各型號能設定的時間，超過時由原廠驅動拒絕。"""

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
_EXPIRED = {
    _E.CHASSIS_WATCHDOG_TIMER_EXPIRED,
    _E.CONFIG_FAILED_BECAUSE_WATCHDOG_EXPIRED,
    _E.INPUT_CFG_FAILED_BECAUSE_WATCHDOG_EXPIRED,
    _E.ROUTE_FAILED_BECAUSE_WATCHDOG_EXPIRED,
    _E.WRITE_FAILED_BECAUSE_WATCHDOG_EXPIRED,
    _E.WRITE_FAILED_BECAUSE_WATCHDOG_CHANGED_LINE_DIRECTION,
    _E.CANT_RESET_EXPIRED_WATCHDOG,
}
_WATCHDOG_BUSY = {
    _E.CANT_RESERVE_WATCHDOG_TASK_WHILE_OTHER_TASKS_RESERVED,
    _E.CANT_RESERVE_TASK_WHILE_WATCHDOG_TASK_RESERVING,
}
_PORT_RULES = {
    _E.WATCHDOG_STATES_NOT_UNIFORM,
    _E.WATCHDOG_CHANNEL_EXPIRATION_STATE_NOT_SPECIFIED,
    _E.WATCHDOG_EXPIRATION_STATE_NOT_EQUAL_FOR_LINES_IN_PORT,
    _E.NO_WATCHDOG_OUTPUT_ON_PORT_RESERVED_FOR_INPUT,
    _E.NO_INPUT_ON_PORT_CFGD_FOR_WATCHDOG_OUTPUT,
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
    if kind in _EXPIRED:
        return _expired(f"（{code}）")
    if kind in _WATCHDOG_BUSY:
        return DeviceError(
            f"有其他程式或連線正在使用這個裝置，不能開始看門狗（{code}）",
            fix="先停止使用這個裝置的程式與其他連線，再重新連線；CompactDAQ 包含同一個機箱的全部模組",
        )
    if kind in _PORT_RULES:
        return DeviceError(
            f"裝置的看門狗不接受同一個埠的這種用法（{code}）：{_first_part(error)}",
            fix="同一個埠的輸出使用相同的安全值，並且不要同時用於輸入",
        )
    if kind is _E.WATCHDOG_TIMEOUT_OUT_OF_RANGE_AND_NOT_SPECIAL_VAL:
        return DeviceError(
            f"裝置的看門狗不能設定這麼長或這麼短的時間（{code}）", fix="改變命令的時限"
        )
    return DeviceError(
        f"原廠驅動回報錯誤 {code}：{_first_part(error)}",
        fix="依說明修改設定；在 NI MAX 以相同的設定測試，可以分辨是裝置還是軟體的問題",
    )


def _expired(detail: str = "") -> DeviceLostError:
    return DeviceLostError(
        f"裝置的看門狗已經動作{detail}：輸出停在看門狗設定的安全值，裝置不再接受命令",
        fix="排除原因並確認設備安全，中斷連線後在 NI MAX 重設裝置（Reset Device），再重新連線；"
        "重設時輸出可能短暫改變，先切斷設備的動力",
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
    if match := re.fullmatch(r"ao(\d+)", pin, re.ASCII):
        return f"AO{match[1]}", pin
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


def _outputs(hardware: NiHardware) -> list[ChannelSpec]:
    """電壓與數位的輸出通道，還沒有考慮看門狗。數位和輸入共用腳位，名稱改為 ``DO0_3``。"""
    specs = []
    flat = _optional(lambda: hardware.ao_voltage_rngs)
    if flat:
        low, high = _choose_range(flat, 0)
        for channel in hardware.ao_physical_chans:
            named = _channel_name(channel.name)
            if named is not None and UsageTypeAO.VOLTAGE in channel.ao_output_types:
                name, pin = named
                specs.append(
                    ChannelSpec(name, ChannelKind.ANALOG, Direction.OUTPUT, low, high, "V", pin)
                )
    for line in hardware.do_lines:
        named = _channel_name(line.name)
        if named is not None:
            name, pin = named
            specs.append(
                ChannelSpec(
                    f"DO{name.removeprefix('P')}", ChannelKind.DIGITAL, Direction.OUTPUT, pin=pin
                )
            )
    return specs


def _keeper(hardware: NiHardware) -> str:
    """看門狗所在的裝置；CompactDAQ 的看門狗在機箱，由全部的模組共用。"""
    chassis = _optional(lambda: hardware.compact_daq_chassis_device)
    return chassis.name if chassis is not None and chassis.name else hardware.name


def _new_watchdog(
    keeper: str, address: str, safe: Mapping[ChannelSpec, float | bool], seconds: float
) -> WatchdogTask:
    """設定好安全值、還沒有開始的看門狗。"""
    dog = WatchdogTask(keeper, timeout=seconds)
    try:
        places = {c: f"{address}/{c.pin}" for c in safe}
        analog = [
            AOExpirationState(places[c], float(v), WatchdogAOExpirState.VOLTAGE)
            for c, v in safe.items()
            if c.kind is ChannelKind.ANALOG
        ]
        digital = [
            DOExpirationState(places[c], Level.HIGH if v else Level.LOW)
            for c, v in safe.items()
            if c.kind is ChannelKind.DIGITAL
        ]
        if analog:
            dog.cfg_watchdog_ao_expir_states(analog)
        if digital:
            dog.cfg_watchdog_do_expir_states(digital)
    except BaseException:
        _discard(dog)
        raise
    return dog


def _unguarded(keeper: str, address: str, outputs: Sequence[ChannelSpec]) -> str | None:
    """看門狗不能保護這些輸出的原因；可以時是 None。

    沒有查詢這項能力的屬性，因此建立看門狗並請原廠驅動檢查設定，不開始，也不改變輸出。無法確認
    時視為沒有。
    """
    safe = {
        c: False if c.kind is ChannelKind.DIGITAL else min(max(0.0, c.minimum), c.maximum)
        for c in outputs
    }
    try:
        dog = _new_watchdog(keeper, address, safe, 1.0)
        try:
            dog.control(TaskMode.TASK_VERIFY)
        finally:
            _discard(dog)
    except Error as error:
        return f"{getattr(error, 'error_code', type(error).__name__)}：{_first_part(error)}"
    return None


class NiDevice(Device):
    """一個 NI 擷取裝置或模組，由 ``NiDriver`` 產生。

    原廠驅動以「工作」管理通道：逐點讀取時，類比與數位各用一個；連續擷取時另外建立由取樣時脈控制
    的工作。同一個裝置的類比輸入一次只能屬於一個工作，因此擷取之前先清除逐點讀取的工作。

    使用輸出時另外有一個看門狗的工作，須在其他工作之前開始，最後才清除。它只在命令成功送出，或
    輸出已經是安全值時重設；動作之後裝置會鎖定，由操作者重設，程式不自動解除。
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
        keeper: str = "",
        guarded: bool = False,
        note: str = "",
    ) -> None:
        super().__init__(name, channels, timeout=timeout)
        self.acquisition = acquisition
        self.address, self.imitation = address, imitation
        self._config, self._limits = config, limits
        self._tasks: dict[ChannelKind, Task] = {}  # 逐點讀取
        self._clocked: Task | None = None
        if guarded:
            self.watchdog = Watchdog(
                "裝置的看門狗（尚未實機驗證）", MAX_COMMAND_TIMEOUT, WATCHDOG_MARGIN
            )
        self._keeper, self._note = keeper or address, note
        self._dog: WatchdogTask | None = None
        self._dog_seconds = 0.0
        self._writers: dict[ChannelKind, Task] = {}
        self._started: set[ChannelKind] = set()  # 已經開始的輸出
        self._safe: dict[str, float | bool] = {}
        self._levels: dict[str, float | bool] = {}  # 每個輸出最後成功送出的值
        self._unsafe = False  # 輸出可能不是安全值
        if imitation:
            # 不使用 ``simulated``：這仍是原廠驅動，和 LabControl 的模擬裝置不同，不可因此放寬檢查。
            self.verification_label = lambda: "NI 原廠驅動的模擬裝置，不是實測資料"

    def check_watchdog(self) -> None:
        if self.watchdog is None and self._note:
            raise WatchdogError(
                f"不能使用輸出：{self._note}",
                fix="移除模型的輸出模組後只讀取，或改用看門狗能保護輸出的裝置",
                device=self.name,
            )
        super().check_watchdog()

    def describe_watchdog(self, command_timeout: float | None = None) -> str:
        if self.watchdog is None and self._note:
            return f"{self._note}；只能讀取"
        text = super().describe_watchdog(command_timeout)
        return f"{text}。{self._note}" if self._note else text

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        outputs = [c for c in channels if c.direction is Direction.OUTPUT]
        inputs = [c for c in channels if c.direction is Direction.INPUT]
        if outputs and fallback is None:
            raise ChannelError(
                "是輸出，但沒有安全值", fix="經由 SafeOutputs 連線", channel=outputs[0].name
            )
        self._started, self._unsafe = set(), False
        with _explained():
            if self.address not in System.local().devices.device_names:
                raise ConnectionError("找不到裝置")
            if outputs:
                self._safe = {c.name: fallback.values[c.name] for c in outputs}
                self._levels = dict(self._safe)
                self._guard(outputs, fallback.command_timeout)
                for kind in dict.fromkeys(c.kind for c in outputs):
                    # 第一次送出時才開始，連線本身不改變輸出。
                    self._writers[kind] = self._task([c for c in outputs if c.kind is kind])
            for kind in dict.fromkeys(c.kind for c in inputs):
                task = self._single(kind, [c for c in inputs if c.kind is kind])
                try:
                    task.start()  # 先開始，之後每次讀取不必重新保留與設定
                except DaqError as error:
                    if error.error_type in _LOST | _RESERVED:
                        raise
                    # 有些裝置只能連續擷取，因此等到實際逐點讀取時才說明。
                self._keep_alive()  # 開始工作可能需要一段時間

    def _guard(self, outputs: Sequence[ChannelSpec], command_timeout: float) -> None:
        """開始看門狗，並確認實際的時間。"""
        wanted = command_timeout + WATCHDOG_MARGIN
        safe = {c: self._safe[c.name] for c in outputs}
        self._dog = dog = _new_watchdog(self._keeper, self.address, safe, wanted)
        dog.start()
        self._dog_seconds = dog.timeout
        if not command_timeout < self._dog_seconds <= wanted + WATCHDOG_MARGIN:
            raise DeviceError(
                f"裝置的看門狗實際使用 {self._dog_seconds:g} 秒，和要求的 {wanted:g} 秒相差太多",
                fix="改變命令的時限",
            )
        self._keep_alive()

    def _keep_alive(self) -> None:
        if self._dog is None:
            return
        with _explained():
            self._dog.reset_timer()
            if self._dog.expired:  # 鎖定的裝置可能忽略命令而不回報錯誤
                raise _expired()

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
                    if channel.direction is Direction.OUTPUT:
                        task.ao_channels.add_ao_voltage_chan(
                            place, min_val=channel.minimum, max_val=channel.maximum
                        )
                        continue
                    task.ai_channels.add_ai_voltage_chan(
                        place, terminal_config=self._config, min_val=low, max_val=high
                    )
                elif channel.direction is Direction.OUTPUT:
                    task.do_channels.add_do_chan(place, line_grouping=LineGrouping.CHAN_PER_LINE)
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
            members = self._members(kind, Direction.INPUT)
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

    def _members(self, kind: ChannelKind, direction: Direction) -> list[ChannelSpec]:
        return [c for c in self.selected if c.kind is kind and c.direction is direction]

    def _write(self, values: Mapping[str, float | bool]) -> None:
        deadline = time.monotonic() + self.timeout
        levels = self._levels | values
        self._unsafe = self._unsafe or levels != self._safe
        with _explained():
            for kind, task in self._writers.items():
                members = self._members(kind, Direction.OUTPUT)
                if not any(c.name in values for c in members):
                    continue
                if kind not in self._started:
                    task.start()
                    self._started.add(kind)
                left = max(0.0, deadline - time.monotonic())
                found = [levels[c.name] for c in members]  # 一次送出這種通道的全部
                if kind is ChannelKind.ANALOG:
                    AnalogMultiChannelWriter(task.out_stream).write_one_sample(
                        np.array(found, dtype=float), left
                    )
                else:
                    DigitalMultiChannelWriter(task.out_stream).write_one_sample_one_line(
                        np.array(found, dtype=bool), left
                    )
                self._levels.update(zip((c.name for c in members), found, strict=True))
        # 送出之後才重設：重設成功代表送出時看門狗還沒有動作，命令因此有效。
        self._keep_alive()
        self._unsafe = levels != self._safe

    def _close(self) -> None:
        clocked, self._clocked = self._clocked, None
        tasks = [*self._tasks.values()]
        self._tasks = {}
        for task in (*tasks, clocked):
            if task is not None:
                _discard(task)
        dog, self._dog = self._dog, None
        if dog is not None and self._unsafe:
            self._wait_for(dog)
        writers, self._writers = [*self._writers.values()], {}
        for task in (*writers, dog):
            if task is not None:
                _discard(task)

    def _wait_for(self, dog: WatchdogTask) -> None:
        """安全值沒有送達時，等看門狗動作後才清除它，否則輸出會一直停在最後的命令。"""
        limit = time.monotonic() + self._dog_seconds + WATCHDOG_MARGIN
        while time.monotonic() < limit:
            try:
                if dog.expired:
                    return
            except DaqError as error:
                if error.error_type in _LOST:
                    return  # 已經無法和裝置通訊，清除也不會送達
            time.sleep(0.02)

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


def _discard(task: Task | WatchdogTask) -> None:
    """清除工作並釋放裝置；清除會中止進行中的取樣，不會送出新的輸出。

    原廠驅動在清除時可能重複回報先前的錯誤，原因已經說明過；資源無論如何都會釋放。
    """
    with contextlib.suppress(Error):
        task.close()


class NiDriver(Driver):
    """NI 擷取裝置。原廠驅動不能使用時不能建立，因此只停用這個驅動並說明原因。"""

    type_id = "labcontrol.nidaqmx"
    name = "NI 擷取裝置"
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
        """型號；沒有通道時是 None，例如機箱本身。"""
        try:
            if not any(
                found.channel_names
                for found in (
                    hardware.ai_physical_chans,
                    hardware.di_lines,
                    hardware.ao_physical_chans,
                    hardware.do_lines,
                )
            ):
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
            keeper = _keeper(hardware)
            outputs, guarded, note = self._guarded(keeper, hardware.name, _outputs(hardware))
            specs += outputs
            if not specs:
                raise DeviceError(
                    f"裝置「{hardware.name}」沒有電壓或數位的通道",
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
                keeper=keeper,
                guarded=guarded,
                note=note,
            )

    @staticmethod
    def _guarded(
        keeper: str, address: str, outputs: list[ChannelSpec]
    ) -> tuple[list[ChannelSpec], bool, str]:
        """可以列出的輸出、看門狗是否能保護它們，以及不能使用的說明。

        有些裝置的看門狗只能保護數位輸出，此時不列出類比輸出；全部不能保護時仍然列出，由
        ``check_watchdog`` 拒絕並說明。
        """
        kept, notes = [], []
        for kind in dict.fromkeys(c.kind for c in outputs):
            members = [c for c in outputs if c.kind is kind]
            reason = _unguarded(keeper, address, members)
            if reason is None:
                kept += members
            else:
                notes.append(f"{kind.label}輸出沒有可以使用的看門狗，因此不能輸出（{reason}）")
        return kept or outputs, bool(kept), "；".join(notes)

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
