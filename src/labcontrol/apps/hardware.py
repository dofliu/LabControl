"""把模型的硬體 I/O 模組接到裝置：列出需要的通道、檢查使用者的選擇，以及不阻塞介面的連線。

這裡不含畫面，也不選擇預設的安全值：輸出的安全值與變化率須由使用者填入。
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

from labcontrol.core.errors import LabControlError, visible
from labcontrol.engine.compiler import Plan
from labcontrol.engine.realtime import Point, RealTime, mismatch, points_of
from labcontrol.engine.simulation import SimulationError
from labcontrol.io.calibration import CalibratedDevice
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, DeviceState, WatchdogError
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs
from labcontrol.io.safetygroup import SafeOutputGroup, qualified
from labcontrol.io.simulated import GENERIC_CHANNELS

DEFAULT_TIMEOUT = 0.5
"""命令時限的預設值（秒）；取樣週期較長時由 ``suggested_timeout`` 加長。"""


@dataclass(frozen=True)
class Need:
    """模型使用的一個通道。多個輸入模組可以使用同一個通道，因此 ``points`` 可能不只一個。"""

    name: str
    points: tuple[Point, ...]

    @property
    def writes(self) -> bool:
        return any(not point.reads for point in self.points)

    @property
    def label(self) -> str:
        """種類與方向，例如「類比輸入」。"""
        return "、".join(dict.fromkeys(point.wanted.label for point in self.points))

    @property
    def blocks(self) -> tuple[str, ...]:
        return tuple(point.block_id for point in self.points)

    def usable_kind(self, channel: ChannelSpec) -> bool:
        """種類與方向相同；單位與範圍仍可能不合。"""
        wanted = self.points[0].wanted
        return (channel.kind, channel.direction) == (wanted.kind, wanted.direction)

    def problem(self, name: str, found: ChannelSpec | None) -> tuple[str, str] | None:
        """不能使用裝置的通道 ``name`` 時，回傳原因與修正方式。"""
        if len({(p.wanted.kind, p.wanted.direction) for p in self.points}) > 1:
            return f"同時用於{self.label}", "在模型中改用不同的通道名稱"
        problems = (mismatch(point.wanted, name, found) for point in self.points)
        return next(filter(None, problems), None)


def needs(plan: Plan) -> tuple[Need, ...]:
    """模型需要的通道，依模組的順序；沒有硬體 I/O 模組時是空的。"""
    groups: dict[str, list[Point]] = {}
    for point in points_of(plan):
        groups.setdefault(point.wanted.name, []).append(point)
    return tuple(Need(name, tuple(points)) for name, points in groups.items())


def candidates(need: Need, channels: Iterable[ChannelSpec]) -> tuple[ChannelSpec, ...]:
    """裝置中符合種類、方向、單位與範圍的通道。"""
    return tuple(c for c in channels if need.problem(c.name, c) is None)


def suggested_timeout(found: Iterable[Need]) -> float:
    """命令時限的建議值：至少是輸出取樣週期的 3 倍，偶爾略過一次時不會停用輸出。"""
    periods = [float(p.time.period) for need in found for p in need.points if not p.reads]
    return max([DEFAULT_TIMEOUT, *(3 * period for period in periods)])


@dataclass(frozen=True)
class Choice:
    """使用者為模型的一個通道所選的裝置通道；輸出另外要有限制。

    ``device`` 是裝置的名稱，同時使用多個裝置時才需要。
    """

    channel: str
    limit: OutputLimit | None = None
    device: str = ""


def simulated_channels(found: Iterable[Need]) -> tuple[ChannelSpec, ...]:
    """模擬裝置的通道：通用的通道，加上模型以 V 以外的單位使用的通道，以及計數通道。

    這些通道的單位或計數的範圍由使用者決定，無法事先列出，因此依模型的名稱、單位與範圍產生。
    名稱和通用的通道相同時加上底線。計數的範圍不可合併：不同時溢位的位置不同，檢查時會指出。
    """
    channels = {channel.name: channel for channel in GENERIC_CHANNELS}
    for need in found:
        kinds = (ChannelKind.ANALOG, ChannelKind.COUNTER)
        wanted = [p.wanted for p in need.points if p.wanted.kind in kinds]
        if not wanted or wanted[0].unit == "V":
            continue
        if wanted[0].kind is ChannelKind.COUNTER:
            wanted = wanted[:1]
        name = need.name
        while name in channels:
            name += "_"
        low, high = min(w.minimum for w in wanted), max(w.maximum for w in wanted)
        channels[name] = replace(wanted[0], name=name, pin=name, minimum=low, maximum=high)
    return tuple(channels.values())


def propose(found: Iterable[Need], channels: Iterable[ChannelSpec]) -> dict[str, Choice]:
    """只預先選好名稱相同且符合的通道；其他的由使用者選擇，不猜測腳位。不填入輸出的限制。"""
    channels = tuple(channels)
    chosen: dict[str, Choice] = {}
    pins: set[str] = set()
    for need in found:
        for channel in candidates(need, channels):
            if channel.name == need.name and pins.isdisjoint(channel.pins):
                chosen[need.name] = Choice(channel.name)
                pins.update(channel.pins)
    return chosen


@dataclass(frozen=True)
class Issue:
    """不能連線的一個原因。``need`` 是有問題的通道，和特定通道無關時是 None。"""

    reason: str
    fix: str
    need: Need | None = None

    def __str__(self) -> str:
        where = "" if self.need is None else f"通道「{self.need.name}」："
        return f"{where}{self.reason}\n修正方式：{self.fix}"


class SetupError(LabControlError):
    """通道的選擇或限制不合規定；``issues`` 是全部的原因。"""

    def __init__(self, issues: tuple[Issue, ...]) -> None:
        reason, _, fix = "\n\n".join(map(str, issues)).partition("\n修正方式：")
        super().__init__(reason, fix=fix)
        self.issues = issues


def _devices(device: Device | Iterable[Device]) -> tuple[Device, ...]:
    return (device,) if isinstance(device, Device) else tuple(device)


def _find_device(devices: tuple[Device, ...], choice: Choice) -> Device | None:
    """選擇的裝置；只有一個裝置時可以省略名稱。"""
    if len(devices) == 1 and not choice.device:
        return devices[0]
    return next((device for device in devices if device.name == choice.device), None)


def check(
    found: Iterable[Need],
    device: Device | Iterable[Device],
    choices: Mapping[str, Choice],
    command_timeout: float,
) -> tuple[Issue, ...]:
    """列出全部的問題；空的代表可以連線。不和裝置通訊。

    ``choices`` 的鍵是模型的通道名稱；模型沒有使用的不檢查，也不會連線。``device`` 可以是多個
    裝置，此時每個選擇都要指定裝置的名稱，而且每個裝置都要用到。
    """
    found, devices = tuple(found), _devices(device)
    if not found:
        return (Issue("模型沒有硬體 I/O 模組，不會使用裝置", "加入硬體 I/O 模組，或改用模擬"),)
    if not devices:
        return (Issue("沒有選擇裝置", "加入至少一個裝置"),)
    names = [device.name for device in devices]
    if len(set(names)) < len(names):
        again = "、".join(dict.fromkeys(n for n in names if names.count(n) > 1))
        return (Issue(f"裝置的名稱重複：{again}", "每個裝置使用不同的名稱"),)
    several = len(devices) > 1
    chosen = {  # 模型的通道 → 所選的裝置
        need.name: _find_device(devices, choices[need.name])
        for need in found
        if need.name in choices
    }
    issues = []
    timed = set()  # 命令時限符合規定的裝置
    for item in devices:
        where = f"「{item.name}」" if several else ""
        used = [need for need in found if chosen.get(need.name) is item]
        if several and not used:
            fix = "把模型的通道對應到這個裝置，或移除這個裝置"
            issues.append(Issue(f"模型沒有使用裝置{where}", fix))
        writes = any(need.writes for need in (used if several else found))
        try:
            limit = _timeout_for(item, command_timeout, several and not writes)
            SafeOutputs(item, {}, command_timeout=limit)
            timed.add(item.name)
        except LabControlError as error:
            prefix = f"裝置{where}：" if several else ""
            issues.append(Issue(prefix + error.reason.removeprefix("的"), error.fix))
        if writes:
            try:
                item.check_watchdog()
            except WatchdogError as error:
                issues.append(Issue(f"裝置{where}{error.reason}", error.fix))
    pins: dict[tuple[str, str], tuple[Need, str]] = {}  # 裝置與腳位 → 先使用它的通道
    for need in found:
        choice = choices.get(need.name)
        if choice is None:
            if any(need.usable_kind(channel) for device in devices for channel in device.channels):
                issues.append(Issue("還沒有選擇裝置的通道", f"選擇{need.label}通道", need))
            else:
                fix = "改用有這種通道的裝置，或在模型改用其他的硬體 I/O 模組"
                issues.append(Issue(f"裝置沒有{need.label}通道", fix, need))
            continue
        device = chosen[need.name]
        if device is None:
            reason = f"沒有裝置「{choice.device}」" if choice.device else "還沒有選擇裝置"
            issues.append(Issue(reason, f"選擇其中一個裝置：{'、'.join(names)}", need))
            continue
        channel = next((c for c in device.channels if c.name == choice.channel), None)
        problem = need.problem(choice.channel, channel)
        if problem is not None:
            issues.append(Issue(*problem, need))
            continue
        for pin in channel.pins:
            first, name = pins.setdefault((device.name, pin), (need, channel.name))
            # 兩個輸入可以讀取同一個通道；同一支腳位的不同用途，以及兩個輸出，都不可以。
            if first is not need and (need.writes or name != channel.name):
                where = f"「{device.name}」" if several else ""
                text = f"和通道「{first.name}」使用裝置{where}的同一支腳位「{pin}」"
                issues.append(Issue(text, "改用不同的通道", need))
                break
        if not need.writes:
            continue
        if choice.limit is None:
            issues.append(Issue("是輸出，但沒有設定限制", "填入安全值、上下限與變化率", need))
        else:
            try:
                SafeOutputs(device, {channel.name: choice.limit})
            except WatchdogError:
                pass  # 和個別的通道無關，上面已經說明
            except LabControlError as error:
                issues.append(Issue(error.reason.removeprefix("的"), error.fix, need))
        period = need.points[0].time.period  # 一個通道只能由一個輸出模組使用
        if device.name in timed and 2 * period > command_timeout:
            text = f"取樣週期 {float(period):g} 秒太長，略過一次就會超過命令的時限"
            fix = "縮短取樣週期"
            if 2 * period <= device.max_command_timeout:
                longer = min(suggested_timeout([need]), device.max_command_timeout)
                fix += f"，或把時限加長到 {longer:g} 秒"
            issues.append(Issue(f"{text} {command_timeout:g} 秒", fix, need))
    return tuple(issues)


def _timeout_for(device: Device, command_timeout: float, reads_only: bool) -> float:
    """同時使用多個裝置時，只讀取的裝置不會收到命令，因此不受它的看門狗時限限制。"""
    return min(command_timeout, device.max_command_timeout) if reads_only else command_timeout


@dataclass(frozen=True)
class DeviceStatus:
    """同時使用多個裝置時，其中一個的情形；各欄位的意義和 ``ConnectionStatus`` 相同。

    ``writes`` 是模型是否由它輸出；只讀取的裝置沒有安全值，因此 ``uncertain`` 一律是假。
    """

    device: str
    simulated: bool
    verification: str
    link: DeviceState
    output: OutputState
    uncertain: bool
    reason: str
    writes: bool


@dataclass(frozen=True)
class ConnectionStatus:
    """某一刻的連線情形。``busy`` 是進行中的動作，沒有時是空的。

    ``error`` 是最近一次動作失敗的原因，下一個動作開始時清除。``uncertain`` 是應該已是安全值但
    無法確認，須提醒使用者切斷動力，重新連線成功後才清除；``reason`` 是輸出停用的原因。

    使用多個裝置時是合併的情形：全部都是模擬裝置時 ``simulated`` 才是真，任何一個斷線或輸出不明
    都會列出。各裝置的情形在 ``devices``。
    """

    device: str
    simulated: bool
    verification: str
    link: DeviceState
    output: OutputState
    uncertain: bool
    reason: str
    busy: str
    error: Exception | None
    devices: tuple[DeviceStatus, ...] = ()


@dataclass(frozen=True)
class _Job:
    label: str
    action: Callable[[], object]
    risky: bool = False  # 使輸出更接近啟用；緊急停止、停用與關閉會取消還沒開始的


class Connection:
    """已選好通道的一個或多個裝置。

    除了 ``wait``，各方法都不等待通訊，因此可以由介面的執行緒呼叫。

    動作依序在背景執行，結果看 ``status``。可以在 ``close`` 之後再次 ``connect``，緊急停止仍然
    保留；換成新的 ``Connection`` 時，須先對它呼叫 ``emergency_stop`` 才會保留。
    """

    def __init__(
        self,
        device: Device | Iterable[Device],
        found: Iterable[Need],
        choices: Mapping[str, Choice],
        *,
        command_timeout: float | None = None,
    ) -> None:
        found, devices = tuple(found), _devices(device)
        timeout = suggested_timeout(found) if command_timeout is None else command_timeout
        issues = check(found, devices, choices, timeout)
        if issues:
            raise SetupError(issues)
        self._devices = {device.name: device for device in devices}
        several = len(devices) > 1
        self._wiring = {
            need.name: qualified(choice.device, choice.channel) if several else choice.channel
            for need in found
            for choice in (choices[need.name],)
        }
        self._inputs = tuple(
            dict.fromkeys(self._wiring[need.name] for need in found if not need.writes)
        )
        self._members = []
        for item in devices:
            limits = {
                choices[need.name].channel: choices[need.name].limit
                for need in found
                if need.writes and _find_device(devices, choices[need.name]) is item
            }
            own = _timeout_for(item, timeout, several and not limits)
            self._members.append(SafeOutputs(item, limits, command_timeout=own))
        self.outputs = SafeOutputGroup(self._members) if several else self._members[0]
        # 只保護下面的資料；和裝置通訊時不持有，因此介面不會等待。
        self._changed = threading.Condition()
        self._jobs: list[_Job] = []
        self._working = False
        self._busy = ""
        self._presses = 0  # 緊急停止的次數
        self._error: Exception | None = None

    @property
    def devices(self) -> tuple[Device, ...]:
        return tuple(self._devices.values())

    @property
    def status(self) -> ConnectionStatus:
        with self._changed:
            outputs, devices = self.outputs, tuple(map(self._status_of, self._members))
            labels = [d.verification for d in devices]
            if len(devices) > 1:
                labels = [f"{d.device}：{d.verification}" for d in devices]
            return ConnectionStatus(
                "、".join(self._devices),
                all(d.simulated for d in devices),
                "；".join(labels),
                outputs.device_state,
                outputs.state,
                outputs.uncertain,
                outputs.reason,
                self._busy or (self._jobs[0].label if self._jobs else ""),
                self._error,
                devices,
            )

    def _status_of(self, outputs: SafeOutputs) -> DeviceStatus:
        device, writes = self._devices[outputs.name], bool(outputs.channels)
        return DeviceStatus(
            device.name,
            device.simulated,
            device.verification_label(),
            outputs.device_state,
            outputs.state,
            outputs.uncertain and (writes or len(self._members) == 1),
            outputs.reason,
            writes,
        )

    def describe_watchdog(self) -> str:
        """電腦停止控制後由誰送出安全值，供操作者在啟用前核對。多個裝置時只列出有輸出的。"""
        if len(self._members) == 1:
            return self.devices[0].describe_watchdog(self.outputs.command_timeout)
        return "\n".join(
            f"{m.name}：{self._devices[m.name].describe_watchdog(m.command_timeout)}"
            for m in self._members
            if m.channels
        )

    def describe_outputs(self) -> tuple[str, ...]:
        """每個輸出的通道與限制，供操作者在啟用前核對。校正過的通道另外列出對應的原始值。"""
        lines = []
        names = {channel: name for name, channel in self._wiring.items()}
        channels = self.outputs.channels
        for name, limit in self.outputs.limits.items():
            unit = channels[name].unit
            unit = "" if unit in (None, "1") else f" {unit}"
            if channels[name].kind is ChannelKind.DIGITAL:
                text = f"安全值{'真' if limit.safe else '假'}"
            else:
                rate = "不限制" if math.isinf(limit.rate) else f"{limit.rate:g}{unit}"
                stops = "（停止脈波）" if channels[name].stops(limit.safe) else ""
                text = (
                    f"{limit.minimum:g} 到 {limit.maximum:g}{unit}，"
                    f"安全值 {limit.safe:g}{unit}{stops}，每秒最多改變：{rate}"
                )
            text += self._describe_raw(name, limit)
            lines.append(f"{name}（模型的「{names[name]}」）：{text}")
        return tuple(lines)

    def _describe_raw(self, name: str, limit: OutputLimit) -> str:
        """校正過的輸出實際送到裝置的值，以及校正的日期與依據；沒有校正時是空的。"""
        device = self.devices[0]
        if len(self._devices) > 1:
            owner, _, name = name.rpartition("/")
            device = self._devices[owner]
        if not isinstance(device, CalibratedDevice) or name not in device.calibrations:
            return ""
        calibration, channel = device.calibrations[name], device.raw_channel(name)
        low, high = sorted(device.to_raw(name, x) for x in (limit.minimum, limit.maximum))
        unit = "" if channel.unit == "1" else f" {channel.unit}"
        what = "占空比" if channel.kind is ChannelKind.PWM else "原始值"
        return (
            f"\n    換算後送到裝置的{what}：{low:g} 到 {high:g}{unit}，"
            f"安全值 {device.to_raw(name, limit.safe):g}{unit}"
            f"（{calibration.day.isoformat()} 校正，依據："
            f"{' '.join(visible(calibration.basis).split())}）"
        )

    def realtime(self, plan: Plan) -> RealTime:
        """供 ``Execution`` 使用的設定。連線後模型又加入其他通道時丟出錯誤。"""
        used = {need.name: need for need in needs(plan)}
        for name in used.keys() - self._wiring.keys():
            raise SimulationError(
                f"連線時沒有選用模型的通道「{name}」",
                fix="關閉連線，選擇通道後再重新連線",
                block=used[name].points[0].name,
            )
        return RealTime(self.outputs, {n: self._wiring[n] for n in used})

    def connect(self) -> None:
        self._submit(_Job("連線中", lambda: self.outputs.connect(*self._inputs), risky=True))

    def enable(self) -> None:
        """允許輸出，只能由操作者明確要求。"""
        self._submit(_Job("啟用輸出中", self.outputs.enable, risky=True))

    def disable(self, reason: str = "操作者關閉輸出") -> None:
        self._submit(_Job("關閉輸出中", lambda: self.outputs.disable(reason)), cancel=True)

    def reset(self) -> None:
        """解除緊急停止；輸出仍然關閉。"""
        self._submit(_Job("解除緊急停止中", self.outputs.reset, risky=True))

    def emergency_stop(self) -> None:
        """立即擋下之後的命令並送出安全值，不排在其他動作之後。"""
        with self._changed:
            self._presses += 1
            self._cancel()
            self.outputs.request_stop()

    def close(self) -> None:
        """送出安全值並關閉連線。"""
        self._submit(_Job("關閉連線中", self.outputs.close), cancel=True)

    def wait(self, timeout: float | None = None) -> bool:
        """等到沒有進行中的動作；超過 ``timeout`` 秒時回傳 False。"""
        with self._changed:
            return self._changed.wait_for(lambda: not self._working, timeout)

    # 內部

    def _cancel(self) -> None:
        self._jobs = [job for job in self._jobs if not job.risky]

    def _submit(self, job: _Job, *, cancel: bool = False) -> None:
        with self._changed:
            if cancel:
                self._cancel()
            self._jobs.append(job)
            if not self._working:
                # 介面結束時不可被卡住的通訊擋住；安全值由 SafeOutputs 在程式結束時送出。
                threading.Thread(target=self._work, name="LabControl 裝置", daemon=True).start()
                self._working = True

    def _work(self) -> None:
        while True:
            with self._changed:
                if not self._jobs:
                    self._working = False
                    self._changed.notify_all()
                    return
                job = self._jobs.pop(0)
                self._busy, self._error = job.label, None
                presses = self._presses
            error = None
            try:
                job.action()
            except Exception as caught:  # 驅動的缺陷也要交給使用者
                error = caught
            with self._changed:
                self._busy, self._error = "", error
                if self._presses != presses:
                    self.outputs.request_stop()  # 解除期間又按下時，仍然保留
