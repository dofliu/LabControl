"""安全管理：所有輸出都要經過這一層，模組與介面不可直接呼叫驅動的 ``write``。

連線後輸出保持在安全值，操作者明確啟用才會送出命令。通訊失敗、不合規定的命令、太久沒有
新的命令、關閉與緊急停止，都會送出安全值並停用輸出。

這是軟體的保護：斷線、程式當掉或電腦當機時送不出安全值，須由裝置端的看門狗處理，因此沒有
看門狗的裝置只能讀取；它也不能取代實體的急停開關。
"""

from __future__ import annotations

import atexit
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType, TracebackType
from typing import Self

from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
    is_number,
)

CLOSE_ATTEMPTS = 3
"""關閉前送出安全值最多嘗試幾次；只有逾時才會再試。"""


class UnsafeStateError(DeviceError):
    """無法確認裝置已收到安全值，實際的輸出不明。"""


class OutputState(Enum):
    CLOSED = "closed"
    DISABLED = "disabled"
    ENABLED = "enabled"
    STOPPED = "stopped"

    @property
    def label(self) -> str:
        return {
            "closed": "未連線",
            "disabled": "輸出關閉",
            "enabled": "輸出啟用",
            "stopped": "緊急停止",
        }[self.value]


@dataclass(frozen=True)
class OutputLimit:
    """一個輸出通道的限制，單位和通道相同。

    類比與 PWM 都要填 ``rate``（每秒最多改變多少），確定不需要限制時填 ``math.inf``；
    省略 ``minimum`` 與 ``maximum`` 時使用裝置的範圍。數位通道只填安全值。

    安全值可以在上下限之外，但必須是裝置接受的值。伺服的安全值與命令都可以是 0，代表停止
    脈波；停止時不知道實際的角度，因此下一個脈寬直接送出，不受變化率限制。
    """

    safe: float | bool
    minimum: float | None = None
    maximum: float | None = None
    rate: float | None = None


@dataclass(frozen=True)
class _Output:
    """檢查過的限制。數位通道的 ``rate`` 不使用。"""

    channel: ChannelSpec
    safe: float | bool
    minimum: float
    maximum: float
    rate: float

    def limited(self, value: float | bool, last: float | bool, elapsed: float) -> float | bool:
        """套用上下限與變化率。"""
        if self.channel.kind is ChannelKind.DIGITAL:
            return bool(value)
        if self.channel.stops(value):
            return 0.0
        target = self._clamped(value)
        if self.channel.stops(last):
            return target  # 由端點逐步改變反而會先轉到端點
        # 由範圍外的安全值開始時，先到最近的端點，不可逐步經過不允許的範圍。
        start = self._clamped(last)
        if math.isinf(self.rate):
            return target
        step = self.rate * max(elapsed, 0.0)
        return self._clamped(min(max(target, start - step), start + step))

    def _clamped(self, value: float) -> float:
        return min(max(float(value), self.minimum), self.maximum)


class SafeOutputs:
    """一個裝置的安全管理。

    ``limits`` 列出要使用的每個輸出通道；沒有列出的輸出不能使用。裝置沒有看門狗時不能列出任何
    輸出，會丟出 ``WatchdogError``；只讀取輸入不受影響。``command_timeout`` 是啟用後
    兩次命令之間最長的秒數，超過就送出安全值並停用，須大於控制迴路的週期。

    可以由多個執行緒使用。``emergency_stop`` 立即擋下之後的命令，但要等進行中的讀寫完成才能
    送出安全值，因此最久約需兩個裝置的逾時時間。

    ``on_disabled`` 在輸出由啟用變成停用時以原因呼叫，早於送出安全值；呼叫時持有鎖，因此不可
    等待。同時使用多個裝置時，由 ``SafeOutputGroup`` 用來停用其他裝置。
    """

    on_disabled: Callable[[str], None] | None = None

    def __init__(
        self,
        device: Device,
        limits: Mapping[str, OutputLimit],
        *,
        command_timeout: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._device = device
        if not (
            is_number(command_timeout) and math.isfinite(command_timeout) and command_timeout > 0
        ):
            raise self._error(
                DeviceError, f"命令的時限「{command_timeout}」不合規定", "使用大於 0 的秒數"
            )
        if command_timeout > device.max_command_timeout:
            raise self._error(
                DeviceError,
                f"命令的時限 {command_timeout:g} 秒太長，"
                f"這個裝置的看門狗最長只能配合 {device.max_command_timeout:g} 秒",
                f"改成 {device.max_command_timeout:g} 秒以下；輸出的取樣週期也須在它的一半以內",
            )
        self.command_timeout = float(command_timeout)
        self._clock = clock
        available = self.available
        self._outputs = {
            name: self._checked(name, available.get(name), limit) for name, limit in limits.items()
        }
        if self._outputs:
            device.check_watchdog()
        self._safe = {name: output.safe for name, output in self._outputs.items()}
        self._lock = threading.RLock()
        self._state = OutputState.CLOSED
        # 緊急停止不等待鎖就設定，因此和 _state 分開。
        self._stopped = False
        self._requested = False  # 有 request_stop 還沒處理
        self._disabling: deque[str] = deque()  # request_disable 還沒處理的原因
        self._wake = threading.Event()  # 讓背景執行緒立即檢查
        self._confirmed = False
        self._touched = False  # 曾經連線成功，因此輸出可能不是安全值
        self._reason = ""
        self._last: dict[str, tuple[float | bool, float]] = {}
        self._commanded: float | None = None
        self._watching: tuple[threading.Thread, threading.Event] | None = None

    # 狀態

    @property
    def name(self) -> str:
        return self._device.name

    @property
    def state(self) -> OutputState:
        """緊急停止會一直保留到 ``reset``，關閉與重新連線都不會解除。"""
        if self._stopped or self._requested:
            return OutputState.STOPPED
        if self._disabling and self._state is OutputState.ENABLED:
            return OutputState.DISABLED
        return self._state

    @property
    def channels(self) -> Mapping[str, ChannelSpec]:
        """設定了限制、可以使用的輸出通道。"""
        return {name: output.channel for name, output in self._outputs.items()}

    @property
    def limits(self) -> Mapping[str, OutputLimit]:
        """實際使用的限制；省略的上下限已換成裝置的範圍。數位通道只有安全值。"""
        return {
            name: OutputLimit(output.safe)
            if output.channel.kind is ChannelKind.DIGITAL
            else OutputLimit(output.safe, output.minimum, output.maximum, output.rate)
            for name, output in self._outputs.items()
        }

    @property
    def available(self) -> Mapping[str, ChannelSpec]:
        """裝置的所有通道，包含輸入與沒有設定限制的輸出。"""
        return {channel.name: channel for channel in self._device.channels}

    @property
    def device_state(self) -> DeviceState:
        return self._device.state

    @property
    def safe_confirmed(self) -> bool:
        """裝置是否已確認收到安全值，且之後沒有送出其他命令。"""
        return self._confirmed

    @property
    def uncertain(self) -> bool:
        """應該已是安全值但還沒有確認，實際的輸出不明；關閉連線後仍然保留。"""
        return self._touched and not self._confirmed and self.state is not OutputState.ENABLED

    @property
    def reason(self) -> str:
        """最近一次停用輸出的原因；啟用後清除。"""
        return self._reason

    # 操作

    def connect(self, *inputs: str) -> Self:
        """連線並送出安全值；輸出保持關閉。``inputs`` 是要讀取的輸入通道。"""
        for channel in self._device.channels:
            if (
                channel.name in inputs
                and channel.direction is Direction.OUTPUT
                and channel.name not in self._outputs
            ):
                raise self._error(
                    ChannelError,
                    "是輸出，但沒有設定限制",
                    "在 limits 填入安全值與上下限",
                    channel.name,
                )
        with self._lock:
            fallback = Fallback(MappingProxyType(self._safe), self.command_timeout)
            self._device.connect(*inputs, *self._outputs, fallback=fallback)
            self._confirmed, self._touched = False, True
            try:
                self._device.write(self._safe)
            except BaseException as error:
                try:
                    self._device.close()
                except Exception as problem:
                    error.add_note(str(problem))
                raise
            self._confirmed = True
            self._state = OutputState.DISABLED
            self._reason = "連線後尚未啟用"
            atexit.register(self._at_exit)
            self._watching = self._start_watching()
            return self

    def enable(self) -> None:
        """允許輸出，只能由操作者明確要求。先再次送出安全值，確認裝置有回應。"""
        with self._lock:
            self._settle()
            if self._state is OutputState.CLOSED:
                raise self._error(DeviceStateError, "沒有連線，不能啟用輸出", "先連線")
            self._refuse_if_stopped()
            if self._state is OutputState.ENABLED:
                return
            error = self._send_safe()
            if error is not None:
                raise error
            self._refuse_if_stopped()  # 送出期間可能按下緊急停止
            now = self._clock()
            self._last = {name: (value, now) for name, value in self._safe.items()}
            self._commanded = None
            self._reason = ""
            self._state = OutputState.ENABLED

    def disable(self, reason: str = "操作者關閉輸出") -> None:
        """送出安全值並停用輸出。無法確認裝置收到時丟出 ``UnsafeStateError``。"""
        with self._lock:
            if self._state is OutputState.CLOSED:
                return
            self._raise_unconfirmed(self._trip(reason))

    def request_disable(self, reason: str) -> None:
        """和 ``disable`` 相同，但不等待，也不回報是否送達；輸出沒有啟用時不做任何事。

        之後的命令立即擋下；安全值的送出和 ``request_stop`` 相同。
        """
        self._disabling.append(reason)
        self._wake.set()

    def emergency_stop(self) -> bool:
        """立即擋下之後的命令並送出安全值；回傳裝置是否確認收到。

        任何狀態與執行緒都可以呼叫，不會丟出裝置的錯誤。回傳 False 時實際的輸出不明，須切斷
        動力；仍有連線時會在背景繼續重試。解除須先 ``reset`` 再 ``enable``。
        """
        self._stopped = True
        with self._lock:
            self._requested = False  # 由這裡一併處理；之後的要求仍會保留
            self._stopped = True  # 等待期間可能被 reset 解除
            if self._state is OutputState.CLOSED:
                self._reason = "緊急停止"
            else:
                self._trip("緊急停止")
            return self._confirmed

    def request_stop(self) -> None:
        """和 ``emergency_stop`` 相同，但不等待，供介面使用。

        之後的命令立即擋下；安全值由目前使用裝置的執行緒或背景執行緒送出，是否送達看
        ``safe_confirmed``。沒有連線時同樣保留到 ``reset``。
        """
        self._stopped = True
        self._requested = True
        self._wake.set()

    def reset(self) -> None:
        """解除緊急停止。輸出仍然關閉，須另外啟用。"""
        with self._lock:
            self._settle()
            self._stopped = False

    def write(self, values: Mapping[str, float | bool]) -> Mapping[str, float | bool] | None:
        """送出命令，回傳套用上下限與變化率後實際送出的值；輸出沒有啟用時不送出，回傳 None。

        超出上下限的命令停在上下限。NaN、無限大、型別不符或沒有設定限制的通道是錯誤，會停用
        輸出。變化率以兩次命令的間隔計算，因此還沒到達目標時，須繼續送出命令。
        """
        with self._lock:
            self.validate(values)
            try:
                if self.state is not OutputState.ENABLED:
                    return None
                if not values:
                    return MappingProxyType({})  # 沒有新的命令，不延長時限
                now = self._clock()
                sent = {
                    name: self._outputs[name].limited(value, *self._since(name, now))
                    for name, value in values.items()
                }
                self._confirmed = False
                self._device.write(sent)
            except BaseException as error:
                self._trip(reason_of(error))
                raise
            self._last.update({name: (value, now) for name, value in sent.items()})
            self._commanded = now
            return MappingProxyType(sent)

    def validate(self, values: Mapping[str, float | bool]) -> None:
        """檢查命令但不送出；不合規定時和 ``write`` 相同，停用輸出並丟出錯誤。"""
        with self._lock:
            self._settle()
            self._require_connection("寫入")
            self._expire()
            try:
                for name, value in values.items():
                    self._check_command(name, value)
            except BaseException as error:
                self._trip(reason_of(error))
                raise

    def read(self, *names: str) -> Reading:
        """讀取輸入；輸出關閉時也可以使用。任何錯誤都會停用輸出。"""
        with self._lock:
            self._settle()
            self._require_connection("讀取")
            try:
                return self._device.read(*names)
            except BaseException as error:
                self._trip(reason_of(error))
                raise

    def check(self) -> None:
        """太久沒有新的命令時停用輸出；還沒確認安全值時再試一次，已確認時維持裝置的看門狗。

        送出其他命令之後不維持看門狗，因此停止更新時裝置仍會自行回到安全值。

        連線期間由背景執行緒定期呼叫，不會丟出裝置的錯誤。
        """
        with self._lock:
            if self._state is OutputState.CLOSED:
                return
            self._settle()
            self._expire()
            if self._confirmed and self._outputs:
                try:
                    self._device.keep_alive()
                except Exception as error:
                    self._trip(reason_of(error))
            elif self._state is OutputState.DISABLED and not self._confirmed:
                self._send_safe()

    def close(self) -> None:
        """送出安全值並關閉連線；沒有連線時不做任何事。

        無論是否成功都會關閉。無法確認裝置收到安全值時丟出 ``UnsafeStateError``。
        """
        with self._lock:
            if self._state is OutputState.CLOSED:
                return
            closing: DeviceError | None = None
            try:
                error = self._trip("已關閉連線", attempts=CLOSE_ATTEMPTS)
            finally:
                self._state = OutputState.CLOSED
                watching, self._watching = self._watching, None
                if watching is not None:
                    watching[1].set()
                    self._wake.set()
                atexit.unregister(self._at_exit)
                try:
                    self._device.close()
                except DeviceError as problem:
                    closing = problem
        # 背景執行緒可能正在等待鎖，因此放開後才等它結束。
        if watching is not None:
            watching[0].join()
        self._raise_unconfirmed(error)
        if closing is not None:
            raise closing

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        try:
            self.close()
        except Exception as problem:
            if error is None:
                raise
            error.add_note(str(problem))  # 不蓋掉原本的錯誤

    # 內部；都在取得鎖之後呼叫

    def _settle(self) -> None:
        """緊急停止或停用還沒處理時，由目前取得鎖的執行緒先送出安全值。"""
        requested, self._requested = self._requested, False
        if requested:
            self._stopped = True  # 要求之後可能被進行中的 reset 解除
        if self._state is OutputState.CLOSED:
            if requested:
                self._reason = "緊急停止"
        elif requested or self._stopped and self._state is OutputState.ENABLED:
            self._trip("緊急停止")
        while self._disabling:
            reason = self._disabling.popleft()
            if self._state is OutputState.ENABLED:
                self._trip(reason)

    def _expire(self) -> None:
        if (
            self._state is OutputState.ENABLED
            and self._commanded is not None
            and self._clock() - self._commanded > self.command_timeout
        ):
            self._trip(f"超過 {self.command_timeout:g} 秒沒有新的命令")

    def _trip(self, reason: str, *, attempts: int = 1) -> Exception | None:
        """停用輸出並送出安全值；回傳送不出去的原因。"""
        enabled = self._state is OutputState.ENABLED
        if enabled or self._stopped:
            self._reason = "緊急停止" if self._stopped else reason
        self._state = OutputState.DISABLED
        if enabled and self.on_disabled is not None:
            self.on_disabled(self._reason)
        return self._send_safe(attempts)

    def _send_safe(self, attempts: int = 1) -> Exception | None:
        """安全值不受變化率限制，立即送出。"""
        self._confirmed = False
        problem: Exception | None = None
        for _ in range(attempts):
            try:
                self._device.write(self._safe)
            except DeviceTimeoutError as error:
                problem = error
            except Exception as error:  # 驅動的缺陷也不可妨礙後續的停用與關閉
                return error
            else:
                self._confirmed = True
                return None
        return problem

    def _since(self, name: str, now: float) -> tuple[float | bool, float]:
        """上次的值，以及計算變化率的間隔；間隔有上限，避免停頓很久後一次改變太多。"""
        value, before = self._last[name]
        return value, min(now - before, self.command_timeout)

    def _check_command(self, name: str, value: object) -> None:
        output = self._outputs.get(name)
        if output is None:
            raise self._error(
                ChannelError,
                "沒有設定輸出的限制",
                f"改用其中一個：{'、'.join(self._outputs) or '（沒有輸出通道）'}",
                name,
            )
        channel = output.channel
        problem = channel.problem(value)
        if problem is None:
            return
        if channel.kind is not ChannelKind.DIGITAL and is_number(value) and math.isfinite(value):
            return  # 只是超出範圍，由上下限處理
        raise self._error(ChannelError, *problem, name)

    def _require_connection(self, what: str) -> None:
        if self._state is OutputState.CLOSED:
            raise self._error(DeviceStateError, f"沒有連線，不能{what}", "先連線")

    def _refuse_if_stopped(self) -> None:
        if self._stopped:
            raise self._error(
                DeviceStateError, "已緊急停止，不能啟用輸出", "排除危險後先解除緊急停止，再啟用輸出"
            )

    def _raise_unconfirmed(self, error: Exception | None) -> None:
        if error is not None:
            raise self._error(
                UnsafeStateError,
                "無法確認裝置已收到安全值，實際的輸出不明",
                "先切斷設備的動力，再檢查接線與電源",
            ) from error

    def _checked(self, name: str, channel: ChannelSpec | None, limit: OutputLimit) -> _Output:
        if channel is None or channel.direction is not Direction.OUTPUT:
            reason = "不存在" if channel is None else f"是{channel.label}，不能設定輸出的限制"
            raise self._error(ChannelError, reason, "改用裝置的輸出通道", name)
        problem = channel.problem(limit.safe)
        if problem is not None:
            raise self._error(ChannelError, f"的安全值不合規定：{problem[0]}", problem[1], name)
        safe = channel.convert(limit.safe)
        given = (limit.minimum, limit.maximum, limit.rate)
        if channel.kind is ChannelKind.DIGITAL:
            if given != (None, None, None):
                raise self._error(
                    ChannelError, "是數位輸出，不能設定上下限或變化率", "只填入安全值", name
                )
            return _Output(channel, safe, 0.0, 1.0, math.inf)
        minimum = channel.minimum if limit.minimum is None else limit.minimum
        maximum = channel.maximum if limit.maximum is None else limit.maximum
        for what, value in (("下限", minimum), ("上限", maximum)):
            problem = channel.problem(value)
            if channel.stops(value):
                problem = "0 代表停止脈波", f"使用 {channel.minimum:g} s 以上的脈寬"
            if problem is not None:
                raise self._error(ChannelError, f"的{what}不合規定：{problem[0]}", problem[1], name)
        if minimum > maximum:
            raise self._error(ChannelError, "的下限大於上限", "交換下限與上限", name)
        if not (is_number(limit.rate) and limit.rate > 0):
            raise self._error(
                ChannelError,
                f"的變化率限制「{limit.rate}」不合規定",
                "填入每秒最多改變多少，須大於 0；確定不需要限制時填 math.inf",
                name,
            )
        return _Output(channel, safe, float(minimum), float(maximum), float(limit.rate))

    def _error(
        self, kind: type[DeviceError], reason: str, fix: str, channel: str | None = None
    ) -> DeviceError:
        return kind(reason, fix=fix, device=self._device.name, channel=channel)

    # 背景檢查

    def _start_watching(self) -> tuple[threading.Thread, threading.Event] | None:
        done = threading.Event()
        interval = min(self.command_timeout / 4, 0.1)

        def watch() -> None:
            while True:
                self._wake.wait(interval)
                self._wake.clear()
                if done.is_set():
                    return
                self.check()

        thread = threading.Thread(target=watch, name=f"安全管理：{self._device.name}", daemon=True)
        thread.start()
        return thread, done

    def _at_exit(self) -> None:
        """程式正常結束但沒有關閉時，仍送出安全值。"""
        self.close()


def reason_of(error: BaseException) -> str:
    """錯誤造成停用時，顯示給操作者的原因。"""
    if isinstance(error, DeviceError):
        return str(error).partition("\n")[0]
    return f"程式錯誤：{type(error).__name__}"
