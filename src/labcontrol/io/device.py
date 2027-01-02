"""硬體抽象層：通道的規格，以及所有驅動共用的連線、讀取、寫入與關閉。

驅動繼承 ``Device`` 並實作四個底線開頭的方法；狀態、數值檢查與錯誤的說明由基底類別負責，
因此每個驅動的行為一致。這一層只擋下裝置做不到的命令；是否允許輸出、使用者設定的上下限
與安全值屬於安全管理，模組與介面不可直接呼叫這裡的 ``write``。
"""

from __future__ import annotations

import contextlib
import math
import re
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from numbers import Real
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.units import is_si

if TYPE_CHECKING:
    from labcontrol.io.protocol import ControllerInfo


class DeviceError(LabControlError):
    """裝置的錯誤；``device`` 與 ``channel`` 指出是哪個裝置的哪個通道。"""

    def __init__(
        self, reason: str, *, fix: str, device: str | None = None, channel: str | None = None
    ) -> None:
        super().__init__(reason, fix=fix)
        self.device = device
        self.channel = channel

    def __str__(self) -> str:
        parts = []
        if self.device is not None:
            parts.append(f"裝置「{self.device}」")
        if self.channel is not None:
            parts.append(f"通道「{self.channel}」")
        where = "的".join(parts)
        return f"{where}{'：' if where else ''}{self.reason}\n修正方式：{self.fix}"


class DeviceStateError(DeviceError):
    """在目前的連線狀態不能做這個動作，例如沒有連線就讀取，或重複關閉。"""


class DeviceTimeoutError(DeviceError):
    """裝置沒有在時限內回應。連線仍保留，可以再試。"""


class DeviceLostError(DeviceError):
    """連線中斷。須先關閉，再重新連線。"""


class DeviceDataError(DeviceError):
    """裝置傳回的資料不完整或不合規格，不可使用。"""


class SampleLossError(DeviceDataError):
    """連續擷取時有取樣點遺失，例如裝置的緩衝區已滿。"""


class ChannelError(DeviceError):
    """選錯通道，或寫入通道不接受的值。"""


class WatchdogError(DeviceError):
    """裝置沒有說明看門狗，因此不能使用輸出。"""


class Direction(Enum):
    """以電腦的角度區分：輸入是讀取，輸出是寫入。"""

    INPUT = "input"
    OUTPUT = "output"

    @property
    def label(self) -> str:
        return "輸入" if self is Direction.INPUT else "輸出"


class ChannelKind(Enum):
    ANALOG = "analog"
    DIGITAL = "digital"
    PWM = "pwm"
    SERVO = "servo"
    COUNTER = "counter"

    @property
    def label(self) -> str:
        return {
            "analog": "類比",
            "digital": "數位",
            "pwm": "PWM",
            "servo": "伺服",
            "counter": "計數",
        }[self.value]

    @property
    def ranged(self) -> bool:
        """範圍由各通道指定；數位與 PWM 的範圍是固定的。"""
        return self in (ChannelKind.ANALOG, ChannelKind.SERVO, ChannelKind.COUNTER)


MAX_COUNT = 2**53
"""計數的大小不可超過這個值，否則模擬使用的倍精度無法準確表示每個整數。"""


@dataclass(frozen=True)
class ChannelSpec:
    """裝置的一個通道。

    類比通道須有範圍與 SI 單位；數位通道的值是布林；PWM 只能輸出，值是 0 到 1 的占空比。
    伺服也只能輸出，值是每個週期的脈寬（秒），須有範圍；範圍之外另外可以是 0，代表停止脈波。
    計數只能輸入，值是累計的整數；範圍是計數器的上下限，超過一端時由另一端繼續。
    同一支腳位可以有多種用途時，各列成一個通道並填相同的 ``pin``，一次只能選用其中一個；
    省略 ``pin`` 時，腳位就是通道名稱；使用多支腳位時以加號分開，例如編碼器的 ``D2+D3``。

    ``overrange`` 只用於類比輸入：滿刻度附近的雜訊與誤差會使正確的讀值略為超出範圍，超出不多於
    這個值時照原樣採用，不截斷；更多時視為錯誤的資料。省略時不允許超出。
    """

    name: str
    kind: ChannelKind
    direction: Direction
    minimum: float | None = None
    maximum: float | None = None
    unit: str | None = None
    pin: str = ""
    overrange: float = 0.0

    def __post_init__(self) -> None:
        def require(condition: bool, reason: str, fix: str) -> None:
            if not condition:
                raise SpecError(f"通道「{self.name}」{reason}", fix=fix)

        require(
            isinstance(self.name, str)
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.name) is not None,
            "的名稱不合規定",
            "以英文字母開頭，只含英文字母、數字與底線",
        )
        require(
            isinstance(self.kind, ChannelKind) and isinstance(self.direction, Direction),
            "的種類或方向型別不符",
            "使用 ChannelKind 與 Direction",
        )
        limits = (self.minimum, self.maximum)
        if self.kind is ChannelKind.ANALOG:
            require(
                all(is_number(x) and math.isfinite(x) for x in limits)
                and self.minimum < self.maximum,
                "的範圍不合規定",
                "填入 minimum 與 maximum，且 minimum 小於 maximum",
            )
            require(
                isinstance(self.unit, str) and bool(self.unit.strip()),
                "沒有單位",
                "填入 SI 單位，例如 V",
            )
        else:
            require(
                self.kind.ranged or limits == (None, None) and self.unit is None,
                "不能設定範圍或單位",
                "移除 minimum、maximum 與 unit；數位的值是布林，PWM 固定為 0 到 1",
            )
        require(
            is_number(self.overrange) and math.isfinite(self.overrange) and self.overrange >= 0,
            "可以超出的範圍不合規定",
            "在 overrange 填入 0 以上的數值",
        )
        require(
            not self.overrange
            or self.kind is ChannelKind.ANALOG
            and self.direction is Direction.INPUT,
            "不能超出範圍",
            "移除 overrange；只有類比輸入可以使用",
        )
        if self.kind is ChannelKind.PWM:
            require(self.direction is Direction.OUTPUT, "是 PWM，不能當作輸入", "改為輸出")
            object.__setattr__(self, "minimum", 0.0)
            object.__setattr__(self, "maximum", 1.0)
            object.__setattr__(self, "unit", "1")
        if self.kind is ChannelKind.SERVO:
            require(self.direction is Direction.OUTPUT, "是伺服，不能當作輸入", "改為輸出")
            require(
                all(is_number(x) and math.isfinite(x) for x in limits)
                and 0 < self.minimum < self.maximum,
                "的範圍不合規定",
                "填入最短與最長的脈寬，都大於 0，且 minimum 小於 maximum",
            )
            require(self.unit in (None, "s"), "的單位不是 s", "脈寬的單位使用 s")
            object.__setattr__(self, "unit", "s")
        if self.kind is ChannelKind.COUNTER:
            require(self.direction is Direction.INPUT, "是計數，不能當作輸出", "改為輸入")
            require(
                all(is_integer(x) and abs(x) <= MAX_COUNT for x in limits)
                and self.minimum <= 0 <= self.maximum
                and self.minimum < self.maximum,
                "的範圍不合規定",
                "填入計數器的最小與最大值，都是整數且範圍包含 0，例如 16 位元是 -32768 到 32767",
            )
            require(self.unit in (None, "1"), "是計數，不能有單位", "移除單位")
            object.__setattr__(self, "minimum", int(self.minimum))
            object.__setattr__(self, "maximum", int(self.maximum))
            object.__setattr__(self, "unit", "1")
        if not self.pin:
            object.__setattr__(self, "pin", self.name)

    @property
    def pins(self) -> tuple[str, ...]:
        """使用的每一支腳位；任何一支相同的兩個通道不能同時選用。"""
        return tuple(self.pin.split("+"))

    @property
    def label(self) -> str:
        """種類與方向，例如「類比輸入」。"""
        return f"{self.kind.label}{self.direction.label}"

    def check_units(self) -> None:
        """確認單位是 SI。會載入 pint，因此只在註冊驅動與測試時呼叫。"""
        if self.unit is not None and not is_si(self.unit):
            raise SpecError(
                f"通道「{self.name}」的單位「{self.unit}」不是 SI 單位",
                fix="改用 SI 單位，由驅動換算數值",
            )

    def problem(self, value: Any) -> tuple[str, str] | None:
        """這個值不能用於此通道時，回傳原因與修正方式。"""
        if self.kind is ChannelKind.DIGITAL:
            if isinstance(value, (bool, np.bool_)):
                return None
            return f"需要布林值，收到「{value!r}」", "使用 True 或 False"
        if not is_number(value):
            return f"需要一個數值，收到「{value!r}」", "使用單一數值"
        if not math.isfinite(value):
            return f"的值是 {float(value)}，不是有限的數值", "先找出計算發散或除以零的原因"
        if self.stops(value):
            return None
        if self.kind is ChannelKind.COUNTER:
            if not is_integer(value):
                return f"的值 {float(value):g} 不是整數", "計數使用整數"
            if not self.minimum <= value <= self.maximum:
                return (
                    f"的值 {int(value)} 超出範圍",
                    f"使用 {self.minimum} 到 {self.maximum}",
                )
            return None
        if not self.minimum - self.overrange <= value <= self.maximum + self.overrange:
            unit = "" if self.unit == "1" else f" {self.unit}"
            return (
                f"的值 {float(value):g}{unit} 超出範圍",
                f"使用 {self.minimum:g} 到 {self.maximum:g}{unit}"
                + ("，或以 0 停止脈波" if self.kind is ChannelKind.SERVO else ""),
            )
        return None

    def stops(self, value: float) -> bool:
        """這個值是否代表停止伺服的脈波；它在範圍之外，不可和脈寬一起比較或逐步改變。"""
        return self.kind is ChannelKind.SERVO and value == 0

    def wrap(self, count: float) -> float:
        """計數器累計到 ``count`` 時的讀值：超過一端時由另一端繼續。"""
        return (count - self.minimum) % (self.maximum - self.minimum + 1) + self.minimum

    def convert(self, value: Any) -> float | bool:
        """把檢查過的值轉成 Python 的標準型別；計數是 ``int``。"""
        if self.kind is ChannelKind.COUNTER:
            return int(value)
        return bool(value) if self.kind is ChannelKind.DIGITAL else float(value)


def is_number(value: object) -> bool:
    """單一的實數，不含布林；可能是 NaN 或無限大。"""
    return isinstance(value, Real) and not isinstance(value, bool)


def is_integer(value: object) -> bool:
    """單一的整數，可以是 3.0 這樣的浮點數。"""
    return is_number(value) and math.isfinite(value) and value == math.floor(value)


class DeviceState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    LOST = "lost"

    @property
    def label(self) -> str:
        return {"closed": "未連線", "open": "已連線", "lost": "連線中斷"}[self.value]


@dataclass(frozen=True)
class Reading:
    """一次讀取的結果。``time`` 是裝置端的時間（秒），裝置沒有提供時為 None。"""

    values: Mapping[str, float | bool]
    time: float | None = None


@dataclass(frozen=True)
class AcquisitionSpec:
    """裝置以自己的時脈連續取樣的能力。

    取樣率的單位是 Hz，``minimum_rate`` 與 ``maximum_rate`` 是每個通道的範圍。通道輪流使用同一個
    類比轉換器時，``total_rate`` 是全部通道合計的上限。``kinds`` 是可以連續取樣的通道種類。
    """

    minimum_rate: float
    maximum_rate: float
    total_rate: float | None = None
    kinds: frozenset[ChannelKind] = frozenset({ChannelKind.ANALOG})

    def __post_init__(self) -> None:
        rates = [self.minimum_rate, self.maximum_rate]
        if self.total_rate is not None:
            rates.append(self.total_rate)
        if not (
            all(is_number(r) and math.isfinite(r) and r > 0 for r in rates)
            and self.minimum_rate <= min(rates[1:])
        ):
            raise SpecError(
                "連續擷取的取樣率範圍不合規定",
                fix="填入大於 0 的頻率（Hz），minimum_rate 不超過其他兩個",
            )
        object.__setattr__(self, "kinds", frozenset(self.kinds))

    def highest_rate(self, channels: int) -> float:
        """同時擷取這麼多個通道時，每個通道最高的取樣率。"""
        if self.total_rate is None:
            return float(self.maximum_rate)
        return min(float(self.maximum_rate), self.total_rate / channels)


@dataclass(frozen=True)
class SampleBatch:
    """連續擷取時一次取回的資料，每個通道的筆數相同。

    ``first`` 是第一筆由開始擷取算起的編號（由 0 開始），必須來自裝置，不可由驅動計算收到幾筆，
    否則無法發現遺失。沒有新的資料時，``first`` 是下一筆的編號。``problem`` 由 ``Device.fetch``
    填入：這一批之後的資料不能使用的原因。
    """

    first: int
    values: Mapping[str, np.ndarray]
    problem: DeviceError | None = None

    def __len__(self) -> int:
        return min(map(len, self.values.values()), default=0)


@dataclass(frozen=True)
class Verification:
    """驅動通過實機測試的紀錄，依據是 ``docs/hw_tests/`` 的結果檔。"""

    day: date
    model: str
    tester: str


@dataclass(frozen=True)
class Fallback:
    """電腦停止控制時，裝置應該自行回到的狀態；由安全管理提供。

    ``values`` 是選用的每個輸出通道的安全值。``command_timeout`` 是電腦端兩次命令之間最長的秒數，
    裝置的看門狗須比它長，讓電腦先處理。
    """

    values: Mapping[str, float | bool]
    command_timeout: float


@dataclass(frozen=True)
class Watchdog:
    """電腦停止控制後，由裝置端自行送出安全值的機制。

    ``provider`` 說明由誰負責，例如「控制板的韌體」；會顯示給操作者。``max_command_timeout`` 是
    ``Fallback`` 的命令時限最長幾秒，由看門狗能設定的時間決定，確實沒有限制時填 ``math.inf``。
    ``margin`` 是超過命令時限後再等幾秒才動作，讓電腦先處理。
    """

    provider: str
    max_command_timeout: float
    margin: float = 0.0

    def __post_init__(self) -> None:
        def require(condition: bool, reason: str, fix: str) -> None:
            if not condition:
                raise SpecError(f"看門狗{reason}", fix=fix)

        require(
            isinstance(self.provider, str) and bool(self.provider.strip()),
            "沒有說明由誰負責",
            "在 provider 填入名稱，例如「控制板的韌體」",
        )
        require(
            is_number(self.max_command_timeout) and self.max_command_timeout > 0,
            f"的命令時限上限「{self.max_command_timeout}」不合規定",
            "填入大於 0 的秒數；確實沒有限制時填 math.inf",
        )
        require(
            is_number(self.margin) and math.isfinite(self.margin) and self.margin >= 0,
            f"多等待的時間「{self.margin}」不合規定",
            "填入 0 以上的秒數",
        )

    def describe(self, command_timeout: float | None = None) -> str:
        """動作的時間與負責者；沒有合用的命令時限時只說明規則。"""
        if command_timeout is None:
            extra = f"再過 {self.margin:g} 秒" if self.margin else ""
            when = f"超過命令時限{extra}"
        else:
            when = f"約 {command_timeout + self.margin:g} 秒"
        return f"電腦停止控制{when}後，由{self.provider}送出安全值"


class Device(ABC):
    """一個裝置。驅動實作 ``_open``、``_read``、``_write`` 與 ``_close``。

    驅動的規則：

    - ``_open`` 不可改變輸出；失敗時基底類別會呼叫 ``_close``，因此 ``_close`` 必須能處理
      只完成一半的連線。
    - ``fallback`` 是 None 代表沒有經過安全管理。會驅動實際硬體的驅動，此時必須拒絕選用輸出；
      裝置有看門狗時，須以 ``fallback`` 設定。
    - ``watchdog`` 說明電腦停止後由誰送出安全值。沒有填寫就視為沒有看門狗，只能讀取，不能
      選用輸出；只有模擬裝置不需要。同一種驅動的裝置可能不同時，在 ``__init__`` 依實際的裝置
      設定。連線時才發現看門狗沒有作用時，``_open`` 須丟出 ``DeviceError``。
    - 看門狗動作後不會自行恢復的裝置，另外實作 ``_keep_alive``：輸出已經是安全值而沒有新的命令時，
      由安全管理定期呼叫。會改變輸出的命令只能由 ``_write`` 延長看門狗的時間。
    - 讀寫的等待不可超過 ``self.timeout`` 秒；連線可以較久，例如等待控制板開機。
      逾時丟出 ``TimeoutError``，連線中斷丟出其他 ``OSError``，由基底類別換成有說明的錯誤；
      也可以直接丟出 ``DeviceError``。
    - 能以自己的時脈連續取樣的裝置填寫 ``acquisition``，並實作三個擷取的方法；沒有填寫時不能擷取。
    - 其他例外視為驅動的缺陷，原樣丟出，並把狀態改為連線中斷，因為無法確定裝置的情形。

    同一時間只有一個執行緒能使用裝置，另一個執行緒最多等待進行中的動作完成。
    """

    simulated: ClassVar[bool] = False
    verification: ClassVar[Verification | None] = None
    watchdog: Watchdog | None = None
    acquisition: AcquisitionSpec | None = None

    def __init__(self, name: str, channels: Iterable[ChannelSpec], *, timeout: float = 1.0) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SpecError("裝置沒有名稱", fix="填入 name")
        if not (is_number(timeout) and math.isfinite(timeout) and timeout > 0):
            raise DeviceError(
                f"逾時時間「{timeout}」不合規定", fix="使用大於 0 的秒數", device=name
            )
        self.name = name
        self.timeout = float(timeout)
        self.channels = tuple(channels)
        repeated = [n for n, count in Counter(c.name for c in self.channels).items() if count > 1]
        if repeated:
            raise SpecError(
                f"裝置「{name}」的通道名稱重複：{'、'.join(repeated)}", fix="使用不同的名稱"
            )
        self._available = {channel.name: channel for channel in self.channels}
        self._selected: dict[str, ChannelSpec] = {}
        self._state = DeviceState.CLOSED
        self._sampling: tuple[ChannelSpec, ...] = ()  # 正在連續擷取的通道
        self._next_sample = 0
        self._lock = threading.RLock()

    # 驅動實作的方法

    @abstractmethod
    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        """建立連線並設定選用的通道。"""

    @abstractmethod
    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        """讀取這些輸入通道，數值使用通道的單位。"""

    @abstractmethod
    def _write(self, values: Mapping[str, float | bool]) -> None:
        """一次送出這些輸出通道的值，並確認裝置收到。"""

    @abstractmethod
    def _close(self) -> None:
        """釋放資源。"""

    def _keep_alive(self) -> None:
        """重設裝置的看門狗，不改變輸出。看門狗動作後能自行恢復，或沒有看門狗時不需要實作。"""

    # 能連續擷取的裝置另外實作的方法。

    def _start_acquisition(self, channels: tuple[ChannelSpec, ...], rate: float) -> float:
        """由編號 0 開始取樣，傳回裝置實際使用的取樣率。"""
        raise self._no_acquisition()

    def _fetch(self, channels: tuple[ChannelSpec, ...]) -> SampleBatch:
        """取回裝置已經取得、還沒有取回的資料；不可等待新的資料，才不會耽誤安全值。"""
        raise self._no_acquisition()

    def _stop_acquisition(self) -> None:
        """停止取樣。必須能處理只完成一半的開始。"""
        raise self._no_acquisition()

    def _no_acquisition(self) -> DeviceError:
        return self._error(
            DeviceError, "不能以自己的時脈連續擷取", "改用支援連續擷取的裝置，或由模型逐點讀取"
        )

    # 能執行控制器程式的裝置另外實作的方法。計算控制器不可改變任何輸出。

    def _controller(self) -> ControllerInfo | None:
        """裝置上的控制器程式；沒有時傳回 None。"""
        raise self._no_controller()

    def _reset_controller(self, id: int) -> None:
        """回到時刻 0 的狀態；裝置上不是這個控制器時丟出 ``DeviceError``。"""
        raise self._no_controller()

    def _step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        """計算第 ``number`` 步；步數和上一步相同時傳回原來的結果，不可重算。"""
        raise self._no_controller()

    def _no_controller(self) -> DeviceError:
        return self._error(DeviceError, "不能執行控制器程式", "改用燒錄了控制器程式的控制板")

    # 使用者呼叫的方法

    @property
    def state(self) -> DeviceState:
        return self._state

    @property
    def selected(self) -> tuple[ChannelSpec, ...]:
        """目前連線所選用的通道。"""
        return tuple(self._selected.values())

    @classmethod
    def verification_label(cls) -> str:
        """介面與文件標示的驗證情形。"""
        if cls.simulated:
            return "模擬裝置"
        if cls.verification is None:
            return "尚未實機驗證"
        v = cls.verification
        return f"已實機驗證（{v.day.isoformat()}，{v.model}，{v.tester}）"

    @property
    def max_command_timeout(self) -> float:
        """``Fallback`` 的命令時限最長幾秒；安全管理會先檢查。"""
        watchdog = self.watchdog
        return watchdog.max_command_timeout if isinstance(watchdog, Watchdog) else math.inf

    def check_watchdog(self) -> None:
        """不能使用輸出時丟出 ``WatchdogError``；模擬裝置不會輸出到硬體，因此不需要看門狗。"""
        if not (self.simulated or isinstance(self.watchdog, Watchdog)):
            raise self._error(
                WatchdogError,
                "沒有看門狗，或驅動沒有說明，因此只能讀取，不能使用輸出："
                "電腦當機或斷線時，沒有人送出安全值",
                "移除模型的輸出模組後只讀取，或改用有看門狗的裝置；"
                "裝置確實有看門狗時，由驅動的開發者在 watchdog 說明",
            )

    def describe_watchdog(self, command_timeout: float | None = None) -> str:
        """介面標示的看門狗情形。"""
        if self.simulated:
            return "不需要，模擬裝置不會輸出到任何硬體"
        if not isinstance(self.watchdog, Watchdog):
            return "沒有，或驅動沒有說明；只能讀取，不能使用輸出"
        return self.watchdog.describe(command_timeout)

    def connect(self, *names: str, fallback: Fallback | None = None) -> Self:
        """連線並選用這些通道；沒有選用的通道不能讀寫。``fallback`` 由安全管理填入。"""
        with self._lock:
            if self._state is not DeviceState.CLOSED:
                lost = self._state is DeviceState.LOST
                raise self._error(
                    DeviceStateError,
                    "先前的連線已中斷，但還沒有關閉" if lost else "已經連線",
                    "先關閉再重新連線",
                )
            chosen = {name: self._find(name, self._available) for name in names}
            self._check_pins(chosen.values())
            if any(channel.direction is Direction.OUTPUT for channel in chosen.values()):
                self.check_watchdog()
            if fallback is not None:
                self._check_fallback(chosen.values(), fallback)
            try:
                self._run(lambda: self._open(tuple(chosen.values()), fallback), "連線")
            except BaseException:
                # 連線失敗的原因比清理時的錯誤重要。
                with contextlib.suppress(Exception):
                    self._close()
                self._state = DeviceState.CLOSED
                raise
            self._selected = chosen
            self._state = DeviceState.OPEN
            return self

    def read(self, *names: str) -> Reading:
        """讀取輸入通道；省略名稱時讀取所有選用的輸入。"""
        with self._lock:
            self._require_open("讀取")
            if self._sampling:
                raise self._error(
                    DeviceStateError, "正在連續擷取，不能逐點讀取", "先停止擷取，或使用擷取的資料"
                )
            if names:
                channels = tuple(self._pick(name, Direction.INPUT) for name in dict.fromkeys(names))
            else:
                channels = tuple(c for c in self.selected if c.direction is Direction.INPUT)
            reading = self._run(lambda: self._read(channels), "讀取")
            return self._checked(reading, channels)

    def write(self, values: Mapping[str, float | bool]) -> None:
        """寫入輸出通道。任何一個值不合規定時，全部不送出。

        發生逾時的時候，無法得知裝置是否已經套用。
        """
        with self._lock:
            self._require_open("寫入")
            accepted = {}
            for name, value in values.items():
                channel = self._pick(name, Direction.OUTPUT)
                problem = channel.problem(value)
                if problem is not None:
                    raise self._error(ChannelError, *problem, channel=name)
                accepted[name] = channel.convert(value)
            if accepted:
                self._run(lambda: self._write(MappingProxyType(accepted)), "寫入")

    def keep_alive(self) -> None:
        """輸出已經是安全值時延長看門狗的時間；只由安全管理呼叫，不可用來取代新的命令。"""
        with self._lock:
            self._require_open("重設看門狗")
            self._run(self._keep_alive, "重設看門狗")

    def acquisition_channels(self, *names: str) -> tuple[ChannelSpec, ...]:
        """確認這些選用的通道可以連續擷取並傳回規格；省略名稱時是所有選用的輸入。"""
        with self._lock:
            self._require_open("連續擷取")
            if self.acquisition is None:
                raise self._no_acquisition()
            if names:
                channels = tuple(self._pick(name, Direction.INPUT) for name in dict.fromkeys(names))
            else:
                channels = tuple(c for c in self.selected if c.direction is Direction.INPUT)
            if not channels:
                raise self._error(ChannelError, "沒有選用輸入通道，不能擷取", "連線時選用輸入通道")
            for channel in channels:
                if channel.kind not in self.acquisition.kinds:
                    raise self._error(
                        ChannelError,
                        f"是{channel.label}，這個裝置不能連續擷取",
                        "改用"
                        + "或".join(k.label for k in ChannelKind if k in self.acquisition.kinds),
                        channel.name,
                    )
            return channels

    def check_rate(self, rate: float, channels: int) -> None:
        """裝置不能以這個取樣率（Hz）擷取 ``channels`` 個通道時丟出錯誤；不需要連線。"""
        if self.acquisition is None:
            raise self._no_acquisition()
        lowest = self.acquisition.minimum_rate
        highest = self.acquisition.highest_rate(channels)
        if not (is_number(rate) and lowest <= rate <= highest):
            raise self._error(
                DeviceError,
                f"不能以取樣率「{rate}」Hz 擷取 {channels} 個通道",
                f"使用 {lowest:g} 到 {highest:g} Hz" if lowest <= highest else "減少通道的數量",
            )

    def start_acquisition(self, rate: float, *names: str) -> float:
        """裝置開始以自己的時脈取樣，傳回實際的取樣率（Hz）。一般使用 ``Acquisition``。

        裝置做不到的取樣率直接拒絕，不自動改成上限。擷取時仍可寫入輸出，但不能逐點讀取。
        """
        with self._lock:
            channels = self.acquisition_channels(*names)
            if self._sampling:
                raise self._error(DeviceStateError, "已經在連續擷取", "先停止目前的擷取")
            self.check_rate(rate, len(channels))
            try:
                actual = self._run(
                    lambda: self._start_acquisition(channels, float(rate)), "開始擷取"
                )
                if not (is_number(actual) and math.isfinite(actual) and actual > 0):
                    raise self._error(
                        DeviceDataError, f"傳回的取樣率「{actual}」不合規定", "回報驅動的問題"
                    )
            except BaseException:
                with contextlib.suppress(Exception):
                    self._stop_acquisition()
                raise
            self._sampling = channels
            self._next_sample = 0
            return float(actual)

    def fetch(self) -> SampleBatch:
        """取回新的資料，不等待。

        傳回的都緊接在上一批之後，並且檢查過。遺失或不正確時只傳回之前的部分，原因在 ``problem``。
        """
        with self._lock:
            self._require_open("取回資料")
            if not self._sampling:
                raise self._error(DeviceStateError, "沒有在連續擷取", "先開始擷取")
            batch = self._run(lambda: self._fetch(self._sampling), "取回資料")
            checked = self._checked_batch(batch, self._sampling)
            self._next_sample += len(checked)
            return checked

    def stop_acquisition(self) -> None:
        """停止取樣；沒有在擷取時沒有作用。還沒取回的資料會捨棄。"""
        with self._lock:
            if not self._sampling:
                return
            self._sampling = ()
            if self._state is DeviceState.OPEN:
                self._run(self._stop_acquisition, "停止擷取")

    def controller(self) -> ControllerInfo | None:
        """裝置上的控制器程式；沒有時傳回 None。"""
        with self._lock:
            self._require_open("查詢控制器")
            return self._run(self._controller, "查詢控制器")

    def reset_controller(self, id: int) -> None:
        """控制器回到時刻 0 的狀態，之後由第 0 步開始。"""
        with self._lock:
            self._require_open("重設控制器")
            self._run(lambda: self._reset_controller(id), "重設控制器")

    def step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        """由裝置計算控制器的一步，不會改變任何輸出通道。

        逾時後可以用相同的步數與輸入再呼叫一次，裝置不會重算。
        """
        with self._lock:
            self._require_open("計算控制器")
            return self._run(
                lambda: self._step_controller(number, inputs, outputs),
                f"計算控制器第 {number} 步",
            )

    def close(self) -> None:
        """關閉連線。無論是否成功，之後都視為未連線。

        不會改變輸出；關閉前送出安全值是安全管理的工作。
        """
        with self._lock:
            if self._state is DeviceState.CLOSED:
                raise self._error(DeviceStateError, "沒有連線，不能關閉", "只在連線後關閉一次")
            with contextlib.suppress(Exception):  # 無論如何都要關閉
                self.stop_acquisition()
            lost = self._state is DeviceState.LOST
            try:
                self._run(self._close, "關閉")
            except DeviceError:
                if not lost:  # 已經中斷的連線，關閉時出錯是預期中的事
                    raise
            finally:
                self._state = DeviceState.CLOSED
                self._selected = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        with self._lock:
            if self._state is DeviceState.CLOSED:
                return
            try:
                self.close()
            except DeviceError as problem:
                if error is None:
                    raise
                error.add_note(str(problem))  # 不蓋掉原本的錯誤

    # 內部

    def _error(
        self, kind: type[DeviceError], reason: str, fix: str, channel: str | None = None
    ) -> DeviceError:
        return kind(reason, fix=fix, device=self.name, channel=channel)

    def _run(self, action: Callable[[], Any], what: str) -> Any:
        """執行驅動的方法，把例外換成有說明的錯誤並更新狀態。"""
        try:
            return action()
        except DeviceError as error:
            if error.device is None:
                error.device = self.name
            if isinstance(error, DeviceLostError):
                self._state = DeviceState.LOST
            raise
        except TimeoutError as error:
            raise self._error(
                DeviceTimeoutError,
                f"{what}時，{self.timeout:g} 秒內沒有回應",
                "確認裝置已通電並接好；仍發生時加長逾時時間",
            ) from error
        except OSError as error:
            self._state = DeviceState.LOST
            detail = f"（{error}）" if str(error) else ""
            raise self._error(
                DeviceLostError,
                f"{what}時連線中斷{detail}",
                "檢查接線與電源，關閉後再重新連線",
            ) from error
        except BaseException:
            self._state = DeviceState.LOST
            raise

    def _require_open(self, what: str) -> None:
        if self._state is DeviceState.LOST:
            raise self._error(
                DeviceStateError, f"連線已中斷，不能{what}", "檢查接線與電源，關閉後再重新連線"
            )
        if self._state is DeviceState.CLOSED:
            raise self._error(DeviceStateError, f"沒有連線，不能{what}", "先連線")

    def _find(self, name: str, channels: Mapping[str, ChannelSpec]) -> ChannelSpec:
        try:
            return channels[name]
        except KeyError:
            raise self._error(
                ChannelError,
                f"沒有通道「{name}」",
                f"改用其中一個：{'、'.join(channels) or '（沒有通道）'}",
            ) from None

    def _pick(self, name: str, direction: Direction) -> ChannelSpec:
        channel = self._find(name, self._available)
        if name not in self._selected:
            raise self._error(ChannelError, "沒有選用", "連線時一併選用這個通道", channel=name)
        if channel.direction is not direction:
            verb = "讀取" if direction is Direction.INPUT else "寫入"
            raise self._error(
                ChannelError,
                f"是{channel.label}，不能{verb}",
                f"改用{direction.label}通道",
                channel=name,
            )
        return channel

    def _check_pins(self, channels: Iterable[ChannelSpec]) -> None:
        owners: dict[str, ChannelSpec] = {}
        for channel in channels:
            for pin in channel.pins:
                other = owners.setdefault(pin, channel)
                if other is not channel:
                    raise self._error(
                        ChannelError,
                        f"和通道「{other.name}」使用同一支腳位「{pin}」",
                        "只選用其中一個，或改接其他腳位",
                        channel=channel.name,
                    )

    def _check_fallback(self, channels: Iterable[ChannelSpec], fallback: Fallback) -> None:
        for channel in channels:
            if channel.direction is not Direction.OUTPUT:
                continue
            if channel.name not in fallback.values:
                raise self._error(
                    ChannelError, "沒有安全值", "在 Fallback 填入安全值", channel=channel.name
                )
            problem = channel.problem(fallback.values[channel.name])
            if problem is not None:
                raise self._error(
                    ChannelError, f"的安全值不合規定：{problem[0]}", problem[1], channel.name
                )

    def _checked(self, reading: Reading, channels: tuple[ChannelSpec, ...]) -> Reading:
        fix = "檢查接線是否受到干擾；持續發生時回報驅動的問題"
        values = {}
        for channel in channels:
            if channel.name not in reading.values:
                raise self._error(DeviceDataError, "沒有傳回資料", fix, channel=channel.name)
            value = reading.values[channel.name]
            problem = channel.problem(value)
            if problem is not None:
                raise self._error(
                    DeviceDataError, f"傳回的資料{problem[0]}", fix, channel=channel.name
                )
            values[channel.name] = channel.convert(value)
        time = reading.time
        if time is not None:
            if not (is_number(time) and math.isfinite(time)):
                raise self._error(DeviceDataError, f"傳回的時間「{time}」不是有限的數值", fix)
            time = float(time)
        return Reading(MappingProxyType(values), time)

    def _checked_batch(self, batch: SampleBatch, channels: tuple[ChannelSpec, ...]) -> SampleBatch:
        fix = "回報驅動的問題"
        arrays = {}
        for channel in channels:
            if channel.name not in batch.values:
                raise self._error(DeviceDataError, "沒有傳回資料", fix, channel.name)
            array = np.array(batch.values[channel.name])  # 驅動可能重複使用同一塊記憶體
            allowed = "b" if channel.kind is ChannelKind.DIGITAL else "iuf"
            if array.ndim != 1 or len(array) and array.dtype.kind not in allowed:
                raise self._error(DeviceDataError, "傳回的資料型別不符", fix, channel.name)
            arrays[channel.name] = array
        counts = {len(array) for array in arrays.values()}
        if len(counts) > 1:
            raise self._error(DeviceDataError, "各通道傳回的筆數不同", fix)
        count, expected, problem = counts.pop(), self._next_sample, batch.problem
        if not is_integer(batch.first) or batch.first < expected:
            raise self._error(DeviceDataError, f"傳回的取樣編號「{batch.first}」不合規定", fix)
        if batch.first > expected:
            count = 0
            problem = self._error(
                SampleLossError,
                f"第 {expected + 1} 筆到第 {int(batch.first)} 筆的取樣遺失",
                "降低取樣率或減少通道；仍發生時關閉其他占用電腦的程式，並檢查連線",
            )
        for channel in channels:
            array = arrays[channel.name][:count]
            wrong = np.flatnonzero(_unusable(channel, array))
            if len(wrong):  # 只保留到最早有問題的一筆之前
                count = int(wrong[0])
                reason, _ = channel.problem(array[count])
                problem = self._error(
                    DeviceDataError,
                    f"第 {expected + count + 1} 筆{reason}",
                    "檢查感測器的範圍與接線",
                    channel.name,
                )
        for name, array in arrays.items():
            arrays[name] = array[:count]
            arrays[name].flags.writeable = False
        return SampleBatch(expected, MappingProxyType(arrays), problem)


def _unusable(channel: ChannelSpec, array: np.ndarray) -> np.ndarray:
    """哪些值不能用於此通道；和 ``ChannelSpec.problem`` 的規則相同。"""
    if channel.kind is ChannelKind.DIGITAL:
        return np.zeros(len(array), dtype=bool)
    low, high = channel.minimum - channel.overrange, channel.maximum + channel.overrange
    wrong = ~((array >= low) & (array <= high))  # NaN 也是 True
    if channel.kind is ChannelKind.COUNTER:
        wrong |= array != np.floor(array)
    return wrong
