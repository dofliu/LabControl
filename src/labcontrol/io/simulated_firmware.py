"""以 Python 模擬控制板的韌體，用來在沒有硬體時測試通訊協定與驅動。

它依照 ``docs/PROTOCOL.md`` 處理收到的位元組，是韌體行為的參考，不代表任何實際的板子，
也不能取代實機測試。
"""

from __future__ import annotations

import math
import secrets
import struct
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

from labcontrol.io.authentication import Key, Seal, new_nonce, same
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction
from labcontrol.io.protocol import (
    REPLY,
    VERSION,
    ControllerInfo,
    Decoder,
    Frame,
    MessageType,
    PayloadError,
    RejectCode,
    Welcome,
    encode,
    pack_channel,
    pack_reading,
    pack_results,
    unpack_claim,
    unpack_items,
    unpack_setup,
    unpack_step,
    unsealed,
)
from labcontrol.io.simulated import GENERIC_CHANNELS

MAX_READ = 30
"""一次最多讀取幾個通道，見 ``docs/PROTOCOL.md``。"""

Source = float | bool | Callable[[float], float | bool]


class SimulatedController(Protocol):
    """代替 ``controller.cpp`` 的內容。``step`` 傳回的數量須和 ``info`` 相同。"""

    info: ControllerInfo

    def reset(self) -> None: ...

    def step(self, inputs: Sequence[float]) -> Sequence[float]: ...


class _Refused(Exception):
    def __init__(self, code: RejectCode) -> None:
        super().__init__(code.label)
        self.code = code


class SimulatedFirmware:
    """一塊模擬的控制板。

    ``receive`` 收到位元組並傳回要送出的位元組；``poll`` 檢查看門狗，實際的韌體在主迴圈中
    持續執行。``inputs`` 以通道名稱設定輸入的實際值，或以開機後秒數為引數的函數；計數填入累計的
    整數，超過範圍時由另一端繼續。``outputs``
    是目前的輸出，還沒有驅動的腳位不在其中。

    有 ``key`` 時，新的連線證明身分之後才會取代先前的連線，在此之前的其他要求都拒絕。``receive`` 的
    ``local`` 代表資料來自 USB：不必證明身分，和網路分開解碼並分開配給連線代碼，但共用輸出；
    一次仍只有一個連線，後來的取代先前的。
    """

    def __init__(
        self,
        channels: Iterable[ChannelSpec] = GENERIC_CHANNELS,
        *,
        clock: Callable[[], float] = time.monotonic,
        salt: int | None = None,
        version: int = VERSION,
        controller: SimulatedController | None = None,
        conflict: Callable[[ChannelSpec, ChannelSpec], bool] = lambda a, b: False,
        key: Key | None = None,
    ) -> None:
        self.channels = tuple(channels)
        self.inputs: dict[str, Source] = {}
        self._clock = clock
        self._version = version
        self._controller = controller
        self._conflict = conflict  # 兩個不同腳位的通道是否共用硬體，因此不能同時使用
        self._key = key
        self.reset(salt)

    def reset(self, salt: int | None = None) -> None:
        """重新開機：忘記連線，所有腳位回到沒有驅動的狀態。

        ``salt`` 是連線代碼的起點。每次開機都必須不同，否則重新開機前的封包可能被當成有效。
        """
        self._decoder = Decoder(sealed=self._key is not None)
        self._local_decoder = Decoder()
        self._start = self._clock()
        self._token = secrets.randbits(32) if salt is None else salt
        # 來源是否須證明身分；以及電腦的亂數與配給的代碼
        self._offers: dict[bool, tuple[int, int]] = {}
        self._session = 0
        self._sequence = 0
        self._secured = False
        self._seal: Seal | None = None  # 目前連線的識別碼；沒有時是不必證明身分的連線
        self._offer_sequence = 0  # 以下用於還沒有證明身分的連線
        self._challenge: bytes | None = None
        self._selected: dict[int, float] = {}  # 選用的通道與安全值
        self._driven: dict[int, float] = {}
        self._parked: dict[int, float] = {}  # 先前的設定留下、停在安全值的輸出
        self._watchdog = 0.0
        self._written = 0.0
        self.tripped = False
        self._next: int | None = None  # 控制器下一步的步數；None 代表還沒有重設
        self._results: bytes | None = b""  # 上一步的輸出；None 代表輸出不正確

    @property
    def outputs(self) -> dict[str, float | bool]:
        return {
            self.channels[index].name: bool(value)
            if self.channels[index].kind is ChannelKind.DIGITAL
            else value
            for index, value in (self._parked | self._driven).items()
        }

    def poll(self) -> None:
        """輸出不是安全值，又太久沒有收到寫入時，全部改為安全值。"""
        unsafe = any(value != self._selected[index] for index, value in self._driven.items())
        if unsafe and self._clock() - self._written >= self._watchdog:
            self._park()
            self.tripped = True

    def receive(self, data: bytes, *, local: bool = False) -> bytes:
        self.poll()  # 先檢查：過期之後才到的寫入不可算數
        decoder = self._local_decoder if local else self._decoder
        key = None if local else self._key
        return b"".join(self._handle(frame, key) for frame in decoder.feed(data))

    def _handle(self, frame: Frame, key: Key | None) -> bytes:
        """``key`` 是這個來源須使用的金鑰；不必證明身分時是 None。"""
        seal: Seal | None = None
        secured = key is not None

        def reply(kind: int, payload: bytes, session: int = frame.session) -> bytes:
            return encode(Frame(kind, session, frame.sequence, payload, self._version), seal)

        if frame.type >= REPLY:
            return b""  # 不回應「回應」，避免兩端互相觸發
        if frame.version != self._version:
            return reply(MessageType.REJECT, bytes([RejectCode.VERSION]))
        if frame.type == MessageType.HELLO:
            return reply(MessageType.HELLO | REPLY, self._welcome(), self._offered(frame.sequence, secured))
        if key is not None and secured in self._offers:
            if frame.session == self._offers[secured][1]:
                return self._identify(key, frame, reply)
        if not self._recognized(frame.session, secured):
            return reply(MessageType.REJECT, bytes([RejectCode.SESSION]))
        if self._seal is not None:
            opened = unsealed(frame, self._seal)
            if opened is None:  # 不是由證明過身分的電腦送出；不可更新序號，否則之後的命令會被略過
                return b""
            frame, seal = opened, self._seal
        if frame.sequence <= self._sequence:
            return b""  # 重複或較晚到達的舊要求
        self._sequence = frame.sequence
        try:
            return reply(frame.type | REPLY, self._execute(frame.type, frame.payload))
        except _Refused as refused:
            return reply(MessageType.REJECT, bytes([refused.code]))
        except PayloadError:
            return reply(MessageType.REJECT, bytes([RejectCode.PAYLOAD]))

    # 連線

    def _welcome(self) -> bytes:
        return Welcome(len(self.channels), "模擬控制板", "simulated").pack()

    def _offered(self, nonce: int, secured: bool) -> int:
        """配給新的連線代碼；相同的亂數是重送，配給相同的代碼。"""
        if secured not in self._offers or self._offers[secured][0] != nonce:
            self._token = (self._token + 1) & 0xFFFFFFFF or 1
            self._offers[secured] = (nonce, self._token)
            if secured:
                self._offer_sequence, self._challenge = 0, None
        return self._offers[secured][1]

    def _identify(self, key: Key, frame: Frame, reply: Callable[[int, bytes], bytes]) -> bytes:
        """還沒有證明身分的連線。這裡的任何要求都不影響使用中的連線，直到證明成功。"""
        if frame.sequence <= self._offer_sequence:
            return b""
        self._offer_sequence = frame.sequence
        if frame.type == MessageType.CHALLENGE and not frame.payload:
            self._challenge = new_nonce()
            return reply(frame.type | REPLY, self._challenge)
        # 每個亂數只能嘗試一次，因此先前的證明不能重送，也不能對同一個亂數反覆嘗試。
        challenge, self._challenge = self._challenge, None
        if frame.type != MessageType.PROVE or challenge is None:
            return reply(MessageType.REJECT, bytes([RejectCode.IDENTITY]))
        try:
            nonce, proof = unpack_claim(frame.payload)
        except PayloadError:
            return reply(MessageType.REJECT, bytes([RejectCode.PAYLOAD]))
        if not same(key.client_proof(frame.session, challenge, nonce), proof):
            return reply(MessageType.REJECT, bytes([RejectCode.IDENTITY]))
        self._recognized(frame.session, True)
        self._sequence = frame.sequence
        self._seal = key.seal(frame.session, challenge, nonce)
        return reply(frame.type | REPLY, key.device_proof(frame.session, challenge, nonce))

    def _recognized(self, session: int, secured: bool) -> bool:
        """第一次使用新的代碼時才取代先前的連線，因此延遲的 HELLO 不會中斷使用中的連線。

        由 USB 建立的連線不能由網路使用，反過來也一樣。
        """
        if secured in self._offers and session == self._offers[secured][1]:
            self._session = session
            self._secured = secured
            self._sequence = 0
            self._seal = None  # 證明身分之後才設定
            del self._offers[secured]
            self._next, self._results = None, b""  # 不可接續其他程式留下的狀態
        return session == self._session and session != 0 and secured == self._secured

    # 要求

    def _execute(self, kind: int, payload: bytes) -> bytes:
        if kind == MessageType.DESCRIBE:
            if len(payload) != 1:
                raise PayloadError("需要一個通道編號")
            return pack_channel(self._channel(payload[0]))
        if kind == MessageType.SETUP:
            return self._setup(payload)
        if kind == MessageType.READ:
            if len(payload) > MAX_READ:  # 否則回應會超過封包的長度
                raise PayloadError("通道太多")
            now = self._clock() - self._start
            for index in payload:
                self._require(index, Direction.INPUT)
            counters = {
                i for i, n in enumerate(payload) if self.channels[n].kind is ChannelKind.COUNTER
            }
            values = [self._measure(index, now) for index in payload]
            return pack_reading(round(now * 1e6), values, counters)
        if kind == MessageType.WRITE:
            return self._write(payload)
        if kind == MessageType.CONTROLLER:
            if payload:
                raise PayloadError("不應該有內容")
            return self._controller_info.pack()
        if kind == MessageType.RESET:
            return self._reset_controller(payload)
        if kind == MessageType.STEP:
            return self._step_controller(payload)
        raise _Refused(RejectCode.TYPE)

    def _setup(self, payload: bytes) -> bytes:
        watchdog, selected = unpack_setup(payload)
        if watchdog == 0:
            raise _Refused(RejectCode.VALUE)
        checked: list[ChannelSpec] = []
        for index, safe in selected.items():
            channel = self._channel(index)
            for other in checked:
                if not set(other.pins).isdisjoint(channel.pins):
                    raise _Refused(RejectCode.CHANNEL)
                if self._conflict(other, channel):
                    raise _Refused(RejectCode.CONFLICT)
            checked.append(channel)
            if channel.direction is Direction.INPUT:
                if safe != 0:
                    raise _Refused(RejectCode.VALUE)
            else:
                self._check_value(channel, safe)
        # 先前的輸出停在原本的安全值；新的腳位等到第一次寫入才驅動。
        self._park()
        self._parked = {
            index: value
            for index, value in (self._parked | self._driven).items()
            if index in selected
            or not any(
                not set(c.pins).isdisjoint(self.channels[index].pins)
                or self._conflict(c, self.channels[index])
                for c in checked
            )
        }
        self._driven = {}
        self._selected = selected
        self._watchdog = watchdog / 1000
        self.tripped = False
        return b""

    def _write(self, payload: bytes) -> bytes:
        values = unpack_items(payload)
        if not values:
            raise PayloadError("沒有通道")
        for index, value in values.items():
            self._check_value(self._require(index, Direction.OUTPUT), value)
        if self.tripped:
            # 只有把全部輸出都確認為安全值，才能恢復接受命令。
            safe = all(value == self._selected[index] for index, value in values.items())
            if not (safe and values.keys() >= self._driven.keys()):
                raise _Refused(RejectCode.WATCHDOG)
            self.tripped = False
        self._driven.update(values)
        self._written = self._clock()
        return b""

    @property
    def _controller_info(self) -> ControllerInfo:
        return ControllerInfo(0, 0, 0) if self._controller is None else self._controller.info

    def _reset_controller(self, payload: bytes) -> bytes:
        if len(payload) != 4:
            raise PayloadError("需要控制器的識別碼")
        if (
            self._controller is None
            or int.from_bytes(payload, "little") != self._controller.info.id
        ):
            raise _Refused(RejectCode.CONTROLLER)
        self._controller.reset()
        self._next, self._results = 0, b""
        return b""

    def _step_controller(self, payload: bytes) -> bytes:
        number, inputs = unpack_step(payload, self._controller_info.inputs)
        if self._results is None:
            raise _Refused(RejectCode.RESULT)
        if self._next is None:
            raise _Refused(RejectCode.STEP)
        if number == self._next - 1:
            return self._results  # 重送：傳回原來的結果，不再計算一次
        if number != self._next:
            raise _Refused(RejectCode.STEP)
        if not all(math.isfinite(value) for value in inputs):
            raise _Refused(RejectCode.VALUE)
        assert self._controller is not None  # 重設時已確認
        outputs = [_single(value) for value in self._controller.step(inputs)]
        self._next += 1
        if not all(math.isfinite(value) for value in outputs):
            self._results = None  # 狀態可能已經不正確，須重設才能繼續
            raise _Refused(RejectCode.RESULT)
        self._results = pack_results(outputs)
        return self._results

    def _park(self) -> None:
        self._driven = {index: self._selected[index] for index in self._driven}

    def _channel(self, index: int) -> ChannelSpec:
        if index >= len(self.channels):
            raise _Refused(RejectCode.CHANNEL)
        return self.channels[index]

    def _require(self, index: int, direction: Direction) -> ChannelSpec:
        channel = self._channel(index)
        if index not in self._selected or channel.direction is not direction:
            raise _Refused(RejectCode.CHANNEL)
        return channel

    @staticmethod
    def _check_value(channel: ChannelSpec, value: float) -> None:
        if channel.kind is ChannelKind.DIGITAL:
            valid = value in (0.0, 1.0)
        else:  # NaN 的比較結果都是假，因此也會拒絕
            valid = _single(channel.minimum) <= value <= _single(channel.maximum)
            valid = valid or channel.stops(value)
        if not valid:
            raise _Refused(RejectCode.VALUE)

    def _measure(self, index: int, now: float) -> float:
        channel = self.channels[index]
        source = self.inputs.get(channel.name, 0.0)
        value = source(now) if callable(source) else source
        if channel.kind is ChannelKind.COUNTER:
            return channel.wrap(int(value))
        value = float(value)
        if channel.kind is ChannelKind.DIGITAL:
            return value
        return min(max(value, channel.minimum), channel.maximum)


def _single(value: float) -> float:
    """韌體以單精度儲存的值。"""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:  # 超出範圍時，單精度的運算結果是無限大
        return math.copysign(math.inf, value)


class Loopback:
    """把 ``Client`` 直接接到模擬的韌體，不經過序列埠。"""

    def __init__(
        self, firmware: SimulatedFirmware, *, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.firmware = firmware
        self._sleep = sleep
        self._incoming: deque[bytes] = deque()

    def send(self, data: bytes) -> None:
        self._incoming.append(self.firmware.receive(data))

    def receive(self, timeout: float) -> bytes:
        self.firmware.poll()
        if self._incoming:
            return self._incoming.popleft()
        self._sleep(timeout)
        return b""
