"""通訊協定的電腦端：一次送出一個要求，等待對應的回應。

和傳輸方式無關，序列埠與之後的網路都使用同一份程式。這裡沒有安全管理，因此只能由驅動使用，
模組與介面不可直接呼叫。
"""

from __future__ import annotations

import math
import secrets
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Protocol, TypeVar

from labcontrol.io.authentication import Key, Seal, new_nonce, same
from labcontrol.io.device import (
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceStateError,
)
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
    pack_items,
    pack_setup,
    pack_step,
    unpack_challenge,
    unpack_channel,
    unpack_proof,
    unpack_reading,
    unpack_results,
    unsealed,
)

HELLO_INTERVAL = 0.25
"""連線時每隔幾秒重送一次；有些控制板在開啟序列埠時會重置，開機期間收不到資料。"""

LAST_SEQUENCE = 0xFFFFFFFF

_LOST = bytes([RejectCode.SESSION])

T = TypeVar("T")


class Transport(Protocol):
    """傳送位元組的方法。連線中斷時丟出 ``OSError``。"""

    def send(self, data: bytes) -> None: ...

    def receive(self, timeout: float) -> bytes:
        """有資料就立即傳回；等待 ``timeout`` 秒仍沒有資料時傳回空的內容。"""
        ...


class ProtocolVersionError(DeviceError):
    """控制板的韌體和這個版本的 LabControl 使用不同的協定。"""


class IdentityError(DeviceError):
    """沒有證明身分：沒有金鑰、金鑰不同，或裝置沒有使用身分驗證。"""


class Client:
    """``timeout`` 是每個要求最長等待的秒數，逾時丟出 ``TimeoutError``。

    逾時的要求不會自動重送：無法得知裝置是否已經執行，由呼叫的一方決定。之後才到的回應
    因為序號不同而捨棄。

    有 ``key`` 時，``open`` 須和裝置互相證明知道金鑰，之後的每個封包都附上識別碼；裝置沒有使用
    身分驗證時拒絕連線。網路的驅動必須提供 ``key``。
    """

    def __init__(
        self,
        transport: Transport,
        *,
        timeout: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        nonce: Callable[[], int] = lambda: secrets.randbits(32),
        key: Key | None = None,
    ) -> None:
        self.timeout = timeout
        self._transport = transport
        self._clock = clock
        self._nonce = nonce
        self._key = key
        self._seal: Seal | None = None  # 證明身分之後才有
        self._decoder = Decoder(sealed=key is not None)
        self._session = 0  # 裝置不會使用 0，因此代表沒有連線
        self._sequence = 0

    @property
    def discarded(self) -> int:
        """收到幾個不正確的片段，包含開機時的文字；連線後持續增加代表線路有干擾。"""
        return self._decoder.discarded

    def open(self, timeout: float | None = None) -> Welcome:
        """建立連線。不會改變裝置的輸出，也不會影響裝置端的看門狗。"""
        self._session = 0
        self._sequence = 0
        self._seal = None
        deadline = self._clock() + (self.timeout if timeout is None else timeout)
        hello = Frame(MessageType.HELLO, 0, self._nonce())
        while True:
            now = self._clock()
            if now >= deadline:
                raise TimeoutError
            self._transport.send(encode(hello))
            reply = self._wait(hello, min(now + HELLO_INTERVAL, deadline))
            if reply is not None:
                break
        welcome = self._unpacked(Welcome.unpack, reply.payload)
        if reply.session == 0:
            raise self._bad_data("連線代碼是 0")
        self._session = reply.session
        if self._key is not None:
            try:
                self._seal = self._prove(self._key)
            except BaseException:
                self._session = 0  # 沒有證明身分，不可使用這個連線
                raise
        return welcome

    def _prove(self, key: Key) -> Seal:
        """互相證明知道金鑰。裝置也要證明，否則無法相信它回報已經回到安全值。"""
        challenge = self._unpacked(unpack_challenge, self._request(MessageType.CHALLENGE, b""))
        nonce = new_nonce()
        claim = nonce + key.client_proof(self._session, challenge, nonce)
        proof = self._unpacked(unpack_proof, self._request(MessageType.PROVE, claim))
        if not same(key.device_proof(self._session, challenge, nonce), proof):
            raise IdentityError(
                "裝置無法證明它知道金鑰，可能不是原本的裝置",
                fix="確認位址正確，且沒有其他裝置使用相同的位址",
            )
        return key.seal(self._session, challenge, nonce)

    def describe(self, index: int) -> ChannelSpec:
        """第 ``index`` 個通道的規格。"""
        return self._unpacked(unpack_channel, self._request(MessageType.DESCRIBE, bytes([index])))

    def setup(self, watchdog: float, channels: Mapping[int, float | bool]) -> None:
        """設定看門狗的秒數，以及選用的通道與安全值；輸入的安全值填 0。"""
        milliseconds = round(watchdog * 1000)
        if not 1 <= milliseconds <= 0xFFFF:
            raise DeviceError("看門狗的時間不合規定", fix="使用 0.001 到 65.535 秒")
        self._confirm(MessageType.SETUP, pack_setup(milliseconds, channels))

    def read(
        self, channels: Iterable[int], counters: Mapping[int, int] = MappingProxyType({})
    ) -> tuple[float, tuple[float, ...]]:
        """裝置的時間（秒）與讀值，順序和 ``channels`` 相同；數位是 0 或 1。

        ``counters`` 是計數通道的編號與下限；計數以整數傳送，沒有列出時會被當成單精度的數值。
        """
        indices = bytes(channels)
        lows = {i: counters[index] for i, index in enumerate(indices) if index in counters}
        payload = self._request(MessageType.READ, indices)
        microseconds, values = self._unpacked(
            lambda data: unpack_reading(data, len(indices), lows), payload
        )
        return microseconds / 1e6, values

    def write(self, values: Mapping[int, float | bool]) -> None:
        """一次套用這些輸出，並等待裝置確認。"""
        self._confirm(MessageType.WRITE, pack_items(values))

    def controller(self) -> ControllerInfo | None:
        """控制板上的控制器程式；沒有時傳回 None。"""
        payload = self._request(MessageType.CONTROLLER, b"")
        info = self._unpacked(ControllerInfo.unpack, payload)
        return info if info.outputs else None

    def reset_controller(self, id: int) -> None:
        """回到時刻 0 的狀態。控制板上不是識別碼為 ``id`` 的控制器時拒絕。"""
        self._confirm(MessageType.RESET, id.to_bytes(4, "little"))

    def step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        """計算第 ``number`` 步（重設後由 0 開始），傳回 ``outputs`` 個輸出。

        逾時後可以用相同的步數與輸入再呼叫一次：控制板已經算過時傳回同樣的結果，不會重算。
        """
        try:
            payload = pack_step(number, inputs)
        except OverflowError:
            payload = b""
        if not payload or not all(math.isfinite(value) for value in inputs):
            raise DeviceError(
                f"控制器第 {number} 步的輸入不是有限的數值，或超出單精度浮點數的範圍",
                fix="檢查受控體是否發散，或調整訊號的單位",
            )
        reply = self._request(MessageType.STEP, payload)
        return self._unpacked(lambda data: unpack_results(data, outputs), reply)

    # 內部

    def _confirm(self, kind: MessageType, payload: bytes) -> None:
        if self._request(kind, payload):
            raise self._bad_data("確認的回應不應該有內容")

    def _request(self, kind: MessageType, payload: bytes) -> bytes:
        if self._session == 0:
            raise DeviceStateError("還沒有建立連線", fix="先呼叫 open")
        if self._sequence == LAST_SEQUENCE:
            raise DeviceLostError("這次連線的序號已經用完", fix="關閉後再重新連線")
        self._sequence += 1
        request = Frame(kind, self._session, self._sequence, payload)
        deadline = self._clock() + self.timeout
        self._transport.send(encode(request, self._seal))
        reply = self._wait(request, deadline)
        if reply is None:
            raise TimeoutError
        return reply.payload

    def _wait(self, request: Frame, deadline: float) -> Frame | None:
        """等待這個要求的回應；其他正確的封包是先前要求的回應，直接捨棄。"""
        while (remaining := deadline - self._clock()) > 0:
            for frame in self._decoder.feed(self._transport.receive(remaining)):
                if frame.sequence != request.sequence:
                    continue
                if frame.version != VERSION:
                    raise ProtocolVersionError(
                        f"韌體使用第 {frame.version} 版的通訊協定，這個軟體使用第 {VERSION} 版",
                        fix="重新燒錄這個版本附帶的韌體"
                        if frame.version < VERSION
                        else "更新 LabControl，或重新燒錄這個版本附帶的韌體",
                    )
                greeting = request.type == MessageType.HELLO
                if not greeting and frame.session != request.session:
                    continue
                if self._seal is not None:
                    # 裝置重新開機後已經沒有識別碼；採用這個回應只會使連線中斷，不會使輸出改變。
                    lost = frame.type == MessageType.REJECT and frame.payload == _LOST
                    opened = frame if lost else unsealed(frame, self._seal)
                    if opened is None:
                        continue
                    frame = opened
                if frame.type == request.type | REPLY:
                    return frame
                if frame.type == MessageType.REJECT:
                    raise self._rejected(frame.payload, request.type)
        return None

    def _rejected(self, payload: bytes, request: int) -> DeviceError:
        try:
            code = RejectCode(payload[0])
            if len(payload) > 1 and code is not RejectCode.DEVICE:
                raise ValueError
        except (ValueError, IndexError):
            return self._bad_data("拒絕要求，但原因不明")
        if code is RejectCode.DEVICE:
            detail = payload[1:].decode(errors="replace")
            detail = "".join(c for c in detail if c.isprintable())
            return DeviceLostError(
                f"遠端節點無法使用它的裝置{f'（{detail}）' if detail else ''}",
                fix="查看節點的畫面，檢查接在那台電腦上的裝置與電源，再重新連線",
            )
        if code is RejectCode.SESSION:
            return DeviceLostError(
                "裝置不認得目前的連線，可能已經重新啟動，或由其他程式連線",
                fix="檢查電源，並關閉其他使用這個裝置的程式，再重新連線",
            )
        if code is RejectCode.IDENTITY:
            if self._key is None:
                return IdentityError(
                    "裝置要求身分驗證，但沒有提供金鑰", fix="在連線時提供裝置中設定的金鑰"
                )
            return IdentityError(
                "裝置不接受這個金鑰", fix="確認和裝置中設定的金鑰相同，包含大小寫，再重新連線"
            )
        if code is RejectCode.TYPE and request == MessageType.CHALLENGE:
            return IdentityError(
                "裝置沒有使用身分驗證，任何人都能控制它", fix="在裝置中設定金鑰後再連線"
            )
        if code is RejectCode.WATCHDOG:
            return DeviceStateError(
                "太久沒有收到命令，裝置的看門狗已經把輸出改為安全值",
                fix="確認電腦沒有停頓，再重新啟用輸出",
            )
        if code is RejectCode.CONFLICT:
            return DeviceError(
                "選用的通道共用控制板的同一個計時器，不能同時使用",
                fix="改用其他腳位；Uno 與 Nano 的 SERVO9、SERVO10 不能和 PWM9、PWM10 一起使用",
            )
        if code is RejectCode.CONTROLLER:
            return DeviceStateError(
                "控制板上沒有這個控制器的程式",
                fix="重新產生控制器程式，和韌體一起燒錄後再連線",
            )
        if code is RejectCode.RESULT:
            return DeviceStateError(
                "控制器的輸出變成無限大或不是數值，控制板已停止計算",
                fix="檢查控制器的參數與穩定性，重設後再執行",
            )
        return DeviceError(
            f"裝置拒絕要求：{code.label}", fix="確認韌體和軟體的版本相符；仍發生時回報問題"
        )

    def _unpacked(self, unpack: Callable[[bytes], T], payload: bytes) -> T:
        try:
            return unpack(payload)
        except PayloadError as error:
            raise self._bad_data(str(error)) from error

    @staticmethod
    def _bad_data(reason: str) -> DeviceDataError:
        return DeviceDataError(
            f"裝置傳回的資料不合規格：{reason}", fix="確認韌體和軟體的版本相符；仍發生時回報問題"
        )
