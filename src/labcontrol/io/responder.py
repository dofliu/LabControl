"""通訊協定的裝置端：連線代碼、序號與身分驗證，不含各種要求的內容。

規格見 ``docs/PROTOCOL.md``。模擬的韌體與遠端節點都使用這裡的規則；控制板的韌體以 C++ 另外實作，
並和模擬的韌體逐一比對。
"""

from __future__ import annotations

import secrets
from abc import ABC, abstractmethod
from collections.abc import Callable

from labcontrol.io.authentication import Key, Seal, new_nonce, same
from labcontrol.io.protocol import (
    REPLY,
    VERSION,
    Frame,
    MessageType,
    PayloadError,
    RejectCode,
    encode,
    unpack_claim,
    unsealed,
)


class Refused(Exception):
    """拒絕這個要求。``detail`` 是附在原因之後的文字，只用於 ``RejectCode.DEVICE``。"""

    def __init__(self, code: RejectCode, detail: bytes = b"") -> None:
        super().__init__(code.label)
        self.code = code
        self.detail = detail


class Unanswered(Exception):
    """不知道要求是否已經執行，因此不回應，讓電腦視為逾時。"""


class Responder(ABC):
    """處理一個封包並傳回要送出的位元組。

    有 ``key`` 時，新的連線證明身分之後才會取代先前的連線，在此之前的其他要求都拒絕。一次只有一個
    連線，後來的取代先前的。
    """

    _version = VERSION

    def _restart(self, salt: int | None = None) -> None:
        """忘記所有連線。``salt`` 是連線代碼的起點，每次都必須不同，否則先前的封包可能有效。"""
        self._token = secrets.randbits(32) if salt is None else salt
        # 來源是否須證明身分；以及電腦的亂數與配給的代碼
        self._offers: dict[bool, tuple[int, int]] = {}
        self._session = 0
        self._sequence = 0
        self._secured = False
        self._seal: Seal | None = None  # 目前連線的識別碼；沒有時是不必證明身分的連線
        self._offer_sequence = 0  # 以下用於還沒有證明身分的連線
        self._challenge: bytes | None = None

    @abstractmethod
    def _welcome(self) -> bytes:
        """``WELCOME`` 的內容。"""

    @abstractmethod
    def _execute(self, kind: int, payload: bytes) -> bytes:
        """執行要求並傳回回應的內容。"""

    @abstractmethod
    def _taken_over(self) -> None:
        """新的連線剛取代先前的連線。"""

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
            offered = self._offered(frame.sequence, secured)
            return reply(MessageType.HELLO | REPLY, self._welcome(), offered)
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
        except Refused as refused:
            return reply(MessageType.REJECT, bytes([refused.code]) + refused.detail)
        except PayloadError:
            return reply(MessageType.REJECT, bytes([RejectCode.PAYLOAD]))
        except Unanswered:
            return b""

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

        不必證明身分的來源（USB）建立的連線不能由網路使用，反過來也一樣。
        """
        if secured in self._offers and session == self._offers[secured][1]:
            self._session = session
            self._secured = secured
            self._sequence = 0
            self._seal = None  # 證明身分之後才設定
            del self._offers[secured]
            self._taken_over()
        return session == self._session and session != 0 and secured == self._secured
