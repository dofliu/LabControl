"""以預先設定的金鑰證明身分：兩端各出一個亂數，以 HMAC-SHA256 證明知道金鑰，不傳送金鑰。

規格見 ``docs/PROTOCOL.md``。證明身分之後，每個封包都附上識別碼（``Seal``）。只在連線時證明並不夠：
連線代碼可以猜到，用 UDP 時任何人都能以它送出要求。

內容沒有加密，因此仍只能用於受信任的網路。
"""

from __future__ import annotations

import hmac
import re
import secrets
import struct

from labcontrol.core.errors import LabControlError

NONCE_SIZE = 16
PROOF_SIZE = 32
TAG_SIZE = 8

MIN_KEY = 16
MAX_KEY = 64
"""SHA-256 一個區塊的長度；更長的金鑰須先縮短，韌體因此不必處理。"""

_CLIENT, _DEVICE, _SESSION = b"LabControl 1 client", b"LabControl 1 device", b"LabControl 1 session"


class KeyFormatError(LabControlError):
    """金鑰不合規定。訊息不含金鑰的內容。"""


class Key:
    """預先設定在兩端的金鑰。內容不會出現在 ``repr``、錯誤訊息或存檔中。"""

    __slots__ = ("_data",)

    def __init__(self, text: str) -> None:
        text = text.strip()  # 複製時常帶有換行
        if not re.fullmatch(r"[!-~]*", text):
            raise KeyFormatError(
                "金鑰含有空白、中文或其他不能使用的字元", fix="只使用英文字母、數字與半形符號"
            )
        if not MIN_KEY <= len(text) <= MAX_KEY:
            raise KeyFormatError(
                f"金鑰的長度是 {len(text)} 個字元", fix=f"使用 {MIN_KEY} 到 {MAX_KEY} 個字元"
            )
        self._data = text.encode("ascii")

    def __repr__(self) -> str:
        return "Key(…)"

    def __reduce__(self) -> object:
        raise TypeError("金鑰不可存檔")

    def client_proof(self, session: int, challenge: bytes, nonce: bytes) -> bytes:
        """電腦的證明。``challenge`` 是裝置的亂數，``nonce`` 是電腦的亂數。"""
        return self._digest(_CLIENT, session, challenge, nonce)

    def device_proof(self, session: int, challenge: bytes, nonce: bytes) -> bytes:
        return self._digest(_DEVICE, session, challenge, nonce)

    def seal(self, session: int, challenge: bytes, nonce: bytes) -> Seal:
        """這次連線的識別碼；每次連線的亂數不同，因此先前連線的封包不能使用。"""
        return Seal(self._digest(_SESSION, session, challenge, nonce))

    def _digest(self, purpose: bytes, session: int, challenge: bytes, nonce: bytes) -> bytes:
        message = purpose + struct.pack("<I", session) + challenge + nonce
        return hmac.digest(self._data, message, "sha256")


class Seal:
    """計算與檢查封包的識別碼。``data`` 是檢查碼以外的全部欄位。

    要求與回應的種類不同，因此不能把要求當成回應送回；重送由序號排除。
    """

    __slots__ = ("_key",)

    def __init__(self, key: bytes) -> None:
        self._key = key

    def __repr__(self) -> str:
        return "Seal(…)"

    def tag(self, data: bytes) -> bytes:
        return hmac.digest(self._key, data, "sha256")[:TAG_SIZE]

    def matches(self, data: bytes, tag: bytes) -> bool:
        return same(self.tag(data), tag)


def same(expected: bytes, given: bytes) -> bool:
    """比對的時間和內容無關，因此不能由時間逐一猜出內容。"""
    return hmac.compare_digest(expected, given)


def new_nonce() -> bytes:
    return secrets.token_bytes(NONCE_SIZE)


def new_key() -> str:
    """產生一個 32 個字元的隨機金鑰。"""
    return secrets.token_urlsafe(24)
