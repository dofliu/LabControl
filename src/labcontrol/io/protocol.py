"""電腦與控制板之間的通訊協定：封包格式與各種訊息的內容，不含傳輸。

規格見 ``docs/PROTOCOL.md``。韌體以 C++ 另外實作同一份規格，因此這裡的格式改變時，須同步修改
文件、韌體與 ``tests/data/protocol/`` 的對照資料，並提高 ``VERSION``。
"""

from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from types import MappingProxyType

import numpy as np

from labcontrol.core.errors import SpecError
from labcontrol.io.authentication import NONCE_SIZE, PROOF_SIZE, TAG_SIZE, Seal
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction

VERSION = 1
MAX_PAYLOAD = 128
"""內容最多幾個位元組。整個封包因此小於 254，COBS 固定只增加一個位元組。"""

MAX_INPUTS = (MAX_PAYLOAD - 4) // 4
"""控制器的輸入最多幾個數值；計算一步的要求另外含有步數。"""

MAX_OUTPUTS = MAX_PAYLOAD // 4

_HEADER = struct.Struct("<BBII")
_CHECK = struct.Struct("<I")
_ITEM = struct.Struct("<Bf")
_CONTROLLER = struct.Struct("<BBI")
_MAX_ENCODED = _HEADER.size + MAX_PAYLOAD + _CHECK.size + 1

_COUNT = 2**32  # 計數以 32 位元整數傳送，不使用單精度：超過 2^24 的整數會不準確

_KINDS = (
    ChannelKind.ANALOG,
    ChannelKind.DIGITAL,
    ChannelKind.PWM,
    ChannelKind.SERVO,
    ChannelKind.COUNTER,
)
_DIRECTIONS = (Direction.INPUT, Direction.OUTPUT)


class MessageType(IntEnum):
    """要求的代碼小於 0x80；回應是要求加上 0x80。"""

    HELLO = 0x01
    DESCRIBE = 0x02
    SETUP = 0x03
    READ = 0x04
    WRITE = 0x05
    CONTROLLER = 0x06
    RESET = 0x07
    STEP = 0x08
    CHALLENGE = 0x09
    PROVE = 0x0A
    REJECT = 0xFF


REPLY = 0x80


class RejectCode(IntEnum):
    VERSION = 1
    TYPE = 2
    SESSION = 3
    PAYLOAD = 4
    CHANNEL = 5
    VALUE = 6
    WATCHDOG = 7
    CONTROLLER = 8
    STEP = 9
    RESULT = 10
    CONFLICT = 11
    IDENTITY = 12
    DEVICE = 13

    @property
    def label(self) -> str:
        return {
            1: "協定版本不同",
            2: "不支援的要求",
            3: "不認得目前的連線",
            4: "內容的格式不符",
            5: "通道不存在、沒有選用，或方向不符",
            6: "數值超出範圍",
            7: "看門狗已動作，輸出停在安全值",
            8: "沒有控制器程式，或識別碼不同",
            9: "控制器還沒有重設，或步數不連續",
            10: "控制器的輸出不是有限的數值",
            11: "選用的通道共用硬體，不能同時使用",
            12: "沒有證明身分，或金鑰不同",
            13: "遠端節點無法使用它的裝置",
        }[self.value]


NODE = "node"
"""遠端節點在 ``Welcome.firmware`` 填入的開頭，用來和控制板區別。"""


class PayloadError(ValueError):
    """封包正確，但內容不符合這種訊息的格式。"""


@dataclass(frozen=True)
class Frame:
    """一個封包。``type`` 保留收到的整數，因為可能是不認得的代碼。

    收到的 ``payload`` 在證明身分之後還包含最後的識別碼，由 ``unsealed`` 移除。
    """

    type: int
    session: int
    sequence: int
    payload: bytes = b""
    version: int = VERSION


# 封包


def encode(frame: Frame, seal: Seal | None = None) -> bytes:
    """轉成要送出的位元組，前後都有分隔的 0。``seal`` 在內容之後加上識別碼。"""
    if len(frame.payload) > MAX_PAYLOAD:
        raise PayloadError(f"內容有 {len(frame.payload)} 個位元組，最多 {MAX_PAYLOAD} 個")
    body = _body(frame)
    if seal is not None:
        body += seal.tag(body)
    return b"\0" + _stuff(body + _CHECK.pack(zlib.crc32(body))) + b"\0"


def unsealed(frame: Frame, seal: Seal) -> Frame | None:
    """確認並移除識別碼；不正確時傳回 None。"""
    payload, tag = frame.payload[:-TAG_SIZE], frame.payload[-TAG_SIZE:]
    found = replace(frame, payload=payload)
    return found if seal.matches(_body(found), tag) else None


def _body(frame: Frame) -> bytes:
    """檢查碼以外的內容。"""
    return _HEADER.pack(frame.version, frame.type, frame.session, frame.sequence) + frame.payload


class Decoder:
    """由收到的位元組找出完整且正確的封包，可以任意分段輸入。

    不正確的片段直接捨棄並計入 ``discarded``，不嘗試修復。``sealed`` 表示內容可能多出識別碼。
    """

    def __init__(self, *, sealed: bool = False) -> None:
        self._limit = _MAX_ENCODED + (TAG_SIZE if sealed else 0)
        self.discarded = 0
        self._buffer = bytearray()
        self._overflow = False

    def feed(self, data: bytes) -> list[Frame]:
        frames = []
        for byte in data:
            if byte != 0:
                if len(self._buffer) < self._limit:
                    self._buffer.append(byte)
                else:  # 不可能是封包，略過到下一個分隔
                    self._overflow = True
                continue
            if self._buffer:
                frame = None if self._overflow else _parse(bytes(self._buffer))
                if frame is None:
                    self.discarded += 1
                else:
                    frames.append(frame)
            self._buffer.clear()
            self._overflow = False
        return frames


def _parse(data: bytes) -> Frame | None:
    body = _unstuff(data)
    if body is None or len(body) < _HEADER.size + _CHECK.size:
        return None
    body, check = body[: -_CHECK.size], body[-_CHECK.size :]
    if _CHECK.pack(zlib.crc32(body)) != check:
        return None
    version, kind, session, sequence = _HEADER.unpack_from(body)
    return Frame(kind, session, sequence, body[_HEADER.size :], version)


def _stuff(data: bytes) -> bytes:
    """COBS：以到下一個 0 的距離取代 0。``data`` 須短於 254 個位元組。"""
    return b"".join(bytes([len(part) + 1]) + part for part in data.split(b"\0"))


def _unstuff(data: bytes) -> bytes | None:
    parts = []
    position = 0
    while position < len(data):
        end = position + data[position]
        if end > len(data):
            return None
        parts.append(data[position + 1 : end])
        position = end
    return b"\0".join(parts)


# 內容


def single(value: float) -> float:
    """協定的數值是單精度；換成能代表它的最短十進位數，例如 3.3 不會變成 3.29999995。

    這個換算保持大小順序，因此讀值和範圍都換算後，仍不會超出範圍。
    """
    return float(str(np.float32(value)))


@dataclass(frozen=True)
class Welcome:
    """裝置的基本資料。"""

    channels: int
    board: str
    firmware: str

    def pack(self) -> bytes:
        return bytes([self.channels]) + _pack_text(self.board) + _pack_text(self.firmware)

    @classmethod
    def unpack(cls, payload: bytes) -> Welcome:
        if not payload:
            raise PayloadError("沒有內容")
        return cls(payload[0], *_unpack_texts(payload[1:], 2))


def pack_channel(channel: ChannelSpec) -> bytes:
    """通道的規格；數位通道的上下限填 0 與 1，計數填下限與「上限減下限」兩個整數。"""
    if channel.kind is ChannelKind.COUNTER:
        span = channel.maximum - channel.minimum
        if channel.minimum < -_COUNT // 2 or span >= _COUNT:
            raise PayloadError("計數的範圍超過 32 位元")
        limits = struct.pack("<iI", channel.minimum, span)
    elif channel.kind is ChannelKind.DIGITAL:
        limits = struct.pack("<ff", 0.0, 1.0)
    else:
        limits = struct.pack("<ff", channel.minimum, channel.maximum)
    kind = bytes([_KINDS.index(channel.kind), _DIRECTIONS.index(channel.direction)])
    return (
        kind
        + limits
        + b"".join(_pack_text(text) for text in (channel.name, channel.unit or "", channel.pin))
    )


def unpack_channel(payload: bytes) -> ChannelSpec:
    if len(payload) < 10:
        raise PayloadError("通道的資料不完整")
    kind, direction, minimum, maximum = struct.unpack_from("<BBff", payload)
    name, unit, pin = _unpack_texts(payload[10:], 3)
    if kind >= len(_KINDS) or direction >= len(_DIRECTIONS):
        raise PayloadError("不認得通道的種類或方向")
    limits = {}
    if _KINDS[kind] is ChannelKind.COUNTER:
        low, span = struct.unpack_from("<iI", payload, 2)
        limits = {"minimum": low, "maximum": low + span, "unit": unit}
    elif _KINDS[kind].ranged:
        limits = {"minimum": single(minimum), "maximum": single(maximum), "unit": unit}
    try:
        return ChannelSpec(name, _KINDS[kind], _DIRECTIONS[direction], pin=pin, **limits)
    except SpecError as error:
        raise PayloadError(error.reason) from error


def pack_items(values: Mapping[int, float]) -> bytes:
    """通道編號與數值。"""
    return b"".join(_ITEM.pack(index, value) for index, value in values.items())


def unpack_items(payload: bytes) -> dict[int, float]:
    if len(payload) % _ITEM.size:
        raise PayloadError("通道與數值的長度不符")
    items = list(_ITEM.iter_unpack(payload))
    values = dict(items)
    if len(values) != len(items):
        raise PayloadError("通道重複")
    return values


def pack_setup(watchdog: int, channels: Mapping[int, float]) -> bytes:
    """看門狗的毫秒數，以及選用的通道與安全值；輸入的安全值填 0。"""
    return struct.pack("<H", watchdog) + pack_items(channels)


def unpack_setup(payload: bytes) -> tuple[int, dict[int, float]]:
    if len(payload) < 2:
        raise PayloadError("沒有看門狗的時間")
    return struct.unpack_from("<H", payload)[0], unpack_items(payload[2:])


def pack_reading(
    microseconds: int, values: Iterable[float], counters: Container[int] = ()
) -> bytes:
    """裝置的時間與讀值，順序和要求的通道相同。``counters`` 是第幾個讀值是計數。"""
    return struct.pack("<Q", microseconds) + b"".join(
        struct.pack("<I", v % _COUNT) if i in counters else struct.pack("<f", v)
        for i, v in enumerate(values)
    )


def unpack_reading(
    payload: bytes, count: int, counters: Mapping[int, int] = MappingProxyType({})
) -> tuple[int, tuple[float, ...]]:
    """``counters`` 是第幾個讀值是計數，以及那個通道的下限；它決定最高的位元是否代表負數。"""
    if len(payload) != 8 + 4 * count:
        raise PayloadError("讀值的數量不符")
    formats = "".join("I" if i in counters else "f" for i in range(count))
    time, *values = struct.unpack(f"<Q{formats}", payload)
    for i, value in enumerate(values):
        if i in counters:
            values[i] = (value - counters[i]) % _COUNT + counters[i]
        elif math.isfinite(value):
            values[i] = single(value)
        else:
            raise PayloadError("讀值不是有限的數值")
    return time, tuple(values)


@dataclass(frozen=True)
class ControllerInfo:
    """控制板上的控制器程式；``id`` 由計算的內容決定，見 ``apps/controller_code.py``。"""

    inputs: int
    outputs: int
    id: int

    def pack(self) -> bytes:
        return _CONTROLLER.pack(self.inputs, self.outputs, self.id)

    @classmethod
    def unpack(cls, payload: bytes) -> ControllerInfo:
        if len(payload) != _CONTROLLER.size:
            raise PayloadError("控制器資料的長度不符")
        return cls(*_CONTROLLER.unpack(payload))


def unpack_challenge(payload: bytes) -> bytes:
    """裝置的亂數。"""
    if len(payload) != NONCE_SIZE:
        raise PayloadError("亂數的長度不符")
    return payload


def unpack_proof(payload: bytes) -> bytes:
    if len(payload) != PROOF_SIZE:
        raise PayloadError("證明的長度不符")
    return payload


def unpack_claim(payload: bytes) -> tuple[bytes, bytes]:
    """電腦的亂數與證明。"""
    return unpack_challenge(payload[:NONCE_SIZE]), unpack_proof(payload[NONCE_SIZE:])


def pack_step(number: int, inputs: Sequence[float]) -> bytes:
    """步數與各輸入。數值超出單精度的範圍時丟出 ``OverflowError``。"""
    return struct.pack(f"<I{len(inputs)}f", number, *inputs)


def unpack_step(payload: bytes, count: int) -> tuple[int, tuple[float, ...]]:
    if len(payload) != 4 + 4 * count:
        raise PayloadError("輸入的數量不符")
    number, *inputs = struct.unpack(f"<I{count}f", payload)
    return number, tuple(inputs)


def pack_results(outputs: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(outputs)}f", *outputs)


def unpack_results(payload: bytes, count: int) -> tuple[float, ...]:
    """控制器的輸出，保留單精度的實際值，才能和模擬比對。"""
    if len(payload) != 4 * count:
        raise PayloadError("輸出的數量不符")
    outputs = struct.unpack(f"<{count}f", payload)
    if not all(math.isfinite(value) for value in outputs):
        raise PayloadError("輸出不是有限的數值")
    return outputs


def _pack_text(text: str) -> bytes:
    data = text.encode()
    if len(data) > 255:
        raise PayloadError("文字太長")
    return bytes([len(data)]) + data


def _unpack_texts(data: bytes, count: int) -> list[str]:
    texts = []
    for _ in range(count):
        if not data or len(data) < 1 + data[0]:
            raise PayloadError("文字不完整")
        try:
            texts.append(data[1 : 1 + data[0]].decode())
        except UnicodeDecodeError as error:
            raise PayloadError("文字不是 UTF-8") from error
        data = data[1 + data[0] :]
    if data:
        raise PayloadError("內容太長")
    return texts
