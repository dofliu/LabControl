"""Modbus TCP 驅動：讀取 PLC、變頻器與工業 I/O 模組的暫存器與線圈，只能讀取。

通道由使用者列出：裝置不會說明哪個暫存器是什麼，因此位址、型別、順序與倍率都依它的手冊填寫。

通訊協定自行實作，不使用 pymodbus，理由見 ``docs/ARCHITECTURE.md``；測試時和 pymodbus 的伺服器比對。
依據是 Modbus Application Protocol V1.1b3 與 Modbus Messaging on TCP/IP V1.0b。
只在本機的伺服器測試過，尚未實機驗證。
"""

from __future__ import annotations

import socket
import struct
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Conversion, conversion, entered_temperature
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Fallback,
    Reading,
)
from labcontrol.io.drivers import DeviceSetup, Driver, ListedChannel, Setting, Target
from labcontrol.io.network import CONNECT_TIMEOUT, TcpTransport, parse_address, try_each

PORT = 502
"""沒有填寫連接埠號碼時使用，是 IANA 指定給 Modbus 的號碼。"""

MAX_REGISTERS, MAX_BITS = 125, 2000
"""一個要求最多讀取的數量，由協定規定。"""

ADDRESSES = 65536


@dataclass(frozen=True)
class _Table:
    """裝置的四種資料之一。``function`` 是讀取它的功能碼。"""

    label: str
    function: int
    bits: bool


_TABLES: Mapping[str, _Table] = {
    "holding": _Table("保持暫存器", 3, False),
    "input": _Table("輸入暫存器", 4, False),
    "coil": _Table("線圈", 1, True),
    "discrete": _Table("離散輸入", 2, True),
}

# 名稱 → 顯示的文字與 struct 的格式（位元組由高到低）
_TYPES: Mapping[str, tuple[str, str]] = {
    "uint16": ("16 位元，沒有正負號（1 個暫存器）", "H"),
    "int16": ("16 位元，有正負號（1 個）", "h"),
    "uint32": ("32 位元，沒有正負號（2 個）", "I"),
    "int32": ("32 位元，有正負號（2 個）", "i"),
    "float32": ("32 位元浮點數（2 個）", "f"),
    "uint64": ("64 位元，沒有正負號（4 個）", "Q"),
    "int64": ("64 位元，有正負號（4 個）", "q"),
    "float64": ("64 位元浮點數（4 個）", "d"),
}

_ORDERS: Mapping[str, str] = {
    "abcd": "ABCD：高位的暫存器在前（最常見）",
    "cdab": "CDAB：低位的暫存器在前",
    "badc": "BADC：高位的暫存器在前，兩個位元組對調",
    "dcba": "DCBA：低位的暫存器在前，兩個位元組對調",
}


def decode(registers: bytes, type_: str, order: str) -> float | int:
    """把依序收到的暫存器內容還原成數值；``registers`` 是每個暫存器 2 個位元組。"""
    words = [registers[i : i + 2] for i in range(0, len(registers), 2)]
    if order in ("cdab", "dcba"):
        words.reverse()
    if order in ("badc", "dcba"):
        words = [word[::-1] for word in words]
    return struct.unpack(f">{_TYPES[type_][1]}", b"".join(words))[0]


# 通道的對應


@dataclass(frozen=True)
class _Point:
    """一個通道在裝置的哪裡，以及如何換成通道的值。"""

    spec: ChannelSpec
    table: str
    address: int
    size: int
    type: str
    order: str
    bit: int
    scale: float
    offset: float
    unit: Conversion | None

    @classmethod
    def of(cls, channel: ListedChannel) -> _Point:
        """由設定產生；內容有問題時丟出 ``ChannelError`` 或單位的錯誤。"""
        spec, settings = channel.spec, channel.settings

        def require(condition: bool, reason: str, fix: str) -> None:
            if not condition:
                raise ChannelError(reason, fix=fix)

        require(
            spec.direction is Direction.INPUT,
            "是輸出，但 Modbus 目前只能讀取",
            "改為輸入；需要輸出時，改用控制板等有看門狗的裝置",
        )
        table, type_, bit = _TABLES[settings["table"]], settings["type"], settings["bit"]
        address, unit = settings["address"], settings["unit"].strip()
        scale, offset = settings["scale"], settings["offset"]
        size = 1 if table.bits else struct.calcsize(f">{_TYPES[type_][1]}") // 2
        analog, digital = spec.kind is ChannelKind.ANALOG, spec.kind is ChannelKind.DIGITAL
        require(
            digital or not table.bits,
            f"是{spec.label}，但{table.label}只有 0 與 1",
            "把種類改為數位輸入，或改讀暫存器",
        )
        require(
            not digital or table.bits or type_ == "uint16",
            "是數位輸入，只能使用一個暫存器中的一個位元",
            "把資料型別改為 16 位元、沒有正負號，並填寫第幾個位元",
        )
        require(
            bit == 0 or digital and not table.bits,
            "不使用「第幾個位元」",
            "改為 0；只有由暫存器讀取的數位輸入可以使用",
        )
        require(
            not table.bits or type_ == "uint16" and settings["order"] == "abcd",
            f"讀取{table.label}時，不使用資料型別與順序",
            "改回 16 位元、沒有正負號與 ABCD",
        )
        require(
            analog or (scale, offset, unit) == (1.0, 0.0, ""),
            f"是{spec.label}，不能設定倍率、偏移與裝置的單位",
            "把倍率改為 1、偏移改為 0，並把裝置的單位留白",
        )
        require(scale != 0, "的倍率是 0，讀值永遠不變", "填入手冊中的倍率，例如 0.1")
        require(
            spec.kind is not ChannelKind.COUNTER or not type_.startswith("float"),
            "是計數，不能使用浮點數",
            "改用整數的資料型別，或把種類改為類比輸入",
        )
        require(
            address + size <= ADDRESSES,
            f"使用 {size} 個暫存器，超出最後的位址 {ADDRESSES - 1}",
            "檢查位址；須由 0 開始計算，不含 40001 這類編號的第一位數字",
        )
        found = conversion(unit, spec.unit, entered_temperature(unit)) if unit else None
        return cls(
            spec,
            settings["table"],
            address,
            size,
            type_,
            settings["order"],
            bit,
            scale,
            offset,
            found,
        )

    def value(self, raw: bytes | bool) -> float | int | bool:
        """``raw`` 是暫存器的內容，或一個線圈的狀態。"""
        if isinstance(raw, bool):
            return raw
        number = decode(raw, self.type, self.order)
        if self.spec.kind is ChannelKind.DIGITAL:
            return bool(number >> self.bit & 1)
        shown = " ".join(f"0x{raw[i : i + 2].hex().upper()}" for i in range(0, len(raw), 2))
        if self.spec.kind is ChannelKind.ANALOG:
            number = number * self.scale + self.offset
            if self.unit is not None:
                number = self.unit.apply(number)
        problem = self.spec.problem(number)  # 包含 NaN，有些裝置以此表示感測器故障
        if problem is not None:
            raise self._unusable(f"由內容（{shown}）換算後{problem[0]}")
        return number

    def _unusable(self, reason: str) -> DeviceDataError:
        return DeviceDataError(
            f"{reason}（{_TABLES[self.table].label} {self.address}）",
            fix="檢查感測器，以及裝置設定中的位址、資料型別、順序、倍率與範圍",
            channel=self.spec.name,
        )


@dataclass(frozen=True)
class _Request:
    """一次讀取的連續範圍，以及其中的通道。"""

    table: str
    start: int
    count: int
    points: tuple[_Point, ...]

    @property
    def text(self) -> str:
        last = self.start + self.count - 1
        where = f"{self.start}" if self.count == 1 else f"{self.start} 到 {last}"
        return f"{_TABLES[self.table].label} {where}"

    @property
    def channel(self) -> str | None:
        """只有一個通道時，直接指出是哪一個。"""
        return self.points[0].spec.name if len(self.points) == 1 else None

    @property
    def names(self) -> str:
        """有多個通道時，在說明中列出。"""
        if len(self.points) == 1:
            return ""
        names = [point.spec.name for point in self.points]
        more = f" 等 {len(names)} 個" if len(names) > 5 else ""
        return f"（通道 {'、'.join(names[:5])}{more}）"


def plan(points: Iterable[_Point], largest: int) -> tuple[_Request, ...]:
    """把通道分成最少的要求。

    只合併相連或重疊的位址，不讀取沒有列出的：裝置可能沒有那些位址而拒絕，有些暫存器也會在讀取後
    清除。一個數值的暫存器一定在同一個要求，否則可能一半是舊的、一半是新的。
    """
    found: list[_Request] = []
    for name, table in _TABLES.items():
        limit = min(largest * 16, MAX_BITS) if table.bits else largest
        group: list[_Point] = []
        start = end = 0
        for point in sorted((p for p in points if p.table == name), key=lambda p: p.address):
            last = max(end, point.address + point.size)
            if group and (point.address > end or last - start > limit):
                found.append(_Request(name, start, end - start, tuple(group)))
                group = []
            if not group:
                start, last = point.address, point.address + point.size
            group.append(point)
            end = last
        if group:
            found.append(_Request(name, start, end - start, tuple(group)))
    return tuple(found)


# 通訊


_REFUSALS: Mapping[int, tuple[str, str]] = {
    1: ("不支援這個功能", "改用另一種資料，例如把保持暫存器改為輸入暫存器"),
    2: (
        "沒有這個位址，或不能一次讀取這個範圍",
        "檢查位址，它由 0 開始，手冊的 40001 是保持暫存器 0；"
        "位址都正確時，減少裝置設定中「一次最多讀取」的數量",
    ),
    3: ("不接受這個數量", "減少裝置設定中「一次最多讀取」的數量"),
    4: ("發生內部錯誤", "檢查裝置的狀態與紀錄"),
    6: ("正在忙碌", "降低讀取的頻率後再試"),
    10: ("是閘道，但沒有通往這個站號的路徑", "檢查站號與閘道的設定"),
}


class _Link:
    """一次連線。依編號對應要求與回應，因此逾時之後才到的回應不會被當成下一個要求的。"""

    def __init__(self, transport: TcpTransport, unit_id: int) -> None:
        self._transport = transport
        self._unit_id = unit_id
        self._number = 0
        self._buffer = b""  # 還沒收完的回應；逾時後保留，之後才能由正確的位置繼續

    def close(self) -> None:
        self._transport.close()

    def read(self, request: _Request, deadline: float) -> bytes:
        """送出要求並傳回資料的部分。超過 ``deadline`` 時丟出 ``TimeoutError``。"""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        self._number = (self._number + 1) % 65536
        function = _TABLES[request.table].function
        pdu = struct.pack(">BHH", function, request.start, request.count)
        header = struct.pack(">HHHB", self._number, 0, len(pdu) + 1, self._unit_id)
        try:
            self._transport.send(header + pdu, remaining)
        except TimeoutError as error:  # 可能只送出一部分，之後的要求會錯位
            raise ConnectionResetError("無法送出要求") from error
        while True:
            number, unit_id, answer = self._next(deadline)
            if number == self._number:
                break
        if unit_id != self._unit_id:
            raise _malformed(request, f"來自站號 {unit_id}，不是 {self._unit_id}")
        if answer[0] == function | 0x80 and len(answer) == 2:
            raise _refused(request, answer[1])
        size = (request.count + 7) // 8 if _TABLES[request.table].bits else 2 * request.count
        if answer[0] != function:
            raise _malformed(request, f"的功能碼是 {answer[0]}，不是 {function}")
        if len(answer) != 2 + size or answer[1] != size:
            raise _malformed(request, f"有 {max(len(answer) - 2, 0)} 個位元組，應該是 {size} 個")
        return answer[2:]

    def _next(self, deadline: float) -> tuple[int, int, bytes]:
        """下一個完整的回應：編號、站號與內容（至少一個位元組）。"""
        while True:
            if len(self._buffer) >= 7:
                number, protocol, length, unit_id = struct.unpack(">HHHB", self._buffer[:7])
                if protocol != 0 or not 2 <= length <= 254:
                    raise DeviceLostError(
                        "傳回的資料不是 Modbus TCP 的格式",
                        fix="確認位址與連接埠號碼；裝置可能使用經由 TCP 傳送的 RTU，目前不支援",
                    )
                if len(self._buffer) >= 6 + length:
                    answer, self._buffer = self._buffer[7 : 6 + length], self._buffer[6 + length :]
                    return number, unit_id, answer
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            self._buffer += self._transport.receive(remaining)


def _malformed(request: _Request, reason: str) -> DeviceDataError:
    return DeviceDataError(
        f"讀取{request.text} 時，傳回的資料{reason}{request.names}",
        fix="檢查站號；仍發生時，裝置或閘道可能不完全符合 Modbus 的規格",
        channel=request.channel,
    )


def _refused(request: _Request, code: int) -> DeviceError:
    if code == 11:  # 閘道等不到後方的裝置
        return DeviceTimeoutError(
            f"讀取{request.text} 時，閘道後方的裝置沒有回應{request.names}",
            fix="檢查站號，以及閘道和裝置之間的接線與通訊速率",
            channel=request.channel,
        )
    reason, fix = _REFUSALS.get(code, ("沒有說明原因", "在裝置的手冊查詢這個例外碼"))
    return DeviceError(
        f"讀取{request.text} 時，裝置回報它{reason}（例外碼 {code}）{request.names}",
        fix=fix,
        channel=request.channel,
    )


# 裝置與驅動


class ModbusDevice(Device):
    """一個站號的裝置。由 ``ModbusTcpDriver`` 產生。"""

    def __init__(self, setup: DeviceSetup) -> None:
        super().__init__(
            setup.name, (channel.spec for channel in setup.channels), timeout=setup.timeout
        )
        self._address = setup.address.strip()
        self._unit_id: int = setup.settings["unit_id"]
        self._largest: int = setup.settings["largest"]
        self._points = {channel.spec.name: _Point.of(channel) for channel in setup.channels}
        self._plans: dict[tuple[ChannelSpec, ...], tuple[_Request, ...]] = {}
        self._link: _Link | None = None

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        """連線並讀取一次，因此位址與站號的錯誤在連線時就會發現。"""
        host, port = parse_address(self._address, PORT)
        try:
            transport = try_each(
                host,
                port,
                socket.SOCK_STREAM,
                lambda place, seconds: TcpTransport(place, self.timeout, seconds),
            )
        except OSError as error:
            raise _explained(self._address, port, error) from error
        self._link = _Link(transport, self._unit_id)
        try:
            self._read(channels)
        except ConnectionError as error:  # 連線數已滿的裝置，常在接受連線後立即關閉
            raise _explained(self._address, port, error) from error

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        """依序送出各個要求，合計不超過 ``timeout``。不同要求的數值不是同一時刻。"""
        if channels not in self._plans:
            self._plans[channels] = plan([self._points[c.name] for c in channels], self._largest)
        requests = self._plans[channels]
        deadline = time.monotonic() + self.timeout
        values = {}
        for index, request in enumerate(requests, 1):
            try:
                data = self._link.read(request, deadline)
            except TimeoutError as error:
                raise self._silent(request, index, len(requests)) from error
            for point in request.points:
                values[point.spec.name] = point.value(_part(request, point, data))
        return Reading(values)

    def _silent(self, request: _Request, index: int, total: int) -> DeviceTimeoutError:
        which = f"，這是 {total} 個要求中的第 {index} 個" if total > 1 else ""
        fix = "確認裝置正在執行且站號正確；有些裝置收到不符的站號時不會回應"
        if total > 1:
            fix += "。位址不相連時須分成多個要求，合計的時間較長，可以加長逾時時間"
        return DeviceTimeoutError(
            f"讀取{request.text} 時，{self.timeout:g} 秒內沒有回應{which}{request.names}",
            fix=fix,
            channel=request.channel,
        )

    def _write(self, values: Mapping[str, float | bool]) -> None:
        raise ChannelError("Modbus 目前只能讀取", fix="改用有看門狗的裝置")  # 沒有輸出通道

    def _close(self) -> None:
        link, self._link = self._link, None
        if link is not None:
            link.close()


def _part(request: _Request, point: _Point, data: bytes) -> bytes | bool:
    """一個通道在回應中的部分。線圈由第一個位元組的最低位開始。"""
    first = point.address - request.start
    if _TABLES[request.table].bits:
        return bool(data[first // 8] >> first % 8 & 1)
    return data[2 * first : 2 * (first + point.size)]


def _explained(address: str, port: int, error: OSError) -> DeviceError:
    """無法連線的原因。"""
    if isinstance(error, TimeoutError):
        return DeviceTimeoutError(
            f"「{address}」在 {CONNECT_TIMEOUT:g} 秒內沒有回應",
            fix="確認裝置已通電、和電腦在同一個網路且位址正確，並檢查防火牆",
        )
    if isinstance(error, ConnectionRefusedError):
        return DeviceError(
            f"「{address}」拒絕連線，連接埠號碼 {port} 沒有程式在使用",
            fix="確認號碼正確，並在裝置的設定開啟 Modbus TCP；它可能只接受特定的電腦或數量的連線",
        )
    if isinstance(error, ConnectionError):
        return DeviceLostError(
            f"連接「{address}」時對方中斷了連線（{error}）",
            fix="確認裝置沒有重新啟動；它可能只接受少數的連線，關閉其他使用它的程式後再試",
        )
    return DeviceError(f"無法連接「{address}」（{error}）", fix="檢查電腦的網路連線、位址與防火牆")


def _number(name: str, label: str, default: float, description: str) -> ParamSpec:
    return ParamSpec(name, label, default, unit="1", description=description)


def _whole(
    name: str, label: str, default: int, minimum: int, maximum: int, description: str
) -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        kind=ParamKind.INTEGER,
        minimum=minimum,
        maximum=maximum,
        description=description,
    )


def _choice(name: str, label: str, choices: Mapping[str, str], description: str) -> ParamSpec:
    return ParamSpec(
        name,
        label,
        next(iter(choices)),
        kind=ParamKind.CHOICE,
        choices=choices,
        description=description,
    )


class ModbusTcpDriver(Driver):
    type_id = "labcontrol.modbus_tcp"
    name = "Modbus TCP（只能讀取）"
    device = ModbusDevice
    settings = (
        Setting(
            _whole(
                "unit_id",
                "站號",
                1,
                0,
                255,
                "直接以網路連接的裝置通常是 1 或 255；閘道依後方的裝置",
            )
        ),
        Setting(
            _whole(
                "largest",
                "一次最多讀取",
                MAX_REGISTERS,
                4,
                MAX_REGISTERS,
                "一個要求最多幾個暫存器；裝置的手冊有較小的限制時才需要修改",
            )
        ),
    )
    channel_settings = (
        Setting(
            _choice(
                "table",
                "資料的種類",
                {name: table.label for name, table in _TABLES.items()},
                "手冊的編號 4xxxx 是保持暫存器，3xxxx 是輸入暫存器，0xxxx 是線圈，1xxxx 是離散輸入",
            )
        ),
        Setting(
            _whole(
                "address",
                "位址",
                0,
                0,
                ADDRESSES - 1,
                "由 0 開始；手冊寫 40001 時是保持暫存器 0，寫 40101 時是 100",
            ),
            required=True,
        ),
        Setting(
            _choice(
                "type",
                "資料型別",
                {name: label for name, (label, _) in _TYPES.items()},
                "線圈與離散輸入不使用",
            )
        ),
        Setting(_choice("order", "順序", _ORDERS, "讀值大小明顯不合理時，試著改用 CDAB")),
        Setting(
            _whole("bit", "第幾個位元", 0, 0, 15, "由暫存器讀取數位輸入時使用；0 是最低的位元")
        ),
        Setting(_number("scale", "倍率", 1.0, "讀到的數字乘上它，例如 253 代表 25.3 時填 0.1")),
        Setting(_number("offset", "偏移", 0.0, "乘上倍率之後再加上它，使用裝置的單位")),
        Setting(
            ParamSpec(
                "unit",
                "裝置的單位",
                "",
                kind=ParamKind.TEXT,
                description="和通道不同時填寫，例如 degC，由程式換算",
            )
        ),
    )
    example = "192.168.1.30"
    searchable = False

    def targets(self) -> tuple[Target, ...]:
        return ()

    def check_address(self, address: str) -> None:
        parse_address(address, PORT)

    def check_channel(self, channel: ListedChannel) -> None:
        _Point.of(channel)

    def _create(self, setup: DeviceSetup) -> ModbusDevice:
        return ModbusDevice(setup)
