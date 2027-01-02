"""網路驅動：以 TCP 或 UDP 連接使用 LabControl 通訊協定的控制板。

兩者都必須提供金鑰，因為能連到控制板的任何程式都能送出要求（``docs/PROTOCOL.md`` 第 9 節）。
內容沒有加密，只能用於受信任的網路。只以本機連線，和在電腦上執行的韌體測試過，尚未實機驗證。
"""

from __future__ import annotations

import errno
import ipaddress
import re
import socket
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from labcontrol.core.errors import SpecError
from labcontrol.io.authentication import Key
from labcontrol.io.board import BoardDevice, ClosableTransport, Link, refuse_bad_channels
from labcontrol.io.client import Client
from labcontrol.io.device import ChannelSpec, DeviceError, DeviceLostError, DeviceTimeoutError
from labcontrol.io.drivers import DeviceSetup, Driver, Secret, Target
from labcontrol.io.protocol import Welcome

DEFAULT_PORT = 28500
"""沒有填寫連接埠號碼時使用；IANA 沒有指定給其他用途（2027-01-02 查詢）。"""

CONNECT_TIMEOUT = 5.0
"""連線最長等待幾秒，包含查詢主機名稱與證明身分。"""

FIRST_ATTEMPT = 0.25
"""連線期間第一次等待幾秒就重送，之後每次加倍，最長是裝置的逾時時間。"""

Address = tuple[socket.AddressFamily, tuple]


# 位址


def parse_address(text: str, default: int = DEFAULT_PORT) -> tuple[str, int]:
    """把 ``主機``、``主機:號碼`` 或 ``[IPv6]:號碼`` 分成主機與連接埠號碼。

    ``default`` 是沒有填寫號碼時使用的號碼。
    """
    example = f"填入 IP 位址或主機名稱，例如 192.168.1.50；號碼不同時寫成 192.168.1.50:{default}"

    def wrong(reason: str, fix: str = example) -> DeviceError:
        return DeviceError(f"位址「{text}」{reason}", fix=fix)

    found = text.strip()
    if "/" in found or "@" in found:
        raise wrong("不可包含通訊方式、路徑或帳號")
    bracketed = re.fullmatch(r"\[([^\[\]]*)\](?::(.*))?", found)
    if bracketed:
        host, number = bracketed.groups()
        if _ip(host) is None or ":" not in host:
            raise wrong("的方括號內不是 IPv6 位址")
    elif found.count(":") > 1:
        host, number = found, None
        if _ip(host) is None:
            raise wrong("不合規定", f"IPv6 位址加上號碼時使用方括號，例如 [fd00::1]:{default}")
    else:
        host, colon, rest = found.partition(":")
        number = rest if colon else None
    port = default
    if number is not None:
        if not re.fullmatch(r"[0-9]{1,5}", number) or not 1 <= int(number) <= 65535:
            raise wrong("的連接埠號碼不合規定", f"使用 1 到 65535 的整數，例如 192.168.1.50:{default}")
        port = int(number)
    ip = _ip(host)
    if ip is None:
        labels = host.removesuffix(".").split(".")
        # 最後一段是數字的不可能是主機名稱；作業系統會把 192.168.5 解讀成 192.168.0.5。
        valid = len(host) <= 253 and not labels[-1].isdigit()
        if not (valid and all(re.fullmatch(r"[A-Za-z0-9_-]{1,63}", label) for label in labels)):
            raise wrong("不是正確的 IP 位址或主機名稱")
    elif ip.is_multicast or ip.is_unspecified or ip == ipaddress.IPv4Address("255.255.255.255"):
        raise wrong("不是單一裝置的位址")
    return host, port


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def resolve(host: str, port: int, kind: socket.SocketKind, timeout: float) -> list[Address]:
    """查詢主機的全部位址。作業系統的查詢沒有時限，因此在另一個執行緒進行，太久就不再等待。"""
    answer: list[Address] = []
    failure: list[Exception] = []

    def look_up() -> None:
        try:
            for family, _, _, _, place in socket.getaddrinfo(host, port, type=kind):
                answer.append((family, place))
        except (OSError, UnicodeError) as error:
            failure.append(error)

    thread = threading.Thread(target=look_up, name="查詢主機名稱", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise DeviceTimeoutError(
            f"查詢主機「{host}」的位址時，{timeout:g} 秒內沒有結果",
            fix="檢查電腦的網路連線，或直接使用 IP 位址",
        )
    if failure or not answer:
        detail = f"（{failure[0]}）" if failure else ""
        raise DeviceError(
            f"找不到主機「{host}」{detail}",
            fix="檢查名稱與網路連線，或直接使用 IP 位址",
        )
    return answer


# 傳輸


class SocketTransport(ABC):
    """連到一個位址的 socket。``timeout`` 是送出一個要求最長等待的秒數。"""

    kind: ClassVar[socket.SocketKind]

    def __init__(self, address: Address, timeout: float, connect_timeout: float) -> None:
        family, place = address
        self._timeout = timeout
        self._socket = socket.socket(family, self.kind)
        try:
            self._socket.settimeout(connect_timeout)
            self._socket.connect(place)
        except BaseException:
            self._socket.close()
            raise

    def _wait_at_most(self, seconds: float) -> None:
        self._socket.settimeout(max(seconds, 0.001))  # 0 的意義是完全不等待

    @abstractmethod
    def send(self, data: bytes) -> None: ...

    @abstractmethod
    def _next(self) -> bytes: ...

    def receive(self, timeout: float) -> bytes:
        self._wait_at_most(timeout)
        try:
            return self._next()
        except TimeoutError as error:
            if error.errno == errno.ETIMEDOUT:  # 作業系統已經放棄這個連線，不是這次等待太久
                raise ConnectionResetError(*error.args) from error
            return b""

    def close(self) -> None:
        self._socket.close()


class TcpTransport(SocketTransport):
    """位元組依序到達，可能合併或分段，由封包的分隔符號還原。"""

    kind = socket.SOCK_STREAM

    def __init__(self, address: Address, timeout: float, connect_timeout: float) -> None:
        super().__init__(address, timeout, connect_timeout)
        # 否則作業系統會把很短的要求留著，等待前一個要求的確認。
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, data: bytes, timeout: float | None = None) -> None:
        self._wait_at_most(self._timeout if timeout is None else timeout)
        try:
            self._socket.sendall(data)  # 逾時而只送出一部分時，檢查碼不符，控制板會捨棄
        except TimeoutError as error:
            if error.errno == errno.ETIMEDOUT:
                raise ConnectionResetError(*error.args) from error
            raise

    def _next(self) -> bytes:
        data = self._socket.recv(4096)
        if not data:
            raise ConnectionResetError("對方關閉了連線")
        return data


class UdpTransport(SocketTransport):
    """每個要求是一個資料包，可能遺失、重複或亂序。

    socket 固定對方的位址，因此作業系統會捨棄其他來源的資料包。
    """

    kind = socket.SOCK_DGRAM

    def send(self, data: bytes) -> None:
        self._wait_at_most(self._timeout)
        self._socket.send(data)

    def _next(self) -> bytes:
        return self._socket.recv(65535)


# 連線


def insist[T](client: Client, action: Callable[[], T], seconds: float, *, anew: bool = False) -> T:
    """在 ``seconds`` 秒內重送沒有回應的要求。

    只用於連線期間不改變輸出的要求；之後的讀寫都不重送。``anew`` 表示 ``action`` 會重新建立連線，
    因此連線代碼失效時也可以再試。
    """
    limit, deadline = client.timeout, time.monotonic() + seconds
    wait = min(FIRST_ATTEMPT, limit)
    try:
        while True:
            client.timeout = min(wait, max(deadline - time.monotonic(), 0.001))
            try:
                return action()
            except (TimeoutError, DeviceLostError) as error:
                if not (anew or isinstance(error, TimeoutError)) or time.monotonic() >= deadline:
                    raise
            wait = min(2 * wait, limit)
    finally:
        client.timeout = limit


def greet(transport: ClosableTransport, timeout: float, key: Key, seconds: float) -> Link:
    """證明身分並讀取通道，不改變輸出。"""
    client = Client(transport, timeout=timeout, key=key)
    deadline = time.monotonic() + seconds

    def open_() -> Welcome:
        return client.open(max(deadline - time.monotonic(), 0.001))

    welcome = insist(client, open_, seconds, anew=True)
    channels = tuple(
        insist(client, lambda index=index: client.describe(index), CONNECT_TIMEOUT)
        for index in range(welcome.channels)
    )
    return Link(transport, client, welcome, channels)


def try_each[T](
    host: str, port: int, kind: socket.SocketKind, attempt: Callable[[Address, float], T]
) -> T:
    """依序嘗試主機的每個位址，例如 ``localhost`` 可能有 IPv6 與 IPv4 兩個。

    ``attempt`` 的第二個引數是最長可以使用的秒數，合計不超過 ``CONNECT_TIMEOUT``。都失敗時丟出其中
    最有用的 ``OSError``。
    """
    deadline = time.monotonic() + CONNECT_TIMEOUT
    places = resolve(host, port, kind, CONNECT_TIMEOUT)
    problem: OSError | None = None
    for index, place in enumerate(places):
        # 沒有回應的位址不可用完其他位址的時間。
        share = max((deadline - time.monotonic()) / (len(places) - index), 0.05)
        try:
            return attempt(place, share)
        except OSError as error:
            if problem is None or isinstance(problem, ConnectionRefusedError):
                problem = error  # 「沒有回應」比另一個位址的「拒絕連線」有用
    raise problem


def _connect(make: type[SocketTransport], address: str, timeout: float, key: Key) -> Link:
    host, port = parse_address(address)

    def attempt(place: Address, share: float) -> Link:
        until = time.monotonic() + share
        transport = make(place, timeout, share)
        try:
            return greet(transport, timeout, key, max(until - time.monotonic(), 0.05))
        except BaseException:
            transport.close()
            raise

    try:
        return try_each(host, port, make.kind, attempt)
    except OSError as error:
        raise _explained(address, port, error) from error


def _explained(address: str, port: int, error: OSError) -> DeviceError:
    if isinstance(error, TimeoutError):
        return DeviceTimeoutError(
            f"「{address}」在 {CONNECT_TIMEOUT:g} 秒內沒有回應",
            fix="確認控制板已通電、和電腦在同一個網路且位址正確，並檢查防火牆",
        )
    if isinstance(error, ConnectionRefusedError):
        return DeviceError(
            f"「{address}」拒絕連線，連接埠號碼 {port} 沒有程式在使用",
            fix="確認號碼正確、控制板的程式正在執行，並選擇和控制板相同的通訊方式（TCP 或 UDP）",
        )
    if isinstance(error, ConnectionError):
        return DeviceLostError(
            f"連接「{address}」時對方中斷了連線（{error}）",
            fix="確認位址是 LabControl 的控制板，且沒有重新啟動，再試一次",
        )
    return DeviceError(f"無法連接「{address}」（{error}）", fix="檢查電腦的網路連線、位址與防火牆")


# 裝置與驅動


class NetworkDevice(BoardDevice):
    """以網路連接的控制板；由 ``NetworkDriver`` 產生。"""

    transport: ClassVar[type[SocketTransport]]

    def __init__(
        self,
        address: str,
        welcome: Welcome,
        channels: tuple[ChannelSpec, ...],
        key: Key,
        *,
        timeout: float = 1.0,
    ) -> None:
        super().__init__(address, welcome, channels, timeout=timeout)
        self.address = address
        self._key = key

    def _connect(self) -> Link:
        return _connect(self.transport, self.address, self.timeout, self._key)

    def _set_up(self, link: Link, action: Callable[[], None]) -> None:
        try:
            insist(link.client, action, CONNECT_TIMEOUT)
        except TimeoutError as error:  # 已經重送過，等待的時間不是 self.timeout
            raise _explained(self.address, parse_address(self.address)[1], error) from error


class TcpDevice(NetworkDevice):
    transport = TcpTransport


class UdpDevice(NetworkDevice):
    transport = UdpTransport


class NetworkDriver(Driver):
    device: ClassVar[type[NetworkDevice]]
    secrets = (Secret("key", "金鑰"),)
    example = "192.168.1.50"
    searchable = False

    def targets(self) -> tuple[Target, ...]:
        return ()

    def check_address(self, address: str) -> None:
        parse_address(address)

    def _create(self, setup: DeviceSetup) -> NetworkDevice:
        address, key = setup.address.strip(), Key(setup.secrets["key"])
        link = _connect(self.device.transport, address, setup.timeout, key)
        link.transport.close()
        try:
            return self.device(address, link.welcome, link.channels, key, timeout=setup.timeout)
        except SpecError as error:
            raise refuse_bad_channels(f"「{address}」", error) from error


class TcpDriver(NetworkDriver):
    type_id = "labcontrol.tcp"
    name = "網路控制板（TCP）"
    device = TcpDevice


class UdpDriver(NetworkDriver):
    type_id = "labcontrol.udp"
    name = "網路控制板（UDP）"
    device = UdpDevice
