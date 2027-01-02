"""遠端節點：把這台電腦的裝置經由網路提供給另一台電腦使用。

節點是通訊協定的裝置端，因此另一台電腦使用現有的網路驅動（``io/network.py``）就能連接。輸出一律
經由這台電腦的 ``SafeOutputs``：網路中斷、另一台電腦停止或這個程式結束時，由節點送出安全值；節點
本身當掉時，由裝置的看門狗處理，因此沒有看門狗的裝置不能提供輸出。

只以本機的連線測試過，尚未實機驗證。內容沒有加密，只能用於受信任的網路。
"""

from __future__ import annotations

import contextlib
import ipaddress
import math
import os
import select
import socket
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from labcontrol import __version__
from labcontrol.core.errors import LabControlError
from labcontrol.io.authentication import Key
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
)
from labcontrol.io.network import DEFAULT_PORT
from labcontrol.io.protocol import (
    MAX_PAYLOAD,
    NODE,
    ControllerInfo,
    Decoder,
    MessageType,
    PayloadError,
    RejectCode,
    Welcome,
    pack_channel,
    pack_reading,
    single,
    unpack_channel,
    unpack_items,
    unpack_setup,
)
from labcontrol.io.responder import Refused, Responder, Unanswered
from labcontrol.io.safety import (
    OutputLimit,
    OutputState,
    SafeOutputs,
    UnsafeStateError,
    reason_of,
)

MAX_READ = 30
MAX_CHANNELS = 255
"""協定以一個位元組傳送通道數。"""

MAX_PEERS = 8
"""同時保留幾個 TCP 連線；滿了就關閉最早的，還沒有證明身分的優先。"""

NO_CONTROLLER = ControllerInfo(0, 0, 0)

SIMULATED_LABEL = "遠端節點（模擬）："
"""節點使用模擬裝置時，名稱的開頭；另一台電腦據此得知不是實機。"""


def _shortened(text: str, size: int) -> bytes:
    """不超過 ``size`` 個位元組，且不切斷一個字。"""
    return text.encode()[:size].decode(errors="ignore").encode()


class Node(Responder):
    """一個裝置的節點，不含網路。

    ``outputs`` 是允許另一台電腦使用的輸出；沒有列出的輸出不提供，因此預設只能讀取。``log`` 收到要顯示
    給這台電腦的操作者的文字。

    輸出全部是安全值時，這裡的輸出保持關閉；收到其他的值才啟用，因此是否啟用由另一台電腦的操作者
    決定。太久沒有收到命令時停用，之後須先把全部的輸出確認為安全值才能繼續。
    """

    def __init__(
        self,
        device: Device,
        key: Key,
        *,
        outputs: Iterable[str] = (),
        log: Callable[[str], None] = lambda text: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._device = device
        self._key = key
        self._log = log
        self._clock = clock
        self._start = clock()
        self.channels = _offered_channels(device, tuple(outputs))
        self._descriptions = tuple(_description(device, channel) for channel in self.channels)
        label = SIMULATED_LABEL if device.simulated else "遠端節點："
        name = _shortened(label + device.name, 80).decode()
        self._greeting = Welcome(len(self.channels), name, f"{NODE} {__version__}").pack()
        self._outputs: SafeOutputs | None = None
        self._configured: bytes | None = None  # 目前的設定；None 代表須重新設定
        self._ready = False  # 目前的連線是否已經設定
        self._safe: dict[str, float | bool] = {}
        self._values: dict[str, float | bool] = {}  # 最後接受的命令
        self._active = False  # 曾經送出安全值以外的命令，之後還沒有全部回到安全值
        self._shown: tuple[OutputState, bool] = (OutputState.CLOSED, False)
        self._failure = ""
        self._restart()

    @property
    def session(self) -> int:
        """目前的連線代碼；改變代表由新的連線取代。"""
        return self._session

    def receive(self, data: bytes, decoder: Decoder) -> bytes:
        """處理收到的位元組並傳回要送出的。每個來源使用各自的 ``decoder``。"""
        reply = b""
        for frame in decoder.feed(data):
            reply += self._handle(frame, self._key)
            self.report()
        return reply

    def abandon(self) -> None:
        """另一台電腦的連線已經關閉；不等待看門狗，也不等待裝置。"""
        if self._outputs is not None:
            self._outputs.request_disable("另一台電腦的連線已關閉")

    def report(self) -> None:
        """輸出的情形改變時，顯示給這台電腦的操作者。"""
        outputs = self._outputs
        if outputs is None or not outputs.limits:
            return
        found = (outputs.state, outputs.uncertain)
        if found == self._shown:
            return
        before, self._shown = self._shown, found
        state, uncertain = found
        if uncertain:
            self._log("[警告] 無法確認裝置已收到安全值，實際的輸出不明：先切斷設備的動力")
        elif state is OutputState.ENABLED:
            self._log("● 輸出啟用")
        elif before[0] is OutputState.ENABLED or before[1]:
            self._log(f"輸出關閉，裝置已確認安全值（{outputs.reason or '已關閉連線'}）")

    def close(self) -> None:
        """送出安全值並關閉裝置。無法確認時丟出裝置的錯誤。"""
        try:
            self._release()
        finally:
            self.report()

    # 要求

    def _welcome(self) -> bytes:
        return self._greeting

    def _taken_over(self) -> None:
        self._ready = False  # 新的連線須自行設定，不可沿用別人選用的通道
        self._log("另一台電腦已連線並證明身分")

    def _execute(self, kind: int, payload: bytes) -> bytes:
        try:
            reply = self._perform(kind, payload)
        except (Refused, PayloadError):
            raise
        except Exception as error:  # 包含驅動的缺陷：輸出已由 SafeOutputs 停用，節點繼續執行
            cause = error.__cause__ if isinstance(error, UnsafeStateError) else None
            cause = cause or error
            self._explain(reason_of(cause))
            if isinstance(cause, DeviceTimeoutError):
                raise Unanswered from error
            detail = _shortened(reason_of(cause), MAX_PAYLOAD - 1)
            raise Refused(RejectCode.DEVICE, detail) from error
        self._failure = ""
        return reply

    def _explain(self, reason: str) -> None:
        if reason != self._failure:  # 另一台電腦會一直重試，相同的原因只顯示一次
            self._failure = reason
            self._log(f"[錯誤] {reason}")

    def _perform(self, kind: int, payload: bytes) -> bytes:
        if kind == MessageType.DESCRIBE:
            if len(payload) != 1:
                raise PayloadError("需要一個通道編號")
            self._channel(payload[0])
            return self._descriptions[payload[0]]
        if kind == MessageType.SETUP:
            return self._setup(payload)
        if kind == MessageType.READ:
            return self._read(payload)
        if kind == MessageType.WRITE:
            return self._write(payload)
        if kind == MessageType.CONTROLLER:
            if payload:
                raise PayloadError("不應該有內容")
            return NO_CONTROLLER.pack()
        if kind in (MessageType.RESET, MessageType.STEP):
            raise Refused(RejectCode.CONTROLLER)
        raise Refused(RejectCode.TYPE)

    def _setup(self, payload: bytes) -> bytes:
        milliseconds, selected = unpack_setup(payload)
        if milliseconds == 0:
            raise Refused(RejectCode.VALUE)
        pins: set[str] = set()
        inputs: list[str] = []
        safe: dict[str, float | bool] = {}
        for index, value in selected.items():
            channel = self._channel(index)
            if not pins.isdisjoint(channel.pins):
                raise Refused(RejectCode.CHANNEL)
            pins.update(channel.pins)
            if channel.direction is Direction.OUTPUT:
                safe[channel.name] = _accepted(channel, value)
            elif value == 0:
                inputs.append(channel.name)
            else:
                raise Refused(RejectCode.VALUE)
        outputs = self._outputs
        if (
            outputs is not None
            and payload == self._configured
            and outputs.device_state is DeviceState.OPEN
        ):
            # 開啟裝置可能要幾秒，期間電腦會重送；相同的設定不重新開啟，否則永遠來不及回應。
            outputs.disable("另一台電腦重新設定")
        else:
            self._configured = None
            self._release()
            limits = {
                name: OutputLimit(value)
                if isinstance(value, bool)
                else OutputLimit(value, rate=math.inf)  # 上下限與變化率由另一台電腦的安全管理負責
                for name, value in safe.items()
            }
            timeout = min(milliseconds / 1000, self._device.max_command_timeout)
            self._outputs = SafeOutputs(self._device, limits, command_timeout=timeout)
            self._outputs.connect(*inputs)
            self._configured = payload
        self._safe, self._values, self._active, self._ready = safe, dict(safe), False, True
        return b""

    def _read(self, payload: bytes) -> bytes:
        if len(payload) > MAX_READ:
            raise PayloadError("通道太多")
        channels = [self._require(index, Direction.INPUT) for index in payload]
        reading = self._ready_outputs().read(*(channel.name for channel in channels))
        now = reading.time
        if now is None or now < 0:
            now = self._clock() - self._start
        counters = {i for i, c in enumerate(channels) if c.kind is ChannelKind.COUNTER}
        return pack_reading(round(now * 1e6), [reading.values[c.name] for c in channels], counters)

    def _write(self, payload: bytes) -> bytes:
        items = unpack_items(payload)
        if not items:
            raise PayloadError("沒有通道")
        values = {}
        for index, value in items.items():
            channel = self._require(index, Direction.OUTPUT)
            values[channel.name] = _accepted(channel, value)
        outputs = self._ready_outputs()
        target = self._values | values
        if target == self._safe:
            tripped = self._active and outputs.state is not OutputState.ENABLED
            if tripped and values.keys() != self._safe.keys():
                raise Refused(RejectCode.WATCHDOG)
            outputs.disable("另一台電腦送出安全值")
            self._active = False
        else:
            if not self._active:
                outputs.enable()
                self._active = True
            if outputs.write(values) is None:
                raise Refused(RejectCode.WATCHDOG)
        self._values = target
        return b""

    # 內部

    def _channel(self, index: int) -> ChannelSpec:
        if index >= len(self.channels):
            raise Refused(RejectCode.CHANNEL)
        return self.channels[index]

    def _require(self, index: int, direction: Direction) -> ChannelSpec:
        channel = self._channel(index)
        if not self._ready or channel.direction is not direction:
            raise Refused(RejectCode.CHANNEL)
        if channel.name not in {c.name for c in self._device.selected}:
            # 裝置中斷並關閉後沒有選用的通道；先前選用過的由裝置說明原因。
            raise Refused(RejectCode.CHANNEL)
        return channel

    def _ready_outputs(self) -> SafeOutputs:
        if self._outputs is None or not self._ready:
            raise Refused(RejectCode.CHANNEL)
        return self._outputs

    def _release(self) -> None:
        """送出安全值並關閉裝置。沒有確認時重新開啟裝置再送一次，仍失敗就丟出錯誤並保留，下次再試。

        不可直接改用新的設定：新的設定沒有選用的輸出，會一直停在先前的值。
        """
        outputs = self._outputs
        if outputs is None:
            return
        with contextlib.suppress(DeviceError):
            outputs.close()
        if outputs.uncertain and outputs.limits:
            outputs.connect()
            outputs.close()
        self.report()
        self._outputs = self._configured = None
        self._ready = False


def _offered_channels(device: Device, outputs: tuple[str, ...]) -> tuple[ChannelSpec, ...]:
    def refuse(kind: type[DeviceError], reason: str, fix: str, channel: str | None = None):
        return kind(reason, fix=fix, device=device.name, channel=channel)

    available = {c.name for c in device.channels if c.direction is Direction.OUTPUT}
    for name in outputs:
        if name not in available:
            known = "、".join(sorted(available)) or "（這個裝置沒有輸出）"
            raise refuse(ChannelError, "不是這個裝置的輸出", f"改用其中一個：{known}", name)
    if outputs:
        device.check_watchdog()
    channels = tuple(
        c for c in device.channels if c.direction is Direction.INPUT or c.name in outputs
    )
    if not channels:
        raise refuse(DeviceError, "沒有可以提供的通道", "裝置只有輸出，須以 --output 指定要提供的")
    if len(channels) > MAX_CHANNELS:
        raise refuse(
            DeviceError, f"有 {len(channels)} 個通道", f"節點最多提供 {MAX_CHANNELS} 個通道"
        )
    return channels


def _description(device: Device, channel: ChannelSpec) -> bytes:
    """通道的規格；先確認另一台電腦能還原，不要等到連線時才失敗。"""
    try:
        data = pack_channel(channel)
        if len(data) > MAX_PAYLOAD:
            raise PayloadError("名稱、單位與腳位太長")
        unpack_channel(data)
    except (PayloadError, OverflowError) as error:
        reason = "範圍超過單精度" if isinstance(error, OverflowError) else str(error)
        raise ChannelError(
            f"不能經由網路提供：{reason}",
            fix="修改裝置設定中這個通道的名稱或範圍",
            device=device.name,
            channel=channel.name,
        ) from error
    return data


def _accepted(channel: ChannelSpec, value: float) -> float | bool:
    """收到的單精度數值換成裝置的值；不合規定時拒絕。"""
    if channel.kind is ChannelKind.DIGITAL:
        if value not in (0.0, 1.0):
            raise Refused(RejectCode.VALUE)
        return value == 1.0
    if not math.isfinite(value):
        raise Refused(RejectCode.VALUE)
    if channel.stops(value):
        return 0.0
    value = single(value)
    if not single(channel.minimum) <= value <= single(channel.maximum):
        raise Refused(RejectCode.VALUE)
    return min(max(value, channel.minimum), channel.maximum)  # 換成單精度時，端點可能略為超出


# 網路


@dataclass
class _Peer:
    socket: socket.socket
    decoder: Decoder = field(default_factory=lambda: Decoder(sealed=True))
    proven: bool = False


class NodeServer:
    """經由 TCP 或 UDP 接收要求。

    ``host`` 是這台電腦的 IP 位址，預設只接受同一台電腦的連線；``0.0.0.0`` 接受全部的網路介面。
    ``port`` 是 0 時由作業系統選擇。收發都不等待，但裝置的讀寫會，期間由 ``SafeOutputs`` 的背景執行緒檢查時限。
    """

    def __init__(
        self, node: Node, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT, udp: bool = False
    ) -> None:
        try:
            version = ipaddress.ip_address(host).version
        except ValueError:
            raise DeviceError(
                f"「{host}」不是 IP 位址",
                fix="填入這台電腦的 IP 位址；0.0.0.0 代表全部的網路介面，127.0.0.1 只接受這台電腦",
            ) from None
        if not 0 <= port <= 65535:
            raise DeviceError(f"連接埠號碼 {port} 不合規定", fix="使用 1 到 65535 的整數")
        self._node = node
        self._udp = udp
        self._peers: list[_Peer] = []  # 依連線的先後
        self._owner: _Peer | None = None  # 目前的連線使用的 TCP 連線
        family = socket.AF_INET if version == 4 else socket.AF_INET6
        self._socket = socket.socket(family, socket.SOCK_DGRAM if udp else socket.SOCK_STREAM)
        try:
            if os.name == "nt":  # Windows 的 SO_REUSEADDR 會讓其他程式使用同一個號碼
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            elif not udp:
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind((host, port))
            self._socket.setblocking(False)
            if not udp:
                self._socket.listen()
        except OSError as error:
            self._socket.close()
            raise DeviceError(
                f"無法在「{host}」使用連接埠號碼 {port}（{error.strerror or error}）",
                fix="關閉使用同一個號碼的程式，或改用其他號碼；位址須屬於這台電腦",
            ) from error

    @property
    def address(self) -> str:
        """另一台電腦填寫的位址；監聽全部的介面時，主機須換成這台電腦的 IP 位址。"""
        host, port = self._socket.getsockname()[:2]
        return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"

    @property
    def local_only(self) -> bool:
        return ipaddress.ip_address(self._socket.getsockname()[0]).is_loopback

    def step(self, timeout: float) -> None:
        """處理目前收到的資料；沒有時最多等待 ``timeout`` 秒。"""
        sockets: Mapping[socket.socket, _Peer | None] = {
            self._socket: None,
            **{peer.socket: peer for peer in self._peers},
        }
        for ready in select.select(list(sockets), [], [], timeout)[0]:
            peer = sockets[ready]
            if peer is not None:
                if peer in self._peers:  # 可能剛被新的連線擠掉
                    self._receive(peer)
            elif self._udp:
                self._receive_datagram()
            else:
                self._accept()
        self._node.report()

    def serve(self, stopped: Callable[[], bool]) -> None:
        while not stopped():
            self.step(0.05)

    def close(self) -> None:
        """停止接收，再送出安全值並關閉裝置。無法確認安全值時丟出裝置的錯誤。"""
        self._socket.close()
        for peer in self._peers:
            peer.socket.close()
        self._peers.clear()
        self._node.close()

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
        except LabControlError as problem:
            if error is None:
                raise
            error.add_note(str(problem))

    def _accept(self) -> None:
        try:
            found, _ = self._socket.accept()
        except OSError:  # 對方在接受之前就離開
            return
        if len(self._peers) >= MAX_PEERS:
            # 網路中斷後留下的連線無法得知已經失效，不可使電腦無法重新連線；沒有金鑰的人也不能擠掉
            # 使用中的連線。
            self._drop(min(self._peers, key=lambda peer: (peer is self._owner, peer.proven)))
        found.setblocking(False)
        with contextlib.suppress(OSError):
            found.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._peers.append(_Peer(found))

    def _receive(self, peer: _Peer) -> None:
        try:
            data = peer.socket.recv(4096)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            self._drop(peer)
            return
        before = self._node.session
        reply = self._node.receive(data, peer.decoder)
        if self._node.session != before:
            self._owner, peer.proven = peer, True
        try:
            sent = peer.socket.send(reply) if reply else 0
        except OSError:
            sent = -1
        if sent != len(reply):  # 對方不讀取回應；不可等待，也不可只送出一部分
            self._drop(peer)

    def _receive_datagram(self) -> None:
        try:
            data, source = self._socket.recvfrom(65535)
        except OSError:  # Windows 以這個錯誤回報先前的回應沒有送達
            return
        reply = self._node.receive(data, Decoder(sealed=True))
        if reply:
            with contextlib.suppress(OSError):
                self._socket.sendto(reply, source)

    def _drop(self, peer: _Peer) -> None:
        self._peers.remove(peer)
        peer.socket.close()
        if peer is self._owner:
            self._owner = None
            self._node.abandon()
