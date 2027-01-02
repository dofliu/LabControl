"""ESP32 韌體的身分驗證與網路連線：C++ 在電腦上編譯，和 Python 的參考實作與驅動比對。

網路使用本機的 socket。沒有執行加入無線網路的部分（``wireless.h``），也沒有使用任何實際的控制板。
"""

import ctypes
import hashlib
import hmac
import json
import os
import random
import re
import socket
import subprocess
import threading
import time

import pytest
from network_board import TEXT
from test_firmware import (
    ROOT,
    SKETCH,
    FakeClock,
    HostFirmware,
    PythonPI,
    libraries,  # noqa: F401
    random_request,
    reference_of,
)

from labcontrol.io import responder
from labcontrol.io.authentication import Key, KeyFormatError, new_key
from labcontrol.io.client import Client, IdentityError
from labcontrol.io.device import (
    DeviceError,
    DeviceLostError,
    Fallback,
)
from labcontrol.io.network import TcpDriver, UdpDriver
from labcontrol.io.protocol import (
    MAX_PAYLOAD,
    Decoder,
    Frame,
    MessageType,
    encode,
    pack_items,
    pack_setup,
)
from labcontrol.io.simulated_firmware import Loopback

VECTORS = json.loads((ROOT / "tests/data/protocol/auth_v1.json").read_text(encoding="utf-8"))
WRONG = "test-only-key-012345678X"
DRIVERS = {"tcp": TcpDriver, "udp": UdpDriver}
USB, FIRST, SECOND = range(3)


@pytest.fixture
def board(libraries):  # noqa: F811
    clock = FakeClock()
    firmware = HostFirmware(libraries["ESP32＋控制器"], clock, salt=7)
    firmware.clock, firmware.name, firmware.controller = clock, "ESP32", PythonPI()
    assert firmware.secure(TEXT)
    return firmware


class Via:
    """把 ``Client`` 接到其中一個來源。"""

    def __init__(self, firmware, link):
        self._firmware, self._link = firmware, link

    def receive(self, data):
        return self._firmware.receive(data, self._link)

    def poll(self):
        self._firmware.poll()


def client_of(board, link, key=TEXT):
    line = Loopback(Via(board, link), sleep=board.clock.sleep)
    return Client(line, clock=board.clock, timeout=0.5, key=key and Key(key))


def nonces():
    """和 ``host.cpp`` 相同、可以預測的亂數。"""
    count = 0
    while True:
        count += 1
        yield bytes((count + n) & 0xFF for n in range(16))


# --- 計算 ---


def test_hmac_matches_the_standard_library(board):
    rng = random.Random(1)
    out = ctypes.create_string_buffer(32)
    for length in [*range(200), 1000, 65537]:  # 包含每一種補齊的長度
        key, data = rng.randbytes(rng.randrange(65)), rng.randbytes(length)
        board._library.lc_hmac(key, len(key), data, ctypes.c_size_t(length), out)
        assert out.raw == hmac.digest(key, data, hashlib.sha256)


def test_vectors(board):
    """對照資料中電腦送出的內容被接受，裝置的證明與識別碼也相同。"""
    session, key = VECTORS["session"], Key(VECTORS["key"])
    firmware = HostFirmware(board._library, board.clock, salt=session - 1)
    assert firmware.secure(VECTORS["key"])

    def ask(kind, sequence, payload=b"", seal=None):
        return firmware.receive(encode(Frame(kind, session, sequence, payload), seal), FIRST)

    firmware.receive(encode(Frame(MessageType.HELLO, 0, 5)), FIRST)
    for sequence in range(1, 0x101):  # host.cpp 的第 256 個亂數和對照資料相同
        answer = ask(MessageType.CHALLENGE, sequence)
    challenge, nonce = bytes.fromhex(VECTORS["challenge"]), bytes.fromhex(VECTORS["nonce"])
    assert answer == encode(Frame(MessageType.CHALLENGE | 0x80, session, 0x100, challenge))
    answer = ask(MessageType.PROVE, 0x101, nonce + bytes.fromhex(VECTORS["client_proof"]))
    proof = bytes.fromhex(VECTORS["device_proof"])
    assert answer == encode(Frame(MessageType.PROVE | 0x80, session, 0x101, proof))
    seal = key.seal(session, challenge, nonce)
    answer = ask(MessageType.SETUP, 0x102, pack_setup(500, {}), seal)
    assert answer == encode(Frame(MessageType.SETUP | 0x80, session, 0x102), seal)


@pytest.mark.parametrize("seed", range(6))
def test_random_computers_match_the_reference(board, seed, monkeypatch):
    """USB、兩個網路連線與錯誤的金鑰同時使用：回應、輸出與看門狗都和參考實作相同。"""
    rng = random.Random(seed)
    source = nonces()
    monkeypatch.setattr(responder, "new_nonce", lambda: next(source))
    reference = reference_of(board)
    reference._key = Key(TEXT)
    reference.reset(7)
    keys = [None, Key(TEXT), Key(TEXT), Key(WRONG)]
    links = [USB, FIRST, SECOND, FIRST]
    session, sequence = [0] * 4, [0] * 4
    seals, challenges, used = [None] * 4, [b""] * 4, []
    seen, taken, outputs = set(), set(), 0
    decoders = {FIRST: Decoder(sealed=True), SECOND: Decoder(sealed=True)}
    channels = board.channels
    driven = [n for n, c in enumerate(channels) if c.name in ("DO13", "PWM4", "AO25")]
    for _ in range(6000):
        board.clock.now += rng.choice((0, 0, 0, 1, 7)) / 64
        who = rng.choices(range(4), (3, 6, 6, 2))[0]
        action = rng.choices(
            ("hello", "challenge", "prove", "setup", "write", "any"), (2, 3, 4, 3, 10, 6)
        )[0]
        sequence[who] += rng.choice((1, 1, 1, 1, 1, 1, 1, 0, 2))
        seal, where = seals[who], session[who]
        if action == "hello":
            frame, seal = Frame(MessageType.HELLO, 0, rng.randrange(5)), None
        elif action == "challenge":
            extra = b"x" if rng.random() < 0.05 else b""
            frame, seal = Frame(MessageType.CHALLENGE, where, sequence[who], extra), None
        elif action == "prove":
            nonce, seal = rng.randbytes(16), None
            key = keys[who] or Key(TEXT)
            claim = nonce + key.client_proof(where, challenges[who], nonce)
            if rng.random() < 0.1:
                claim = claim[: rng.randrange(len(claim))]
            if used and rng.random() < 0.1:
                claim = rng.choice(used)  # 監聽到的證明
            used.append(claim)
            frame = Frame(MessageType.PROVE, where, sequence[who], claim)
        elif action == "setup":
            safe = {n: 0.0 for n in driven}
            frame = Frame(MessageType.SETUP, where, sequence[who], pack_setup(500, safe))
        elif action == "write":
            items = pack_items({n: float(rng.randrange(2)) for n in driven})
            frame = Frame(MessageType.WRITE, where, sequence[who], items)
        else:
            frame = random_request(rng, channels, where, sequence[who])
        if rng.random() < 0.1:  # 猜到別人的連線代碼，或沒有使用、使用錯誤的識別碼
            frame = Frame(frame.type, rng.choice(session), frame.sequence, frame.payload)
            seal = rng.choice([None, seal, *seals])
        data = encode(frame, seal)
        if rng.random() < 0.03:
            damaged = bytearray(data)
            damaged[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            data = bytes(damaged) + b"\0"
        link = links[who]
        if link != USB:
            reference._decoder = decoders[link]
        answer = board.receive(data, link)
        assert answer == reference.receive(data, local=link == USB), (who, action, frame)
        assert board.outputs == reference.outputs, (who, action, frame)
        assert board.tripped == reference.tripped
        outputs += len(board.outputs)
        for reply in Decoder(sealed=True).feed(answer):
            seen.add((link != USB, reply.type, reply.payload[:1] if reply.type == 0xFF else b""))
            if reply.type == 0x81:
                session[who], sequence[who], seals[who] = reply.session, 0, None
            elif reply.type == 0x89:
                challenges[who] = reply.payload
            elif reply.type == 0x8A:
                taken.add(who)
                seals[who] = keys[who].seal(reply.session, challenges[who], claim[:16])
            elif reply.type == 0x85:
                taken.add(who)
    assert board.violations == 0 and outputs > 1000
    assert taken == {0, 1, 2}  # 錯誤的金鑰從來沒有成功
    for network in (False, True):
        kinds = {kind for where, kind, _ in seen if where == network}
        assert {0x81, 0x83, 0x85, 0xFF} <= kinds
    codes = {code[0] for where, kind, code in seen if where and kind == 0xFF}
    assert {3, 4, 7, 12} <= codes


# --- 來源 ---


def test_sources_are_decoded_separately(board):
    """不同來源的片段不可接在一起，USB 的片段也不影響網路。"""
    wire = encode(Frame(MessageType.HELLO, 0, 0x01020304))
    for cut in range(1, len(wire) - 1):
        assert board.receive(wire[:cut], FIRST) == b""
        assert board.receive(wire[:cut], USB) == b""
        for link in (SECOND, USB, FIRST):
            rest = wire if link == SECOND else wire[cut:]
            (reply,) = Decoder().feed(board.receive(rest, link))
            assert reply.sequence == 0x01020304


def test_longest_sealed_message(board):
    """計算後剛好是最長的封包；再長一個位元組就不是封包。"""
    clock = board.clock
    client = client_of(board, FIRST)
    client.open()
    frame = Frame(MessageType.READ, client._session, client._sequence + 1, bytes(MAX_PAYLOAD))
    (reply,) = Decoder(sealed=True).feed(board.receive(encode(frame, client._seal), FIRST))
    assert reply.type == 0xFF and reply.payload[0] == 4
    clock.now += 1
    assert board.receive(b"\x01" * 152 + b"\0", FIRST) == b""
    # USB 仍是原本的長度
    assert board.receive(encode(frame, client._seal), USB) == b""


def test_network_is_unusable_without_a_key(libraries):  # noqa: F811
    firmware = HostFirmware(libraries["ESP32"], FakeClock(), salt=7)
    hello = encode(Frame(MessageType.HELLO, 0, 1))
    assert firmware.receive(hello, FIRST) == b""
    assert not firmware.secure("too-short")
    assert firmware.receive(hello, FIRST) == b""
    assert firmware.receive(hello, USB) != b""


def test_usb_takes_over_and_gives_back(board):
    index = {c.name: n for n, c in enumerate(board.channels)}["DO13"]
    wireless, usb = client_of(board, FIRST), client_of(board, USB, None)
    for client, other in ((wireless, usb), (usb, wireless), (wireless, usb)):
        client.open()
        assert board.outputs in ({}, {"DO13": True})  # 連線還不改變輸出
        client.setup(1, {index: 0.0})
        assert board.outputs in ({}, {"DO13": False})
        client.write({index: 1.0})
        if other._session:
            with pytest.raises(DeviceLostError):
                other.write({index: 0.0})
        assert board.outputs == {"DO13": True}


def test_network_greetings_do_not_disturb_usb(board):
    """網路上任何人都能送出 HELLO，不可使 USB 的連線無法完成。"""
    usb = client_of(board, USB, None)
    original = usb._transport.send

    def send(data):
        for nonce in range(3):
            board.receive(encode(Frame(MessageType.HELLO, 0, random.getrandbits(32))), FIRST)
        original(data)

    usb._transport.send = send
    usb.open()
    usb.setup(1, {})
    assert usb.read([])[1] == ()


# --- 金鑰 ---


def test_key_rules_are_the_same(board):
    def accepted(text):
        try:
            Key(text)
        except KeyFormatError:
            return False
        return text == text.strip()

    texts = ["", *("k" * n for n in (1, 15, 16, 17, 63, 64, 65, 70)), *(new_key() for _ in "ab")]
    texts += ["k" * 15 + chr(c) + "k" * n for c in range(1, 128) for n in (0, 8)]
    texts += ["k" * 64 + " ", "密碼" * 8]
    for text in texts:
        assert board.secure(text) == accepted(text), repr(text)


def test_secrets_stay_out_of_the_repository():
    path = "firmware/labcontrol/wireless_secrets.h"
    example = (SKETCH / "wireless_secrets.example.h").read_text(encoding="utf-8")
    values = re.findall(r'#define (\w+) "(.*)"', example)
    filled = {name for name, value in values if value}
    assert {name for name, _ in values} >= {"LC_WIFI_PASSWORD", "LC_KEY", "LC_MQTT_PASSWORD"}
    assert filled == {"LC_MQTT_TOPIC"}
    if not (ROOT / ".git").exists():
        pytest.skip("不是 git 的資料夾")
    ignored = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    tracked = subprocess.run(["git", "ls-files", path], cwd=ROOT, capture_output=True)
    assert ignored.returncode == 0 and not tracked.stdout


# --- 網路 ---


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Served:
    """在另一個執行緒執行韌體的主迴圈。"""

    def __init__(self, library, key=TEXT):
        self.firmware = HostFirmware(library, time.monotonic, salt=random.getrandbits(32))
        assert self.firmware.secure(key)
        self.port = free_port()
        self.pause = threading.Event()  # 模擬網路中斷：不處理網路，看門狗仍執行
        self._lock = threading.Lock()
        self._done = threading.Event()
        assert self.firmware.serve(self.port)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._done.is_set():
            with self._lock:
                self.firmware.poll()
                if not self.pause.is_set():
                    self.firmware.serve(self.port)
            time.sleep(0.0005)

    @property
    def outputs(self):
        with self._lock:
            return self.firmware.outputs

    def connect(self, kind, *, key=TEXT, timeout=0.5):
        address = f"127.0.0.1:{self.port}"
        return DRIVERS[kind]().identify(address, timeout=timeout, secrets={"key": key})

    def raw(self):
        return socket.create_connection(("127.0.0.1", self.port), timeout=2)

    def stop(self):
        self._done.set()
        self._thread.join()


@pytest.fixture
def served(libraries):  # noqa: F811
    board = Served(libraries["ESP32"])
    yield board
    board.stop()
    assert board.firmware.violations == 0


@pytest.fixture(params=["tcp", "udp"])
def kind(request):
    return request.param


def until(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.002)


def start(device, *inputs, safe=False, limit=5.0):
    device.connect("DO13", "AO25", *inputs, fallback=Fallback({"DO13": safe, "AO25": 0.0}, limit))


def test_driver_exchanges_values(served, kind):
    device = served.connect(kind)
    assert [c.name for c in device.channels] == [c.name for c in served.firmware.channels]
    assert served.outputs == {}  # 讀取通道不驅動腳位
    rng = random.Random(3)
    analog = [c for c in device.channels if c.name in ("AI32", "AI39")]
    with device:
        start(device, *(c.name for c in analog), limit=5)
        for _ in range(100):
            volts = {c.name: round(rng.uniform(0, 3.3), 3) for c in analog}
            served.firmware.inputs.update(volts)
            wanted = {"DO13": rng.random() < 0.5, "AO25": round(rng.uniform(0, 3.3), 3)}
            device.write(wanted)
            assert served.outputs == pytest.approx(wanted)
            assert device.read(*volts).values == pytest.approx(volts)


def test_watchdog_acts_when_the_network_stops(served, kind):
    device = served.connect(kind)
    with pytest.raises(DeviceError), device:
        start(device, safe=True, limit=0.2)
        device.write({"DO13": False, "AO25": 2.0})
        served.pause.set()
        began = time.monotonic()
        until(lambda: served.outputs == {"DO13": True, "AO25": 0.0})
        assert 0.4 < time.monotonic() - began < 1  # 命令時限加 0.25 秒
        device.write({"DO13": False, "AO25": 2.0})
    # 中斷期間留在網路上的命令，恢復後才到達時不可使用。
    served.pause.clear()
    time.sleep(0.05)
    assert served.outputs == {"DO13": True, "AO25": 0.0}
    with served.connect(kind) as again:  # 恢復後可以重新連線
        start(again, limit=1)
        again.write({"DO13": True, "AO25": 1.0})
        assert served.outputs == {"DO13": True, "AO25": 1.0}


def test_closing_the_connection_ends_at_the_safe_value(served):
    device = served.connect("tcp")
    start(device, limit=0.1)
    device.write({"DO13": True, "AO25": 1.0})
    device._link.transport.close()  # 電腦的程式突然結束
    until(lambda: served.outputs == {"DO13": False, "AO25": 0.0}, 1)
    with pytest.raises(DeviceError), device:
        device.write({"DO13": True, "AO25": 1.0})


def test_wrong_key_does_not_disturb(served, kind):
    with served.connect(kind) as device:
        start(device)
        device.write({"DO13": True, "AO25": 1.0})
        for other in DRIVERS:
            with pytest.raises(IdentityError):
                served.connect(other, key=WRONG)
        device.write({"DO13": True, "AO25": 2.0})
        assert served.outputs == {"DO13": True, "AO25": 2.0}


@pytest.mark.parametrize("before", range(4))
def test_abandoned_connections_do_not_block_the_computer(served, before):
    """不明的連線占滿位置時，使用中的連線不受影響，電腦也能重新連線。"""
    device = served.connect("tcp")
    idle = [served.raw() for _ in range(before)]  # 使用中的連線因此在不同的位置
    with device:
        start(device)
        for round_ in range(20):
            idle.append(served.raw())
            idle[-1].sendall(encode(Frame(MessageType.HELLO, 0, round_)))
            device.write({"DO13": bool(round_ % 2), "AO25": 1.0})
        # 較早的已經關閉，最近的仍可使用。
        assert idle[-1].recv(100)
        early = idle[before]
        early.recv(100)
        assert early.recv(100) == b""
        with served.connect("tcp") as other:
            start(other)
            other.write({"DO13": True, "AO25": 2.0})
        with pytest.raises(DeviceLostError):
            device.write({"DO13": True, "AO25": 2.0})
    for each in idle:
        each.close()


def test_stream_may_be_split_and_merged(served):
    hellos = [encode(Frame(MessageType.HELLO, 0, n)) for n in range(1, 30)]
    with served.raw() as line, served.raw() as other:
        line.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        found, decoder = [], Decoder()
        for byte in b"".join(hellos[:10]):
            line.sendall(bytes([byte]))
            other.sendall(b"\x07")  # 另一個連線的雜訊
        line.sendall(b"\0noise\0" + b"".join(hellos[10:]))
        while len(found) < len(hellos):
            found += [reply.sequence for reply in decoder.feed(line.recv(1000))]
    assert found == list(range(1, 30))


def test_peer_that_never_reads_is_dropped_without_waiting(libraries):  # noqa: F811
    """回應放不下時關閉連線；主迴圈不可等待，否則看門狗不會動作。"""
    firmware, port = HostFirmware(libraries["ESP32"], time.monotonic), free_port()
    assert firmware.secure(TEXT) and firmware.serve(port)
    flood = b"".join(encode(Frame(MessageType.HELLO, 0, n)) for n in range(2000))
    with socket.socket() as line:
        line.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        line.connect(("127.0.0.1", port))
        line.setblocking(False)
        slowest = 0.0
        # 直接重複執行，不受電腦忙碌的影響；作業系統的緩衝區最多約數 MB，每次處理 256 個位元組。
        with pytest.raises(ConnectionError):
            for _ in range(200_000):
                try:
                    line.send(flood)
                except BlockingIOError:
                    pass
                began = time.thread_time()
                firmware.serve(port)
                slowest = max(slowest, time.thread_time() - began)
    assert slowest < 0.1
    with socket.create_connection(("127.0.0.1", port)) as line:  # 位置已經釋出，仍可使用
        line.sendall(flood[:17])
        line.settimeout(0.01)
        for _ in range(100):
            firmware.serve(port)
            try:
                assert line.recv(100)
                break
            except TimeoutError:
                continue
        else:
            pytest.fail("沒有回應")


def test_odd_datagrams_are_ignored(served):
    hello = encode(Frame(MessageType.HELLO, 0, 9))
    place = ("127.0.0.1", served.port)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as line:
        line.settimeout(0.2)
        # 太長的資料包會被截斷，即使開頭是正確的封包也不處理；片段不和下一個資料包接在一起。
        for data in (hello + bytes(300), b"", b"\0" * 20, hello[:9], hello[9:], b"\x05" * 1400):
            line.sendto(data, place)
        with pytest.raises(TimeoutError):
            line.recvfrom(1000)
        line.sendto(hello, place)
        (reply,) = Decoder().feed(line.recvfrom(1000)[0])
        assert reply.sequence == 9


def test_replies_go_to_the_sender(served):
    lines = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(5)]
    for number, line in enumerate(lines, 1):
        line.settimeout(1)
        line.sendto(encode(Frame(MessageType.HELLO, 0, number)), ("127.0.0.1", served.port))
    for number, line in enumerate(lines, 1):
        (reply,) = Decoder().feed(line.recv(1000))
        assert reply.sequence == number
        line.close()


def test_port_in_use_is_tried_again(libraries):  # noqa: F811
    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
        firmware = HostFirmware(libraries["ESP32"], time.monotonic)
        with socket.socket(socket.AF_INET, kind) as other:
            other.bind(("0.0.0.0", 0))
            if kind == socket.SOCK_STREAM:
                other.listen()
            port = other.getsockname()[1]
            opened = len(os.listdir("/dev/fd"))
            assert not any(firmware.serve(port) for _ in range(20))
            assert len(os.listdir("/dev/fd")) == opened  # 沒有留下開啟的 socket
        assert firmware.serve(port)


def test_silent_when_the_key_is_missing(libraries):  # noqa: F811
    firmware = HostFirmware(libraries["ESP32"], time.monotonic)
    port = free_port()
    assert firmware.serve(port)
    with socket.create_connection(("127.0.0.1", port)) as line:
        line.sendall(encode(Frame(MessageType.HELLO, 0, 1)))
        for _ in range(50):
            firmware.serve(port)
            time.sleep(0.001)
        line.setblocking(False)
        with pytest.raises(BlockingIOError):
            line.recv(10)


