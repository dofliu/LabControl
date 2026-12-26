"""控制板的韌體：核心在電腦上編譯，和 Python 的參考實作比對；Uno 的執行檔以 simavr 執行。

沒有使用任何實際的控制板。沒有 C++ 編譯器時略過；simavr 的部分另外需要先編譯韌體，
見 ``docs/TESTING.md``。
"""

import ctypes
import json
import math
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from labcontrol.io.client import Client
from labcontrol.io.device import ChannelKind, DeviceLostError, DeviceStateError, Direction
from labcontrol.io.protocol import (
    MAX_PAYLOAD,
    Decoder,
    Frame,
    MessageType,
    Welcome,
    encode,
    pack_items,
    pack_setup,
)
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

ROOT = Path(__file__).parents[1]
SKETCH = ROOT / "firmware" / "labcontrol"
VECTORS = json.loads((ROOT / "tests/data/protocol/v1.json").read_text(encoding="utf-8"))
BOARDS = {
    "Arduino Uno": ["-DARDUINO_AVR_UNO"],
    "ESP32": ["-DCONFIG_IDF_TARGET_ESP32"],
}


def build(output, *arguments):
    """警告視為錯誤，並開啟未定義行為的檢查。"""
    result = subprocess.run(
        [*arguments, "-shared", "-fPIC", "-o", str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return ctypes.CDLL(str(output))


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None or sys.platform == "win32":
        pytest.skip("沒有 C++ 編譯器")
    folder = tmp_path_factory.mktemp("firmware")
    built = {}
    for number, (name, flags) in enumerate(BOARDS.items()):
        library = build(
            folder / f"host{number}.so",
            *(
                compiler,
                "-std=c++11",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
            ),
            *("-fsanitize=undefined", "-fsanitize-undefined-trap-on-error", *flags),
            *(str(ROOT / "tests/firmware/host.cpp"), str(SKETCH / "firmware.cpp")),
        )
        library.lc_new.restype = ctypes.c_void_p
        library.lc_receive.restype = ctypes.c_size_t
        library.lc_tripped.restype = library.lc_output.restype = ctypes.c_bool
        library.lc_boot.restype = ctypes.c_uint32
        built[name] = library
    return built


class HostFirmware:
    """介面和 ``SimulatedFirmware`` 相同，實際執行 C++ 的核心。時間以微秒的整數傳遞。"""

    def __init__(self, library, clock, salt=0):
        self._library, self._clock, self._start = library, clock, clock()
        self._self = ctypes.c_void_p(library.lc_new(ctypes.c_uint32(salt)))
        self._out = ctypes.create_string_buffer(4096)
        self.inputs = {}
        client = Client(Loopback(self, sleep=lambda s: None), clock=clock)
        self.channels = tuple(client.describe(n) for n in range(client.open().channels))
        self._library.lc_delete(self._self)
        self._self = ctypes.c_void_p(library.lc_new(ctypes.c_uint32(salt)))

    def _sync(self):
        microseconds = round((self._clock() - self._start) * 1e6)
        self._library.lc_time(self._self, ctypes.c_uint64(microseconds))

    def poll(self):
        self._sync()
        self._library.lc_poll(self._self)

    def receive(self, data):
        self._sync()
        for index, channel in enumerate(getattr(self, "channels", ())):
            if channel.direction is Direction.INPUT and channel.name in self.inputs:
                value = ctypes.c_float(self.inputs[channel.name])
                self._library.lc_input(self._self, index, value)
        size = self._library.lc_receive(self._self, data, ctypes.c_size_t(len(data)), self._out)
        return self._out.raw[:size]

    @property
    def tripped(self):
        return self._library.lc_tripped(self._self)

    @property
    def outputs(self):
        found = {}
        for index, channel in enumerate(self.channels):
            value = ctypes.c_float()
            if self._library.lc_output(self._self, index, ctypes.byref(value)):
                digital = channel.kind is ChannelKind.DIGITAL
                found[channel.name] = bool(value.value) if digital else value.value
        return found

    @property
    def violations(self):
        return self._library.lc_violations(self._self)


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture(params=BOARDS)
def board(request, libraries):
    clock = FakeClock()
    firmware = HostFirmware(libraries[request.param], clock, salt=7)
    firmware.clock = clock
    firmware.name = request.param
    return firmware


def client_of(firmware):
    return Client(Loopback(firmware, sleep=firmware.clock.sleep), clock=firmware.clock, timeout=0.5)


# --- 核心和參考實作相同 ---


def test_wire_format_matches_the_vectors(board):
    names = {v["name"]: v for v in VECTORS}
    hello = bytes.fromhex(names["HELLO"]["wire"])
    (reply,) = Decoder().feed(board.receive(hello))
    assert (reply.type, reply.session, reply.sequence) == (0x81, 8, 0x12345678)
    # 回應由另一份實作重新編碼後，每個位元組都相同。
    assert encode(reply) == board.receive(hello)
    for vector in VECTORS[1:]:  # 其餘使用別的連線代碼：要求以正確的格式拒絕，回應不處理
        answer = board.receive(bytes.fromhex(vector["wire"]))
        if vector["type"] >= 0x80:
            assert answer == b""
        else:
            refused = Frame(0xFF, vector["session"], vector["sequence"], b"\x03")
            assert answer == encode(refused), vector["name"]


def test_vectors_are_produced_by_the_firmware(board):
    """對照資料中確認的回應沒有板子的內容，連線代碼相同時應逐位元組相同。"""
    vector = {v["name"]: v for v in VECTORS}
    session = 2864434397
    firmware = HostFirmware(board._library, board.clock, salt=session - 1)
    (reply,) = Decoder().feed(firmware.receive(bytes.fromhex(vector["HELLO"]["wire"])))
    assert reply.session == session
    setup = Frame(MessageType.SETUP, session, 2, pack_setup(500, {0: 0.0}))
    assert firmware.receive(encode(setup)) == bytes.fromhex(vector["SETUP 的回應"]["wire"])


def reference_of(board):
    """通道與名稱相同的 Python 參考實作。"""
    reference = SimulatedFirmware(board.channels, clock=board.clock, salt=7)
    reference._welcome = lambda: Welcome(len(board.channels), board.name, "0.1.0").pack()
    return reference


def random_request(rng, channels, session, sequence):
    """大多是合理的要求，其中一部分有各種錯誤。"""

    def value(index):
        channel = channels[index % len(channels)]
        if rng.random() < 0.04:
            return rng.choice((math.nan, math.inf, -1.0, 0.5, 6.0, -0.0, 1.0000001, 3.3000002))
        if channel.direction is Direction.INPUT:
            return 0.0
        if channel.kind is ChannelKind.DIGITAL:
            return float(rng.random() < 0.5)
        maximum = channel.maximum if channel.kind is ChannelKind.ANALOG else 1.0
        return rng.choice((0.0, maximum, rng.uniform(0, maximum)))

    def pick(count):
        return [rng.randrange(len(channels) + (rng.random() < 0.02)) for _ in range(count)]

    kind = rng.choices((1, 2, 3, 4, 5, 6, 0x80), (1, 2, 5, 8, 20, 1, 1))[0]
    payload = b""
    if kind == 1:
        session, sequence = 0, rng.randrange(4)
    elif kind == 2:
        payload = bytes(pick(1 if rng.random() < 0.9 else rng.randrange(3)))
    elif kind == 3:
        selected = {n: value(n) for n in pick(rng.randrange(8))}
        payload = pack_setup(rng.choice((0, 1, 125, 500, 65535)), selected)
    elif kind == 4:
        payload = bytes(pick(rng.choice((0, 1, 2, 5, 30, 31, MAX_PAYLOAD))))
    elif kind == 5:
        payload = pack_items({n: value(n) for n in pick(rng.randrange(5))})
    if rng.random() < 0.02:
        payload = payload[:-1] if rng.random() < 0.5 else (payload + payload[-5:])[:MAX_PAYLOAD]
    return Frame(kind, session, sequence, payload, version=2 if rng.random() < 0.01 else 1)


@pytest.mark.parametrize("seed", range(6))
def test_random_sessions_match_the_reference(board, seed):
    rng = random.Random(seed)
    clock = board.clock
    reference = reference_of(board)
    session, sequence, seen = 0, 0, set()
    selected = []
    for _ in range(4000):
        # 1/64 秒的倍數：以浮點數和整數微秒都能精確表示，因此剛好到期的時刻也能比對。
        clock.now += rng.choice((0, 1, 7, 8, 32)) / 64
        if rng.random() < 0.3:
            board.poll()
            reference.poll()
        for channel in board.channels:
            if channel.direction is Direction.INPUT and rng.random() < 0.1:
                digital = channel.kind is ChannelKind.DIGITAL
                level = float(rng.random() < 0.5) if digital else rng.uniform(-1, 6)
                board.inputs[channel.name] = reference.inputs[channel.name] = level
        sequence += rng.choice((1, 1, 1, 1, 1, 1, 0, -1, 3))
        frame = random_request(rng, board.channels, session, max(sequence, 0))
        if selected and frame.type in (4, 5) and rng.random() < 0.9:  # 多數使用已選用的通道
            wanted = Direction.INPUT if frame.type == 4 else Direction.OUTPUT
            usable = [n for n in selected if board.channels[n].direction is wanted]
            some = rng.sample(usable, rng.randrange(len(usable) + 1))
            payload = bytes(some)
            if frame.type == 5:
                safe = rng.random() < 0.4
                payload = pack_items(
                    {n: reference._selected[n] if safe else rng.randrange(2) for n in some}
                )
            frame = Frame(frame.type, session, frame.sequence, payload)
        data = encode(frame)
        if rng.random() < 0.05:  # 損壞的封包
            damaged = bytearray(data)
            damaged[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            data = bytes(damaged) + b"\0"
        answer = board.receive(data)
        assert answer == reference.receive(data), frame
        assert board.outputs == reference.outputs, frame
        assert board.tripped == reference.tripped
        for reply in Decoder().feed(answer):
            seen.add((reply.type, reply.payload if reply.type == 0xFF else b""))
            if reply.type == 0x81 and rng.random() < 0.5:
                session, sequence = reply.session, 0
            if reply.type == 0x83:
                selected = list(reference._selected)
    assert board.violations == 0
    # 每一種接受的回應與拒絕的原因都實際發生過。
    assert {code for kind, (code, *_) in ((k, p) for k, p in seen if k == 0xFF)} == set(range(1, 8))
    assert {kind for kind, _ in seen} == {0x81, 0x82, 0x83, 0x84, 0x85, 0xFF}


def test_noise_and_split_frames_match_the_reference(board):
    rng = random.Random(9)
    stream = b"".join(
        rng.choice(
            (
                encode(Frame(1, 0, rng.getrandbits(32))),
                bytes(rng.randrange(256) for _ in range(rng.randrange(300))),
                b"\x01" * rng.choice((142, 143, 144, 255, 256, 257, 400)),
                encode(Frame(2, 1, 1, bytes(range(1, MAX_PAYLOAD + 1)))),
                # 填滿緩衝區的內容本身正確，後面還有多餘的資料
                encode(Frame(2, 1, 1, bytes(range(1, MAX_PAYLOAD + 1))))[:-1] + b"\x01\0",
            )
        )
        for _ in range(3000)
    )
    reference = reference_of(board)
    while stream:
        size = rng.randrange(1, 100)
        chunk, stream = stream[:size], stream[size:]
        assert board.receive(chunk) == reference.receive(chunk)


def test_truncated_frame_is_not_completed_by_the_previous_one(board):
    wire = encode(Frame(MessageType.HELLO, 0, 0x01020304))
    for length in range(1, len(wire) - 1):
        assert board.receive(wire) != b""  # 緩衝區留有完整的內容
        assert board.receive(wire[:length] + b"\0") == b""


def test_session_is_never_zero(libraries):
    firmware = HostFirmware(libraries["Arduino Uno"], FakeClock(), salt=0xFFFFFFFF)
    (reply,) = Decoder().feed(firmware.receive(encode(Frame(MessageType.HELLO, 0, 5))))
    assert reply.session == 1


def test_watchdog_with_the_client(board):
    client = client_of(board)
    welcome = client.open()
    assert welcome.board == board.name
    index = {c.name: n for n, c in enumerate(board.channels)}
    client.setup(0.2, {index["DO13"]: 1.0, index["PWM4" if board.name == "ESP32" else "PWM3"]: 0.0})
    assert board.outputs == {}  # 開機與設定都不驅動腳位
    client.write({index["DO13"]: 0.0})
    board.clock.sleep(0.2)
    board.poll()
    assert board.outputs == {"DO13": True} and board.tripped
    with pytest.raises(DeviceStateError, match="看門狗"):
        client.write({index["DO13"]: 0.0})


# --- 腳位的清單 ---


def test_channel_table(board):
    names = [channel.name for channel in board.channels]
    assert len(set(names)) == len(names)
    pins = {channel.name: int(channel.pin[1:]) for channel in board.channels}
    outputs = {pins[c.name] for c in board.channels if c.direction is Direction.OUTPUT}
    for name, pin in pins.items():
        assert int(re.sub("[A-Z]", "", name)) == (
            pin - 14 if name[:2] == "AI" and pin < 20 else pin
        )
    if board.name == "ESP32":
        reserved = {0, 1, 3, 5, *range(6, 12), 12, 14, 15, 16, 17}
        assert not outputs & {34, 35, 36, 39}
        assert {pins[n] for n in names if n[:2] == "AI"} <= set(range(32, 40))  # ADC1
        assert {pins[n] for n in names if n[:2] == "AO"} == {25, 26}  # DAC
        assert sum(n[:3] == "PWM" for n in names) <= 16
    else:
        reserved = {0, 1}
        assert {pins[n] for n in names if n[:3] == "PWM"} == {3, 5, 6, 9, 10, 11}
        assert not any(n[:2] == "AO" for n in names)
    assert not reserved & set(pins.values())
    analog = {c.maximum for c in board.channels if c.kind is ChannelKind.ANALOG}
    assert analog == {3.3 if board.name == "ESP32" else 5.0}


# --- 開機次數 ---


def test_every_boot_is_counted_even_when_power_fails(libraries):
    library = libraries["Arduino Uno"]
    rng = random.Random(4)
    for start in (b"\xff", b"\0"):
        memory = ctypes.create_string_buffer(start * 64, 64)
        used = []
        for _ in range(5000):
            if rng.random() < 0.3:  # 寫入到一半斷電，這次的值沒有使用
                library.lc_boot(memory, rng.randrange(4))
            used.append(library.lc_boot(memory, 4))
        assert used[0] == 1
        assert all(b > a for a, b in zip(used, used[1:], strict=False))
    writes = [0] * 64
    for _ in range(1600):
        before = memory.raw
        library.lc_boot(memory, 4)
        for n in range(64):
            writes[n] += before[n] != memory.raw[n]
    assert max(writes) <= 100  # 平均分散到 16 個位置


# --- Uno 的執行檔 ---


@pytest.fixture(scope="module")
def uno_library(tmp_path_factory):
    elf = ROOT / "firmware/.pio/build/uno/firmware.elf"
    if not elf.exists():
        pytest.skip("沒有編譯好的 Uno 韌體：在 firmware 執行 pio run -e uno")
    sources = [p for p in SKETCH.iterdir() if p.suffix in (".h", ".cpp", ".ino")]
    if elf.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        pytest.fail("Uno 韌體比原始碼舊：在 firmware 重新執行 pio run -e uno")
    compiler = shutil.which("gcc")
    if compiler is None or not Path("/usr/include/simavr/sim_avr.h").exists():
        pytest.skip("沒有 simavr（libsimavr-dev）")
    source = str(ROOT / "tests/firmware/uno.c")
    library = build(
        tmp_path_factory.mktemp("uno") / "uno.so",
        *(compiler, "-O2", source, "-Wl,--no-as-needed", "-lsimavr", "-lelf"),
    )
    library.uno_new.restype = ctypes.c_void_p
    library.uno_time.restype = ctypes.c_double
    library.uno_memory.restype = ctypes.c_uint8
    library.elf_path = str(elf).encode()
    return library


class Uno:
    """在 simavr 中執行的 Uno；時間是模擬的時間。也是 ``Client`` 使用的傳輸。"""

    # 腳位所在的埠、位元，以及 PWM 的比較暫存器、控制暫存器與啟用的位元
    PWM = {
        3: (0xB4, 0xB0, 5),
        5: (0x48, 0x44, 5),
        6: (0x47, 0x44, 7),
        9: (0x88, 0x80, 7),
        10: (0x8A, 0x80, 5),
        11: (0xB3, 0xB0, 7),
    }

    def __init__(self, library):
        self._library = library
        self._self = ctypes.c_void_p(library.uno_new(library.elf_path))
        self._out = ctypes.create_string_buffer(8192)

    def clock(self):
        return self._library.uno_time(self._self)

    def send(self, data):
        self._library.uno_send(self._self, data, len(data))

    def receive(self, timeout):
        assert self._library.uno_run(self._self, math.ceil(timeout * 1e6), True)
        size = self._library.uno_receive(self._self, self._out)
        return self._out.raw[:size]

    def run(self, seconds):
        assert self._library.uno_run(self._self, round(seconds * 1e6), False)

    def reset(self):
        self._library.uno_reset(self._self)

    def analog(self, channel, volts):
        self._library.uno_analog(self._self, channel, round(volts * 1000))

    def digital(self, pin, level):
        port, bit = (b"D", pin) if pin < 8 else (b"B", pin - 8)
        self._library.uno_digital(self._self, ctypes.c_char(port), bit, level)

    def _bit(self, address, bit):
        return self._library.uno_memory(self._self, address) >> bit & 1

    def pin(self, pin):
        """輸出的電位或占空比；高阻抗時傳回 None。"""
        direction, output, bit = (0x2A, 0x2B, pin) if pin < 8 else (0x24, 0x25, pin - 8)
        if not self._bit(direction, bit):
            return None
        if pin in self.PWM:
            compare, control, enable = self.PWM[pin]
            if self._bit(control, enable):
                return self._library.uno_memory(self._self, compare) / 255
        return self._bit(output, bit)


@pytest.fixture
def uno(uno_library):
    return Uno(uno_library)


def connected(uno, watchdog, channels):
    client = Client(uno, clock=uno.clock, timeout=0.5)
    welcome = client.open(5.0)
    table = [client.describe(n) for n in range(welcome.channels)]
    index = {channel.name: n for n, channel in enumerate(table)}
    client.setup(watchdog, {index[name]: safe for name, safe in channels.items()})
    return client, index, table


def test_uno_channels_match_the_table(uno, libraries):
    client, _, table = connected(uno, 1, {})
    host = HostFirmware(libraries["Arduino Uno"], FakeClock())
    assert [c.name for c in table] == [c.name for c in host.channels]
    assert [c.pin for c in table[:7]] == ["A0", "A1", "A2", "A3", "A4", "A5", "D2"]
    assert client.discarded == 0
    assert all(uno.pin(n) is None for n in range(2, 14))  # 還沒有驅動任何腳位


def test_uno_drives_pins_and_reads_inputs(uno):
    outputs = {"PWM3": 0.0, "PWM5": 0.0, "PWM6": 0.0, "PWM9": 0.0, "PWM10": 0.0, "PWM11": 0.0}
    outputs |= {"DO4": 1.0, "DO13": 0.0}
    inputs = {"AI0": 0.0, "AI5": 0.0, "DI2": 0.0, "DI12": 0.0}
    client, index, _ = connected(uno, 1, outputs | inputs)
    rng = random.Random(5)
    for _ in range(40):
        values = {
            name: rng.choice((0.0, 1.0, rng.random())) if name[0] == "P" else rng.randrange(2)
            for name in outputs
        }
        client.write({index[name]: value for name, value in values.items()})
        for name, value in values.items():
            got = uno.pin(int(re.sub("[A-Z]", "", name)))
            assert got == pytest.approx(value, abs=0.5 / 255 + 1e-6), name
        volts, level = [rng.uniform(0, 5) for _ in range(2)], [rng.randrange(2) for _ in range(2)]
        uno.analog(0, volts[0])
        uno.analog(5, volts[1])
        uno.digital(2, level[0])
        uno.digital(12, level[1])
        elapsed, (a0, a5, d2, d12) = client.read([index[n] for n in inputs])
        # simavr 以 1023 而不是 1024 換算，因此容許兩個刻度。
        assert (a0, a5) == pytest.approx(volts, abs=2 * 5 / 1024)
        assert [d2, d12] == level
        assert elapsed == pytest.approx(uno.clock(), abs=0.02)
    assert client.discarded == 0


def test_uno_watchdog(uno):
    client, index, _ = connected(uno, 0.3, {"DO13": 0.0, "PWM9": 0.2})
    for _ in range(5):  # 持續收到命令時不動作
        client.write({index["DO13"]: 1, index["PWM9"]: 0.8})
        uno.run(0.28)
        assert uno.pin(13) == 1
    uno.run(0.03)
    assert uno.pin(13) == 0
    assert uno.pin(9) == pytest.approx(0.2, abs=1 / 255)
    with pytest.raises(DeviceStateError, match="看門狗"):
        client.write({index["DO13"]: 1})


def test_uno_longest_frames_are_not_lost(uno):
    names = [f"DI{n}" for n in range(2, 13)] + [f"AI{n}" for n in range(6)]
    client, index, _ = connected(uno, 1, dict.fromkeys(names, 0.0))
    indices = [index[name] for name in names]
    assert len(client.read((indices * 2)[:30])[1]) == 30
    # 內容最長的要求超過硬體的 64 個位元組緩衝區，只有及時處理才不會遺失。
    long = Frame(MessageType.READ, client._session, client._sequence + 1, bytes(MAX_PAYLOAD))
    for _ in range(5):
        uno.send(encode(long))
    (reply,) = Decoder().feed(uno.receive(0.2))
    assert (reply.type, reply.payload) == (0xFF, b"\x04")


def test_uno_changes_the_use_of_a_pin(uno):
    client, index, _ = connected(uno, 1, {"PWM9": 0.0})
    client.write({index["PWM9"]: 0.5})
    client.setup(1, {index["DI9"]: 0.0})
    assert uno.pin(9) is None
    uno.digital(9, 1)
    assert client.read([index["DI9"]])[1] == (1.0,)
    client.setup(1, {index["DO9"]: 0.0})
    client.write({index["DO9"]: 1})
    assert uno.pin(9) == 1
    client.setup(1, {index["PWM9"]: 0.0})
    assert uno.pin(9) is None  # 設定本身不驅動，等第一次寫入


def test_uno_restart_uses_a_new_session(uno):
    sessions = []
    for _ in range(4):
        client, index, _ = connected(uno, 1, {"DO13": 0.0})
        client.write({index["DO13"]: 1})
        sessions.append(client._session)
        uno.reset()
        uno.run(0.05)
        assert uno.pin(13) is None
        with pytest.raises(DeviceLostError, match="重新啟動"):
            client.write({index["DO13"]: 1})
    assert sessions == [(boot << 16) + 1 for boot in range(1, 5)]
