"""控制板的韌體：核心在電腦上編譯，和 Python 的參考實作比對；Uno 的執行檔以 simavr 執行。

沒有使用任何實際的控制板。沒有 C++ 編譯器時略過；simavr 的部分另外需要先編譯韌體，
見 ``docs/TESTING.md``。
"""

import ctypes
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_controller_code import (
    AVERAGE,
    CONSTANT,
    DELAY,
    FILTER,
    FIR,
    GAIN,
    LOOPS,
    PID,
    SECTIONS,
    TIMED,
    Harness,
    check_encoder_loop,
    encoder_loop,
    pendulum_loop,
    simulate,
)

from labcontrol.apps.controller_code import UNO_MEMORY, generate_controller
from labcontrol.apps.hardware import needs, propose
from labcontrol.apps.lockstep import Lockstep
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.client import Client
from labcontrol.io.device import (
    ChannelKind,
    DeviceError,
    DeviceLostError,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
)
from labcontrol.io.protocol import (
    MAX_INPUTS,
    MAX_OUTPUTS,
    MAX_PAYLOAD,
    ControllerInfo,
    Decoder,
    Frame,
    MessageType,
    Welcome,
    encode,
    pack_items,
    pack_setup,
    pack_step,
)
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

MAX_RATE = 40000
"""``docs/FIRMWARE.md`` 列出的 Uno 每秒最多的計數。"""

ROOT = Path(__file__).parents[1]
SKETCH = ROOT / "firmware" / "labcontrol"
CORE = [
    ROOT / "tests/firmware/host.cpp",
    *(SKETCH / name for name in ("firmware.cpp", "lc_sha256.cpp", "lan_server.cpp", "mqtt_link.cpp")),
]
VERSION = "0.7.0"
VECTORS = json.loads((ROOT / "tests/data/protocol/v1.json").read_text(encoding="utf-8"))
UNO, ESP32 = "-DARDUINO_AVR_UNO", "-DCONFIG_IDF_TARGET_ESP32"
BOARDS = {  # 板子、是否加入控制器程式、計數的位元數
    "Arduino Uno": (UNO, False, 16),
    "ESP32": (ESP32, False, 16),
    "Arduino Uno＋控制器": (UNO, True, 32),
    "ESP32＋控制器": (ESP32, True, 32),
}


def pi_controller():
    """PI 控制器，另把第一個輸入乘以 -0.5 輸出。``PythonPI`` 是手寫的對照。"""
    harness = Harness()
    a, b = harness.input(), harness.input()
    pid = {"timing": "discrete", "period": 0.1, "kp": 2.0, "ki": 3.0}
    harness.output(harness.add(PID, pid, a, b))
    harness.output(harness.add(GAIN, {"gain": -0.5}, a))
    return generate_controller(*harness.build())


PI = pi_controller()


class PythonPI:
    """和 ``pi_controller`` 相同的差分方程，以單精度計算，不經過產生的程式與模擬引擎。"""

    info = ControllerInfo(2, 2, PI.id)
    count = 0

    def reset(self):
        self.integral = np.float32(0)

    def step(self, inputs):
        self.count += 1
        with np.errstate(all="ignore"):
            a, b = np.array(inputs, np.float32)
            error = a - b
            output = np.float32(2) * error + self.integral
            self.integral += np.float32(0.1) * (np.float32(3) * error)
            return float(output), float(np.float32(-0.5) * a)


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
    (folder / "controller.cpp").write_text(PI.source, encoding="utf-8")
    for number, (name, (flag, controller, bits)) in enumerate(BOARDS.items()):
        sources = [*CORE, SKETCH / "no_controller.cpp"]
        sources += [folder / "controller.cpp"] if controller else []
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
            *("-fsanitize=undefined", "-fsanitize-undefined-trap-on-error", flag),
            f"-I{SKETCH}",
            *([f"-DLC_COUNTER_BITS={bits}"] if bits != 16 else []),  # 16 是 config.h 的預設
            *map(str, sources),
        )
        built[name] = prepare(library)
    return built


def prepare(library):
    library.lc_new.restype = ctypes.c_void_p
    library.lc_receive.restype = ctypes.c_size_t
    library.lc_tripped.restype = library.lc_output.restype = ctypes.c_bool
    library.lc_boot.restype = ctypes.c_uint32
    library.lc_counting.restype = ctypes.c_uint64
    library.lc_phase.argtypes = [ctypes.c_bool] * 2
    library.lc_phase.restype = ctypes.c_uint8
    library.lc_step.restype = ctypes.c_int8
    if hasattr(library, "lc_secure"):  # 只有 ESP32 有網路
        library.lc_secure.restype = library.lc_serve.restype = ctypes.c_bool
    return library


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

    def secure(self, key):
        return bool(self._library.lc_secure(self._self, key.encode()))

    def serve(self, port):
        """處理一次網路的資料。"""
        self._sync()
        self._set_inputs()
        return bool(self._library.lc_serve(self._self, ctypes.c_uint16(port)))

    def _sync(self):
        microseconds = round((self._clock() - self._start) * 1e6)
        self._library.lc_time(self._self, ctypes.c_uint64(microseconds))

    def poll(self):
        self._sync()
        self._library.lc_poll(self._self)

    def receive(self, data, link=0):
        """``link`` 是資料的來源：0 是 USB；ESP32 另有 1 與 2 兩個須證明身分的來源。"""
        self._sync()
        self._set_inputs()
        size = self._library.lc_receive(
            self._self, ctypes.c_uint8(link), data, ctypes.c_size_t(len(data)), self._out
        )
        return self._out.raw[:size]

    def _set_inputs(self):
        for index, channel in enumerate(getattr(self, "channels", ())):
            if channel.direction is Direction.INPUT and channel.name in self.inputs:
                value = self.inputs[channel.name]
                if channel.kind is ChannelKind.COUNTER:
                    self._library.lc_count(self._self, index, ctypes.c_uint32(value))
                else:
                    self._library.lc_input(self._self, index, ctypes.c_float(value))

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
    def counting(self):
        """正在計數的通道。"""
        found = self._library.lc_counting(self._self)
        return {n for n in range(len(self.channels)) if found >> n & 1}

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
    firmware.name = request.param.partition("＋")[0]
    firmware.controller = PythonPI() if BOARDS[request.param][1] else None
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


def conflict(a, b):
    """Uno 的 9 與 10 共用計時器 1。"""
    return {a.name, b.name} in ({"PWM9", "SERVO10"}, {"SERVO9", "PWM10"})


def reference_of(board):
    """通道與名稱相同的 Python 參考實作。"""
    reference = SimulatedFirmware(
        board.channels,
        clock=board.clock,
        salt=7,
        controller=board.controller,
        conflict=conflict if board.name == "Arduino Uno" else lambda a, b: False,
    )
    reference._welcome = lambda: Welcome(len(board.channels), board.name, VERSION).pack()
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
        if channel.kind is ChannelKind.SERVO:
            return rng.choice((0.0, 0.0005, 0.0025, 0.0026, rng.uniform(0.0004, 0.0026)))
        maximum = channel.maximum if channel.kind is ChannelKind.ANALOG else 1.0
        return rng.choice((0.0, maximum, rng.uniform(0, maximum)))

    def pick(count):
        return [rng.randrange(len(channels) + (rng.random() < 0.02)) for _ in range(count)]

    kind = rng.choices((1, 2, 3, 4, 5, 6, 7, 8, 9, 0x80), (1, 2, 5, 8, 20, 1, 2, 20, 1, 1))[0]
    payload = b""
    if kind == 1:
        session, sequence = 0, rng.randrange(4)
    elif kind == 2:
        payload = bytes(pick(1 if rng.random() < 0.9 else rng.randrange(3)))
    elif kind == 3:
        selected = {n: value(n) for n in pick(rng.randrange(8))}
        if rng.random() < 0.3:  # 共用計時器的通道
            near = [n for n, c in enumerate(channels) if c.name[-2:] in ("M9", "O9", "10")]
            selected |= {n: 0.0 for n in rng.sample(near, min(len(near), 2))}
        if rng.random() < 0.3:  # 使用兩支腳位的通道
            counters = [n for n, c in enumerate(channels) if c.kind is ChannelKind.COUNTER]
            selected[rng.choice(counters)] = 0.0
        payload = pack_setup(rng.choice((0, 1, 125, 500, 65535)), selected)
    elif kind == 4:
        payload = bytes(pick(rng.choice((0, 1, 2, 5, 30, 31, MAX_PAYLOAD))))
    elif kind == 5:
        payload = pack_items({n: value(n) for n in pick(rng.randrange(5))})
    elif kind == 7:
        payload = (PI.id if rng.random() < 0.9 else rng.getrandbits(32)).to_bytes(4, "little")
    elif kind == 8:
        payload = pack_step(rng.randrange(3), [0.0] * rng.choice((0, 2, 2, 3)))
    if rng.random() < 0.02:
        payload = payload[:-1] if rng.random() < 0.5 else (payload + payload[-5:])[:MAX_PAYLOAD]
    return Frame(kind, session, sequence, payload, version=2 if rng.random() < 0.01 else 1)


@pytest.mark.parametrize("seed", range(6))
def test_random_sessions_match_the_reference(board, seed):
    rng = random.Random(seed)
    clock = board.clock
    reference = reference_of(board)
    session, sequence, seen, counted = 0, 0, set(), 0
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
                if channel.kind is ChannelKind.COUNTER:
                    size = 2 ** rng.choice((3, 15, 16, 31, 33))
                    level = rng.choice((-size, size - 1, size, rng.randint(-size, size)))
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
        if frame.type == 8 and board.controller and rng.random() < 0.95:  # 多數是下一步或重送
            number = (reference._next or 0) + rng.choices((0, -1, 1, -2), (12, 6, 1, 1))[0]
            odd = (math.nan, math.inf, 3e38, -3e38)
            inputs = [
                rng.choice(odd) if rng.random() < 0.02 else rng.uniform(-5, 5) for _ in range(2)
            ]
            frame = Frame(8, session, frame.sequence, pack_step(max(number, 0), inputs))
        data = encode(frame)
        if rng.random() < 0.05:  # 損壞的封包
            damaged = bytearray(data)
            damaged[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            data = bytes(damaged) + b"\0"
        answer = board.receive(data)
        assert answer == reference.receive(data), frame
        assert board.outputs == reference.outputs, frame
        assert board.tripped == reference.tripped
        assert board.counting == {
            n for n in reference._selected if board.channels[n].kind is ChannelKind.COUNTER
        }
        counted += len(board.counting)
        for reply in Decoder().feed(answer):
            seen.add((reply.type, reply.payload if reply.type == 0xFF else b""))
            if reply.type == 0x81 and rng.random() < 0.5:
                session, sequence = reply.session, 0
            if reply.type == 0x83:
                selected = list(reference._selected)
    assert board.violations == 0
    assert counted > 100
    # 每一種接受的回應與拒絕的原因都實際發生過。
    codes = {code for kind, (code, *_) in ((k, p) for k, p in seen if k == 0xFF)}
    kinds = {kind for kind, _ in seen}
    if board.controller:
        assert codes - {11} == set(range(1, 11))
        assert kinds == {*range(0x81, 0x89), 0xFF}
        assert board.controller.count > 200
    else:
        assert codes - {11} == set(range(1, 10))
        assert kinds == {*range(0x81, 0x87), 0xFF}
    assert (11 in codes) == (board.name == "Arduino Uno")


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


# --- 控制器 ---


def test_firmware_without_a_controller(board):
    client = client_of(board)
    client.open()
    if board.controller:
        assert client.controller() == ControllerInfo(2, 2, PI.id)
        return
    assert client.controller() is None
    with pytest.raises(DeviceStateError, match="沒有這個控制器"):
        client.reset_controller(0)


def test_first_step_has_no_previous_result(board):
    # 步數減 1 會由 0 繞回最大值，不可當成重送而傳回重設前的結果。
    if board.controller is None:
        return
    client = client_of(board)
    client.open()
    client.reset_controller(PI.id)
    client.step_controller(0, (1, 0), 2)
    client.reset_controller(PI.id)
    with pytest.raises(DeviceError, match="步數不連續"):
        client.step_controller(0xFFFFFFFF, (1, 0), 2)


def test_largest_controller(libraries, tmp_path):
    """輸入與輸出都是最大的數量；每個輸出只和對應的輸入有關，因此錯位會被發現。"""
    harness = Harness()
    a = harness.input((MAX_INPUTS,))
    harness.output(harness.add(GAIN, {"gain": 2}, a))
    harness.output(harness.add(CONSTANT, {"value": 7}))
    code = generate_controller(*harness.build())
    (tmp_path / "controller.cpp").write_text(code.source, encoding="utf-8")
    sources = [*CORE, tmp_path / "controller.cpp"]
    library = build(
        tmp_path / "host.so",
        *(shutil.which("g++") or shutil.which("clang++"), "-std=c++11", "-O1", ESP32),
        *("-fsanitize=undefined", "-fsanitize-undefined-trap-on-error", f"-I{SKETCH}"),
        *map(str, sources),
    )
    prepare(library)
    firmware = HostFirmware(library, FakeClock())
    firmware.clock = firmware._clock
    client = client_of(firmware)
    client.open()
    assert client.controller() == ControllerInfo(MAX_INPUTS, MAX_OUTPUTS, code.id)
    client.reset_controller(code.id)
    inputs = [0.5 * n - 3 for n in range(MAX_INPUTS)]
    assert client.step_controller(0, inputs, MAX_OUTPUTS) == (*(2 * u for u in inputs), 7)


# --- 腳位的清單 ---


def test_channel_table(board):
    names = [channel.name for channel in board.channels]
    assert len(set(names)) == len(names)
    counters = [c for c in board.channels if c.kind is ChannelKind.COUNTER]
    wires = {c.name: [int(pin[1:]) for pin in c.pins] for c in counters}
    if board.name == "ESP32":
        assert wires == {"CNT0": [18, 19], "CNT1": [22, 23], "CNT2": [34, 35]}
    else:
        assert wires == {"CNT0": [2, 3]}  # 只有這兩支腳位有外部中斷
    names = [name for name in names if name not in wires]
    pins = {c.name: int(c.pin[1:]) for c in board.channels if c not in counters}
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
        servos = sum(n[:5] == "SERVO" for n in names)
        assert servos == 4
        assert sum(n[:3] == "PWM" for n in names) + servos <= 16  # LEDC 的通道
    else:
        reserved = {0, 1}
        assert {pins[n] for n in names if n[:3] == "PWM"} == {3, 5, 6, 9, 10, 11}
        assert {pins[n] for n in names if n[:5] == "SERVO"} == {9, 10}  # 計時器 1
        assert not any(n[:2] == "AO" for n in names)
    assert not reserved & set(pins.values())
    analog = {c.maximum for c in board.channels if c.kind is ChannelKind.ANALOG}
    assert analog == {3.3 if board.name == "ESP32" else 5.0}


# --- 計數 ---


def phases(positions):
    """每個位置的 A 與 B：一個週期四格，A 領先 B 四分之一個週期。依波形的定義計算。"""
    quarter = np.asarray(positions) % 4
    return np.isin(quarter, (1, 2)), np.isin(quarter, (2, 3))


def test_quadrature_follows_the_position(libraries):
    library = libraries["Arduino Uno"]
    steps = np.random.default_rng(3).choice((-1, 0, 1), 5000)
    position = np.concatenate([[0], np.cumsum(steps)])
    codes = [library.lc_phase(bool(a), bool(b)) for a, b in zip(*phases(position), strict=True)]
    found = [library.lc_step(*pair) for pair in zip(codes, codes[1:], strict=False)]
    assert found == steps.tolist()
    # 兩相同時改變時無法判斷方向，不可猜測。
    assert [library.lc_step(n, (n + 2) % 4) for n in range(4)] == [0] * 4


def test_hardware_counter_is_extended_over_its_limit(libraries):
    """ESP32 的計數器到達正負 32767 時歸零；以逐格計數的模型比對累計值。"""
    limit = 32767
    rng = random.Random(2)
    total = hardware = last = found = 0
    resets = 0
    for _ in range(3000):
        drift = 1 if total < 40 * limit else -1  # 先往正、再往負，都會多次歸零
        change = rng.choice((0, 1, -1, 16383, -16383, drift * rng.randrange(16384)))
        total += change
        hardware += change
        while abs(hardware) >= limit:
            hardware -= math.copysign(limit, hardware)
            resets += 1
        found += libraries["ESP32"].lc_change(last, int(hardware), limit)
        last = int(hardware)
        assert found == total
    assert resets > 100


@pytest.mark.parametrize("total", [0, -2, 32767, 32768, -32769, 2**31, 2**24 + 1])
def test_count_is_read_through_the_client(board, total):
    client = client_of(board)
    client.open()
    counters = {n: c.minimum for n, c in enumerate(board.channels) if c.kind is ChannelKind.COUNTER}
    board.inputs = {board.channels[n].name: total for n in counters}
    client.setup(1, dict.fromkeys(counters, 0.0))
    bits = 32 if board.controller else 16
    wrapped = (ctypes.c_int32 if bits == 32 else ctypes.c_int16)(total).value
    assert set(counters.values()) == {-(2 ** (bits - 1))}
    assert client.read(list(counters), counters)[1] == (wrapped,) * len(counters)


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


def simavr_library(tmp_path_factory):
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
    library.uno_edges.restype = ctypes.c_uint
    return library


@pytest.fixture(scope="module")
def uno_library(tmp_path_factory):
    elf = ROOT / "firmware/.pio/build/uno/firmware.elf"
    if not elf.exists():
        pytest.skip("沒有編譯好的 Uno 韌體：在 firmware 執行 pio run -e uno")
    sources = [p for p in SKETCH.iterdir() if p.suffix in (".h", ".cpp", ".ino")]
    if elf.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        pytest.fail("Uno 韌體比原始碼舊：在 firmware 重新執行 pio run -e uno")
    library = simavr_library(tmp_path_factory)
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

    def encoder(self, times, positions):
        """排定編碼器在這些時刻（秒）轉到的位置；接在 D2（A 相）與 D3（B 相）。"""
        a, b = phases(positions)
        self._cycles = np.round(np.asarray(times) * 16e6).astype(np.uint32)  # 執行期間須保留
        self._phases = (a | b << 1).astype(np.uint8)
        self._library.uno_encoder(
            self._self, self._cycles.ctypes.data_as(ctypes.c_void_p),
            self._phases.ctypes.data_as(ctypes.c_void_p), len(self._cycles),
        )  # fmt: skip

    def turning(self):
        """還有幾次排定的變化。"""
        return self._library.uno_encoder_left(self._self)

    def run(self, seconds):
        assert self._library.uno_run(self._self, round(seconds * 1e6), False)

    def reset(self):
        self._library.uno_reset(self._self)

    def paint(self):
        """開機前填滿記憶體，之後才知道堆疊用到哪裡。"""
        self._library.uno_paint(self._self)

    def unused(self):
        """變數和堆疊之間，從來沒有寫入過的位元組數。"""
        memory = bytes(self._library.uno_memory(self._self, n) for n in range(0x100, 0x900))
        return max(len(run) for run in re.findall(b"\xa5+", memory))

    def analog(self, channel, volts):
        self._library.uno_analog(self._self, channel, round(volts * 1000))

    def digital(self, pin, level):
        port, bit = (b"D", pin) if pin < 8 else (b"B", pin - 8)
        self._library.uno_digital(self._self, ctypes.c_char(port), bit, level)

    def edges(self):
        """腳位 9 與 10 自上次呼叫之後的電位變化：（時刻，腳位，電位）。"""
        times = (ctypes.c_double * 4096)()
        pins, levels = (ctypes.c_uint8 * 4096)(), (ctypes.c_uint8 * 4096)()
        count = self._library.uno_edges(self._self, times, pins, levels)
        assert count < 4096
        return list(zip(times[:count], pins[:count], levels[:count], strict=True))

    def pulses(self, pin):
        """自上次呼叫之後的脈波：開始的時刻與寬度。另一支腳位的紀錄也會清除。"""
        edges = [(time, level) for time, which, level in self.edges() if which == pin]
        if edges and edges[-1][1]:  # 還沒結束的脈波不計，但不可一直維持高電位
            assert self.clock() - edges.pop()[0] < 0.0026
        assert [level for _, level in edges] == [1, 0] * (len(edges) // 2)
        return [(a[0], b[0] - a[0]) for a, b in zip(edges[::2], edges[1::2], strict=True)]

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


def simulated_port(uno, monkeypatch):
    """讓序列埠驅動使用 simavr 中的 Uno；傳回驅動的模組。"""
    from labcontrol.io import serial_port

    class Port:
        def __init__(self, port, timeout):
            pass

        send, receive = uno.send, uno.receive

        def close(self):
            pass

    monkeypatch.setattr(serial_port, "SerialTransport", Port)
    monkeypatch.setattr(serial_port, "Client", lambda t, timeout: Client(t, clock=uno.clock))
    return serial_port


LOW = -(2**15)


def test_uno_counts_an_encoder(uno):
    """來回轉動的編碼器，同時切換同一個埠的輸出與 PWM；每次讀到的計數都是當時的位置。"""
    uno.encoder([0], [2])  # 開始時 A、B 都是高電位，不可因此多計
    channels = {"CNT0": 0.0, "DO4": 0.0, "PWM5": 0.0, "SERVO9": 0.0}
    client, index, table = connected(uno, 1, channels)
    spec = table[index["CNT0"]]
    assert (spec.minimum, spec.maximum, spec.pin) == (LOW, 2**15 - 1, "D2+D3")
    steps = np.repeat(np.random.default_rng(1).choice((-1, 1), 60, p=(0.3, 0.7)), 250)
    position = np.cumsum(steps)
    times = uno.clock() + 0.001 + np.arange(len(steps)) * 1e-4  # 每秒 10,000 個計數
    uno.encoder(times, position + 2)
    seen = []
    while uno.turning():
        client.write({index["DO4"]: len(seen) % 2, index["PWM5"]: 0.3, index["SERVO9"]: 0.0015})
        before = uno.clock()
        count = client.read([index["CNT0"]], {index["CNT0"]: LOW})[1][0]
        during = position[(times > before - 2e-4) & (times < uno.clock() + 1e-4)]
        if len(during):
            assert during.min() - 1 <= count <= during.max() + 1
            seen.append(count)
        if len(seen) == 20:  # 重新設定不歸零，也不遺失
            client.setup(1, {index[name]: safe for name, safe in channels.items()})
    assert len(seen) > 80 and max(seen) - min(seen) > 1000
    assert client.read([index["CNT0"]], {index["CNT0"]: LOW})[1] == (position[-1],)
    assert uno.pin(2) is None and uno.pin(3) is None and client.discarded == 0
    # 沒有選用的期間不計數，再次選用時由原來的計數繼續。
    client.setup(1, {index["DI2"]: 0.0})
    uno.encoder(uno.clock() + np.arange(1, 102) * 1e-4, position[-1] + 2 + np.arange(1, 102))
    uno.run(0.02)
    client.setup(1, {index["CNT0"]: 0.0})
    uno.encoder(uno.clock() + np.arange(1, 8) * 1e-4, position[-1] + 103 - np.arange(1, 8))
    uno.run(0.01)
    assert client.read([index["CNT0"]], {index["CNT0"]: LOW})[1] == (position[-1] - 7,)


def test_uno_count_wraps(uno):
    uno.encoder([0], [0])
    client, index, _ = connected(uno, 1, {"CNT0": 0.0})
    uno.encoder(uno.clock() + 0.001 + np.arange(1, 40001) * 5e-5, np.arange(1, 40001))
    uno.run(2.01)
    assert not uno.turning()
    assert client.read([index["CNT0"]], {index["CNT0"]: LOW})[1] == (40000 - 65536,)


def test_uno_runs_a_model_with_an_encoder(uno, monkeypatch):
    """經由序列埠驅動即時執行模型：16 位元一再溢位，換算的角度仍是編碼器實際轉過的角度。"""
    pytest.importorskip("serial")
    serial_port = simulated_port(uno, monkeypatch)
    model = Model(load_library())
    period = {"period": 0.1}
    counter = model.add("labcontrol.hardware.counter_input", "計數", period)  # 其餘使用預設值
    reading = model.add("labcontrol.sensors.encoder_reading", "換算", {"pulses": 5000, **period})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    model.connect((counter, "y"), (reading, "count"))
    model.connect((counter, "y"), (scope, "u1"))
    model.connect((reading, "angle"), (scope, "u2"))

    uno.encoder([0], [0])
    device = serial_port.SerialDriver().identify("模擬")
    chosen = propose(needs(compile_model(model)), device.channels)
    assert set(chosen) == {"CNT0"}
    outputs = SafeOutputs(device, {}, command_timeout=60, clock=uno.clock)
    simulation = Simulation(compile_model(model), "0.1")
    # 較長的等待原本使用電腦的時間，這裡一律由模擬的時間前進。
    monkeypatch.setattr("labcontrol.engine.execution._PRECISE_WAIT", 1.0)
    # 至少 1 微秒：捨入成 0 時，模擬的時間不會前進。
    realtime = RealTime(outputs, clock=uno.clock, sleep=lambda s: uno.run(max(s, 1e-6)))
    with outputs, Execution(simulation, 4, realtime=realtime) as execution:
        outputs.connect("CNT0")
        turned = np.arange(1, 120001)
        times = uno.clock() + 0.05 + turned / 30000  # 每秒 30,000 個計數
        uno.encoder(times, turned)
        execution.start()
        assert execution.wait(10)
        assert execution.status.state is RunState.FINISHED, execution.status.error
    count, angle = (s.values for s in simulation.result["示波器"].series)
    assert count.min() < -30000 and count.max() > 30000
    seen = angle * 20000 / math.tau  # 5000 個脈波，4 倍
    assert seen == pytest.approx(np.round(seen), abs=1e-6) and seen[0] == 0
    # 每 0.1 s 轉 3000 格；讀取的時刻有幾毫秒的通訊延遲。
    assert np.diff(seen)[1:] == pytest.approx(3000, abs=30 * 5)
    assert seen[-1] == pytest.approx(3000 * 39.5, abs=30 * 20)


def test_uno_counter_uses_both_pins(uno):
    client, index, _ = connected(uno, 1, {"DO3": 0.0, "DO2": 0.0})
    client.write({index["DO3"]: 1, index["DO2"]: 1})
    for name in ("DI2", "DI3", "DO2", "DO3", "PWM3"):
        with pytest.raises(DeviceError, match="裝置拒絕要求"):
            client.setup(1, {index["CNT0"]: 0.0, index[name]: 0.0})
    assert uno.pin(2) == uno.pin(3) == 1  # 拒絕時不改變輸出
    client.setup(1, {index["CNT0"]: 0.0})
    assert uno.pin(2) is uno.pin(3) is None


LOADED = ("CNT0", "DO13", "PWM5", "SERVO9", "AI0")


def lost_counts(uno, client, index, rate, unevenness, seed, count=20000):
    """以固定的轉速送入，同時持續讀寫；傳回遺失的計數。

    ``unevenness`` 是每次變化的時刻偏離平均間隔的比例，因此最短的間隔是
    ``(1 - 2 * unevenness) / rate``。
    """
    counter = index["CNT0"]
    before = client.read([counter], {counter: LOW})[1][0]
    start = getattr(uno, "position", 0)
    offsets = np.random.default_rng(seed).uniform(-unevenness, unevenness, count)
    times = uno.clock() + 0.001 + (np.arange(1, count + 1) + offsets) / rate
    uno.position = start + count
    uno.encoder(times, start + np.arange(1, count + 1))
    while uno.turning():
        pulse = 0.0 if uno.turning() // 300 % 2 else 0.0015  # 停止脈波時會短暫關閉中斷
        client.write({index["DO13"]: 1, index["PWM5"]: 0.5, index["SERVO9"]: pulse})
        client.read([counter, index["AI0"]], {counter: LOW})
    uno.run(0.001)
    after = client.read([counter], {counter: LOW})[1][0]
    return count - (after - before) % 2**16


def test_uno_counts_up_to_the_documented_rate(uno):
    """``docs/FIRMWARE.md`` 的最高頻率：通訊持續進行，不遺失計數，也沒有逾時。"""
    uno.encoder([0], [0])
    client, index, _ = connected(uno, 1, dict.fromkeys(LOADED, 0.0))
    for seed in range(3):
        assert lost_counts(uno, client, index, MAX_RATE, 0.25, seed) == 0
    assert client.discarded == 0
    # 遠超過時確實會遺失，代表這個測試量得到。
    assert lost_counts(uno, client, index, 2.5 * MAX_RATE, 0.25, 0) > 0


@pytest.mark.parametrize("rate", [150e3, 250e3, 400e3, 1e6])
def test_uno_overload_returns_to_a_safe_state(uno, rate):
    """計數太快使主迴圈來不及執行時，輸出仍回到安全值，或由晶片重新開機回到高阻抗。"""
    uno.encoder([0], [0])
    client, index, _ = connected(uno, 0.2, {"CNT0": 0.0, "DO13": 0.0})
    client.write({index["DO13"]: 1})
    count = round(rate)
    uno.encoder(uno.clock() + np.arange(1, count + 1) / rate, np.arange(1, count + 1))
    uno.run(0.8)
    assert uno.turning() and uno.pin(13) in (0, None)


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


def quiet(uno):
    """執行到兩個脈波之間，並清除紀錄。計時器在 SERVO 模式時每 20 ms 由 0 開始。"""
    uno.edges()
    uno.run(0.021)
    edges = uno.edges()
    if edges:  # 上一個上升之後 5 ms 一定在兩個脈波之間
        start = max(time for time, _, level in edges if level)
        uno.run((start + 0.025 - uno.clock()) % 0.02 + 1e-6)
        uno.edges()


@pytest.mark.parametrize("pin", [9, 10])
def test_uno_servo_pulses(uno, pin):
    """由腳位的電位變化量測：每 20 ms 一個脈波，寬度是最接近命令的 0.5 微秒倍數。"""
    name = f"SERVO{pin}"
    client, index, _ = connected(uno, 1, {name: 0.0})
    client.write({index[name]: 0.0})
    uno.run(0.05)
    assert uno.edges() == [] and uno.pin(pin) == 0  # 停止脈波時驅動為低電位
    rng = random.Random(pin)
    for width in (0.0005, 0.0025, 0.0015, 0.0005, *(rng.uniform(0.0005, 0.0025) for _ in range(6))):
        quiet(uno)
        client.write({index[name]: width})
        for _ in range(4):  # 通訊持續進行，不可影響脈波
            uno.run(0.01)
            client.write({index[name]: width})
        found = uno.pulses(pin)
        assert len(found) >= 2
        starts, widths = zip(*found, strict=True)
        assert np.diff(starts) == pytest.approx(0.02, abs=1e-6)
        # 解析度 0.5 微秒，因此捨入後最多差一半；另加 simavr 執行一個指令的時間。
        rounded = round(width * 2e6) / 2e6
        assert widths == pytest.approx([rounded] * len(widths), abs=3e-7)


def test_uno_servo_never_sends_a_partial_pulse(uno):
    """在週期中的任何時刻改變或停止，每個脈波的寬度都是其中一個命令。"""
    client, index, _ = connected(uno, 1, {"SERVO9": 0.0, "SERVO10": 0.0})
    rng = random.Random(6)
    client.write({index["SERVO10"]: 0.0012})
    uno.run(0.03)
    uno.edges()
    stopped = 0
    for n in range(150):
        width = (0.0, 0.0009, 0.0021)[n % 3]
        client.write({index["SERVO9"]: width, index["SERVO10"]: 0.0012})
        stopped += width == 0 and uno.pin(9) == 0
        uno.run(rng.uniform(0, 0.025))
    uno.run(0.05)
    client.write({index["SERVO9"]: 0.0, index["SERVO10"]: 0.0})  # 停止後電位都是低
    uno.run(0.03)
    edges = uno.edges()
    assert stopped == 50
    for pin, allowed in ((9, (0.0009, 0.0021)), (10, (0.0012,))):
        found = [(time, level) for time, which, level in edges if which == pin]
        assert [level for _, level in found] == [1, 0] * (len(found) // 2)
        widths = [b[0] - a[0] for a, b in zip(found[::2], found[1::2], strict=True)]
        assert len(widths) > 50
        for width in widths:
            assert min(abs(width - w) for w in allowed) < 1e-6
        if pin == 10:  # 另一個伺服改變時，這一個的週期不變
            assert np.diff([t for t, level in found if level]) == pytest.approx(0.02, abs=1e-6)


@pytest.mark.parametrize("name", ["DO13", "DO8", "DO2"])
def test_uno_servo_is_not_affected_by_other_outputs(uno, name):
    """指示燈和伺服在同一個埠時，任何時刻切換都不影響脈波；腳位一直由計時器驅動。"""
    client, index, _ = connected(uno, 1, {"SERVO9": 0.0, name: 0.0})
    client.write({index["SERVO9"]: 0.0015, index[name]: 0.0})
    uno.run(0.05)
    quiet(uno)
    rng = random.Random(1)
    for n in range(150):
        client.write({index["SERVO9"]: 0.0015, index[name]: float(n % 2)})
        assert uno.pin(int(name[2:])) == n % 2
        assert uno._bit(0x80, 7) == 1  # COM1A1
        uno.run(rng.uniform(0, 0.025))
    starts, widths = zip(*uno.pulses(9), strict=True)
    assert len(widths) > 100 and widths == pytest.approx([0.0015] * len(widths), abs=1e-6)
    assert np.diff(starts) == pytest.approx(0.02, abs=1e-6)


def test_uno_servo_releases_the_pin_between_pulses(uno):
    """安全值是持續輸出脈波時，腳位改為其他用途也不可截斷脈波。"""
    client, index, _ = connected(uno, 1, {"SERVO9": 0.002})
    rng, count = random.Random(8), 0
    for _ in range(40):
        client.setup(1, {index["SERVO9"]: 0.002})
        client.write({index["SERVO9"]: 0.002})
        uno.run(rng.uniform(0.02, 0.06))
        client.setup(1, {index["DI9"]: 0.0})
        assert uno.pin(9) is None
        widths = [width for _, width in uno.pulses(9)]
        assert widths == pytest.approx([0.002] * len(widths), abs=1e-6)
        count += len(widths)
    assert count > 40


def test_uno_servo_watchdog(uno):
    """電腦停止送出命令後，一個停止脈波，另一個回到設定的安全位置。"""
    client, index, _ = connected(uno, 0.3, {"SERVO9": 0.0, "SERVO10": 0.0015})
    client.write({index["SERVO9"]: 0.002, index["SERVO10"]: 0.001})
    written = uno.clock()
    uno.edges()
    uno.run(0.6)
    edges = uno.edges()
    nine = [t for t, pin, level in edges if pin == 9 and level]
    assert len(nine) >= 14 and nine[-1] < written + 0.3 + 0.001
    ten = [(t, level) for t, pin, level in edges if pin == 10]
    widths = [(a[0], b[0] - a[0]) for a, b in zip(ten[::2], ten[1::2], strict=True)]
    for start, width in widths:
        if not written + 0.29 < start < written + 0.33:
            assert width == pytest.approx(0.001 if start < written + 0.3 else 0.0015, abs=1e-6)
    assert widths[-1][0] > written + 0.5  # 安全位置持續輸出
    with pytest.raises(DeviceStateError, match="看門狗"):
        client.write({index["SERVO9"]: 0.002, index["SERVO10"]: 0.001})


def test_uno_servo_emergency_stop(uno, monkeypatch):
    """經由序列埠驅動與安全管理：啟用前沒有脈波，緊急停止後不再有脈波。"""
    pytest.importorskip("serial")
    serial_port = simulated_port(uno, monkeypatch)
    device = serial_port.SerialDriver().identify("模擬")
    limit = OutputLimit(0.0, 0.001, 0.002, rate=0.01)
    # 時限很長：背景檢查以實際時間計算，不可在測試中動作。
    outputs = SafeOutputs(device, {"SERVO9": limit}, command_timeout=60, clock=uno.clock)
    outputs.connect()
    try:
        uno.run(0.05)
        assert outputs.write({"SERVO9": 0.0015}) is None
        uno.run(0.05)
        assert uno.edges() == []
        outputs.enable()
        assert outputs.write({"SERVO9": 0.0024}) == {"SERVO9": 0.002}
        uno.run(0.07)
        widths = [w for _, w in uno.pulses(9)]
        assert len(widths) >= 2 and widths == pytest.approx([0.002] * len(widths), abs=1e-6)
        assert outputs.emergency_stop()
        uno.edges()
        uno.run(0.1)
        assert outputs.write({"SERVO9": 0.0015}) is None
        uno.run(0.1)
        assert uno.edges() == [] and uno.pin(9) == 0
    finally:
        outputs.close()


def test_uno_timer_is_shared_between_pwm_and_servo(uno):
    client, index, _ = connected(uno, 1, {"PWM9": 0.0, "PWM10": 0.0})
    client.write({index["PWM9"]: 0.5, index["PWM10"]: 0.25})
    for names in (("PWM9", "SERVO10"), ("SERVO9", "PWM10")):
        with pytest.raises(DeviceError, match="同一個計時器"):
            client.setup(1, dict.fromkeys((index[name] for name in names), 0.0))
    assert uno.pin(9) == pytest.approx(0.5, abs=1 / 255)  # 拒絕時不改變輸出
    client.setup(1, {index["SERVO10"]: 0.0, index["DO9"]: 0.0})
    assert uno.pin(9) is uno.pin(10) is None
    client.write({index["SERVO10"]: 0.0015, index["DO9"]: 1.0})
    uno.edges()
    uno.run(0.07)
    assert uno.pin(9) == 1
    assert [w for _, w in uno.pulses(10)] == pytest.approx([0.0015] * 3, abs=1e-6)
    # 只選用 PWM9 時，停在安全值的伺服也須停止，因為計時器改為 PWM 的週期。
    client.setup(1, {index["PWM9"]: 0.0})
    assert uno.pin(10) is None
    client.write({index["PWM9"]: 0.5})
    assert uno.pin(9) == pytest.approx(0.5, abs=1 / 255)
    # 恢復 Arduino 原本的模式：8 位元，約 490 Hz（計時器控制暫存器 A 與 B）。
    control = [uno._library.uno_memory(uno._self, a) for a in (0x80, 0x81)]
    assert [control[0] & 3, control[1]] == [1, 3]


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


# --- Uno 執行檔中的控制器 ---


@pytest.fixture(scope="module")
def burn(tmp_path_factory):
    """把控制器程式和韌體一起編譯成 Uno 的執行檔；不改變專案中的檔案。"""
    pio = os.environ.get("LABCONTROL_PIO") or shutil.which("pio")
    if pio is None:
        pytest.skip("沒有 PlatformIO：安裝後以環境變數 LABCONTROL_PIO 指定 pio 的位置")
    library = simavr_library(tmp_path_factory)
    project = tmp_path_factory.mktemp("project")
    shutil.copy(SKETCH.parent / "platformio.ini", project)
    ignore = shutil.ignore_patterns("controller.cpp")
    shutil.copytree(SKETCH, project / "labcontrol", ignore=ignore)

    def burn(code):
        (project / "labcontrol" / "controller.cpp").write_text(code.source, encoding="utf-8")
        result = subprocess.run(
            [pio, "run", "-e", "uno"], cwd=project, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        assert "warning" not in result.stderr
        library.elf_path = str(project / ".pio/build/uno/firmware.elf").encode()
        return Uno(library)

    return burn


@pytest.mark.parametrize("name", LOOPS)
def test_uno_controller_matches_the_simulation(burn, name):
    model, path = LOOPS[name]
    rows = simulate(model, path, 100, step=0.01, every=10)
    code = generate_controller(model, path)
    uno = burn(code)
    client, index, _ = connected(uno, 0.3, {"DO13": 0.0})
    assert client.controller() == ControllerInfo(2, 1, code.id)
    with pytest.raises(DeviceStateError, match="沒有這個控制器"):
        client.reset_controller(code.id ^ 1)
    with pytest.raises(DeviceError, match="還沒有重設"):
        client.step_controller(0, rows[0][0], 1)
    for _ in range(2):  # 重設後的結果相同
        client.reset_controller(code.id)
        for k, (u, expected) in enumerate(rows):
            client.write({index["DO13"]: k % 2})
            y = client.step_controller(k, u, 1)
            assert y == pytest.approx(expected, abs=5e-6), k
            if k % 7 == 0:
                # 重送：結果相同，而且不影響之後的步數。
                assert client.step_controller(k, u, 1) == y
    # 計算控制器不能代替寫入：電腦的輸出命令停止後，看門狗仍會動作。
    client.write({index["DO13"]: 1})
    client.reset_controller(code.id)
    start = uno.clock()
    k = 0
    while uno.pin(13) == 1 and uno.clock() < start + 1:
        client.step_controller(k, rows[0][0], 1)
        k += 1
    assert uno.clock() - start == pytest.approx(0.3, abs=0.03)
    assert client.discarded == 0


@pytest.mark.parametrize("name", LOOPS)
def test_uno_in_lockstep_matches_the_simulation(burn, name):
    """整個閉迴路：引擎計算受控體，Uno 的執行檔計算控制器，包含遺失的回應。"""
    model, path = LOOPS[name]
    lockstep = Lockstep(model, path)
    uno = burn(lockstep.code)
    client, _, _ = connected(uno, 1, {})
    lost = []

    class Lossy:
        """每 9 步遺失一次回應，由電腦重送。"""

        controller, reset_controller = client.controller, client.reset_controller

        def step_controller(self, number, inputs, outputs):
            results = client.step_controller(number, inputs, outputs)
            if number % 9 == 4 and number not in lost:
                lost.append(number)
                raise DeviceTimeoutError("遺失", fix="重送")
            return results

    lockstep.controller.device = Lossy()
    plan = compile_model(model)
    with Simulation(plan, "0.01") as pure, Simulation(lockstep.plan, "0.01") as remote:
        pure.start()
        remote.start()
        for _ in range(1000):
            expected = {s.ref: v for s, v in zip(plan.signals, pure.signals, strict=True)}
            for signal, value in zip(lockstep.plan.signals, remote.signals, strict=True):
                assert value == pytest.approx(expected[signal.ref], abs=5e-6), signal.ref
            pure.advance()
            remote.advance()
    assert lockstep.steps == 101 and lockstep.retries == len(lost) == 11


def test_uno_balances_the_pendulum_in_lockstep(burn):
    """非線性的倒單擺：Uno 的執行檔由位置與角度估計狀態並計算推力，推力有到達上限。"""
    model, path = pendulum_loop()
    lockstep = Lockstep(model, path)
    assert lockstep.code.memory < UNO_MEMORY / 2
    uno = burn(lockstep.code)
    uno.paint()
    client, _, _ = connected(uno, 1, {})
    lockstep.controller.device = client
    plan = compile_model(model)
    forces, angles = [], []
    angle = next(n.id for n in model.nodes if n.name == "角度")
    with Simulation(plan, "0.005") as pure, Simulation(lockstep.plan, "0.005") as remote:
        pure.start()
        remote.start()
        for _ in range(800):
            expected = {s.ref: v for s, v in zip(plan.signals, pure.signals, strict=True)}
            for signal, value in zip(lockstep.plan.signals, remote.signals, strict=True):
                assert value == pytest.approx(expected[signal.ref], abs=5e-4), signal.ref
                if signal.ref.block_id == angle:
                    angles.append(float(value))
                elif signal.ref.block_id.startswith(path):
                    forces.append(float(value))
            pure.advance()
            remote.advance()
    assert max(map(abs, forces)) == 6
    assert angles[0] == 0.12 and abs(angles[-1]) < 0.02
    assert lockstep.steps == 401 and lockstep.retries == 0
    assert uno.unused() - (UNO_MEMORY - lockstep.code.memory) >= 64


def test_uno_reads_speed_from_the_counts_in_lockstep(burn):
    """馬達正反轉：Uno 的執行檔把一再溢位的計數換算成轉速並控制電壓。"""
    model, path = encoder_loop()
    rows = simulate(model, path, 200, step=0.001, every=10)
    check_encoder_loop(rows)
    lockstep = Lockstep(model, path)
    uno = burn(lockstep.code)
    uno.paint()
    client, _, _ = connected(uno, 1, {})
    client.reset_controller(lockstep.code.id)
    for k, (u, expected) in enumerate(rows):
        actual = client.step_controller(k, u, 3)
        assert actual == pytest.approx(expected, rel=1e-6, abs=5e-6), k
    assert uno.unused() - (UNO_MEMORY - lockstep.code.memory) >= 64
    lockstep.controller.device = client
    plan = compile_model(model)
    same = []
    with Simulation(plan, "0.001") as pure, Simulation(lockstep.plan, "0.001") as remote:
        pure.start()
        remote.start()
        for _ in range(2000):
            expected = {s.ref: v for s, v in zip(plan.signals, pure.signals, strict=True)}
            # 軸剛好在兩格的邊界時，單精度的差別會使計數早或晚一格，之後由回授修正。
            grid = math.tau / 2000
            limits = {"angle": 1.1 * grid, "w": 1.1 * grid / 0.04}
            for signal, value in zip(lockstep.plan.signals, remote.signals, strict=True):
                if signal.ref.block_id.startswith(path) and signal.ref.port in limits:
                    gap = abs(value - expected[signal.ref])
                    assert gap <= limits[signal.ref.port], signal.ref
                    same.append(gap < 1e-4)
            pure.advance()
            remote.advance()
    assert len(same) == 4000 and np.mean(same) > 0.9
    assert lockstep.steps == 201 and lockstep.retries == 0


def test_uno_signal_blocks_match_the_simulation(burn):
    """濾波器、二階區段、FIR 與移動平均在 Uno 執行，記憶體接近上限時仍有餘裕。"""
    harness = Harness()
    a, b = harness.input(), harness.input((2,))
    timed = {"period": 0.1}
    low = {**timed, "band": "lowpass", "order": 4, "cutoff": 0.05}
    taps = [0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]
    sections = [[0.2, 0.1, 0, 1, -0.7, 0], [0, 1, 0, 1, 0.2, 0]]
    harness.output(harness.add(FILTER, low, a))
    harness.output(harness.add(SECTIONS, {**timed, "sections": sections, "initial": "zero"}, b))
    harness.output(harness.add(FIR, {**timed, "coefficients": taps}, a))
    harness.output(harness.add(AVERAGE, {**timed, "count": 48}, a))
    model, path = harness.build()
    rows = simulate(model, path, 60, drive=harness.drive(np.random.default_rng(5)))
    code = generate_controller(model, path)
    assert 0.9 * UNO_MEMORY < code.memory <= UNO_MEMORY
    uno = burn(code)
    uno.paint()
    client, _, _ = connected(uno, 1, {})
    client.reset_controller(code.id)
    for k, (u, expected) in enumerate(rows):
        assert client.step_controller(k, u, 5) == pytest.approx(expected, abs=5e-6), k
    assert uno.unused() - (UNO_MEMORY - code.memory) >= 64


def test_uno_controller_state_is_lost_with_the_connection(burn):
    uno = burn(PI)
    client, _, _ = connected(uno, 1, {})
    client.reset_controller(PI.id)
    client.step_controller(0, (1, 0), 2)
    other, _, _ = connected(uno, 1, {})
    with pytest.raises(DeviceError, match="還沒有重設"):
        other.step_controller(1, (1, 0), 2)
    other.reset_controller(PI.id)
    with pytest.raises(DeviceStateError, match="無限大"):
        other.step_controller(0, (3e38, -3e38), 2)
    other.reset_controller(PI.id)
    assert other.step_controller(0, (1, 0), 2) == (2, -0.5)


def test_uno_memory_is_enough_for_the_limit(burn):
    """估計用量接近 ``UNO_MEMORY`` 的控制器結果正確，而且記憶體仍有餘裕。"""

    def run(delay):
        harness = Harness()
        a = harness.input((MAX_INPUTS,))
        harness.output(harness.add(DELAY, {**TIMED, "initial_value": 0}, a) if delay else a)
        code = generate_controller(*harness.build())
        uno = burn(code)
        uno.paint()
        client, index, table = connected(uno, 1, {"PWM3": 0.0, "AI0": 0.0})
        client.reset_controller(code.id)
        previous = [0.0] * MAX_INPUTS
        for k in range(10):
            inputs = [k + n / 32 for n in range(MAX_INPUTS)]
            result = client.step_controller(k, inputs, MAX_INPUTS)
            assert list(result) == (previous if delay else inputs)
            previous = inputs
            client.write({index["PWM3"]: 0.5})
            client.read([index["AI0"]] * 30)
        return code.memory, uno.unused()

    small, large = run(False), run(True)
    assert 0.9 * UNO_MEMORY < large[0] <= UNO_MEMORY
    print(small, large)
    # 估計是實際用量的上限；因此剛好達到 UNO_MEMORY 時，仍有至少 64 個位元組沒有用到。
    assert small[1] - large[1] <= large[0] - small[0]
    assert large[1] - (UNO_MEMORY - large[0]) >= 64
