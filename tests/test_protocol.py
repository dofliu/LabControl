"""通訊協定的封包、內容、電腦端與模擬的韌體。"""

import heapq
import json
import math
import random
import struct
from pathlib import Path

import numpy as np
import pytest

from labcontrol.io.client import HELLO_INTERVAL, LAST_SEQUENCE, Client, ProtocolVersionError
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceStateError,
    Direction,
    Reading,
)
from labcontrol.io.protocol import (
    MAX_PAYLOAD,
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
    pack_channel,
    pack_items,
    pack_reading,
    pack_results,
    pack_setup,
    pack_step,
    single,
    unpack_channel,
    unpack_items,
    unpack_reading,
    unpack_setup,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs
from labcontrol.io.simulated import GENERIC_CHANNELS
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

VECTORS = Path(__file__).parent / "data" / "protocol" / "v1.json"
INDEX = {channel.name: n for n, channel in enumerate(GENERIC_CHANNELS)}
AI0, AI1, AO0, AO1, DI0, DO0, PWM0 = (
    INDEX[n] for n in ("AI0", "AI1", "AO0", "AO1", "DI0", "DO0", "PWM0")
)


# 獨立的參考實作：逐位元的 CRC 與逐位元組的 COBS，只依照規格書寫，不使用 zlib。


def reference_crc(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def reference_wire(version, kind, session, sequence, payload):
    body = [version, kind]
    for number in (session, sequence):
        body += [(number >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    body += list(payload)
    crc = reference_crc(body)
    body += [(crc >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    out, mark = [0], 0
    for byte in [*body, 0]:
        if byte == 0:
            out[mark] = len(out) - mark
            mark = len(out)
            out.append(0)
        else:
            out.append(byte)
    return bytes([0, *out])  # 最後一個佔位的 0 就是結尾的分隔


def random_frame(rng, size=None):
    size = rng.randrange(MAX_PAYLOAD + 1) if size is None else size
    payload = bytes(rng.choice((0, 0, 1, 255, rng.randrange(256))) for _ in range(size))
    return Frame(rng.randrange(256), rng.getrandbits(32), rng.getrandbits(32), payload)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


# 封包


def test_reference_crc_matches_the_published_check_value():
    assert reference_crc(b"123456789") == 0xCBF43926


def test_wire_format_is_frozen():
    for vector in json.loads(VECTORS.read_text(encoding="utf-8")):
        fields = vector["type"], vector["session"], vector["sequence"]
        payload = bytes.fromhex(vector["payload"])
        wire = bytes.fromhex(vector["wire"])
        assert encode(Frame(*fields, payload)) == wire, vector["name"]
        assert reference_wire(1, *fields, payload) == wire, vector["name"]
        assert Decoder().feed(wire) == [Frame(*fields, payload)]


def test_vector_payloads_match_the_messages():
    payloads = [
        bytes.fromhex(v["payload"]) for v in json.loads(VECTORS.read_text(encoding="utf-8"))
    ]
    assert payloads[1] == Welcome(16, "Uno", "1.0.0").pack()
    assert payloads[3] == pack_channel(GENERIC_CHANNELS[0])
    assert payloads[4] == pack_setup(500, {0: 0.0, 4: 0.0})
    assert payloads[7] == pack_reading(1234567, [2.5, 1.0])
    assert payloads[8] == pack_items({4: 2.5})
    assert payloads[12] == ControllerInfo(2, 1, 0x12345678).pack()
    assert payloads[15] == pack_step(1, [1.5, -2.0])
    assert payloads[16] == pack_results([0.25])
    low, high = -(2**31), 2**31 - 1
    counter = ChannelSpec("CNT0", ChannelKind.COUNTER, Direction.INPUT, low, high, pin="D2")
    assert payloads[17] == pack_channel(counter)
    assert payloads[18] == pack_reading(1_000_000, [-2, 2**24 + 1, 2.5], {0, 1})


def test_random_frames_match_the_reference_in_any_chunks():
    rng = random.Random(1)
    frames = [random_frame(rng) for _ in range(300)]
    frames += [random_frame(rng, size) for size in (0, 1, MAX_PAYLOAD)]
    stream = b""
    for f in frames:
        wire = encode(f)
        assert wire == reference_wire(f.version, f.type, f.session, f.sequence, f.payload)
        assert wire[0] == wire[-1] == 0 and 0 not in wire[1:-1]
        stream += wire
    decoder, found = Decoder(), []
    while stream:
        size = rng.randrange(1, 200)
        found += decoder.feed(stream[:size])
        stream = stream[size:]
    assert found == frames
    assert decoder.discarded == 0


def test_payload_size_is_limited():
    with pytest.raises(PayloadError, match="最多 128"):
        encode(Frame(1, 0, 0, bytes(MAX_PAYLOAD + 1)))


@pytest.mark.parametrize("size", [0, 1, 20, MAX_PAYLOAD])
def test_every_bit_error_and_truncation_is_rejected(size):
    rng = random.Random(size)
    wire = encode(random_frame(rng, size))
    following = random_frame(rng, 5)
    for position in range(len(wire)):
        for bit in range(8):
            damaged = bytearray(wire)
            damaged[position] ^= 1 << bit
            # 損壞的封包不會被接受，也不影響下一個。
            assert Decoder().feed(bytes(damaged) + encode(following)) == [following]
    for length in range(1, len(wire) - 1):
        assert Decoder().feed(wire[:length] + encode(following)) == [following]
        assert Decoder().feed(b"\0" + wire[length + 1 :] + encode(following)) == [following]


def test_multiple_bit_errors_and_lost_bytes_are_rejected():
    rng = random.Random(2)
    for _ in range(20000):
        frame = random_frame(rng, rng.randrange(20))
        damaged = bytearray(encode(frame))
        for _ in range(rng.randrange(2, 12)):
            action = rng.random()
            position = rng.randrange(len(damaged))
            if action < 0.7:
                damaged[position] ^= 1 << rng.randrange(8)
            elif action < 0.85 and len(damaged) > 1:
                del damaged[position]
            else:
                damaged.insert(position, rng.randrange(256))
        # 只有損壞互相抵消，或只動到分隔時，才會得到原本的封包。
        assert Decoder().feed(bytes(damaged) + b"\0") in ([], [frame])


def test_noise_is_counted_and_does_not_grow_the_buffer():
    decoder = Decoder()
    assert decoder.feed(b"ets Jul 29 2019 12:21:46\r\nrst:0x1\r\n") == []
    frame = Frame(MessageType.HELLO, 0, 7)
    assert decoder.feed(encode(frame)) == [frame]
    assert decoder.discarded == 1
    assert decoder.feed(b"\x01" * 100_000) == []
    assert len(decoder._buffer) < 200
    assert decoder.feed(encode(frame)) == [frame]
    assert decoder.discarded == 2


def test_oversized_piece_with_a_valid_start_is_not_a_frame():
    # 先填滿緩衝區的內容若剛好是正確的封包，後面多出來的資料仍須讓它失效。
    wire = encode(Frame(4, 1, 1, bytes(range(1, MAX_PAYLOAD + 1))))
    assert Decoder().feed(wire) != []
    assert Decoder().feed(wire[:-1] + b"\x01\0") == []


def test_short_piece_with_a_correct_check_is_not_a_frame():
    for size in range(10):
        body = bytes(range(1, size + 1))
        data = body + struct.pack("<I", reference_crc(body))
        coded = b"".join(bytes([len(part) + 1]) + part for part in data.split(b"\0"))
        assert Decoder().feed(b"\0" + coded + b"\0") == []


# 內容


def test_every_generic_channel_survives():
    extra = ChannelSpec("A0", ChannelKind.ANALOG, Direction.INPUT, -0.1, 3.3, "V", pin="GPIO36")
    for channel in (*GENERIC_CHANNELS, extra):
        assert unpack_channel(pack_channel(channel)) == channel


def test_single_keeps_order_and_short_decimals():
    rng = random.Random(3)
    for text in ("3.3", "0.1", "-12.5", "1e-6", "0"):
        assert single(struct.unpack("<f", struct.pack("<f", float(text)))[0]) == float(text)
    for _ in range(2000):
        a = np.float32(rng.uniform(-10, 10))
        b = np.nextafter(a, np.float32(100))
        assert single(a) < single(b)
        assert np.float32(single(a)) == a


@pytest.mark.parametrize(
    ("unpack", "payload"),
    [
        (Welcome.unpack, b""),
        (Welcome.unpack, b"\x01\x03ab"),
        (Welcome.unpack, b"\x01\x01a"),
        (Welcome.unpack, b"\x01\x01a\x01bc"),
        (Welcome.unpack, b"\x01\x01\xff\x01b"),
        (unpack_channel, bytes(9)),
        (unpack_channel, b"\x03\0" + bytes(8) + b"\x01a\0\0"),
        (unpack_channel, b"\x01\x02" + bytes(8) + b"\x01a\0\0"),
        (unpack_channel, b"\0\0" + bytes(8) + b"\x01a\x01V\0"),  # 上下限相同
        (unpack_items, bytes(4)),
        (unpack_items, bytes(10)),  # 通道重複
        (unpack_setup, b"\x01"),
        (lambda p: unpack_reading(p, 1), bytes(8)),
        (lambda p: unpack_reading(p, 1), bytes(16)),
        (lambda p: unpack_reading(p, 1), bytes(8) + struct.pack("<f", math.nan)),
    ],
)
def test_malformed_payloads(unpack, payload):
    with pytest.raises(PayloadError):
        unpack(payload)


def test_text_longer_than_its_length_field():
    with pytest.raises(PayloadError):
        Welcome(1, "a" * 256, "").pack()


# 電腦端與韌體


def link(**options):
    clock = FakeClock()
    firmware = SimulatedFirmware(clock=clock, **options)
    client = Client(Loopback(firmware, sleep=clock.sleep), clock=clock, timeout=0.5)
    return clock, firmware, client


def ready(watchdog=0.2):
    clock, firmware, client = link()
    client.open()
    client.setup(watchdog, {AI0: 0, DI0: 0, AO0: 1.0, DO0: False, PWM0: 0})
    return clock, firmware, client


def test_normal_session():
    clock, firmware, client = link()
    welcome = client.open()
    assert welcome.channels == len(GENERIC_CHANNELS)
    assert tuple(client.describe(n) for n in range(welcome.channels)) == GENERIC_CHANNELS
    client.setup(0.5, {AI0: 0, AI1: 0, DI0: 0, AO0: 1.0, DO0: False})
    assert firmware.outputs == {}  # 設定不改變輸出
    firmware.inputs = {"AI0": 3.3, "AI1": lambda t: 10 * t, "DI0": True}
    clock.sleep(0.25)
    assert client.read([DI0, AI1, AI0]) == (0.25, (1.0, 2.5, 3.3))
    assert client.read([]) == (0.25, ())
    clock.sleep(1)
    assert client.read([AI1])[1] == (5.0,)  # 停在上限
    client.write({AO0: 2.5, DO0: True})
    assert firmware.outputs == {"AO0": 2.5, "DO0": True}


def test_requires_open():
    with pytest.raises(DeviceStateError, match="還沒有建立連線"):
        link()[2].read([AI0])


@pytest.mark.parametrize(
    ("kind", "payload", "code"),
    [
        (0x30, b"", RejectCode.TYPE),
        (MessageType.DESCRIBE, b"", RejectCode.PAYLOAD),
        (MessageType.DESCRIBE, b"\xf0", RejectCode.CHANNEL),
        (MessageType.READ, bytes([AO0]), RejectCode.CHANNEL),
        (MessageType.READ, bytes([AI1]), RejectCode.CHANNEL),
        (MessageType.READ, bytes([AI0] * 31), RejectCode.PAYLOAD),
        (MessageType.WRITE, b"", RejectCode.PAYLOAD),
        (MessageType.WRITE, b"\x01", RejectCode.PAYLOAD),
        (MessageType.WRITE, pack_items({AI0: 0}), RejectCode.CHANNEL),
        (MessageType.WRITE, pack_items({AO1: 0}), RejectCode.CHANNEL),
        (MessageType.WRITE, pack_items({DO0: 1, AO0: 5.1}), RejectCode.VALUE),
        (MessageType.WRITE, pack_items({AO0: math.nan}), RejectCode.VALUE),
        (MessageType.WRITE, pack_items({DO0: 0.5}), RejectCode.VALUE),
        (MessageType.SETUP, pack_setup(0, {}), RejectCode.VALUE),
        (MessageType.SETUP, pack_setup(1, {AI0: 1}), RejectCode.VALUE),
        (MessageType.SETUP, pack_setup(1, {AO0: -1}), RejectCode.VALUE),
        (MessageType.SETUP, pack_setup(1, {200: 0}), RejectCode.CHANNEL),
    ],
)
def test_refused_requests_change_nothing(kind, payload, code):
    _, firmware, client = ready()
    client.write({AO0: 2.0, DO0: False})
    with pytest.raises(DeviceError, match=code.label):
        client._request(kind, payload)
    assert firmware.outputs == {"AO0": 2.0, "DO0": False}
    client.write({AO0: 3.0})  # 連線仍可使用，原本的設定也還在
    assert firmware.outputs["AO0"] == 3.0


def test_shared_pin_is_refused():
    channels = [
        ChannelSpec("D3", ChannelKind.DIGITAL, Direction.OUTPUT),
        ChannelSpec("PWM3", ChannelKind.PWM, Direction.OUTPUT, pin="D3"),
    ]
    _, firmware, client = link(channels=channels)
    client.open()
    with pytest.raises(DeviceError, match=RejectCode.CHANNEL.label):
        client.setup(1, {0: 0, 1: 0})
    client.setup(1, {0: 0})
    client.write({0: 1})
    client.setup(1, {1: 0})  # 同一支腳位改為 PWM，不再是數位輸出
    assert firmware.outputs == {}


def test_channels_that_share_a_timer():
    channels = [
        ChannelSpec("PWM9", ChannelKind.PWM, Direction.OUTPUT, pin="D9"),
        ChannelSpec("SERVO10", ChannelKind.SERVO, Direction.OUTPUT, 0.0005, 0.0025, pin="D10"),
    ]
    clock = FakeClock()
    firmware = SimulatedFirmware(
        channels, clock=clock, conflict=lambda a, b: {a.name, b.name} == {"PWM9", "SERVO10"}
    )
    client = Client(Loopback(firmware, sleep=clock.sleep), clock=clock)
    client.open()
    assert client.describe(1) == channels[1]
    client.setup(1, {0: 0})
    client.write({0: 0.5})
    with pytest.raises(DeviceError, match="同一個計時器"):
        client.setup(1, {0: 0, 1: 0})
    assert firmware.outputs == {"PWM9": 0.5}
    client.setup(1, {1: 0})  # 計時器改為伺服使用，先前的 PWM 停止
    assert firmware.outputs == {}
    with pytest.raises(DeviceError, match="超出範圍"):
        client.write({1: 0.0004})
    client.write({1: 0.0005})
    client.write({1: 0})


@pytest.mark.parametrize("seconds", [0, 0.0004, 65.6, -1])
def test_watchdog_range(seconds):
    with pytest.raises(DeviceError, match="看門狗的時間"):
        ready()[2].setup(seconds, {})


def test_watchdog_forces_safe_values_until_confirmed():
    clock, firmware, client = ready(watchdog=0.2)
    for _ in range(10):  # 持續收到命令時不動作
        client.write({AO0: 4.0, DO0: True})
        clock.sleep(0.19)
        firmware.poll()
    assert not firmware.tripped
    client.read([AI0])  # 只有讀取不算命令
    clock.sleep(0.011)
    firmware.poll()
    assert firmware.tripped
    assert firmware.outputs == {"AO0": 1.0, "DO0": False}
    refused = ({AO0: 4.0}, {AO0: 1.0}, {AO0: 1.0, DO0: True})
    for values in refused:  # 不自動恢復；只確認一部分也不行
        with pytest.raises(DeviceStateError, match="看門狗"):
            client.write(values)
    assert firmware.outputs == {"AO0": 1.0, "DO0": False}
    client.write({AO0: 1.0, DO0: False})
    client.write({AO0: 4.0})
    assert firmware.outputs["AO0"] == 4.0


def test_new_setup_clears_the_watchdog():
    clock, firmware, client = ready(watchdog=0.25)
    client.write({AO0: 4.0})
    clock.sleep(0.25)
    firmware.poll()
    assert firmware.tripped
    client.setup(0.25, {AO0: 1.0})
    client.write({AO0: 4.0})
    assert firmware.outputs["AO0"] == 4.0


def test_late_command_does_not_beat_the_watchdog():
    clock, firmware, client = ready(watchdog=0.25)
    client.write({AO0: 4.0})
    clock.sleep(0.25)  # 主迴圈還沒檢查，命令就到了
    with pytest.raises(DeviceStateError, match="看門狗"):
        client.write({AO0: 4.0})


def test_watchdog_is_quiet_at_safe_values():
    clock, firmware, client = ready()
    client.write({AO0: 1.0, DO0: False})
    clock.sleep(60)
    firmware.poll()
    assert not firmware.tripped


def test_new_setup_leaves_outputs_at_the_old_safe_value():
    clock, firmware, client = ready()
    client.write({AO0: 4.0, DO0: True})
    client.setup(0.2, {AO0: 0.0})
    assert firmware.outputs == {"AO0": 1.0, "DO0": False}
    client.write({AO0: 3.0})
    assert firmware.outputs == {"AO0": 3.0, "DO0": False}
    clock.sleep(1)
    firmware.poll()
    assert firmware.outputs == {"AO0": 0.0, "DO0": False}


def test_duplicate_and_older_requests_are_not_executed():
    _, firmware, client = ready()
    client.write({AO0: 2.0})
    session, last = client._session, client._sequence
    for sequence in (last, last - 1, 0):
        old = Frame(MessageType.WRITE, session, sequence, pack_items({AO0: 5.0}))
        assert firmware.receive(encode(old)) == b""
    assert firmware.outputs["AO0"] == 2.0
    later = Frame(MessageType.WRITE, session, last + 5, pack_items({AO0: 5.0}))
    (reply,) = Decoder().feed(firmware.receive(encode(later)))
    assert reply == Frame(MessageType.WRITE | REPLY, session, last + 5)


def test_firmware_does_not_answer_replies():
    firmware = SimulatedFirmware()
    for kind in (0x80, 0x81, MessageType.REJECT):
        assert firmware.receive(encode(Frame(kind, 0, 1))) == b""


def test_firmware_refuses_other_versions_and_missing_sessions():
    _, firmware, client = ready()
    client.write({AO0: 2.0})
    session, payload = client._session, pack_items({AO0: 5.0})
    newer = Frame(MessageType.WRITE, session, 99, payload, version=VERSION + 1)
    (reply,) = Decoder().feed(firmware.receive(encode(newer)))
    assert reply == Frame(MessageType.REJECT, session, 99, bytes([RejectCode.VERSION]))
    assert firmware.outputs == {"AO0": 2.0}
    firmware.reset()  # 剛開機，還沒有任何連線
    (reply,) = Decoder().feed(firmware.receive(encode(Frame(MessageType.DESCRIBE, 0, 1, b"\0"))))
    assert reply == Frame(MessageType.REJECT, 0, 1, bytes([RejectCode.SESSION]))


def test_each_nonce_gets_its_own_session():
    firmware = SimulatedFirmware(salt=10)

    def hello(nonce):
        (reply,) = Decoder().feed(firmware.receive(encode(Frame(MessageType.HELLO, 0, nonce))))
        assert (reply.type, reply.sequence) == (0x81, nonce)
        return reply.session

    assert [hello(n) for n in (5, 5, 6, 5)] == [11, 11, 12, 13]


def test_old_session_cannot_come_back():
    _, firmware, client = link(salt=0xFFFFFFFE)
    sent = []
    forward = client._transport.send
    client._transport.send = lambda data: (sent.append(data), forward(data))
    for value in (2.0, 3.0):  # 代碼依序是 0xFFFFFFFF 與 1，跳過 0
        client.open()
        assert client._session in (0xFFFFFFFF, 1)
        client.setup(10, {AO0: 0.0})
        client.write({AO0: value})
    for data in sent:  # 依照原本的順序全部重送一次
        firmware.receive(data)
    assert firmware.outputs["AO0"] == 3.0
    client.write({AO0: 4.0})  # 目前的連線不受影響
    assert firmware.outputs["AO0"] == 4.0


def test_other_program_takes_over():
    clock, firmware, first = ready()
    second = Client(Loopback(firmware, sleep=clock.sleep), clock=clock)
    second.open()
    first.write({AO0: 2.0})  # 還沒有使用新的連線之前，不受影響
    second.describe(0)
    with pytest.raises(DeviceLostError, match="其他程式"):
        first.write({AO0: 3.0})
    assert firmware.outputs["AO0"] == 2.0


def test_reset_board_is_detected():
    _, firmware, client = ready()
    client.write({AO0: 2.0})
    firmware.reset()
    with pytest.raises(DeviceLostError, match="重新啟動"):
        client.write({AO0: 3.0})
    assert firmware.outputs == {}


@pytest.mark.parametrize(("version", "fix"), [(VERSION - 1, "重新燒錄"), (VERSION + 1, "更新")])
def test_version_mismatch(version, fix):
    client = link(version=version)[2]
    with pytest.raises(ProtocolVersionError, match=f"第 {version} 版") as caught:
        client.open()
    assert caught.value.fix.startswith(fix)


class Scripted:
    """依序傳回指定的內容；``reply`` 由要求產生回應。"""

    def __init__(self, clock, reply):
        self.clock, self.reply, self.waiting, self.sent = clock, reply, [], []

    def send(self, data):
        (request,) = Decoder().feed(data)
        self.sent.append((self.clock(), request))
        self.waiting += self.reply(request)

    def receive(self, timeout):
        assert timeout > 0
        if self.waiting:
            return self.waiting.pop(0)
        self.clock.sleep(timeout)
        return b""


def scripted(reply):
    """HELLO 正常回應，其他要求由 ``reply`` 決定。"""
    clock = FakeClock()

    def answer(request):
        if request.type == MessageType.HELLO:
            welcome = Welcome(1, "a", "b").pack()
            return [encode(Frame(0x81, 9, request.sequence, welcome))]
        return [encode(frame) for frame in reply(request)]

    transport = Scripted(clock, answer)
    client = Client(transport, clock=clock, timeout=0.5)
    client.open()
    return clock, transport, client


def test_hello_is_repeated_while_the_board_starts():
    clock = FakeClock()
    transport = Scripted(clock, lambda request: [])
    client = Client(transport, clock=clock)
    with pytest.raises(TimeoutError):
        client.open(timeout=1.1)
    times, frames = zip(*transport.sent, strict=True)
    assert np.allclose(np.diff(times), HELLO_INTERVAL)
    assert len(set(frames)) == 1 and len(frames) == 5
    assert clock.now == pytest.approx(101.1)


def test_late_hello_reply_is_accepted():
    clock, firmware, client = link()
    loopback, held = client._transport, []

    class Slow:  # 每個回應都晚 0.6 秒
        def send(self, data):
            held.append((clock.now + 0.6, firmware.receive(data)))

        def receive(self, timeout):
            if held and held[0][0] <= clock.now + timeout:
                clock.now = max(clock.now, held[0][0])
                return held.pop(0)[1]
            return loopback.receive(timeout)

    client._transport = Slow()
    client.timeout = 2
    client.open()
    client.setup(1, {AO0: 0})
    assert clock.now == pytest.approx(101.2)


def test_unrelated_frames_are_ignored_and_time_is_bounded():
    def reply(request):
        session, sequence = request.session, request.sequence
        return [
            Frame(request.type | REPLY, session, sequence - 1),
            Frame(request.type | REPLY, session + 1, sequence),
            Frame(MessageType.REJECT, session + 1, sequence, b"\x03"),
            Frame(MessageType.READ | REPLY, session, sequence),
        ]

    clock, _, client = scripted(reply)
    with pytest.raises(TimeoutError):
        client.write({0: 1})
    assert clock.now == pytest.approx(100.5)


def test_endless_noise_still_times_out():
    clock, transport, client = scripted(lambda request: [])

    def noise(timeout):
        clock.sleep(0.01)
        return b"\x01\0" * 5

    transport.receive = noise
    with pytest.raises(TimeoutError):
        client.write({0: 1})
    assert clock.now == pytest.approx(100.5, abs=0.011)
    assert client.discarded > 100


@pytest.mark.parametrize(
    ("payload", "action"),
    [
        (b"\x01", lambda c: c.write({0: 1})),
        (b"\x01", lambda c: c.setup(1, {})),
        (b"\x01", lambda c: c.read([0])),
        (b"\x01", lambda c: c.describe(0)),
    ],
)
def test_malformed_replies(payload, action):
    client = scripted(lambda r: [Frame(r.type | REPLY, r.session, r.sequence, payload)])[2]
    with pytest.raises(DeviceDataError, match="不合規格"):
        action(client)


@pytest.mark.parametrize("payload", [b"", b"\x63", b"\x01\x02"])
def test_unknown_reject_reason(payload):
    client = scripted(lambda r: [Frame(0xFF, r.session, r.sequence, payload)])[2]
    with pytest.raises(DeviceDataError, match="原因不明"):
        client.write({0: 1})


def test_zero_session_is_not_accepted():
    clock = FakeClock()
    welcome = Welcome(1, "a", "b").pack()
    transport = Scripted(clock, lambda r: [encode(Frame(0x81, 0, r.sequence, welcome))])
    with pytest.raises(DeviceDataError, match="連線代碼"):
        Client(transport, clock=clock).open()


def test_sequence_is_never_reused():
    _, firmware, client = ready()
    client._sequence = LAST_SEQUENCE - 1
    client.write({AO0: 2.0})
    with pytest.raises(DeviceLostError, match="序號"):
        client.write({AO0: 3.0})
    client.open()
    client.setup(1, {AO0: 0})
    client.write({AO0: 3.0})
    assert firmware.outputs["AO0"] == 3.0


# 不可靠的線路


class NoisyLine:
    """兩個方向都會遺失、重複、延遲（因此亂序）、截斷與位元錯誤。"""

    def __init__(self, rng, clock, firmware):
        self.rng, self.clock, self.firmware = rng, clock, firmware
        self.events, self.count = [], 0

    def _carry(self, data, to_board):
        rng = self.rng
        for _ in range(rng.choices((0, 1, 2), (10, 75, 15))[0]):
            copy = bytearray(data)
            if rng.random() < 0.1:
                for _ in range(rng.randrange(1, 6)):
                    copy[rng.randrange(len(copy))] ^= 1 << rng.randrange(8)
            if rng.random() < 0.05:
                del copy[rng.randrange(len(copy)) :]
            if rng.random() < 0.05:
                copy[:0] = rng.randbytes(rng.randrange(1, 300))
            delay = rng.uniform(0, 0.01) if rng.random() < 0.85 else rng.uniform(0, 1.0)
            self.count += 1
            event = (self.clock.now + delay, self.count, to_board, bytes(copy))
            heapq.heappush(self.events, event)

    def send(self, data):
        self._carry(data, True)

    def receive(self, timeout):
        deadline = self.clock.now + timeout
        while self.events and self.events[0][0] <= deadline:
            when, _, to_board, data = heapq.heappop(self.events)
            self.clock.now = max(self.clock.now, when)
            if not to_board:
                return data
            reply = self.firmware.receive(data)
            if reply:
                self._carry(reply, False)
        self.clock.now = deadline
        return b""


class RecordingFirmware(SimulatedFirmware):
    def _write(self, payload):
        result = super()._write(payload)
        self.applied.append(unpack_items(payload)[AO0])
        return result


@pytest.mark.parametrize("seed", range(12))
def test_unreliable_line_never_delivers_wrong_data(seed):
    rng = random.Random(seed)
    clock = FakeClock()
    channels = list(GENERIC_CHANNELS)
    channels[AO0] = ChannelSpec("AO0", ChannelKind.ANALOG, Direction.OUTPUT, 0.0, 1e6, "V")
    channels[AI0] = ChannelSpec("AI0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 1e6, "V")
    firmware = RecordingFirmware(channels, clock=clock)
    firmware.applied = []
    firmware.inputs["AI0"] = lambda t: 8 * t
    start = clock.now
    client = Client(NoisyLine(rng, clock, firmware), clock=clock, timeout=0.05)
    client._nonce = lambda: rng.getrandbits(32)

    def connect():
        for _ in range(200):
            try:
                client.open(2)
                client.setup(60, {AI0: 0, AO0: 0})
                return
            except (TimeoutError, DeviceLostError):
                continue
        raise AssertionError("一直無法連線")

    connect()
    confirmed = reads = 0
    for number in range(1, 1500):
        if rng.random() < 0.01:
            connect()
        before = clock.now - start
        try:
            if rng.random() < 0.5:
                client.write({AO0: number})
                confirmed += 1
                assert firmware.applied[-1] == number  # 有回應就一定已經套用
            else:
                time, (value,) = client.read([AI0])
                reads += 1
                assert before - 1e-6 <= time <= clock.now - start + 1e-6
                assert value == pytest.approx(8 * time, rel=1e-6, abs=1e-4)
        except TimeoutError:
            pass
        except DeviceLostError:
            connect()
    applied = firmware.applied
    assert all(a < b for a, b in zip(applied, applied[1:], strict=False))  # 不重複也不倒退
    assert confirmed > 300 and reads > 300
    assert len(applied) > confirmed  # 有些已套用，只是回應遺失
    assert client.discarded > 50


# 和安全管理一起使用


class Board(Device):
    """最簡單的驅動；正式的驅動屬於 M7a-6。"""

    simulated = True

    def __init__(self, clock, firmware, safe):
        super().__init__("測試", GENERIC_CHANNELS, timeout=0.1)
        self.client = Client(Loopback(firmware, sleep=clock.sleep), clock=clock, timeout=0.1)
        self.safe = safe

    def _open(self, channels, fallback):
        self.client.open()
        self.client.setup(0.2, {INDEX[c.name]: self.safe.get(c.name, 0) for c in channels})

    def _read(self, channels):
        time, values = self.client.read(INDEX[c.name] for c in channels)
        return Reading({c.name: v for c, v in zip(channels, values, strict=True)}, time)

    def _write(self, values):
        self.client.write({INDEX[name]: value for name, value in values.items()})

    def _close(self):
        pass


def test_safety_layer_recovers_only_after_enabling_again():
    clock = FakeClock()
    firmware = SimulatedFirmware(clock=clock)
    limits = {"AO0": OutputLimit(1.0, rate=math.inf), "DO0": OutputLimit(False)}
    board = Board(clock, firmware, {"AO0": 1.0})
    # 命令時限故意長於裝置的看門狗，只檢查裝置端。
    with SafeOutputs(board, limits, command_timeout=100, clock=clock) as outputs:
        outputs.connect("AI0")
        outputs.enable()
        outputs.write({"AO0": 4.0, "DO0": True})
        assert firmware.outputs == {"AO0": 4.0, "DO0": True}
        clock.sleep(0.3)
        with pytest.raises(DeviceStateError, match="看門狗"):
            outputs.write({"AO0": 4.0, "DO0": True})
        assert outputs.state is OutputState.DISABLED and outputs.safe_confirmed
        assert firmware.outputs == {"AO0": 1.0, "DO0": False}
        outputs.enable()
        outputs.write({"AO0": 3.0, "DO0": True})
        assert firmware.outputs == {"AO0": 3.0, "DO0": True}
    assert firmware.outputs == {"AO0": 1.0, "DO0": False}


# --- 控制器 ---


class Accumulator:
    """輸出是累積的總和：多算或少算一步都會改變結果。"""

    info = ControllerInfo(2, 1, 0x89ABCDEF)

    def reset(self):
        self.total = 0.0

    def step(self, inputs):
        self.total += inputs[0] + 2 * inputs[1]
        return [self.total]


def with_controller():
    clock, firmware, client = link(controller=Accumulator())
    client.open()
    client.reset_controller(Accumulator.info.id)
    return clock, firmware, client


def test_controller_steps():
    _, _, client = with_controller()
    assert client.controller() == Accumulator.info
    assert client.step_controller(0, (1, 2), 1) == (5,)
    assert client.step_controller(1, (1, 0), 1) == (6,)
    assert client.step_controller(1, (1, 0), 1) == (6,)  # 重送
    for number in (0, 3, 0xFFFFFFFF):
        with pytest.raises(DeviceError, match="步數不連續"):
            client.step_controller(number, (1, 0), 1)
    assert client.step_controller(2, (0, 0), 1) == (6,)
    client.reset_controller(Accumulator.info.id)
    with pytest.raises(DeviceError, match="步數不連續"):  # 重設前的步數不是重送
        client.step_controller(2, (0, 0), 1)
    assert client.step_controller(0, (1, 0), 1) == (1,)


def test_lost_controller_replies_are_not_computed_twice():
    clock, firmware, client = with_controller()
    rng = random.Random(3)
    receive = firmware.receive
    lost = 0

    def unreliable(data):
        nonlocal lost
        chance = rng.random()
        if chance < 0.2:
            lost += 1
            return b""  # 要求遺失
        reply = receive(data)
        if chance < 0.5:
            lost += 1
            return b""  # 已經算過，但回應遺失
        return reply

    firmware.receive = unreliable
    total = 0
    for number in range(200):
        inputs = rng.randrange(9), rng.randrange(9)
        total += inputs[0] + 2 * inputs[1]
        while True:
            try:
                assert client.step_controller(number, inputs, 1) == (total,)
                break
            except TimeoutError:
                pass
    assert lost > 100


def test_wrong_or_missing_controller():
    _, _, client = with_controller()
    client.step_controller(0, (1, 0), 1)
    with pytest.raises(DeviceStateError, match="沒有這個控制器") as caught:
        client.reset_controller(1)
    assert "燒錄" in caught.value.fix
    assert client.step_controller(1, (1, 0), 1) == (2,)  # 拒絕時狀態不變

    _, _, client = link()
    client.open()
    assert client.controller() is None
    with pytest.raises(DeviceStateError, match="沒有這個控制器"):
        client.reset_controller(0)


def test_firmware_from_before_controllers():
    _, firmware, client = link()
    client.open()
    execute = firmware._execute
    firmware._execute = lambda kind, payload: execute(0x30 if kind >= 6 else kind, payload)
    with pytest.raises(DeviceError, match="不支援的要求") as caught:
        client.controller()
    assert "版本" in caught.value.fix


@pytest.mark.parametrize("value", [math.nan, math.inf, 1e39])
def test_bad_controller_inputs_are_not_sent(value):
    _, _, client = with_controller()
    with pytest.raises(DeviceError, match="第 0 步的輸入") as caught:
        client.step_controller(0, (0, value), 1)
    assert "發散" in caught.value.fix
    assert client.step_controller(0, (1, 0), 1) == (1,)


def test_controller_that_diverges_must_be_reset():
    _, _, client = with_controller()
    client.step_controller(0, (3e38, 0), 1)
    for number in (1, 1, 0, 2):  # 回應遺失後重送時，原因仍然相同
        with pytest.raises(DeviceStateError, match="無限大"):
            client.step_controller(number, (3e38, 0), 1)
    client.reset_controller(Accumulator.info.id)
    assert client.step_controller(0, (1, 0), 1) == (1,)


def test_new_connection_must_reset_the_controller():
    clock, firmware, client = with_controller()
    client.step_controller(0, (1, 0), 1)
    other = Client(Loopback(firmware, sleep=clock.sleep), clock=clock, timeout=0.5)
    other.open()
    with pytest.raises(DeviceError, match="還沒有重設"):
        other.step_controller(1, (1, 0), 1)


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        (MessageType.CONTROLLER, b"\0"),
        (MessageType.RESET, b""),
        (MessageType.RESET, bytes(5)),
        (MessageType.STEP, b""),
        (MessageType.STEP, pack_step(0, [1])),
        (MessageType.STEP, pack_step(0, [1, 2, 3])),
    ],
)
def test_malformed_controller_requests(kind, payload):
    _, _, client = with_controller()
    with pytest.raises(DeviceError, match=RejectCode.PAYLOAD.label):
        client._request(kind, payload)
    assert client.step_controller(0, (1, 0), 1) == (1,)


@pytest.mark.parametrize("results", [[1, 2], [], [math.nan]])
def test_malformed_controller_results(results):
    _, firmware, client = with_controller()
    firmware._execute = lambda kind, payload: pack_results(results)
    with pytest.raises(DeviceDataError):
        client.step_controller(0, (1, 0), 1)
