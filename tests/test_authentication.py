"""通訊協定的身分驗證：金鑰、證明、封包的識別碼，以及沒有金鑰的程式不能輸出。"""

import hashlib
import json
import pickle
import random
import struct
import traceback
from pathlib import Path

import pytest
from test_protocol import AI0, AO0, DO0, FakeClock, reference_wire

from labcontrol.io import client as client_module
from labcontrol.io.authentication import (
    MAX_KEY,
    MIN_KEY,
    TAG_SIZE,
    Key,
    KeyFormatError,
    Seal,
    new_key,
)
from labcontrol.io.client import Client, IdentityError
from labcontrol.io.device import DeviceDataError, DeviceLostError
from labcontrol.io.protocol import (
    MAX_PAYLOAD,
    REPLY,
    Decoder,
    Frame,
    MessageType,
    RejectCode,
    Welcome,
    encode,
    pack_items,
    pack_setup,
)
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

VECTORS = Path(__file__).parent / "data" / "protocol" / "auth_v1.json"
TEXT = "test-only-key-0123456789"  # 只用於測試
OTHER = "test-only-key-012345678X"


def reference_hmac(key, message):
    """依 RFC 2104 的定義計算，不使用 hmac 模組。"""
    block = key.ljust(64, b"\0")
    inner = hashlib.sha256(bytes(b ^ 0x36 for b in block) + message).digest()
    return hashlib.sha256(bytes(b ^ 0x5C for b in block) + inner).digest()


class Line(Loopback):
    """記錄電腦送出的每一段資料，和能監聽網路的人相同。"""

    def __init__(self, firmware, clock):
        super().__init__(firmware, sleep=clock.sleep)
        self.sent, self.received = [], []

    def send(self, data):
        self.sent.append(data)
        super().send(data)
        self.received.append(self._incoming[-1])


def board(key=TEXT, **options):
    clock = FakeClock()
    return clock, SimulatedFirmware(clock=clock, key=key and Key(key), **options)


def connect(clock, firmware, key=TEXT):
    line = Line(firmware, clock)
    return line, Client(line, clock=clock, timeout=0.5, key=key and Key(key))


def running():
    """已經證明身分，並輸出 2.5 V 與高電位。"""
    clock, firmware = board()
    line, client = connect(clock, firmware)
    client.open()
    client.setup(0.5, {AI0: 0, AO0: 1.0, DO0: False})
    client.write({AO0: 2.5, DO0: True})
    return clock, firmware, line, client


def frames(data):
    return Decoder(sealed=True).feed(data)


# 金鑰與識別碼


def test_reference_matches_rfc_4231():
    """RFC 4231 第 4.2 與 4.3 節。"""
    assert reference_hmac(b"\x0b" * 20, b"Hi There").hex() == (
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    )
    assert reference_hmac(b"Jefe", b"what do ya want for nothing?").hex() == (
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )


@pytest.mark.parametrize("length", [MIN_KEY, 33, MAX_KEY])
def test_proofs_follow_the_specification(length):
    rng = random.Random(length)
    text = "".join(chr(rng.randrange(0x21, 0x7F)) for _ in range(length))
    session, challenge, nonce = rng.getrandbits(32), rng.randbytes(16), rng.randbytes(16)
    found, rest = Key(text), struct.pack("<I", session) + challenge + nonce

    def expected(purpose):
        return reference_hmac(text.encode(), purpose + rest)

    assert found.client_proof(session, challenge, nonce) == expected(b"LabControl 1 client")
    assert found.device_proof(session, challenge, nonce) == expected(b"LabControl 1 device")
    data = rng.randbytes(50)
    tag = reference_hmac(expected(b"LabControl 1 session"), data)[:8]
    assert found.seal(session, challenge, nonce).tag(data) == tag


def test_wire_format_is_frozen():
    """韌體的實作也須和這些資料相同。"""
    data = json.loads(VECTORS.read_text(encoding="utf-8"))
    key, session = Key(data["key"]), data["session"]
    challenge, nonce = bytes.fromhex(data["challenge"]), bytes.fromhex(data["nonce"])
    assert key.client_proof(session, challenge, nonce).hex() == data["client_proof"]
    assert key.device_proof(session, challenge, nonce).hex() == data["device_proof"]
    seal = key.seal(session, challenge, nonce)
    session_key = bytes.fromhex(data["session_key"])
    for vector in data["frames"]:
        payload, wire = bytes.fromhex(vector["payload"]), bytes.fromhex(vector["wire"])
        frame = Frame(vector["type"], session, vector["sequence"], payload)
        header = struct.pack("<BBII", 1, frame.type, session, frame.sequence)
        tag = reference_hmac(session_key, header + payload)[:8] if vector["sealed"] else b""
        assert reference_wire(1, frame.type, session, frame.sequence, payload + tag) == wire
        assert encode(frame, seal if vector["sealed"] else None) == wire, vector["name"]
    assert len(payload) == MAX_PAYLOAD and frames(wire)[0].payload == payload + tag


@pytest.mark.parametrize(
    "text", ["", "a" * (MIN_KEY - 1), "a" * (MAX_KEY + 1), "hunter2 " * 3, "密碼" * 10, "a\0" * 9]
)
def test_unusable_keys_are_not_repeated_in_the_message(text):
    with pytest.raises(KeyFormatError) as caught:
        Key(text)
    assert caught.value.fix and (not text or text.strip() not in str(caught.value))


def test_keys_are_never_shown_or_stored():
    key = Key(f" {TEXT}\n")  # 複製時多出的空白
    assert key.client_proof(1, b"", b"") == Key(TEXT).client_proof(1, b"", b"")
    for shown in (repr(key), str(key), f"{key}", repr(key.seal(1, b"", b""))):
        assert TEXT not in shown
    assert not hasattr(key, "__dict__")
    with pytest.raises(TypeError):
        pickle.dumps(key)


def test_new_keys_are_usable_and_different():
    keys = {new_key() for _ in range(50)}
    assert len(keys) == 50 and all(Key(text) for text in keys)


# 連線


def test_normal_session_with_a_key():
    _, firmware, line, client = running()
    firmware.inputs = {"AI0": 3.3}
    assert client.read([AI0])[1] == (3.3,)
    assert client.describe(AO0) == firmware.channels[AO0]
    assert firmware.outputs == {"AO0": 2.5, "DO0": True}
    client.setup(1, {n: 0 for n in range(8)})
    traffic = b"".join(line.sent + line.received)
    assert TEXT.encode() not in traffic


def test_watchdog_still_works():
    clock, firmware, _, client = running()
    clock.sleep(0.51)
    firmware.poll()
    assert firmware.tripped and firmware.outputs == {"AO0": 1.0, "DO0": False}
    with pytest.raises(Exception, match="看門狗"):
        client.write({AO0: 2.0})


def test_largest_messages_fit():
    clock, firmware = board(controller=Many())
    _, client = connect(clock, firmware)
    client.open()
    client.reset_controller(7)
    assert client.step_controller(0, [1.0] * 31, 32) == (31.0,) * 32


class Many:
    """輸入與輸出都是最多的數量，因此內容剛好是 128 個位元組。"""

    from labcontrol.io.protocol import ControllerInfo

    info = ControllerInfo(31, 32, 7)

    def reset(self):
        pass

    def step(self, inputs):
        return [sum(inputs)] * 32


@pytest.mark.parametrize("key", [OTHER, TEXT.upper(), None])
def test_wrong_or_missing_key_cannot_connect_or_disturb(key):
    """使用中的連線、輸出與看門狗都不受影響。"""
    clock, firmware, _, client = running()
    before = dict(firmware.outputs)
    _, intruder = connect(clock, firmware, key)
    with pytest.raises(IdentityError) as caught:
        intruder.open()
        intruder.setup(5, {AO0: 0})
    assert ("沒有提供金鑰" if key is None else "不接受這個金鑰") in str(caught.value)
    shown = "".join(traceback.format_exception(caught.value))
    assert TEXT not in shown and (key is None or key not in shown)
    assert firmware.outputs == before
    client.write({AO0: 3.0})
    assert firmware.outputs["AO0"] == 3.0


def test_failed_client_keeps_no_session():
    clock, firmware = board()
    _, client = connect(clock, firmware, OTHER)
    with pytest.raises(IdentityError):
        client.open()
    with pytest.raises(Exception, match="還沒有建立連線"):
        client.write({AO0: 1})


def test_right_key_takes_over():
    clock, firmware, _, client = running()
    _, other = connect(clock, firmware)
    other.open()
    with pytest.raises(DeviceLostError, match="由其他程式連線"):
        client.write({AO0: 3.0})
    other.setup(1, {AO0: 0})
    other.write({AO0: 4.0})
    assert firmware.outputs["AO0"] == 4.0


def test_restarted_board_is_reported_as_lost():
    _, firmware, _, client = running()
    firmware.reset()
    with pytest.raises(DeviceLostError):
        client.write({AO0: 3.0})
    client.open()
    client.setup(1, {AO0: 0})
    client.write({AO0: 3.0})
    assert firmware.outputs == {"AO0": 3.0}


# 沒有金鑰的人

EVERY_REQUEST = {
    MessageType.DESCRIBE: b"\0",
    MessageType.SETUP: pack_setup(60000, {AO0: 5.0}),
    MessageType.READ: b"",
    MessageType.WRITE: pack_items({AO0: 5.0}),
    MessageType.CONTROLLER: b"",
    MessageType.RESET: bytes(4),
    MessageType.STEP: bytes(4),
}


def greet(firmware, nonce=1):
    (welcome,) = frames(firmware.receive(encode(Frame(MessageType.HELLO, 0, nonce))))
    return welcome.session


@pytest.mark.parametrize("kind", EVERY_REQUEST)
def test_every_request_needs_the_proof(kind):
    _, firmware, _, client = running()
    before = dict(firmware.outputs)
    session = greet(firmware)
    request = Frame(kind, session, 1, EVERY_REQUEST[kind])
    (reply,) = frames(firmware.receive(encode(request)))
    assert (reply.type, reply.payload) == (MessageType.REJECT, bytes([RejectCode.IDENTITY]))
    assert firmware.outputs == before
    client.write({AO0: 3.0})


@pytest.mark.parametrize("kind", EVERY_REQUEST)
def test_guessing_the_session_is_not_enough(kind):
    """連線代碼每次加 1，因此由 HELLO 就能猜到使用中的代碼。"""
    clock, firmware, _, client = running()
    before = dict(firmware.outputs)
    session = greet(firmware) - 1
    assert session == client._session
    for payload in (EVERY_REQUEST[kind], EVERY_REQUEST[kind] + bytes(TAG_SIZE)):
        for sequence in (client._sequence + 1, 0xFFFFFFFF):
            assert firmware.receive(encode(Frame(kind, session, sequence, payload))) == b""
    assert firmware.outputs == before
    client.write({AO0: 3.0})  # 序號沒有被占用，原本的電腦不受影響
    clock.sleep(0.51)
    firmware.poll()
    assert firmware.tripped  # 偽造的寫入也不能讓看門狗重新計時


def test_recorded_traffic_cannot_be_replayed():
    """重送監聽到的全部內容，在同一次連線、新的連線與重新開機後都沒有作用。"""
    clock, firmware, line, client = running()
    client.write({AO0: 4.0})
    recorded = list(line.sent)
    client.write({AO0: 2.0})
    for data in recorded:
        firmware.receive(data)
    assert firmware.outputs["AO0"] == 2.0
    client.write({AO0: 2.5})

    _, later = connect(clock, firmware)
    later.open()
    later.setup(1, {AO0: 0})
    later.write({AO0: 1.5})
    for data in recorded:
        firmware.receive(data)
    assert firmware.outputs["AO0"] == 1.5

    salt = client._session - 1  # 最壞的情形：重新開機後配給相同的連線代碼
    firmware.reset(salt)
    for data in recorded:
        firmware.receive(data)
    assert firmware.outputs == {}


def prove(firmware, session, sequence, claim):
    (reply,) = frames(firmware.receive(encode(Frame(MessageType.PROVE, session, sequence, claim))))
    return reply


def test_each_challenge_allows_one_attempt():
    _, firmware = board()
    session, key, nonce = greet(firmware), Key(TEXT), bytes(16)
    ask = Frame(MessageType.CHALLENGE, session, 1)
    (reply,) = frames(firmware.receive(encode(ask)))
    good = nonce + key.client_proof(session, reply.payload, nonce)
    wrong = good[:-1] + bytes([good[-1] ^ 1])
    assert prove(firmware, session, 2, wrong).payload == bytes([RejectCode.IDENTITY])
    assert prove(firmware, session, 3, good).payload == bytes([RejectCode.IDENTITY])
    (again,) = frames(firmware.receive(encode(Frame(MessageType.CHALLENGE, session, 4))))
    assert again.payload != reply.payload
    assert prove(firmware, session, 5, good).payload == bytes([RejectCode.IDENTITY])


@pytest.mark.parametrize("claim", [b"", bytes(47), bytes(49), bytes(128)])
def test_malformed_claims(claim):
    _, firmware = board()
    session = greet(firmware)
    firmware.receive(encode(Frame(MessageType.CHALLENGE, session, 1)))
    assert prove(firmware, session, 2, claim).payload == bytes([RejectCode.PAYLOAD])


def test_proof_without_a_challenge():
    _, firmware = board()
    claim = bytes(16) + Key(TEXT).client_proof(greet(firmware), bytes(16), bytes(16))
    assert prove(firmware, greet(firmware), 1, claim).payload == bytes([RejectCode.IDENTITY])


def test_every_changed_bit_is_refused():
    """改變內容後重新計算檢查碼，和能修改封包的人相同。"""
    _, firmware, _, client = running()
    client._sequence += 1
    frame = Frame(MessageType.WRITE, client._session, client._sequence, pack_items({AO0: 4.0}))
    (sealed,) = frames(encode(frame, client._seal))
    for bit in range(8 * len(sealed.payload)):
        changed = bytearray(sealed.payload)
        changed[bit // 8] ^= 1 << bit % 8
        data = encode(Frame(sealed.type, sealed.session, sealed.sequence, bytes(changed)))
        assert firmware.receive(data) == b""
    assert firmware.outputs["AO0"] == 2.5
    for kind in (MessageType.SETUP, MessageType.STEP):  # 識別碼也涵蓋種類與序號
        data = encode(Frame(kind, sealed.session, sealed.sequence, sealed.payload))
        assert firmware.receive(data) == b""
    data = encode(Frame(sealed.type, sealed.session, sealed.sequence + 1, sealed.payload))
    assert firmware.receive(data) == b""
    assert frames(firmware.receive(encode(sealed)))[0].type == MessageType.WRITE | REPLY
    assert firmware.outputs["AO0"] == 4.0


# 冒充的裝置


def impostor(answer):
    """不知道金鑰的裝置：``answer`` 由要求產生回應的內容。"""
    clock = FakeClock()

    class Fake(Loopback):
        def __init__(self):
            self._waiting = []

        def send(self, data):
            (request,) = frames(data)
            kind, payload, session = request.type | REPLY, answer(request), request.session
            if request.type == MessageType.HELLO:
                payload, session = Welcome(1, "a", "b").pack(), 9
            if payload is None:
                kind, payload = MessageType.REJECT, bytes([RejectCode.TYPE])
            self._waiting.append(encode(Frame(kind, session, request.sequence, payload)))

        def receive(self, timeout):
            if self._waiting:
                return self._waiting.pop(0)
            clock.sleep(timeout)
            return b""

    return Client(Fake(), clock=clock, timeout=0.5, key=Key(TEXT))


def test_device_must_prove_it_knows_the_key():
    def answer(request):
        if request.type == MessageType.CHALLENGE:
            return bytes(16)
        return request.payload[16:48]  # 把電腦的證明原封不動送回

    with pytest.raises(IdentityError, match="裝置無法證明"):
        impostor(answer).open()


def test_device_without_identification_is_refused():
    """較舊的韌體，或裝置沒有設定金鑰。"""
    clock, firmware = board(key=None)
    _, client = connect(clock, firmware)
    with pytest.raises(IdentityError, match="沒有使用身分驗證"):
        client.open()
    with pytest.raises(IdentityError, match="沒有使用身分驗證"):
        impostor(lambda request: None).open()


@pytest.mark.parametrize("size", [0, 15, 17])
def test_malformed_challenge(size):
    with pytest.raises(DeviceDataError, match="亂數的長度"):
        impostor(lambda request: bytes(size)).open()


def test_forged_confirmations_are_ignored():
    """沒有識別碼的確認不算數，否則會誤以為裝置已經回到安全值。"""
    clock, _, line, client = running()

    def forge(data):
        (request,) = frames(data)
        for payload in (b"", bytes(TAG_SIZE), request.payload[-TAG_SIZE:]):
            reply = Frame(request.type | REPLY, request.session, request.sequence, payload)
            line._incoming.append(encode(reply))

    line.send = forge
    before = clock.now
    with pytest.raises(TimeoutError):
        client.write({AO0: 1.0})
    assert clock.now == pytest.approx(before + 0.5)


# 沒有金鑰時和原本相同


def test_nothing_changes_without_a_key(monkeypatch):
    """序列埠：要求的內容與次數都不變，也沒有用到金鑰的程式。"""
    monkeypatch.setattr(client_module, "new_nonce", None)
    monkeypatch.setattr(Seal, "tag", None)
    clock, firmware = board(key=None)
    line, client = connect(clock, firmware, None)
    client.open()
    client.setup(0.5, {AO0: 1.0})
    client.write({AO0: 2.5})
    requests = [frame for data in line.sent for frame in Decoder().feed(data)]
    assert [(r.type, r.payload) for r in requests] == [
        (MessageType.HELLO, b""),
        (MessageType.SETUP, pack_setup(500, {AO0: 1.0})),
        (MessageType.WRITE, pack_items({AO0: 2.5})),
    ]
    assert firmware.outputs == {"AO0": 2.5}


def test_random_attacks_never_change_the_output():
    """隨機的內容、種類、代碼與重送，混在正常的命令之間。"""
    rng = random.Random(77)
    clock, firmware, line, client = running()
    for _ in range(1500):
        session = rng.choice([client._session, client._session + 1, 0, rng.getrandbits(32)])
        kind = rng.choice([*range(1, 12), rng.randrange(256)])
        sequence = rng.choice([client._sequence + 1, rng.getrandbits(32)])
        payload = rng.choice([rng.randbytes(rng.randrange(60)), pack_items({AO0: 5.0})])
        before = dict(firmware.outputs)
        firmware.receive(encode(Frame(kind, session, sequence, payload)))
        firmware.receive(rng.choice(line.sent))
        assert firmware.outputs == before
        if rng.random() < 0.3:
            value = float(rng.randrange(1, 5))
            client.write({AO0: value})
            assert firmware.outputs["AO0"] == value
            line.sent = line.sent[-40:]
        clock.sleep(0.001)


# 以 UDP 傳送時可能發生的情形


def test_duplicated_and_late_requests_do_not_break_the_connection():
    """每個要求都送達兩次，上一個要求又晚到一次。"""
    clock, firmware = board()
    line, client = connect(clock, firmware)
    deliver, last = line.send, []

    def send(data):
        for copy in (data, data, *last):
            deliver(copy)
        last[:] = [data]

    line.send = send
    client.open()
    client.setup(0.5, {AO0: 1.0})
    client.write({AO0: 2.0})
    client.write({AO0: 3.0})
    assert firmware.outputs == {"AO0": 3.0}


def test_challenge_belongs_to_one_session():
    _, firmware = board()
    first = greet(firmware, 1)
    (reply,) = frames(firmware.receive(encode(Frame(MessageType.CHALLENGE, first, 1))))
    second, nonce = greet(firmware, 2), bytes(16)
    claim = nonce + Key(TEXT).client_proof(second, reply.payload, nonce)
    assert prove(firmware, second, 1, claim).payload == bytes([RejectCode.IDENTITY])


def test_sequence_continues_after_the_proof():
    clock, firmware = board()
    _, fresh = connect(clock, firmware)
    fresh.open()
    assert fresh._sequence == 2 and firmware._sequence == 2
    early = Frame(MessageType.READ, fresh._session, 2)
    assert firmware.receive(encode(early, fresh._seal)) == b""


def test_both_sides_use_new_random_numbers():
    clock, firmware = board()
    seen = set()
    for _ in range(20):
        line, client = connect(clock, firmware)
        client.open()
        for data in line.sent + line.received:
            for frame in frames(data):
                if frame.type == MessageType.CHALLENGE | REPLY:
                    seen.add(frame.payload)
                elif frame.type == MessageType.PROVE:
                    seen.add(frame.payload[:16])
    assert len(seen) == 40
