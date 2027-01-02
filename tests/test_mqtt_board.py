"""以 MQTT 連接控制板：電腦端的驅動與 ESP32 韌體的用戶端，經由本機的代理伺服器比對。

韌體是在電腦上編譯的同一份程式；沒有經過無線網路，也沒有使用任何實際的控制板。
"""

import ctypes
import itertools
import json
import random
import shutil
import socket
import threading
import time

import pytest

pytest.importorskip("paho.mqtt")
pytest.importorskip("amqtt")

from mqtt_broker import HOST, PASSWORD, USER, Relay, RunningBroker, RunningMosquitto, free_port
from network_board import TEXT
from paho.mqtt.client import Client as Paho
from paho.mqtt.enums import CallbackAPIVersion
from test_firmware import VERSION, HostFirmware, libraries  # noqa: F401

from labcontrol.io import mqtt_board
from labcontrol.io.client import IdentityError
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    DeviceError,
    DeviceLostError,
    DeviceTimeoutError,
    Direction,
    Fallback,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    DeviceConfigError,
    create_device,
    dump_config,
    find_problems,
    parse_config,
)
from labcontrol.io.drivers import ListedChannel, SecretError
from labcontrol.io.mqtt import MqttDriver
from labcontrol.io.mqtt_board import MqttBoardDriver
from labcontrol.io.protocol import (
    Decoder,
    Frame,
    MessageType,
    encode,
    pack_items,
    pack_setup,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs

TOPIC = "lab/board1"
WRONG = "test-only-key-012345678X"
IDLE, CONNECTING, GREETING, SUBSCRIBING, READY = range(5)
FREE = float("inf")


@pytest.fixture(autouse=True)
def no_secrets(monkeypatch):
    for name in ("KEY", "PASSWORD"):
        monkeypatch.delenv(f"LABCONTROL_MQTT_BOARD_{name}", raising=False)


@pytest.fixture(scope="module", params=["amqtt", "mosquitto"])
def each_broker(request):
    if request.param == "mosquitto" and shutil.which("mosquitto") is None:
        pytest.skip("沒有安裝 mosquitto，只以 amqtt 測試")
    made = {"amqtt": RunningBroker, "mosquitto": RunningMosquitto}[request.param]()
    yield made
    made.stop()


@pytest.fixture(scope="module")
def broker():
    made = RunningBroker()
    yield made
    made.stop()


def firmware_of(
    library, port, topic=TOPIC, user="", password="", clock=time.monotonic, sensor=None
):
    firmware = HostFirmware(library, clock, salt=random.getrandbits(32))
    assert firmware.secure(TEXT)
    assert begin(firmware, HOST, port, user, password, topic)
    if sensor is not None:  # GPIO 編號與毫秒
        firmware._library.lc_mqtt_report(firmware._self, *sensor)
    return firmware


def begin(firmware, host, port, user, password, topic):
    texts = [text.encode() for text in (host, user, password, topic)]
    return firmware._library.lc_mqtt_begin(
        firmware._self, texts[0], ctypes.c_uint16(port), *texts[1:]
    )


def poll(firmware, milliseconds):
    firmware._sync()
    firmware._set_inputs()
    return firmware._library.lc_mqtt_poll(firmware._self, ctypes.c_uint32(milliseconds))


class Board:
    """在另一個執行緒執行韌體的主迴圈。``pace`` 加快重新連線的計時，看門狗不受影響。"""

    def __init__(self, library, port, *, pace=1, **options):
        self.firmware = firmware_of(library, port, **options)
        self.pace = pace
        self.state = IDLE
        self.pause = threading.Event()  # 不處理網路，看門狗仍執行
        self.history = []  # 每次輸出改變後的值
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        began = time.monotonic()
        while not self._done.is_set():
            with self._lock:
                self.firmware.poll()
                if not self.pause.is_set():
                    now = int((time.monotonic() - began) * 1000 * self.pace)
                    self.state = poll(self.firmware, now)
                outputs = self.firmware.outputs
                if not self.history or outputs != self.history[-1]:
                    self.history.append(outputs)
            time.sleep(0.0005)

    @property
    def outputs(self):
        with self._lock:
            return self.firmware.outputs

    @property
    def refused(self):
        with self._lock:
            return self.firmware._library.lc_mqtt_refused(self.firmware._self)

    def ready(self):
        until(lambda: self.state == READY, 10)
        return self

    def stop(self):
        self._done.set()
        self._thread.join()
        assert self.firmware.violations == 0


@pytest.fixture
def plug(libraries):  # noqa: F811
    made = []

    def start_(port, **options):
        made.append(Board(libraries["ESP32"], port, **options))
        return made[-1]

    yield start_
    for board in made:
        board.stop()


def until(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.002)


def config(port, topic=TOPIC, timeout=0.5, **settings):
    return DeviceConfig(
        "馬達", "labcontrol.mqtt_board", f"{HOST}:{port}", timeout, {"topic": topic, **settings}
    )


def identify(port, *, key=TEXT, password=None, **options):
    secrets = {"key": key} | ({"password": password} if password else {})
    return create_device(config(port, **options), MqttBoardDriver(), secrets, environ={})


def start(device, *inputs, limit=5.0):
    device.connect("DO13", "AO25", *inputs, fallback=Fallback({"DO13": False, "AO25": 0.5}, limit))


SAFE = {"DO13": False, "AO25": 0.5}


class Snoop:
    """同一個代理伺服器上的其他程式：記錄全部的要求，也能送出任意內容。"""

    def __init__(self, port, repeat=0, topic=f"{TOPIC}/request/#"):
        self.seen = []
        ready = threading.Event()
        self._client = client = Paho(CallbackAPIVersion.VERSION2)
        self._mine = set()

        def received(_, __, message):
            data = bytes(message.payload)
            if data not in self._mine:
                self._mine.add(data)
                self.seen.append((message.topic, data))
                for _ in range(repeat):
                    client.publish(message.topic, data)

        client.on_message = received
        client.on_subscribe = lambda *_: ready.set()
        client.connect(HOST, port)
        client.subscribe(topic)
        client.loop_start()
        assert ready.wait(10)

    def send(self, topic, data, retain=False):
        self._client.publish(topic, data, qos=1, retain=retain).wait_for_publish(10)

    def close(self):
        self._client.disconnect()
        self._client.loop_stop()


# --- 正常使用 ---


def test_values_are_exchanged(plug, each_broker):
    board = plug(each_broker.port).ready()
    device = identify(each_broker.port)
    assert [c.name for c in device.channels] == [c.name for c in board.firmware.channels]
    assert device.name == "馬達" and device.watchdog.provider == "控制板的韌體"
    assert device.verification is None
    assert board.outputs == {}  # 讀取通道不驅動腳位
    rng = random.Random(3)
    with device:
        start(device, "AI32", "AI39")
        for _ in range(100):
            volts = {name: round(rng.uniform(0, 3.3), 3) for name in ("AI32", "AI39")}
            board.firmware.inputs.update(volts)
            wanted = {"DO13": rng.random() < 0.5, "AO25": round(rng.uniform(0, 3.3), 3)}
            device.write(wanted)
            assert board.outputs == pytest.approx(wanted)
            assert device.read(*volts).values == pytest.approx(volts)


def test_longest_topic_and_messages(plug, broker):
    topic = "a" * 31 + "/" + "b" * 32
    assert len(topic) == mqtt_board.MAX_TOPIC
    board = plug(broker.port, topic=topic).ready()
    device = identify(broker.port, topic=topic)
    with device:
        names = [c.name for c in device.channels if c.name.startswith("AI")]
        board.firmware.inputs.update({name: 0.0 for name in names})
        device.connect(*names)
        assert len(device.read().values) == len(names) > 4


def test_boards_with_other_topics_are_separate(plug, broker):
    boards = [plug(broker.port, topic=f"lab/{name}").ready() for name in ("a", "a/b", "ab")]
    devices = [identify(broker.port, topic=f"lab/{name}") for name in ("a", "a/b", "ab")]
    for number, device in enumerate(devices):
        start(device)
        device.write({"DO13": True, "AO25": number + 1.0})
    for number, (board, device) in enumerate(zip(boards, devices, strict=True)):
        assert board.outputs == {"DO13": True, "AO25": number + 1.0}
        device.close()


def test_the_later_computer_takes_over(plug, broker):
    board = plug(broker.port).ready()
    first, second = identify(broker.port), identify(broker.port)
    start(first)
    first.write({"DO13": True, "AO25": 1.0})
    start(second)
    assert board.outputs == SAFE
    second.write({"DO13": True, "AO25": 2.0})
    with pytest.raises(DeviceLostError):
        first.write({"DO13": False, "AO25": 3.0})
    assert board.outputs == {"DO13": True, "AO25": 2.0}
    first.close()
    second.close()


def test_nothing_is_left_on_the_broker(plug, each_broker):
    """保留的命令會在控制板重新連線時傳來，因此兩端都不可要求保留。"""
    plug(each_broker.port).ready()
    with identify(each_broker.port) as device:
        start(device)
        device.write({"DO13": True, "AO25": 1.0})
    snoop = Snoop(each_broker.port, topic=f"{TOPIC}/#")
    time.sleep(0.3)
    assert snoop.seen == []
    snoop.send(f"{TOPIC}/other", b"x")
    until(lambda: snoop.seen)  # 訂閱確實有效
    snoop.close()


# --- 沒有裝置收到 ---


def test_accepted_by_the_broker_is_not_received(each_broker, monkeypatch):
    """沒有任何控制板訂閱時，代理伺服器仍會接受訊息。"""
    monkeypatch.setattr(mqtt_board, "CONNECT_TIMEOUT", 0.6)
    began = time.monotonic()
    with pytest.raises(DeviceTimeoutError, match="已連上代理伺服器，但主題「lab/board1」"):
        identify(each_broker.port)
    assert time.monotonic() - began < 3


def test_silent_board_is_a_timeout_and_never_confirmed(plug, broker):
    board = plug(broker.port).ready()
    limits = {"DO13": OutputLimit(False), "AO25": OutputLimit(0.5, rate=FREE)}
    outputs = SafeOutputs(identify(broker.port, timeout=0.1), limits, command_timeout=0.3)
    outputs.connect()
    assert outputs.safe_confirmed
    outputs.enable()
    outputs.write({"DO13": True, "AO25": 2.0})
    assert board.outputs == {"DO13": True, "AO25": 2.0}
    board.pause.set()
    with pytest.raises(DeviceError):
        outputs.write({"DO13": True, "AO25": 3.0})
    time.sleep(0.2)
    assert not outputs.safe_confirmed and outputs.state is not OutputState.ENABLED
    until(lambda: board.outputs == SAFE)  # 由看門狗完成
    board.history.clear()
    board.pause.clear()  # 中斷期間的命令這時才到達
    until(lambda: outputs.safe_confirmed)  # 控制板自己確認之後才算
    assert all(each == SAFE for each in board.history)
    outputs.close()


# --- 重複、亂序與過期的訊息 ---


def test_repeated_messages_are_executed_once(plug, each_broker):
    """每個要求都另外送出 3 次，最後再把全部的要求重播一次。"""
    board = plug(each_broker.port).ready()
    snoop = Snoop(each_broker.port, repeat=3)
    device = identify(each_broker.port)
    start(device, limit=60)
    board.history.clear()
    wanted = [{"DO13": bool(n % 2), "AO25": 1 + n / 64} for n in range(40)]
    for each in wanted:
        device.write(each)
    for topic, data in snoop.seen:
        snoop.send(topic, data)
    time.sleep(0.2)
    until(lambda: board.history[-1] == wanted[-1])
    assert board.history[-40:] == wanted and len(board.history) <= 41
    assert len(snoop.seen) > 40
    device.write({"DO13": False, "AO25": 3.0})  # 仍可使用
    assert board.outputs == {"DO13": False, "AO25": 3.0}
    device.close()
    snoop.close()


def test_late_messages_do_not_replace_newer_ones(plug, broker):
    board = plug(broker.port).ready()
    device = identify(broker.port)
    start(device)
    device.write(SAFE)
    client, transport = device._link.client, device._link.transport
    numbers = {c.name: n for n, c in enumerate(device.channels)}

    def command(ahead, volts):
        items = pack_items({numbers["DO13"]: True, numbers["AO25"]: volts})
        frame = Frame(MessageType.WRITE, client._session, client._sequence + ahead, items)
        return encode(frame, client._seal)

    board.history.clear()
    for ahead, volts in ((3, 3.0), (1, 1.0), (2, 2.0), (3, 1.5)):
        transport.send(command(ahead, volts))
    until(lambda: board.outputs["AO25"] == 3.0)
    time.sleep(0.2)
    assert board.outputs == {"DO13": True, "AO25": 3.0}
    assert [each["AO25"] for each in board.history] in ([0.5, 3.0], [3.0])
    device.close()


def test_retained_requests_are_not_executed(plug, each_broker):
    """保留的要求在訂閱時才傳來，因此以還有效的連線與序號測試。"""
    board = plug(each_broker.port, pace=50).ready()
    device = identify(each_broker.port)
    start(device)
    client, numbers = device._link.client, {c.name: n for n, c in enumerate(device.channels)}
    items = pack_items({numbers["DO13"]: True, numbers["AO25"]: 3.0})
    frame = Frame(MessageType.WRITE, client._session, client._sequence + 1, items)
    board.pause.set()
    time.sleep(0.05)
    snoop = Snoop(each_broker.port)
    topic = device._link.transport._request
    snoop.send(topic, encode(frame, client._seal), retain=True)
    with board._lock:  # 沒有處理上面即時的訊息，直接重新連線
        board.firmware._library.lc_mqtt_close(board.firmware._self)
    board.pause.clear()
    until(lambda: board.state != READY)
    board.ready()
    time.sleep(0.2)
    assert board.outputs == {} or board.outputs == SAFE
    snoop.send(topic, encode(frame, client._seal))  # 內容確實有效，只因為是保留的才略過
    until(lambda: board.outputs == {"DO13": True, "AO25": 3.0})
    snoop.send(topic, b"", retain=True)  # 清除保留的訊息
    device.close()
    snoop.close()


def test_retained_replies_are_not_used(broker):
    transport = mqtt_board.MqttTransport(mqtt_setup(broker.port))
    snoop = Snoop(broker.port)
    snoop.send(transport._reply, b"old", retain=True)
    transport.start()
    assert transport.receive(0.3) == b""
    snoop.send(transport._reply, b"new")
    assert transport.receive(2) == b"new"
    snoop.send(transport._reply, b"", retain=True)
    transport.close()
    snoop.close()


def mqtt_setup(port):
    found = []

    class Driver(MqttBoardDriver):
        def _create(self, setup):
            found.append(setup)
            raise DeviceError("只取得設定", fix="無")

    with pytest.raises(DeviceError, match="只取得設定"):
        create_device(config(port), Driver(), {"key": TEXT}, environ={})
    return found[0]


# --- 身分驗證 ---


def test_wrong_key_does_not_disturb(plug, broker):
    board = plug(broker.port).ready()
    with identify(broker.port) as device:
        start(device)
        device.write({"DO13": True, "AO25": 1.0})
        with pytest.raises(IdentityError):
            identify(broker.port, key=WRONG)
        device.write({"DO13": True, "AO25": 2.0})
        assert board.outputs == {"DO13": True, "AO25": 2.0}


def test_others_on_the_broker_cannot_command(plug, broker):
    """知道主題、連線代碼與序號，但沒有金鑰的程式。"""
    board = plug(broker.port).ready()
    device = identify(broker.port)
    start(device)
    device.write({"DO13": True, "AO25": 2.0})
    client, snoop = device._link.client, Snoop(broker.port)
    board.history.clear()
    for kind, payload in (
        (MessageType.WRITE, pack_items({n: 0.0 for n in range(3)})),
        (MessageType.SETUP, pack_setup(100, {})),
    ):
        for ahead in (1, 1000):
            frame = Frame(kind, client._session, client._sequence + ahead, payload)
            for data in (encode(frame), encode(Frame(kind, frame.session, frame.sequence,
                                                     payload + b"12345678"))):
                snoop.send(device._link.transport._request, data)
                snoop.send(f"{TOPIC}/request/other", data)
    for topic in ("request", "request/", "request/a-b", "request/a/b", f"request/{'a' * 33}"):
        snoop.send(f"{TOPIC}/{topic}", encode(Frame(MessageType.HELLO, 0, 5)))
    snoop.send(f"{TOPIC}/request/big", bytes(20_000))
    time.sleep(0.2)
    device.write({"DO13": True, "AO25": 2.0})
    assert all(each == {"DO13": True, "AO25": 2.0} for each in board.history)
    device.close()
    snoop.close()


# --- 中斷 ---


def test_broker_stops_and_returns(plug, libraries):  # noqa: F811
    broker = RunningBroker()
    board = plug(broker.port, pace=20).ready()
    device = identify(broker.port)
    start(device, limit=0.2)
    device.write({"DO13": True, "AO25": 2.0})
    broker.stop()
    with pytest.raises(DeviceLostError, match="中斷"):
        for _ in range(200):
            device.write({"DO13": True, "AO25": 2.0})
            time.sleep(0.01)
    until(lambda: board.outputs == SAFE and board.state != READY)
    device.close()
    with pytest.raises(DeviceError, match="代理伺服器正在執行"):
        identify(broker.port)
    again = RunningBroker(port=broker.port)
    try:
        board.ready()
        assert board.outputs == SAFE  # 重新連線不會恢復輸出
        with identify(broker.port) as device:
            start(device)
            device.write({"DO13": True, "AO25": 1.0})
            assert board.outputs == {"DO13": True, "AO25": 1.0}
    finally:
        again.stop()


def test_waiting_ends_when_the_broker_closes():
    broker = RunningBroker()
    transport = mqtt_board.MqttTransport(mqtt_setup(broker.port))
    transport.start()
    threading.Timer(0.2, broker.stop).start()
    began = time.monotonic()
    with pytest.raises(ConnectionResetError, match="代理伺服器"):
        transport.receive(30)
    assert time.monotonic() - began < 15
    transport.close()


@pytest.mark.parametrize("side", ["computer", "board"])
def test_commands_held_by_the_network_expire(plug, broker, side):
    relay = Relay(broker.port)
    board = plug(relay.port if side == "board" else broker.port).ready()
    device = identify(relay.port if side == "computer" else broker.port, timeout=0.2)
    start(device, limit=0.3)
    device.write({"DO13": True, "AO25": 2.0})
    relay.stall()
    with pytest.raises(DeviceTimeoutError):
        device.write({"DO13": True, "AO25": 3.0})
    until(lambda: board.outputs == SAFE)
    board.history.clear()
    relay.resume()
    time.sleep(0.3)
    assert all(each == SAFE for each in board.history)
    device.close()
    relay.close()


def test_account(plug, tmp_path):
    from pwdlib.hashers.argon2 import Argon2Hasher

    users = tmp_path / "users"
    users.write_text(f"{USER}:{Argon2Hasher().hash(PASSWORD)}\n")
    broker = RunningBroker(
        {
            "amqtt.plugins.authentication.FileAuthPlugin": {"password_file": str(users)},
            "amqtt.plugins.topic_checking.TopicAccessControlListPlugin": {
                "acl": {USER: ["lab/#"]},
                "publish_acl": {USER: ["lab/#"]},
            },
        }
    )
    try:
        board = plug(broker.port, user=USER, password=PASSWORD).ready()
        assert board.refused == 0
        with identify(broker.port, username=USER, password=PASSWORD) as device:
            start(device)
            device.write({"DO13": True, "AO25": 1.0})
            assert board.outputs == {"DO13": True, "AO25": 1.0}
            assert PASSWORD not in repr(vars(device)) and TEXT not in repr(vars(device))
        with pytest.raises(DeviceError, match="不接受這個帳號或密碼"):
            identify(broker.port)
        with pytest.raises(DeviceError, match="LABCONTROL_MQTT_BOARD_PASSWORD"):
            identify(broker.port, password=PASSWORD)
        stranger = plug(broker.port, user=USER, password="wrong-password")
        until(lambda: stranger.refused in (4, 5), 10)
        elsewhere = plug(broker.port, user=USER, password=PASSWORD, topic="other/board")
        until(lambda: elsewhere.refused == 128, 10)
        assert stranger.state == elsewhere.state == IDLE
    finally:
        broker.stop()


# --- 韌體的用戶端：由測試扮演代理伺服器，時間由測試決定 ---


class Counterpart:
    def __init__(self, library, **options):
        self._server = socket.create_server((HOST, 0))
        self.firmware = firmware_of(library, self._server.getsockname()[1], **options)
        self.now = 1000
        self.line = None

    def step(self, milliseconds=1):
        self.now += milliseconds
        return poll(self.firmware, self.now)

    def accept(self):
        self.step()
        self._server.settimeout(5)
        self.line, _ = self._server.accept()
        self.line.settimeout(0.02)
        self.line.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self.expect(0x10)

    def packets(self):
        """目前收到的全部內容，分成種類與內容。"""
        data = b""
        try:
            while True:
                more = self.line.recv(4096)
                if not more:
                    break
                data += more
        except TimeoutError:
            pass
        found = []
        while data:
            size = shift = 0
            for count, byte in enumerate(data[1:], 2):
                size |= (byte & 127) << shift
                shift += 7
                if byte < 128:
                    break
            found.append((data[0], data[count : count + size]))
            data = data[count + size :]
        return found

    def expect(self, kind):
        for _ in range(20):
            self.step(0)
            if found := self.packets():
                assert len(found) == 1 and found[0][0] == kind, found
                return found[0][1]
        pytest.fail("沒有收到")

    def ready(self, split=False):
        connect = self.accept()
        self.give(b"\x20\x02\0\0", split)
        subscribe = self.expect(0x82)
        self.give(b"\x90\x03\0\x01\0", split)
        assert self.settle() == READY
        return connect, subscribe

    def give(self, data, split=False):
        for part in [bytes([b]) for b in data] if split else [data]:
            self.line.sendall(part)
            self.settle()

    def settle(self):
        for _ in range(10):
            time.sleep(0.0005)
            state = self.step(0)
        return state

    def close(self):
        for each in (self.line, self._server):
            if each is not None:
                each.close()


@pytest.fixture
def counterpart(libraries):  # noqa: F811
    made = []

    def make(**options):
        made.append(Counterpart(libraries["ESP32"], **options))
        return made[-1]

    yield make
    for each in made:
        each.close()


def text(value):
    return len(value).to_bytes(2, "big") + value.encode()


def message(topic, payload, flags=0):
    body = text(topic) + payload
    size, length = len(body), b""
    while True:
        length += bytes([size & 127 | (128 if size > 127 else 0)])
        size >>= 7
        if not size:
            return bytes([0x30 | flags]) + length + body


HELLO = encode(Frame(MessageType.HELLO, 0, 5))


def test_bytes_follow_the_standard(counterpart):
    """和依 MQTT 3.1.1 手寫的內容比對；收到的內容可以在任何位置分段。"""
    plain = counterpart()
    connect, subscribe = plain.ready(split=True)
    assert connect[:12] == b"\0\x04MQTT\x04\x02\0\x0f\0\x17"
    assert connect[12:23] == b"labcontrol-" and len(connect) == 35
    assert subscribe == b"\0\x01" + text(f"{TOPIC}/request/+") + b"\0"
    plain.give(message(f"{TOPIC}/request/abc", HELLO), split=True)
    reply = plain.expect(0x30)
    head = text(f"{TOPIC}/reply/abc")
    assert reply.startswith(head)
    (welcome,) = Decoder().feed(reply[len(head) :])
    assert (welcome.type, welcome.sequence) == (0x81, 5)

    full = counterpart(user="u" * 64, password="密" * 21)
    connect = full.accept()
    assert connect[6:8] == b"\x04\xc2"
    assert connect[35:] == text("u" * 64) + b"\0\x3f" + ("密" * 21).encode()


def test_client_names_differ(counterpart):
    one = counterpart()
    names = []
    for _ in range(3):
        names.append(one.accept()[12:35])
        one.line.close()
        one.settle()
        one.step(5000)
    assert len(set(names)) == 3


def test_ignored_messages_do_not_break_the_stream(counterpart):
    one = counterpart()
    one.ready()
    asked = f"{TOPIC}/request/abc"
    ignored = [
        message(asked, HELLO, flags=1),  # 保留的訊息
        message(asked, b"\0\x07" + HELLO, flags=2),  # 沒有要求的 QoS 1
        message(asked, HELLO[:9]),  # 片段不和下一個訊息接在一起
        message(asked, HELLO[9:]),
        message(asked, bytes(70_000)),  # 太大
        message(asked, b""),
        message("", HELLO),
        message(f"{TOPIC}/reply/abc", HELLO),
        message("lab/board2/request/abc", HELLO),
        b"\x30\x00",
        b"\x30\x01\x00",
        b"\x30\x02\xff\xff",
        b"\xd0\x00",
        b"\x20\x02\0\x05",  # 已經連線
    ]
    for data in ignored:
        threading.Thread(target=one.line.sendall, args=(data,), daemon=True).start()
        for _ in range(300 if len(data) > 1000 else 5):
            one.settle() if len(data) < 1000 else one.step(0)
            time.sleep(0.0002)
    assert one.step(0) == READY and one.packets() == []
    one.give(message(asked, HELLO))
    assert one.expect(0x30)


def test_silence_is_asked_about_and_then_ends(counterpart):
    one = counterpart()
    one.ready()
    for _ in range(3):
        one.step(4999)
        assert one.packets() == []
        one.step(1)
        assert one.packets() == [(0xC0, b"")]
        one.give(b"\xd0\x00")
    one.step(5000)
    assert one.step(4999) == READY
    assert one.step(1) == IDLE
    assert one.step(4999) == IDLE
    one.step(1)
    one._server.settimeout(5)
    one._server.accept()[0].close()


def test_keepalive_is_sent_while_only_receiving(counterpart):
    """一直收到資料但不需要回應時，也須在期限內送出，否則代理伺服器會中斷連線。"""
    one = counterpart()
    one.ready()
    asked = 0
    for _ in range(60):
        one.give(message("other", b"x"))
        one.step(1000)
        asked += one.packets().count((0xC0, b""))
    assert asked == 12


@pytest.mark.parametrize("stage", ["connack", "suback"])
def test_unfinished_connection_is_abandoned(counterpart, stage):
    one = counterpart()
    one.accept()
    if stage == "suback":
        one.give(b"\x20\x02\0\0")
        one.expect(0x82)
    assert one.step(9000) in (GREETING, SUBSCRIBING)
    assert one.step(1000) == IDLE


def test_refusal_ends_the_connection(counterpart):
    """不等代理伺服器關閉，並保留原因。"""
    for stage, answer in (("connack", b"\x20\x02\0\x05"), ("suback", b"\x90\x03\0\x01\x80")):
        one = counterpart()
        one.accept()
        if stage == "suback":
            one.give(b"\x20\x02\0\0")
            one.expect(0x82)
        one.give(answer)
        assert one.step(0) == IDLE
        refused = one.firmware._library.lc_mqtt_refused(one.firmware._self)
        assert refused == (5 if stage == "connack" else 128)


def test_time_wraps_around(counterpart):
    one = counterpart()
    one.now = 2**32 - 3000
    one.ready()
    for _ in range(4):
        one.now %= 2**32
        one.step(2500)
        one.give(b"\xd0\x00")
    assert one.step(0) == READY


def test_reader_that_stops_is_dropped_without_waiting(counterpart):
    """回應放不下時關閉連線；主迴圈不可等待，否則看門狗不會動作。"""
    one = counterpart()
    one.ready()
    flood = message(f"{TOPIC}/request/abc", HELLO) * 50
    one.line.setblocking(False)
    slowest = 0.0
    for _ in range(400_000):
        try:
            one.line.send(flood)
        except BlockingIOError:
            pass
        except ConnectionError:
            break
        began = time.thread_time()
        state = one.step(0)
        slowest = max(slowest, time.thread_time() - began)
        if state == IDLE:
            break
    assert state == IDLE and slowest < 0.1


@pytest.mark.parametrize("seed", range(4))
def test_random_bytes_never_reach_the_outputs(counterpart, seed):
    """不是 MQTT 的內容：不當掉、不存取範圍外的記憶體，最多只是重新連線。"""
    rng, one = random.Random(seed), counterpart()
    valid = [message(f"{TOPIC}/request/abc", HELLO), b"\x20\x02\0\0", b"\x90\x03\0\x01\0"]
    for _ in range(60):
        one.step(5000)
        one.line, _ = one._server.accept()
        for _ in range(20):
            data = bytearray(rng.choice(valid) if rng.random() < 0.7 else rng.randbytes(60))
            if rng.random() < 0.5:
                data[rng.randrange(len(data))] = rng.randrange(256)
            try:
                one.line.sendall(data)
            except OSError:
                break
            time.sleep(0.0002)
            if one.step(0) == IDLE:
                break
        one.line.close()
        for _ in range(100):
            if one.step(0) == IDLE:
                break
            time.sleep(0.0005)
        assert one.step(0) == IDLE
    assert one.firmware.outputs == {} and one.firmware.violations == 0


# --- 設定 ---


# --- 定期送出的讀值 ---


def sensor_messages(broker, seconds, action=lambda: None):
    """這段期間送到 ``主題/sensor`` 的訊息。"""
    snoop = Snoop(broker.port, topic=f"{TOPIC}/sensor")
    action()
    time.sleep(seconds)
    snoop.close()
    return [json.loads(data) for _, data in snoop.seen]


@pytest.fixture
def quiet_broker():
    """各自的代理伺服器，因此沒有其他測試保留的訊息。"""
    made = RunningBroker()
    yield made
    made.stop()


def test_nothing_is_sent_without_being_asked(plug, quiet_broker):
    plug(quiet_broker.port, pace=10).ready()
    assert sensor_messages(quiet_broker, 0.5) == []


def test_sensor_messages_match_the_driver(plug, each_broker):
    """韌體送出的內容由「MQTT（只能讀取）」讀取，和送入腳位的電壓相同。"""
    board = plug(each_broker.port, pace=50, sensor=(34, 1000))  # 每 20 ms
    spec = ChannelSpec("V", ChannelKind.ANALOG, Direction.INPUT, 0.0, 3.3, "V")
    channel = ListedChannel(spec, {"topic": f"{TOPIC}/sensor", "field": "volts"})
    found = DeviceConfig(
        "感測器", "labcontrol.mqtt", f"{HOST}:{each_broker.port}", 1.0, {"max_age": 1.0}, (channel,)
    )
    rng = random.Random(5)
    values = [0.0, 0.0004, 0.0006, 0.999, 0.9996, 1.0, 3.3]
    values += [rng.uniform(0, 3.3) for _ in range(20)]
    with create_device(found, MqttDriver(), environ={}) as device:
        board.firmware.inputs["AI34"] = values[0]
        device.connect("V")
        for value in values:
            board.firmware.inputs["AI34"] = value
            until(lambda value=value: abs(device.read().values["V"] - value) <= 0.000501)
    first, *rest = sensor_messages(each_broker, 0.3)  # 第一個是保留的訊息
    assert len(rest) >= 5 and first["board"] == "ESP32" and first["firmware"] == VERSION
    for before, after in itertools.pairwise(rest):
        assert after["count"] == before["count"] + 1
        assert 0.015 <= after["uptime"] - before["uptime"] <= 0.2


def test_sensor_does_not_disturb_the_computer(plug, quiet_broker):
    """同一塊控制板一邊送出讀值，一邊由電腦控制；看門狗的時間不因此延長。"""
    board = plug(quiet_broker.port, pace=50, sensor=(34, 1000)).ready()
    device = identify(quiet_broker.port)
    with device:
        start(device, "AI34", limit=0.5)
        board.firmware.inputs["AI34"] = 1.25
        for number in range(30):
            wanted = {"DO13": bool(number % 2), "AO25": 1 + number / 64}
            device.write(wanted)
            assert board.outputs == wanted
            assert device.read("AI34").values["AI34"] == 1.25
        began = time.monotonic()
        device.write({"DO13": True, "AO25": 2.0})
        until(lambda: board.outputs == SAFE)
        assert 0.45 <= time.monotonic() - began <= 0.8
        assert len(sensor_messages(quiet_broker, 0.2)) >= 3


@pytest.mark.parametrize(
    "other, free",
    [("DI34", False), ("CNT2", False), ("AI34", True), ("AI35", True), ("DI35", True)],
)
def test_sensor_never_takes_a_pin_in_use(plug, quiet_broker, other, free):
    """CNT2 使用 34 與 35。腳位有其他用途時不送出，改回之後繼續。"""
    plug(quiet_broker.port, pace=50, sensor=(34, 1000)).ready()
    device = identify(quiet_broker.port)
    if other not in {channel.name for channel in device.channels}:
        pytest.fail(f"沒有通道 {other}")
    with device:
        device.connect(other)
        time.sleep(0.1)
        found = sensor_messages(quiet_broker, 0.3)
        assert (len(found) > 3) is free and len(found) >= 1  # 至少有保留的訊息
    with identify(quiet_broker.port) as device:
        device.connect("AI32")
        assert len(sensor_messages(quiet_broker, 0.3)) > 3


def test_only_listed_analog_inputs_can_be_sent(libraries):  # noqa: F811
    firmware = HostFirmware(libraries["ESP32"], time.monotonic)
    value = ctypes.c_float()
    for index, channel in enumerate(firmware.channels):
        found = firmware._library.lc_sample(firmware._self, index, ctypes.byref(value))
        assert bool(found & 1) is channel.name.startswith("AI"), channel.name
    assert not firmware._library.lc_sample(firmware._self, 200, ctypes.byref(value)) & 1
    assert firmware.violations == 0


def test_only_one_unconfirmed_sensor_message(counterpart):
    """代理伺服器沒有確認時不累積，因此網路恢復後不會接連收到舊的讀值。"""
    board = counterpart()
    board.firmware._library.lc_mqtt_report(board.firmware._self, 34, 1000)
    board.ready()
    head = text(f"{TOPIC}/sensor") + b"\0\x01"  # 編號 1

    def sent(seconds):
        for _ in range(seconds):
            board.step(1000)
        bodies = [body for kind, body in board.packets() if kind == 0x33]  # QoS 1，要求保留
        assert all(body.startswith(head) for body in bodies)
        return [json.loads(body[len(head) :])["count"] for body in bodies]

    assert sent(4) == [1]
    board.give(b"\x40\x02\0\x01")
    assert sent(4) == [2]
    board.line.close()  # 中斷時忘記還沒有確認的訊息
    assert board.settle() == IDLE
    board.now += 5000
    board.ready()
    assert sent(4) == [3]


def test_topic_rules_are_the_same(libraries):  # noqa: F811
    firmware = HostFirmware(libraries["ESP32"], time.monotonic)
    rng = random.Random(1)
    topics = ["", "/", "a", "/a", "a/", "a//b", "a/b", "a b", "a+", "#", "$x", "主題", "a" * 64]
    topics += ["a" * 65, "a" * 63 + "/", "a" * 70, *(f"a{chr(n)}b" for n in range(1, 128))]
    topics += ["".join(rng.choices("aZ9_.-/ +", (9, 9, 9, 3, 3, 3, 6, 1, 1), k=rng.randrange(70)))
               for _ in range(500)]  # fmt: skip
    accepted = 0
    for topic in topics:
        issues = find_problems(config(1, topic=topic), MqttBoardDriver())
        assert begin(firmware, HOST, 1, "", "", topic) == (not issues), repr(topic)
        accepted += not issues
    assert 50 < accepted < len(topics) - 50


def test_firmware_refuses_unusable_settings(libraries):  # noqa: F811
    firmware = HostFirmware(libraries["ESP32"], time.monotonic)
    good = {"host": HOST, "port": 1, "user": "u", "password": "p", "topic": TOPIC}
    assert begin(firmware, **good)
    for change in (
        {"host": "broker.local"}, {"host": ""}, {"host": "1.2.3"}, {"host": "fd00::1"},
        {"port": 0}, {"user": ""}, {"user": "u" * 65}, {"password": "p" * 65},
    ):  # fmt: skip
        assert not begin(firmware, **good | change), change
        assert poll(firmware, 1) == IDLE


def test_settings_are_checked_and_saved_without_secrets():
    made = config(1883, username="me", tls=True)
    assert parse_config(dump_config(made)) == made
    (issue,) = find_problems(
        DeviceConfig("甲", "labcontrol.mqtt_board", HOST), MqttBoardDriver()
    )
    assert "控制板的主題" in issue.reason
    with pytest.raises(DeviceConfigError, match="不合規定"):
        identify(1, topic="lab/#")
    with pytest.raises(SecretError, match="LABCONTROL_MQTT_BOARD_KEY"):
        create_device(config(1), MqttBoardDriver(), environ={})
