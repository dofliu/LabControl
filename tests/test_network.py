"""TCP 與 UDP 驅動：經由本機的 socket 和模擬的韌體通訊。沒有使用任何實際的控制板或無線網路。"""

import errno
import math
import random
import socket
import threading
import time
import traceback
from datetime import date

import numpy as np
import pytest
from network_board import TEXT, NetworkBoard, storm

from labcontrol.io import network
from labcontrol.io.authentication import KeyFormatError
from labcontrol.io.board import WATCHDOG_MARGIN
from labcontrol.io.calibration import Calibration, Method
from labcontrol.io.client import IdentityError, ProtocolVersionError
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceTimeoutError,
    Direction,
    Fallback,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    create_device,
    find_problems,
    load_config,
    save_config,
)
from labcontrol.io.drivers import SecretError, load_drivers
from labcontrol.io.network import (
    DEFAULT_PORT,
    SocketTransport,
    TcpDriver,
    TcpTransport,
    UdpDriver,
    UdpTransport,
    parse_address,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.simulated import GENERIC_CHANNELS

FREE = math.inf
WRONG = "test-only-key-012345678X"
DRIVERS = {"tcp": TcpDriver, "udp": UdpDriver}


@pytest.fixture(params=["tcp", "udp"])
def kind(request):
    return request.param


@pytest.fixture
def plug():
    boards = []

    def add(kind, **options):
        boards.append(NetworkBoard(kind, **options))
        return boards[-1]

    yield add
    for board in boards:
        board.unplug()


@pytest.fixture(autouse=True)
def every_socket_is_closed(monkeypatch):
    """保留所有開啟過的 socket，使它們不會由垃圾回收代為關閉，最後確認都已關閉。"""
    opened = []
    original = SocketTransport.__init__

    def kept(self, *args):
        try:
            original(self, *args)
        finally:
            opened.append(self._socket)

    monkeypatch.setattr(SocketTransport, "__init__", kept)
    for name in ("LABCONTROL_TCP_KEY", "LABCONTROL_UDP_KEY"):
        monkeypatch.delenv(name, raising=False)
    yield
    assert all(each.fileno() == -1 for each in opened)


def identify(board, timeout=0.5, key=TEXT):
    return DRIVERS[board.kind]().identify(board.address, timeout=timeout, secrets={"key": key})


def until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.002)


# --- 位址 ---


@pytest.mark.parametrize(
    "text, expected",
    [
        ("192.168.1.50", ("192.168.1.50", DEFAULT_PORT)),
        (" 192.168.1.50:1 ", ("192.168.1.50", 1)),
        ("esp32.local:65535", ("esp32.local", 65535)),
        ("my_board-2", ("my_board-2", DEFAULT_PORT)),
        ("lab.example.", ("lab.example.", DEFAULT_PORT)),
        ("fd00::1", ("fd00::1", DEFAULT_PORT)),
        ("[fd00::1]", ("fd00::1", DEFAULT_PORT)),
        ("[fe80::1%eth0]:99", ("fe80::1%eth0", 99)),
    ],
)
def test_addresses(text, expected):
    assert parse_address(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "", ":80", "a:", "a:0", "a:65536", "a:-1", "a:+5", "a:1_0", "a:８０", "a b", "控制板",
        "http://10.0.0.5", "10.0.0.5/x", "me@host", "192.168.5", "256.1.1.1", "1234", "a..b",
        "a" * 64, "a.b:1:2", "[10.0.0.5]:1", "[fd00::1", "[fd00::1]x", "[]:5",
        "224.0.0.1", "0.0.0.0", "255.255.255.255", "ff02::1", "::",
    ],
)  # fmt: skip
def test_wrong_addresses_are_explained_without_connecting(text, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: pytest.fail("不可查詢"))
    with pytest.raises(DeviceError) as caught:
        TcpDriver().identify(text or " ", secrets={"key": TEXT})
    assert str(caught.value).startswith("位址「") and caught.value.fix


def test_saved_config_points_out_a_wrong_address():
    config = DeviceConfig("板", "labcontrol.udp", "192.168.5", 0.5)
    (issue,) = find_problems(config, UdpDriver())
    assert issue.item == "位址" and "192.168.5" in issue.reason
    config = DeviceConfig("板", "labcontrol.udp", "192.168.1.5", 0.5)
    assert find_problems(config, UdpDriver()) == ()


# --- 正常使用 ---


def test_identify_reads_the_channels_without_driving_outputs(plug, kind, monkeypatch):
    board = plug(kind)
    driver = load_drivers().get(f"labcontrol.{kind}")
    monkeypatch.setenv(f"LABCONTROL_{kind.upper()}_KEY", TEXT)
    device = driver.identify(board.address, timeout=0.7)
    assert device.channels == GENERIC_CHANNELS and device.timeout == 0.7
    assert device.name == f"模擬控制板（{board.address}）"
    assert device.state is DeviceState.CLOSED
    assert device.verification_label() == "尚未實機驗證" and not device.simulated
    assert board.firmware.outputs == {}
    assert TEXT.encode() not in b"".join(board.received)


def test_random_values_travel_both_ways(plug, kind):
    counter = ChannelSpec("CNT0", ChannelKind.COUNTER, Direction.INPUT, -(2**31), 2**31 - 1)
    board = plug(kind, channels=[*GENERIC_CHANNELS, counter])
    board.firmware.inputs = {
        "AI0": lambda t: board.firmware.outputs["AO0"],
        "DI2": lambda t: board.firmware.outputs["DO1"],
        "CNT0": 2**24 + 1,
    }
    limits = {
        "DO1": OutputLimit(False),
        "AO0": OutputLimit(1.0, rate=FREE),
        "PWM1": OutputLimit(0.0, rate=FREE),
    }
    source = random.Random(1)
    last = -1.0
    with SafeOutputs(identify(board), limits, command_timeout=2.0) as outputs:
        outputs.connect("DI2", "AI0", "CNT0")
        assert board.firmware.outputs == {"DO1": False, "AO0": 1.0, "PWM1": 0.0}
        outputs.enable()
        for _ in range(200):
            volts, duty, on = source.uniform(0, 5), source.random(), source.random() < 0.5
            outputs.write({"PWM1": duty, "AO0": volts, "DO1": on})
            expected = {"DO1": on, "AO0": float(np.float32(volts)), "PWM1": float(np.float32(duty))}
            assert board.firmware.outputs == expected
            reading = outputs.read()
            assert reading.values["DI2"] is on and reading.values["CNT0"] == 2**24 + 1
            assert reading.values["AI0"] == pytest.approx(volts, abs=1e-6)
            assert reading.time > last
            last = reading.time
    assert board.firmware.outputs == {"DO1": False, "AO0": 1.0, "PWM1": 0.0}


def test_saved_config_with_calibration(plug, kind, tmp_path):
    board = plug(kind)
    board.firmware.inputs = {"AI0": 2.5}
    pressure = Calibration(
        Method.TWO_POINT, (0.0, 5.0), (0.0, 1e6), "V", "Pa", date(2027, 1, 2), "示範"
    )
    config = DeviceConfig(
        "板", f"labcontrol.{kind}", board.address, 0.5, calibrations={"AI0": pressure}
    )
    path = tmp_path / "a.lcdevice"
    save_config(config, path)
    loaded = load_config(path)
    with pytest.raises(SecretError, match="金鑰"):
        create_device(loaded, load_drivers().get(loaded.driver))
    device = create_device(loaded, load_drivers().get(loaded.driver), {"key": TEXT})
    with device.connect("AI0"):
        assert device.read().values["AI0"] == pytest.approx(5e5, rel=1e-3)
    assert TEXT not in path.read_text(encoding="utf-8")


def test_host_name_with_two_addresses(plug, kind):
    """``localhost`` 可能先得到 IPv6；控制板只使用 IPv4 時仍須連上。"""
    board = plug(kind)
    with pytest.MonkeyPatch.context() as patch:
        family = socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM
        found = [
            (socket.AF_INET, family, 0, "", ("127.0.0.1", unused(kind))),
            (socket.AF_INET, family, 0, "", ("127.0.0.1", board.port)),
        ]
        patch.setattr(socket, "getaddrinfo", lambda *_, **__: found)
        device = DRIVERS[kind]().identify("board.test", secrets={"key": TEXT})
    assert device.channels == GENERIC_CHANNELS


@pytest.mark.parametrize("silent_first", [True, False])
def test_silence_is_more_useful_than_a_refusal(plug, kind, silent_first, monkeypatch):
    """一個位址沒有回應、另一個拒絕連線時，不論順序都說明前者。"""
    monkeypatch.setattr(network, "CONNECT_TIMEOUT", 0.4)
    board = plug(kind)
    board.mute = True
    ports = sorted((board.port, unused(kind)), key=lambda n: (n == board.port) != silent_first)
    found = [(socket.AF_INET, 0, 0, "", ("127.0.0.1", port)) for port in ports]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: found)
    with pytest.raises(DeviceTimeoutError, match="沒有回應"):
        DRIVERS[kind]().identify("board.test", secrets={"key": TEXT})


def test_ipv6(plug, kind):
    try:
        board = plug(kind, family=socket.AF_INET6)
    except OSError:
        pytest.skip("這台電腦沒有 IPv6")
    with identify(board).connect("AI0") as device:
        assert device.read().values == {"AI0": 0.0}


def test_model_runs_over_the_network(plug, kind):
    """介面使用的連線：由模型的通道、即時執行到緊急停止，都經過網路。"""
    from test_connection import CHOICES, loop

    from labcontrol.apps.hardware import Connection, needs
    from labcontrol.engine.execution import Execution
    from labcontrol.engine.simulation import Simulation

    board = plug(kind)
    board.firmware.inputs["AI1"] = 4.0
    plan = loop(period=0.05)
    connection = Connection(identify(board), needs(plan), CHOICES)
    connection.connect()
    assert connection.wait(10) and connection.status.error is None
    realtime = connection.realtime(plan)
    with Execution(Simulation(plan, 0.05, "rk4"), realtime=realtime) as execution:
        execution.start()
        connection.enable()
        until(lambda: board.firmware.outputs.get("PWM1") == pytest.approx(0.4))
        connection.emergency_stop()
        until(lambda: board.firmware.outputs["PWM1"] == 0.0)
        until(lambda: not connection.status.uncertain)
        assert connection.status.output is OutputState.STOPPED
    connection.close()
    assert connection.wait(10) and connection.status.error is None


# --- 金鑰 ---


def test_wrong_key_cannot_connect_or_disturb(plug, kind):
    board = plug(kind)
    with identify(board).connect("AO0", fallback=Fallback({"AO0": 0.0}, 5.0)) as device:
        device.write({"AO0": 2.0})
        with pytest.raises(IdentityError, match="不接受這個金鑰") as caught:
            identify(board, key=WRONG)
        shown = "".join(traceback.format_exception(caught.value))
        assert WRONG not in shown and TEXT not in shown
        assert board.firmware.outputs == {"AO0": 2.0}
        device.write({"AO0": 3.0})
        assert board.firmware.outputs == {"AO0": 3.0}


def test_key_is_required_before_connecting(plug, kind):
    board = plug(kind)
    with pytest.raises(SecretError, match="需要金鑰"):
        DRIVERS[kind]().identify(board.address)
    with pytest.raises(KeyFormatError):
        identify(board, key="short")
    assert board.received == []


def test_board_without_a_key_is_refused(plug, kind):
    """任何人都能控制它，因此不可使用。"""
    with pytest.raises(IdentityError, match="沒有使用身分驗證"):
        identify(plug(kind, key=None))


# --- 遺失、重複、亂序、合併與分段 ---


def test_bad_network_never_gives_a_wrong_output():
    """UDP：確認過的寫入一定已經生效；較舊的命令不會在之後改變輸出。"""
    weather = storm(7, loss=0.1, repeat=0.3, delay=0.02)
    board = NetworkBoard("udp", weather=weather)
    board.firmware.inputs = {"AI0": lambda t: board.firmware.outputs.get("AO0", 0.0)}
    confirmed = lost = 0
    try:
        device = identify(board, timeout=0.06)
        with device.connect("AI0", "AO0", fallback=Fallback({"AO0": 0.0}, 10.0)):
            board.history.clear()
            for step in range(1, 201):
                value = step / 100  # 持續增加，因此輸出變小就是套用了舊的命令
                try:
                    device.write({"AO0": value})
                except DeviceTimeoutError:
                    lost += 1
                    continue
                confirmed += 1
                assert board.firmware.outputs["AO0"] == float(np.float32(value))
                try:
                    assert device.read().values["AI0"] == pytest.approx(value, abs=1e-6)
                except DeviceTimeoutError:
                    lost += 1
            assert device.state is DeviceState.OPEN
    finally:
        board.unplug()
    seen = [outputs["AO0"] for outputs in board.history if "AO0" in outputs]
    assert seen == sorted(seen)
    assert confirmed > 100 and lost > 15  # 確實有遺失


def test_connecting_survives_lost_packets():
    """連線期間的要求不改變輸出，因此重送。"""
    for seed in range(4):
        board = NetworkBoard("udp", weather=storm(seed, loss=0.1, repeat=0.2, delay=0.005))
        try:
            device = identify(board)
            with device.connect("AI0", "AO0", fallback=Fallback({"AO0": 1.0}, 10.0)):
                assert board.firmware.outputs == {}
        finally:
            board.unplug()


def test_board_restarting_while_connecting(plug, kind, monkeypatch):
    """回應 HELLO 之後重新開機：代碼失效，重新建立連線。"""
    board = plug(kind)
    answer, restarts = board.firmware.receive, iter([True])

    def receive(data):
        reply = answer(data)
        if next(restarts, False):
            board.firmware.reset()
        return reply

    monkeypatch.setattr(board.firmware, "receive", receive)
    assert identify(board).channels == GENERIC_CHANNELS


def test_full_timeout_applies_after_connecting(plug, kind):
    """連線期間較短的等待時間，不可留到之後的讀寫。"""
    board = plug(kind)
    with identify(board, timeout=1.5).connect("AI0") as device:
        board.weather = lambda data: [(0.3, data)]  # 來回 0.6 秒
        assert device.read().values == {"AI0": 0.0}


@pytest.mark.parametrize("lose", range(12))
def test_each_lost_reply_while_connecting_is_recovered(plug, lose):
    board = plug("udp", channels=GENERIC_CHANNELS[:2])
    device = identify(board)
    count = iter(range(1000))
    board.weather = lambda data: [] if next(count) == lose else [(0.0, data)]
    with device.connect("AI0") as opened:
        assert opened.read("AI0").values == {"AI0": 0.0}


def test_stream_may_be_split_and_merged(plug):
    """TCP：逐一送達的位元組、合併的回應與中間的雜訊，都不影響結果。"""
    source = random.Random(3)

    def weather(data):
        parts, wait = [], 0.0
        while data:
            size = source.choice([1, 2, 7, 40, 500])
            wait += 0.0002
            parts.append((wait, data[:size]))
            data = data[size:]
        return parts

    board = plug("tcp", weather=weather)
    with identify(board).connect("AO0", fallback=Fallback({"AO0": 0.0}, 10.0)) as device:
        for step in range(150):
            device.write({"AO0": step / 50})
            assert board.firmware.outputs["AO0"] == float(np.float32(step / 50))
            if step % 10 == 0:  # 沒有結尾的片段
                board._plan(b"\x07\x01garbage", next(iter(board._peers)), incoming=False)


def test_late_replies_are_not_mistaken_for_new_ones(plug, kind):
    board = plug(kind)
    clock = iter(range(1, 1000))
    board.firmware.inputs = {"AI0": lambda t: next(clock) / 1000}
    with identify(board, timeout=0.1).connect("AI0") as device:
        board.weather = lambda data: [(0.08, data)]  # 來回 0.16 秒
        with pytest.raises(DeviceTimeoutError):
            device.read()
        board.weather = lambda data: [(0.0, data)]
        assert device.read().values == {"AI0": 0.002}


def test_other_senders_are_ignored(plug):
    """UDP：不是控制板送來的資料包不會進入解碼，即使內容不完整。"""
    board = plug("udp")
    with identify(board).connect("AI0") as device:
        own = device._link.transport._socket.getsockname()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
            for _ in range(50):
                other.sendto(b"\x05junk", own)
            assert device.read().values == {"AI0": 0.0}
        assert device._link.client.discarded == 0


# --- 安全 ---


def test_outputs_are_refused_without_safe_values(plug, kind):
    board = plug(kind)
    with pytest.raises(ChannelError, match="沒有安全值"):
        identify(board).connect("AI0", "DO0")
    assert board.firmware.outputs == {}


def test_watchdog_acts_after_the_computer_stops(plug, kind):
    board = plug(kind)
    device = identify(board)
    device.connect("AO0", fallback=Fallback({"AO0": 0.5}, 0.1))
    start = time.monotonic()
    device.write({"AO0": 4.0})
    device._link.transport.close()  # 程式當掉：沒有送出安全值
    until(lambda: board.firmware.tripped)
    assert board.firmware.outputs == {"AO0": 0.5}
    # 只有下限是規格；上限放寬，因為測試電腦可能忙碌。
    assert 0.1 + WATCHDOG_MARGIN <= time.monotonic() - start < 2.0


def test_replaced_board_is_refused_before_any_setting(plug, kind):
    board = plug(kind)
    outputs = SafeOutputs(identify(board), {"AO0": OutputLimit(0.0, rate=FREE)})
    board.firmware.channels = GENERIC_CHANNELS[::-1]
    with pytest.raises(DeviceError, match="和先前讀取時不同"):
        outputs.connect()
    assert board.firmware.outputs == {}
    board.firmware.channels = GENERIC_CHANNELS
    outputs.connect()
    outputs.close()


def test_commands_held_by_the_network_cannot_undo_the_safe_value(plug):
    """TCP 中斷後才一次送達的命令：看門狗已經動作，最後仍是安全值。"""
    board = plug("tcp")
    device = identify(board, timeout=0.1)
    limits = {"AO0": OutputLimit(0.5, rate=FREE)}
    outputs = SafeOutputs(device, limits, command_timeout=0.3).connect()
    outputs.enable()
    board.history.clear()
    board.weather = lambda data: [(1.0, data)]
    with pytest.raises(DeviceError):
        outputs.write({"AO0": 4.0})
    board.weather = lambda data: [(0.0, data)]
    time.sleep(1.1)
    until(lambda: outputs.safe_confirmed)
    assert board.firmware.outputs == {"AO0": 0.5}
    assert outputs.state is OutputState.DISABLED
    outputs.close()


# --- 故障 ---


def unused(kind):
    """目前沒有程式使用的連接埠號碼。"""
    stream = socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM
    with socket.socket(socket.AF_INET, stream) as found:
        found.bind(("127.0.0.1", 0))
        return found.getsockname()[1]


def failure(action, kind, *, within):
    """``action`` 的錯誤；必須說明修正方式，且不超過時限。"""
    start = time.monotonic()
    with pytest.raises(kind) as caught:
        action()
    assert time.monotonic() - start < within
    assert caught.value.fix
    return str(caught.value)


def test_refused(kind):
    address = f"127.0.0.1:{unused(kind)}"
    text = failure(
        lambda: DRIVERS[kind]().identify(address, secrets={"key": TEXT}), DeviceError, within=2
    )
    assert "拒絕連線" in text and address in text


def test_unknown_host(kind, monkeypatch):
    def missing(*_, **__):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", missing)
    text = failure(
        lambda: DRIVERS[kind]().identify("nowhere.test", secrets={"key": TEXT}),
        DeviceError,
        within=1,
    )
    assert "找不到主機「nowhere.test」" in text and "IP 位址" in text


def test_slow_name_lookup_is_limited(kind, monkeypatch):
    monkeypatch.setattr(network, "CONNECT_TIMEOUT", 0.3)
    release = threading.Event()
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: release.wait(20) and [])
    try:
        text = failure(
            lambda: DRIVERS[kind]().identify("slow.test", secrets={"key": TEXT}),
            DeviceTimeoutError,
            within=1.5,
        )
    finally:
        release.set()
    assert "查詢主機「slow.test」" in text


def test_silent_board_is_explained(plug, kind, monkeypatch):
    monkeypatch.setattr(network, "CONNECT_TIMEOUT", 0.4)
    board = plug(kind)
    board.mute = True
    text = failure(lambda: identify(board), DeviceTimeoutError, within=2)
    assert "0.4 秒內沒有回應" in text and "防火牆" in text
    board.mute = False
    identify(board)


@pytest.mark.parametrize("answers", [1, 2, 3, 6])
def test_silence_halfway_is_limited(plug, kind, answers, monkeypatch):
    """回應了 HELLO、CHALLENGE、PROVE 或幾個通道之後就沒有回應。"""
    monkeypatch.setattr(network, "CONNECT_TIMEOUT", 0.4)
    board = plug(kind)
    answer, left = board.firmware.receive, iter(range(answers))
    monkeypatch.setattr(
        board.firmware,
        "receive",
        lambda data: b"" if next(left, None) is None else answer(data),
    )
    failure(lambda: identify(board, timeout=0.1), DeviceTimeoutError, within=2)


def test_silence_while_selecting_channels(plug, kind, monkeypatch):
    monkeypatch.setattr(network, "CONNECT_TIMEOUT", 0.4)
    board = plug(kind)
    device = identify(board, timeout=0.1)
    monkeypatch.setattr(board.firmware, "_setup", lambda payload: time.sleep(0.5) or b"")
    text = failure(lambda: device.connect("AI0"), DeviceTimeoutError, within=4)
    assert "0.4 秒內沒有回應" in text
    assert device.state is DeviceState.CLOSED


def test_timeout_keeps_the_connection(plug, kind):
    board = plug(kind)
    with identify(board, timeout=0.1).connect("AI0") as device:
        board.mute = True
        start = time.monotonic()
        with pytest.raises(DeviceTimeoutError, match="0.1 秒"):
            device.read()
        assert 0.1 <= time.monotonic() - start < 1.0
        assert device.state is DeviceState.OPEN
        board.mute = False
        assert device.read().values == {"AI0": 0.0}


def test_program_on_the_board_ends(plug, kind):
    board = plug(kind)
    outputs = SafeOutputs(identify(board), {"AO0": OutputLimit(0.0, rate=FREE)}).connect("AI0")
    outputs.enable()
    board.unplug()
    with pytest.raises(DeviceLostError, match="連線中斷"):
        outputs.read()
    assert outputs.device_state is DeviceState.LOST
    assert outputs.state is OutputState.DISABLED and not outputs.safe_confirmed
    with pytest.raises(UnsafeStateError):
        outputs.close()
    with pytest.raises(DeviceError, match="拒絕連線"):
        outputs.connect()


def test_restarted_board_loses_the_connection(plug, kind):
    board = plug(kind)
    with identify(board).connect("AI0") as device:
        board.firmware.reset()
        with pytest.raises(DeviceLostError, match="重新啟動"):
            device.read()


def test_second_computer_takes_over(plug, kind):
    board = plug(kind)
    first, second = identify(board), identify(board)
    first.connect("AI0")
    with second.connect("AI0"):
        with pytest.raises(DeviceLostError, match="由其他程式連線"):
            first.read()
        assert second.read().values == {"AI0": 0.0}
    first.close()


def test_other_programs_are_explained():
    """位址是網頁伺服器之類的程式：連線後就中斷，或只傳回看不懂的內容。"""
    for reply in (b"", b"HTTP/1.1 400 Bad Request\r\n\r\n"):
        with socket.create_server(("127.0.0.1", 0)) as server:

            def serve(server=server, reply=reply):
                peer, _ = server.accept()
                with peer:
                    peer.recv(100)
                    peer.sendall(reply)

            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            address = f"127.0.0.1:{server.getsockname()[1]}"
            text = failure(
                lambda address=address: TcpDriver().identify(address, secrets={"key": TEXT}),
                DeviceLostError,
                within=2,
            )
            thread.join()
        assert "中斷了連線" in text


def test_other_protocol_version(plug, kind):
    with pytest.raises(ProtocolVersionError, match="第 2 版"):
        identify(plug(kind, version=2))


def test_unusable_channels_are_refused(plug, kind):
    same = ChannelSpec("A", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V")
    with pytest.raises(DeviceDataError, match="通道名稱重複"):
        identify(plug(kind, channels=[same, same]))


# --- 傳輸 ---


def pair():
    """一條 TCP 連線的兩端。"""
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        own = TcpTransport((socket.AF_INET, server.getsockname()), 0.1, 1.0)
        return own, server.accept()[0]


def test_short_requests_are_sent_at_once():
    own, peer = pair()
    with peer:
        assert own._socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        own.close()


def test_receive_waits_for_the_whole_time():
    own, peer = pair()
    with peer:
        start = time.monotonic()
        assert own.receive(0.15) == b""
        assert 0.149 <= time.monotonic() - start < 1.0
        assert own.receive(0) == b""
        peer.sendall(b"ab")
        assert own.receive(1.0) == b"ab"
        own.close()


def test_blocked_line_times_out():
    """對方不讀取時，緩衝區滿了就不能再送；不可一直等待。"""
    own, peer = pair()
    with peer:
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            for _ in range(200):
                own.send(bytes(100_000))
        assert time.monotonic() - start < 5
        own.close()


@pytest.mark.parametrize("method", ["send", "receive"])
def test_connection_given_up_by_the_system_is_lost(method):
    """作業系統的 ETIMEDOUT 也是 ``TimeoutError``，但連線已經不能使用。"""
    own, peer = pair()

    class Dead:
        def settimeout(self, seconds):
            pass

        def sendall(self, data):
            raise TimeoutError(errno.ETIMEDOUT, "Connection timed out")

        recv = sendall

    real, own._socket = own._socket, Dead()
    with peer, pytest.raises(ConnectionResetError):
        own.send(b"a") if method == "send" else own.receive(1)
    own._socket = real
    own.close()


def test_datagrams_are_not_merged():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        own = UdpTransport((socket.AF_INET, peer.getsockname()), 0.1, 1.0)
        own.send(b"abc")
        _, place = peer.recvfrom(100)
        peer.sendto(b"1", place)
        peer.sendto(b"", place)  # 空的資料包不是中斷
        peer.sendto(b"2", place)
        assert [own.receive(1.0) for _ in range(3)] == [b"1", b"", b"2"]
        own.close()
