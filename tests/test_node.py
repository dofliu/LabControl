"""遠端節點：以實際的 TCP 與 UDP 驅動經由本機連線使用節點的裝置。沒有使用任何硬體。"""

import contextlib
import math
import os
import random
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import date
from types import SimpleNamespace

import pytest

from labcontrol import cli
from labcontrol.io.authentication import Key
from labcontrol.io.calibration import CalibratedDevice, Calibration, Method
from labcontrol.io.client import Client, IdentityError
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceError,
    DeviceLostError,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
    Reading,
    WatchdogError,
)
from labcontrol.io.deviceconfig import DeviceConfig, save_config
from labcontrol.io.drivers import ListedChannel
from labcontrol.io.network import TcpDriver, UdpDriver
from labcontrol.io.node import MAX_PEERS, Node, NodeServer
from labcontrol.io.protocol import (
    Decoder,
    Frame,
    MessageType,
    RejectCode,
    encode,
    pack_items,
    pack_setup,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

TEXT = "test-only-key-0123456789"  # 只用於測試
OUTPUTS = ("AO0", "AO1", "DO0", "PWM0", "SERVO0")
DRIVERS = {"tcp": TcpDriver, "udp": UdpDriver}


def until(condition, seconds=4.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.002)


class Running:
    """在另一個執行緒執行的節點。"""

    def __init__(self, device, kind="tcp", outputs=OUTPUTS, **options):
        self.device, self.kind, self.log = device, kind, []
        self.node = Node(device, Key(TEXT), outputs=outputs, log=self.log.append)
        self.server = NodeServer(self.node, port=0, udp=kind == "udp", **options)
        self.address = self.server.address
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self.server.serve, args=(self._stop.is_set,))
        self._thread.start()

    def halt(self):
        """停止處理網路，但還不關閉裝置；和節點的主迴圈卡住相同。"""
        self._stop.set()
        self._thread.join()

    def end(self):
        self.halt()
        self.server.close()

    def identify(self, timeout=0.5, key=TEXT, address=None):
        driver = DRIVERS[self.kind]()
        return driver.identify(address or self.address, timeout=timeout, secrets={"key": key})


@pytest.fixture
def start():
    running = []

    def add(device=None, *args, **options):
        running.append(Running(device or SimulatedDevice(timeout=0.3), *args, **options))
        return running[-1]

    yield add
    for each in running:
        with contextlib.suppress(DeviceError):
            each.end()


FREE = OutputLimit(0.0, rate=math.inf)


def safe_outputs(device, limits=None, timeout=0.5):
    return SafeOutputs(
        device, limits or {"AO0": FREE, "DO0": OutputLimit(False)}, command_timeout=timeout
    )


# --- 正常使用 ---


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_reading_and_writing_match_the_device_behind_the_node(start, kind):
    local = SimulatedDevice(timeout=0.3)
    running = start(local, kind)
    remote = running.identify()
    offered = [c for c in local.channels if c.direction is Direction.INPUT or c.name in OUTPUTS]
    assert list(remote.channels) == offered
    assert "遠端節點（模擬）：模擬裝置" in remote.name
    assert "由遠端節點送出安全值" in remote.describe_watchdog(0.5)
    limits = {
        "AO0": FREE,
        "DO0": OutputLimit(True),
        "PWM0": FREE,
        "SERVO0": OutputLimit(0.0, rate=math.inf),
    }
    rng = random.Random(3)
    with safe_outputs(remote, limits) as outputs:
        outputs.connect("AI0", "AI3", "DI1")
        assert local.output("DO0") is True and local.output("AO0") == 0
        outputs.enable()
        before = -1.0
        for _ in range(100):
            sent = {
                "AO0": rng.uniform(0, 5),
                "DO0": rng.random() < 0.5,
                "PWM0": rng.random(),
                "SERVO0": rng.choice([0.0, rng.uniform(0.0005, 0.0025)]),
            }
            shown = {"AI0": rng.uniform(0, 5), "AI3": rng.uniform(0, 5), "DI1": rng.random() < 0.5}
            outputs.write(sent)
            for name, value in sent.items():
                assert local.output(name) == pytest.approx(value, rel=1e-6)
            for name, value in shown.items():
                local.set_input(name, value)
            reading = outputs.read()
            assert dict(reading.values) == pytest.approx(shown, rel=1e-6)
            assert reading.time > before
            before = reading.time
    assert (local.output("AO0"), local.output("DO0")) == (0, True)


def test_range_ends_survive_single_precision(start):
    """1/3 換成單精度後略大於原本的上限，仍須可以使用，且不會超過裝置的範圍。"""
    out = ChannelSpec("OUT", ChannelKind.ANALOG, Direction.OUTPUT, -1 / 3, 1 / 3, "V")
    back = ChannelSpec("IN", ChannelKind.ANALOG, Direction.INPUT, -1 / 3, 1 / 3, "V")
    local = SimulatedDevice(channels=[out, back])
    remote = start(local, outputs=["OUT"]).identify()
    top = {c.name: c for c in remote.channels}["OUT"].maximum
    with safe_outputs(remote, {"OUT": FREE}) as outputs:
        outputs.connect("IN")
        outputs.enable()
        for sign in (1, -1):
            outputs.write({"OUT": sign * top})
            assert local.output("OUT") == pytest.approx(sign / 3, rel=1e-6)
            assert abs(local.output("OUT")) <= 1 / 3
            local.set_input("IN", sign * 9.0)
            assert outputs.read().values["IN"] == pytest.approx(sign / 3, rel=1e-6)


@pytest.mark.parametrize("sign", [1, -1])
def test_safe_values_at_the_range_ends_are_accepted(sign):
    channel = ChannelSpec("OUT", ChannelKind.ANALOG, Direction.OUTPUT, -1 / 3, 1 / 3, "V")
    local = SimulatedDevice(channels=[channel])
    node = Node(local, Key(TEXT), outputs=["OUT"])
    sealed_client(node).setup(1.0, {0: sign / 3})
    assert local.output("OUT") == sign / 3
    node.close()


@pytest.mark.parametrize("stamp", [None, -5.0])
def test_time_is_provided_when_the_device_has_none(stamp):
    """協定的時間不能是負數，因此改用節點的時間。"""

    class Stamped(Unguarded):
        def _read(self, channels):
            return Reading({c.name: 1.0 for c in channels}, stamp)

    now = [100.0]
    channel = ChannelSpec("AI0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V")
    node = Node(Stamped("甲", [channel]), Key(TEXT), clock=lambda: now[0])
    client = sealed_client(node)
    client.setup(1.0, {0: 0.0})
    now[0] = 102.5
    assert client.read([0]) == (2.5, (1.0,))
    node.close()


def test_counters_keep_every_digit(start):
    counter = ChannelSpec("CNT", ChannelKind.COUNTER, Direction.INPUT, -(2**31), 2**31 - 1)
    local = SimulatedDevice(channels=[counter])
    remote = start(local, outputs=[]).identify()
    with remote.connect("CNT"):
        for value in (2**24 + 1, -(2**24) - 1, 2**31 - 1, -(2**31)):
            local.set_input("CNT", value)
            assert remote.read().values["CNT"] == value


def test_calibrated_devices_are_offered_in_physical_units(start):
    spec = ChannelSpec("AI0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V")
    local = SimulatedDevice(channels=[spec])
    local.set_input("AI0", 2.0)
    points = ((0.0, 5.0), (50.0, 5050.0))
    calibration = Calibration(Method.TWO_POINT, *points, "V", "Pa", date(2027, 1, 1), "手算的例子")
    remote = start(CalibratedDevice(local, {"AI0": calibration}), outputs=[]).identify()
    assert remote.channels[0].unit == "Pa"
    with remote.connect("AI0"):
        assert remote.read().values["AI0"] == pytest.approx(2.0 * 1000 + 50, rel=1e-6)


# --- 輸出的保護 ---


def test_outputs_are_refused_unless_listed(start):
    remote = start(outputs=["AO1"]).identify()
    assert [c.name for c in remote.channels if c.direction is Direction.OUTPUT] == ["AO1"]
    remote = start(outputs=[]).identify()
    assert all(c.direction is Direction.INPUT for c in remote.channels)
    with pytest.raises(ChannelError, match="不是這個裝置的輸出"):
        Node(SimulatedDevice(), Key(TEXT), outputs=["AI0"])


class Unguarded(Device):
    """沒有看門狗的實機。"""

    def _open(self, channels, fallback): ...

    def _read(self, channels):
        return Reading({c.name: 1.0 for c in channels})

    def _write(self, values): ...

    def _close(self): ...


def test_devices_without_watchdog_only_offer_inputs(start):
    channels = [
        ChannelSpec("AI0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V"),
        ChannelSpec("AO0", ChannelKind.ANALOG, Direction.OUTPUT, 0.0, 5.0, "V"),
    ]
    with pytest.raises(WatchdogError):
        Node(Unguarded("甲", channels), Key(TEXT), outputs=["AO0"])
    with pytest.raises(DeviceError, match="沒有可以提供的通道"):
        Node(Unguarded("甲", channels[1:]), Key(TEXT))
    remote = start(Unguarded("甲", channels), outputs=[]).identify()
    with remote.connect("AI0"):
        first, second = remote.read(), remote.read()  # 裝置沒有時間時，由節點提供
        assert first.values["AI0"] == 1.0 and second.time > first.time >= 0


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_silence_returns_the_outputs_to_safe(start, kind):
    """另一台電腦停住：連線仍在，但不再送出命令。"""
    local = SimulatedDevice()
    remote = start(local, kind).identify()
    outputs = safe_outputs(remote, {"AO0": OutputLimit(1.0, rate=math.inf)}, timeout=0.2).connect()
    outputs._watching[1].set()  # 電腦端的背景檢查也停住
    outputs.enable()
    outputs.write({"AO0": 4.0})
    assert local.output("AO0") == 4
    began = time.monotonic()
    until(lambda: local.output("AO0") == 1)
    assert 0.3 < time.monotonic() - began < 1.0  # 命令時限 0.2 秒加上 0.25 秒
    # 之後的命令不可直接恢復輸出；須先把全部輸出確認為安全值。
    with pytest.raises(DeviceStateError, match="看門狗"):
        remote.write({"AO0": 3.0})
    assert local.output("AO0") == 1
    remote.write({"AO0": 1.0})
    remote.write({"AO0": 3.0})
    assert local.output("AO0") == 3
    outputs._watching = None
    outputs.close()
    assert local.output("AO0") == 1


def test_safe_outputs_do_not_need_commands(start):
    """全部是安全值時不計時，和控制板相同：停用一段時間之後仍能直接啟用。"""
    local = SimulatedDevice()
    remote = start(local).identify()
    with safe_outputs(remote, timeout=0.05) as outputs:
        outputs.connect()
        outputs.enable()
        outputs.write({"AO0": 2.0, "DO0": True})
        outputs.write({"AO0": 0.0, "DO0": False})
        time.sleep(0.5)
        remote.write({"AO0": 1.0})
        assert local.output("AO0") == 1


def test_tripped_outputs_need_every_safe_value(start):
    local = SimulatedDevice()
    remote = start(local).identify()
    limits = {"AO0": FREE, "AO1": FREE}
    with safe_outputs(remote, limits, timeout=0.05) as outputs:
        outputs.connect()
        outputs._watching[1].set()
        remote.write({"AO0": 1.0})
        until(lambda: local.output("AO0") == 0)
        for values in ({"AO0": 0.0}, {"AO1": 0.0}, {"AO0": 0.0, "AO1": 2.0}):
            with pytest.raises(DeviceStateError, match="看門狗"):
                remote.write(values)
        remote.write({"AO0": 0.0, "AO1": 0.0})
        remote.write({"AO1": 2.0})
        assert local.output("AO1") == 2


def test_emergency_stop_reaches_the_device(start):
    local = SimulatedDevice()
    running = start(local)
    with safe_outputs(running.identify()) as outputs:
        outputs.connect("AI0")
        outputs.enable()
        outputs.write({"AO0": 4.0, "DO0": True})
        until(lambda: any("輸出啟用" in text for text in running.log))
        assert outputs.emergency_stop() is True
        assert (local.output("AO0"), local.output("DO0")) == (0, False)
        assert outputs.write({"AO0": 4.0}) is None and local.output("AO0") == 0
        assert outputs.read().values["AI0"] == 0
    until(lambda: any("裝置已確認安全值" in text for text in running.log))


def test_closing_the_connection_does_not_wait_for_the_watchdog(start):
    local = SimulatedDevice()
    remote = start(local).identify()
    with pytest.raises(UnsafeStateError), safe_outputs(remote, timeout=30.0) as outputs:
        outputs.connect()
        outputs.enable()
        outputs.write({"AO0": 4.0})
        remote._link.transport.close()  # 程式當掉時，作業系統關閉連線
        until(lambda: local.output("AO0") == 0, 1.0)


def test_ending_the_node_sends_the_safe_values(start):
    local = SimulatedDevice()
    running = start(local)
    with pytest.raises(UnsafeStateError), safe_outputs(running.identify(), timeout=30) as outputs:
        outputs.connect()
        outputs.enable()
        outputs.write({"AO0": 4.0})
        running.end()
        assert local.output("AO0") == 0
        with pytest.raises(DeviceLostError):
            outputs.write({"AO0": 3.0})


def test_watchdog_works_while_the_main_loop_is_stuck(start):
    local = SimulatedDevice()
    running = start(local)
    outputs = safe_outputs(running.identify(), timeout=0.1).connect()
    outputs.enable()
    outputs.write({"AO0": 4.0})
    running.halt()
    until(lambda: local.output("AO0") == 0, 1.0)
    with pytest.raises(UnsafeStateError):
        outputs.close()


# --- 裝置的故障 ---


def test_device_timeout_is_a_timeout_for_the_remote_computer(start):
    local = SimulatedDevice(timeout=0.1)
    running = start(local)
    remote = running.identify(timeout=0.3)
    with safe_outputs(remote, timeout=1.0) as outputs:
        outputs.connect("AI0")
        outputs.enable()
        outputs.write({"AO0": 4.0})
        local.inject(FaultKind.TIMEOUT, Operation.READ)
        with pytest.raises(DeviceTimeoutError):
            outputs.read()
        until(lambda: local.output("AO0") == 0)
        assert outputs.state is OutputState.DISABLED
        outputs.enable()  # 可以繼續使用，不必重新連線
        outputs.write({"AO0": 2.0})
        assert local.output("AO0") == 2
    assert any("沒有回應" in text for text in running.log)


def test_lost_device_is_explained_and_recovered(start):
    local = SimulatedDevice()
    running = start(local)
    remote = running.identify()
    outputs = safe_outputs(remote).connect("AI0")
    outputs.enable()
    outputs.write({"AO0": 4.0})
    local.unplug()
    with pytest.raises(DeviceLostError, match="遠端節點無法使用它的裝置（.*連線中斷"):
        outputs.read()
    assert outputs.uncertain  # 真實的輸出不明，不可顯示為安全
    with pytest.raises(UnsafeStateError):
        outputs.close()
    with pytest.raises(DeviceLostError, match="找不到裝置"):
        outputs.connect("AI0")
    local.plug()
    with outputs:
        outputs.connect("AI0")
        assert outputs.safe_confirmed and local.output("AO0") == 0
    assert any("輸出不明" in text for text in running.log)


def test_a_new_setup_first_settles_the_previous_outputs(start):
    """先前的輸出沒有確認回到安全值時，改選其他通道之前須先處理它。"""

    class Keeps(SimulatedDevice):
        def _open(self, channels, fallback):
            kept = dict(self._outputs)
            super()._open(channels, fallback)
            self._outputs.update(kept)  # 重新連線不會改變輸出的裝置

    local = Keeps(timeout=0.02)
    running = start(local)
    remote = running.identify()
    first = safe_outputs(remote, {"AO0": FREE}, timeout=5).connect()
    first.enable()
    first.write({"AO0": 4.0})
    local.inject(FaultKind.DISCONNECT, Operation.WRITE)
    with pytest.raises(DeviceLostError):
        first.write({"AO0": 3.0})
    with pytest.raises(UnsafeStateError):
        first.close()
    assert local.output("AO0") == 4
    second = safe_outputs(running.identify(), {"AO1": FREE})
    with pytest.raises(DeviceLostError):  # 裝置還沒接回，不可當作沒事
        second.connect()
    assert local.output("AO0") == 4
    local.plug()
    with second:
        second.connect()
        assert (local.output("AO0"), local.output("AO1")) == (0, 0)


def test_slow_devices_can_still_be_opened(start):
    """開啟要 1.5 秒（例如會重置的控制板），期間電腦重送的設定不可使它重新開啟。"""

    class Slow(SimulatedDevice):
        opened = 0

        def _open(self, channels, fallback):
            Slow.opened += 1
            time.sleep(1.5)
            super()._open(channels, fallback)

    remote = start(Slow()).identify(timeout=0.4)
    with safe_outputs(remote) as outputs:
        outputs.connect("AI0")
        assert Slow.opened == 1
        assert outputs.read().values["AI0"] == 0


def test_defective_drivers_do_not_end_the_node(start):
    class Defective(SimulatedDevice):
        def _read(self, channels):
            raise ZeroDivisionError

    local = Defective()
    running = start(local)
    outputs = safe_outputs(running.identify()).connect("AI0")
    outputs.enable()
    outputs.write({"AO0": 4.0})
    with pytest.raises(DeviceLostError, match="ZeroDivisionError"):
        outputs.read()
    with pytest.raises(UnsafeStateError):
        outputs.close()
    with safe_outputs(running.identify()) as again:
        again.connect()
        assert local.output("AO0") == 0


# --- 連線 ---


def test_wrong_keys_do_not_disturb_the_computer_in_use(start):
    local = SimulatedDevice()
    running = start(local)
    with safe_outputs(running.identify()) as outputs:
        outputs.connect()
        outputs.enable()
        outputs.write({"AO0": 4.0})
        with pytest.raises(IdentityError):
            running.identify(key="another-key-0123456789")
        assert local.output("AO0") == 4
        outputs.write({"AO0": 3.0})
        assert local.output("AO0") == 3


def test_the_later_computer_takes_over(start):
    local = SimulatedDevice()
    running = start(local)
    first = safe_outputs(running.identify()).connect("AI0")
    first.enable()
    first.write({"AO0": 4.0})
    with safe_outputs(running.identify()) as second:
        second.connect("AI0")
        assert local.output("AO0") == 0
        with pytest.raises(DeviceLostError, match="不認得"):
            first.write({"AO0": 2.0})
        assert local.output("AO0") == 0
        second.enable()
        second.write({"AO0": 1.0})
        with pytest.raises(UnsafeStateError):
            first.close()
        assert local.output("AO0") == 1  # 先前的連線關閉時，不影響使用中的


def test_idle_connections_cannot_push_out_the_computer_in_use(start):
    local = SimulatedDevice()
    running = start(local)
    host, port = running.address.split(":")
    with safe_outputs(running.identify(), timeout=5) as outputs:
        outputs.connect()
        outputs.enable()
        outputs.write({"AO0": 4.0})
        strangers = [socket.create_connection((host, int(port))) for _ in range(2 * MAX_PEERS)]
        try:
            for stranger in strangers:
                with contextlib.suppress(OSError):
                    stranger.sendall(b"GET / HTTP/1.1\r\n\r\n\0" * 50)
            outputs.write({"AO0": 3.0})
            assert local.output("AO0") == 3
            assert len(running.server._peers) <= MAX_PEERS
        finally:
            for stranger in strangers:
                stranger.close()


def test_computers_that_do_not_read_replies_are_disconnected(start):
    """不可等待，也不可只送出一部分的回應後繼續；否則不能服務使用中的電腦。"""
    local = SimulatedDevice()
    running = start(local)
    host, port = running.address.split(":")
    with safe_outputs(running.identify(), timeout=5) as outputs:
        outputs.connect()
        with socket.socket() as greedy:
            greedy.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            greedy.connect((host, int(port)))
            greedy.settimeout(1.0)
            hello = encode(Frame(MessageType.HELLO, 0, 7)) * 200
            with pytest.raises(ConnectionError):
                for _ in range(5000):
                    greedy.sendall(hello)
        outputs.enable()
        outputs.write({"AO0": 3.0})
        assert local.output("AO0") == 3


class Cable:
    """節點與電腦之間的線；``cut`` 之後兩個方向都不再傳送，但兩端都不會得知。"""

    def __init__(self, address):
        host, port = address.split(":")
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.address = f"127.0.0.1:{self._listener.getsockname()[1]}"
        self._target = (host, int(port))
        self.cut = False
        self._links = {}
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def _run(self):
        while not self._done.is_set():
            for ready in select.select([self._listener, *self._links], [], [], 0.005)[0]:
                if ready is self._listener:
                    near, far = ready.accept()[0], socket.create_connection(self._target)
                    self._links |= {near: far, far: near}
                elif not self.cut:
                    data = ready.recv(4096)
                    if data:
                        self._links[ready].sendall(data)
                        continue
                    other = self._links.pop(ready)
                    self._links.pop(other)
                    ready.close()
                    other.close()
                    break  # 清單已改變
            if self.cut:
                time.sleep(0.005)

    def close(self):
        self._done.set()
        self._thread.join()
        for each in (self._listener, *self._links):
            each.close()


def test_network_outage_returns_the_outputs_to_safe(start):
    local = SimulatedDevice()
    running = start(local)
    cable = Cable(running.address)
    try:
        remote = running.identify(timeout=0.2, address=cable.address)
        outputs = safe_outputs(remote, timeout=0.2).connect("AI0")
        outputs.enable()
        outputs.write({"AO0": 4.0})
        cable.cut = True
        with pytest.raises(DeviceTimeoutError):
            outputs.write({"AO0": 4.5})
        assert local.output("AO0") == 4 and outputs.emergency_stop() is False
        assert outputs.uncertain
        until(lambda: local.output("AO0") == 0, 1.5)
        # 恢復後，中斷期間送出的命令一次到達：不可使輸出離開安全值。
        cable.cut = False
        for _ in range(50):
            assert local.output("AO0") == 0
            time.sleep(0.005)
        until(lambda: outputs.safe_confirmed)
        outputs.close()
    finally:
        cable.close()


# --- 直接送入封包 ---


def sealed_client(node):
    """不經過網路，直接把封包交給節點。"""
    incoming, decoder = [], Decoder(sealed=True)
    link = SimpleNamespace(
        send=lambda data: incoming.append(node.receive(data, decoder)),
        receive=lambda timeout: incoming.pop(0) if incoming else b"",
    )
    client = Client(link, timeout=0.05, key=Key(TEXT))
    client.open()
    return client


@pytest.fixture
def direct():
    device = SimulatedDevice()
    node = Node(device, Key(TEXT), outputs=OUTPUTS)
    client = sealed_client(node)
    index = {channel.name: n for n, channel in enumerate(node.channels)}
    yield SimpleNamespace(device=device, node=node, client=client, index=index)
    node.close()


def refused(action, code):
    with pytest.raises(DeviceError) as caught:
        action()
    if code is not RejectCode.WATCHDOG and code is not RejectCode.CONTROLLER:
        assert code.label in str(caught.value)


def test_malformed_requests_do_not_change_outputs(direct):
    client, index = direct.client, direct.index
    ao, do, ai, servo = (index[name] for name in ("AO0", "DO0", "AI0", "SERVO0"))
    ask = client._request
    # 還沒設定
    refused(lambda: client.write({ao: 1.0}), RejectCode.CHANNEL)
    refused(lambda: client.read([ai]), RejectCode.CHANNEL)
    for payload, code in (
        (pack_setup(0, {}), RejectCode.VALUE),
        (pack_setup(1000, {ai: 1.0}), RejectCode.VALUE),
        (pack_setup(1000, {ao: 5.1}), RejectCode.VALUE),
        (pack_setup(1000, {200: 0.0}), RejectCode.CHANNEL),
        (b"\1", RejectCode.PAYLOAD),
    ):
        refused(lambda payload=payload: ask(MessageType.SETUP, payload), code)
    client.setup(5.0, {ao: 1.0, do: False, ai: 0.0, servo: 0.0})
    client.write({ao: 2.0})
    for payload, code in (
        (b"", RejectCode.PAYLOAD),
        (pack_items({ao: math.nan}), RejectCode.VALUE),
        (pack_items({ao: math.inf}), RejectCode.VALUE),
        (pack_items({ao: 5.1}), RejectCode.VALUE),
        (pack_items({do: 0.5}), RejectCode.VALUE),
        (pack_items({do: math.nan}), RejectCode.VALUE),
        (pack_items({servo: 0.0001}), RejectCode.VALUE),
        (pack_items({do: 1.0, ao: -1.0}), RejectCode.VALUE),
        (pack_items({ai: 1.0}), RejectCode.CHANNEL),
        (pack_items({index["AO1"]: 1.0}), RejectCode.CHANNEL),
    ):
        refused(lambda payload=payload: ask(MessageType.WRITE, payload), code)
    refused(lambda: client.read([index["AI1"]]), RejectCode.CHANNEL)
    refused(lambda: client.read([ao]), RejectCode.CHANNEL)
    refused(lambda: client.read([ai] * 31), RejectCode.PAYLOAD)
    refused(lambda: ask(MessageType.DESCRIBE, b""), RejectCode.PAYLOAD)
    refused(lambda: client.describe(200), RejectCode.CHANNEL)
    refused(lambda: client.reset_controller(1), RejectCode.CONTROLLER)
    assert client.controller() is None
    assert client.read([ai, ai])[1] == (0, 0) and client.read([])[1] == ()
    found = {name: direct.device.output(name) for name in ("AO0", "DO0", "SERVO0", "AO1")}
    assert found == {"AO0": 2.0, "DO0": False, "SERVO0": 0.0, "AO1": None}


def test_a_new_computer_must_choose_its_own_channels(direct):
    ao = direct.index["AO0"]
    direct.client.setup(5.0, {ao: 0.0})
    direct.client.write({ao: 2.0})
    later = sealed_client(direct.node)
    refused(lambda: later.write({ao: 3.0}), RejectCode.CHANNEL)
    later.setup(5.0, {ao: 0.0})  # 相同的設定不重新開啟裝置，但輸出仍回到安全值
    assert direct.device.output("AO0") == 0


def test_unauthenticated_requests_are_refused(direct):
    ao = direct.index["AO0"]
    direct.client.setup(5.0, {ao: 0.0})
    direct.client.write({ao: 2.0})
    for session in (direct.node.session, 0, 5):
        for kind, payload in (
            (MessageType.WRITE, pack_items({ao: 4.0})),
            (MessageType.SETUP, pack_setup(1, {})),
        ):
            direct.node.receive(encode(Frame(kind, session, 99, payload)), Decoder(sealed=True))
    assert direct.device.output("AO0") == 2
    direct.client.write({ao: 3.0})  # 序號沒有被偽造的要求用掉
    assert direct.device.output("AO0") == 3


def test_short_watchdog_of_the_device_is_respected():
    """裝置的看門狗只能配合較短的時限時，節點也使用較短的。"""

    class Short(SimulatedDevice):
        max_command_timeout = 0.5

    node = Node(Short(), Key(TEXT), outputs=["AO0"])
    sealed_client(node).setup(10.0, {len(node.channels) - 1: 0.0, 4: 0.0})
    assert node._outputs.command_timeout == 0.5
    node.close()


def test_channels_that_cannot_be_sent_are_named():
    wide = ChannelSpec("WIDE", ChannelKind.COUNTER, Direction.INPUT, 0, 2**40)
    huge = ChannelSpec("HUGE", ChannelKind.ANALOG, Direction.INPUT, 0.0, 1e300, "V")
    long = ChannelSpec("L" * 130, ChannelKind.DIGITAL, Direction.INPUT)
    for channel, reason in ((wide, "32 位元"), (huge, "單精度"), (long, "太長")):
        with pytest.raises(ChannelError, match=reason) as caught:
            Node(SimulatedDevice(channels=[channel]), Key(TEXT))
        assert caught.value.channel == channel.name
    many = [ChannelSpec(f"D{n}", ChannelKind.DIGITAL, Direction.INPUT) for n in range(256)]
    with pytest.raises(DeviceError, match="最多提供 255"):
        Node(SimulatedDevice(channels=many), Key(TEXT))


def test_long_names_are_shortened():
    node = Node(SimulatedDevice("實驗室" * 60), Key(TEXT))
    assert len(node._greeting) <= 128 and sealed_client(node)
    node.close()


def test_addresses_in_use_or_wrong_are_explained(start):
    running = start()
    port = int(running.address.rsplit(":", 1)[1])
    for options, reason in (
        ({"port": port}, "無法在"),
        ({"host": "raspberrypi.local"}, "不是 IP 位址"),
        ({"port": 70000}, "不合規定"),
    ):
        with pytest.raises(DeviceError, match=reason):
            NodeServer(Node(SimulatedDevice(), Key(TEXT)), **options)
    everywhere = NodeServer(Node(SimulatedDevice(), Key(TEXT)), host="0.0.0.0", port=0)
    assert not everywhere.local_only and running.server.local_only
    everywhere.close()


# --- 命令列：節點是另一個程序 ---


@pytest.fixture
def config(tmp_path):
    channels = (
        ListedChannel(
            ChannelSpec("AI0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, "V"), {"value": 2.5}
        ),
        ListedChannel(ChannelSpec("AO0", ChannelKind.ANALOG, Direction.OUTPUT, 0.0, 5.0, "V")),
    )
    path = tmp_path / "bench.lcdevice"
    save_config(
        DeviceConfig("實驗台", "labcontrol.simulated", "simulated", channels=channels), path
    )
    return path


class Process:
    """``labcontrol node``，並收集它顯示的文字。"""

    def __init__(self, *arguments, port=0):
        environment = os.environ | {"LABCONTROL_NODE_KEY": TEXT, "PYTHONIOENCODING": "utf-8"}
        self.process = subprocess.Popen(
            [sys.executable, "-m", "labcontrol", "node", *map(str, arguments), "--port", str(port)],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        self.lines = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.address = self.wait_for(r"等待連線：(\S+)（")[1]

    def _read(self):
        for line in self.process.stdout:
            self.lines.append(line)

    @property
    def text(self):
        return "".join(self.lines)

    def wait_for(self, pattern, seconds=20):
        until(lambda: re.search(pattern, self.text) or self.process.poll() is not None, seconds)
        found = re.search(pattern, self.text)
        assert found, self.text
        return found

    def stop(self, number=signal.SIGTERM):
        if self.process.poll() is None:
            self.process.send_signal(number)
        code = self.process.wait(10)
        self._reader.join(5)
        return code


@pytest.mark.skipif(os.name == "nt", reason="Windows 不能以訊號要求程式結束")
@pytest.mark.parametrize(
    ("arguments", "driver", "number"),
    [((), TcpDriver, "SIGTERM"), (("--udp",), UdpDriver, "SIGINT"), ((), TcpDriver, "SIGHUP")],
)
def test_two_processes(config, arguments, driver, number):
    """讀取、輸出、緊急停止與結束；節點在輸出中被要求結束時，先送出安全值。"""
    node = Process(config, "--output", "AO0", *arguments)
    try:
        assert "只接受這台電腦的連線" in node.text and TEXT not in node.text
        remote = driver().identify(node.address, secrets={"key": TEXT})
        outputs = safe_outputs(remote, {"AO0": FREE}, timeout=20).connect("AI0")
        assert outputs.read().values["AI0"] == 2.5
        outputs.enable()
        outputs.write({"AO0": 4.0})
        node.wait_for("輸出啟用")
        assert outputs.emergency_stop()
        node.wait_for("裝置已確認安全值（另一台電腦送出安全值）")
        outputs.reset()
        outputs.enable()
        outputs.write({"AO0": 4.0})
        until(lambda: node.text.count("輸出啟用") == 2)
        assert node.stop(getattr(signal, number)) == 0
        assert node.text.count("裝置已確認安全值") == 2 and "已結束" in node.text
        with pytest.raises(UnsafeStateError):
            outputs.close()
    finally:
        node.process.kill()


def test_node_reads_the_serial_board_of_its_computer():
    """電腦 → 節點的程序 → 虛擬序列埠 → 模擬的韌體，並強制結束節點。"""
    pytest.importorskip("serial")
    if not hasattr(os, "openpty"):
        pytest.skip("這個作業系統沒有虛擬序列埠")
    from test_serial import Board

    board = Board()
    node = None
    try:
        board.firmware.inputs["AI0"] = 1.25
        node = Process(board.port, "--output", "AO0")
        remote = TcpDriver().identify(node.address, secrets={"key": TEXT})
        outputs = safe_outputs(remote, {"AO0": FREE}, timeout=0.5).connect("AI0")
        assert outputs.read().values["AI0"] == 1.25
        outputs.enable()
        outputs.write({"AO0": 4.0})
        assert board.firmware.outputs["AO0"] == 4
        node.process.kill()  # 來不及送出安全值：由控制板的看門狗處理
        node.process.wait()
        assert board.firmware.outputs["AO0"] == 4
        until(lambda: board.firmware.outputs["AO0"] == 0, 3.0)
        assert board.firmware.tripped
        with pytest.raises(UnsafeStateError):
            outputs.close()
    finally:
        if node is not None:
            node.process.kill()
        board.unplug()


def test_command_line_explains_problems(config, monkeypatch, capsys):
    monkeypatch.delenv("LABCONTROL_NODE_KEY", raising=False)
    monkeypatch.setattr(sys, "stdin", None)
    assert cli.main(["node", str(config)]) == 2
    assert "節點需要金鑰" in capsys.readouterr().err
    monkeypatch.setenv("LABCONTROL_NODE_KEY", "short")
    assert cli.main(["node", str(config)]) == 2
    assert "short" not in (text := capsys.readouterr().err) and "長度" in text
    monkeypatch.setenv("LABCONTROL_NODE_KEY", TEXT)
    assert cli.main(["node", str(config), "--output", "AI0"]) == 2
    assert "不是這個裝置的輸出" in capsys.readouterr().err
    assert cli.main(["node", str(config), "--listen", "nowhere"]) == 2
    assert "不是 IP 位址" in capsys.readouterr().err
