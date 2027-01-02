"""序列埠驅動：經由作業系統的虛擬序列埠和模擬的韌體通訊。沒有使用任何實際的控制板。"""

import math
import os
import random
import select
import threading
import time
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("serial")
if not hasattr(os, "openpty"):
    pytest.skip("這個作業系統沒有虛擬序列埠", allow_module_level=True)

from labcontrol import cli
from labcontrol.apps.hardware import Choice, check, needs, suggested_timeout
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.io import drivers, serial_port
from labcontrol.io.board import WATCHDOG_MARGIN
from labcontrol.io.calibration import Calibration, Method
from labcontrol.io.client import ProtocolVersionError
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
from labcontrol.io.deviceconfig import DeviceConfig, create_device, load_config, save_config
from labcontrol.io.drivers import load_drivers
from labcontrol.io.network import TcpDriver, UdpDriver
from labcontrol.io.protocol import Welcome
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.serial_port import SerialDriver, SerialTransport
from labcontrol.io.simulated import GENERIC_CHANNELS
from labcontrol.io.simulated_firmware import SimulatedFirmware

FREE = math.inf


class Board:
    """接在虛擬序列埠另一端的模擬韌體，在自己的執行緒中執行。"""

    def __init__(self, **options):
        self.firmware = SimulatedFirmware(**options)
        self.mute = False
        self.boot = 0.0  # 收到第一個位元組之後，幾秒內不處理資料
        self._master, self._slave = os.openpty()
        self.port = os.ttyname(self._slave)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        ready = None
        while not self._done.is_set():
            self.firmware.poll()
            if not select.select([self._master], [], [], 0.002)[0]:
                continue
            data = os.read(self._master, 4096)
            ready = time.monotonic() + self.boot if ready is None else ready
            if time.monotonic() < ready:
                os.write(self._master, b"boot text\r\n")
                continue
            reply = self.firmware.receive(data)
            if not self.mute:
                os.write(self._master, reply)

    def unplug(self):
        if not self._done.is_set():
            self._done.set()
            self._thread.join()
            os.close(self._master)
            os.close(self._slave)


@pytest.fixture
def plug():
    boards = []

    def add(**options):
        boards.append(Board(**options))
        return boards[-1]

    yield add
    for board in boards:
        board.unplug()


@pytest.fixture(autouse=True)
def every_port_is_closed(monkeypatch):
    """保留所有開啟過的連接埠，使它們不會由垃圾回收代為關閉，最後確認都已關閉。"""
    opened = []

    class Kept(SerialTransport):
        def __init__(self, *args):
            super().__init__(*args)
            opened.append(self._port)

    monkeypatch.setattr(serial_port, "SerialTransport", Kept)
    yield
    assert not any(port.is_open for port in opened)


def identify(board, timeout=0.5):
    return SerialDriver().identify(board.port, timeout=timeout)


def until(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.002)


# --- 正常使用 ---


def test_identify_reads_the_channels_without_driving_outputs(plug):
    board = plug()
    device = load_drivers().get("labcontrol.serial").identify(board.port, timeout=0.7)
    assert device.channels == GENERIC_CHANNELS
    assert device.timeout == 0.7
    assert device.name == f"模擬控制板（{board.port}）"
    assert device.state is DeviceState.CLOSED
    assert device.verification_label() == "尚未實機驗證" and not device.simulated
    assert board.firmware.outputs == {}


def test_device_config_works_with_this_driver(plug, tmp_path):
    """驅動沒有為設定檔修改：存檔、載入並套用校正後，讀值與輸出和手算相同。"""
    board = plug()
    board.firmware.inputs = {"AI0": 2.5}
    day = date(2026, 12, 31)
    two = Method.TWO_POINT
    calibrations = {
        "AI0": Calibration(two, (0.0, 5.0), (0.0, 1e6), "V", "Pa", day, "示範"),
        "AO0": Calibration(two, (0.0, 5.0), (0.0, 50.0), "V", "W", day, "示範"),
    }
    path = tmp_path / "a.lcdevice"
    save_config(
        DeviceConfig("板", "labcontrol.serial", board.port, 0.5, calibrations=calibrations), path
    )
    config = load_config(path)
    device = create_device(config, load_drivers().get(config.driver))
    assert board.firmware.outputs == {} and not device.simulated
    with SafeOutputs(device, {"AO0": OutputLimit(0.0, rate=FREE)}) as outputs:
        outputs.connect("AI0")
        assert outputs.read("AI0").values["AI0"] == pytest.approx(5e5, rel=1e-3)
        outputs.enable()
        outputs.write({"AO0": 20.0})
        assert board.firmware.outputs["AO0"] == pytest.approx(2.0, abs=1e-6)


def test_random_values_travel_both_ways(plug):
    board = plug()
    board.firmware.inputs = {
        "AI0": lambda t: board.firmware.outputs["AO0"],
        "AI3": lambda t: 5.0 - board.firmware.outputs["AO0"],
        "DI2": lambda t: board.firmware.outputs["DO1"],
    }
    limits = {
        "DO1": OutputLimit(False),
        "AO0": OutputLimit(1.0, rate=FREE),
        "PWM1": OutputLimit(0.0, rate=FREE),
    }
    source = random.Random(1)
    last = -1.0
    with SafeOutputs(identify(board), limits, command_timeout=2.0) as outputs:
        outputs.connect("DI2", "AI3", "AI0")
        assert board.firmware.outputs == {"DO1": False, "AO0": 1.0, "PWM1": 0.0}
        outputs.enable()
        for _ in range(200):
            volts, duty, on = source.uniform(0, 5), source.random(), source.random() < 0.5
            outputs.write({"PWM1": duty, "AO0": volts, "DO1": on})
            assert board.firmware.outputs == {
                "DO1": on,
                "AO0": float(np.float32(volts)),
                "PWM1": float(np.float32(duty)),
            }
            reading = outputs.read()
            assert reading.values["DI2"] is on
            assert reading.values["AI0"] == pytest.approx(volts, abs=1e-6)
            assert reading.values["AI3"] == pytest.approx(5.0 - volts, abs=1e-6)
            assert reading.time > last
            last = reading.time
    assert board.firmware.outputs == {"DO1": False, "AO0": 1.0, "PWM1": 0.0}


def test_counts_are_exact_over_the_serial_port(plug):
    """超過 2^24 的整數不可經過單精度；和電壓在同一個要求讀取。"""
    counter = ChannelSpec("CNT0", ChannelKind.COUNTER, Direction.INPUT, -(2**31), 2**31 - 1)
    board = plug(channels=[*GENERIC_CHANNELS, counter])
    with identify(board).connect("AI0", "CNT0") as device:
        for count in (2**24 + 1, -(2**24) - 1, 2**31 - 1, -(2**31), 0):
            board.firmware.inputs = {"AI0": 2.5, "CNT0": count}
            assert device.read().values == {"AI0": 2.5, "CNT0": count}
        board.firmware.inputs = {"CNT0": 2**31}
        assert device.read("CNT0").values == {"CNT0": -(2**31)}


def test_board_may_reset_when_the_port_opens(plug):
    board = plug()
    board.boot = 0.6
    device = identify(board)
    assert device.channels == GENERIC_CHANNELS


def test_reading_inputs_does_not_need_the_safety_layer(plug):
    board = plug()
    board.firmware.inputs["AI1"] = 3.3
    with identify(board).connect("AI1") as device:
        assert device.read().values == {"AI1": 3.3}
    device.connect("AI1").close()  # 關閉後可以再連線


# --- 安全 ---


def test_outputs_are_refused_without_safe_values(plug):
    board = plug()
    device = identify(board)
    with pytest.raises(ChannelError, match="沒有安全值") as caught:
        device.connect("AI0", "DO0")
    assert caught.value.channel == "DO0"
    assert board.firmware.outputs == {}


@pytest.mark.parametrize("limit", [0.1, 0.4])
def test_watchdog_acts_after_the_computer_stops(plug, limit):
    board = plug()
    device = identify(board)
    device.connect("AO0", "DO0", fallback=Fallback({"AO0": 0.5, "DO0": True}, limit))
    start = time.monotonic()
    device.write({"AO0": 4.0, "DO0": False})
    assert board.firmware.outputs == {"AO0": 4.0, "DO0": False}
    device._link.transport.close()  # 程式當掉：沒有送出安全值，連接埠由作業系統關閉
    until(lambda: board.firmware.tripped)
    elapsed = time.monotonic() - start
    assert board.firmware.outputs == {"AO0": 0.5, "DO0": True}
    # 只有下限是規格；上限放寬，因為測試電腦可能忙碌。
    assert limit + WATCHDOG_MARGIN <= elapsed < limit + 1.5


def test_computer_acts_before_the_watchdog(plug):
    board = plug()
    limits = {"AO0": OutputLimit(0.5, rate=FREE)}
    with SafeOutputs(identify(board), limits, command_timeout=0.1).connect() as outputs:
        outputs.enable()
        outputs.write({"AO0": 4.0})
        until(lambda: outputs.state is OutputState.DISABLED and outputs.safe_confirmed)
        assert board.firmware.outputs == {"AO0": 0.5}
        assert "沒有新的命令" in outputs.reason


def test_replaced_board_is_refused_before_any_setting(plug):
    board = plug()
    outputs = SafeOutputs(identify(board), {"AO0": OutputLimit(0.0, rate=FREE)})
    board.firmware.channels = GENERIC_CHANNELS[::-1]
    with pytest.raises(DeviceError, match="和先前讀取時不同"):
        outputs.connect()
    assert board.firmware.outputs == {}
    board.firmware.channels = GENERIC_CHANNELS
    outputs.connect()  # 失敗時已關閉連接埠，因此可以再連線
    outputs.close()


# --- 故障 ---


def test_timeout_keeps_the_connection(plug):
    board = plug()
    with identify(board, timeout=0.1).connect("AI0") as device:
        board.mute = True
        start = time.monotonic()
        with pytest.raises(DeviceTimeoutError, match="0.1 秒"):
            device.read()
        assert 0.1 <= time.monotonic() - start < 1.0
        assert device.state is DeviceState.OPEN
        board.mute = False
        assert device.read().values == {"AI0": 0.0}


def test_unplugging_is_reported(plug):
    board = plug()
    outputs = SafeOutputs(identify(board), {"AO0": OutputLimit(0.0, rate=FREE)}).connect("AI0")
    outputs.enable()
    board.unplug()
    with pytest.raises(DeviceLostError, match="連線中斷"):
        outputs.read()
    assert outputs.device_state is DeviceState.LOST
    assert outputs.state is OutputState.DISABLED and not outputs.safe_confirmed
    with pytest.raises(UnsafeStateError):
        outputs.close()
    with pytest.raises(DeviceError, match="無法開啟連接埠"):
        outputs.connect()


def test_unplugging_while_identifying(plug):
    board = plug()
    board.mute = True
    threading.Timer(0.3, board.unplug).start()
    with pytest.raises(DeviceLostError, match="連線中斷"):
        identify(board)


def test_silence_while_describing(plug, monkeypatch):
    board = plug()
    answer = board.firmware.receive
    replies = iter([True])  # 只回應 HELLO
    monkeypatch.setattr(
        board.firmware, "receive", lambda data: answer(data) if next(replies, False) else b""
    )
    with pytest.raises(DeviceTimeoutError, match="0.1 秒"):
        identify(board, timeout=0.1)


def test_restarted_board_loses_the_connection(plug):
    board = plug()
    with identify(board).connect("AI0") as device:
        board.firmware.reset()
        with pytest.raises(DeviceLostError, match="重新啟動"):
            device.read()


def test_silent_port_is_explained_and_released(plug, monkeypatch):
    monkeypatch.setattr(serial_port, "CONNECT_TIMEOUT", 0.3)
    board = plug()
    board.mute = True
    with pytest.raises(DeviceTimeoutError, match=r"0.3 秒內沒有回應[\s\S]*韌體"):
        identify(board)
    board.mute = False
    identify(board)


def test_port_that_cannot_be_opened(plug, tmp_path):
    with pytest.raises(DeviceError, match="無法開啟連接埠"):
        SerialDriver().identify(str(tmp_path / "missing"))
    board = plug()
    with identify(board).connect("AI0"), pytest.raises(DeviceError, match="關閉使用它的其他程式"):
        identify(board)


def test_other_protocol_version(plug):
    with pytest.raises(ProtocolVersionError, match="第 2 版"):
        identify(plug(version=2))


def test_changed_firmware_is_refused(plug, monkeypatch):
    board = plug()
    device = identify(board)
    monkeypatch.setattr(
        board.firmware, "_welcome", lambda: Welcome(len(GENERIC_CHANNELS), "模擬控制板", "2").pack()
    )
    with pytest.raises(DeviceError, match="和先前讀取時不同"):
        device.connect("AI0")


def test_receive_waits_for_the_whole_time(plug):
    transport = SerialTransport(plug().port, 0.1)
    start = time.monotonic()
    assert transport.receive(0.15) == b""
    assert time.monotonic() - start >= 0.15
    transport.close()


def test_blocked_line_times_out():
    # 另一端不讀取時，緩衝區滿了就不能再送。
    master, slave = os.openpty()
    transport = SerialTransport(os.ttyname(slave), 0.1)
    try:
        with pytest.raises(TimeoutError):
            for _ in range(100):
                transport.send(bytes(4096))
    finally:
        transport.close()
        os.close(master)
        os.close(slave)


# --- 控制板傳回的內容 ---


def analog(name, unit="V", pin=""):
    return ChannelSpec(name, ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, unit, pin)


def test_unusable_channels_are_refused(plug):
    with pytest.raises(DeviceDataError, match="通道名稱重複"):
        identify(plug(channels=[analog("A"), analog("A", pin="B")]))
    with pytest.raises(DeviceDataError, match="單位") as caught:
        identify(plug(channels=[analog("A"), analog("B", "mV")]))
    assert caught.value.channel == "B"


def test_number_of_channels_is_limited(plug):
    channels = [analog(f"A{n}") for n in range(26)]
    device = identify(plug(channels=channels))
    names = [channel.name for channel in channels]
    with pytest.raises(DeviceError, match="26 個通道"):
        device.connect(*names)
    with device.connect(*names[1:]):
        assert len(device.read().values) == 25


def test_digital_reading_must_be_zero_or_one(plug):
    board = plug()
    board.firmware.inputs["DI0"] = 0.5
    with identify(board).connect("DI0") as device, pytest.raises(DeviceDataError) as caught:
        device.read()
    assert caught.value.channel == "DI0"


# --- 列出連接埠 ---


def test_ports_are_listed_without_opening(monkeypatch, capsys):
    ports = [
        SimpleNamespace(device="COM7", description="n/a"),
        SimpleNamespace(device="COM3", description="USB-SERIAL CH340"),
        SimpleNamespace(device="COM5", description=None),
    ]
    monkeypatch.setattr(serial_port, "comports", lambda: ports)
    registry = drivers.DriverRegistry()  # 其他驅動是否可用由這台電腦決定，例如 NI 的原廠驅動
    for driver in (serial_port.SerialDriver, TcpDriver, UdpDriver):
        registry.register(driver)
    monkeypatch.setattr(drivers, "load_drivers", lambda: registry)
    assert cli.main(["devices"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "序列埠控制板（尚未實機驗證）：3 個",
        "  COM3：USB-SERIAL CH340",
        "  COM5",
        "  COM7",
        "網路控制板（TCP）（尚未實機驗證）：無法列出，須自行輸入位址",
        "網路控制板（UDP）（尚未實機驗證）：無法列出，須自行輸入位址",
    ]
    assert cli.main(["info"]) == 0
    assert "[驅動] 序列埠控制板：尚未實機驗證" in capsys.readouterr().out


def test_connection_for_the_interface_over_a_serial_port(plug):
    """介面使用的連線：由模型的通道、即時執行到緊急停止，都經過序列埠。"""
    from test_connection import CHOICES, loop

    from labcontrol.apps.hardware import Connection, needs
    from labcontrol.engine.execution import Execution
    from labcontrol.engine.simulation import Simulation

    board = plug()
    board.firmware.inputs["AI1"] = 4.0
    plan = loop(period=0.05)
    connection = Connection(identify(board), needs(plan), CHOICES)
    connection.connect()
    assert connection.wait(10)
    assert connection.status.error is None
    assert connection.status.verification == "尚未實機驗證" and not connection.status.simulated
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
    assert connection.wait(10)
    assert connection.status.error is None


def test_longest_command_timeout_is_checked_before_connecting(plug):
    """看門狗最長約 65.5 秒；檢查通過的設定一定可以連線，太長時在連線之前就說明。"""
    board = plug()
    device = identify(board)
    longest = device.max_command_timeout
    outputs = SafeOutputs(device, {"AO0": OutputLimit(0.0, rate=FREE)}, command_timeout=longest)
    with outputs:
        outputs.connect()
        assert board.firmware._watchdog == pytest.approx(longest + 0.25)
    with pytest.raises(DeviceError, match="65.001 秒太長.*最長只能配合 65 秒"):
        SafeOutputs(device, {}, command_timeout=65.001)

    def problems(period, timeout=None):
        model = Model(load_library())
        source = model.add("labcontrol.sources.constant", "命令")
        block = model.add("labcontrol.hardware.analog_output", "輸出", {"period": period})
        model.connect((source, "y"), (block, "u"))
        found = needs(compile_model(model))
        choices = {"AO0": Choice("AO0", OutputLimit(0.0, rate=FREE))}
        return [str(x) for x in check(found, device, choices, timeout or suggested_timeout(found))]

    assert problems(20.0) == [] == problems(32.5, 65)
    (text,) = problems(30.0)  # 建議值是 90 秒
    assert "90 秒太長" in text and "取樣週期也須在它的一半以內" in text
    (text,) = problems(30.0, 40)
    assert "把時限加長到 65 秒" in text
    (text,) = problems(33.0, 65)
    assert "縮短取樣週期" in text and "加長" not in text
