"""模型的通道和裝置的對應，以及不阻塞介面的連線。只使用模擬裝置。"""

import math
import random
import threading
import time

import pytest
from test_safety import Gate

from labcontrol.apps import hardware
from labcontrol.apps.hardware import (
    Choice,
    Connection,
    SetupError,
    candidates,
    check,
    needs,
    propose,
    suggested_timeout,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import ChannelKind, ChannelSpec, DeviceState, Direction, Watchdog
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

LIBRARY = load_library()
LONG = 20.0  # 只用來避免測試卡住
ANALOG, DIGITAL, PWM = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.PWM
IN, OUT = Direction.INPUT, Direction.OUTPUT
PWM_LIMIT = OutputLimit(safe=0.0, rate=math.inf)


def plan_of(*blocks):
    """每項是（種類, 通道, 其他參數）；模組名稱是 b0、b1…"""
    model = Model(LIBRARY)
    number = model.add("labcontrol.sources.constant", "常數")
    truth = model.add("labcontrol.logic.compare", "比較")
    for port in ("u1", "u2"):
        model.connect((number, "y"), (truth, port))
    for index, (kind, channel, *rest) in enumerate(blocks):
        params = {"channel": channel, **(rest[0] if rest else {})}
        block = model.add(f"labcontrol.hardware.{kind}", f"b{index}", params)
        if kind.endswith("output"):
            model.connect((truth if kind.startswith("digital") else number, "y"), (block, "u"))
    return compile_model(model)


def loop(gain=0.1, period=0.01):
    """類比輸入 → 增益 → PWM。"""
    model = Model(LIBRARY)
    read = model.add("labcontrol.hardware.analog_input", "讀取", {"period": period})
    k = model.add("labcontrol.math.gain", "增益", {"gain": gain})
    write = model.add("labcontrol.hardware.pwm_output", "輸出", {"period": period})
    model.connect((read, "y"), (k, "u"))
    model.connect((k, "y"), (write, "u"))
    return compile_model(model)


CHOICES = {"AI0": Choice("AI1"), "PWM0": Choice("PWM1", PWM_LIMIT)}


def until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "等待太久"
        time.sleep(0.001)


@pytest.fixture
def connect():
    """建立連線並等到完成；結束時關閉。"""
    made = []

    def make(device, plan=None, choices=CHOICES, **options):
        connection = Connection(device, needs(plan or loop()), choices, **options)
        made.append(connection)
        connection.connect()
        assert connection.wait(LONG)
        return connection

    yield make
    for connection in made:
        connection.close()
        assert connection.wait(LONG)


# --- 通道的對應 ---


def test_needs_groups_inputs_that_share_a_channel():
    plan = plan_of(
        ("analog_input", "X", {"maximum": 3.0}),
        ("pwm_output", "P"),
        ("analog_input", "X", {"minimum": -1.0, "maximum": 2.0}),
    )
    x, p = needs(plan)
    assert (x.name, x.label, x.writes, len(x.blocks)) == ("X", "類比輸入", False, 2)
    assert (p.name, p.label, p.writes, len(p.blocks)) == ("P", "PWM輸出", True, 1)
    wide = ChannelSpec("W", ANALOG, IN, -1.0, 3.0, "V")
    # 必須同時符合兩個模組的範圍。
    others = [ChannelSpec("A", ANALOG, IN, 0.0, 3.0, "V"), ChannelSpec("B", ANALOG, IN, -1, 2, "V")]
    assert candidates(x, [*others, wide, ChannelSpec("D", DIGITAL, IN)]) == (wide,)
    assert needs(plan_of()) == ()


def test_only_matching_names_are_proposed_and_limits_are_never_filled_in():
    channels = (
        ChannelSpec("AI0", ANALOG, IN, 0.0, 5.0, "V", pin="1"),
        ChannelSpec("DI0", DIGITAL, IN, pin="1"),  # 腳位已被 AI0 使用
        ChannelSpec("DO0", DIGITAL, IN),  # 名稱相同但方向不同
        ChannelSpec("PWM5", PWM, OUT),
        ChannelSpec("PWM1", PWM, OUT),
    )
    found = needs(
        plan_of(
            ("analog_input", "AI0"),
            ("digital_input", "DI0"),
            ("digital_output", "DO0"),
            ("pwm_output", "PWM0"),
            ("pwm_output", "PWM1"),
        )
    )
    assert propose(found, channels) == {"AI0": Choice("AI0"), "PWM1": Choice("PWM1")}


def test_suggested_timeout_allows_a_skipped_cycle():
    assert suggested_timeout(needs(plan_of(("analog_input", "A", {"period": 9.0})))) == 0.5
    found = needs(plan_of(("pwm_output", "P", {"period": 2.0}), ("digital_output", "D")))
    assert suggested_timeout(found) == 6.0
    choices = {"P": Choice("PWM0", PWM_LIMIT), "D": Choice("DO0", OutputLimit(safe=False))}
    assert check(found, SimulatedDevice(), choices, 6.0) == ()
    assert check(found, SimulatedDevice(), choices, 4.0) == ()  # 剛好兩倍
    (issue,) = check(found, SimulatedDevice(), choices, 3.9)
    assert issue.need.name == "P" and "取樣週期 2 秒太長" in issue.reason and "6 秒" in issue.fix


def test_every_issue_is_listed_with_its_channel():
    found = needs(
        plan_of(
            ("analog_input", "A"),
            ("analog_input", "B"),
            ("analog_output", "C"),
            ("pwm_output", "D"),
            ("pwm_output", "E"),
            ("digital_output", "F"),
            ("digital_input", "G"),
            ("digital_output", "G"),
        )
    )
    choices = {
        "B": Choice("AO0"),
        "C": Choice("AO0", OutputLimit(safe=9.0, rate=1.0)),
        "D": Choice("PWM0", PWM_LIMIT),
        "E": Choice("PWM0", PWM_LIMIT),
        "F": Choice("DO0"),
        "G": Choice("DO1", OutputLimit(safe=False)),
        "不再使用": Choice("沒有"),
    }
    issues = check(found, SimulatedDevice(), choices, -1)
    assert [(i.need and i.need.name, i.reason) for i in issues] == [
        (None, "命令的時限「-1」不合規定"),
        ("A", "還沒有選擇裝置的通道"),
        ("B", "需要類比輸入，但裝置的通道「AO0」是類比輸出"),
        ("C", "安全值不合規定：的值 9 V 超出範圍"),
        ("E", "和通道「D」使用裝置的同一支腳位「PWM0」"),
        ("F", "是輸出，但沒有設定限制"),
        ("G", "同時用於數位輸入、數位輸出"),
    ]
    with pytest.raises(SetupError) as caught:
        Connection(SimulatedDevice(), found, choices, command_timeout=-1)
    assert caught.value.issues == issues
    assert str(caught.value) == "\n\n".join(map(str, issues))
    assert "通道「F」：是輸出" in str(caught.value)
    (none,) = check((), SimulatedDevice(), {}, 0.5)
    assert "沒有硬體 I/O 模組" in none.reason


def test_check_agrees_with_connecting_and_running():
    """隨機的模型、裝置與選擇：檢查通過，若且唯若安全管理、連線與即時執行都接受。"""
    rng = random.Random(8)
    kinds = ("analog_input", "analog_output", "digital_input", "digital_output", "pwm_output")
    counts = {True: 0, False: 0}
    for _ in range(600):
        blocks = []
        for index in range(rng.randint(0, 3)):
            kind = rng.choice(kinds)
            name = f"N{index}" if rng.random() < 0.85 else "N0"
            params = {"period": rng.choice([0.125, 0.25, 0.5])}
            if kind.startswith("analog"):
                params["maximum"] = rng.choice([3.0, 5.0])
            blocks.append((kind, name, params))
        try:
            plan = plan_of(*blocks)
        except CompileError as error:
            assert "已經由模組" in str(error)  # 兩個輸出使用同一個通道，模型本身就有錯誤
            continue
        channels = []
        for index in range(6):
            kind, direction = rng.choice(
                [(ANALOG, IN), (ANALOG, OUT), (DIGITAL, IN), (DIGITAL, OUT), (PWM, OUT)]
            )
            limits = (0.0, rng.choice([3.3, 5.0, 5.0]), "V") if kind is ANALOG else ()
            pin = rng.choice(["", "", "p"])
            channels.append(ChannelSpec(f"C{index}", kind, direction, *limits, pin=pin))
        device = SimulatedDevice(channels=channels)
        found, choices = needs(plan), {}
        for need in found:
            usable = candidates(need, channels) if rng.random() < 0.9 else channels
            if not usable:
                continue
            limit = None
            if need.writes and rng.random() < 0.95:
                digital = need.points[0].wanted.kind is DIGITAL
                limit = OutputLimit(safe=False) if digital else OutputLimit(safe=0.0, rate=1.0)
            choices[need.name] = Choice(rng.choice(usable).name, limit)
        timeout = rng.choice([0.5, 1.0])

        def accepted():
            """不使用 apps.hardware，直接使用下層。"""
            if len(choices) < len(found):
                return False
            wiring = {name: choice.channel for name, choice in choices.items()}
            limits = {c.channel: c.limit for c in choices.values() if c.limit is not None}
            try:
                outputs = SafeOutputs(device, limits, command_timeout=timeout)
                realtime = RealTime(outputs, wiring)
                realtime.link(Simulation(plan, 0.125, "rk4"))
                device.connect(*wiring.values())
                device.close()
            except LabControlError:
                return False
            return True

        passed = check(found, device, choices, timeout) == ()
        assert passed == accepted(), (blocks, channels, choices, timeout)
        counts[passed] += 1
    assert min(counts.values()) > 100


# --- 連線 ---


def test_whole_cycle_with_the_real_clock(connect):
    device = SimulatedDevice()
    device.set_input("AI1", 4.0)
    plan = loop()
    connection = connect(device, plan)
    status = connection.status
    assert (status.device, status.simulated, status.verification) == (
        "模擬裝置",
        True,
        "模擬裝置",
    )
    assert (status.link, status.output) == (DeviceState.OPEN, OutputState.DISABLED)
    assert (status.busy, status.error, status.uncertain) == ("", None, False)
    assert device.output("PWM1") == 0.0
    realtime = connection.realtime(plan)
    with Execution(Simulation(plan, 0.01, "rk4"), realtime=realtime) as execution:
        execution.start()
        time.sleep(0.05)
        assert device.output("PWM1") == 0.0  # 還沒啟用
        connection.enable()
        until(lambda: device.output("PWM1") == pytest.approx(0.4))
        assert connection.status.output is OutputState.ENABLED
        assert not connection.status.uncertain
        connection.disable()
        assert connection.wait(LONG)
        assert device.output("PWM1") == 0.0
        assert connection.status.reason == "操作者關閉輸出"
        connection.enable()
        until(lambda: device.output("PWM1") == pytest.approx(0.4))
        connection.emergency_stop()
        assert connection.status.output is OutputState.STOPPED  # 立即生效
        until(lambda: device.output("PWM1") == 0.0)
        connection.enable()
        assert connection.wait(LONG)
        assert "緊急停止" in str(connection.status.error)
        connection.reset()
        assert connection.wait(LONG)
        assert connection.status.output is OutputState.DISABLED
        assert connection.status.error is None
        time.sleep(0.05)
        assert device.output("PWM1") == 0.0  # 解除不會恢復輸出
        assert execution.status.state is RunState.RUNNING
    connection.close()
    assert connection.wait(LONG)
    assert connection.status.link is DeviceState.CLOSED


def test_actions_do_not_wait_for_the_device(connect):
    device = Gate()
    connection = connect(device)
    device.hold = "write"
    begun = time.monotonic()
    connection.enable()
    assert device.entered.wait(LONG)
    connection.disable()
    connection.enable()
    assert connection.status.busy == "啟用輸出中"
    connection.emergency_stop()
    assert connection.status.output is OutputState.STOPPED
    assert time.monotonic() - begun < LONG / 4
    assert not connection.wait(0.01)
    before = len(device.log)
    device.release.set()
    assert connection.wait(LONG)
    until(lambda: not connection.status.uncertain)
    status = connection.status
    assert (status.output, status.link) == (OutputState.STOPPED, DeviceState.OPEN)
    assert all(entry == {"PWM1": 0.0} for entry in device.log[before:])


@pytest.mark.parametrize("cancel", ["emergency_stop", "disable", "close"])
def test_waiting_enable_is_cancelled(connect, monkeypatch, cancel):
    device = Gate()
    connection = connect(device)
    # 停用與關閉之後的結果相同，因此另外確認沒有短暫啟用。
    monkeypatch.setattr(connection.outputs, "enable", lambda: pytest.fail("不可啟用"))
    device.hold = "write"
    connection.disable()  # 停在這裡，讓之後的動作排隊
    assert device.entered.wait(LONG)
    connection.enable()
    getattr(connection, cancel)()
    device.release.set()
    assert connection.wait(LONG)
    states = {"emergency_stop": "STOPPED", "disable": "DISABLED", "close": "CLOSED"}
    assert connection.status.output is OutputState[states[cancel]]
    assert connection.status.error is None


def test_pressing_again_during_reset_keeps_the_stop(connect, monkeypatch):
    connection = connect(SimulatedDevice())
    connection.emergency_stop()
    reset = connection.outputs.reset
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert release.wait(LONG)
        reset()

    # _Job 在 reset() 呼叫時取得 outputs.reset，因此可以替換。
    monkeypatch.setattr(connection.outputs, "reset", slow)
    connection.reset()
    assert entered.wait(LONG)
    connection.emergency_stop()
    release.set()
    assert connection.wait(LONG)
    assert connection.status.output is OutputState.STOPPED


def test_stop_survives_reconnecting(connect):
    connection = connect(SimulatedDevice())
    connection.close()
    assert connection.wait(LONG)
    connection.emergency_stop()
    connection.connect()
    connection.enable()
    assert connection.wait(LONG)
    assert connection.status.output is OutputState.STOPPED
    assert connection.status.link is DeviceState.OPEN
    assert "緊急停止" in str(connection.status.error)


def test_unknown_output_is_reported_until_confirmed_again(connect):
    device = SimulatedDevice()
    connection = connect(device)
    connection.enable()
    assert connection.wait(LONG)
    connection.outputs.write({"PWM1": 0.7})
    device.unplug()
    connection.emergency_stop()
    until(lambda: connection.status.link is DeviceState.LOST)
    assert connection.status.uncertain and device.output("PWM1") == 0.7
    connection.close()
    assert connection.wait(LONG)
    assert isinstance(connection.status.error, UnsafeStateError)
    connection.connect()  # 還沒接回：錯誤改變，但仍要提醒輸出不明
    assert connection.wait(LONG)
    assert "找不到裝置" in str(connection.status.error)
    assert connection.status.uncertain
    device.plug()
    connection.connect()
    assert connection.wait(LONG)
    assert not connection.status.uncertain
    assert connection.status.output is OutputState.STOPPED


def test_error_disappears_when_the_next_action_begins(connect):
    device = Gate()
    connection = connect(device)
    connection.emergency_stop()
    connection.enable()
    assert connection.wait(LONG)
    assert connection.status.error is not None
    device.hold = "write"
    connection.disable()
    assert device.entered.wait(LONG)
    assert connection.status.busy == "關閉輸出中" and connection.status.error is None
    device.release.set()
    assert connection.wait(LONG)


def test_failed_connection_is_reported_and_can_be_repeated():
    device = SimulatedDevice(timeout=0.01)
    device.inject(FaultKind.TIMEOUT, Operation.CONNECT)
    connection = Connection(device, needs(loop()), CHOICES)
    assert not connection.status.uncertain  # 從來沒有連線
    connection.connect()
    assert connection.wait(LONG)
    assert "沒有回應" in str(connection.status.error)
    assert connection.status.link is DeviceState.CLOSED and not connection.status.uncertain
    connection.connect()
    assert connection.wait(LONG)
    assert connection.status.link is DeviceState.OPEN and connection.status.error is None
    connection.close()
    assert connection.wait(LONG)


def test_defective_driver_is_reported(connect, monkeypatch):
    device = SimulatedDevice()
    connection = connect(device)
    monkeypatch.setattr(device, "_write", lambda values: 1 / 0)
    connection.enable()
    assert connection.wait(LONG)
    assert isinstance(connection.status.error, ZeroDivisionError)
    assert connection.status.uncertain


def test_channels_added_after_connecting_are_refused(connect):
    connection = connect(SimulatedDevice())
    smaller = plan_of(("analog_input", "AI0"))
    connection.realtime(smaller).link(Simulation(smaller, 0.1, "rk4"))  # 移除的通道不影響
    with pytest.raises(SimulationError, match="沒有選用模型的通道「DI7」") as caught:
        connection.realtime(plan_of(("analog_input", "AI0"), ("digital_input", "DI7")))
    assert caught.value.block == "b1"


def test_no_thread_is_left_running(connect):
    def running():
        return [
            t for t in threading.enumerate() if t.name.startswith(("LabControl 裝置", "安全管理"))
        ]

    connection = connect(SimulatedDevice())
    until(lambda: len(running()) == 1)  # 只有安全管理的定期檢查
    connection.close()
    assert connection.wait(LONG)
    until(lambda: not running())


def test_command_timeout_defaults_to_the_suggestion():
    plan = loop(period=0.5)
    connection = Connection(SimulatedDevice(), needs(plan), CHOICES)
    assert connection.outputs.command_timeout == 1.5
    assert hardware.DEFAULT_TIMEOUT == 0.5


def test_missing_watchdog_is_reported_once_with_the_other_problems():
    class Real(SimulatedDevice):
        simulated = False

    found = needs(plan_of(("analog_input", "AI0"), ("pwm_output", "PWM0"), ("pwm_output", "PWM1")))
    choices = {
        "AI0": Choice("AI0"),
        "PWM0": Choice("PWM0", PWM_LIMIT),
        "PWM1": Choice("PWM1", OutputLimit(safe=2.0, rate=math.inf)),
    }
    first, *others = check(found, Real(), choices, 0.5)
    assert first.need is None and first.reason.startswith("裝置沒有看門狗")
    assert [issue.need.name for issue in others] == ["PWM1"] and "安全值" in others[0].reason
    with pytest.raises(SetupError, match="沒有看門狗"):
        Connection(Real(), found[:2], choices)
    assert check(found[:1], Real(), choices, 0.5) == ()
    device = Real()
    device.watchdog = Watchdog("測試用的韌體", 10.0, 0.25)
    connection = Connection(device, found[:2], choices, command_timeout=1.0)
    assert "約 1.25 秒後，由測試用的韌體" in connection.describe_watchdog()
