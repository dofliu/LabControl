"""硬體 I/O 模組：模擬值與裝置的切換、取樣時刻、範圍，以及和裝置連接前的檢查。

閉迴路的參考解以指數的精確離散化另外計算，不使用引擎。時間都使用假時鐘。
"""

import json
import math
import random

import numpy as np
import pytest
from test_realtime import FakeClock, Manual

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import dump_model
from labcontrol.core.spec import ParameterError
from labcontrol.engine.breakpoints import Breakpoint, Condition, Trigger
from labcontrol.engine.compiler import CompileError, compile_model, structure_problems
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import ChannelError, ChannelKind, ChannelSpec, Direction
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

LIBRARY = load_library()
LONG = 20.0  # 只用來避免測試卡住
# 二進位可以精確表示，假時鐘的計算沒有誤差。各項測試的週期都在 0.02 秒以內，較長的等待使用真實時鐘。
H = 1 / 1024
ANALOG, DIGITAL, PWM = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.PWM
SERVO, COUNTER = ChannelKind.SERVO, ChannelKind.COUNTER
IN, OUT = Direction.INPUT, Direction.OUTPUT
KINDS = {
    "analog_input": ("AI0", ANALOG, IN),
    "analog_output": ("AO0", ANALOG, OUT),
    "digital_input": ("DI0", DIGITAL, IN),
    "digital_output": ("DO0", DIGITAL, OUT),
    "pwm_output": ("PWM0", PWM, OUT),
    "servo_output": ("SERVO0", SERVO, OUT),
    "counter_input": ("CNT0", COUNTER, IN),
}


def one_block(kind, params=None, source=None, step=H):
    """來源 → I/O 模組 → 示波器。"""
    model = Model(LIBRARY)
    block = model.add(f"labcontrol.hardware.{kind}", "接點", {"period": step, **(params or {})})
    if source is not None:
        type_id, options = source
        model.connect((model.add(type_id, "來源", options), "y"), (block, "u"))
    model.connect((block, "y"), (model.add("labcontrol.output.scope", "示波器"), "u1"))
    return model


def run(model, stop, step=H, solver="rk4"):
    with Simulation(compile_model(model), step, solver) as simulation:
        simulation.run(stop)
    return simulation.result["示波器"]


# --- 模組 ---


@pytest.mark.parametrize("kind", KINDS)
def test_channel_follows_the_parameters(kind):
    name, channel_kind, direction = KINDS[kind]
    model = Model(LIBRARY)
    block = model.node(model.add(f"labcontrol.hardware.{kind}")).block
    limits = {
        ANALOG: (0, 5, "V"),
        DIGITAL: (None, None, None),
        PWM: (0, 1, "1"),
        SERVO: (0.001, 0.002, "s"),
        COUNTER: (-32768, 32767, "1"),
    }[channel_kind]
    given = limits if channel_kind in (ANALOG, SERVO, COUNTER) else ()
    spec = ChannelSpec(name, channel_kind, direction, *given)
    assert block.channel == spec
    assert (spec.minimum, spec.maximum, spec.unit) == limits
    assert block.spec.label == spec.label.replace("PWM", "PWM ")
    assert "尚未實機驗證" in block.spec.description
    assert not any(p.tunable for p in block.spec.params)
    changed = model.node(model.add(f"labcontrol.hardware.{kind}", params={"channel": "B_7"})).block
    assert changed.channel.name == "B_7"


@pytest.mark.parametrize(
    ("kind", "params", "message"),
    [
        ("analog_input", {"channel": "0A"}, "名稱不合規定"),
        ("digital_output", {"channel": ""}, "名稱不合規定"),
        ("pwm_output", {"channel": "腳位"}, "名稱不合規定"),
        ("analog_output", {"minimum": 5.0}, "範圍不合規定"),
        ("analog_input", {"minimum": 3.0, "maximum": 2.0}, "範圍不合規定"),
        ("servo_output", {"minimum": 0.0}, "範圍不合規定"),
        ("servo_output", {"minimum": 0.002}, "範圍不合規定"),
        ("analog_input", {"offset": 0.1}, "沒有小於"),
        ("digital_input", {"period": 0.0}, "超出範圍"),
        ("counter_input", {"bits": 49}, "超出範圍"),
        ("counter_input", {"bits": 7}, "超出範圍"),
        ("counter_input", {"range": "turn"}, "turn"),
    ],
)
def test_bad_parameters_name_the_block(kind, params, message):
    model = Model(LIBRARY)
    with pytest.raises(ParameterError, match=message) as caught:
        model.add(f"labcontrol.hardware.{kind}", "接點", params)
    assert caught.value.block == "接點"


@pytest.mark.parametrize(
    ("kind", "params", "low", "high"),
    [
        ("analog_input", {"minimum": -1.0, "maximum": 0.5}, -1.0, 0.5),
        ("analog_output", {"minimum": -1.0, "maximum": 0.5}, -1.0, 0.5),
        ("pwm_output", {}, 0.0, 1.0),
        ("servo_output", {"minimum": 0.25, "maximum": 1.5}, 0.25, 1.5),
    ],
)
def test_simulation_samples_holds_and_limits(kind, params, low, high):
    params = {**params, "period": 4 * H, "offset": H}
    source = ("labcontrol.sources.sine", {"amplitude": 2.0, "frequency": 48.0})
    record = run(one_block(kind, params, source), 64 * H)
    k = np.arange(65)
    sampled = np.where(k % 4 == 1, k, -1)
    held = np.maximum.accumulate(sampled).clip(0)  # 第一次取樣之前是時刻 0 的值
    wave = 2 * np.sin(2 * math.pi * 48 * held * H)
    # 示波器跟隨離散的來源，只在取樣時刻記錄。
    at = np.rint(record.time / H).astype(int)
    assert set(at) >= set(k[k % 4 == 1])
    np.testing.assert_allclose(record.values, wave.clip(low, high)[at], atol=1e-13)


@pytest.mark.parametrize(
    ("command", "sent"),
    [(0.0, 0.0), (-0.0, 0.0), (1e-9, 0.001), (-1.0, 0.001), (0.0015, 0.0015), (1.0, 0.002)],
)
def test_servo_output_keeps_zero_as_no_pulses(command, sent):
    record = run(
        one_block("servo_output", {}, ("labcontrol.sources.constant", {"value": command})), H
    )
    assert set(record.values) == {sent}


@pytest.mark.parametrize("kind", ["digital_input", "digital_output"])
def test_digital_samples(kind):
    model = one_block(kind, {"period": 3 * H})
    ramp = model.add("labcontrol.sources.ramp", "斜坡")
    limit = model.add("labcontrol.sources.constant", "門檻", {"value": 7.5 * H})
    compare = model.add("labcontrol.logic.compare", "比較", {"operator": ">"})
    model.connect((ramp, "y"), (compare, "u1"))
    model.connect((limit, "y"), (compare, "u2"))
    model.connect((compare, "y"), ("b1", "u"))
    record = run(model, 12 * H)
    assert list(record.values) == [False, False, False, True, True]
    assert record.values.dtype == bool


@pytest.mark.parametrize(
    ("kind", "params", "expected"),
    [
        ("analog_input", {}, 0.0),
        ("analog_input", {"minimum": 1.0}, 1.0),
        ("digital_input", {}, False),
        ("counter_input", {}, 0.0),
    ],
)
def test_input_without_a_simulated_value(kind, params, expected):
    model = one_block(kind, params)
    assert model.check().problems == ()
    assert set(run(model, 4 * H).values) == {expected}


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "kind", ["analog_input", "analog_output", "pwm_output", "servo_output", "counter_input"]
)
def test_values_that_are_not_finite_are_not_hidden(kind, bad):
    model = Model(LIBRARY)
    block = model.node(model.add(f"labcontrol.hardware.{kind}")).block
    (value,) = block.outputs(0.0, (np.float64(bad),), None, None)
    assert value == bad or math.isnan(bad) and math.isnan(value)


def test_outputs_cannot_share_a_channel_but_inputs_can():
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "常數")
    for name in ("甲", "乙"):
        output = model.add("labcontrol.hardware.analog_output", name)
        model.connect((source, "y"), (output, "u"))
        model.add("labcontrol.hardware.analog_input", f"{name}讀")
    with pytest.raises(CompileError, match="輸出通道「AO0」已經由模組「甲」使用"):
        compile_model(model)
    assert [p.block_id for p in structure_problems(model)] == [output]
    # 種類不同但名稱相同，也是同一個通道。
    model.set_params(output, {"channel": "PWM0"})
    compile_model(model)
    pwm = model.add("labcontrol.hardware.pwm_output", "丙")
    model.connect((source, "y"), (pwm, "u"))
    with pytest.raises(CompileError, match="輸出通道「PWM0」已經由模組「乙」使用"):
        compile_model(model)


def test_model_file_only_holds_the_logical_channel():
    text = dump_model(one_block("analog_output", source=("labcontrol.sources.ramp", {})))
    (saved,) = (b for b in json.loads(text)["blocks"] if b["name"] == "接點")
    assert set(saved["params"]) <= {"channel", "minimum", "maximum", "period", "offset"}


# --- 和裝置交換資料 ---


class Plant(SimulatedDevice):
    """裝置外接的一階系統 tau·x' = gain·v - x，v 是輸出；依裝置的時鐘以解析解前進。"""

    def __init__(self, clock, tau, gain, **options):
        super().__init__(clock=clock, sleep=clock.sleep, **options)
        self.tau, self.gain = tau, gain
        self.x, self.v, self.at = 0.0, 0.0, clock()

    def _move(self):
        now = self._clock()
        a = math.exp(-(now - self.at) / self.tau)
        self.x, self.at = a * self.x + (1 - a) * self.gain * self.v, now

    def _read(self, channels):
        self._move()
        self.set_input("AI0", self.x)
        return super()._read(channels)

    def _write(self, values):
        super()._write(values)
        self._move()
        (self.v,) = values.values()


def loop(kind, tau, gain, period, step):
    """比例控制器與一階受控體；直流馬達轉速（PWM）與電路電壓（類比）都是這種形式。"""
    model = Model(LIBRARY)
    target = model.add("labcontrol.sources.constant", "目標", {"value": 1.5})
    error = model.add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    control = model.add("labcontrol.math.gain", "比例", {"gain": 1.7})
    output = model.add(f"labcontrol.hardware.{kind}", "致動", {"period": period})
    plant = model.add(
        "labcontrol.continuous.transfer_function",
        "受控體",
        {"numerator": [gain], "denominator": [tau, 1]},
    )
    sensor = model.add("labcontrol.hardware.analog_input", "量測", {"period": period})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    for source, port in [
        (target, (error, "u1")),
        (sensor, (error, "u2")),
        (error, (control, "u")),
        (control, (output, "u")),
        (output, (plant, "u")),
        (plant, (sensor, "u")),
        (sensor, (scope, "u1")),
        (output, (scope, "u2")),
    ]:
        model.connect((source, "y"), port)
    return Simulation(compile_model(model), step)


def exact_loop(tau, gain, period, count, high):
    a = math.exp(-period / tau)
    x, readings, commands = 0.0, [], []
    for _ in range(count):
        v = min(max(1.7 * (1.5 - x), 0.0), high)
        readings.append(x)
        commands.append(v)
        x = a * x + (1 - a) * gain * v
    return readings, commands


@pytest.mark.parametrize(
    ("kind", "tau", "model_gain", "real_gain"),
    [("pwm_output", 0.1, 2.0, 1.6), ("analog_output", 0.2, 1.0, 1.2)],
)
def test_same_model_runs_in_simulation_and_on_a_device(kind, tau, model_gain, real_gain):
    """模擬時使用模型中的受控體，連接裝置時使用裝置外接的系統，都和解析解比對。"""
    period, step, stop = 16 * H, H, 0.5
    count, high = 33, 1.0 if kind == "pwm_output" else 5.0

    def close(record, gain):
        readings, commands = exact_loop(tau, gain, period, count, high)
        assert len(record.time) == count
        np.testing.assert_allclose(record.series[0].values, readings, atol=1e-9)
        np.testing.assert_allclose(record.series[1].values, commands, atol=1e-9)

    with loop(kind, tau, model_gain, period, step) as simulation:
        simulation.run(stop)
    close(simulation.result["示波器"], model_gain)

    # 時間照常進行，但沒有裝置：仍使用模擬值。
    clock = FakeClock()
    simulation = loop(kind, tau, model_gain, period, step)
    with Execution(
        simulation, stop, realtime=RealTime(clock=clock, sleep=clock.sleep)
    ) as execution:
        execution.start()
        assert execution.wait(LONG)
        timing = execution.status.timing
    close(simulation.result["示波器"], model_gain)
    assert (timing.period, timing.cycles) == (period, count)

    clock = FakeClock()
    device = Plant(clock, tau, real_gain)
    name = KINDS[kind][0]
    outputs = Manual(device, {name: OutputLimit(0.0, rate=math.inf)}, clock=clock)
    simulation = loop(kind, tau, model_gain, period, step)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    execution = Execution(simulation, stop, realtime=realtime)
    assert realtime.inputs(simulation.plan) == ("AI0",)
    with outputs:
        outputs.connect("AI0")
        outputs.enable()
        with execution:
            execution.start()
            assert execution.wait(LONG)
            assert execution.status.state is RunState.FINISHED, execution.status.error
        assert device.output(name) == 0.0
    close(simulation.result["示波器"], real_gain)


class Logged(SimulatedDevice):
    def __init__(self, clock, **options):
        super().__init__(clock=clock, sleep=clock.sleep, timeout=0.25, **options)
        self.log = []

    def _read(self, channels):
        self.log.append(("讀", self._clock(), {c.name for c in channels}))
        return super()._read(channels)

    def _write(self, values):
        self.log.append(("寫", self._clock(), set(values)))
        super()._write(values)


@pytest.mark.parametrize("seed", range(12))
def test_each_channel_is_used_only_at_its_own_sample_times(seed):
    """隨機的週期與偏移；讀寫的時刻和逐一列舉的結果相同，各步之間不通訊。"""
    pick = random.Random(seed)
    clock = FakeClock()
    device = Logged(clock)
    limits = {n: OutputLimit(0.0, rate=math.inf) for n in ("AO0", "AO1", "PWM0")}
    outputs = Manual(device, limits, clock=clock)
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "常數", {"value": 0.5})
    rates = {}
    for name in ("AI0", "AI1", "AO0", "AO1", "PWM0"):
        unit = pick.choice([1, 2, 3])
        period = unit * pick.randint(1, 5)
        rates[name] = period, unit * pick.randrange(period // unit)
        kind = {"AI": "analog_input", "AO": "analog_output", "PW": "pwm_output"}[name[:2]]
        params = {"channel": name, "period": period * H, "offset": rates[name][1] * H}
        block = model.add(f"labcontrol.hardware.{kind}", name, params)
        model.connect((source, "y"), (block, "u"))
    simulation = Simulation(compile_model(model), H)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    with outputs, Execution(simulation, 60 * H, realtime=realtime) as execution:
        outputs.connect(*realtime.inputs(simulation.plan))
        outputs.enable()
        device.log.clear()
        begin = clock()
        execution.start()
        assert execution.wait(LONG)
        assert execution.status.state is RunState.FINISHED, execution.status.error
        timing = execution.status.timing
        log = device.log[:-1]  # 最後一次是結束後的安全值
    expected = []
    for k in range(61):
        due = {n for n, (period, offset) in rates.items() if k % period == offset}
        reads = {"AI0", "AI1"} if k == 0 else {n for n in due if n.startswith("AI")}
        writes = {n for n in due if not n.startswith("AI")}
        expected += [("讀", begin + k * H, reads)] if reads else []
        expected += [("寫", begin + k * H, writes)] if writes else []
    assert log == expected
    grid = math.gcd(*(x for rate in rates.values() for x in rate))
    assert (timing.period, timing.cycles) == (grid * H, 60 // grid + 1)


def rig(period, step, *, latency=0.0, stop=None):
    """斜坡 → AO0，並讀取 AI0。"""
    clock = FakeClock()
    device = Logged(clock, latency=latency)
    outputs = Manual(device, {"AO0": OutputLimit(0.0, rate=math.inf)}, clock=clock)
    model = Model(LIBRARY)
    ramp = model.add("labcontrol.sources.ramp", "斜坡")
    output = model.add("labcontrol.hardware.analog_output", "輸出", {"period": period})
    model.connect((ramp, "y"), (output, "u"))
    model.add("labcontrol.hardware.analog_input", "輸入", {"period": period})
    simulation = Simulation(compile_model(model), step)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    execution = Execution(simulation, stop, realtime=realtime)
    outputs.connect("AI0")
    outputs.enable()
    device.log.clear()
    return clock, device, outputs, execution


def test_step_can_be_shorter_than_the_communication():
    """每次通訊 2.5 個步長；以前每一步都通訊，會一直逾時。"""
    clock, device, outputs, execution = rig(16 * H, H, latency=2.5 * H, stop=160 * H)
    begin = clock()
    with outputs, execution:
        execution.start()
        assert execution.wait(LONG)
        timing = execution.status.timing
    assert (timing.cycles, timing.overruns, timing.skipped, timing.jitter) == (11, 0, 0, 0)
    assert timing.mean_work == 5 * H
    assert [t - begin for kind, t, _ in device.log if kind == "讀"] == [
        16 * H * k for k in range(11)
    ]


def test_work_between_the_samples_is_measured():
    """每一步的計算花 0.5 個步長，其中一步特別久；一個週期 8 步。"""
    clock, device, outputs, execution = rig(8 * H, H, stop=47 * H)
    simulation = execution.simulation
    advance = simulation.advance

    def slow():
        clock.now += 6 * H if simulation.step_count == 18 else H / 2
        advance()

    simulation.advance = slow
    with outputs, execution:
        execution.start()
        assert execution.wait(LONG)
        timing = execution.status.timing
    # 時刻 0 只算 7 步；第三個週期是 7 步各 0.5 加上 6，超過週期 8。
    assert timing.max_work == 9.5 * H
    assert timing.mean_work == pytest.approx((3.5 + 4 * 4 + 9.5) / 6 * H)
    assert (timing.cycles, timing.overruns, timing.skipped) == (6, 1, 0)


@pytest.mark.parametrize("type_id", ["discrete.unit_delay", "discrete.zero_order_hold"])
def test_supplied_value_replaces_the_connection_everywhere(type_id):
    """單位延遲在更新狀態時才使用輸入，零階保持在計算輸出時使用。"""
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "常數", {"value": 1.0})
    block = model.add(f"labcontrol.{type_id}", "模組", {"period": H})
    model.connect((source, "y"), (block, "u"))
    simulation = Simulation(compile_model(model), H)
    supply = simulation.supply(block, "u")
    seen = []
    supply(np.float64(5.0))
    with simulation:
        simulation.start()
        for value in (6.0, 7.0, 8.0):
            supply(np.float64(value))
            simulation.advance()
            seen.append(simulation.signals[1])
    assert seen == [6.0, 7.0, 8.0]
    assert simulation.plan.signals[1].ref.block_id == block


def test_late_cycle_skips_whole_cycles():
    clock, device, outputs, execution = rig(4 * H, H, stop=40 * H)
    normal, reads = Logged._read, []

    def slow(self, channels):
        reads.append(clock())
        if len(reads) == 4:
            clock.now += 9 * H  # 超過兩個週期
        return normal(self, channels)

    device._read = slow.__get__(device)
    begin = clock()
    with outputs, execution:
        execution.start()
        assert execution.wait(LONG)
        timing = execution.status.timing
    ticks = [(t - begin) / H for t in reads]
    # 第 3 個週期在 12 開始、21 完成；第 5 個已經過去不到半個週期，因此稍晚開始。
    assert ticks == [0, 4, 8, 12, 21, 24, 28, 32, 36, 40, 44]
    assert (timing.overruns, timing.skipped, timing.lag) == (1, 1, 4 * H)


def test_time_between_samples_is_calculated_without_waiting_and_can_be_stopped():
    clock, device, outputs, execution = rig(8 * H, H)
    index = 0  # 斜坡
    execution.set_breakpoints({"a": Breakpoint(index, Condition(Trigger.AT_LEAST, 11 * H))})
    begin = clock()
    with outputs, execution:
        execution.start()
        assert execution.wait(LONG)
        status = execution.status
        # 停在兩次取樣之間的那一步，並且已停用輸出。
        assert (status.state, status.time, status.hits) == (RunState.PAUSED, 11 * H, ("a",))
        assert clock() == begin + 8 * H
        assert outputs.state is OutputState.DISABLED and device.output("AO0") == 0.0
        device.log.clear()
        for k in range(12, 18):  # 單步跨過取樣時刻 16：讀取，但不送出
            execution.step()
            assert execution.wait(LONG)
            assert execution.status.time == k * H
        assert [kind for kind, *_ in device.log] == ["讀"]
        device.log.clear()
        execution.set_breakpoints({"b": Breakpoint(index, Condition(Trigger.AT_LEAST, 33 * H))})
        execution.resume()
        assert execution.wait(LONG)
        reads = [t - begin for kind, t, _ in device.log if kind == "讀"]
        assert reads == [16 * H, 24 * H]  # 模擬時刻 24 與 32；和暫停前的週期相隔 8
        timing = execution.status.timing
        assert (timing.cycles, timing.overruns, timing.skipped) == (4, 0, 0)


def test_restart_reads_again_instead_of_using_old_values():
    clock, device, outputs, execution = rig(4 * H, H, stop=8 * H)
    position = next(
        i for i, s in enumerate(execution.simulation.plan.signals) if s.port.label == "讀值"
    )
    with outputs, execution:
        for value in (1.0, 2.0):
            device.set_input("AI0", value)
            execution.start(paused=True)
            assert execution.wait(LONG)
            assert execution.latest[1][position] == value
            assert execution.stop(LONG)


def test_reading_beyond_the_range_of_the_block_stops_at_the_limit():
    clock = FakeClock()
    device = SimulatedDevice(clock=clock, sleep=clock.sleep)
    device.set_input("AI0", 4.0)
    outputs = Manual(device, {}, clock=clock)
    simulation = Simulation(compile_model(one_block("analog_input", {"maximum": 3.3})), H)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    with outputs, Execution(simulation, 4 * H, realtime=realtime) as execution:
        outputs.connect("AI0")
        execution.start()
        assert execution.wait(LONG)
    assert set(simulation.result["示波器"].values) == {3.3}


def test_command_that_is_not_finite_stops_the_run():
    model = one_block("analog_output")
    ramp = model.add("labcontrol.sources.ramp", "斜坡", {"initial_value": 1.0, "slope": -8.0})
    log = model.add("labcontrol.math.function", "對數", {"function": "log"})
    model.connect((ramp, "y"), (log, "u"))
    model.connect((log, "y"), ("b1", "u"))
    clock = FakeClock()
    device = SimulatedDevice(clock=clock, sleep=clock.sleep)
    outputs = Manual(device, {"AO0": OutputLimit(0.5, rate=math.inf)}, clock=clock)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    simulation = Simulation(compile_model(model), H)
    with outputs, Execution(simulation, 2, realtime=realtime) as execution:
        outputs.connect()
        outputs.enable()
        execution.start()
        assert execution.wait(LONG)
        status = execution.status
        assert status.state is RunState.FAILED and status.time == 0.125
        assert isinstance(status.error, ChannelError)
        assert device.output("AO0") == 0.5 and outputs.state is OutputState.DISABLED


# --- 連接前的檢查 ---

CHANNELS = (
    ChannelSpec("A0", ANALOG, IN, 0, 5, "V"),
    ChannelSpec("A1", ANALOG, IN, 0.004, 0.02, "A"),
    ChannelSpec("DAC", ANALOG, OUT, 0, 3.3, "V"),
    ChannelSpec("DAC2", ANALOG, OUT, 0, 5, "V"),
    ChannelSpec("D3", PWM, OUT),
    ChannelSpec("D4", DIGITAL, OUT),
)
LIMITS = {"DAC": OutputLimit(0, rate=1), "D3": OutputLimit(0, rate=1), "D4": OutputLimit(False)}


@pytest.mark.parametrize(
    ("kind", "params", "wiring", "message"),
    [
        ("analog_input", {}, {}, "裝置沒有通道「AI0」"),
        ("analog_input", {}, {"AI0": "DAC"}, "需要類比輸入，但裝置的通道「DAC」是類比輸出"),
        ("analog_output", {}, {"AO0": "D3"}, "需要類比輸出，但裝置的通道「D3」是PWM輸出"),
        ("analog_input", {}, {"AI0": "A1"}, "單位是 V，但裝置的通道「A1」是 A"),
        ("analog_output", {}, {"AO0": "DAC"}, "範圍 0 到 5 V 超出裝置通道「DAC」的 0 到 3.3 V"),
        ("analog_input", {"minimum": -1.0}, {"AI0": "A0"}, "範圍 -1 到 5 V 超出"),
        ("analog_output", {}, {"AO0": "DAC2"}, "「DAC2」沒有設定限制"),
        ("pwm_output", {}, {"PWM0": "D3", "AI7": "A0"}, "模型沒有使用通道「AI7」"),
        ("pwm_output", {"period": 0.26}, {"PWM0": "D3"}, "命令的時限 0.5"),
    ],
)
def test_wrong_wiring_is_found_before_starting(kind, params, wiring, message):
    outputs = SafeOutputs(SimulatedDevice(channels=CHANNELS), LIMITS)
    model = one_block(kind, {"period": 0.1, **params})
    if KINDS[kind][2] is OUT:
        model.connect((model.add("labcontrol.sources.ramp", "斜坡"), "y"), ("b1", "u"))
    simulation = Simulation(compile_model(model), "0.01")
    with pytest.raises(SimulationError, match=message):
        Execution(simulation, realtime=RealTime(outputs, wiring))
    # 沒有接上裝置時不受影響，仍可使用模擬值。
    Execution(simulation, realtime=RealTime())


def test_two_outputs_cannot_be_wired_to_one_channel():
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.ramp", "斜坡")
    for name in ("PWM0", "PWM1"):
        block = model.add("labcontrol.hardware.pwm_output", name, {"channel": name})
        model.connect((source, "y"), (block, "u"))
    simulation = Simulation(compile_model(model), "0.1")
    outputs = SafeOutputs(SimulatedDevice(channels=CHANNELS), LIMITS)
    with pytest.raises(SimulationError, match="和模組「PWM0」使用裝置的同一個輸出通道「D3」"):
        Execution(simulation, realtime=RealTime(outputs, {"PWM0": "D3", "PWM1": "D3"}))


def test_a_device_needs_hardware_blocks():
    model = Model(LIBRARY)
    model.add("labcontrol.sources.ramp", "斜坡")
    outputs = SafeOutputs(SimulatedDevice(), {})
    with pytest.raises(SimulationError, match="沒有硬體 I/O 模組"):
        Execution(Simulation(compile_model(model), "0.1"), realtime=RealTime(outputs))


def test_longest_sample_period_is_half_the_command_timeout():
    outputs = SafeOutputs(SimulatedDevice(), {"PWM0": OutputLimit(0, rate=1)})
    model = one_block("pwm_output", {"period": 0.25}, ("labcontrol.sources.ramp", {}))
    Execution(Simulation(compile_model(model), "0.01"), realtime=RealTime(outputs))
    # 輸入沒有命令的時限。
    slow = one_block("analog_input", {"period": 2.0})
    Execution(Simulation(compile_model(slow), "0.01"), realtime=RealTime(outputs))


def test_hardware_blocks_inside_a_subsystem_are_connected():
    clock = FakeClock()
    device = SimulatedDevice(clock=clock, sleep=clock.sleep)
    device.set_input("AI0", 2.5)
    outputs = Manual(device, {}, clock=clock)
    model, inner = Model(LIBRARY), Model(LIBRARY)
    reader = inner.add("labcontrol.hardware.analog_input", "輸入", {"period": H})
    port = inner.add("labcontrol.subsystem.output", "出")
    inner.connect((reader, "y"), (port, "u"))
    outer = model.add_subsystem(inner, "子系統")
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((outer, port), (scope, "u1"))
    simulation = Simulation(compile_model(model), H)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    with outputs, Execution(simulation, 4 * H, realtime=realtime) as execution:
        outputs.connect(*realtime.inputs(simulation.plan))
        execution.start()
        assert execution.wait(LONG)
    assert set(simulation.result["示波器"].values) == {2.5}
