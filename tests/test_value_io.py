"""數值輸入與數值輸出：單位的選擇、上下限的換算、單位檢查，以及和裝置連接。

閉迴路的參考解以指數的精確離散化另外計算，不使用引擎。
"""

import math

import numpy as np
import pytest
from test_hardware import LONG, H, run
from test_realtime import FakeClock, Manual

from labcontrol.apps.hardware import (
    Choice,
    check,
    needs,
    propose,
    simulated_channels,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity, Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import GENERIC_CHANNELS, SimulatedDevice

LIBRARY = load_library()
ANALOG, IN, OUT = ChannelKind.ANALOG, Direction.INPUT, Direction.OUTPUT
KINDS = {"value_input": ("IN0", IN), "value_output": ("OUT0", OUT)}
ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE


def make(kind, **params):
    model = Model(LIBRARY)
    return model.node(model.add(f"labcontrol.hardware.{kind}", "接點", params)).block


# --- 單位與上下限 ---


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("unit", "low", "high", "channel", "temperature"),
    [
        ("1", 0, 65535, (0, 65535, "1"), None),
        ("K", Quantity(-40, "degC"), Quantity(212, "degF"), (233.15, 373.15, "K"), ABSOLUTE),
        ("K", 250, 400, (250, 400, "K"), ABSOLUTE),
        ("delta_degC", -5, Quantity(9, "delta_degF"), (-5, 5, "K"), DIFFERENCE),
        ("Pa", Quantity(-1, "bar"), Quantity(0.6, "MPa"), (-1e5, 6e5, "Pa"), None),
        (" rad/s ", 0, Quantity(3000, "rpm"), (0, 100 * math.pi, "rad/s"), None),
        ("m**3/s", 0, Quantity(6, "L/min"), (0, 1e-4, "m**3/s"), None),
        ("Ω", 0, Quantity(1, "kohm"), (0, 1000, "Ω"), None),
    ],
)
def test_unit_and_limits(kind, unit, low, high, channel, temperature):
    """換算後的上下限和手算比對；兩個埠與通道使用相同的單位。"""
    block = make(kind, unit=unit, minimum=low, maximum=high)
    name, direction = KINDS[kind]
    found = block.channel
    assert (found.name, found.kind, found.direction) == (name, ANALOG, direction)
    assert (found.minimum, found.maximum) == pytest.approx(channel[:2], rel=1e-12)
    assert found.unit == channel[2]
    found.check_units()
    for port in (*block.input_ports, *block.output_ports):
        assert (port.unit, port.temperature) == (channel[2], temperature)
    assert block.input_ports[0].required is (direction is OUT)
    assert "尚未實機驗證" in block.spec.description


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"unit": "degC"}, "不是 SI 單位\n修正方式：改填 K；上下限仍然可以用「degC」填寫"),
        ({"unit": "bar"}, "不是 SI 單位\n修正方式：改填 Pa；"),
        ({"unit": "rpm"}, "不是 SI 單位\n修正方式：改填 rad/s；"),
        ({"unit": "%"}, "不是 SI 單位\n修正方式：改填 1；"),
        ({"unit": "delta_degF"}, "不是 SI 單位\n修正方式：改填 delta_degC；"),
        ({"unit": "dB"}, "不支援對數單位"),
        ({"unit": "  "}, "單位是空白的"),
        ({"unit": "溫度"}, "無法辨識單位「溫度」"),
        ({"unit": "9**9**9"}, "太長或次方太複雜"),
        ({"unit": 1}, "型別不符"),
        ({"unit": "K", "minimum": -1}, "-1 K 低於絕對零度"),
        ({"minimum": 1.0}, "範圍不合規定"),
        ({"minimum": 3.0, "maximum": 2.0}, "範圍不合規定"),
        ({"maximum": math.inf}, "不是有限的數值"),
        ({"channel": "40001"}, "名稱不合規定"),
    ],
)
def test_bad_parameters_are_explained(kind, params, message):
    with pytest.raises(ParameterError) as caught:
        make(kind, **params)
    assert caught.value.block == "接點"
    assert message in str(caught.value)


def test_the_suggested_unit_is_accepted():
    """錯誤訊息建議的單位可以直接使用，而且原本的單位仍可填寫上下限。"""
    for text in ("degC", "degF", "bar", "rpm", "%", "delta_degF", "mL/min", "g", "kohm", "deg"):
        with pytest.raises(ParameterError) as caught:
            make("value_input", unit=text)
        wanted = caught.value.fix.removeprefix("改填 ").split("；")[0]
        block = make("value_input", unit=wanted, minimum=Quantity(1, text), maximum=1e6)
        assert block.channel.maximum == 1e6


def warnings_of(unit, low, high, source=None):
    model = Model(LIBRARY)
    block = model.add(
        "labcontrol.hardware.value_output",
        "接點",
        {"unit": unit, "minimum": low, "maximum": high},
    )
    value = model.add("labcontrol.sources.constant", "來源", {"value": source or 1.0})
    model.connect((value, "y"), (block, "u"))
    model.connect((block, "y"), (model.add("labcontrol.output.terminator"), "u"))
    found = [p for p in model.check().problems if p.severity is not Severity.HINT]
    assert all(p.severity is Severity.WARNING for p in found)
    return [str(p.error) for p in found]


@pytest.mark.parametrize(
    ("unit", "low", "high", "source", "expected"),
    [
        ("K", Quantity(20, "degC"), Quantity(80, "degC"), Quantity(50, "degC"), None),
        ("Pa", 0, Quantity(6, "bar"), Quantity(2, "bar"), None),
        ("delta_degC", -5, 5, Quantity(1, "delta_degC"), None),
        ("1", 0, 1, None, None),
        # 上下限的單位和選擇的單位不同
        ("K", Quantity(1, "bar"), Quantity(2, "bar"), None, "「Pa」"),
        ("Pa", 0, Quantity(80, "degC"), None, "「K」（溫度）"),
        ("1", 0, Quantity(6, "bar"), None, "「Pa」"),
        ("delta_degC", 0, Quantity(80, "degC"), None, "（溫差）"),
        # 一個填 °C，另一個只填數字
        ("K", 20, Quantity(80, "degC"), None, "只填數字，會視為 K"),
        # 接入的訊號
        ("K", 250, 400, Quantity(2, "bar"), "「Pa」"),
        ("K", 250, 400, Quantity(2, "delta_degC"), "（溫差）"),
        ("Pa", 0, 1e5, Quantity(2, "V"), "「V」"),
    ],
)
def test_units_are_checked(unit, low, high, source, expected):
    found = warnings_of(unit, low, high, source)
    if expected is None:
        assert found == []
    else:
        assert found and any(expected in text for text in found), found


def test_the_unit_reaches_the_following_blocks():
    model = Model(LIBRARY)
    params = {"unit": "Pa", "maximum": 400, "period": H}
    read = model.add("labcontrol.hardware.value_input", "量測", params)
    gain = model.add("labcontrol.math.gain", "面積", {"gain": Quantity(2, "m**2")})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    model.connect((read, "y"), (gain, "u"))
    model.connect((read, "y"), (scope, "u1"))
    model.connect((gain, "y"), (scope, "u2"))
    assert [s.unit for s in run(model, 4 * H).series] == ["Pa", "N"]


# --- 模擬與裝置 ---


class Plant(SimulatedDevice):
    """裝置外接的一階系統 tau·x' = gain·v + rest - x；依裝置的時鐘以解析解前進。"""

    def __init__(self, clock, channels, tau, gain, rest):
        super().__init__(channels=channels, clock=clock, sleep=clock.sleep)
        self.tau, self.gain, self.rest = tau, gain, rest
        self.x, self.v, self.at = rest, 0.0, clock()

    def _move(self):
        now = self._clock()
        a = math.exp(-(now - self.at) / self.tau)
        self.x, self.at = a * self.x + (1 - a) * (self.gain * self.v + self.rest), now

    def _read(self, channels):
        self._move()
        self.set_input("SENSOR", self.x)
        return super()._read(channels)

    def _write(self, values):
        super()._write(values)
        self._move()
        (self.v,) = values.values()


# 各種量：輸入與輸出的單位、上下限、靜止時的值、目標、比例、時間常數、受控體的增益
CASES = {
    # 加熱塊：溫度（絕對溫度）與加熱功率
    "溫度": ("K", (250.0, 400.0), "W", (0.0, 40.0), 293.15, 333.15, 2.0, 0.2, 1.5),
    # 儲氣桶：壓力與閥的開度（沒有單位）
    "壓力": ("Pa", (0.0, 1e6), "1", (0.0, 1.0), 0.0, 3e5, 4e-6, 0.1, 5e5),
    # 變頻器的暫存器：沒有單位的讀值與轉速設定
    "暫存器": ("1", (0.0, 65535.0), "rad/s", (0.0, 300.0), 0.0, 2000.0, 0.3, 0.15, 20.0),
}
PERIOD, COUNT = 16 * H, 33


def loop(case, scale=1.0):
    """目標 → 比例 → 數值輸出 → 一階受控體 → 數值輸入；``scale`` 改變模型中受控體的增益。"""
    read, (low, high), write, (small, large), rest, target, ratio, tau, gain = CASES[case]
    model = Model(LIBRARY)
    add = model.add
    goal = add("labcontrol.sources.constant", "目標", {"value": target})
    error = add("labcontrol.math.sum", "誤差", {"signs": "+-"})
    control = add("labcontrol.math.gain", "比例", {"gain": ratio})
    limits = {"unit": write, "minimum": small, "maximum": large, "period": PERIOD}
    output = add("labcontrol.hardware.value_output", "致動", {"channel": "DRIVE", **limits})
    plant = add(
        "labcontrol.continuous.transfer_function",
        "受控體",
        {"numerator": [gain * scale], "denominator": [tau, 1]},
    )
    base = add("labcontrol.sources.constant", "靜止值", {"value": rest})
    total = add("labcontrol.math.sum", "物理量", {"signs": "++"})
    limits = {"unit": read, "minimum": low, "maximum": high, "period": PERIOD}
    sensor = add("labcontrol.hardware.value_input", "量測", {"channel": "SENSOR", **limits})
    scope = add("labcontrol.output.scope", "示波器", {"inputs": 2})
    for source, port in [
        (goal, (error, "u1")),
        (sensor, (error, "u2")),
        (error, (control, "u")),
        (control, (output, "u")),
        (output, (plant, "u")),
        (plant, (total, "u1")),
        (base, (total, "u2")),
        (total, (sensor, "u")),
        (sensor, (scope, "u1")),
        (output, (scope, "u2")),
    ]:
        model.connect((source, "y"), port)
    return model


def exact(case):
    _, _, _, (small, large), rest, target, ratio, tau, gain = CASES[case]
    a = math.exp(-PERIOD / tau)
    x, readings, commands = rest, [], []
    for _ in range(COUNT):
        v = min(max(ratio * (target - x), small), large)
        readings.append(x)
        commands.append(v)
        x = a * x + (1 - a) * (gain * v + rest)
    return np.array(readings), np.array(commands)


@pytest.mark.parametrize("case", CASES)
def test_simulation_and_device_give_the_same_result(case):
    """存檔再載入的模型以模擬值執行，再接到外接相同系統的模擬裝置，都和解析解比對。"""
    read, _, write, _, rest, _, _, tau, gain = CASES[case]
    readings, commands = exact(case)
    assert np.ptp(readings) > 0 and len(set(commands)) > 5

    def close(record):
        assert len(record.time) == COUNT
        assert [s.unit for s in record.series] == [read, write]
        for series, expected in zip(record.series, (readings, commands), strict=True):
            size = np.abs(expected).max()
            np.testing.assert_allclose(series.values, expected, rtol=0, atol=1e-9 * size)

    stop = (COUNT - 1) * PERIOD
    model = parse_model(dump_model(loop(case)), LIBRARY).model
    close(run(model, stop))

    # 模型中的受控體刻意不同：連接裝置後不可再使用它的輸出。
    clock = FakeClock()
    model = loop(case, scale=0.5)
    simulation = Simulation(compile_model(model), H)
    channels = simulated_channels(needs(simulation.plan))
    device = Plant(clock, channels, tau, gain, rest)
    outputs = Manual(device, {"DRIVE": OutputLimit(0.0, rate=math.inf)}, clock=clock)
    realtime = RealTime(outputs, clock=clock, sleep=clock.sleep)
    execution = Execution(simulation, stop, realtime=realtime)
    with outputs:
        outputs.connect(*realtime.inputs(simulation.plan))
        outputs.enable()
        with execution:
            execution.start()
            assert execution.wait(LONG)
            assert execution.status.state is RunState.FINISHED, execution.status.error
        assert device.output("DRIVE") == 0.0
    close(simulation.result["示波器"])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("kind", KINDS)
def test_values_that_are_not_finite_are_not_hidden(kind, bad):
    (value,) = make(kind).outputs(0.0, (np.float64(bad),), None, None)
    assert value == bad or math.isnan(bad) and math.isnan(value)


def device_with(direction, low, high, unit):
    return SimulatedDevice(channels=[ChannelSpec("X", ANALOG, direction, low, high, unit)])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("unit", "low", "high", "found", "message"),
    [
        ("K", 250, 400, (200, 500, "K"), None),
        ("ohm", 0, 100, (0, 100, "Ω"), None),
        ("1", 0, 10, (0, 10, "1"), None),
        ("K", 250, 400, (0, 1e6, "Pa"), "單位是 K，但裝置的通道「X」是 Pa"),
        # 沒有換算的驅動：因次相同，但數值差 1000 倍
        ("Pa", 0, 400, (0, 1000, "kPa"), "單位是 Pa，但裝置的通道「X」是 kPa"),
        ("rad/s", 0, 1, (0, 1000, "Hz"), "單位是 rad/s，但裝置的通道「X」是 Hz"),
        ("1", 0, 5, (0, 5, "V"), "單位是 1，但裝置的通道「X」是 V"),
        ("V", 0, 5, (0, 5, "V"), None),
        ("K", 250, 400, (273, 500, "K"), "範圍 250 到 400 K 超出裝置通道「X」的 273 到 500 K"),
        ("1", 0, 11, (0, 10, "1"), "範圍 0 到 11 超出裝置通道「X」的 0 到 10，"),
    ],
)
def test_the_device_must_match(kind, unit, low, high, found, message):
    """執行前的檢查與連線前的檢查結果相同。"""
    direction = KINDS[kind][1]
    device = device_with(direction, *found)
    model = Model(LIBRARY)
    params = {"unit": unit, "minimum": low, "maximum": high}
    block = model.add(f"labcontrol.hardware.{kind}", "接點", params)
    source = model.add("labcontrol.sources.constant", "來源", {"value": high})
    model.connect((source, "y"), (block, "u"))
    plan = compile_model(model)
    limit = OutputLimit(found[0], rate=math.inf) if direction is OUT else None
    name = KINDS[kind][0]
    issues = check(needs(plan), device, {name: Choice("X", limit)}, 0.5)
    outputs = SafeOutputs(device, {"X": limit} if limit else {})

    def start():
        Execution(Simulation(plan, "0.1"), realtime=RealTime(outputs, {name: "X"}))

    if message is None:
        assert issues == ()
        start()
        return
    (issue,) = issues
    assert message in str(issue)
    with pytest.raises(SimulationError, match="接點") as caught:
        start()
    assert message in str(caught.value)


def test_simulated_device_offers_the_channels_of_the_model():
    model = Model(LIBRARY)

    def add(kind, channel, **params):
        block = model.add(f"labcontrol.hardware.{kind}", None, {"channel": channel, **params})
        if kind.endswith("output"):
            source = model.add("labcontrol.sources.constant", None, {"value": params["minimum"]})
            model.connect((source, "y"), (block, "u"))

    add("value_input", "T", unit="K", minimum=280, maximum=300)
    add("value_input", "T", unit="K", minimum=290, maximum=350)  # 同一個通道，範圍不同
    add("value_input", "AI0", unit="Pa", maximum=9)  # 和通用的通道同名
    add("value_input", "AI1", unit="V", maximum=5)
    add("value_output", "SPEED", unit="rad/s", minimum=-5, maximum=5)
    found = needs(compile_model(model))
    channels = simulated_channels(found)
    assert channels[: len(GENERIC_CHANNELS)] == GENERIC_CHANNELS
    assert channels[len(GENERIC_CHANNELS) :] == (
        ChannelSpec("T", ANALOG, IN, 280, 350, "K"),
        ChannelSpec("AI0_", ANALOG, IN, 0, 9, "Pa"),
        ChannelSpec("SPEED", ANALOG, OUT, -5, 5, "rad/s"),
    )
    # 同名而單位不同的不會預先選好。
    chosen = {name: choice.channel for name, choice in propose(found, channels).items()}
    assert chosen == {"T": "T", "AI1": "AI1", "SPEED": "SPEED"}
    choices = {name: Choice(channel) for name, channel in chosen.items()}
    choices["AI0"] = Choice("AI0_")
    choices["SPEED"] = Choice("SPEED", OutputLimit(0.0, rate=1.0))
    device = SimulatedDevice(channels=channels)
    assert check(found, device, choices, 0.5) == ()
