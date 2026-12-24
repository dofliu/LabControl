"""面板元件與模型的對應：單位換算、元素選擇與失效的說明。"""

import math

import numpy as np
import pytest

from labcontrol.apps.binding import (
    BindingError,
    ParamBinding,
    SignalBinding,
    SignalsBinding,
    ValueKind,
    link_param,
    link_signal,
    link_signals,
    unit_problem,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation

NUMBER, BOOLEAN, TEXT = ValueKind.NUMBER, ValueKind.BOOLEAN, ValueKind.TEXT


class Plant(Block):
    """每種參數與輸出型別各一個。"""

    spec = BlockSpec(
        type_id="test.plant",
        version=1,
        label="受控體",
        category="測試",
        description="測試用",
        params=(
            ParamSpec("speed", "轉速", 1.0, unit="rad/s", minimum=0.0, tunable=True),
            ParamSpec(
                "heat", "溫度", 300.0, unit="K", temperature=Temperature.ABSOLUTE, tunable=True
            ),
            ParamSpec(
                "rise", "溫升", 5.0, unit="K", temperature=Temperature.DIFFERENCE, tunable=True
            ),
            ParamSpec("ratio", "比例", 1.0, tunable=True),
            ParamSpec("count", "次數", 2, ParamKind.INTEGER, minimum=0, tunable=True),
            ParamSpec("enabled", "啟用", False, ParamKind.BOOLEAN, tunable=True),
            ParamSpec(
                "mode", "模式", "a", ParamKind.CHOICE, choices={"a": "甲", "b": "乙"}, tunable=True
            ),
            ParamSpec(
                "matrix",
                "矩陣",
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                ParamKind.ARRAY,
                unit="m",
                ndim=(1, 2),
                minimum=0.0,
                tunable=True,
            ),
            ParamSpec("fixed", "固定", 1.0),
        ),
        inputs=(),
        outputs=(
            PortSpec("speed", "轉速", unit="rad/s"),
            PortSpec("heat", "溫度", unit="K", temperature=Temperature.ABSOLUTE),
            PortSpec("matrix", "矩陣", shape=(2, 3), unit="m"),
            PortSpec("ok", "正常", kind=SignalKind.BOOLEAN),
            PortSpec("flags", "旗標", kind=SignalKind.BOOLEAN, shape=(2,)),
            PortSpec(
                "state", "狀態", kind=SignalKind.ENUM, enum=EnumSpec("狀態", {0: "停", 3: "走"})
            ),
            PortSpec("plain", "無單位"),
        ),
        sample_time=SampleTime.continuous(),
    )

    def initialize(self, context):
        return BlockState()

    def outputs(self, t, u, xc, xd):
        p = self.params
        return (
            p["speed"], p["heat"], np.asarray(p["matrix"]).reshape(2, 3), p["enabled"],
            np.array([False, True]), 3, p["ratio"],
        )  # fmt: skip


@pytest.fixture
def execution():
    registry = BlockRegistry()
    registry.register([Plant])
    model = Model(registry)
    model.add("test.plant", "受控體")
    with Execution(Simulation(compile_model(model), "0.1"), speed=None) as running:
        yield running


def param(execution, name, given=NUMBER, **kw):
    return link_param(execution, ParamBinding("b1", name, **kw), given)


def signal(execution, port, **kw):
    return link_signal(execution.simulation.plan, SignalBinding("b1", port, **kw))


@pytest.mark.parametrize(
    ("name", "unit", "shown", "si"),
    [
        ("speed", "rpm", 3000.0, 100 * math.pi),
        ("speed", None, 3.0, 3.0),
        ("heat", "degC", 25.0, 298.15),
        ("rise", "degC", 25.0, 25.0),  # 溫差沒有零點偏移
        ("ratio", "ms", 250.0, 0.25),  # 參數沒有單位時，換算為 SI
    ],
)
def test_numbers_are_converted_both_ways(execution, name, unit, shown, si):
    link = param(execution, name, unit=unit)
    link.write(shown)
    assert execution.params("b1")[name] == pytest.approx(si, rel=1e-14)
    assert link.read() == pytest.approx(shown, rel=1e-12)
    assert link.unit == (unit or "rad/s")


def test_one_element_changes_and_the_others_stay(execution):
    link = param(execution, "matrix", unit="mm", element=(2, 1))
    assert link.read() == pytest.approx(4000.0)
    link.write(500.0)
    param(execution, "matrix", element=(1, 3)).write(9.0)  # 前一個還沒套用也不可遺失
    np.testing.assert_allclose(execution.params("b1")["matrix"], [[1, 2, 9], [0.5, 5, 6]])


def test_boolean_values_map_to_numbers_choices_and_booleans(execution):
    speed = param(execution, "speed", BOOLEAN, unit="rpm", on=60.0, off=0.0)
    assert speed.read() is None  # 1 rad/s 兩者都不是
    speed.write(True)
    assert execution.params("b1")["speed"] == pytest.approx(2 * math.pi)
    assert speed.read() is True
    speed.write(False)
    assert speed.read() is False
    mode = param(execution, "mode", BOOLEAN, on="b", off="a")
    assert mode.read() is False
    mode.write(True)
    assert execution.params("b1")["mode"] == "b" and mode.read() is True
    enabled = param(execution, "enabled", BOOLEAN)
    enabled.write(True)
    assert execution.params("b1")["enabled"] is True and enabled.read() is True


def test_integers_accept_only_whole_numbers(execution):
    link = param(execution, "count")
    link.write(3.0 - 1e-12)  # 捨入誤差，不是小數
    assert execution.params("b1")["count"] == 3 and type(link.read()) is int
    with pytest.raises(LabControlError, match="整數"):
        link.write(3.5)
    assert link.read() == 3


def test_refused_values_are_explained_and_change_nothing(execution):
    link = param(execution, "speed", unit="rpm")
    assert "轉速" in link.problem(-1.0) and link.problem(0.0) == ""
    assert "矩陣" in param(execution, "matrix", element=(1, 1)).problem(-1.0)
    assert param(execution, "mode", TEXT).problem("c") and not param(
        execution, "mode", TEXT
    ).problem("b")
    with pytest.raises(LabControlError, match="超出範圍"):
        link.write(-1.0)
    assert execution.params("b1")["speed"] == 1.0
    # 換算的捨入誤差不可使剛好在下限的值被拒絕。
    param(execution, "heat", unit="degF").write(-459.67)
    assert execution.params("b1")["heat"] == 0.0


def test_limits_survive_the_rounding_of_conversions():
    """各種大小的上限換成 rpm 再換回來，仍可設定到上限。"""

    class Limited(Plant):
        spec = BlockSpec(
            type_id="test.limited", version=1, label="上限", category="測試", description="測試用",
            params=tuple(
                ParamSpec(f"p{i}", f"參數{i}", 0.0, unit="rad/s", maximum=i * 0.7, tunable=True)
                for i in range(1, 60)
            ),
            inputs=(), outputs=(), sample_time=SampleTime.continuous(),
        )  # fmt: skip

        def outputs(self, t, u, xc, xd):
            return ()

    registry = BlockRegistry()
    registry.register([Limited])
    model = Model(registry)
    model.add("test.limited", "上限")
    execution = Execution(Simulation(compile_model(model), "0.1"))
    for i in range(1, 60):
        param(execution, f"p{i}", unit="rpm").write(i * 0.7 * 60 / (2 * math.pi))
        assert execution.params("b1")[f"p{i}"] == pytest.approx(i * 0.7)


@pytest.mark.parametrize(
    ("name", "given", "options", "message"),
    [
        ("gone", NUMBER, {}, "沒有參數"),
        ("fixed", NUMBER, {}, "不能在執行中調整"),
        ("speed", NUMBER, {"unit": "V"}, "單位有誤"),
        ("speed", NUMBER, {"unit": "Hz"}, "2π"),
        ("speed", NUMBER, {"unit": "什麼"}, "無法辨識"),
        ("speed", NUMBER, {"element": (1,)}, "純量.*沒有第"),
        ("speed", TEXT, {}, "需要數值"),
        ("speed", BOOLEAN, {}, "開與關各是什麼數值"),
        ("speed", BOOLEAN, {"on": 1.0}, "開與關各是什麼數值"),
        ("speed", BOOLEAN, {"on": "a", "off": "b"}, "開與關各是什麼數值"),
        ("speed", BOOLEAN, {"on": True, "off": 0.0}, "開與關各是什麼數值"),
        ("speed", BOOLEAN, {"on": 2.0, "off": 2.0}, "相同的值"),
        ("speed", BOOLEAN, {"on": 2.0, "off": -2.0}, "關的值不能使用"),
        ("speed", NUMBER, {"on": 1.0, "off": 0.0}, "不需要開與關"),
        ("count", NUMBER, {"unit": "m"}, "不能換算單位"),
        ("enabled", NUMBER, {}, "需要真或假"),
        ("mode", NUMBER, {}, "需要文字"),
        ("mode", TEXT, {"unit": "m"}, "不能換算單位"),
        ("mode", BOOLEAN, {"on": "b", "off": "沒有"}, "關的值不能使用"),
        ("matrix", NUMBER, {}, "2×3 的矩陣.*還沒有選擇"),
        ("matrix", NUMBER, {"element": (1,)}, "沒有第"),
        ("matrix", NUMBER, {"element": (3, 1)}, "沒有第"),
        ("matrix", NUMBER, {"element": (0, 1)}, "沒有第"),
    ],
)
def test_broken_parameter_bindings_are_explained(execution, name, given, options, message):
    with pytest.raises(BindingError, match=message) as caught:
        param(execution, name, given, **options)
    assert caught.value.block == "受控體"


def test_missing_blocks_are_explained(execution):
    with pytest.raises(BindingError, match="b9"):
        link_param(execution, ParamBinding("b9", "speed"), NUMBER)
    with pytest.raises(BindingError, match="b9"):
        link_signal(execution.simulation.plan, SignalBinding("b9", "speed"))


@pytest.mark.parametrize(
    ("port", "options", "value", "kind"),
    [
        ("speed", {}, 10 * math.pi, NUMBER),
        ("speed", {"unit": "rpm"}, 300.0, NUMBER),
        ("heat", {"unit": "degC"}, 26.85, NUMBER),
        ("matrix", {"element": (2, 3)}, 6.0, NUMBER),
        ("matrix", {"element": (1, 2), "unit": "cm"}, 200.0, NUMBER),
        ("plain", {"unit": "mm"}, 1000.0, NUMBER),
        ("ok", {}, False, BOOLEAN),
        ("flags", {"element": (2,)}, True, BOOLEAN),
        ("state", {}, "走", TEXT),
    ],
)
def test_signals_are_converted_for_display(execution, port, options, value, kind):
    link = signal(execution, port, **options)
    assert link.read(execution.latest[1]) is None  # 還沒有開始
    param(execution, "speed", unit="rpm").write(300.0)
    execution.start(paused=True)
    assert execution.wait(20)
    shown = link.read(execution.latest[1])
    assert link.kind is kind and type(shown) is type(value)
    assert shown == (pytest.approx(value, rel=1e-12) if kind is NUMBER else value)


@pytest.mark.parametrize(
    ("port", "options", "message"),
    [
        ("gone", {}, "沒有輸出"),
        ("speed", {"unit": "V"}, "單位有誤"),
        ("ok", {"unit": "V"}, "不是數值"),
        ("state", {"unit": "V"}, "不是數值"),
        ("matrix", {}, "還沒有選擇"),
        ("flags", {"element": (3,)}, "沒有第"),
        ("speed", {"element": (1,)}, "純量"),
    ],
)
def test_broken_signal_bindings_are_explained(execution, port, options, message):
    with pytest.raises(BindingError, match=message):
        signal(execution, port, **options)


@pytest.mark.parametrize(
    ("label", "unit", "temperature", "conflict"),
    [
        ("", "V", None, False),
        ("V", "V", None, False),
        ("volt", "V", None, False),
        ("mV", "V", None, True),
        ("A", "V", None, True),
        ("V", "", None, True),
        ("轉／分", "rpm", None, False),
        ("°C", "degC", Temperature.ABSOLUTE, False),
        ("°C", "K", Temperature.ABSOLUTE, True),
        ("°C", "K", Temperature.DIFFERENCE, False),
    ],
)
def test_contradicting_unit_labels_are_reported(label, unit, temperature, conflict):
    assert bool(unit_problem(label, unit, temperature)) is conflict


def test_an_array_that_changed_size_is_reported():
    model = Model(load_library())
    clock = model.add("labcontrol.sources.clock", "時鐘")
    plant = model.add(
        "labcontrol.continuous.transfer_function",
        "受控體",
        {"numerator": [2.0, 3.0], "denominator": [1.0, 2.0, 3.0]},
    )
    model.connect((clock, "y"), (plant, "u"))
    execution = Execution(Simulation(compile_model(model), "0.1"))
    link = link_param(execution, ParamBinding(plant, "numerator", element=(2,)), NUMBER)
    assert link.read() == 3.0
    execution.tune(plant, {"numerator": [2.0]})
    for action in (link.read, lambda: link.write(1.0)):
        with pytest.raises(BindingError, match="沒有第"):
            action()


def test_a_group_of_signals_reads_the_same_moment(execution):
    plan = execution.simulation.plan
    binding = SignalsBinding(
        (
            ("v", SignalBinding("b1", "speed", "rpm")),
            ("溫度", SignalBinding("b1", "heat", "degC")),
            ("on", SignalBinding("b1", "flags", element=(2,))),
        )
    )
    link = link_signals(plan, binding, ["v", "on"])
    assert binding.block_ids == ("b1",)
    assert link.read(()) is None
    values = [None] * len(plan.signals)
    for port, value in (("speed", math.pi), ("heat", 300.0), ("flags", np.array([False, True]))):
        index = next(i for i, s in enumerate(plan.signals) if s.ref == ("b1", port))
        values[index] = value
    assert link.read(values) == pytest.approx({"v": 30.0, "溫度": 26.85, "on": 1.0})
    assert link_signals(plan, SignalsBinding()).read(()) == {}


@pytest.mark.parametrize(
    ("signals", "needed", "message"),
    [
        ((("sin", "speed"),), (), "名稱「sin」不能使用"),
        ((("x", "speed"), ("x", "heat")), (), "有兩個訊號"),
        ((("x", "gone"),), (), "訊號 x：沒有輸出「gone」"),
        ((("x", "flags"),), (), "訊號 x：.*還沒有選擇元素"),
        ((("x", "state"),), (), "訊號 x：算式不能使用列舉"),
        ((("x", "speed"),), ("x", "z", "a"), "「a、z」"),
    ],
)
def test_unusable_groups_are_explained(execution, signals, needed, message):
    binding = SignalsBinding(tuple((name, SignalBinding("b1", port)) for name, port in signals))
    with pytest.raises(BindingError, match=message):
        link_signals(execution.simulation.plan, binding, needed)
