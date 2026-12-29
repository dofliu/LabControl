"""推導訊號的單位：各模組的規則、迴路、溫度與溫差、子系統，以及範例中填錯的單位。"""

import random
from pathlib import Path

import pytest

from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signalunits import SignalUnit, agree, clash, multiply, total
from labcontrol.core.spec import BlockSpec, PortSpec
from labcontrol.core.units import (
    Quantity,
    Temperature,
    coherent_product,
    coherent_unit,
    combined_unit,
    comparable,
)
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
EXAMPLES = Path(__file__).parents[1] / "examples"
BASIC = Path(__file__).parent / "data" / "examples"  # 只由基本模組組成的寫法
ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE
Q = Quantity


class Thermometer(Block):
    """只供測試：由埠的規格指定為溫度。"""

    spec = BlockSpec(
        "test.units.thermometer",
        "溫度",
        "測試",
        "輸出溫度",
        outputs=(PortSpec("y", "溫度", unit="K", temperature=ABSOLUTE),),
    )


class Heater(Block):
    """只供測試：輸入需要溫差。"""

    spec = BlockSpec(
        "test.units.heater",
        "溫差輸入",
        "測試",
        "輸入溫差",
        inputs=(PortSpec("u", "溫差", unit="K", temperature=DIFFERENCE),),
    )


class NoRule(Block):
    """只供測試：沒有單位規則的模組，例如舊的外掛。"""

    spec = BlockSpec(
        "test.units.no_rule",
        "沒有規則",
        "測試",
        "沒有單位規則",
        inputs=(PortSpec("u", "輸入"),),
        outputs=(PortSpec("y", "輸出"),),
    )


def new_model():
    registry = load_library()
    registry.register((Thermometer, Heater, NoRule))
    return Model(registry)


def constant(model, unit):
    """單位是 ``unit`` 的訊號；None 是只填數字，"T" 是溫度。"""
    if unit == "T":
        return model.add("test.units.thermometer"), "y"
    value = 1.0 if unit is None else Q(1.0, unit)
    return model.add("labcontrol.sources.constant", params={"value": value}), "y"


def derive(type_id, params, *inputs):
    """接上各個輸入的單位，回傳 (輸出的單位, 警告)。"""
    model = new_model()
    block = model.add(f"labcontrol.{type_id}", "待測", params)
    names = [port.name for port in model.node(block).block.input_ports]
    for name, unit in zip(names, inputs, strict=False):
        if unit is not False:
            model.connect(constant(model, unit), (block, name))
    result = model.check()
    warnings = [p for p in result.problems if p.block_id == block and "單位" in p.error.reason]
    assert all(p.severity is Severity.WARNING for p in warnings)
    (output, *_) = model.node(block).block.output_ports
    return result.units.get((block, output.name)), warnings


def unit(text, kind=None):
    return SignalUnit(text, kind)


# --- 單位的寫法 ---


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("mH", "H"),
        ("kohm", "ohm"),
        ("rpm", "rad/s"),
        ("deg", "rad"),
        ("bar", "Pa"),
        ("L/min", "m**3/s"),
        ("g*cm^2", "kg*m**2"),
        ("kgf*cm", "N*m"),
        ("mA*kohm", "V"),
        ("%", "1"),
        ("degC", "K"),
        ("W/degC", "W/K"),
        ("N*m/A", "N*m/A"),  # 已經是 SI，保留原本的寫法
        ("m^2.5/s", "m^2.5/s"),
        ("Hz", "Hz"),
        ("1", "1"),
    ],
)
def test_coherent_unit(given, expected):
    assert coherent_unit(given) == expected


@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        ((("V", 1), ("H", -1), ("s", 1)), "A"),
        ((("N*m*s/rad", 1), ("1/s", 1)), "N*m"),
        ((("rad/s", 1), ("s", 1)), "rad"),
        ((("rad", 1), ("Hz", 1)), "rad/s"),
        ((("rad/s", 2),), "1/s**2"),
        ((("N*m", 1), ("kg*m^2", -1)), "1/s**2"),
        ((("m", 0.5), ("m^2.5/s", 1)), "m**3/s"),
        ((("m", 1 / 3),) * 3, "m"),  # 次方的捨入誤差
        ((("J/s", 1), ("s", 1)), "J"),
        ((("N", 1), ("N", -1)), "1"),
        ((("kg*m", 1), ("rad/s", 2)), "N"),
    ],
)
def test_coherent_product(terms, expected):
    assert coherent_product(terms) == expected


def test_comparable_follows_the_conversion_rules():
    assert comparable("rad/s", "1/s") and comparable("N*m", "J")
    assert not comparable("Hz", "rad/s")  # 相差 2π
    assert not comparable("V", "A")
    assert comparable("m**0.333333", "m**0.33333333")  # 次方的捨入誤差


def test_combined_unit_accepts_a_temperature_difference():
    # 先前溫差單位會被當成溫度而拒絕。
    assert comparable(combined_unit(("delta_degC", 1), ("K", -1)), "1")
    assert comparable(combined_unit(("W", 1), ("delta_degC", -1)), "W/K")


# --- 各模組的規則 ---

V, A = "V", "A"


@pytest.mark.parametrize(
    ("type_id", "params", "inputs", "expected"),
    [
        ("math.sum", {"signs": "+-"}, (V, V), "V"),
        ("math.sum", {"signs": "+-"}, (V, None), "V"),
        ("math.sum", {"signs": "+-"}, (None, None), None),
        ("math.product", {"operations": "*/"}, (V, A), "ohm"),
        ("math.product", {"operations": "**"}, (V, None), None),
        ("math.product", {"operations": "/"}, ("s",), "1/s"),
        ("math.gain", {"gain": Q(2, "kohm")}, (A,), "V"),
        ("math.gain", {"gain": Q(2, "1")}, ("J",), "J"),
        ("math.gain", {"gain": 2}, (A,), None),  # 只填數字，不猜測
        ("math.gain", {"gain": Q(2, "ohm")}, (None,), None),
        ("math.abs", {}, (V,), "V"),
        ("math.minmax", {}, (V, None), "V"),
        ("math.function", {"function": "sqrt"}, ("m^2",), "m"),
        ("math.function", {"function": "signed_sqrt"}, ("m",), "m**0.5"),
        ("math.function", {"function": "square"}, ("m/s",), "m**2/s**2"),
        ("math.function", {"function": "exp"}, ("1",), "1"),
        ("math.function", {"function": "sin"}, ("rad",), "1"),
        ("math.function", {"function": "atan2"}, ("m", "m"), "rad"),
        ("math.function", {"function": "hypot"}, ("m", "m"), "m"),
        ("math.function", {"function": "sign"}, ("m",), "1"),
        ("math.function", {"function": "round"}, ("m",), "m"),
        ("math.function", {"function": "pow"}, ("m", "1"), None),
        ("math.function", {"function": "pow"}, ("1", "1"), "1"),
        ("logic.merge", {}, (V, V), "V"),
        ("logic.merge", {}, (V, A), None),  # 一個向量可以放不同的量，不是錯誤
        ("logic.merge", {}, (V, None), None),
        ("nonlinear.saturation", {"upper": Q(5, "V")}, (None,), "V"),
        ("nonlinear.dead_zone", {}, (V,), "V"),
        ("nonlinear.hysteresis", {"high_output": Q(100, "W")}, (V,), "W"),
        ("continuous.integrator", {}, ("m/s",), "m"),
        ("continuous.integrator", {}, ("rad/s",), "rad"),
        ("continuous.integrator", {"initial_value": Q(0, "V")}, (None,), "V"),
        ("continuous.transfer_function", {}, (V,), None),
        ("continuous.state_space", {}, (V,), None),
        ("discrete.unit_delay", {}, (V,), "V"),
        ("discrete.unit_delay", {"initial_value": Q(0, "V")}, (None,), "V"),
        ("discrete.zero_order_hold", {}, (V,), "V"),
        ("discrete.transfer_function", {}, (V,), None),
        ("signal.filter", {}, (V,), "V"),
        ("signal.fir", {}, (V,), None),
        ("signal.fir", {"coefficients": Q([1.0, -1.0], "1/s")}, ("m",), "m/s"),
        ("signal.moving_average", {}, (V,), "V"),
        ("signal.rms", {}, (V,), "V"),
        ("signal.peak", {}, (V,), "V"),
        ("control.pid", {"kp": Q(2, "V/K")}, ("K", "K"), "V"),
        ("control.pid", {"ki": Q(2, "V/K/s")}, ("K", None), "V"),
        ("control.pid", {"kd": Q(2, "V*s/m")}, ("m", None), "V"),
        ("control.pid", {"limit": "both", "upper": Q(24, "V")}, ("m", "m"), "V"),
        ("control.pid", {"upper": Q(24, "V")}, ("m", "m"), None),  # 沒有使用的上限不列入
        ("control.state_feedback", {"gain": Q([[3.0]], "N/m")}, ("m",), "N"),
        ("control.state_feedback", {"reference_gain": Q(3.0, "N/m")}, (None, "m"), "N"),
        ("sources.constant", {"value": Q(5, "rpm")}, (), "rad/s"),
        ("sources.step", {"final_value": Q(5, "V")}, (), "V"),
        ("sources.step", {"final_value": 5}, (), None),
        ("sources.ramp", {"slope": Q(5, "m/s")}, (), "m"),
        ("sources.sine", {"bias": Q(5, "V")}, (), "V"),
        ("sources.square", {"amplitude": Q(500, "us")}, (), "s"),
        ("sources.pulse", {"high": Q(5, "V")}, (), "V"),
        ("sources.clock", {}, (), "s"),
    ],
)
def test_rules(type_id, params, inputs, expected):
    found, warnings = derive(type_id, params, *inputs)
    assert not warnings
    if expected is None:
        assert found is None
    else:
        assert found.text == expected


@pytest.mark.parametrize(
    ("type_id", "params", "inputs", "words"),
    [
        (
            "math.sum",
            {},
            (V, A),
            "埠「u2」：輸入「輸入 2」的單位是「A」，但輸入「輸入 1」的單位是「V」",
        ),
        ("math.minmax", {}, (V, A), "必須相同"),
        ("math.function", {"function": "exp"}, ("s",), "需要沒有單位的數值"),
        ("math.function", {"function": "atan"}, ("s",), "需要沒有單位的數值"),
        ("math.function", {"function": "pow"}, ("1", "s"), "需要沒有單位的數值"),
        ("math.function", {"function": "sin"}, ("m",), "這裡需要「rad」"),
        ("math.function", {"function": "atan2"}, ("m", "s"), "必須相同"),
        ("logic.compare", {}, (V, A), "必須相同"),
        ("logic.switch", {}, (False, V, A), "必須相同"),
        ("nonlinear.saturation", {"upper": Q(5, "A")}, (V,), "參數「上限」的單位是「A」"),
        ("nonlinear.dead_zone", {"upper": Q(5, "A")}, (V,), "必須相同"),
        ("nonlinear.hysteresis", {"upper": Q(5, "A")}, (V,), "必須相同"),
        ("continuous.integrator", {"initial_value": Q(0, "V")}, (V,), "輸入對時間的積分"),
        (
            "continuous.integrator",
            {"limit": "upper", "upper": Q(5, "V")},
            (V,),
            "參數「上限」的單位是「V」",
        ),
        ("discrete.unit_delay", {"initial_value": Q(0, "A")}, (V,), "必須相同"),
        ("control.pid", {}, (V, A), "輸入「設定值」"),
        (
            "control.pid",
            {"kp": Q(1, "V/m"), "limit": "upper", "upper": Q(1, "A")},
            ("m", "m"),
            "比例項",
        ),
        ("control.pid", {"kp": Q(1, "V/m"), "ki": Q(1, "V/m")}, ("m", "m"), "積分項"),
        (
            "control.state_feedback",
            {"gain": Q([[1.0]], "N/m"), "reference_gain": Q(1.0, "N")},
            ("m", "m"),
            "命令項",
        ),
        (
            "control.state_feedback",
            {
                "command": "integral",
                "gain": Q([[1.0]], "N/m"),
                "integral_gain": Q(1.0, "N/m"),
            },
            ("m", "m", "m"),
            "積分項",
        ),
        ("sources.step", {"initial_value": Q(1, "A"), "final_value": Q(1, "V")}, (), "最終值"),
        ("sources.ramp", {"initial_value": Q(1, "m"), "slope": Q(1, "m")}, (), "斜率乘上時間"),
        ("sources.sine", {"bias": Q(1, "m"), "amplitude": Q(1, "s")}, (), "必須相同"),
        ("sources.pulse", {"low": Q(1, "m"), "high": Q(1, "s")}, (), "必須相同"),
    ],
)
def test_mismatch_is_a_warning(type_id, params, inputs, words):
    _, warnings = derive(type_id, params, *inputs)
    assert len(warnings) == 1
    assert words in str(warnings[0].error)
    assert "模組「待測」" in str(warnings[0].error)


def test_split_passes_the_unit_to_every_output():
    model = new_model()
    split = model.add("labcontrol.logic.split")
    source = model.add("labcontrol.sources.constant", params={"value": Q([1.0, 2.0], "V")})
    model.connect((source, "y"), (split, "u"))
    units = model.check().units
    assert units[split, "y1"].text == units[split, "y2"].text == "V"


# --- 溫度與溫差 ---


@pytest.mark.parametrize(
    ("signs", "inputs", "expected"),
    [
        ("+-", ("T", "T"), DIFFERENCE),
        ("++", ("T", "delta_degC"), ABSOLUTE),
        ("+-", ("T", "delta_degC"), ABSOLUTE),
        ("++", ("delta_degC", "delta_degC"), DIFFERENCE),
        ("-+-", ("T", "T", "delta_degC"), DIFFERENCE),
        ("++", ("T", "T"), None),  # 之後可能再除以 2，不是錯誤
        ("+-", ("T", None), None),  # 另一項可能是溫度或溫差
        ("+-", ("T", "K"), None),
    ],
)
def test_sum_of_temperatures(signs, inputs, expected):
    found, warnings = derive("math.sum", {"signs": signs}, *inputs)
    assert not warnings
    assert found == unit("K", expected)


@pytest.mark.parametrize(
    ("type_id", "params", "inputs", "expected"),
    [
        ("math.gain", {"gain": Q(2, "1")}, ("T",), None),
        ("math.gain", {"gain": Q(2, "1")}, ("delta_degC",), DIFFERENCE),
        ("math.minmax", {}, ("T", "K"), ABSOLUTE),
        ("math.minmax", {}, ("K", "T"), ABSOLUTE),
        ("signal.filter", {"band": "highpass"}, ("T",), DIFFERENCE),
        ("signal.filter", {"band": "lowpass"}, ("T",), ABSOLUTE),
        ("signal.peak", {"kind": "peak_to_peak"}, ("T",), DIFFERENCE),
        ("signal.rms", {"remove_mean": True}, ("T",), DIFFERENCE),
        ("sources.step", {"final_value": Q(5, "delta_degC")}, (), DIFFERENCE),
        ("continuous.integrator", {}, ("K/s",), None),
    ],
)
def test_temperature_kind(type_id, params, inputs, expected):
    found, warnings = derive(type_id, params, *inputs)
    assert not warnings
    assert found == unit("K", expected)


def test_temperature_connected_to_a_difference():
    model = new_model()
    delay = model.add("labcontrol.discrete.unit_delay")
    heater = model.add("test.units.heater", "加熱")
    model.connect((model.add("test.units.thermometer"), "y"), (delay, "u"))
    model.connect((delay, "y"), (heater, "u"))
    (problem,) = [p for p in model.check().problems if p.block_id == heater]
    assert problem.severity is Severity.WARNING
    assert "推導為「K」（溫度），但這裡需要「K」（溫差）" in problem.error.reason


def test_mixed_temperatures_are_reported():
    _, warnings = derive("math.minmax", {}, "T", "delta_degC")
    assert len(warnings) == 1


# --- 迴路 ---


def decay(initial, gain, reverse=False):
    """x' = -gain·x；迴路中只有初始值與增益可能有單位。"""
    model = new_model()
    steps = [
        lambda: model.add("labcontrol.continuous.integrator", "x", {"initial_value": initial}),
        lambda: model.add("labcontrol.math.gain", "k", {"gain": gain}),
    ]
    ids = [step() for step in (reversed(steps) if reverse else steps)]
    x, k = reversed(ids) if reverse else ids
    model.connect((x, "y"), (k, "u"))
    model.connect((k, "y"), (x, "u"))
    return model, x, k


@pytest.mark.parametrize("reverse", [False, True])
def test_loop_starts_from_the_known_unit(reverse):
    model, x, k = decay(Q(1, "V"), Q(-2, "1/s"), reverse)
    result = model.check()
    assert result.units[x, "y"].text == "V"
    assert result.units[k, "y"].text == "V/s"
    assert not result.problems


def test_loop_without_any_known_unit_stays_unknown():
    model, x, k = decay(1.0, Q(-2, "1/s"))
    result = model.check()
    assert not result.units and not result.problems


@pytest.mark.parametrize("reverse", [False, True])
def test_loop_with_a_wrong_unit_ends_with_one_warning(reverse):
    # 每繞一圈單位就改變；單位決定後不再更換，因此會停止。
    model, x, _ = decay(Q(1, "V"), Q(-2, "1"), reverse)
    (problem,) = model.check().problems
    assert (problem.block_id, problem.severity) == (x, Severity.WARNING)


def test_conflict_does_not_cascade():
    """兩個輸入同時矛盾時，輸出視為不知道，下游不再重複警告。"""
    model = new_model()
    first = model.add("labcontrol.math.sum", "矛盾")
    model.connect(constant(model, "V"), (first, "u1"))
    model.connect(constant(model, "A"), (first, "u2"))
    second = model.add("labcontrol.math.sum", "下游")
    model.connect((first, "y"), (second, "u1"))
    model.connect(constant(model, "W"), (second, "u2"))
    result = model.check()
    found = [p.block_id for p in result.problems if "必須相同" in p.error.reason]
    assert found == [first]
    assert (first, "y") not in result.units
    assert result.units[second, "y"].text == "W"


def test_result_does_not_depend_on_the_order_of_blocks():
    """隨機的模型（包含迴路與矛盾的單位），以不同的順序加入模組，單位與警告都相同。"""
    rng = random.Random(20261229)
    kinds = [
        ("labcontrol.math.sum", lambda: {"signs": "+-"}),
        ("labcontrol.math.product", lambda: {"operations": rng.choice(["**", "*/"])}),
        ("labcontrol.math.gain", lambda: {"gain": rng.choice([1, Q(1, "ohm"), Q(1, "1/s")])}),
        (
            "labcontrol.continuous.integrator",
            lambda: {"initial_value": rng.choice([0.0, 0.0, Q(0, "V"), Q(0, "A")])},
        ),
        ("labcontrol.sources.constant", lambda: {"value": rng.choice([1, Q(1, "V"), Q(1, "K")])}),
    ]
    warned = 0
    for _ in range(60):
        size = rng.randint(4, 12)
        blocks = [(kind, make()) for kind, make in rng.choices(kinds, k=size)]
        sources = {}
        for i, (kind, _) in enumerate(blocks):
            count = {"sum": 2, "product": 2, "constant": 0}.get(kind.rsplit(".")[-1], 1)
            for port in ["u"] if count == 1 else [f"u{n}" for n in range(1, count + 1)]:
                sources[i, port] = rng.randrange(size)
        results = []
        for _ in range(3):
            order = rng.sample(range(size), size)
            model = new_model()
            ids = {i: model.add(blocks[i][0], f"m{i}", blocks[i][1]) for i in order}
            for (i, port), j in sources.items():
                model.connect((ids[j], "y"), (ids[i], port))
            result = model.check()
            names = {block_id: i for i, block_id in ids.items()}
            units = {(names[ref.block_id], ref.port): u for ref, u in result.units.items()}
            problems = {(names[p.block_id], str(p.error)) for p in result.problems}
            results.append((units, problems))
        assert results[0] == results[1] == results[2]
        warned += any("必須相同" in text for _, text in results[0][1])
    assert warned > 10  # 確實包含矛盾的情形


# --- 規格指定的單位、子系統與記錄 ---


def test_declared_units_on_both_ends_are_still_an_error():
    model = new_model()
    clock = model.add("labcontrol.sources.clock")
    sine = model.add("labcontrol.math.function", params={"function": "sin"})
    error = model.connect_error((clock, "y"), (sine, "u"))
    assert "不能換算" in error.reason


def test_inferred_mismatch_can_still_run():
    model = new_model()
    add = model.add("labcontrol.math.sum")
    model.connect(constant(model, "V"), (add, "u1"))
    model.connect(constant(model, "A"), (add, "u2"))
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((add, "y"), (scope, "u1"))
    result = model.check()
    assert result.ok and len(result.problems) == 1
    with Simulation(compile_model(model), solver="rk4", step="0.1") as simulation:
        simulation.run(0.2)
    assert simulation.result["示波器"].series[0].values.tolist() == [2.0, 2.0, 2.0]


def test_hints_remain_only_when_nothing_can_be_checked():
    def hints(model):
        return [p for p in model.check().problems if p.severity is Severity.HINT]

    model = new_model()
    sine = model.add("labcontrol.math.function", params={"function": "sin"})
    model.connect(constant(model, None), (sine, "u"))
    (hint,) = hints(model)
    assert "來源沒有指定單位" in hint.error.reason
    model.set_params(model.nodes[1].id, {"value": Q(30, "deg")})
    assert not hints(model)

    model = new_model()
    clock = model.add("labcontrol.sources.clock")
    model.connect((clock, "y"), (model.add("test.units.no_rule"), "u"))
    model.connect((clock, "y"), (model.add("labcontrol.math.abs"), "u"))
    (hint,) = hints(model)  # 只有沒有規則的模組需要提示
    assert "輸入沒有指定單位" in hint.error.reason


def test_units_pass_through_subsystems():
    model = new_model()
    inner = Model(model.registry)
    enter = inner.add("labcontrol.subsystem.input", "電流")
    leave = inner.add("labcontrol.subsystem.output", "電壓")
    gain = inner.add("labcontrol.math.gain", "電阻", {"gain": Q(2, "ohm")})
    inner.connect((enter, "y"), (gain, "u"))
    inner.connect((gain, "y"), (leave, "u"))
    system = model.add_subsystem(inner, "放大")
    model.connect(constant(model, "mA"), (system, enter))
    add = model.add("labcontrol.math.sum", "相加")
    model.connect((system, leave), (add, "u1"))
    model.connect(constant(model, "A"), (add, "u2"))
    result = model.check()
    assert result.units[f"{system}/{gain}", "y"].text == "V"
    assert result.units[add, "u1"].text == "V"  # 輸入埠列出來源的單位
    (problem,) = [p for p in result.problems if p.block_id == add and "單位" in p.error.reason]
    assert "「A」" in problem.error.reason and "「V」" in problem.error.reason


def test_file_round_trip_keeps_the_units():
    model, *_ = decay(Q(1, "mV"), Q(-2, "1/ms"))
    again = parse_model(dump_model(model), model.registry).model
    assert dict(again.check().units) == dict(model.check().units)


def test_too_complicated_units_become_unknown():
    found, warnings = derive("math.function", {"function": "square"}, "m**60")
    assert found is None and not warnings


def test_helpers():
    assert agree(unit("K"), unit("K", ABSOLUTE)) == unit("K", ABSOLUTE)
    assert agree(unit("1/s"), None, unit("rad/s")) == unit("rad/s")
    assert multiply() == unit("1")
    assert multiply((unit("K", ABSOLUTE), 1), (unit("1"), 1)) == unit("K")
    assert total((1, unit("V")), (-1, None)) == unit("V")
    assert not clash(unit("K"), unit("K", ABSOLUTE))
    assert clash(unit("K", DIFFERENCE), unit("K", ABSOLUTE))


# --- 範例 ---

CHECKED = {
    "rc_circuit": EXAMPLES,
    "rlc_circuit": EXAMPLES,
    "dc_motor_speed": EXAMPLES,
    "mass_spring_damper_basic": BASIC,
}


def _free_parameters(name):
    """填有單位，而規格沒有指定單位的參數。"""
    model = load_model(CHECKED[name] / f"{name}.lcmodel", LIBRARY).model
    return [
        (name, node.name, spec.name)
        for node in model.nodes
        for spec in node.block.spec.params
        if spec.unit is None and isinstance(node.params.get(spec.name), Quantity)
    ]


CASES = [case for name in CHECKED for case in _free_parameters(name)]


@pytest.mark.parametrize(("name", "block", "param"), CASES)
@pytest.mark.parametrize("extra", ["m", "s", "A"])
def test_every_wrong_unit_in_an_example_is_reported(name, block, param, extra):
    model = load_model(CHECKED[name] / f"{name}.lcmodel", LIBRARY).model
    assert not model.check().problems
    node = next(n for n in model.nodes if n.name == block)
    old = node.params[param]
    model.set_params(node.id, {param: Quantity(old.value, f"{old.unit}*{extra}")})
    result = model.check()
    assert result.ok  # 仍然可以執行
    assert any("必須相同" in p.error.reason for p in result.problems)


def test_all_blocks_in_the_examples_have_a_unit():
    for name in CHECKED:
        model = load_model(CHECKED[name] / f"{name}.lcmodel", LIBRARY).model
        units = model.check().units
        missing = [
            node.name
            for node in model.nodes
            for port in node.block.output_ports
            if (node.id, port.name) not in units
        ]
        assert missing == (["速度控制器"] if name == "dc_motor_speed" else [])


def test_plugin_registry_is_not_needed():
    """沒有規則的模組不影響其他模組的推導。"""
    registry = BlockRegistry()
    registry.register((NoRule,))
    model = Model(registry)
    a, b = model.add("test.units.no_rule"), model.add("test.units.no_rule")
    model.connect((a, "y"), (b, "u"))
    model.connect((b, "y"), (a, "u"))
    assert not model.check().units
