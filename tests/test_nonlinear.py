"""非線性模組。預期值以有理數、獨立的狀態機或分段解析解計算，不使用被測的算式。"""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.blocks import nonlinear
from labcontrol.blocks.library import BUILTIN_BLOCKS
from labcontrol.core.block import Block, InitContext
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

VARIABLE = ["rk45", "dop853", "radau"]
SHAPES = [(), (4,), (2, 3)]
INF, NAN = math.inf, math.nan
TIGHT = {"rtol": 1e-10, "atol": 1e-12}


class Playback(Block):
    """每 0.1 秒依序輸出 ``values`` 的一列；維度是其餘的軸。"""

    spec = BlockSpec(
        "test.playback",
        "播放",
        "測試",
        "測試用",
        outputs=(PortSpec("y", "輸出", shape=None),),
        params=(ParamSpec("values", "數列", [0.0], ParamKind.ARRAY, ndim=(1, 2)),),
        sample_time=SampleTime.discrete("0.1"),
    )

    def output_shapes(self, input_shapes):
        return (self.params["values"].shape[1:],)

    def outputs(self, t, u, xc, xd):
        return (self.params["values"][round(t * 10)],)


def build(blocks, links):
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源, 目標, 目標埠)。"""
    registry = BlockRegistry()
    registry.register(BUILTIN_BLOCKS)
    registry.register([Playback], "測試")
    model = Model(registry)
    ids = {}
    for name, (kind, params) in blocks.items():
        prefix = "" if kind.startswith("test.") else "labcontrol."
        ids[name] = model.add(prefix + kind, name, params)
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return model, ids


def simulate(model, step, stop, solver="rk4", **options):
    """回傳時刻與每個訊號的紀錄；訊號的順序與加入模組的順序相同。"""
    rows = []
    with Simulation(compile_model(model), step, solver, **options) as sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def calculate(kind, params, value):
    """在完整的模型中計算一次；引擎會檢查型別與維度。"""
    model, _ = build(
        {"輸入": ("sources.constant", {"value": value}), "運算": (f"nonlinear.{kind}", params)},
        [("輸入", "運算", "u")],
    )
    with Simulation(compile_model(model), 1) as sim:
        sim.start()
        return sim.signals[1]


def expected(kind, u, lower, upper):
    u, lower, upper = (Fraction(float(x)) for x in (u, lower, upper))
    limited = upper if u > upper else lower if u < lower else u
    return float(limited if kind == "saturation" else u - limited)


# --- 飽和與死區 ---


@pytest.mark.parametrize("kind", ["saturation", "dead_zone"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("limits", [(-1, 1), (0.1, 0.7), (-3, -0.2), (0.3, 0.3)])
def test_static_curve_matches_exact_arithmetic(kind, shape, limits):
    generator = np.random.default_rng(5)
    lower, upper = limits
    for _ in range(10):
        u = generator.integers(-20, 21, shape) / 10  # 包含剛好等於上下限的值
        result = calculate(kind, {"lower": lower, "upper": upper}, u)
        assert np.shape(result) == shape
        for index in np.ndindex(shape):
            assert result[index] == expected(kind, u[index], lower, upper)


def test_one_sided_saturation_ignores_the_other_limit():
    u = [-5.0, 0.0, 5.0]
    # 沒有使用的一端即使填了衝突的值也沒有影響。
    assert calculate("saturation", {"limit": "upper", "lower": 9}, u).tolist() == [-5, 0, 1]
    assert calculate("saturation", {"limit": "lower", "upper": -9}, u).tolist() == [-1, 0, 5]


def test_infinite_and_undefined_inputs():
    u = (np.array([INF, -INF, NAN]),)
    saturated = nonlinear.Saturation("甲").outputs(0, u, None, None)[0]
    assert saturated[:2].tolist() == [1, -1] and np.isnan(saturated[2])
    dead = nonlinear.DeadZone("乙").outputs(0, u, None, None)[0]
    assert dead[:2].tolist() == [INF, -INF] and np.isnan(dead[2])


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("limit", ["both", "upper", "lower"])
def test_saturated_sine_stops_at_every_corner(solver, limit):
    """2 sin t 限制在 -1.2 與 1 之間，由 0 積分到 2π。"""
    model, _ = build(
        {
            "正弦": ("sources.sine", {"amplitude": 2, "frequency": 1 / (2 * math.pi)}),
            "飽和": ("nonlinear.saturation", {"limit": limit, "lower": -1.2, "upper": 1}),
            "積分": ("continuous.integrator", {}),
        },
        [("正弦", "飽和", "u"), ("飽和", "積分", "u")],
    )
    t, _, y, x = simulate(model, "0.5", 7, solver, **TIGHT)
    a, b = math.asin(0.5), math.asin(0.6)
    corners, wanted = [], 2 * (1 - math.cos(7))
    # 被切掉的面積：∫(2 sin t - c) dt，兩端是 sin t = c / 2。
    if limit != "lower":
        corners += [a, math.pi - a, 2 * math.pi + a]
        wanted -= 4 * math.cos(a) - (math.pi - 2 * a)
        wanted -= 2 * (math.cos(a) - math.cos(7)) - (7 - 2 * math.pi - a)
    if limit != "upper":
        corners += [math.pi + b, 2 * math.pi - b]
        wanted += 4 * math.cos(b) - 1.2 * (math.pi - 2 * b)
    extra = [x for x in t if x * 2 % 1]
    assert extra == pytest.approx(sorted(corners), abs=1e-13)
    assert y.max() == (2 * np.sin(t)).max() if limit == "lower" else y.max() == 1
    assert x[-1] == pytest.approx(wanted, abs=1e-8)


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_saturated_feedback_matches_the_analytic_solution(solver):
    """x' = -sat(x)，x(0) = 3：先等速下降 3 - t，2 秒後衰減 e^(2-t)。"""
    model, _ = build(
        {
            "積分": ("continuous.integrator", {"initial_value": 3}),
            "飽和": ("nonlinear.saturation", {}),
            "反向": ("math.gain", {"gain": -1}),
        },
        [("積分", "飽和", "u"), ("飽和", "反向", "u"), ("反向", "積分", "u")],
    )
    t, x, *_ = simulate(model, "0.01", 5, solver, **TIGHT)
    # 轉折在步長終點，RK4 不會降低階數。
    assert x == pytest.approx(np.where(t < 2, 3 - t, np.exp(2 - t)), abs=1e-8)


def play_solution(t):
    """x'' = -dz(x)，死區 ±0.5，x(0) = 1.5：兩側是半週期的簡諧，中間以速度 1 滑行 1 秒。"""
    half = math.pi + 1
    sign = 1 if int(t // half) % 2 == 0 else -1
    s = t % half
    if s < math.pi / 2:
        x = 0.5 + math.cos(s)
    elif s < math.pi / 2 + 1:
        x = 0.5 - (s - math.pi / 2)
    else:
        x = -0.5 - math.sin(s - math.pi / 2 - 1)
    return sign * x


def play_model():
    return build(
        {
            "速度": ("continuous.integrator", {}),
            "位移": ("continuous.integrator", {"initial_value": 1.5}),
            "死區": ("nonlinear.dead_zone", {}),
            "反向": ("math.gain", {"gain": -1}),
        },
        [
            ("速度", "位移", "u"),
            ("位移", "死區", "u"),
            ("死區", "反向", "u"),
            ("反向", "速度", "u"),
        ],
    )[0]


@pytest.mark.parametrize("solver", VARIABLE)
def test_oscillator_with_play_matches_the_analytic_solution(solver):
    t, _, x, *_ = simulate(play_model(), "0.1", 20, solver, **TIGHT)
    assert x == pytest.approx([play_solution(s) for s in t], abs=1e-7)
    corners = [k * (math.pi + 1) + math.pi / 2 + d for k in range(5) for d in (0, 1)]
    extra = [s for s in t if abs(s * 10 - round(s * 10)) > 1e-9]
    assert extra == pytest.approx([c for c in corners if c < 20], abs=1e-7)


def test_oscillator_with_play_converges_with_a_fixed_step():
    """轉折處斜率不連續，RK4 降為二階以上：步長縮小 10 倍，誤差至少縮小 50 倍。"""
    errors = []
    for step in ("0.1", "0.01"):
        t, _, x, *_ = simulate(play_model(), step, 20)
        errors.append(np.abs(x - [play_solution(s) for s in t]).max())
    assert errors[0] < 1e-2 and errors[1] < errors[0] / 50


# --- 遲滯 ---


@pytest.mark.parametrize("initial", ["low", "high"])
@pytest.mark.parametrize("width", [None, 5])
def test_hysteresis_follows_a_state_machine(initial, width):
    rng = random.Random(6)
    columns = [[rng.randint(-10, 10) / 10 for _ in range(200)] for _ in range(width or 1)]
    for column in columns:
        column[0] = 0.1  # 開始時在兩個門檻之間，才看得出初始位置
    values = columns[0] if width is None else np.transpose(columns)
    model, ids = build(
        {
            "輸入": ("test.playback", {"values": values}),
            "遲滯": (
                "nonlinear.hysteresis",
                {
                    "lower": -0.3,
                    "upper": 0.6,
                    "low_output": -2,
                    "high_output": 7,
                    "initial": initial,
                },
            ),
        },
        [("輸入", "遲滯", "u")],
    )
    plan = compile_model(model)
    assert {s.block_id: s.sample_time for s in plan.steps}[ids["遲滯"]] == SampleTime.discrete(
        "0.1"
    )
    _, _, y = simulate(model, "0.05", "19.9")
    y = y.reshape(len(y), -1)
    for column, result in zip(columns, y.T, strict=True):
        high, wanted = initial == "high", []
        for value in column:
            if value >= 0.6:
                high = True
            elif value <= -0.3:
                high = False
            wanted += [7 if high else -2] * 2  # 兩個取樣時刻之間保持
        assert result.tolist() == wanted[: len(result)]
        assert {-2, 7} == set(wanted)


def test_hysteresis_keeps_matrix_shape():
    y = calculate("hysteresis", {}, [[1.0, 0.0], [0.5, -0.5]])
    assert y.tolist() == [[1, 0], [1, 0]]


@pytest.mark.parametrize("high", [False, True])
@pytest.mark.parametrize("u", [-INF, -0.6, -0.5, math.nextafter(-0.5, 0), 0, 0.5, 0.6, INF, NAN])
def test_position_is_held_within_a_continuous_step(high, u):
    block = nonlinear.Hysteresis("遲滯", {"initial": "high" if high else "low"})
    signals = (np.float64(u),)
    wanted = True if u >= 0.5 else False if u <= -0.5 else high  # NaN 保持原狀
    for period in (None, Fraction(1, 10)):
        start = block.initialize(InitContext(((),), period)).discrete
        assert block.outputs(0, signals, None, start) == (wanted,)  # 時刻 0 直接看輸入
        middle = block.update(0, (np.float64(0),), None, start)
        held = high if period is None else wanted
        assert block.outputs(0, signals, None, middle) == (held,)
        after = block.update(0, signals, None, middle)
        assert block.outputs(0, (np.float64(0),), None, after) == (wanted,)
        # 沒有切換時回傳同一個陣列，引擎才不必重算輸出。
        assert block.update(0, signals, None, after) is after


@pytest.mark.parametrize("solver", VARIABLE)
def test_switching_times_of_a_sine(solver):
    """升過 0.6 與降過 -0.3 的時刻；向量的每個元素各自切換。"""
    model, _ = build(
        {
            "正弦": ("sources.sine", {"frequency": 1 / (2 * math.pi)}),
            "兩相": ("math.gain", {"gain": [1, -1]}),
            "遲滯": ("nonlinear.hysteresis", {"lower": -0.3, "upper": 0.6}),
            "積分": ("continuous.integrator", {"initial_value": [0, 0]}),
        },
        [("正弦", "兩相", "u"), ("兩相", "遲滯", "u"), ("遲滯", "積分", "u")],
    )
    t, _, _, y, x = simulate(model, "0.5", 9, solver, **TIGHT)
    up, down = math.asin(0.6), math.pi + math.asin(0.3)
    turn = 2 * math.pi
    # 第二個元素差半個週期；開始時在低位，9 秒前切高、切低各一次。
    switches = [up, down, up + turn, up + math.pi, down + math.pi]
    # 遲滯只在下一個會切換的門檻停下。
    assert [s for s in t if s * 2 % 1] == pytest.approx(sorted(switches), abs=1e-13)
    assert x[-1] == pytest.approx([down - up + 9 - up - turn, down - up], abs=1e-8)


def thermostat(params=None):
    """x' = -x + u，低位時加熱 u = 2、高位時 u = 0，門檻 0.5 與 1。"""
    values = {"lower": 0.5, "upper": 1, "low_output": 2, "high_output": 0}
    return build(
        {
            "溫度": ("continuous.integrator", {}),
            "開關": ("nonlinear.hysteresis", values | (params or {})),
            "變化": ("math.sum", {"signs": "+-"}),
        },
        [
            ("溫度", "開關", "u"),
            ("開關", "變化", "u1"),
            ("溫度", "變化", "u2"),
            ("變化", "溫度", "u"),
        ],
    )


def thermostat_solution(t):
    """回傳溫度與加熱值：先由 0 加熱 ln 2，之後冷卻 ln 2、加熱 ln 1.5 反覆。"""
    if t < math.log(2):
        return 2 - 2 * math.exp(-t), 2
    s = (t - math.log(2)) % math.log(3)
    if s < math.log(2):
        return math.exp(-s), 0
    return 2 - 1.5 * math.exp(-(s - math.log(2))), 2


@pytest.mark.parametrize("solver", VARIABLE)
def test_thermostat_matches_the_analytic_solution(solver):
    t, x, y, _ = simulate(thermostat()[0], "0.25", 10, solver, **TIGHT)
    switches = [math.log(2) + k * math.log(3) + d for k in range(9) for d in (0, math.log(2))]
    switches = [s for s in switches if s < 10]
    extra = np.array([s for s in t if s * 4 % 1])
    assert extra == pytest.approx(switches, abs=1e-7)
    assert x == pytest.approx([thermostat_solution(s)[0] for s in t], abs=1e-7)
    # 停下的時刻記錄切換前的值，之後的積分才使用切換後的值。
    assert y.tolist() == [thermostat_solution(max(s - 1e-6, 0))[1] for s in t]


def test_thermostat_with_a_fixed_step_is_within_about_one_step():
    t, x, *_ = simulate(thermostat()[0], "0.001", 10)
    # 每次切換最多晚一個步長，溫度每秒最多變化 1.5；17 次切換的時間差會累積。
    assert x == pytest.approx([thermostat_solution(s)[0] for s in t], abs=0.03)
    # 超出門檻的量不累積，最多一個步長的變化。
    assert 0.5 - 1e-3 < x[t > 1].min() and x.max() < 1 + 1.5e-3


# --- 執行中調整參數 ---


def test_tuning():
    model, ids = build(
        {
            "輸入": ("sources.constant", {"value": 0.8}),
            "飽和": ("nonlinear.saturation", {}),
            "死區": ("nonlinear.dead_zone", {}),
            "遲滯": ("nonlinear.hysteresis", {}),
        },
        [("輸入", name, "u") for name in ("飽和", "死區", "遲滯")],
    )
    with Simulation(compile_model(model), 1) as sim:
        sim.run(1)
        assert sim.signals[1:] == (0.8, pytest.approx(0.3), 1)
        sim.tune(ids["飽和"], {"upper": 0.25})
        sim.tune(ids["死區"], {"upper": 0.75})
        sim.tune(ids["遲滯"], {"upper": 2, "high_output": 5})
        # 輸入落在新的兩個門檻之間，維持高位。
        assert sim.signals[1:] == (0.25, pytest.approx(0.05), 5)
        sim.tune(ids["遲滯"], {"lower": 0.9})
        assert sim.signals[3] == 5  # 門檻在下一個主要時間步才生效
        with pytest.raises(ParameterError, match="大於"):
            sim.tune(ids["飽和"], {"lower": 0.3})
        assert sim.running and sim.signals[1] == 0.25
        sim.run(2)
        assert sim.signals[1:] == (0.25, pytest.approx(0.05), 0)


def test_every_threshold_and_output_can_be_tuned():
    for cls in nonlinear.BLOCKS:
        numbers = {p.name for p in cls.spec.params if p.kind is ParamKind.REAL}
        assert numbers == {p.name for p in cls.spec.params if p.tunable}


@pytest.mark.parametrize(
    ("cls", "change"), [("Saturation", {"limit": "upper"}), ("Hysteresis", {"initial": "high"})]
)
def test_structure_cannot_change_while_running(cls, change):
    with pytest.raises(ParameterError, match="不能在執行中調整"):
        getattr(nonlinear, cls)("模組").tune(change)


def test_restarting_returns_to_the_initial_position():
    model, _ = build(
        {
            "輸入": ("test.playback", {"values": [0.0, 1.0, 0.0]}),
            "遲滯": ("nonlinear.hysteresis", {}),
        },
        [("輸入", "遲滯", "u")],
    )
    with Simulation(compile_model(model), "0.1") as sim:
        for _ in range(2):
            seen = []
            sim.start()
            seen.append(sim.signals[1])
            sim.run("0.2", lambda s, seen=seen: seen.append(s.signals[1]))
            assert seen == [0, 1, 1]


# --- 錯誤參數 ---


@pytest.mark.parametrize(
    ("cls", "params", "text"),
    [
        ("Saturation", {"lower": 2}, "「下限」2 大於「上限」1"),
        ("Saturation", {"upper": NAN}, "上限"),
        ("Saturation", {"upper": INF}, "上限"),
        ("Saturation", {"limit": "none"}, "限制"),
        ("DeadZone", {"upper": -1}, "「死區下限」-0.5 大於「死區上限」-1"),
        ("DeadZone", {"lower": "0"}, "死區下限"),
        ("Hysteresis", {"upper": -0.5}, "「下門檻」-0.5 沒有小於「上門檻」-0.5"),
        ("Hysteresis", {"lower": 1}, "下門檻"),
        ("Hysteresis", {"initial": "middle"}, "初始位置"),
    ],
)
def test_bad_parameters_are_explained(cls, params, text):
    with pytest.raises(ParameterError, match=text) as caught:
        getattr(nonlinear, cls)("模組甲", params)
    assert caught.value.block == "模組甲" and caught.value.fix


def test_boolean_input_is_rejected():
    with pytest.raises(Exception, match="布林"):
        build(
            {"比較": ("logic.compare", {}), "飽和": ("nonlinear.saturation", {})},
            [("比較", "飽和", "u")],
        )
