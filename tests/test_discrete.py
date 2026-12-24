"""離散動態模組。預期值來自手算差分方程、有理數、scipy.signal 或矩陣指數，不使用被測的算式。"""

import math
from fractions import Fraction

import control
import numpy as np
import pytest
from scipy import signal
from scipy.linalg import expm

from labcontrol.blocks import discrete
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

SOLVERS = ["euler", "rk4", "rk45", "dop853", "radau"]
CLOCK = ("sources.clock", {})


def build(blocks, links):
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源, 目標, 目標埠)。"""
    model = Model(load_library())
    ids = {name: model.add(f"labcontrol.{kind}", name, p) for name, (kind, p) in blocks.items()}
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return model, ids


def simulate(model, step, stop, solver="rk4", **options):
    """回傳時刻與每個訊號的紀錄；訊號的順序與加入模組的順序相同。"""
    rows = []
    with Simulation(compile_model(model), step, solver, **options) as sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def respond(kind, params, source, step, stop, solver="rk4"):
    model, _ = build({"源": source, "系統": (f"discrete.{kind}", params)}, [("源", "系統", "u")])
    t, u, y = simulate(model, step, stop, solver)
    return t, u, y


def constant(value):
    return ("sources.constant", {"value": value})


# --- 取樣時間 ---


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(("period", "offset"), [("0.3", "0"), ("0.3", "0.1"), ("0.25", "0.2")])
def test_hold_and_delay_sample_at_the_exact_times(solver, period, offset):
    """接時鐘時，輸出就是最近一次（保持）或前一次（延遲）的取樣時刻。"""
    timing = {"period": float(period), "offset": float(offset)}
    model, _ = build(
        {
            "時鐘": CLOCK,
            "保持": ("discrete.zero_order_hold", timing),
            "延遲": ("discrete.unit_delay", {"initial_value": -1, **timing}),
        },
        [("時鐘", "保持", "u"), ("時鐘", "延遲", "u")],
    )
    _, _, held, delayed = simulate(model, "0.05", 3, solver)
    h, start = Fraction(period), Fraction(offset)
    for i, (hold, delay) in enumerate(zip(held, delayed, strict=True)):
        k = (Fraction(i, 20) - start) // h  # 目前是第幾次取樣；-1 代表還沒開始
        # 第一次取樣之前，保持輸出時刻 0 的輸入，延遲輸出初始值。
        assert hold == (float(start + k * h) if k >= 0 else 0)
        assert delay == (float(start + (k - 1) * h) if k >= 1 else -1)


def test_period_accepts_units():
    block = discrete.UnitDelay("延遲", {"period": Quantity(9, "ms"), "offset": Quantity(2, "ms")})
    assert block.sample_time.period == Fraction(9, 1000)
    assert block.sample_time.offset == Fraction(2, 1000)


@pytest.mark.parametrize("kind", discrete.BLOCKS)
def test_timing_is_checked(kind):
    for params, text in [
        ({"period": 0}, "取樣週期"),
        ({"period": -1}, "取樣週期"),
        ({"period": 1e-10}, "取樣週期"),
        ({"offset": -0.1}, "取樣偏移"),
        ({"offset": 0.1}, "沒有小於"),
        ({"period": 0.2, "offset": 0.3}, "沒有小於"),
    ]:
        with pytest.raises(ParameterError, match=text) as error:
            kind("模組甲", params)
        assert error.value.block == "模組甲" and error.value.fix
    with pytest.raises(ParameterError, match="不能在執行中調整"):
        kind("模組甲").tune({"period": 0.2})


def test_step_must_divide_the_period():
    model, _ = build(
        {"時鐘": CLOCK, "保持": ("discrete.zero_order_hold", {"period": 0.25})},
        [("時鐘", "保持", "u")],
    )
    with pytest.raises(LabControlError, match="保持"):
        simulate(model, "0.1", 1)


# --- 單位延遲與零階保持 ---


@pytest.mark.parametrize(
    ("initial", "value", "shape"),
    [
        (7.0, 3.0, ()),
        (7.0, [1.0, 2.0], (2,)),
        ([5.0, 6.0], 3.0, (2,)),
        ([5.0, 6.0], [1.0, 2.0], (2,)),
        ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [1.5, 2.5, 3.5]], (2, 3)),
        (0.0, [[7.0, 8.0, 9.0], [1.5, 2.5, 3.5]], (2, 3)),
        ([1.0], 2.0, (1,)),
    ],
)
def test_delay_shapes(initial, value, shape):
    _, _, y = respond("unit_delay", {"initial_value": initial}, constant(value), "0.1", "0.2")
    assert y.shape == (3, *shape)
    for row, expected in zip(y, (initial, value, value), strict=True):
        assert np.array_equal(row, np.broadcast_to(expected, shape))


def test_delay_rejects_a_different_shape():
    block = discrete.UnitDelay("延遲", {"initial_value": [1, 2]})
    with pytest.raises(SignalError, match="與初始值的") as error:
        block.output_shapes(((3,),))
    assert error.value.block == "延遲" and error.value.port == "u"


@pytest.mark.parametrize("value", [[1.0, -2.0], [[1.0, 2.0], [3.0, 4.0]]])
def test_hold_shapes(value):
    _, _, y = respond("zero_order_hold", {}, constant(value), "0.1", "0.2")
    assert np.array_equal(y, [value] * 3)


@pytest.mark.parametrize("initial", [0, 1, [0, 1]])
def test_boolean_signals(initial):
    """時鐘 >= 0.25 的結果，0.1 s 取樣：0.3 s 起為真，延遲後 0.4 s 起為真。"""
    model, _ = build(
        {
            "時鐘": CLOCK,
            "門檻": constant(0.25),
            "比較": ("logic.compare", {"operator": ">="}),
            "保持": ("discrete.zero_order_hold", {"kind": "boolean"}),
            "延遲": ("discrete.unit_delay", {"kind": "boolean", "initial_value": initial}),
        },
        [
            ("時鐘", "比較", "u1"),
            ("門檻", "比較", "u2"),
            ("比較", "保持", "u"),
            ("保持", "延遲", "u"),
        ],
    )
    *_, held, delayed = simulate(model, "0.05", "0.5")
    assert held.dtype == delayed.dtype == bool
    assert held.tolist() == [False] * 6 + [True] * 5
    shape = np.shape(initial)
    expected = (
        [np.array(initial, bool)] * 2 + [np.zeros(shape, bool)] * 6 + [np.ones(shape, bool)] * 3
    )
    assert np.array_equal(delayed, expected)


@pytest.mark.parametrize("value", [2, 0.5, -1, [0, 3]])
def test_boolean_initial_value_is_checked(value):
    with pytest.raises(ParameterError, match="不是 0 或 1"):
        discrete.UnitDelay("延遲", {"kind": "boolean", "initial_value": value})


@pytest.mark.parametrize("kind", ["unit_delay", "zero_order_hold"])
def test_boolean_and_number_do_not_mix(kind):
    with pytest.raises(SignalError):
        build(
            {"源": constant(1), "系統": (f"discrete.{kind}", {"kind": "boolean"})},
            [("源", "系統", "u")],
        )


def test_delays_in_series_do_not_depend_on_the_order_of_adding():
    """三個延遲串接等於延遲三次；模組由下游往上游加入也相同。"""
    names = ["甲", "乙", "丙"]
    links = [("時鐘", "甲", "u"), ("甲", "乙", "u"), ("乙", "丙", "u")]
    for order in (names, names[::-1]):
        model, _ = build({"時鐘": CLOCK, **{n: ("discrete.unit_delay", {}) for n in order}}, links)
        columns = simulate(model, "0.1", 1)
        last = columns[2 + order.index("丙")]
        assert last.tolist() == [0] * 3 + [k / 10 for k in range(8)]


def test_fibonacci_from_two_delays():
    """x[k+1] = x[k] + x[k-1]，整數完全相同；經過延遲的迴路不是代數迴路。"""
    model, _ = build(
        {
            "x": ("discrete.unit_delay", {"initial_value": 1}),
            "前一個": ("discrete.unit_delay", {}),
            "和": ("math.sum", {}),
        },
        [("x", "前一個", "u"), ("x", "和", "u1"), ("前一個", "和", "u2"), ("和", "x", "u")],
    )
    _, x, *_ = simulate(model, "0.1", 5)
    expected = [1, 1]
    while len(expected) < 51:
        expected.append(expected[-1] + expected[-2])
    assert x.tolist() == expected


def test_hold_does_not_break_an_algebraic_loop():
    model, _ = build(
        {"保持": ("discrete.zero_order_hold", {}), "負": ("math.gain", {"gain": -1})},
        [("保持", "負", "u"), ("負", "保持", "u")],
    )
    with pytest.raises(CompileError, match="代數迴路"):
        compile_model(model)


def test_rate_conversion():
    """0.1 s 的訊號由 0.3 s 的保持與延遲取樣，再由 0.1 s 的保持讀取。"""
    model, _ = build(
        {
            "時鐘": CLOCK,
            "快": ("discrete.zero_order_hold", {}),
            "慢": ("discrete.zero_order_hold", {"period": 0.3}),
            "慢延遲": ("discrete.unit_delay", {"period": 0.3}),
            "讀取": ("discrete.zero_order_hold", {}),
        },
        [("時鐘", "快", "u"), ("快", "慢", "u"), ("快", "慢延遲", "u"), ("慢延遲", "讀取", "u")],
    )
    _, _, _, slow, delayed, read = simulate(model, "0.1", "0.8")
    assert slow.tolist() == [0, 0, 0, 0.3, 0.3, 0.3, 0.6, 0.6, 0.6]
    assert delayed.tolist() == read.tolist() == [0, 0, 0, 0, 0, 0, 0.3, 0.3, 0.3]


def test_infinite_state_is_reported():
    model, _ = build(
        {
            "零": constant(0),
            "倒數": ("math.product", {"operations": "/"}),
            "延遲": ("discrete.unit_delay", {}),
        },
        [("零", "倒數", "u1"), ("倒數", "延遲", "u")],
    )
    with pytest.raises(DivergenceError, match="倒數"):
        simulate(model, "0.1", 1)


# --- 離散轉移函數 ---


def test_first_order_by_hand():
    """y[k+1] = 0.5 y[k] + u[k]，u = 1：y[k] = 2 (1 - 0.5^k)，二的次方完全相等。"""
    _, _, y = respond("transfer_function", {}, constant(1), "0.1", 2)
    assert y.tolist() == [float(2 * (1 - Fraction(1, 2) ** k)) for k in range(21)]


def test_second_order_matches_rational_recursion():
    """2 y[k] = y[k-1] - y[k-2]/4 + 3 u[k] - u[k-1] + u[k-2]/2，輸入為 u[k] = k/8。"""
    params = {"numerator": [3, -1, 0.5], "denominator": [2, -1, 0.25], "period": 0.125}
    _, _, y = respond("transfer_function", params, CLOCK, "0.125", 5)
    u = [Fraction(0)] * 2 + [Fraction(k, 8) for k in range(41)]
    expected = [Fraction(0)] * 2
    for k in range(2, 43):
        right = expected[-1] - expected[-2] / 4 + 3 * u[k] - u[k - 1] + u[k - 2] / 2
        expected.append(right / 2)
    assert y == pytest.approx([float(v) for v in expected[2:]], rel=1e-14)


@pytest.mark.parametrize("seed", range(10))
def test_random_systems_match_dlsim_and_control(seed):
    generator = np.random.default_rng(seed)
    order = 1 + seed % 5
    radius = generator.uniform(0.2, 0.95, order)
    poles = radius.astype(complex)
    for i in range(0, order - 1, 2):
        poles[i] = radius[i] * np.exp(1j * generator.uniform(0.2, 2.5))
        poles[i + 1] = poles[i].conjugate()
    denominator = np.real(np.poly(poles)) * generator.uniform(0.5, 5)
    numerator = generator.uniform(-2, 2, generator.integers(1, order + 2))
    params = {"numerator": numerator, "denominator": denominator, "period": 0.2}
    source = ("sources.sine", {"frequency": 0.37, "phase": 0.4})
    t, u, y = respond("transfer_function", params, source, "0.1", 20)
    # 步長是週期的一半：偶數點是取樣時刻，奇數點保持前一點的值。
    assert np.array_equal(y[1::2], y[:-1:2])
    # dlsim 以控制標準型計算，與被測的可觀測標準型不同；lfilter 是直接的差分方程。
    _, expected = signal.dlsim((numerator, denominator, 0.2), u[::2], t[::2])
    scale = np.abs(expected).max()
    assert y[::2] == pytest.approx(expected[:, 0], abs=1e-11 * scale)
    padded = np.pad(numerator, (order + 1 - numerator.size, 0))
    assert y[::2] == pytest.approx(signal.lfilter(padded, denominator, u[::2]), abs=1e-11 * scale)
    other = control.forced_response(control.tf(numerator, denominator, 0.2), t[::2], u[::2])
    assert y[::2] == pytest.approx(other.outputs, abs=1e-11 * scale)


def test_offset_delays_the_first_sample():
    """偏移 0.05 s：第一次取樣前與第一次取樣的狀態都是 0，之後每 0.1 s 走一步。"""
    params = {"offset": 0.05}
    _, _, y = respond("transfer_function", params, constant(1), "0.05", "0.35")
    assert y.tolist() == [0, 0, 0, 1, 1, 1.5, 1.5, 1.75]


def test_leading_zeros_pure_gain_and_moving_average():
    params = {"numerator": [0, 0, 2], "denominator": [0, 1, 0]}  # 2/z：延遲一次並放大
    _, u, y = respond("transfer_function", params, CLOCK, "0.1", 1)
    assert y.tolist() == [0, *(2 * u[:-1])]
    params = {"numerator": [3], "denominator": [2]}
    _, _, y = respond("transfer_function", params, constant(4), "0.1", 1)
    assert y.tolist() == [6] * 11
    params = {"numerator": [0.25] * 4, "denominator": [1, 0, 0, 0]}  # 四點移動平均
    _, _, y = respond("transfer_function", params, constant(8), "0.1", "0.5")
    assert y.tolist() == [2, 4, 6, 8, 8, 8]


def test_feedthrough_depends_on_the_degrees():
    for numerator, denominator, direct in [
        ([1], [1, -0.5], False),
        ([1, 0], [1, -0.5], True),
        ([0, 1], [1, -0.5], False),
        ([2], [4], True),
    ]:
        params = {"numerator": numerator, "denominator": denominator}
        block = discrete.DiscreteTransferFunction("系統", params)
        assert block.input_ports[0].feedthrough is direct


@pytest.mark.parametrize(
    ("params", "text"),
    [
        ({"numerator": [1, 0, 0]}, "無法實現"),
        ({"denominator": [0, 0]}, "全部是 0"),
        ({"denominator": [1e-300, 1e300]}, "相差太大"),
    ],
)
def test_bad_coefficients(params, text):
    with pytest.raises(ParameterError, match=text) as error:
        discrete.DiscreteTransferFunction("系統", params)
    assert error.value.block == "系統"
    if text == "無法實現":
        assert "z⁻¹" in error.value.fix


def test_unstable_system_is_reported():
    with pytest.raises(DivergenceError, match="系統"):
        respond("transfer_function", {"denominator": [1, -1e10]}, constant(1), "0.1", 10)


def test_tuning_keeps_the_state():
    """y[k+1] = a y[k] + b u；第 3 次取樣後把 a、b 由 0.5、1 改為 0.25、3。"""
    model, ids = build(
        {"源": constant(1), "系統": ("discrete.transfer_function", {})}, [("源", "系統", "u")]
    )
    with Simulation(compile_model(model), "0.1") as sim:
        sim.run("0.3")
        assert sim.signals[-1] == 1.75
        sim.tune(ids["系統"], {"numerator": [3], "denominator": [1, -0.25]})
        assert sim.signals[-1] == 1.75
        sim.run("0.4")
        assert sim.signals[-1] == 0.25 * 1.75 + 3
        for change, text in [
            ({"denominator": [1, 0, 0]}, "狀態個數"),
            ({"numerator": [1, 0]}, "直接饋通"),
        ]:
            with pytest.raises(ParameterError, match=text):
                sim.tune(ids["系統"], change)


@pytest.mark.parametrize("solver", SOLVERS[1:])
def test_sampled_control_of_a_continuous_plant(solver):
    """離散 PI 控制連續的 1 / (s (s + 1))：與受控體精確離散化後的遞迴比對。"""
    h, kp, ki = 0.1, 2.0, 0.5
    model, _ = build(
        {
            "目標": constant(1),
            "誤差": ("math.sum", {"signs": "+-"}),
            # kp + ki h / (z - 1)
            "PI": (
                "discrete.transfer_function",
                {"numerator": [kp, ki * h - kp], "denominator": [1, -1]},
            ),
            "受控體": ("continuous.transfer_function", {"denominator": [1, 1, 0]}),
        },
        [
            ("目標", "誤差", "u1"),
            ("受控體", "誤差", "u2"),
            ("誤差", "PI", "u"),
            ("PI", "受控體", "u"),
        ],
    )
    options = {} if solver == "rk4" else {"rtol": 1e-10, "atol": 1e-12}
    *_, command, y = simulate(model, "0.02", 10, solver, **options)
    # 狀態 [位置, 速度, 固定的輸入]，兩次取樣之間的矩陣指數是精確解。
    phi = expm(np.array([[0, 1, 0], [0, -1, 1], [0, 0, 0]]) * h)
    x, total, commands, positions = np.zeros(2), 0.0, [], []
    for _ in range(101):
        error = 1 - x[0]
        commands.append(kp * error + ki * h * total)
        total += error
        positions.append(x[0])
        x = (phi @ [*x, commands[-1]])[:2]
    # RK4：極點 1 rad/s、步長 0.02，每單位時間誤差約 0.02^4/120，約 1e-9。
    assert y[::5] == pytest.approx(positions, abs=1e-8)
    assert command[::5] == pytest.approx(commands, abs=1e-7)
    assert abs(y[-1] - 1) < 0.2 and math.isfinite(command[-1])
