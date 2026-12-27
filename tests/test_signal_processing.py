"""訊號處理模組。預期值來自 scipy.signal、有理數的差分方程、逐筆的定義或解析解，不使用被測的算式。"""

import math
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
from scipy import signal

from labcontrol.analysis import filters
from labcontrol.analysis.filters import Band, Family, design_fir, design_iir, from_coefficients
from labcontrol.analysis.spectrum import levels
from labcontrol.analysis.workspace import Variable
from labcontrol.blocks import signal_processing as sp
from labcontrol.blocks.library import load_library
from labcontrol.core.block import InitContext
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

TWO = ("bandpass", "bandstop")


def respond(kind, params, values):
    """依序送入 ``values`` 的每一筆，回傳每個取樣時刻的輸出。"""
    block = kind("模組", params)
    values = np.asarray(values, float)
    xd = block.initialize(InitContext((values.shape[1:],))).discrete
    rows = []
    for u in values:
        before = xd.copy()
        # 沒有直接饋通時，引擎在計算輸出時不提供輸入。
        given = (u,) if block.input_ports[0].feedthrough else (None,)
        rows.append(block.outputs(0.0, given, np.zeros(0), xd)[0])
        new = block.update(0.0, (u,), np.zeros(0), xd)
        assert np.array_equal(xd, before) and new.shape == xd.shape
        xd = new
    return np.array(rows)


def simulate(model, step, stop):
    rows = []
    with Simulation(compile_model(model), step) as sim:
        sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
    return [np.array(column) for column in zip(*rows, strict=True)]


def chain(kind, params, source=("sources.sine", {"frequency": 0.7, "bias": 2})):
    model = Model(load_library())
    first = model.add(f"labcontrol.{source[0]}", "源", source[1])
    block = model.add(f"labcontrol.signal.{kind}", "模組", params)
    model.connect((first, "y"), (block, "u"))
    return model, block


# --- 濾波器 ---


@pytest.mark.parametrize("initial", ["hold", "zero"])
@pytest.mark.parametrize("band", ["lowpass", "highpass", "bandpass", "bandstop"])
@pytest.mark.parametrize("family", ["butterworth", "chebyshev", "bessel"])
def test_designed_filter_matches_scipy(family, band, initial):
    """係數由 SciPy 另外設計，逐筆的結果和 sosfilt 比對；每個元素各自計算。"""
    rng = np.random.default_rng(3)
    u = rng.normal(size=(300, 2, 3)) + rng.uniform(-5, 5, (2, 3))
    for order in (1, 2, 5):
        edges = [7.0, 19.0] if band in TWO else 7.0
        if family == "bessel":
            design = {"btype": band, "fs": 100, "output": "sos"}
            sos = signal.bessel(order, edges, norm="mag", **design)
        else:
            ftype, ripple = {"butterworth": ("butter", None), "chebyshev": ("cheby1", 2.5)}[family]
            sos = signal.iirfilter(
                order, edges, ripple, btype=band, ftype=ftype, fs=100, output="sos"
            )
        start = signal.sosfilt_zi(sos)[:, :, None, None] * u[0] * (initial == "hold")
        expected = signal.sosfilt(sos, u, axis=0, zi=start)[0]
        params = {"band": band, "family": family, "order": order, "cutoff": 7, "upper": 19}
        params |= {"ripple": 2.5, "period": 0.01, "initial": initial}
        y = respond(sp.DesignedFilter, params, u)
        assert y.shape == u.shape
        assert np.abs(y - expected).max() < 1e-11 * np.abs(expected).max()


def test_low_cutoff_keeps_its_accuracy():
    """截止頻率是取樣率的 1/10,000：誤差遠小於一般量測的解析度。"""
    u = np.random.default_rng(1).normal(size=5000) + 5
    sos = signal.butter(4, 0.01, fs=100, output="sos")
    expected = signal.sosfilt(sos, u, zi=signal.sosfilt_zi(sos) * u[0])[0]
    y = respond(sp.DesignedFilter, {"order": 4, "cutoff": 0.01, "period": 0.01}, u)
    assert np.abs(y - expected).max() < 1e-7


def test_filter_in_a_simulation_has_the_designed_gain():
    """正弦頻率等於 Butterworth 的截止頻率：振幅變成 1/√2、相位落後 45°（一階），平均值不變。"""
    source = ("sources.sine", {"frequency": 2, "amplitude": 3, "bias": 10})
    params = {"order": 1, "cutoff": 2, "period": 0.01}
    t, _, y = simulate(chain("filter", params, source)[0], "0.005", 10)
    assert np.array_equal(y[1::2], y[:-1:2])  # 兩次取樣之間保持
    late = t[::2] >= 5
    expected = 10 + 3 / math.sqrt(2) * np.sin(4 * np.pi * t[::2] - np.pi / 4)
    assert np.abs(y[::2] - expected)[late].max() < 1e-9


@pytest.mark.parametrize("kind", ["filter", "sections", "fir"])
def test_hold_starts_without_a_transient(kind):
    source = ("sources.constant", {"value": [3.0, -8.0]})
    model, block = chain(kind, {}, source)
    _, _, y = simulate(model, "0.1", 2)
    assert y == pytest.approx(np.tile([3.0, -8.0], (21, 1)), rel=1e-13)
    model.set_params(block, {"initial": "zero"})
    _, _, y = simulate(model, "0.1", 2)
    assert abs(y[0][0]) < 2.9


def test_sections_match_the_rational_recursion():
    """兩個區段逐筆的差分方程；a0 不是 1，第二個區段是一階。"""
    rows = [[1, -0.5, 0.25, 2, -1.5, 0.5], [0, 3, 0, 4, 1, 0]]
    u = [Fraction(k * k % 7, 4) for k in range(40)]
    expected = u
    for row in rows:
        b0, b1, b2, a0, a1, a2 = map(Fraction, row)
        x, y = [Fraction(0)] * 2 + expected, [Fraction(0)] * 2
        for k in range(2, len(x)):
            right = b0 * x[k] + b1 * x[k - 1] + b2 * x[k - 2] - a1 * y[-1] - a2 * y[-2]
            y.append(right / a0)
        expected = y[2:]
    y = respond(sp.SectionFilter, {"sections": rows, "initial": "zero"}, [float(v) for v in u])
    assert y == pytest.approx([float(v) for v in expected], rel=1e-13, abs=1e-15)
    # 由很久以前就保持第一筆的值開始，和先送入許多筆相同。
    held = respond(sp.SectionFilter, {"sections": rows}, [5.0] + [float(v) for v in u])
    long = respond(
        sp.SectionFilter, {"sections": rows, "initial": "zero"}, [5.0] * 400 + [float(v) for v in u]
    )
    assert held == pytest.approx(long[399:], rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("coefficients", [[2], [0, 1], [0.5, 0, -3], [1, 2, 3, 4, 5], [0] * 4 + [1]])
def test_fir_matches_the_definition(coefficients):
    u = np.random.default_rng(2).integers(-9, 9, (12, 2)).astype(float)
    for initial, early in (("zero", np.zeros(2)), ("hold", u[0])):
        longer = np.vstack([np.tile(early, (len(coefficients), 1)), u])
        expected = [
            sum(c * longer[len(coefficients) + k - i] for i, c in enumerate(coefficients))
            for k in range(len(u))
        ]
        y = respond(sp.FirFilter, {"coefficients": coefficients, "initial": initial}, u)
        assert np.array_equal(y, expected)


def test_feedthrough_and_algebraic_loops():
    delayed = [[0, 1, 0, 1, -0.5, 0]]
    for kind, params, direct in [
        (sp.DesignedFilter, {"initial": "zero"}, True),
        (sp.SectionFilter, {"sections": delayed}, True),
        (sp.SectionFilter, {"sections": delayed, "initial": "zero"}, False),
        (sp.FirFilter, {"coefficients": [0, 1]}, True),
        (sp.FirFilter, {"coefficients": [0, 1], "initial": "zero"}, False),
        (sp.MovingAverage, {}, True),
    ]:
        assert kind("模組", params).input_ports[0].feedthrough is direct
    for initial in ("hold", "zero"):
        model = Model(load_library())
        one = model.add("labcontrol.sources.constant", "一", {"value": 1})
        total = model.add("labcontrol.math.sum", "和")
        block = model.add(
            "labcontrol.signal.fir", "模組", {"coefficients": [0, 1], "initial": initial}
        )
        for source, target in ((one, (total, "u1")), (block, (total, "u2")), (total, (block, "u"))):
            model.connect((source, "y"), target)
        if initial == "hold":
            with pytest.raises(CompileError, match="代數迴路"):
                compile_model(model)
        else:
            *_, y = simulate(model, "0.1", 1)
            assert y.tolist() == list(range(11))


@pytest.mark.parametrize("order", [1, 2])
def test_tuning_the_cutoff_continues_from_past_outputs(order):
    """調整後由過去的輸入與輸出繼續計算差分方程；不合規定時維持原來的設定。"""
    model, block = chain("filter", {"cutoff": 1, "period": 0.05, "order": order})
    with Simulation(compile_model(model), "0.05") as sim:
        u, y = [], []

        def keep(s):
            u.append(s.signals[0])
            y.append(s.signals[1])

        sim.run(1, keep)
        sim.tune(block, {"cutoff": 3})
        with pytest.raises(ParameterError, match="截止頻率") as error:
            sim.tune(block, {"cutoff": 10})
        assert error.value.block == "模組" and error.value.fix
        with pytest.raises(ParameterError, match="不能在執行中調整"):
            sim.tune(block, {"order": 3})
        sim.run(2, keep)
    assert len(y) == 41
    designs = [signal.butter(order, f, fs=20) for f in (1, 3)]
    xs, ys, expected = [u[0]] * 2, [u[0]] * 2, []

    def step(design, x):
        b, a = design
        past = zip(b[1:], a[1:], xs[::-1], ys[::-1], strict=False)
        return b[0] * x + sum(p * v - q * w for p, q, v, w in past)

    for k, x in enumerate(u):
        expected.append(step(designs[k > 20], x))
        # 引擎在下一步開始時才更新狀態，因此第 20 筆顯示原來的輸出，記住的則是新係數的輸出。
        ys.append(step(designs[k >= 20], x))
        xs.append(x)
    assert y == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("family", ["butterworth", "chebyshev", "bessel"])
@pytest.mark.parametrize(("band", "steady"), [("lowpass", 1), ("bandstop", 1), ("highpass", 0)])
def test_tuning_does_not_disturb_a_settled_output(family, band, steady):
    """輸入固定時，反覆調整截止頻率不會使輸出跳動（奇數階，固定值的倍率是 1 或 0）。"""
    params = {"family": family, "band": band, "order": 5, "cutoff": 1, "upper": 4}
    block = sp.DesignedFilter("模組", params)
    xd = block.initialize(InitContext(((),))).discrete
    for k in range(200):
        if k % 10 == 9:
            block.tune({"cutoff": 0.5 + (k % 7) * 0.4})
        (y,) = block.outputs(0.0, (8.0,), np.zeros(0), xd)
        assert y == pytest.approx(8 * steady, abs=1e-8)
        xd = block.update(0.0, (8.0,), np.zeros(0), xd)


# --- 最近幾筆的統計 ---


@pytest.mark.parametrize("count", [1, 2, 7, 50])
@pytest.mark.parametrize("shape", [(), (3,), (2, 2)])
def test_statistics_match_the_definition(count, shape):
    """開始時只用已有的資料。以 Python 的數學函式逐個元素計算。"""
    u = np.random.default_rng(4).normal(size=(30, *shape)) * 5 + 2
    columns = u.reshape(len(u), -1)

    def each(function):
        rows = [
            [function(list(c[max(0, k + 1 - count) : k + 1])) for c in columns.T]
            for k in range(len(u))
        ]
        return pytest.approx(np.reshape(rows, u.shape), rel=1e-12, abs=1e-13)

    def average(w):
        return math.fsum(w) / len(w)

    size = {"count": count}
    assert respond(sp.MovingAverage, size, u) == each(average)
    assert respond(sp.Rms, size, u) == each(lambda w: math.sqrt(average([v * v for v in w])))
    assert respond(sp.Rms, size | {"remove_mean": True}, u) == each(
        lambda w: math.sqrt(average([(v - average(w)) ** 2 for v in w]))
    )
    for kind, function in {
        "absolute": lambda w: max(map(abs, w)),
        "maximum": max,
        "minimum": min,
        "peak_to_peak": lambda w: max(w) - min(w),
    }.items():
        assert respond(sp.Peak, size | {"kind": kind}, u) == each(function)


def test_statistics_of_a_sine():
    """視窗正好是一個週期：平均是偏移、RMS 是 √(偏移² + 振幅²/2)、標準差是 振幅/√2。"""
    source = ("sources.sine", {"frequency": 5, "amplitude": 4, "bias": 3})
    window = {"count": 40, "period": 0.005}
    for kind, params, expected in [
        ("moving_average", {}, 3),
        ("rms", {}, math.sqrt(9 + 8)),
        ("rms", {"remove_mean": True}, 4 / math.sqrt(2)),
        ("peak", {}, 7),
        ("peak", {"kind": "minimum"}, -1),
        ("peak", {"kind": "peak_to_peak"}, 8),
    ]:
        t, u, y = simulate(chain(kind, window | params, source)[0], "0.005", 1)
        assert y[t >= 0.195] == pytest.approx(np.full(np.sum(t >= 0.195), expected), rel=1e-12)
    # 最後一個視窗的結果和工作區的頻譜工具相同。
    found = levels(Variable("甲", u[-40:], None, t[-40:]))
    _, _, y = simulate(chain("rms", window, source)[0], "0.005", 1)
    assert y[-1] == pytest.approx(float(found.rms.values), rel=1e-12)


def test_rms_does_not_overflow_and_zero_is_zero():
    assert respond(sp.Rms, {}, [3e200, -4e200])[1] == pytest.approx(5e200 / math.sqrt(2))
    assert respond(sp.Rms, {}, [3e-200, -4e-200])[1] == pytest.approx(5e-200 / math.sqrt(2))
    assert respond(sp.Rms, {}, [0.0, 0.0]).tolist() == [0, 0]


def test_offset_delays_the_first_sample():
    """第一次取樣之前以時刻 0 的輸入計算；之後只使用取樣時刻的值。"""
    params = {"count": 2, "period": 0.2, "offset": 0.1}
    _, _, y = simulate(chain("moving_average", params, ("sources.clock", {}))[0], "0.1", "0.6")
    assert y == pytest.approx([0, 0.1, 0.1, 0.2, 0.2, 0.4, 0.4])


def test_infinite_input_is_reported():
    for kind in ("filter", "fir", "moving_average", "rms", "peak"):
        model = Model(load_library())
        zero = model.add("labcontrol.sources.constant", "零", {"value": 0})
        inverse = model.add("labcontrol.math.product", "倒數", {"operations": "/"})
        block = model.add(f"labcontrol.signal.{kind}", "模組")
        model.connect((zero, "y"), (inverse, "u1"))
        model.connect((inverse, "y"), (block, "u"))
        with pytest.raises(DivergenceError, match="倒數"):
            simulate(model, "0.1", 1)


# --- 錯誤的參數 ---


@pytest.mark.parametrize(
    ("kind", "params", "text"),
    [
        (sp.DesignedFilter, {"cutoff": 5}, "取樣率的一半"),
        (sp.DesignedFilter, {"cutoff": 0}, "截止頻率"),
        (sp.DesignedFilter, {"band": "bandpass", "cutoff": 3, "upper": 2}, "順序不對"),
        (sp.DesignedFilter, {"band": "bandstop", "upper": 6}, "取樣率的一半"),
        (sp.DesignedFilter, {"order": 21}, "階數"),
        (sp.DesignedFilter, {"order": 0}, "階數"),
        (sp.DesignedFilter, {"ripple": 0}, "漣波"),
        (sp.DesignedFilter, {"cutoff": 1e-9, "order": 8}, "捨入誤差"),
        (sp.SectionFilter, {"sections": [[1, 0, 1]]}, "1×3 的矩陣"),
        (sp.SectionFilter, {"sections": np.ones((51, 6))}, "51×6"),
        (sp.SectionFilter, {"sections": np.ones((0, 6))}, "是空的"),
        (sp.SectionFilter, {"sections": [[1, 0, 0, 0, 1, 0]]}, "第 1 列的? ?a0 是 0"),
        (sp.SectionFilter, {"sections": [[1e300, 0, 0, 1e-300, 0, 0]]}, "相差太大"),
        (
            sp.SectionFilter,
            {"sections": [[1, 0, 0, 1, 0, 0], [1, 0, 0, 1, -1, 0]]},
            "第 2 列不穩定：最大的極點大小是 1，",
        ),
        (sp.FirFilter, {"coefficients": np.ones(10_002)}, "10002 個"),
        (sp.MovingAverage, {"count": 0}, "筆數"),
        (sp.Rms, {"count": 10_001}, "筆數"),
        (sp.Peak, {"count": 2.5}, "筆數"),
    ],
)
def test_wrong_parameters_are_explained(kind, params, text):
    with pytest.raises(ParameterError, match=text) as error:
        kind("模組甲", params)
    assert error.value.block == "模組甲" and error.value.fix


@pytest.mark.parametrize("kind", sp.BLOCKS)
def test_timing_is_checked(kind):
    with pytest.raises(ParameterError, match="沒有小於"):
        kind("模組", {"offset": 0.1})
    assert kind("模組", {"period": Quantity(50, "ms")}).sample_time.period == Fraction(1, 20)


def test_unused_frequencies_do_not_matter():
    """低通時不使用上截止頻率與漣波，因此超出範圍也可以。"""
    block = sp.DesignedFilter("模組", {"upper": 99, "ripple": 12})
    assert "低通，截止頻率 1 Hz" in block.design.description


# --- 由設計的結果建立 ---


def noisy():
    t = np.arange(400) / 200
    u = np.random.default_rng(5).normal(size=400) + 4
    return Variable("量測", u, "V", t)


@pytest.mark.parametrize(
    ("design", "kind"),
    [
        (lambda: design_iir(Band.LOWPASS, 20, 200, 4), "signal.sections"),
        (lambda: design_iir(Band.BANDPASS, (20, 40), 200, 3, family=Family.BESSEL), "signal.sections"),
        (lambda: design_fir(Band.LOWPASS, 20, 200, transition=10), "signal.fir"),
        (lambda: from_coefficients([1, 2], [4], 200), "signal.fir"),
        (lambda: from_coefficients([1, 2], [4, -1, 0.5], 200), "discrete.transfer_function"),
        (lambda: from_coefficients([1, 2, 1], [4, -1], 200), "discrete.transfer_function"),
    ],
)
def test_added_filter_gives_the_same_result_as_the_analysis(design, kind):
    """同一個設計以 apply 用於資料，和以模組逐筆計算的結果相同。"""
    design, data = design(), noisy()
    model = Model(load_library())
    block = model.node(sp.add_filter(model, design, "濾波")).block
    assert block.spec.type_id == f"labcontrol.{kind}" and block.name == "濾波"
    assert block.sample_time.period == Fraction(1, 200)
    from_zero = kind.startswith("discrete")  # 離散轉移函數只能由 0 開始
    expected = design.apply(data, from_zero=from_zero).value.values
    y = respond(type(block), dict(block.params), data.values)
    assert y == pytest.approx(expected, rel=1e-11, abs=1e-12)
    if not from_zero:
        y = respond(type(block), {**block.params, "initial": "zero"}, data.values)
        expected = design.apply(data, from_zero=True).value.values
        assert y == pytest.approx(expected, rel=1e-11, abs=1e-12)


def test_period_of_an_added_filter():
    model = Model(load_library())
    design = design_iir(Band.LOWPASS, 20, 200.0001, 2)  # 取樣率由量測的時刻求得，有尾數
    block = model.node(sp.add_filter(model, design, period=0.005)).block
    assert block.sample_time.period == Fraction(1, 200)
    before = len(model.nodes)
    for wrong in (0.01, 0.00502, -0.005, math.nan):
        with pytest.raises(ParameterError, match="和設計時的") as error:
            sp.add_filter(model, design, period=wrong)
        assert error.value.fix
    with pytest.raises(ParameterError, match="不穩定"):
        sp.add_filter(model, from_coefficients([1], [1, -1.2], 200))
    assert len(model.nodes) == before


def test_limits_and_names_match_the_analysis():
    assert (sp.MAX_ORDER, sp.MAX_TAPS) == (filters.MAX_ORDER, filters.MAX_TAPS)
    assert sp._STABLE == filters._STABLE
    assert {k.upper(): v for k, v in sp._BANDS.items()} == {b.name: b.value for b in Band}
    assert {k.upper(): v for k, v in sp._FAMILIES.items()} == {f.name: f.value for f in Family}


def test_library_does_not_load_scipy_signal():
    """scipy.signal 約需 0.5 秒；沒有使用濾波器的模型不應付出這段時間。"""
    code = (
        "import sys\n"
        "from labcontrol.blocks.library import load_library\n"
        "load_library()\n"
        "assert 'scipy.signal' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
