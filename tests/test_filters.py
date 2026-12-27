"""濾波器：和類比原型的公式、雙線性轉換的手算、逐筆計算的差分方程比對。"""

import math
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.filters import (
    Band,
    Family,
    FilterError,
    design_fir,
    design_iir,
    from_coefficients,
)
from labcontrol.analysis.sampling import SamplingError, sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Quantity, Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

LOW, HIGH, PASS, STOP = Band
BUTTER, CHEBYSHEV, BESSEL = Family
CUTOFFS = {LOW: 80.0, HIGH: 80.0, PASS: (60.0, 150.0), STOP: (60.0, 150.0)}
STOPS = {LOW: 160.0, HIGH: 40.0, PASS: (30.0, 260.0), STOP: (80.0, 110.0)}
RATE = 1000.0


def series(values, rate=RATE, unit="V", name="訊號", **more):
    values = np.asarray(values)
    return Variable(name, values, unit, np.arange(len(values)) / rate, **more)


def complex_response(found, hertz):
    response = found.response(hertz)
    return response.magnitude.values * np.exp(1j * np.radians(response.phase.values))


def difference_equation(b, a, x):
    """依定義逐筆計算，開始之前的輸入與輸出都是 0。"""
    y = []
    for n in range(len(x)):
        total = sum(c * x[n - k] for k, c in enumerate(b) if n >= k)
        total -= sum(c * y[n - k] for k, c in enumerate(a) if 0 < k <= n)
        y.append(total / a[0])
    return np.array(y)


# --- IIR 和類比原型的公式比對 ---


def prototype(family, order, s, ripple=1.0):
    """截止角頻率是 1 的類比低通，由教科書的公式計算。"""
    k = np.arange(1, order + 1)
    if family is BUTTER:
        poles = np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order))
        return 1 / np.prod([s - p for p in poles], axis=0)
    if family is CHEBYSHEV:
        epsilon = math.sqrt(10 ** (ripple / 10) - 1)
        mu = math.asinh(1 / epsilon) / order
        theta = np.pi * (2 * k - 1) / (2 * order)
        poles = -math.sinh(mu) * np.sin(theta) + 1j * math.cosh(mu) * np.cos(theta)
        return 1 / (epsilon * 2 ** (order - 1)) / np.prod([s - p for p in poles], axis=0)

    def bessel(s):
        terms = [
            math.factorial(2 * order - i)
            / (2 ** (order - i) * math.factorial(i) * math.factorial(order - i))
            for i in range(order + 1)
        ]
        return terms[0] / sum(c * s**i for i, c in enumerate(terms))

    low, high = 0.0, 100.0  # 以二分法找出 -3 dB 的位置
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if abs(bessel(1j * middle)) ** 2 > 0.5 else (low, middle)
    return bessel(s * low)


def expected(band, family, order, cutoff, hertz):
    """雙線性轉換把 z 平面的頻率 f 對應到類比的 tan(π f / fs)。"""
    s = 1j * np.tan(np.pi * hertz / RATE)
    edges = np.tan(np.pi * np.atleast_1d(cutoff) / RATE)
    if len(edges) == 1:
        ratio = s / edges[0]
    else:
        ratio = (s**2 + edges[0] * edges[1]) / (s * (edges[1] - edges[0]))
    return prototype(family, order, ratio if band in (LOW, PASS) else 1 / ratio)


@pytest.mark.parametrize("family", Family)
@pytest.mark.parametrize("band", Band)
@pytest.mark.parametrize("order", [1, 2, 3, 5, 8])
def test_iir_matches_the_analog_prototype(family, band, order):
    hertz = np.linspace(0.7, RATE / 2 - 0.7, 400)
    found = design_iir(band, CUTOFFS[band], RATE, order, family=family)
    correct = expected(band, family, order, CUTOFFS[band], hertz)
    assert np.abs(complex_response(found, hertz) - correct).max() < 1e-10
    # 實際使用的係數，不只是設計時的零點與極點
    z = np.exp(-2j * np.pi * hertz / RATE)
    used = np.prod(
        [np.polyval(s[2::-1], z) / np.polyval(s[:2:-1], z) for s in found.sections], axis=0
    )
    assert np.abs(used - correct).max() < 1e-10
    assert found.stable and len(found.poles) == order * (2 if band in (PASS, STOP) else 1)


def test_iir_coefficients_match_a_hand_calculation():
    k = math.tan(math.pi * 100 / 1000)
    first = design_iir(LOW, 100, 1000, 1)
    b, a = first.transfer_function()
    assert b == pytest.approx([k / (1 + k)] * 2, rel=1e-14)
    assert a == pytest.approx([1, (k - 1) / (k + 1)], rel=1e-14)
    b, a = design_iir(LOW, 100, 1000, 2).transfer_function()
    size = 1 + math.sqrt(2) * k + k * k
    assert b == pytest.approx(np.array([1, 2, 1]) * k * k / size, rel=1e-13)
    assert a == pytest.approx(
        [1, 2 * (k * k - 1) / size, (1 - math.sqrt(2) * k + k * k) / size], rel=1e-13
    )


@pytest.mark.parametrize("order", [1, 2, 4, 7])
def test_response_at_the_cutoff(order):
    for band, sign in ((LOW, -1), (HIGH, 1)):
        response = design_iir(band, 80, RATE, order).response(80)
        assert response.decibels.values == pytest.approx([10 * math.log10(0.5)], abs=1e-9)
        assert response.phase.values == pytest.approx([sign * 45 * order], abs=1e-9)
        bessel = design_iir(band, 80, RATE, order, family=BESSEL).response(80)
        assert bessel.decibels.values == pytest.approx([10 * math.log10(0.5)], abs=1e-8)
        ripple = design_iir(band, 80, RATE, order, family=CHEBYSHEV, ripple=0.3).response(80)
        assert ripple.decibels.values == pytest.approx([-0.3], abs=1e-9)
    assert design_iir(LOW, 80, RATE, 3, family=CHEBYSHEV).response(80).decibels.values == (
        pytest.approx([-1.0])
    )


def test_ends_of_the_frequency_range():
    low, high = (design_iir(b, 80, RATE, 3).response([0, 500]) for b in (LOW, HIGH))
    assert low.magnitude.values == pytest.approx([1, 0], abs=1e-12)
    assert high.magnitude.values == pytest.approx([0, 1], abs=1e-12)
    assert low.phase.values == pytest.approx([0, -270])
    assert high.phase.values == pytest.approx([270, 0])
    assert design_iir(HIGH, 80, RATE, 1).response(0).decibels.values[0] == -np.inf


@pytest.mark.parametrize("family", Family)
@pytest.mark.parametrize("band", Band)
def test_delay_is_the_slope_of_a_continuous_phase(family, band):
    found = design_iir(band, CUTOFFS[band], RATE, 4, family=family)
    hertz = np.linspace(1, 499, 100_001)
    response = found.response(hertz)
    phase = response.phase.values
    slope = -np.gradient(phase, hertz) / 360
    notch = np.abs(np.diff(phase)) > 1  # 只有帶拒的零點可以有跳變，每個零點 180 度
    assert np.count_nonzero(notch) == (band is STOP)
    if band is STOP:
        assert np.diff(phase)[notch] == pytest.approx([4 * 180], abs=1)
    near = np.convolve(notch, np.ones(5), "same") > 0
    keep = ~np.append(near, False)
    assert np.abs(slope - response.delay.values)[keep][1:-1].max() < 1e-6
    assert response.delay.unit == "s" and response.phase.unit == "deg"


@pytest.mark.parametrize("family", Family)
@pytest.mark.parametrize("band", Band)
def test_lowest_order_that_meets_the_requirement(family, band):
    wanted = 11 if family is BESSEL else 45
    found = design_iir(
        band, CUTOFFS[band], RATE, family=family, stopband=STOPS[band], attenuation=wanted
    )
    order = len(found.poles) // (2 if band in (PASS, STOP) else 1)
    edges = np.atleast_1d(STOPS[band])
    size = [
        np.abs(expected(band, family, n, CUTOFFS[band], edges)).max() for n in (order - 1, order)
    ]
    assert order > 1 and size[1] <= 10 ** (-wanted / 20) < size[0]
    assert f"{order} 階" in found.description
    assert (found.response(edges).decibels.values <= -wanted + 1e-9).all()


def test_first_order_is_enough_for_a_small_attenuation():
    assert len(design_iir(LOW, 80, RATE, stopband=300, attenuation=10).poles) == 1


def test_order_that_can_not_be_reached():
    with pytest.raises(FilterError, match="20 階仍只衰減"):
        design_iir(LOW, 100, 1000, stopband=101, attenuation=60)


def test_low_cutoff_is_accurate_or_refused():
    hertz = np.array([0.005, 0.01, 0.02])
    found = complex_response(design_iir(LOW, 0.01, RATE, 6), hertz)
    assert found == pytest.approx(expected(LOW, BUTTER, 6, 0.01, hertz), abs=1e-6)
    with pytest.raises(FilterError, match="捨入誤差"):
        design_iir(LOW, 1e-4, RATE, 2)


def test_even_order_chebyshev_changes_a_constant():
    found = design_iir(LOW, 80, RATE, 4, family=CHEBYSHEV, ripple=2)
    assert "0.7943 倍" in found.notes[0]
    result = found.apply(series(np.full(50, 5.0))).value.values
    assert result == pytest.approx(np.full(50, 5 * 10 ** (-2 / 20)))
    assert not design_iir(LOW, 80, RATE, 3, family=CHEBYSHEV).notes
    assert design_iir(STOP, (60, 150), RATE, 4, family=CHEBYSHEV).notes
    assert not design_iir(HIGH, 80, RATE, 4, family=CHEBYSHEV).notes


# --- FIR ---


@pytest.mark.parametrize("band", Band)
@pytest.mark.parametrize("attenuation", [21, 40, 60, 100])
def test_fir_meets_the_requirement(band, attenuation):
    found = design_fir(band, CUTOFFS[band], RATE, transition=30, attenuation=attenuation)
    taps = found.numerator
    hertz = np.linspace(0, 500, 20_001)
    z = np.exp(-2j * np.pi * hertz / RATE)
    correct = np.zeros(len(z), complex)
    for c in taps[::-1]:
        correct = correct * z + c
    size = np.abs(correct)
    edges = np.atleast_1d(CUTOFFS[band])
    inside = hertz < edges[0] if len(edges) == 1 else (hertz > edges[0]) & (hertz < edges[1])
    ideal = inside if band in (LOW, PASS) else ~inside
    outside = np.all([np.abs(hertz - e) >= 15 for e in edges], axis=0)
    assert np.abs(size - ideal)[outside].max() <= 10 ** (-attenuation / 20) * (1 + 1e-9)
    assert not found.notes
    assert complex_response(found, hertz) == pytest.approx(correct, abs=1e-12)
    # 對稱的係數：每個頻率的延遲都相同
    assert (taps == taps[::-1]).all() and len(taps) % 2 == 1
    assert found.response().delay.values == pytest.approx((len(taps) - 1) / 2 / RATE)
    assert found.response(edges).magnitude.values == pytest.approx(
        0.5, abs=10 ** (-attenuation / 20)
    )
    assert found.stable and found.pole_radius == 0


def test_fir_with_a_given_number_of_taps():
    chosen = design_fir(LOW, 100, RATE, transition=20)
    count = len(chosen.numerator)
    same = design_fir(LOW, 100, RATE, taps=count)
    assert len(same.numerator) == count
    width = float(same.description.split("過渡帶 ")[1].split(" ")[0])
    assert width == pytest.approx(20, rel=0.05)
    # 沒有達到要求時說明實際的衰減，不悄悄放寬
    noted = [f for n in range(51, 91, 2) if (f := design_fir(PASS, (150, 300), RATE, taps=n)).notes]
    assert noted and all("實際只衰減 5" in f.notes[0] for f in noted)


# --- 自行輸入的係數 ---


def test_coefficients_match_the_difference_equation():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    hertz = np.linspace(0, 500, 101)
    for _ in range(100):
        a = np.poly(rng.uniform(-0.9, 0.9, rng.integers(0, 5))) * rng.choice([-2.0, 0.5, 3.0])
        b = rng.normal(size=rng.integers(1, 6))
        b[: rng.integers(0, len(b))] = 0  # 開頭的 0 是純粹的延遲
        found = from_coefficients(b, np.atleast_1d(a), RATE)
        result = found.apply(series(x), from_zero=True).value.values
        assert result == pytest.approx(difference_equation(b, np.atleast_1d(a), x), abs=1e-9)
        z = np.exp(-2j * np.pi * hertz / RATE)
        correct = np.polyval(b[::-1], z) / np.polyval(np.atleast_1d(a)[::-1], z)
        assert complex_response(found, hertz) == pytest.approx(correct, abs=1e-9)
        fine = found.response(np.linspace(100, 101, 1001))
        slope = -np.gradient(fine.phase.values, fine.frequency.values) / 360
        assert fine.delay.values[1:-1] == pytest.approx(slope[1:-1], abs=1e-6)


def test_default_frequencies_and_half_the_sampling_rate():
    hertz = design_iir(LOW, 80, RATE, 2).response().frequency.values
    assert (len(hertz), hertz[0], hertz[-1]) == (1001, pytest.approx(0.8), 500)
    for rate in range(1, 200):  # 換算單位的捨入誤差不使它超出範圍
        found = from_coefficients([1, 1], [1], rate)
        assert found.response(Quantity(rate * math.pi, "rad/s")).frequency.values == rate / 2


def test_moving_average_and_pure_delay():
    average = from_coefficients([0.2] * 5, [1], RATE)
    response = average.response([0, 50, 200, 250])
    w = np.pi * np.array([50, 200, 250]) / RATE
    assert response.magnitude.values[0] == pytest.approx(1)
    assert response.magnitude.values[1:] == pytest.approx(
        np.abs(np.sin(5 * w) / (5 * np.sin(w))), abs=1e-12
    )
    assert response.delay.values == pytest.approx(0.002)
    delay = from_coefficients([0, 0, 0, 1], [1], RATE).response([0, 100, 500])
    assert delay.phase.values == pytest.approx([0, -108, -540])
    assert delay.delay.values == pytest.approx(0.003)
    # 倍率是負值時，相位由 180 度開始；大於 1 的零點也會反轉正負號
    assert from_coefficients([-1], [1], RATE).response(0).phase.values == pytest.approx([180])
    assert from_coefficients([1, -2], [1], RATE).response(0).phase.values == pytest.approx([180])
    assert from_coefficients([-1, 2], [1], RATE).response(0).phase.values == pytest.approx([0])


@pytest.mark.parametrize(
    ("denominator", "radius"),
    [([1, -1], 1.0), ([1, -2, 1], 1.0), ([1, 0, 1], 1.0), ([1, -1.5], 1.5), ([1, 0, 4], 2.0)],
)
def test_unstable_filters_are_not_used(denominator, radius):
    found = from_coefficients([1], denominator, RATE)
    assert not found.stable and found.pole_radius == pytest.approx(radius)
    assert "不穩定" in found.notes[0]
    for action in (found.response, lambda: found.apply(series([1.0, 2])), lambda: found.transient):
        with pytest.raises(FilterError, match="不穩定"):
            action()
    assert from_coefficients([1], [1, -0.999], RATE).stable


# --- 套用到資料 ---


@pytest.mark.parametrize("band", Band)
def test_sine_changes_as_the_response_says(band):
    t = np.arange(6000) / RATE
    x = series(np.sin(2 * np.pi * 70 * t))
    late = slice(3000, 4000)
    for found in (
        design_iir(band, CUTOFFS[band], RATE, 3),
        design_fir(band, CUTOFFS[band], RATE, transition=40),
    ):
        gain = complex_response(found, 70)[0]
        once = found.apply(x).value
        correct = abs(gain) * np.sin(2 * np.pi * 70 * t + np.angle(gain))
        assert once.values[late] == pytest.approx(correct[late], abs=1e-9)
        twice = found.apply(x, zero_phase=True)
        assert twice.value.values[late] == pytest.approx(abs(gain) ** 2 * x.values[late], abs=1e-9)
        assert "套用兩次" in twice.notes[0]
        assert once.name == "訊號_濾波" and once.unit == "V" and (once.time == x.time).all()


def test_sections_match_the_difference_equation():
    x = np.random.default_rng(4).normal(size=200)
    found = design_iir(PASS, (60, 150), RATE, 3)
    correct = x
    for s in found.sections:
        correct = difference_equation(s[:3], s[3:], correct)
    assert found.apply(series(x), from_zero=True).value.values == pytest.approx(correct, abs=1e-13)


def test_starts_as_if_the_first_value_had_lasted_forever():
    x = np.random.default_rng(5).normal(size=300) + 20
    padded = np.concatenate([np.full(4000, x[0]), x])
    for found in (
        design_iir(LOW, 20, RATE, 4),
        design_iir(HIGH, 20, RATE, 4),
        design_fir(LOW, 60, RATE, transition=50),
        from_coefficients([0.5, 0.2, 0.1], [2, -1.2], RATE),
    ):
        later = found.apply(series(padded), from_zero=True).value.values[4000:]
        assert found.apply(series(x)).value.values == pytest.approx(later, abs=1e-9)


def test_zero_phase_is_the_same_in_both_directions():
    x = np.random.default_rng(6).normal(size=2000)
    found = design_iir(LOW, 40, RATE, 4)
    forward = found.apply(series(x), zero_phase=True).value.values
    backward = found.apply(series(x[::-1]), zero_phase=True).value.values[::-1]
    assert forward[500:1500] == pytest.approx(backward[500:1500], abs=1e-12)
    line = 3 + 0.5 * np.arange(200.0)  # 兩端的延長方式不改變直線
    assert found.apply(series(line), zero_phase=True).value.values == pytest.approx(line, abs=0.02)
    for few in (2, 3, 5):
        assert len(found.apply(series(x[:few]), zero_phase=True).value.values) == few


def test_each_element_is_filtered_separately():
    x = np.random.default_rng(7).normal(size=(200, 2, 3))
    for found in (design_iir(LOW, 40, RATE, 3), design_fir(LOW, 60, RATE, transition=80)):
        for zero_phase in (False, True):
            result = found.apply(series(x), zero_phase=zero_phase).value.values
            one = found.apply(series(x[:, 1, 2]), zero_phase=zero_phase).value.values
            assert result.shape == x.shape
            assert result[:, 1, 2] == pytest.approx(one, abs=1e-14)


def test_transient_is_the_time_until_the_start_no_longer_matters():
    # 一階：脈衝響應是等比級數，剩下的總和是公比的次方
    found = from_coefficients([1], [1, -0.9], RATE)
    assert found.transient == pytest.approx(math.ceil(math.log(0.01) / math.log(0.9)) / RATE)
    assert from_coefficients([1, 1, 1], [1], RATE).transient == pytest.approx(3 / RATE)
    slow = design_iir(LOW, 1, RATE, 2)
    short, enough = (series(np.zeros(n)) for n in (300, 3000))
    assert 0.3 < slow.transient < 3
    assert "短於起始狀態" in slow.apply(short).notes[0]
    assert not slow.apply(enough).notes


def test_temperature_does_not_depend_on_the_unit():
    rng = np.random.default_rng(8)
    celsius = series(25 + rng.normal(size=300), unit="degC", temperature=Temperature.ABSOLUTE)
    kelvin = celsius.to("K")
    low = design_iir(LOW, 50, RATE, 3)
    result = low.apply(celsius).value
    assert result.temperature is Temperature.ABSOLUTE
    assert result.to("K").values == pytest.approx(low.apply(kelvin).value.values)
    high = design_iir(HIGH, 50, RATE, 3).apply(celsius).value
    assert high.temperature is Temperature.DIFFERENCE  # 固定的部分已經移除
    assert high.values == pytest.approx(
        design_iir(HIGH, 50, RATE, 3).apply(kelvin).value.values, abs=1e-9
    )
    chebyshev = design_iir(LOW, 50, RATE, 4, family=CHEBYSHEV)
    with pytest.raises(FilterError, match="隨單位改變"):
        chebyshev.apply(celsius)
    change = celsius.with_unit("degC", Temperature.DIFFERENCE)
    assert chebyshev.apply(change).value.temperature is Temperature.DIFFERENCE


def test_data_that_can_not_be_filtered():
    found = design_iir(LOW, 50, RATE, 2)
    x = np.zeros(100)
    assert (from_coefficients([2], [1], RATE).apply(series(x + 3)).value.values == 6).all()
    broken = x.copy()
    broken[[6, 9]] = np.nan
    cases = [
        (series(broken), "2 筆含有 NaN 或無限大，第一個是第 7 筆"),
        (series(x, rate=500), "取樣率是 500 Hz，濾波器則以 1000 Hz"),
        (series(x > 0, unit=None), "不是實數"),
        (series(x.astype(int), unit=None, enum=EnumSpec("狀態", {0: "關"})), "不是實數"),
        (series(x + 1j), "不是實數"),
    ]
    for variable, message in cases:
        with pytest.raises(FilterError, match=message):
            found.apply(variable)
    with pytest.raises(FilterError, match="不能同時"):
        found.apply(series(x), zero_phase=True, from_zero=True)
    with pytest.raises(SamplingError, match="不是時間序列"):
        found.apply(Variable("a", x))
    found.apply(series(x, rate=1000.5))  # 時鐘的誤差


def test_the_block_gives_the_same_result():
    """合併的係數可以直接填入「離散轉移函數」模組。"""
    b, a = design_iir(LOW, 30, 1000, 3).transfer_function()
    model = Model(load_library())
    source = model.add("labcontrol.sources.sine", "輸入", {"amplitude": 2.0, "frequency": 25.0})
    settings = {"numerator": b, "denominator": a, "period": 1e-3}
    block = model.add("labcontrol.discrete.transfer_function", "濾波器", settings)
    model.connect((source, "y"), (block, "u"))
    rows = []
    with Simulation(compile_model(model), 1e-3, "rk4") as simulation:
        simulation.run(0.5, lambda s: rows.append((s.time, *s.signals)))
    time, x, y = (np.array(column) for column in zip(*rows, strict=True))
    given = Variable("x", x, None, time)
    found = design_iir(LOW, 30, 1000, 3).apply(given, from_zero=True).value.values
    assert np.abs(found).max() > 0.5
    assert y == pytest.approx(found, abs=1e-12)


def test_merging_is_refused_when_it_changes_the_filter():
    steep = design_iir(LOW, 1, RATE, 10)
    with pytest.raises(FilterError, match="係數的捨入誤差"):
        steep.transfer_function()
    b, a = design_fir(LOW, 100, RATE, transition=80).transfer_function()
    assert len(a) == len(b) and a[0] == 1 and not a[1:].any()


# --- 輸入 ---


def test_units_of_frequency():
    correct = design_iir(LOW, 50, 1000, 2).sections
    for cutoff in (
        Quantity(0.05, "kHz"),
        Quantity(100 * math.pi, "rad/s"),
        Quantity(3000, "rpm"),
        Variable("fc", np.array(50.0), "Hz"),
    ):
        found = design_iir(LOW, cutoff, Quantity(1, "kHz"), 2).sections
        assert found == pytest.approx(correct, rel=1e-13)
    band = design_iir(PASS, (50, Quantity(0.1, "kHz")), 1000, 2).edges
    assert band == pytest.approx((50, 100))
    assert design_iir(PASS, Quantity([50, 100], "Hz"), 1000, 2).edges == (50, 100)
    response = design_iir(LOW, 50, 1000, 2).response(Quantity([0.05, 0.1], "kHz"))
    assert response.frequency.values == pytest.approx([50, 100])


@pytest.mark.parametrize(
    ("action", "message"),
    [
        (lambda: design_iir("low", 50, 1000, 2), "沒有頻帶"),
        (lambda: design_iir(LOW, 50, 1000, 2, family="butter"), "沒有種類"),
        (lambda: design_iir(LOW, 500, 1000, 2), "不在 0 到取樣率的一半"),
        (lambda: design_iir(LOW, 0, 1000, 2), "不在 0 到取樣率的一半"),
        (lambda: design_iir(LOW, (50, 60), 1000, 2), "低通需要 1 個"),
        (lambda: design_iir(PASS, 50, 1000, 2), "帶通需要 2 個"),
        (lambda: design_iir(PASS, (60, 50), 1000, 2), "順序不對"),
        (lambda: design_iir(PASS, (50, 50), 1000, 2), "兩者相同"),
        (lambda: design_iir(LOW, Quantity(5, "m"), 1000, 2), "「m」不是頻率"),
        (lambda: design_iir(LOW, "50", 1000, 2), "不是實數"),
        (lambda: design_iir(LOW, math.nan, 1000, 2), "NaN"),
        (lambda: design_iir(LOW, 50, 0, 2), "取樣率 0 Hz"),
        (lambda: design_iir(LOW, 50, [1000, 2000], 2), "取樣率不是一個數字"),
        (lambda: design_iir(LOW, 50, 1000), "沒有指定階數"),
        (lambda: design_iir(LOW, 50, 1000, stopband=90), "沒有指定階數"),
        (lambda: design_iir(LOW, 50, 1000, 2, stopband=90, attenuation=40), "已經指定階數"),
        (lambda: design_iir(LOW, 50, 1000, 0), "階數 0"),
        (lambda: design_iir(LOW, 50, 1000, 21), "階數 21"),
        (lambda: design_iir(LOW, 50, 1000, True), "階數 True"),
        (lambda: design_iir(LOW, 50, 1000, 2, ripple=1), "沒有漣波"),
        (lambda: design_iir(LOW, 50, 1000, 2, family=CHEBYSHEV, ripple=0), "漣波 0"),
        (lambda: design_iir(LOW, 50, 1000, stopband=40, attenuation=40), "必須高於"),
        (lambda: design_iir(HIGH, 50, 1000, stopband=60, attenuation=40), "必須低於"),
        (lambda: design_iir(PASS, (50, 90), 1000, stopband=(60, 99), attenuation=40), "外側"),
        (lambda: design_iir(PASS, (50, 90), 1000, stopband=(40, 80), attenuation=40), "外側"),
        (lambda: design_iir(STOP, (50, 90), 1000, stopband=(40, 80), attenuation=40), "內側"),
        (lambda: design_iir(STOP, (50, 90), 1000, stopband=(60, 99), attenuation=40), "內側"),
        (lambda: design_fir(LOW, 50, 1000), "其中一個"),
        (lambda: design_fir(LOW, 50, 1000, transition=20, taps=51), "其中一個"),
        (lambda: design_fir(LOW, 50, 1000, taps=50), "是偶數"),
        (lambda: design_fir(LOW, 50, 1000, transition=0), "必須大於 0"),
        (lambda: design_fir(LOW, 50, 1000, transition=101), "不超過 100 Hz"),
        (lambda: design_fir(HIGH, 450, 1000, transition=101), "不超過 100 Hz"),
        (lambda: design_fir(PASS, (200, 230), 1000, transition=31), "不超過 30 Hz"),
        (lambda: design_fir(LOW, 5, 1000, taps=11), "不超過 10 Hz"),
        (lambda: design_fir(LOW, 50, 1000, transition=0.01), "超過上限 10,001 點"),
        (lambda: design_fir(LOW, 50, 1000, transition=20, attenuation=10), "衰減 10"),
        (lambda: from_coefficients([1], [0, 1], 1000), "第一個係數是 0"),
        (lambda: from_coefficients([0, 0], [1], 1000), "分子全部是 0"),
        (lambda: from_coefficients([], [1], 1000), "分子不是一列實數"),
        (lambda: from_coefficients([1], [[1, 2], [3]], 1000), "分母不是一列實數"),
        (lambda: from_coefficients([1] * 52, [1], 1000), "超過 51 個"),
        (lambda: from_coefficients([1, math.inf], [1], 1000), "無限大"),
        (lambda: from_coefficients([1e300], [1e-300], 1000), "相差太多"),
        (lambda: design_iir(LOW, 50, 1000, 2).response([10, 501]), "頻率 501 Hz 不在"),
        (lambda: design_iir(LOW, 50, 1000, 2).response(-1), "頻率 -1 Hz 不在"),
        (lambda: design_iir(LOW, 50, 1000, 2).response([]), "不是一維"),
    ],
)
def test_unusable_settings_are_explained(action, message):
    with pytest.raises(FilterError, match=message) as error:
        action()
    assert error.value.fix


def test_sampling_rate():
    t = np.arange(1000) * 0.01
    assert sampling_rate(Variable("a", t, None, t)) == pytest.approx(100)
    rounded = np.round(np.arange(1000) / 300, 5)  # 檔案中的時間只有有限的位數
    assert sampling_rate(Variable("a", t, None, rounded)) == pytest.approx(300, rel=1e-4)
    missing = np.delete(t, 500)
    with pytest.raises(SamplingError, match="第 500 筆到第 501 筆是 0.02 秒"):
        sampling_rate(Variable("a", missing, None, missing))
    drift = t * (1 + 1e-5 * np.arange(1000))  # 每個間隔都很接近，但累積後偏離
    with pytest.raises(SamplingError, match="間隔不固定"):
        sampling_rate(Variable("a", t, None, drift))
    with pytest.raises(SamplingError, match="只有 1 筆"):
        sampling_rate(Variable("a", [1.0], None, [0.0]))


def test_results_can_not_be_changed():
    for found in (design_iir(LOW, 50, 1000, 2), design_fir(LOW, 50, 1000, transition=40)):
        with pytest.raises(ValueError, match="read-only"):
            found.numerator[0] = 1


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 濾波器設計\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
