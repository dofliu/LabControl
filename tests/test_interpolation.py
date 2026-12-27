"""內插：和獨立的聯立方程式、有理數及公式比對，並確認時間對齊與不可靠結果的說明。"""

import itertools
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis import interpolation
from labcontrol.analysis.interpolation import (
    InterpolationError,
    Method,
    interpolate,
    resample,
    select_time,
)
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature

LINEAR, MONOTONE, SPLINE, PREVIOUS = Method
SMOOTH = (LINEAR, MONOTONE, SPLINE)


def var(name, values, unit=None, **more):
    return Variable(name, np.asarray(values), unit, **more)


def values(x, y, at, method=LINEAR, **more):
    return interpolate(var("x", x), var("y", y), var("at", at), method, **more).value.values


def random_points(rng, count):
    return np.cumsum(rng.uniform(0.2, 3, count)) - 5, rng.normal(size=count)


# --- 和獨立的依據比對 ---


def test_linear_matches_rational_arithmetic():
    rng = np.random.default_rng(1)
    for count in (2, 3, 30):
        x, y = random_points(rng, count)
        at = rng.uniform(x[0], x[-1], 50)
        for t, found in zip(at, values(x, y, at), strict=True):
            i = next(k for k in range(count - 1) if x[k] <= t <= x[k + 1])
            a, b, c, d, e = map(Fraction, (x[i], x[i + 1], y[i], y[i + 1], t))
            assert found == pytest.approx(float(c + (e - a) / (b - a) * (d - c)), abs=1e-14)


def spline_by_equations(x, y, at):
    """每段一個三次式，由通過兩端、一次與二次導數連續、兩端第二點三次導數連續的條件求解。"""
    n = len(x) - 1
    rows, right = [], []

    def row(*parts):
        line = np.zeros(4 * n)
        for piece, coefficients in parts:
            line[4 * piece : 4 * piece + 4] = coefficients
        rows.append(line)

    for i in range(n):
        h = x[i + 1] - x[i]
        row((i, [1, 0, 0, 0]))
        row((i, [1, h, h**2, h**3]))
        right += [y[i], y[i + 1]]
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        row((i, [0, 1, 2 * h, 3 * h**2]), (i + 1, [0, -1, 0, 0]))
        row((i, [0, 0, 2, 6 * h]), (i + 1, [0, 0, -2, 0]))
        right += [0, 0]
    row((0, [0, 0, 0, 1]), (1, [0, 0, 0, -1]))
    row((n - 2, [0, 0, 0, 1]), (n - 1, [0, 0, 0, -1]))
    right += [0, 0]
    c = np.linalg.solve(np.array(rows), np.array(right)).reshape(n, 4)
    piece = np.clip(np.searchsorted(x, at) - 1, 0, n - 1)
    return np.array([np.polyval(c[i][::-1], t - x[i]) for i, t in zip(piece, at, strict=True)])


def test_spline_matches_the_defining_equations():
    rng = np.random.default_rng(2)
    for count in (4, 5, 12):
        x, y = random_points(rng, count)
        at = rng.uniform(x[0], x[-1], 60)
        expected = spline_by_equations(x, y, at)
        size = np.abs(expected).max()
        assert values(x, y, at, SPLINE) == pytest.approx(expected, abs=1e-9 * size)


def monotone_by_formula(x, y, t):
    """Fritsch 與 Butland 的斜率公式與三次 Hermite 多項式。"""
    h = np.diff(x)
    d = np.diff(y) / h
    slope = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            slope[i] = (a + b) / (a / d[i - 1] + b / d[i])

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        return 3 * d0 if d0 * d1 <= 0 and abs(s) > 3 * abs(d0) else s

    slope[0] = end(h[0], h[1], d[0], d[1])
    slope[-1] = end(h[-1], h[-2], d[-1], d[-2])
    i = min(int(np.searchsorted(x, t, side="right")) - 1, len(x) - 2)
    s = (t - x[i]) / h[i]
    return (
        (1 + 2 * s) * (1 - s) ** 2 * y[i]
        + s * (1 - s) ** 2 * h[i] * slope[i]
        + s**2 * (3 - 2 * s) * y[i + 1]
        - s**2 * (1 - s) * h[i] * slope[i + 1]
    )


def test_monotone_matches_the_formula_and_never_overshoots():
    rng = np.random.default_rng(3)
    for count in (3, 6, 40):
        x, y = random_points(rng, count)
        at = np.sort(rng.uniform(x[0], x[-1], 400))
        found = values(x, y, at, MONOTONE)
        assert found == pytest.approx([monotone_by_formula(x, y, t) for t in at], abs=1e-12)
        i = np.searchsorted(x, at) - 1
        assert (found >= np.minimum(y[i], y[i + 1]) - 1e-12).all()
        assert (found <= np.maximum(y[i], y[i + 1]) + 1e-12).all()


@pytest.mark.parametrize(("method", "order"), [(LINEAR, 2), (SPLINE, 4)])
def test_error_shrinks_at_the_theoretical_rate(method, order):
    """間隔減半時，線性的誤差約為 1/4，樣條約為 1/16。"""
    at = np.linspace(0.5, 2.5, 5001)  # 樣條在兩端的誤差較大，只看中間
    errors = []
    for count in (31, 61):
        x = np.linspace(0, 3, count)
        errors.append(np.abs(values(x, np.sin(2 * x), at, method) - np.sin(2 * at)).max())
    assert errors[0] / errors[1] == pytest.approx(2**order, rel=0.1)
    if method is LINEAR:  # 上限是 h²/8 乘上二次導數
        assert errors[0] == pytest.approx(0.1**2 / 8 * 4, rel=0.01)


def test_cubic_is_reproduced_from_four_points():
    x = np.array([0.0, 1, 2.5, 4])
    at = np.linspace(0, 4, 30)
    expected = 1 - 2 * at + 0.5 * at**3
    assert values(x, 1 - 2 * x + 0.5 * x**3, at, SPLINE) == pytest.approx(expected, abs=1e-12)


# --- 資料點與範圍 ---


@pytest.mark.parametrize("method", list(Method))
def test_known_points_are_returned_exactly(method):
    rng = np.random.default_rng(4)
    x, y = random_points(rng, 50)
    assert (values(x, y, x, method) == y).all()
    mixed = rng.permutation(50)  # 資料點與要求的位置都不必排序
    assert (values(x[mixed], y[mixed], x[::-1], method) == y[::-1]).all()


def test_previous_value():
    assert values([0, 1, 2], [5, 6, 7], [0, 0.99, 1, 1.5, 2], PREVIOUS).tolist() == [5, 5, 6, 6, 7]
    assert values([3], [5], 3.0, PREVIOUS) == 5


@pytest.mark.parametrize("method", list(Method))
def test_rounding_does_not_select_the_wrong_point(method):
    """0.1 的倍數和文字檔讀到的時刻相差捨入誤差，仍視為同一點。"""
    known = np.array([float(f"{k / 10:.1f}") for k in range(100)])
    data = np.arange(100.0) % 7
    for at in (0.1 * np.arange(100), np.cumsum(np.full(100, 0.1)) - 0.1):
        assert (at != known).any()
        assert (values(known, data, at, method) == data).all()
    result = resample(var("y", data, time=known), step=0.1, method=method)
    assert (result.variables[0].values == data).all()
    # 時間的數值很大時，最小刻度比間隔的 10⁻⁹ 大。
    late = 1.7e9 + 0.001 * np.arange(100)
    for at in (np.nextafter(late, 0), np.nextafter(late, 2e9)):
        assert (values(late, data, at, method) == data).all()
    assert values([0, 1, 2, 3], [5, 6, 7, 8], [-1e-10, 3 + 1e-10], method).tolist() == [5, 8]
    # 真正不同的時刻不受影響。
    near = values([0, 1, 2, 3], [0, 1, 2, 3], [1 - 1e-6], method)
    assert near == (0 if method is PREVIOUS else pytest.approx(1 - 1e-6, abs=1e-12))


def test_outside_is_refused_or_marked():
    x, y = var("壓力", [1.0, 2, 3], "bar"), var("電壓", [1.0, 2, 4], "V")
    at = var("讀值", [0.5, 1.5, 3.5], "bar")
    with pytest.raises(InterpolationError, match="有 2 個值超出.*1 到 3，第一個是第 1 筆的 0.5"):
        interpolate(x, y, at)
    result = interpolate(x, y, at, outside_as_nan=True)
    np.testing.assert_array_equal(result.value.values, [np.nan, 1.5, np.nan])
    assert "已填入 NaN" in result.notes[0]
    everything = interpolate(x, y, var("讀值", [9.0], "bar"), outside_as_nan=True)
    assert np.isnan(everything.value.values).all()
    switch = var("開關", [True, False, True])
    with pytest.raises(InterpolationError, match="不能以 NaN 表示") as caught:
        interpolate(x, switch, at, PREVIOUS, outside_as_nan=True)
    assert "outside_as_nan" not in caught.value.fix


def test_converted_ends_are_still_inside():
    rng = np.random.default_rng(5)
    for _ in range(100):
        x = var("x", np.sort(rng.uniform(0.1, 1, 5)), "m")
        y = var("y", rng.normal(size=5))
        result = interpolate(x, y, x.to("ft"))
        assert (result.value.values == y.values).all()


# --- 單位、型別與維度 ---


def test_units_and_names():
    x, y = var("位移", [0.0, 10, 20], "mm"), var("力", [0.0, 5, 20], "N", note="校正")
    result = interpolate(x, y, var("a", 0.015, "m")).value
    assert (result.name, result.unit, result.note) == ("力_內插", "N", "校正")
    assert result.values.shape == () and result.values == pytest.approx(12.5)
    with pytest.raises(WorkspaceError, match="「a」沒有指定單位"):
        interpolate(x, y, var("a", 5.0))
    with pytest.raises(WorkspaceError, match="「位移」沒有指定單位"):
        interpolate(var("位移", [0.0, 1, 2]), y, var("a", 1.0, "m"))
    with pytest.raises(Exception, match="s"):
        interpolate(x, y, var("a", 5.0, "s"))
    warm = var("T", [0.0, 50, 100], "degC", temperature=Temperature.ABSOLUTE)
    at = var("T2", [298.15], "K", temperature=Temperature.ABSOLUTE)
    assert interpolate(warm, y, at).value.values == pytest.approx([2.5])
    with pytest.raises(WorkspaceError, match="一個是溫度，另一個是溫差"):
        interpolate(warm, y, var("d", [25.0], "K", temperature=Temperature.DIFFERENCE))
    with pytest.raises(WorkspaceError, match="一個是溫度，另一個是溫差"):
        interpolate(warm, y, var("d", [25.0], "degC", temperature=Temperature.DIFFERENCE))
    back = interpolate(y, warm, var("F", [2.5], "N")).value
    assert back.values == pytest.approx([25]) and back.temperature is Temperature.ABSOLUTE


def test_time_of_the_result():
    t = np.array([0.0, 1, 2])
    y = var("y", [0.0, 2, 8], "V", time=t)
    result = interpolate(None, y, var("t", [500, 1500], "ms")).value
    assert result.values == pytest.approx([1, 5]) and result.time is None
    # 由校正表換算一個時間序列，結果也是時間序列。
    voltage = var("u", [0.5, 1.5], "V", time=[7.0, 9])
    result = interpolate(var("x", [0.0, 1, 2], "V"), var("p", [0.0, 10, 40], "bar"), voltage).value
    assert result.values == pytest.approx([5, 25]) and result.time.tolist() == [7, 9]


@pytest.mark.parametrize("method", list(Method))
def test_vectors_and_matrices_match_each_element(method):
    rng = np.random.default_rng(6)
    x, _ = random_points(rng, 9)
    data = rng.normal(size=(9, 2, 3))
    at = var("at", rng.uniform(x[0], x[-1], 7), time=np.arange(7.0))
    found = interpolate(var("x", x, time=x), var("y", data, time=x), at, method).value.values
    assert found.shape == (7, 2, 3)
    for i, j in itertools.product(range(2), range(3)):
        assert found[:, i, j] == pytest.approx(values(x, data[:, i, j], at.values, method))


def test_complex_values():
    x = np.arange(6.0)
    y = np.exp(1j * x)
    at = np.linspace(0, 5, 17)
    for method in (LINEAR, SPLINE):
        found = values(x, y, at, method)
        assert found.real == pytest.approx(values(x, y.real, at, method), abs=1e-14)
        assert found.imag == pytest.approx(values(x, y.imag, at, method), abs=1e-14)
    with pytest.raises(InterpolationError, match="複數"):
        values(x, y, at, MONOTONE)


def test_switches_and_states_have_no_values_in_between():
    mode = EnumSpec("模式", {0: "停止", 1: "手動", 5: "自動"})
    state = var("模式", [0, 5, 1], enum=mode, time=[0, 1, 2])
    switch = var("開關", [True, False, True], time=[0, 1, 2])
    at = var("t", [0.5, 1.5, 2], "s")
    for discrete, expected in ((state, [0, 5, 1]), (switch, [True, False, True])):
        for method in SMOOTH:
            with pytest.raises(InterpolationError, match="沒有意義"):
                interpolate(None, discrete, at, method)
        result = interpolate(None, discrete, at, PREVIOUS).value
        assert result.values.tolist() == expected and result.enum is discrete.enum
        assert result.values.dtype == discrete.values.dtype


# --- 換到相同的時刻 ---


def test_resample_at_a_fixed_step():
    a = var("a", [0.0, 1, 2, 3], "V", time=[0.0, 1, 2, 3])
    b = var("b", [10.0, 30], "A", time=[0.5, 2.5])
    switch = var("s", [False, True], time=[0.0, 1.5])
    # 沿用前值的最後一筆只到 1.5 秒，因此共同的時段是 0.5 到 1.5 秒。
    result = resample([a, b, switch], step=0.25)
    assert result.time.tolist() == [0.5, 0.75, 1, 1.25, 1.5]
    first, second, third = result.variables
    assert first.values == pytest.approx(result.time) and first.unit == "V"
    assert second.values == pytest.approx(10 * result.time + 5) and second.name == "b_重取樣"
    assert third.values.tolist() == [False] * 4 + [True]
    assert all((v.time == result.time).all() for v in result.variables)
    Workspace([a, b, switch]).add(*result.variables)
    assert result.notes == ()


def test_resample_at_the_moments_of_another():
    a = var("a", [0.0, 1, 4, 9], time=[0.0, 1, 2, 3])
    b = var("b", [1.0, 2, 3, 4], time=[-1, 0.5, 2, 3.5])
    result = resample([a, b], like=b)
    assert result.time.tolist() == [0.5, 2]
    assert result.variables[0].values.tolist() == [0.5, 4]
    assert result.variables[1].values.tolist() == [2, 3]
    assert "4 個時刻中，有 2 個" in result.notes[0]
    assert resample(a, like=a).time.tolist() == [0, 1, 2, 3]  # 包含兩端
    assert resample(a, like=a).notes == ()
    alone = resample(a, like=b)  # like 不必是其中一個變數
    assert alone.time.tolist() == [0.5, 2] and len(alone.variables) == 1


def test_resampled_signals_match_the_known_waveform():
    rng = np.random.default_rng(7)
    fast = np.sort(rng.uniform(0, 2, 2000))
    slow = np.linspace(0.013, 1.97, 150)
    a = var("a", np.sin(5 * fast), time=fast)
    b = var("b", np.cos(3 * slow), time=slow)
    result = resample([a, b], step=0.002, method=SPLINE)
    assert result.variables[0].values == pytest.approx(np.sin(5 * result.time), abs=1e-5)
    assert result.variables[1].values == pytest.approx(np.cos(3 * result.time), abs=1e-6)


def test_last_moment_is_kept():
    for count, step, offset in itertools.product((2, 11, 1001), (0.1, 0.007, 1 / 3), (0, 1.7e9)):
        time = offset + step * np.arange(count)
        result = resample(var("y", np.arange(float(count)), time=time), step=step)
        assert len(result.time) == count and result.time[-1] <= time[-1]
        assert result.variables[0].values == pytest.approx(np.arange(count), abs=1e-3)
    assert len(resample(var("y", [0.0, 1], time=[0, 1]), step=0.3).time) == 4
    rng = np.random.default_rng(8)
    beyond = 0
    for _ in range(200):
        start, step, count = rng.uniform(0, 5), rng.uniform(0.001, 0.1), int(rng.integers(2, 99))
        stop = np.nextafter(start + step * (count - 1), 0)
        time = resample(var("y", [0.0, 1], time=[start, stop]), step=step).time
        assert len(time) == count and time[-1] <= stop
        beyond += start + step * (count - 1) > stop
    assert beyond  # 確實有累加後略為超出的情形


def test_moments_without_overlap():
    a, b = var("a", [0.0, 1], time=[0, 1]), var("b", [0.0, 1], time=[5, 6])
    with pytest.raises(InterpolationError, match="「b」由 5 秒開始，「a」到 1 秒為止"):
        resample([a, b], step=0.1)
    with pytest.raises(InterpolationError, match="「b」在共同的時段 0 到 1 秒沒有資料"):
        resample(a, like=b)
    touching = resample([a, var("c", [3.0, 4], time=[1, 2])], step=0.1)
    assert touching.time.tolist() == [1] and touching.variables[1].values.tolist() == [3]


# --- 可能不可靠的結果 ---


def test_missing_samples_are_skipped_and_reported():
    t = np.arange(20.0)
    data = 2 * t
    data[[3, 4]] = np.nan
    result = interpolate(None, var("y", data, time=t), var("t", [3.5, 4], "s"))
    assert result.value.values == pytest.approx([7, 8])
    assert result.notes == ("「y」有 2 筆含有 NaN，已略過，由前後的資料內插",)
    data[5:9] = np.nan  # 連續缺少 6 筆，間隔是一般的 7 倍
    long = var("y", data, time=t)
    notes = interpolate(None, long, var("t", [1.5, 3.5, 5.5, 9], "s")).notes
    assert "有 2 個結果位於缺少資料的時段" in notes[1] and "2 到 9 秒" in notes[1]
    assert len(interpolate(None, long, var("t", [1.5, 2, 9], "s")).notes) == 1
    assert any("缺少資料" in note for note in resample(long, step=0.5).notes)
    few = var("y", np.arange(5.0), time=[0, 1, 2, 3, 20])
    assert "3 到 20 秒" in interpolate(None, few, var("t", 9.0, "s")).notes[0]
    # 向量的其中一個元素缺值時略過整筆；開頭缺值時沒有資料可以使用。
    pair = var("p", [[np.nan, 0], [1, 1], [2, 2.0]], time=[0, 1, 2])
    assert resample(pair, step=0.5).time.tolist() == [1, 1.5, 2]


def test_uneven_calibration_points_are_not_a_gap():
    x = np.array([1.0, 2, 3, 100])
    assert interpolate(var("x", x), var("y", x), var("a", [50.0])).notes == ()


def test_fewer_samples_than_the_data():
    t = np.arange(0, 1, 0.001)
    y = var("y", np.sin(2 * np.pi * 95 * t), time=t)
    slow = resample(y, step=0.01)
    assert "會變成不存在的低頻" in slow.notes[0]
    # 95 Hz 以 100 Hz 取樣後，和 5 Hz 反相的正弦相同。
    false = -np.sin(2 * np.pi * 5 * slow.time)
    assert slow.variables[0].values == pytest.approx(false, abs=1e-9)
    assert resample(y, step=0.001).notes == resample(y, step=0.0005).notes == ()


def test_section_keeps_both_ends_despite_rounding():
    time = np.arange(11) * 0.1  # 第 4 筆是 0.30000000000000004，第 8 筆是 0.7000000000000001
    y = var("y", np.arange(11.0), "V", time=time)
    done = select_time(y, 0.3, 0.7)
    (part,) = done.variables
    assert part.name == "y_區段" and part.unit == "V" and done.notes == ()
    assert part.values.tolist() == [3, 4, 5, 6, 7]
    assert np.array_equal(part.time, time[3:8])
    (part,) = select_time(y, 0.3 + 1e-6, 0.7 - 1e-6).variables
    assert part.values.tolist() == [4, 5, 6]
    assert select_time(y, stop=0.25).variables[0].values.tolist() == [0, 1, 2]
    assert select_time(y, 0.95).variables[0].values.tolist() == [10]
    assert np.array_equal(select_time(y).variables[0].values, y.values)


def test_section_moves_every_variable_by_the_same_time():
    a = var("a", np.arange(5.0), time=[0.0, 1, 2, 3, 4])
    b = var("b", [[1, 2], [3, 4], [5, 6]], time=[0.5, 2.5, 4.5])
    first, second = select_time([a, b], 1.5, from_zero=True).variables
    assert first.time.tolist() == [0.5, 1.5, 2.5] and first.values.tolist() == [2, 3, 4]
    assert second.time.tolist() == [1.0, 3.0] and second.values.tolist() == [[3, 4], [5, 6]]
    # 沒有指定開始，或開始早於資料時，最早的一筆是 0。
    late = [replace(v, time=v.time + 10) for v in (a, b)]
    for start in (None, 3.0):
        first, second = select_time(late, start, from_zero=True).variables
        assert first.time[0] == 0.0 and second.time[0] == 0.5
    time = np.arange(11) * 0.1
    (part,) = select_time(var("y", time, time=time), time[3] + 1e-16, from_zero=True).variables
    assert part.time[0] == 0.0  # 捨入誤差不產生負的時間


def test_section_of_other_kinds_and_missing_values():
    time = [0.0, 1, 2]
    mode = EnumSpec("模式", {0: "停", 1: "開"})
    given = [
        var("a", [True, False, True], time=time),
        var("b", [0, 1, 1], time=time, enum=mode),
        var("c", [1j, 2, 3], time=time),
        var("d", [np.nan, np.nan, 1], time=time),
    ]
    a, b, c, d = select_time(given, stop=1).variables
    assert a.values.tolist() == [True, False] and b.enum is mode and c.values[0] == 1j
    assert np.isnan(d.values).all()


def test_section_longer_than_the_data_is_reported():
    y = var("y", [1.0, 2, 3], time=[1.0, 2, 3])
    assert "由 1 秒才開始，只到 3 秒" in select_time(y, 0, 5).notes[0]
    assert "由 1 秒才開始，沒有" in select_time(y, 0, 3).notes[0]
    assert select_time(y, 1, 3).notes == ()


@pytest.mark.parametrize(
    "given, limits, message",
    [
        ([], (), "沒有指定變數"),
        (var("y", [1.0]), (), "不是時間序列"),
        (var("y", [], time=[]), (), "沒有資料"),
        (var("y", [1.0, 2], time=[0, 1]), (1, 1), "沒有早於"),
        (var("y", [1.0, 2], time=[0, 1]), (2, 3), "時間是 0 到 1 秒"),
        (var("y", [1.0, 2], time=[0, 1]), (0.2, 0.8), "沒有資料"),
        (var("y", [1.0, 2], time=[0, 1]), (np.nan,), "開始的時間 nan"),
        (var("y", [1.0, 2], time=[0, 1]), (None, "2"), "結束的時間"),
    ],
)
def test_refused_section(given, limits, message):
    with pytest.raises(InterpolationError, match=message):
        select_time(given, *limits)


def test_spline_overshoot_is_reported():
    x = np.arange(10.0)
    step = np.where(x < 5, 0.0, 1.0)
    at = var("a", np.linspace(0, 9, 200))
    result = interpolate(var("x", x), var("y", step), at, SPLINE)
    assert result.value.values.max() > 1.1
    assert "改用保形三次（Method.MONOTONE）" in result.notes[0]
    assert interpolate(var("x", x), var("y", step), at, MONOTONE).notes == ()
    # 突然改變的前後都會起伏；和資料的大小無關，向量與複數檢查每個部分。
    for wanted, size in itertools.product((4.0 - 0.3, 5.3), (1e-6, 1.0, 1e6)):
        for data in (step, np.stack([x, step], axis=1), x + 1j * step, step + 1j * x):
            found = interpolate(var("x", x), var("y", size * data), var("a", wanted), SPLINE)
            assert "明顯的起伏" in found.notes[0]
    fine = np.arange(0, 20, 0.5)  # 平滑的波峰本來就會高於相鄰兩點
    for data in (np.sin(2 * fine), 100 * np.exp(2j * fine)):
        assert interpolate(var("x", fine), var("y", data), at, SPLINE).notes == ()
    assert interpolate(var("x", x), var("y", step), var("a", x), SPLINE).notes == ()
    flat = interpolate(var("x", x), var("y", np.full(10, 0.1)), at, SPLINE)
    assert flat.notes == ()


# --- 不合規定的輸入 ---


@pytest.mark.parametrize(
    ("x", "y", "at", "options", "message"),
    [
        (None, var("y", [1.0, 2]), var("a", 1.0), {}, "不是時間序列"),
        (var("x", [1.0, 2]), var("y", [1.0, 2, 3]), var("a", 1.0), {}, "有 2 筆，「y」有 3 筆"),
        (var("x", 1.0), var("y", 1.0), var("a", 1.0), {}, "有 1 筆"),
        (var("x", [2.0, 1, 2]), var("y", [1.0, 2, 3]), var("a", 1.0), {}, "第 1 筆與第 3 筆都是 2"),
        (var("x", [1.0, np.nan]), var("y", [1.0, 2]), var("a", 1.0), {}, "「x」含有 1 個 NaN"),
        (var("x", [1.0, 2]), var("y", [1.0, 2]), var("a", [1, np.inf]), {}, "「a」含有 1 個 NaN"),
        (var("x", [1.0, 2]), var("y", [1.0, 2]), var("a", []), {}, "「a」沒有資料"),
        (var("x", [1.0, 2]), var("y", [1.0, 2]), var("a", [[1.0]]), {}, "不是一個實數"),
        (var("x", [1j, 2]), var("y", [1.0, 2]), var("a", 1.0), {}, "不是一個實數"),
        (var("x", [1.0, 2]), var("y", [1.0, np.inf]), var("a", 1.0), {}, "x 2 處是無限大"),
        (var("x", [1.0, 2]), var("y", [1.0, np.nan]), var("a", 1.0), {}, "只有 1 筆"),
        (
            var("x", [1.0, 2, 3]),
            var("y", [1.0, 2, 3]),
            var("a", 1.0),
            {"method": SPLINE},
            "三次樣條至少需要 4 筆",
        ),
        (var("x", [1.0, 2]), var("y", [1.0, 2]), var("a", 1.0), {"method": "線性"}, "沒有內插方法"),
        (var("x", [1.0, 2]), var("y", [-1e308, 1e308]), var("a", 1.5), {}, "超出浮點數的範圍"),
        (
            var("x", [1.0, 2], time=[0, 1]),
            var("y", [1.0, 2], time=[0, 2]),
            var("a", 1.0),
            {},
            "時刻不同",
        ),
    ],
)
def test_refused_input(x, y, at, options, message):
    with pytest.raises(InterpolationError, match=message) as caught:
        interpolate(x, y, at, **options)
    assert caught.value.fix


def test_refused_resampling(monkeypatch):
    y = var("y", [0.0, 1], time=[0, 1])
    for given, options, message in [
        ([], {"step": 1}, "沒有指定變數"),
        (y, {}, "必須指定其中一個"),
        (y, {"step": 1, "like": y}, "必須指定其中一個"),
        (var("z", [1.0, 2]), {"step": 1}, "「z」不是時間序列"),
        (y, {"like": var("z", [1.0, 2])}, "「z」不是時間序列"),
        (var("z", [], time=[]), {"step": 1}, "「z」沒有資料"),
        *((y, {"step": bad}, "不合規定") for bad in (0, -1, np.nan, np.inf, True, "1")),
        (y, {"step": 1e-9}, "超過 10,000,000 筆"),
        (var("z", [0.0, 1], time=[1e9, 1e9 + 1e-6]), {"step": 1e-8}, "無法表示"),
    ]:
        with pytest.raises(InterpolationError, match=message) as caught:
            resample(given, **options)
        assert caught.value.fix
    monkeypatch.setattr(interpolation, "MAX_SAMPLES", 10)
    assert len(resample(y, step=0.125).time) == 9
    with pytest.raises(InterpolationError, match="超過 10 筆"):
        resample(y, step=0.1)


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 內插與時間對齊\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
