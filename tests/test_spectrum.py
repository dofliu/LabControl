"""頻譜：和解析值、依定義逐項計算的 DFT、SciPy 的 Welch 及理論的頻譜密度比對。"""

import cmath
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from labcontrol.analysis.sampling import SamplingError
from labcontrol.analysis.spectrum import (
    SpectrumError,
    Trend,
    Window,
    amplitude_spectrum,
    find_tones,
    levels,
    power_density,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.core.units import Quantity, Temperature

RATE = 1000.0
SCIPY = dict(zip(Window, ("boxcar", "hann", "hamming", "blackman", "flattop"), strict=True))
# 頻率在兩個格點正中間時，最近格點的振幅比例（窗的公開特性）
HALFWAY = dict(zip(Window, (0.6366, 0.8488, 0.8176, 0.8810, 0.9989), strict=True))


def series(values, unit="V", rate=RATE, name="訊號", start=0.0, **more):
    values = np.asarray(values)
    return Variable(name, values, unit, start + np.arange(len(values)) / rate, **more)


def wave(size, *tones, rate=RATE):
    """``tones`` 是（振幅，Hz，度）。"""
    t = np.arange(size) / rate
    return sum(
        (a * np.cos(2 * np.pi * f * t + math.radians(p)) for a, f, p in tones), np.zeros(size)
    )


# --- 振幅頻譜 ---


@pytest.mark.parametrize("window", Window)
@pytest.mark.parametrize("size", [200, 201])
def test_amplitude_and_phase_of_a_wave_on_the_grid(window, size):
    spacing = RATE / size
    x = 5 + wave(size, (3, 20 * spacing, 35), (0.2, 60 * spacing, -120))
    found = amplitude_spectrum(series(x, start=7.0), window, remove=Trend.NONE)
    hertz, size_of = found.frequency.values, found.amplitude.values
    assert found.spacing == pytest.approx(spacing, rel=1e-9)
    assert hertz[[20, 60]] == pytest.approx([20 * spacing, 60 * spacing], rel=1e-9)
    assert len(hertz) == size // 2 + 1 and hertz[-1] <= RATE / 2 * (1 + 1e-9)
    assert size_of[[0, 20, 60]] == pytest.approx([5, 3, 0.2], rel=1e-12)
    assert found.phase.values[[0, 20, 60]] == pytest.approx([0, 35, -120], abs=1e-9)
    # 在格點上時，只擴散到窗的主瓣
    far = np.min(np.abs(np.arange(len(hertz))[:, None] - [0, 20, 60]), axis=1) > 4
    assert size_of[far].max() < 1e-12
    assert np.isnan(found.phase.values[far]).all()
    assert (found.amplitude.unit, found.phase.unit, found.frequency.unit) == ("V", "deg", "Hz")


@pytest.mark.parametrize("window", Window)
def test_amplitude_half_way_between_the_grid(window):
    x = wave(20_000, (2, 250.025, 0))  # 離 0 夠遠，負頻率的影響可以忽略
    found = amplitude_spectrum(series(x), window)
    assert found.amplitude.values.max() / 2 == pytest.approx(HALFWAY[window], abs=6e-4)


def test_the_highest_frequency_is_not_doubled():
    found = amplitude_spectrum(series(3 * (-1.0) ** np.arange(100)), Window.RECTANGULAR)
    assert found.frequency.values[-1] == pytest.approx(500)
    assert found.amplitude.values[-1] == pytest.approx(3, rel=1e-12)


@pytest.mark.parametrize("window", Window)
def test_every_line_matches_the_definition(window):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(37, 2))
    shape = signal.get_window(SCIPY[window], 37)
    found = amplitude_spectrum(series(x), window, remove=Trend.NONE)
    for column in range(2):
        for k in range(19):
            terms = [
                w * v * cmath.exp(-2j * math.pi * k * n / 37)
                for n, (w, v) in enumerate(zip(shape, x[:, column], strict=True))
            ]
            line = sum(terms) / sum(shape) * (1 if k == 0 else 2)
            assert found.amplitude.values[k, column] == pytest.approx(abs(line), abs=1e-12)
            assert math.radians(found.phase.values[k, column]) == pytest.approx(
                cmath.phase(line), abs=1e-9
            )


def test_removing_the_mean_and_the_slope():
    t = np.arange(400) / RATE
    x = 100 + 30 * t + wave(400, (0.5, 50, 0))
    raw, flat, level = (
        amplitude_spectrum(series(x), remove=r).amplitude.values
        for r in (Trend.NONE, Trend.MEAN, Trend.LINEAR)
    )
    assert raw[0] == pytest.approx(x.mean(), rel=0.01)
    assert flat[0] < 0.05 * raw[0] and flat[1] > 1
    assert level[:10].max() < 0.01
    assert level[20] == pytest.approx(0.5, rel=1e-3)
    ramp = amplitude_spectrum(series(100 + 30 * t), remove=Trend.LINEAR)
    assert ramp.amplitude.values.max() < 1e-11
    assert np.isnan(ramp.phase.values).all()


# --- 功率頻譜密度 ---


@pytest.mark.parametrize("size", [1000, 1001])
@pytest.mark.parametrize("remove", [Trend.NONE, Trend.MEAN])
def test_parseval(size, remove):
    x = 2 + np.random.default_rng(1).normal(size=(size, 2))
    found = power_density(series(x), Window.RECTANGULAR, segments=1, remove=remove)
    used = x if remove is Trend.NONE else x - x.mean(axis=0)
    square = (used**2).mean(axis=0)
    assert found.density.values.sum(axis=0) * found.spacing == pytest.approx(square, rel=1e-12)
    assert found.rms().values == pytest.approx(np.sqrt(square), rel=1e-12)
    # 分成幾個範圍時，平方和不變；界限不在格點上
    parts = [found.rms(a, b).values ** 2 for a, b in ((0, 77.7), (77.7, 311.1), (311.1, None))]
    assert sum(parts) == pytest.approx(square, rel=1e-12)


@pytest.mark.parametrize("window", Window)
@pytest.mark.parametrize("segments", [1, 2, 5, 8])
def test_density_matches_scipy(window, segments):
    x = np.random.default_rng(2).normal(size=3001).cumsum()
    x -= x.mean()
    found = power_density(series(x), window, segments=segments)
    length = 2 * 3001 // (segments + 1)
    shape = signal.get_window(SCIPY[window], length)
    overlap = length - length // 2 if segments > 1 else 0
    used = x[: length + (segments - 1) * (length // 2)]
    hertz, expected = signal.welch(used, RATE, shape, length, overlap, detrend=False)
    assert found.frequency.values == pytest.approx(hertz, rel=1e-9)
    assert found.density.values == pytest.approx(expected, rel=1e-9)
    assert (found.segments, found.density.unit) == (segments, "V**2/Hz")
    assert found.spacing == pytest.approx(RATE / length, rel=1e-9)


def test_rms_of_a_band():
    x = wave(8000, (3, 50.3, 10), (1, 200.7, 0))
    found = power_density(series(x), segments=3)
    assert found.rms(20, 100).values == pytest.approx(3 / math.sqrt(2), rel=1e-5)
    assert found.rms(Quantity(0.1, "kHz"), 300).values == pytest.approx(1 / math.sqrt(2), rel=1e-5)
    assert found.rms(20, 100).unit == "V"
    # 一格之內依寬度分配
    k = 7
    left, width = found.frequency.values[k] - found.spacing / 2, found.spacing
    part = found.rms(left + 0.2 * width, left + 0.5 * width).values ** 2
    assert part == pytest.approx(0.3 * width * found.density.values[k], rel=1e-9)
    first = found.rms(0, found.spacing / 4).values ** 2  # 0 Hz 只有右邊的半格
    assert first == pytest.approx(found.density.values[0] * width / 2, rel=1e-9)


@pytest.mark.parametrize(("window", "segments"), [(Window.HANN, 8), (Window.RECTANGULAR, 4)])
def test_density_and_interval_of_random_noise(window, segments):
    """一階自迴歸的雜訊，和理論的頻譜密度比對；95% 區間應涵蓋約 95% 的格點。"""
    rng = np.random.default_rng(3)
    covered, ratio = [], []
    for _ in range(200):
        x = signal.lfilter([0.2], [1, -0.3], rng.normal(size=4200))[200:]
        found = power_density(series(x), window, segments=segments)
        w = 2 * np.pi * found.frequency.values / RATE
        true = 2 / RATE * 0.04 / np.abs(1 - 0.3 * np.exp(-1j * w)) ** 2
        middle = slice(5, -5)
        density = found.density.values
        low, high = found.interval
        covered.append(((density * low < true) & (true < density * high))[middle].mean())
        ratio.append((density / true)[middle].mean())
    assert np.mean(ratio) == pytest.approx(1, abs=0.01)
    assert np.mean(covered) == pytest.approx(0.95, abs=0.01)


def test_interval_of_one_segment_is_the_chi_square():
    # 自由度 2 的卡方分布是指數分布，界限可以手算。
    low, high = power_density(series(np.arange(50.0)), segments=1).interval
    assert low == pytest.approx(-1 / math.log(0.025), rel=1e-9)
    assert high == pytest.approx(-1 / math.log(0.975), rel=1e-9)


# --- 弦波 ---


def test_tones_between_the_grid_are_exact():
    tones = [(3, 50.123, 30), (0.5, 61.7, -100), (0.01, 300.33, 170)]
    found = find_tones(series(2 + wave(2000, *tones), start=5.0))
    assert found.amplitude.values == pytest.approx([a for a, _, _ in tones], rel=1e-8)
    assert found.frequency.values == pytest.approx([f for _, f, _ in tones], rel=1e-9)
    assert found.phase.values == pytest.approx([p for _, _, p in tones], abs=1e-5)
    assert found.notes == ()
    units = [v.unit for v in (found.frequency, found.amplitude, found.phase)]
    assert units == ["Hz", "V", "deg"]


@pytest.mark.parametrize("seed", range(12))
def test_random_tones(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(400, 1500))
    count = int(rng.integers(1, 9))
    places = 4 + np.cumsum(rng.uniform(5, 12, count))  # 至少相差 5 格
    tones = [(10 ** rng.uniform(-2, 0), p * RATE / size, rng.uniform(-179, 179)) for p in places]
    tones.sort(reverse=True)
    found = find_tones(series(1e6 * (0.3 + wave(size, *tones))), count)
    assert found.frequency.values == pytest.approx([t[1] for t in tones], rel=1e-7)
    assert found.amplitude.values == pytest.approx([1e6 * t[0] for t in tones], rel=1e-6)
    assert found.phase.values == pytest.approx([t[2] for t in tones], abs=1e-3)
    assert found.notes == ()


@pytest.mark.parametrize("hertz", [2.0, 498.0])
def test_tones_near_the_ends(hertz):
    """負頻率的部分和它重疊，仍須準確。"""
    found = find_tones(series(1 + wave(2000, (3, hertz, 40))))
    assert found.frequency.values == pytest.approx([hertz], rel=1e-9)
    assert found.amplitude.values == pytest.approx([3], rel=1e-8)
    assert found.notes == ()


def test_tones_with_a_slope():
    x = 5 + 40 * np.arange(1000) / RATE + wave(1000, (0.1, 5.2, 90), (0.02, 40, 0))
    found = find_tones(series(x), remove=Trend.LINEAR)
    assert found.frequency.values == pytest.approx([5.2, 40], rel=1e-8)
    assert found.amplitude.values == pytest.approx([0.1, 0.02], rel=1e-7)


def test_accuracy_in_noise():
    """誤差和加權最小平方的理論值相同；權重是 Hann 窗的平方，因此比全部等權重時大。"""
    rng = np.random.default_rng(5)
    size, amplitude, noise = 1000, 1.0, 0.5
    errors = []
    for _ in range(400):
        hertz = rng.uniform(80, 120)
        x = wave(size, (amplitude, hertz, rng.uniform(-180, 180))) + noise * rng.normal(size=size)
        found = find_tones(series(x), 1)
        errors.append((found.frequency.values[0] - hertz, found.amplitude.values[0] - amplitude))
    spread = np.sqrt(np.mean(np.square(errors), axis=0))
    t = (np.arange(size) - size / 2) / RATE
    weight = signal.get_window("hann", size) ** 2
    common = noise * math.sqrt(2)
    in_amplitude = common * math.sqrt((weight**2).sum()) / weight.sum()
    slope = common / amplitude * math.sqrt((weight**2 * t**2).sum()) / (weight * t**2).sum()
    assert spread == pytest.approx([slope / (2 * math.pi), in_amplitude], rel=0.12)


@pytest.mark.parametrize("size", [168, 1000, 5000])
def test_noise_is_not_a_tone(size):
    rng = np.random.default_rng(6)
    wrong = [len(find_tones(series(rng.normal(size=size))).frequency.values) for _ in range(60)]
    assert np.count_nonzero(wrong) <= 4  # 誤判率約 1% 到 2%


def test_a_weak_tone_is_found_beside_a_strong_one_in_noise():
    x = wave(4000, (10, 50.1, 0), (0.05, 180.2, 0))
    x += 0.1 * np.random.default_rng(7).normal(size=4000)
    found = find_tones(series(x))
    assert found.frequency.values == pytest.approx([50.1, 180.2], abs=0.05)
    assert found.amplitude.values == pytest.approx([10, 0.05], abs=0.01)
    assert found.notes == ()  # 附近剩下的只是雜訊


def test_a_tone_slightly_above_the_noise_is_found():
    """門檻不能過高：振幅 0.42 約比只有雜訊時的最大值大兩個標準差。"""
    rng = np.random.default_rng(8)
    x = wave(1000, (0.42, 100.2, 0))
    found = [len(find_tones(series(x + rng.normal(size=1000)), 1).notes) for _ in range(60)]
    hits = [
        len(find_tones(series(x + rng.normal(size=1000)), 1).frequency.values) for _ in range(60)
    ]
    assert np.sum(hits) >= 54 and np.sum(found) <= 3


def test_a_very_small_tone_without_noise():
    found = find_tones(series(wave(2000, (1, 50.1, 0), (1e-6, 200.2, 0))))
    assert found.amplitude.values == pytest.approx([1, 1e-6], rel=1e-3)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_tones_of_extreme_size(scale):
    found = find_tones(series(scale * wave(1000, (1, 50.1, 0), (0.1, 90.2, 0))))
    assert found.amplitude.values / scale == pytest.approx([1, 0.1], rel=1e-6)


def test_a_steady_tone_beside_a_decaying_one():
    x = wave(2000, (10, 50, 0)) * np.exp(-np.arange(2000) / 500) + wave(2000, (0.02, 200.2, 0))
    found = find_tones(series(x))
    assert found.frequency.values[np.abs(found.frequency.values - 200.2) < 0.01].size == 1
    assert len(found.notes) == 1 and "50 Hz 附近" in found.notes[0]


def test_a_very_slow_decay_is_not_reported():
    x = wave(2000, (1, 50, 0)) * np.exp(-np.arange(2000) / 200_000)
    assert find_tones(series(x)).notes == ()


def test_a_square_wave_has_odd_harmonics():
    t = np.arange(20_000) / 20_000
    x = np.where((t * 5) % 1 < 0.5, 1.0, -1.0)
    found = find_tones(series(x, rate=20_000), 4)
    assert found.frequency.values == pytest.approx([5, 15, 25, 35], rel=1e-6)
    assert found.amplitude.values == pytest.approx(4 / np.pi / np.array([1, 3, 5, 7]), rel=1e-4)
    assert "還有其他較小的成分" in found.notes[0] and "最大的 4 個" in found.notes[0]
    assert len(found.notes) == 1


@pytest.mark.parametrize(
    "x",
    [
        wave(2000, (1, 50, 30), (1, 50.6, 0)),
        wave(2000, (1, 50, 30)) * np.exp(-np.arange(2000) / 500),
        np.cos(2 * np.pi * (50 + np.arange(2000) / 1000) * np.arange(2000) / 1000),
    ],
    ids=["兩個接近的頻率", "衰減", "頻率改變"],
)
def test_unsteady_tones_are_reported(x):
    found = find_tones(series(x))
    assert found.amplitude.values.max() < 2.1
    assert any("附近還有其他變化" in n for n in found.notes)


@pytest.mark.parametrize("hertz", [0.4, 0.7, 499.4])
def test_a_change_too_close_to_the_ends(hertz):
    found = find_tones(series(wave(2000, (3, hertz, 30))))
    assert not len(found.frequency.values)
    assert len(found.notes) == 1 and "低於 1.5 Hz" in found.notes[0]


def test_constant_values_have_no_tones():
    for value in (0.0, 3.3, 1e200):
        found = find_tones(series(np.full(300, value)))
        assert found.frequency.values.shape == found.amplitude.values.shape == (0,)
        assert found.notes == ()


# --- 大小 ---


def test_levels_by_hand():
    found = levels(series([1.0, -3.0, 4.0, 2.0]))
    assert found.mean.values == 1
    assert found.rms.values == pytest.approx(math.sqrt(30 / 4))
    assert found.deviation.values == pytest.approx(math.sqrt((0 + 16 + 9 + 1) / 4))
    assert (found.peak.values, found.peak_to_peak.values) == (4, 7)
    assert found.crest.values == pytest.approx(4 / math.sqrt(7.5))
    assert (found.rms.unit, found.crest.unit, found.rms.name) == ("V", "1", "訊號_RMS")
    assert levels(series([1.0, -3.0])).peak.values == 3


def test_levels_of_waves_and_shapes():
    x = np.stack([wave(1000, (2, 10, 0)), np.sign(wave(1000, (1, 10, 0.1))), np.zeros(1000)], 1)
    found = levels(series(x))
    assert found.rms.values == pytest.approx([math.sqrt(2), 1, 0], rel=1e-12)
    assert found.crest.values[:2] == pytest.approx([math.sqrt(2), 1], rel=1e-12)
    assert np.isnan(found.crest.values[2])
    assert levels(series(np.ones((5, 2, 3)))).rms.shape == (2, 3)


# --- 單位與溫度 ---


def test_temperature_does_not_depend_on_the_unit():
    x = 25 + wave(1000, (2, 50.2, 0))
    celsius = series(x, "degC", temperature=Temperature.ABSOLUTE)
    kelvin, fahrenheit = celsius.to("K"), celsius.to("degF")
    for made in (celsius, kelvin, fahrenheit):
        ratio = 1.8 if made is fahrenheit else 1
        spectrum = amplitude_spectrum(made).amplitude
        assert spectrum.temperature is Temperature.DIFFERENCE
        expected = ratio * amplitude_spectrum(celsius).amplitude.values
        assert spectrum.values == pytest.approx(expected, abs=1e-10)
        assert find_tones(made).amplitude.values == pytest.approx([2 * ratio], rel=1e-6)
        assert power_density(made).rms().values == pytest.approx(
            ratio * power_density(celsius).rms().values, rel=1e-9
        )
        found = levels(made)
        assert found.rms is found.peak is found.crest is None
        assert found.mean.temperature is Temperature.ABSOLUTE
        assert found.deviation.values == pytest.approx(ratio * x.std(), rel=1e-9)
        assert found.peak_to_peak.temperature is Temperature.DIFFERENCE
        with pytest.raises(SpectrumError, match="隨單位改變"):
            amplitude_spectrum(made, remove=Trend.NONE)
    assert power_density(kelvin).density.to("K**2/Hz").values.shape == (112,)
    difference = series(x, "K", temperature=Temperature.DIFFERENCE)
    assert levels(difference).rms.temperature is Temperature.DIFFERENCE


def test_unspecified_and_combined_units():
    x = np.random.default_rng(0).normal(size=100)
    assert power_density(series(x, None)).density.unit is None
    assert power_density(series(x, "1")).density.unit == "1/Hz"
    assert power_density(series(x, "m/s**2")).density.unit == "m**2/Hz/s**4"


# --- 不能使用的輸入 ---


def broken(values):
    return [1.0, np.nan, 2.0, np.inf, *values]


GOOD = series(np.sin(np.arange(200.0)))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: amplitude_spectrum(GOOD, "hann"), "沒有窗"),
        (lambda: power_density(GOOD, "hann"), "沒有窗"),
        (lambda: amplitude_spectrum(GOOD, remove="mean"), "沒有移除的方式"),
        (lambda: amplitude_spectrum(series(np.arange(7.0))), "只有 7 筆，至少需要 8 筆"),
        (lambda: amplitude_spectrum(series(broken(range(9)))), "有 2 筆含有 NaN.*第 2 筆"),
        (lambda: levels(series(broken(range(9)))), "有 2 筆含有 NaN"),
        (lambda: amplitude_spectrum(series(np.zeros((20, 2, 2)))), "是矩陣"),
        (lambda: amplitude_spectrum(series(np.zeros((20, 0)))), "沒有任何元素"),
        (lambda: levels(series(np.ones(9) * 1j)), "不是實數"),
        (lambda: levels(series(np.ones(9, bool), None)), "不是實數"),
        (lambda: levels(series([1e200, -1e200])), "太大"),
        (lambda: power_density(series([1e200, -1e200] * 9), segments=1), "太大"),
        (lambda: amplitude_spectrum(series([1.7e308, -1.7e308] * 9)), "太大"),
        (lambda: power_density(GOOD, segments=0), "段數 0"),
        (lambda: power_density(GOOD, segments=True), "段數 True"),
        (lambda: power_density(GOOD, segments=2.0), "段數 2.0"),
        (lambda: power_density(GOOD, segments=50), "減少到 49 以下"),
        (lambda: power_density(GOOD).rms(5, 5), "範圍 5 到 5"),
        (lambda: power_density(GOOD).rms(-1, 5), "範圍 -1 到 5"),
        (lambda: power_density(GOOD).rms(1, 501), "0 到 500 Hz"),
        (lambda: power_density(GOOD).rms([1, 2], 5), "下限不是一個數字"),
        (lambda: power_density(GOOD).rms(1, Quantity(1, "V")), "上限的單位「V」不是頻率"),
        (lambda: find_tones(GOOD, 0), "個數 0"),
        (lambda: find_tones(GOOD, 21), "個數 21"),
        (lambda: find_tones(GOOD, True), "個數 True"),
        (lambda: find_tones(GOOD, 7), "只有 200 筆，尋找 7 個弦波至少需要 224 筆"),
        (lambda: find_tones(series(np.zeros((300, 2)))), "是向量"),
    ],
)
def test_wrong_input(call, message):
    with pytest.raises(SpectrumError, match=message) as error:
        call()
    assert error.value.fix


def test_the_largest_number_of_segments_is_usable():
    assert power_density(GOOD, segments=49).segments == 49
    assert len(find_tones(GOOD, 6).frequency.values) == 1


def test_uneven_samples_are_rejected():
    uneven = Variable("訊號", np.zeros(100), "V", np.arange(100) ** 1.1)
    for call in (amplitude_spectrum, power_density, find_tones, levels):
        with pytest.raises(SamplingError, match="間隔不固定"):
            call(uneven)
        with pytest.raises(SamplingError, match="不是時間序列"):
            call(Variable("訊號", np.zeros(100), "V"))


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 頻譜分析\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
