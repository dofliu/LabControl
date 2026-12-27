"""模擬與量測的比對：以已知的延遲與偏移、手算的指標，以及獨立的最小平方估計確認。"""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import curve_fit

from labcontrol.analysis.comparison import ComparisonError, compare
from labcontrol.analysis.workspace import Variable
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature

TAU = 0.1
T = np.arange(2001) / 1000
U = 0.0007 + np.arange(480) / 240  # 240 fps，和模擬的時刻都不相同


def rise(t):
    """0.2 秒開始的一階響應。"""
    return np.where(t > 0.2, 1 - np.exp(-(np.asarray(t) - 0.2) / TAU), 0.0)


MODEL = Variable("模擬", rise(T), "rad", T)


def taken(delay=0.0, offset=0.0, noise=0.0, gain=1.0, seed=0, time=U):
    """量測：晚 ``delay`` 秒，多 ``offset``，單位是 rad。"""
    random = np.random.default_rng(seed).normal(0, 1, len(time))
    return Variable("量測", gain * rise(time - delay) + offset + noise * random, "rad", time)


# --- 指標 ---


def test_measures_by_hand():
    model = Variable("a", [0.0, 2, 4, 6, 8], "V", [0.0, 1, 2, 3, 4])  # 2t
    data = Variable("b", [2.0, 3, 4, 11], "V", [0.5, 1.5, 2.5, 3.5])
    found = compare(model, data, steady=2.0)
    assert found.simulated.values == pytest.approx([1, 3, 5, 7])
    assert found.error.values == pytest.approx([-1, 0, 1, -4])
    assert found.rmse.values == pytest.approx((18 / 4) ** 0.5)
    assert found.mean.values == pytest.approx(-1)
    assert found.deviation.values == pytest.approx((14 / 4) ** 0.5)
    assert (float(found.largest.values), found.largest_time) == (-4, 3.5)  # 保留正負號
    assert found.steady.values == pytest.approx(-1.5) and found.steady_start == 2
    assert found.relative == pytest.approx((18 / 4) ** 0.5 / 9)
    assert found.delay.values == 0 and found.searched is None and found.within is None
    assert {v.unit for v in (found.error, found.rmse, found.largest, found.steady)} == {"V"}
    assert found.delay.unit == "s"
    assert np.array_equal(found.error.time, data.time) and found.measured.name == "b"


def test_steady_default_is_the_last_tenth():
    time = np.arange(101.0)
    data = Variable("b", np.zeros(101), None, time)
    found = compare(Variable("a", np.where(time >= 90, 3.0, 0.0), None, time), data)
    assert found.steady_start == 90 and found.steady.values == 3
    assert found.relative is None  # 量測沒有改變


def test_units_are_converted_to_the_measured_unit():
    data = taken(offset=0.1).to("deg")
    found = compare(MODEL, data)
    assert found.mean.unit == "deg"
    assert found.mean.values == pytest.approx(-np.degrees(0.1), abs=1e-3)
    warm = Variable("a", [20.0, 21], "degC", [0.0, 1], Temperature.ABSOLUTE)
    base = Variable("b", [68.0, 68], "degF", [0.0, 1], Temperature.ABSOLUTE)
    error = compare(warm, base).error
    assert error.values == pytest.approx([0, 1.8], abs=1e-9)
    assert error.temperature is Temperature.DIFFERENCE  # 換算成 K 時不可再加 273.15
    assert error.to("K").values == pytest.approx([0, 1], abs=1e-9)


# --- 延遲 ---


@pytest.mark.parametrize("delay", [-0.05, -0.0123, 0.0, 0.0317, 0.08])
@pytest.mark.parametrize("offset, gain", [(0.0, 1.0), (0.3, 1.0), (-5.0, 3.0)])
def test_known_delay_is_found_despite_offset_and_gain(delay, offset, gain):
    found = compare(MODEL, taken(delay, offset, gain=gain), delay=(-0.1, 0.1))
    assert found.delay.values == pytest.approx(delay, abs=2e-5)
    if gain == 1:
        assert found.mean.values == pytest.approx(-offset, abs=1e-4)
        assert found.deviation.values < 1e-3
        assert found.steady.values == pytest.approx(-offset, abs=1e-4)


def test_delay_agrees_with_independent_least_squares():
    """和已知解析式的最小平方（SciPy curve_fit）比較：誤差的大小相當，也沒有偏向。"""
    ours, theirs = [], []
    for seed in range(40):
        data = taken(0.0317, 0.2, 0.03, seed=seed)
        ours.append(float(compare(MODEL, data, delay=(-0.1, 0.1)).delay.values))
        fit, _ = curve_fit(
            lambda t, d, c, k: k * rise(t - d) + c, U, data.values, [0.02, 0, 1], diff_step=1e-5,
            method="trf",
        )  # fmt: skip
        theirs.append(fit[0])
    ours, theirs = np.array(ours), np.array(theirs)
    assert abs(ours.mean() - 0.0317) < 4 * ours.std() / 40**0.5
    assert ours.std() < 1.5 * theirs.std()
    assert np.abs(ours - theirs).max() < 1e-3


def test_given_delay_is_not_searched():
    found = compare(MODEL, taken(0.05), delay=0.05)
    assert found.rmse.values < 1e-4 and found.searched is None
    assert compare(MODEL, taken(0.05), delay=-0.05).rmse.values > 0.1


def test_same_samples_are_used_for_every_delay():
    found = compare(MODEL, taken(0.02), delay=(-0.1, 0.15))
    low, high = found.searched
    assert low >= 0.15 and low - 0.15 < 1 / 240
    assert high <= 1.9 and 1.9 - high < 1 / 240
    rested = compare(MODEL, taken(0.02), delay=(-0.1, 0.15), at_rest=True)
    assert rested.searched[0] == U[0] and rested.delay.values == pytest.approx(0.02, abs=2e-5)


def test_large_records_use_part_of_the_data_first():
    time = np.arange(30_000) / 15_000
    data = taken(0.0123, 1.0, 0.02, time=time)
    found = compare(MODEL, data, delay=(-0.05, 0.05))
    assert found.delay.values == pytest.approx(0.0123, abs=2e-4)
    # 每週期剛好抽到相同相位的固定間隔會失敗。
    wave = Variable("a", np.sin(2 * np.pi * 1000 * time), None, time)
    moved = Variable("b", np.sin(2 * np.pi * 1000 * (time - 1e-4)), None, time)
    assert compare(wave, moved, delay=(-4e-4, 4e-4)).delay.values == pytest.approx(1e-4, abs=2e-5)


def test_periodic_signals_choose_the_smallest_delay_and_warn():
    wave = Variable("a", np.sin(20 * T), None, T)
    data = Variable("b", np.sin(20 * (U - 0.03)), None, U)
    found = compare(wave, data, delay=(-0.4, 0.4))
    assert found.delay.values == pytest.approx(0.03, abs=1e-4)
    (note,) = [n for n in found.notes if "週期性" in n]
    other = float(re.search(r"延遲 (\S+) 秒", note)[1])
    assert (other - 0.03) / (np.pi / 10) == pytest.approx(round((other - 0.03) / (np.pi / 10)), abs=0.01)  # fmt: skip
    assert not any("週期性" in n for n in compare(wave, data, delay=(-0.1, 0.1)).notes)


def test_delay_at_the_edge_is_reported():
    found = compare(MODEL, taken(0.2), delay=(-0.1, 0.1))
    assert found.delay.values == pytest.approx(0.1, abs=1e-6)
    assert any("範圍的邊緣" in n for n in found.notes)
    assert not any("邊緣" in n for n in compare(MODEL, taken(0.05), delay=(-0.1, 0.1)).notes)


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_ramp_cannot_tell_delay_from_offset(noise):
    random = np.random.default_rng(3).normal(0, noise, len(U))
    data = Variable("b", 2 * U + random, None, U)
    with pytest.raises(ComparisonError, match="幾乎一樣符合"):
        compare(Variable("a", 2 * T, None, T), data, delay=(-0.3, 0.3))


def test_unrelated_opposite_or_constant_data_is_refused():
    noise = Variable("b", np.random.default_rng(1).normal(size=480), "rad", U)
    for data in (noise, taken(gain=-1.0)):
        with pytest.raises(ComparisonError, match="形狀都不相似"):
            compare(MODEL, data, delay=(-0.1, 0.1))
    with pytest.raises(ComparisonError, match="「量測」在這段時間沒有改變"):
        compare(MODEL, taken(gain=0.0), delay=(-0.1, 0.1))
    still = replace(MODEL, values=np.ones(len(T)))
    with pytest.raises(ComparisonError, match="「模擬」在這段時間沒有改變"):
        compare(still, taken(), delay=(-0.1, 0.1))


def test_range_that_hides_the_change_is_reported():
    def ringing(t):
        return np.where(t > 0, 1 - np.exp(-t / 0.05) * np.cos(60 * t), 0.0)

    model = Variable("a", ringing(T), None, T)
    data = Variable("b", ringing(U - 0.01), None, U)
    found = compare(model, data, delay=(0.0, 0.08))
    assert any("沒有包含量測大部分的變化" in n for n in found.notes)
    rested = compare(model, data, delay=(0.0, 0.08), at_rest=True)
    assert not rested.notes and rested.delay.values == pytest.approx(0.01, abs=1e-4)


def test_missing_start_of_an_exponential_is_refused():
    """指數曲線移動後只差倍率，因此少了起點就不能判斷延遲，並說明原因。"""
    model = Variable("a", 1 - np.exp(-T / 0.05), None, T)
    data = Variable("b", 1 - np.exp(-np.maximum(U - 0.01, 0) / 0.05), None, U)
    with pytest.raises(ComparisonError, match="(?s)幾乎一樣符合.*沒有包含量測大部分的變化"):
        compare(model, data, delay=(0.0, 0.08))
    assert compare(model, data, delay=(0.0, 0.08), at_rest=True).delay.values == pytest.approx(
        0.01, abs=1e-4
    )


@pytest.mark.parametrize(
    "delay, text",
    [
        ((0.1, 0.1), "沒有小於"),
        ((0.0, 0.1, 0.2), "範圍"),
        ((0.0, np.inf), "不合規定"),
        (float("nan"), "不合規定"),
        (True, "不合規定"),
        ((-1.5, 1.5), "至少需要 10 筆"),
    ],
)
def test_wrong_delays(delay, text):
    with pytest.raises(ComparisonError, match=text):
        compare(MODEL, taken(), delay=delay)


def test_too_many_delays_are_refused():
    time = np.arange(100_000) * 1e-3
    data = Variable("b", np.sin(time), None, time)
    with pytest.raises(ComparisonError, match="縮小延遲的範圍"):
        compare(replace(data, name="a"), data, delay=(-20.0, 20.0))


# --- 時段與缺值 ---


def test_only_times_with_simulation_are_compared():
    data = Variable("b", np.zeros(5), None, [-1.0, 0, 1, 2, 3])
    model = Variable("a", [5.0, 6, 7], None, [0.0, 1, 2])
    found = compare(model, data)
    assert found.error.values.tolist() == [5, 6, 7] and "有 2 筆的時刻沒有模擬" in found.notes[0]
    held = compare(model, data, at_rest=True)
    assert held.error.values.tolist() == [5, 5, 6, 7]  # 結束之後不保持
    assert compare(model, data, delay=1.0).error.time.tolist() == [1, 2, 3]
    with pytest.raises(ComparisonError, match="沒有共同的時段.*移動延遲後是 10 到 12 秒"):
        compare(model, data, delay=10.0)


def test_rounding_does_not_remove_the_ends():
    time = 0.1 + np.arange(11) * 0.1
    lost = 0
    for delay in np.arange(1, 30) / 10:
        data = Variable("b", time, None, time + delay)
        lost += np.any((data.time - delay < time[0]) | (data.time - delay > time[-1]))
        found = compare(Variable("a", time, None, time), data, delay=float(delay))
        assert len(found.error.values) == 11
        assert np.abs(found.error.values).max() < 1e-12
    assert lost > 0  # 確實有捨入後超出兩端的情形


def test_section_and_missing_values():
    values = taken().values.copy()
    values[100:110] = np.nan
    found = compare(MODEL, replace(taken(), values=values), start=0.25, stop=1.0)
    assert found.error.time[0] >= 0.25 and found.error.time[-1] <= 1.0
    assert np.isfinite(found.error.values).all()
    assert any("10 筆缺值" in n for n in found.notes)
    gone = replace(taken(), values=np.full(480, np.nan))
    with pytest.raises(ComparisonError, match="都是缺值"):
        compare(MODEL, gone)
    with pytest.raises(ComparisonError, match="指定的時段沒有資料"):
        compare(MODEL, taken(), start=5.0)
    with pytest.raises(ComparisonError, match="沒有早於"):
        compare(MODEL, taken(), start=1.0, stop=1.0)
    with pytest.raises(ComparisonError, match="穩態由 9 秒開始"):
        compare(MODEL, taken(), steady=9.0)


def test_gap_in_the_simulation_is_reported():
    keep = (T < 0.5) | (T > 0.8)
    found = compare(replace(MODEL, values=MODEL.values[keep], time=T[keep]), taken())
    assert any("缺少資料" in n for n in found.notes)


# --- 量測的誤差範圍 ---


def test_share_within_the_measurement_error():
    data = Variable("b", [0.0, 0, 0, 0], "deg", [0.0, 1, 2, 3])
    model = Variable("a", [0.5, -0.9, -2, 9], "deg", data.time)
    limits = Variable("e", np.radians([1, 1, 1, np.nan]), "rad", data.time)
    found = compare(model, data, uncertainty=limits)
    assert found.within == pytest.approx(2 / 3)
    assert any("有 1 筆沒有量測誤差" in n for n in found.notes)
    assert found.uncertainty.values[:3] == pytest.approx([1, 1, 1])
    for wrong, text in (
        (Variable("e", -np.ones(4), "deg", data.time), "負值"),
        (Variable("e", np.ones(4), "deg", data.time + 1), "時刻不同"),
        (Variable("e", np.ones(4), "V", data.time), "不能比對"),
    ):
        with pytest.raises(ComparisonError, match=text):
            compare(model, data, uncertainty=wrong)


def test_temperature_uncertainty_is_a_difference():
    data = Variable("b", [20.0, 20], "degC", [0.0, 1], Temperature.ABSOLUTE)
    limits = Variable("e", [1.8, 1.8], "degF", data.time, Temperature.DIFFERENCE)
    found = compare(replace(data, name="a", values=[20.9, 21.1]), data, uncertainty=limits)
    assert found.uncertainty.values == pytest.approx([1, 1]) and found.within == 0.5


# --- 穩態 ---


def test_unsettled_data_is_reported():
    time = np.arange(1000) / 1000
    noise = np.random.default_rng(5).normal(0, 0.01, 1000)
    settled = Variable("b", 1 - np.exp(-time / 0.05) + noise, None, time)
    model = Variable("a", 1 - np.exp(-time / 0.05), None, time)
    assert compare(model, settled).notes == ()  # 雜訊不會被當成改變
    slow = Variable("a", 1 - np.exp(-time / 0.5), None, time)
    assert any("「a」在穩態期間仍在改變" in n for n in compare(slow, settled).notes)
    rising = Variable("c", time + noise, None, time)
    assert any("「c」與「a」" in n for n in compare(slow, rising).notes)
    assert any("只有 1 筆" in n for n in compare(model, settled, steady=0.999).notes)


# --- 不能使用的資料 ---


@pytest.mark.parametrize(
    "wrong, text",
    [
        (Variable("x", [1.0, 2], "rad"), "不是時間序列"),
        (Variable("x", np.ones((2, 2)), "rad", [0.0, 1]), "不是一個實數"),
        (Variable("x", [1j, 2], "rad", [0.0, 1]), "不是一個實數"),
        (Variable("x", [True, False], None, [0.0, 1]), "不是一個實數"),
        (Variable("x", [0, 1], None, [0.0, 1], enum=EnumSpec("e", {0: "a", 1: "b"})), "實數"),
        (Variable("x", [], "rad", []), "沒有資料"),
        (Variable("x", [1.0, np.inf], "rad", [0.0, 1]), "無限大"),
        (Variable("x", [1.0, 2], "m", [0.0, 1]), "不能比對.*rad"),
        (Variable("x", [1.0, 2], None, [0.0, 1]), "沒有指定單位"),
    ],
)
def test_unusable_data(wrong, text):
    for pair in ((MODEL, wrong), (wrong, MODEL)):
        with pytest.raises(ComparisonError, match=text):
            compare(*pair)


def test_simulation_without_values_and_huge_values():
    with pytest.raises(ComparisonError, match="沒有可以使用的數值"):
        compare(replace(MODEL, values=np.full(len(T), np.nan)), taken())
    huge = Variable("a", [1e200, -1e200], None, [0.0, 1])
    with pytest.raises(ComparisonError, match="數值太大"):
        compare(huge, replace(huge, name="b", values=[0.0, 0.0]))


def test_example_in_the_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 誤差比對\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == section.split("```text\n")[1].split("```")[0]
