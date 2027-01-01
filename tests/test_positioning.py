"""速度上限、延遲與死區的估計：以已知的參數加上量測誤差，確認真正的值在不確定度以內。"""

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from labcontrol.analysis.positioning import (
    Change,
    PositioningError,
    command_times,
    measure_dead_band,
    measure_motion,
    resting_positions,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

AT = [0.31, 0.9, 1.5, 2.0]
GOALS = [0.6, -0.6, 0.6, -0.6]
FRAMES = np.arange(576) / 240


def travel(time, speed, delays, commands=AT, goals=GOALS, start=-0.6):
    """收到命令後晚 ``delays`` 秒，以固定速度移動；由公式計算，不使用模組。"""
    result, now = np.full(len(time), start), start
    for at, goal, delay in zip(commands, goals, delays, strict=True):
        gone = np.minimum(speed * np.clip(time - at - delay, 0, None), abs(goal - now))
        result = np.where(time > at + delay, now + np.sign(goal - now) * gone, result)
        now = goal
    return result


def seen(values, time=FRAMES, name="角度", unit="rad"):
    return Variable(name, values, unit, time)


def servo(pulses, hold, stop, **params):
    """以「位置伺服」模組模擬一連串的脈寬，每 1 ms 一筆。"""
    model = Model(load_library())
    block = model.add("labcontrol.actuators.position_servo", "伺服機", params)
    scope = model.add("labcontrol.output.scope", "紀錄")
    model.connect((block, "y"), (scope, "u1"))
    total = model.add("labcontrol.math.sum", "脈寬", {"signs": "+" * len(pulses)})
    for i, change in enumerate(np.diff(pulses, prepend=0.0)):
        settings = {"step_time": i * hold, "initial_value": 0.0, "final_value": float(change)}
        step = model.add("labcontrol.sources.step", f"步階{i}", settings)
        model.connect((step, "y"), (total, f"u{i + 1}"))
    model.connect((total, "y"), (block, "u"))
    with Simulation(compile_model(model), step="0.001") as simulation:
        simulation.run(str(stop))
    record = simulation.result["紀錄"]
    return Variable("角度", record.series[0].values, "rad", record.time)


# --- 速度與延遲 ---


def test_exact_motion_gives_exact_speed_and_delay():
    found = measure_motion(seen(travel(FRAMES, 8.0, [0.012] * 4)), AT)
    assert found.speed.value == pytest.approx(8, rel=1e-9) and found.speed.unit == "rad/s"
    assert found.delay.value == pytest.approx(0.012, abs=1e-9) and found.delay.unit == "s"
    assert found.speed.error < 1e-9 and found.delay.error < 1e-9
    assert [m.speed.value for m in found.moves] == pytest.approx([8, -8, 8, -8])
    assert [m.start for m in found.moves] == pytest.approx([-0.6, 0.6, -0.6, 0.6])
    assert found.notes == ()


@pytest.mark.parametrize("rate, noise", [(240, 0.003), (240, 0.01), (120, 0.003)])
def test_random_noise_coverage(rate, noise):
    """標示 95% 的範圍，400 組亂數資料中實際包含真正的值的比例。"""
    random = np.random.default_rng(1)
    inside = np.zeros(4)
    for _ in range(400):
        speed, delay = random.uniform(5, 12), random.uniform(0, 0.03)
        time = np.arange(0, 2.4, 1 / rate) + random.uniform(0, 1 / rate)
        values = travel(time, speed, [delay] * 4) + noise * random.normal(size=len(time))
        found = measure_motion(seen(values, time), AT)
        one = found.moves[1]
        pairs = [
            (found.speed, speed),
            (found.delay, delay),
            (one.speed, -speed),
            (one.delay, delay),
        ]
        inside += [abs(estimate.value - true) <= estimate.error for estimate, true in pairs]
    # 二項分布在 95% 時的標準差約 1.1%。
    assert (inside / 400 > 0.915).all() and (inside[2:] / 400 < 0.985).all()


def test_shared_bias_does_not_shrink_with_repeats():
    """轉軸選錯時，角度的誤差隨角度改變；每次都相同，不能以平均消除。"""
    random = np.random.default_rng(2)
    limit = 0.015
    for _ in range(100):
        clean = travel(FRAMES, 9.0, [0.01] * 4)
        biased = clean + limit * np.sin(clean + random.uniform(0, 2 * np.pi))
        values = biased + 0.002 * random.normal(size=len(FRAMES))
        found = measure_motion(
            seen(values), AT, uncertainty=seen(np.full(len(FRAMES), limit), name="誤差")
        )
        assert abs(found.speed.value - 9) <= found.speed.error
        assert abs(found.delay.value - 0.01) <= found.delay.error
        assert found.speed.error > 3 * found.speed.random


def test_worst_bias_reaches_the_stated_limit():
    """最不利的偏移剛好達到上限，因此標示的範圍不能再小。"""
    limit = 0.01
    clean = travel(FRAMES, 8.0, [0.01], [0.31], [0.6])
    band = seen(np.full(len(FRAMES), limit), name="誤差")
    base = measure_motion(seen(clean), [0.31], uncertainty=band)
    moving = (FRAMES > 0.32) & (FRAMES < 0.32 + 1.2 / 8)
    middle = np.median(FRAMES[moving])
    tilted = clean + limit * np.where(moving, np.sign(FRAMES - middle), 0)
    change = measure_motion(seen(tilted), [0.31]).speed.value - 8
    assert change == pytest.approx(base.speed.error, rel=0.1)


def test_noisy_speed_is_unbiased_and_not_reported_as_bent():
    """依數值選取等速的部分會使斜率偏小；雜訊也不可被當成速度改變。"""
    random = np.random.default_rng(7)
    ratios, bent = [], 0
    for _ in range(300):
        time = FRAMES[:240] + random.uniform(0, 1 / 240)
        values = travel(time, 8.0, [0.01], [0.31], [0.6]) + 0.06 * random.normal(size=len(time))
        found = measure_motion(seen(values, time), [0.31])
        ratios.append(found.speed.value / 8)
        bent += any("固定的速度" in note for note in found.notes)
    assert abs(np.mean(ratios) - 1) < 0.02  # 不修正時約偏小 4%
    assert bent < 15


def test_average_of_repeated_moves():
    noise = 0.003 * np.random.default_rng(8).normal(size=len(FRAMES))
    found = measure_motion(seen(travel(FRAMES, 8.0, [0.012] * 4) + noise), AT)
    single = np.array([move.speed.random for move in found.moves])
    assert found.speed.random == pytest.approx(np.sqrt(np.sum(single**2)) / 4)


def test_offset_of_the_starting_position_is_in_the_delay():
    """只有起始位置偏移時，延遲改變「偏移 ÷ 速度」，須計入。"""
    clean = travel(FRAMES, 8.0, [0.01], [0.31], [0.6])
    limits = np.where(FRAMES < 0.31, 0.02, 0.0)
    found = measure_motion(seen(clean + limits), [0.31], uncertainty=seen(limits))
    assert abs(found.delay.value - 0.01) == pytest.approx(0.02 / 8, rel=0.02)
    assert found.delay.error == pytest.approx(0.02 / 8, rel=0.02)


def test_servo_block_with_update_period():
    """延遲是等待下一次更新的時間，因此每次不同。"""
    pulses = [1.5e-3, 2e-3, 1e-3, 2e-3, 1e-3]
    settings = {"max_speed": 10.0, "period": 0.02, "offset": 0.007}
    clean = servo(pulses, 0.503, 2.6, **settings)
    commands = [0.503 * i for i in range(1, 5)]
    true = [float(np.ceil((c - 0.007) / 0.02 - 1e-9) * 0.02 + 0.007 - c) for c in commands]
    frames = np.arange(0, 2.6, 1 / 240)
    noise = 0.003 * np.random.default_rng(3).normal(size=len(frames))
    measured = seen(np.interp(frames, clean.time, clean.values) + noise, frames)
    found = measure_motion(measured, commands)
    assert abs(found.speed.value - 10) <= found.speed.error < 0.2
    for move, delay in zip(found.moves, true, strict=True):
        assert abs(move.delay.value - delay) <= 1.5 * move.delay.error
    assert abs(found.delay.value - np.mean(true)) <= found.delay.error
    assert (found.shortest, found.longest) == pytest.approx((min(true), max(true)), abs=1e-3)
    assert any("每隔固定時間" in note for note in found.notes)


def test_command_error_widens_only_the_delay():
    values = travel(FRAMES, 8.0, [0.012, 0.013, 0.011, 0.012])
    plain = measure_motion(seen(values), AT)
    late = measure_motion(seen(values), AT, command_error=0.002)
    assert late.speed == plain.speed
    assert late.moves[0].delay.error == pytest.approx(plain.moves[0].delay.error + 0.002)
    assert any("延遲由" in n for n in plain.notes) and late.notes == ()  # 差異在時刻的誤差以內


def test_different_speeds_by_direction():
    first = travel(FRAMES, 8.0, [0.01], [0.31], [0.6])
    values = np.where(FRAMES > 0.9, travel(FRAMES, 6.0, [0.01], [0.9], [-0.6], 0.6), first)
    found = measure_motion(seen(values), [0.31, 0.9])
    assert found.speed.value == pytest.approx(7)
    assert found.speed.error > 1
    assert any("速度由 6 到 8" in note for note in found.notes)


def profile(time, distance, speed, acceleration):
    """梯形速度的移動，由 0 秒開始。"""
    ramp = speed / acceleration
    end = distance / speed + ramp
    t = np.clip(time, 0, end)
    middle = np.where(t < end - ramp, speed * (t - ramp / 2),
                      distance - acceleration * (end - t) ** 2 / 2)  # fmt: skip
    return np.where(t < ramp, acceleration * t**2 / 2, middle)


def test_acceleration_adds_half_its_time_to_the_delay():
    found = measure_motion(seen(profile(FRAMES - 0.32, 1.2, 10, 300)), [0.3])
    assert found.speed.value == pytest.approx(10, rel=1e-9)
    assert found.delay.value == pytest.approx(0.02 + 10 / 300 / 2, abs=1e-9)
    assert not any("固定的速度" in note for note in found.notes)


def test_no_constant_speed_is_reported():
    values = 1 - np.exp(-np.clip(FRAMES - 0.3, 0, None) / 0.05)
    assert any("沒有維持固定的速度" in n for n in measure_motion(seen(values), [0.3]).notes)


def test_missing_frames_units_and_offsets():
    values = travel(FRAMES, 8.0, [0.012] * 4)
    random = np.random.default_rng(4)
    values[random.choice(len(values), 100, replace=False)] = np.nan
    limits = Variable("誤差", np.where(np.isnan(values), np.nan, 0.5), "deg", FRAMES)
    found = measure_motion(seen(np.degrees(values) + 100, unit="deg"), AT, uncertainty=limits)
    assert found.speed.unit == "deg/s"
    assert found.speed.value == pytest.approx(np.degrees(8), rel=1e-9)
    same = measure_motion(seen(np.degrees(values), unit="deg"), AT,
                          uncertainty=limits.to("rad"))  # fmt: skip
    assert same.speed.error == pytest.approx(found.speed.error, rel=1e-6)
    assert measure_motion(seen(values, unit=None), AT).speed.unit is None
    shown = found.speed.variable("速度")
    assert (shown.unit, float(shown.values)) == ("deg/s", found.speed.value)


def test_early_motion_is_reported():
    found = measure_motion(seen(travel(FRAMES, 8.0, [0.01], [0.31], [0.6])), [0.33])
    assert found.delay.value == pytest.approx(-0.01, abs=1e-3)
    assert any("負值" in note for note in found.notes)


@pytest.mark.parametrize(
    "commands, text",
    [
        ([], "不合規定"),
        ([0.9, 0.31], "不合規定"),
        ([0.31, 0.31], "不合規定"),
        ([np.nan], "不合規定"),
        (["a"], "不合規定"),
        ([5.0], "須在位置的時間"),
        ([0.31, 0.6, 0.9], "只改變"),  # 0.6 秒沒有移動
        ([0.31, 0.315, 0.9], "不到 3 筆"),
        ([0.31, 0.40, 0.9], "停止"),  # 還沒有到達就有下一次命令
    ],
)
def test_unusable_commands(commands, text):
    values = travel(FRAMES, 8.0, [0.012] * 4)
    with pytest.raises(PositioningError, match=text):
        measure_motion(seen(values), commands)


def test_unusable_positions():
    good = seen(travel(FRAMES, 8.0, [0.012] * 4))
    bad = {
        "不是每筆一個": Variable("a", [1.0, 2], "rad"),
        "型別": Variable("a", FRAMES > 1, None, FRAMES),
        "溫度": Variable("a", FRAMES, "K", FRAMES, Temperature.ABSOLUTE),
        "無限大": seen(np.where(FRAMES > 1, np.inf, 0)),
        "都是缺值": seen(np.full(len(FRAMES), np.nan)),
        "沒有資料": Variable("a", [], "rad", []),
    }
    for text, variable in bad.items():
        with pytest.raises(PositioningError, match=text):
            measure_motion(variable, AT)
    with pytest.raises(PositioningError, match="時刻不同"):
        measure_motion(good, AT, uncertainty=seen(FRAMES, FRAMES + 1))
    with pytest.raises(PositioningError, match="負值或缺值"):
        measure_motion(good, AT, uncertainty=seen(-np.ones(len(FRAMES))))
    with pytest.raises(PositioningError, match="命令時刻的誤差"):
        measure_motion(good, AT, command_error=-1)
    few = np.arange(0, 2.4, 1 / 30)
    with pytest.raises(PositioningError, match="等速移動的部分只有"):
        measure_motion(seen(travel(few, 8.0, [0.01] * 4), few), AT)


# --- 命令的時刻 ---


def test_command_times():
    light = Variable("燈", FRAMES >= 0.5, None, FRAMES)
    times, error = command_times(light)
    assert times == pytest.approx([0.5 - 1 / 480]) and error == pytest.approx(1 / 480)
    pulse = Variable("脈寬", [1.0, 1, 2, 2, 1], "ms", [0.0, 1, 2, 3, 5])
    assert command_times(pulse) == ((1.5, 4.0), 1.0)
    for values, text in (
        (np.ones(5), "沒有改變"),
        (np.arange(5.0), "連續改變"),
        ([1, 1, np.nan, 2, 2], "缺值"),
    ):
        with pytest.raises(PositioningError, match=text):
            command_times(Variable("脈寬", np.array(values, float), "ms", np.arange(5.0)))


# --- 死區 ---


def staircase(band, step, slope, start, edge=False, count=30):
    """先增加再減少的命令，與停止的位置。``edge`` 表示停在死區的邊緣。"""
    commands = 1.5e-3 + np.r_[np.arange(count + 1), np.arange(count - 1, -1, -1)] * step
    held, places = commands[0] + start * band, []
    for u in commands:
        if abs(u - held) > band:
            held = u - np.sign(u - held) * band if edge else u
        places.append(slope * (held - 1.5e-3))
    return commands, np.array(places)


@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("slope", [1500.0, -1500.0])
def test_dead_band_is_inside_the_uncertainty(edge, slope):
    random = np.random.default_rng(5)
    step, noise = (4e-6, 0.0005) if edge else (2e-6, 0.001)
    for _ in range(200):
        band = random.uniform(5e-6, 15e-6)
        commands, places = staircase(band, step, slope, random.uniform(-1, 1), edge, 40)
        read = places + noise / 2 * random.normal(size=len(places))
        found = measure_dead_band(
            Variable("脈寬", commands, "s"), Variable("角度", read, "rad"), noise
        )
        assert abs(found.band.value - band) <= found.band.error < 6e-6
        assert (found.band.unit, found.slope.unit) == ("s", "rad/s")
        assert abs(found.slope.value - slope) <= 3 * found.slope.error
        # 三倍的界限：200 組中標示的 95% 會有幾組超過。
        assert abs(found.shortfall.value - (band if edge else 0)) <= 3 * found.shortfall.error
        assert any("沒有準確到達" in note for note in found.notes) == edge


def test_dead_band_by_hand():
    commands, places = staircase(10e-6, 4e-6, 1500.0, 0.0)
    found = measure_dead_band(Variable("u", commands, "s"), Variable("y", places, "rad"), 0.0)
    # 命令每次改變 4 us：差距 8 us 時不動，12 us 時移動。
    assert (found.below, found.above) == pytest.approx((8e-6, 12e-6))
    assert found.band.value == pytest.approx(10e-6)
    assert found.band.error == pytest.approx(2e-6, rel=1e-3)
    assert found.shortfall.value == pytest.approx(0, abs=1e-12) and found.notes == ()
    assert np.flatnonzero(found.moved)[:3].tolist() == [3, 6, 9]


def test_servo_block_dead_band_from_the_time_series():
    steps = 1.5e-3 + np.r_[np.arange(13), np.arange(11, -1, -1)] * 4e-6
    params = {"dead_band": 10e-6, "pulse_low": 1e-3, "pulse_high": 2e-3, "max_speed": 10.0}
    clean = servo(steps.tolist(), 0.1, 2.5, **params)
    noise = 0.0005 * np.random.default_rng(6).normal(size=len(clean.values))
    given = steps[np.minimum(np.floor(clean.time / 0.1 + 1e-9).astype(int), len(steps) - 1)]
    rests = resting_positions(
        seen(clean.values + noise, clean.time), Variable("脈寬", given, "s", clean.time)
    )
    assert rests.commands.values == pytest.approx(steps)
    assert rests.noise == pytest.approx(0.001, rel=0.1)
    found = measure_dead_band(rests.commands, rests.positions, rests.noise)
    assert abs(found.band.value - 10e-6) <= found.band.error < 5e-6
    assert found.slope.value == pytest.approx(np.pi / 2 / 1e-3, rel=0.01)


def test_dead_band_notes():
    unit = {"unit": "s"}
    commands, places = staircase(1e-6, 4e-6, 1500.0, 0.0)
    found = measure_dead_band(Variable("u", commands, **unit), Variable("y", places, "rad"), 0.0)
    assert found.below == 0
    assert (found.band.value, found.band.error) == pytest.approx((2e-6, 2e-6))
    assert any("更小的間隔" in note for note in found.notes)
    # 兩個方向的死區不同：10 與 16 us。
    held, read = commands[0], []
    for u in commands:
        if not -16e-6 <= u - held <= 10e-6:
            held = u
        read.append(1500 * held)
    found = measure_dead_band(Variable("u", commands, **unit), Variable("y", read, "rad"), 0.0)
    assert any("不是固定的值" in note for note in found.notes)
    assert found.band.value - found.band.error <= 12.1e-6
    assert found.band.value + found.band.error >= 15.9e-6
    # 讀值的誤差和移動相近。
    commands, places = staircase(10e-6, 4e-6, 1500.0, 0.0)
    found = measure_dead_band(Variable("u", commands, **unit), Variable("y", places, "rad"), 0.005)
    assert any("可能漏掉" in note for note in found.notes)
    assert found.band.error > 3.5 * 0.005 / 1500 + found.band.random
    # 命令和位置不成直線時，誤差由實際的起伏估計，不是讀值的誤差。
    commands, places = staircase(10e-6, 4e-6, 1500.0, 0.0, count=60)
    curved = Variable("y", places + 0.3 * places**2, "rad")
    straight = measure_dead_band(
        Variable("u", commands, **unit), Variable("y", places, "rad"), 0.0004
    )
    found = measure_dead_band(Variable("u", commands, **unit), curved, 0.0004)
    assert found.slope.error > 2 * straight.slope.error


def test_dead_band_unusable():
    commands, places = staircase(10e-6, 4e-6, 1500.0, 0.0)
    u, y = Variable("u", commands, "s"), Variable("y", places, "rad")
    half = slice(0, 31)
    cases = [
        ((u, Variable("y", places[:5], "rad"), 0.0), "命令有 61 個"),
        ((Variable("u", commands[half], "s"), Variable("y", places[half], "rad"), 0.0), "一個方向"),
        ((u, Variable("y", np.zeros(61), "rad"), 0.0), "0 次"),
        ((u, y, 1.0), "0 次"),
        ((u, y, -1.0), "讀值的誤差"),
        ((u, Variable("y", np.where(places > 0.05, np.nan, places), "rad"), 0.0), "缺值"),
        ((u, Variable("y", places, "K", temperature=Temperature.ABSOLUTE), 0.0), "溫度"),
        ((Variable("u", np.full(61, 1.0), "s"), y, 0.0), "都相同"),
        ((Variable("u", [], "s"), Variable("y", [], "rad"), 0.0), "0 次"),
    ]
    for given, text in cases:
        with pytest.raises(PositioningError, match=text):
            measure_dead_band(*given)


def test_rests_need_time_to_settle():
    time = np.arange(10) / 10
    pulse = Variable("脈寬", np.where(time > 0.45, 2.0, 1.0), "ms", time)
    with pytest.raises(PositioningError, match="不到 3 筆"):
        resting_positions(seen(time, time), pulse)


def stops(commands, places, spread, seed, inside=0.001):
    """每個命令停留 20 筆的時間序列：每次停止各有固定的偏差，停止期間另有較小的起伏。"""
    random = np.random.default_rng(seed)
    time = np.arange(20 * len(commands)) / 20
    at = np.arange(len(time)) // 20
    shifted = places + spread * random.normal(size=len(places))
    values = shifted[at] + inside * random.normal(size=len(time))
    return seen(values, time, unit="deg"), Variable("脈寬", commands[at], "us", time)


UNDECIDED = "分不出哪些命令"


@pytest.mark.parametrize("slope", [0.09, -0.09])
@pytest.mark.parametrize("band, most", [(5, 6), (10, 4), (18, 4)])
def test_scatter_between_stops_is_found(band, most, slope):
    """停止期間的起伏只有 0.001，每次停止的偏差是 0.03 度；估計值應接近兩倍的標準差。"""
    found = []
    for seed in range(40):
        commands, places = staircase(band, 4, slope, seed / 20 - 1)
        rests = resting_positions(*stops(commands, places, 0.03, seed))
        assert len(rests.notes) == 1 and "沒有移動時" in rests.notes[0]
        result = measure_dead_band(rests.commands, rests.positions, rests.noise)
        assert abs(result.band.value - band) <= result.band.error < most
        found.append(rests.noise)
    assert np.median(found) == pytest.approx(0.06, rel=0.1)
    assert 0.6 * 0.06 < min(found) and max(found) < 1.6 * 0.06


def test_scatter_by_hand():
    """兩次移動之間的讀值在同一個位置，因此由各段對自己平均的偏差計算。"""
    places = np.array([0, 0.1, 0, 5, 5.1, 5, 10, 10.1, 10, 5, 5.1, 5, 0, 0.1, 0])
    commands = np.r_[0:8, 6:-1:-1] * 1.0
    rests = resting_positions(*stops(commands, places, 0, 0, inside=0))
    # 五段各是 0、0.1、0：平方和各 0.02／3，自由度共 10；t 分布 97.5% 是 2.228139。
    assert rests.noise == pytest.approx(2.228139 * np.sqrt(5 * 0.02 / 3 / 10), rel=1e-6)


def test_the_clearest_gap_is_used():
    """偏差有大有小時，小的偏差之間也有空隙；移動之前的空隙最明顯，因此全部的偏差都要計入。"""
    small, large = np.array([0, 0.001, 0]), np.array([0, 0.012, 0])
    places = np.concatenate([small, 5 + small, 10 + small, 15 + large, 10 + large, 5 + large])
    commands = np.r_[0:10, 8:-1:-1][:18] * 1.0
    rests = resting_positions(*stops(commands, places, 0, 0, inside=0))
    squares = 3 * (0.001**2 + 0.012**2) * 2 / 3
    assert rests.noise == pytest.approx(2.178813 * np.sqrt(squares / 12), rel=1e-6)


def test_a_few_still_commands_are_not_enough():
    """只有兩次沒有移動，即使空隙很明顯也不由它們決定誤差。"""
    commands, places = staircase(1, 4, 0.09, 0.0, count=12)
    places[1], places[13] = places[0] + 0.004, places[12] + 0.004  # 一次順著命令，一次相反
    rests = resting_positions(*stops(commands, places, 0, 2, inside=0.0001))
    assert UNDECIDED in rests.notes[0] and rests.noise < 0.001


@pytest.mark.parametrize("spread", [0.0, 0.03])
def test_every_command_moves(spread):
    """死區小於命令的間隔：移動不可被當成讀值的誤差。"""
    for seed in range(40):
        commands, places = staircase(1, 4, 0.09, 0.0)
        rests = resting_positions(*stops(commands, places, spread, seed))
        assert rests.noise < 0.003 and rests.notes == ()
        result = measure_dead_band(rests.commands, rests.positions, rests.noise)
        assert result.moved[1:].all() and any("更小的間隔" in n for n in result.notes)
        assert abs(result.band.value - 1) <= result.band.error


def test_uneven_commands_that_all_move():
    """小的移動和大的移動之間也有空隙，但都朝命令的方向，因此不是讀值的誤差。"""
    steps = np.tile([1.0, 1.0, 40.0], 6)
    commands = np.r_[0, np.cumsum(np.r_[steps, -steps[::-1]])]
    rests = resting_positions(*stops(commands, 0.09 * commands, 0.004, 3))
    assert rests.noise < 0.003


@pytest.mark.parametrize("band, spread", [(1, 0.2), (10, 0.3), (1000, 0.03)])
def test_undecided_scatter_is_explained(band, spread):
    """偏差和移動一樣大，或完全沒有移動時，不猜測誤差。"""
    commands, places = staircase(band, 4, 0.09, 0.0)
    measured, pulse = stops(commands, places, spread, 1)
    rests = resting_positions(measured, pulse)
    assert UNDECIDED in rests.notes[0] and rests.noise < 0.003


def test_stopping_at_the_edge_of_the_band():
    """停在死區邊緣的機構移動可以很小：標示的範圍仍包含真正的值，誤差不會大到一次命令的移動。"""
    for seed in range(60):
        commands, places = staircase(10, 4, 0.09, seed / 30 - 1, edge=True)
        rests = resting_positions(*stops(commands, places, 0.02, seed))
        assert rests.noise < 0.09 * 4 / 2
        result = measure_dead_band(rests.commands, rests.positions, rests.noise)
        assert abs(result.band.value - 10) <= result.band.error


@pytest.mark.parametrize("band, most", [(10, 4), (2, 6)])
def test_dead_band_from_a_compressed_video(tmp_path, band, most):
    """由影片檔走完：不填讀值的誤差。影片是程式畫出的，不是實際拍攝。

    使用 MPEG-4：x264 壓縮相同的影像，每次的檔案可能不同，標示的誤差也在 2 到 8 µs 之間改變。
    """
    pytest.importorskip("av")
    from test_tracking import PIVOT, draw, marker_at, on_arm, pixels
    from test_video import record

    from labcontrol.analysis.tracking import track
    from labcontrol.analysis.video import open_video

    commands, places = staircase(band, 4, np.radians(0.0947), 0.0, count=12)
    random, images = np.random.default_rng(0), []
    for place in places:
        image = ndimage.gaussian_filter(draw(on_arm(place)), (0.8, 0.8, 0))
        images += [pixels(image + random.normal(0, 8, image.shape)) for _ in range(20)]
    form = {"codec": "mpeg4", "base": Fraction(1, 30), "options": {"b": "2000000"}}
    video = open_video(record(tmp_path / "死區.mp4", range(len(images)), images=images, **form))
    time = video.times_at(30)
    marker = marker_at(video.frame(0).image, on_arm(places[0]))
    angle = track(video.frames(), marker).angle(time, PIVOT, pivot_error=0).value.to("deg")
    pulse = Variable("脈寬", commands[np.arange(len(time)) // 20], "us", angle.time)
    rests = resting_positions(angle, pulse)
    result = measure_dead_band(rests.commands, rests.positions, rests.noise)
    assert abs(result.band.value - band) <= result.band.error < most
    assert result.slope.value == pytest.approx(0.0947, rel=0.05)
    assert result.moved[1:].all() == (band == 2)
    assert not any(UNDECIDED in note for note in rests.notes)


def test_examples_in_the_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 速度、延遲與死區\n")[1].split("\n## ")[0]
    codes = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", section, re.DOTALL)
    assert len(codes) == 2
    for code, output in codes:
        exec(compile(code, "USER_GUIDE.md", "exec"), {})
        assert capsys.readouterr().out == output


def test_only_one_edge_of_a_flash_is_a_command():
    lamp = np.zeros(20, dtype=bool)
    lamp[[5, 12, 13]] = True  # 第一次只有一格，亮起與熄滅相鄰
    flash = Variable("燈", lamp, None, np.arange(20.0))
    assert command_times(flash, Change.RISE) == ((4.5, 11.5), 0.5)
    assert command_times(flash, Change.FALL) == ((5.5, 13.5), 0.5)
    with pytest.raises(PositioningError, match="連續改變"):
        command_times(flash)
    rising = Variable("燈", np.arange(20) > 5, None, np.arange(20.0))
    with pytest.raises(PositioningError, match="沒有減少或熄滅"):
        command_times(rising, Change.FALL)


def test_gap_and_margin():
    commands, places = staircase(10e-6, 4e-6, 1500.0, 0.0)
    found = measure_dead_band(Variable("u", commands, "s"), Variable("y", places, "rad"), 0.0)
    assert np.isnan(found.gap[0])
    # 停止的位置由幾何得知，差距是新的命令減去它。
    assert found.gap[1:] == pytest.approx(np.abs(commands[1:] - 1.5e-3 - places[:-1] / 1500))
    margin = found.band.margin("死區_誤差")
    assert (margin.values, margin.unit) == (found.band.error, "s")
