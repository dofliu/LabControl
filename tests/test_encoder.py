"""編碼器與編碼器換算。

預期的計數以整數的運算手算，不使用被測的算式；角度、轉速和沒有編碼器時的真實值比對。"""

import math
from fractions import Fraction

import numpy as np
import pytest
from test_mechanical import LIBRARY, Net

from labcontrol.blocks.encoder import Encoder, EncoderReading
from labcontrol.core.block import InitContext
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.linearization import linearize, operating_point

ENCODER, READING = "sensors.encoder", "sensors.encoder_reading"
Q = Quantity


def drive(block, values, period=0.1):
    """直接逐次取樣，回傳每次的輸出（一個輸出一列）。"""
    state = block.initialize(InitContext(((),), None)).discrete
    rows = []
    for k, value in enumerate(values):
        u = (np.float64(value),)
        rows.append(block.outputs(k * period, u, np.empty(0), state))
        state = block.update(k * period, u, np.empty(0), state)
    return np.array(rows).T


def counts(turns, **params):
    """``turns`` 是每次取樣的轉數。"""
    return drive(Encoder("甲", params), [math.tau * float(x) for x in turns])[0].tolist()


def reading(values, **params):
    return drive(EncoderReading("甲", params), values)


# --- 計數 ---


@pytest.mark.parametrize("decoding", ["1", "2", "4"])
def test_counts_per_turn(decoding):
    turns = [0, Fraction(1, 4), 1, Fraction(5, 2), -3, 0]
    got = counts(turns, pulses=500, decoding=decoding)
    assert got == [500 * int(decoding) * x for x in turns]


def test_count_changes_halfway_between_two_steps():
    """每轉 4 格：第 0 格的中央是 0，範圍是 −1/8 到 1/8 轉。"""
    turns = [0, 0.124, 0.126, 0.374, 0.376, 0.126, 0.124, -0.124, -0.126, -0.376]
    assert counts(turns, pulses=1) == [0, 0, 1, 1, 2, 1, 0, 0, -1, -2]


def test_standing_exactly_on_a_step_does_not_flicker():
    rng = np.random.default_rng(3)
    for k in range(1, 200):
        turns = [Fraction(k, 4000) + Fraction(float(x)) for x in rng.normal(0, 1e-6, 20)]
        assert set(counts(turns, reference="zero")) == {k}


def test_reversed_encoder_is_the_exact_opposite():
    turns = np.random.default_rng(1).uniform(-3, 3, 200)
    for reference in ("start", "zero"):
        plain = counts(turns, pulses=7, reference=reference)
        other = counts(turns, pulses=7, reference=reference, reversed=True)
        assert other == [-x for x in plain]
        assert min(plain) < 0 < max(plain)
    assert math.copysign(1, counts([0], reversed=True, range="none")[0]) == 1  # 不顯示成 −0


def test_start_and_zero_reference():
    """1 格是 90°。由 100° 開始：第 1 格；零點在 30° 時是 70°，也是第 1 格。"""
    turns = [Fraction(x, 360) for x in (100, 130, 140, 0)]
    assert counts(turns, pulses=1) == [0, 0, 1, -1]
    assert counts(turns, pulses=1, reference="zero") == [1, 1, 2, 0]
    shifted = counts(turns, pulses=1, reference="zero", zero=Q(30, "deg"))
    assert shifted == [1, 1, 1, 0]
    # 由開始起算時，零點角度只改變每一格的邊界。
    assert counts(turns, pulses=1, zero=Q(30, "deg")) == [0, 0, 0, -1]


@pytest.mark.parametrize(
    ("kind", "bits", "steps", "exact"),
    [
        ("signed", 8, (127, 128, 255, 256, -128, -129), (127, -128, -1, 0, -128, 127)),
        ("unsigned", 8, (255, 256, 257, 0, -1, -256), (255, 0, 1, 0, 255, 0)),
        ("signed", 16, (32767, 32768, -32769), (32767, -32768, 32767)),
        ("unsigned", 16, (65535, 65536, -1), (65535, 0, 65535)),
        ("turn", 8, (999, 1000, 1001, -1, -1000), (999, 0, 1, 999, 0)),
        ("none", 8, (70000, -70000), (70000, -70000)),
    ],
)
def test_overflow(kind, bits, steps, exact):
    turns = [Fraction(k, 1000) for k in steps]
    params = {"pulses": 250, "range": kind, "bits": bits, "reference": "zero"}
    assert counts(turns, **params) == list(exact)


def test_overflow_agrees_with_integers_of_the_processor():
    """和 C 語言的 int16_t、uint16_t 相同，包含反向。"""
    steps = np.random.default_rng(5).integers(-(10**7), 10**7, 500)
    for reverse in (False, True):
        for kind, integer in (("signed", np.int16), ("unsigned", np.uint16)):
            params = {"range": kind, "reference": "zero", "reversed": reverse}
            got = counts([Fraction(int(k), 4000) for k in steps], **params)
            assert got == (-steps if reverse else steps).astype(integer).tolist()


# --- 換算 ---


@pytest.mark.parametrize("kind", ["signed", "unsigned", "turn", "none"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_reading_recovers_the_motion_through_overflow(kind, reverse, seed):
    """來回轉動並多次溢位；換算的角度和真實的角度相差最多半格，轉速等於角度的差除以時間。"""
    rng = np.random.default_rng(seed)
    disc = {"pulses": 16, "decoding": "2", "range": kind, "bits": 8, "reversed": reverse}
    # 每轉 32 格，每次最多轉 0.45 轉，不到半轉
    angle = 0.3 + np.cumsum(np.repeat(rng.uniform(-1, 1, 20), 50) * 0.45 * math.tau)
    zero, span, T = 0.2, 3, 0.02
    encoder = Encoder("甲", {**disc, "reference": "zero", "zero": zero})
    raw = drive(encoder, angle)[0]
    if kind != "none":
        assert np.count_nonzero(np.abs(np.diff(raw)) > 15) > 3  # 確實有溢位
    got, speed = reading(raw, **disc, zero=zero, span=span, period=T)
    offset = np.round((got[0] - angle[0]) / math.tau) * math.tau  # 起始的圈數無法得知
    assert np.abs(got - offset - angle).max() <= math.tau / 64 + 1e-9
    before = np.concatenate((np.full(span, got[0]), got[:-span]))
    assert speed == pytest.approx((got - before) / (span * T), abs=1e-9)


def test_start_at_rest_in_the_middle_of_the_range():
    """第一次收到 200（沒有負數、8 位元）：角度由 200 格開始，轉速是 0，不會視為突然轉動。"""
    angle, speed = reading([200, 250, 10], pulses=25, range="unsigned", bits=8, period=0.5)
    assert angle == pytest.approx([2 * math.tau, 2.5 * math.tau, 2.66 * math.tau])
    assert speed == pytest.approx([0, math.tau, 0.32 * math.tau])


def test_limit_of_half_the_range_between_two_samples():
    """8 位元：每次 127 格正確，129 格會被當成反方向的 127 格。"""
    for step, seen in ((127, 127), (-127, -127), (129, -127), (-129, 127)):
        raw = [(k * step + 128) % 256 - 128 for k in range(10)]
        angle, _ = reading(raw, pulses=1, decoding="1", bits=8)
        assert angle == pytest.approx([k * seen * math.tau for k in range(10)])


@pytest.mark.parametrize("span", [1, 5, 20])
def test_speed_resolution(span):
    """每轉 4000 格、每 1 ms 取樣：轉速每格是 60/(4000 × 0.001 × span) rpm，即 15 rpm / span。"""
    net = Net()
    true = net.add("sources.ramp", "角度", {"slope": Q(100, "rpm")})
    encoder = net.add(ENCODER, "編碼器", {"period": 0.001}, angle=(true, "y"))
    params = {"period": 0.001, "span": span}
    block = net.add(READING, "換算", params, count=(encoder, "count"))
    _, w = net.run((block, "w"), stop=3, step="0.001")
    rpm = w[100:] * 60 / math.tau
    step = 15 / span
    assert rpm / step == pytest.approx(np.round(rpm / step), abs=1e-6)
    assert np.abs(rpm - 100).max() < step
    assert rpm.mean() == pytest.approx(100, abs=0.2)
    assert len(set(np.round(rpm, 6))) == (1 if 100 % step < 1e-9 else 2)


def test_mismatched_direction_reverses_the_reading():
    raw = counts([0, 0.1, 0.2], reversed=True)
    assert reading(raw)[0] == pytest.approx([0, -0.1 * math.tau, -0.2 * math.tau])
    assert reading(raw, reversed=True)[0] == pytest.approx([0, 0.1 * math.tau, 0.2 * math.tau])


# --- 在模型中 ---


def chain(source=("sources.sine", {"amplitude": 40, "frequency": 0.5}), **params):
    net = Net()
    true = net.add(source[0], "角度", source[1])
    disc = {"pulses": 100, "bits": 10, "period": 0.01, **params}
    encoder = net.add(ENCODER, "編碼器", disc, angle=(true, "y"))
    block = net.add(READING, "換算", {**disc, "span": 2}, count=(encoder, "count"))
    return net, encoder, block


@pytest.mark.parametrize("solver", ["euler", "rk4", "rk45", "radau"])
def test_solvers_and_sampling(solver):
    """取樣之間保持不變；第一次取樣在 0.004 s，計數由那時的角度起算。"""
    net, encoder, block = chain(offset=0.004)
    t, count, angle = net.run(
        (encoder, "count"), (block, "angle"), stop=3, step="0.002", solver=solver
    )
    k = np.floor((t - 0.004) / 0.01 + 1e-6)
    sampled = np.where(k < 0, 0, 40 * np.sin(math.pi * (0.004 + 0.01 * np.maximum(k, 0))))
    start = np.where(k < 0, 0, 40 * math.sin(math.pi * 0.004))
    assert np.abs(angle - (sampled - start)).max() <= math.tau / 400 + 1e-9
    assert -512 <= count.min() < -450 and 450 < count.max() <= 511


def test_saved_model_and_second_run_are_identical():
    net, encoder, block = chain()
    wanted = ((encoder, "count"), (block, "angle"), (block, "w"))
    first = net.run(*wanted, stop=2)
    assert np.array_equal(first, net.run(*wanted, stop=2))
    net.model = parse_model(dump_model(net.model), LIBRARY).model
    assert np.array_equal(first, net.run(*wanted, stop=2))


def test_speed_control_of_a_motor_with_an_encoder():
    """積分控制的穩態轉速和目標相同：計數的平均沒有誤差，和解析度無關。"""
    net = Net()
    plant = net.add("mechanical.inertia", "慣量", {"inertia": 0.01, "viscous": 0.02})
    timing = {"period": 0.01}
    encoder = net.add(ENCODER, "編碼器", timing, angle=(plant, "angle"))
    block = net.add(READING, "換算", {**timing, "span": 5}, count=(encoder, "count"))
    pid = net.add(
        "control.pid",
        "PID",
        {"kp": 0.05, "ki": 0.2, "period": 0.01},
        setpoint=30.0,
        measurement=(block, "w"),
    )
    net.join(plant, t1=(pid, "y"))
    t, w, seen = net.run((plant, "w"), (block, "w"), stop=10)
    assert w[t > 8] == pytest.approx(30, abs=0.1)
    assert seen[t > 8].mean() == pytest.approx(30, abs=0.01)


def test_linearization_of_the_reading():
    """計數到角度是固定的倍率，到轉速是差分；沒有多出不受控制的極點。"""
    net = Net()
    source = net.add("sources.constant", "計數", {"value": 3})
    hold = net.add("discrete.zero_order_hold", "取樣", {"period": 0.01}, u=(source, "y"))
    block = net.add(READING, "換算", {"period": 0.01, "span": 2}, count=(hold, "y"))
    model = net.model
    wanted = [(block, "angle"), (block, "w")]
    system = linearize(model, (hold, "y"), wanted, operating_point(model, 0.05)).system
    a, b, c, d = system.a, system.b, system.c, system.d
    assert np.abs(np.linalg.eigvals(a)).max() < 1e-6
    z = 0.7 + 0.9j
    got = (c @ np.linalg.solve(z * np.eye(len(a)) - a, b) + d)[:, 0]
    step = math.tau / 4000
    assert got == pytest.approx([step, step * (1 - z**-2) / 0.02], rel=1e-6)


def test_changing_the_zero_during_a_run():
    net, _, block = chain(("sources.constant", {"value": 1.0}))
    _, angle = net.run(
        (block, "angle"), stop=0.1, then=lambda s: s.tune(block, {"zero": Q(90, "deg")})
    )
    assert angle[0] == 0 and angle[-1] == pytest.approx(math.pi / 2)


def test_units_are_checked():
    def problems(unit):
        net = Net()
        net.add(ENCODER, "編碼器", angle=Q(1, unit))
        return [p for p in net.model.check().problems if "單位" in str(p.error)]

    assert not problems("deg")
    assert [p.severity for p in problems("m")] == [Severity.WARNING]


@pytest.mark.parametrize("cls", [Encoder, EncoderReading])
@pytest.mark.parametrize(
    ("params", "word"),
    [
        ({"pulses": 0}, "每轉脈波數"),
        ({"pulses": 2.5}, "每轉脈波數"),
        ({"decoding": "3"}, "解碼倍數"),
        ({"bits": 7}, "位元數"),
        ({"bits": 49}, "位元數"),
        ({"range": "both"}, "計數的範圍"),
        ({"zero": math.nan}, "零點角度"),
        ({"offset": 0.1}, "取樣偏移"),
    ],
)
def test_wrong_parameters_are_explained(cls, params, word):
    with pytest.raises(LabControlError) as error:
        cls("甲", params)
    assert word in str(error.value)


def test_wrong_span_is_explained():
    for span in (0, 10_001):
        with pytest.raises(LabControlError, match="計算轉速的間隔"):
            EncoderReading("甲", {"span": span})


def test_largest_counts_are_exact():
    """48 位元、每轉 4 千萬格仍是準確的整數。"""
    top = 2**47
    raw = [top - 2, top - 1, -top, -top + 1]
    angle, speed = reading(raw, pulses=10_000_000, bits=48, period=1)
    step = math.tau / 4e7
    assert speed == pytest.approx([0, step, step, step], rel=1e-12)
    assert np.all(np.diff(angle) >= 0)


def test_marks_and_readings_seen_by_other_tools():
    """「是否已經取樣」與起點的格數不是可以連續改變的數值；只用角度或轉速時不提醒另一個。"""
    assert Encoder("甲").fixed_states(2).tolist() == [True, True]
    assert EncoderReading("甲", {"span": 2}).fixed_states(3).tolist() == [True, False, False]
    net = Net()
    block = net.add(READING, "換算", count=1.0)
    net.add("output.scope", "紀錄", u1=(block, "w"))
    assert not [p for p in net.model.check().problems if "沒有使用" in str(p.error)]
