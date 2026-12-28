"""線性系統：和解析解、有理數的 Routh 表、模組的模擬及 python-control 比對。"""

import math
from fractions import Fraction
from pathlib import Path

import control
import numpy as np
import pytest
import scipy.linalg

from labcontrol.analysis.systems import (
    LinearSystemError,
    Stability,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.blocks.continuous import StateSpace, TransferFunction
from labcontrol.blocks.discrete import DiscreteTransferFunction
from labcontrol.core.units import Quantity

STABLE, MARGINAL, UNSTABLE = Stability


def farthest(found, wanted):
    """一對一配對後最大的距離；個數不同時失敗。"""
    left = list(found)
    assert len(left) == len(wanted)
    worst = 0.0
    for value in wanted:
        nearest = min(left, key=lambda v: abs(v - value))
        left.remove(nearest)
        worst = max(worst, abs(nearest - value))
    return worst


def rotated(system, seed=1):
    """換成另一組狀態：輸入與輸出的關係相同，但矩陣的每個元素都有捨入誤差。"""
    t = np.random.default_rng(seed).normal(size=(system.order,) * 2)
    back = np.linalg.inv(t)
    return state_space(t @ system.a @ back, t @ system.b, system.c @ back, system.d,
                       system.sample_time)  # fmt: skip


# --- 解析解 ---


def test_second_order_system_matches_the_formulas():
    wn, zeta = 2.0, 0.3
    system = transfer_function([3 * wn**2], [1, 2 * zeta * wn, wn**2])
    real, imaginary = -zeta * wn, wn * math.sqrt(1 - zeta**2)
    assert farthest(system.poles, [complex(real, imaginary), complex(real, -imaginary)]) < 1e-14
    assert len(system.zeros) == 0 and system.steady_gain == pytest.approx(3, rel=1e-14)
    for mode in system.modes:
        assert mode.frequency == pytest.approx(wn, rel=1e-14)
        assert mode.damping == pytest.approx(zeta, rel=1e-14)
        assert mode.time_constant == pytest.approx(1 / (zeta * wn), rel=1e-14)
        assert (mode.count, mode.stability) == (1, STABLE)
    assert system.stable and system.notes == ()


@pytest.mark.parametrize("period", [0.01, Quantity(10, "ms")])
def test_discrete_poles_are_converted_to_the_same_decay(period):
    poles = np.exp(0.01 * np.array([-3 + 4j, -3 - 4j]))
    system = transfer_function([1], np.poly(poles).real, period)
    assert system.sample_time == pytest.approx(0.01, rel=1e-15) and not system.continuous
    for mode in system.modes:
        assert mode.frequency == pytest.approx(5, rel=1e-11)
        assert mode.damping == pytest.approx(0.6, rel=1e-11)
        assert mode.time_constant == pytest.approx(1 / 3, rel=1e-11)


def test_pure_delay_disappears_after_one_period():
    (mode,) = transfer_function([1], [1, 0], 0.1).modes
    assert (mode.pole, mode.frequency, mode.damping, mode.time_constant) == (0, math.inf, 1, 0)
    assert mode.stability is STABLE


def test_response_of_a_first_order_system():
    system = state_space(-2, 6, 1)
    w = np.array([0.1, 2, 50])
    assert np.allclose(system.evaluate(1j * w)[:, 0, 0], 6 / (2 + 1j * w), rtol=1e-14)
    assert system.evaluate(1.0).shape == (1, 1)


def test_zero_of_a_system_with_several_inputs_and_outputs():
    a = np.diag([-1.0, -2, -3])
    b, c = np.array([[1.0, 0], [0, 1], [1, 1]]), np.array([[1.0, 0, 1], [0, 1, 1]])
    # G = [[1/(s+1) + 1/(s+3), 1/(s+3)], [1/(s+3), 1/(s+2) + 1/(s+3)]]
    # det G = [(s+3) + (s+2) + (s+1)] / ((s+1)(s+2)(s+3))，因此零點是 -2。
    system = state_space(a, b, c)
    assert farthest(system.zeros, [-2]) < 1e-13
    assert system.cancelled == ()  # 在多輸入多輸出中，零點和極點的值相同不代表相消


def test_zeros_when_inputs_and_outputs_differ_in_number():
    # 兩個輸出都經過 (s + 4)，因此 -4 使兩者同時為 0。
    single = transfer_function([1, 4], [1, 3, 2])
    system = state_space(single.a, single.b, np.vstack([single.c, 5 * single.c]))
    assert farthest(system.zeros, [-4]) < 1e-13
    # 兩個輸入、一個輸出是它的轉置，零點相同
    wide = state_space(system.a.T, system.c.T, system.b.T)
    assert (wide.inputs, wide.outputs) == (2, 1) and farthest(wide.zeros, [-4]) < 1e-13
    # 第二個輸出沒有這個零點時，就沒有共同的零點。
    other = state_space(single.a, single.b, np.vstack([single.c, [[0, 1.0]]]))
    assert len(other.zeros) == 0


# --- 重複、界線上與相消的極點 ---


@pytest.mark.parametrize("change", [lambda s: s, rotated])
def test_repeated_poles_are_joined(change):
    system = change(transfer_function([1], np.poly([-1] * 4 + [-3])))
    three, one = system.modes
    assert (one.count, three.count) == (4, 1)
    assert abs(one.pole + 1) < 1e-11  # 各自的誤差約 1e-4，平均值仍然準確
    assert np.abs(system.poles + 1)[1:].max() > 1e-6
    assert system.stable and "重複 4 次" in system.notes[0]


@pytest.mark.parametrize("change", [lambda s: s, rotated])
@pytest.mark.parametrize(
    ("poles", "period"),
    [
        ([0], None),
        ([0, 0, -1], None),
        ([1j, -1j, 1j, -1j], None),
        ([0, 0, 2j, -2j, -5], None),
        ([1, 0.5], 0.1),
        ([1, 1, 0.2], 0.1),
        ([-1, 0.5], 0.1),
        ([0.6 + 0.8j, 0.6 - 0.8j] * 2, 0.1),
    ],
)
def test_poles_on_the_boundary_are_not_called_stable_or_unstable(change, poles, period):
    system = change(transfer_function([1], np.poly(poles).real, period))
    assert system.stability is MARGINAL and not system.stable
    assert any("太接近而無法分辨" in note for note in system.notes)
    on_boundary = [m for m in system.modes if m.stability is MARGINAL]
    assert all(m.time_constant == math.inf for m in on_boundary)
    assert sum(m.count for m in system.modes) == len(poles)


def test_close_but_reliable_poles_stay_separate():
    # 對角矩陣的特徵值不受捨入誤差影響，相差很小也能分辨。
    system = state_space(np.diag([-1, -1.000001, 1e-9]), [1, 1, 1], [1, 1, 1])
    assert [m.count for m in system.modes] == [1, 1, 1]
    assert system.stability is UNSTABLE


def test_slow_pole_next_to_integrators_is_not_joined():
    separate = state_space([[0, 1, 0], [0, 0, 0], [0, 0, -1e-5]], [0, 1, 1], [1, 0, 1])
    assert [(m.pole, m.count) for m in separate.modes] == [(-1e-5, 1), (0, 2)]
    system = transfer_function([1], [1, 1e-3, 0, 0])
    assert [(round(m.pole.real, 9), m.count) for m in system.modes] == [(-1e-3, 1), (0, 2)]


def test_group_reaching_the_boundary_is_not_called_stable():
    # 兩組重複的極點相差只有 1e-6，被合併後的平均值在左半平面，但其中兩個其實在虛軸上。
    a = scipy.linalg.block_diag([[0, 1], [0, 0]], [[-1e-6, 1], [0, -1e-6]])
    assert state_space(a, np.ones(4), np.ones(4)).stability is MARGINAL


@pytest.mark.parametrize("change", [lambda s: s, rotated])
def test_cancelled_poles_are_reported(change):
    hidden = change(transfer_function(np.poly([-1, -4]), np.poly([-1, -2, -3])))
    assert np.allclose(hidden.cancelled, [-1]) and hidden.stable
    assert hidden.notes == ("極點 -1 和零點相消，由輸入與輸出看不到",)

    growing = change(transfer_function([1, -1], np.poly([1, -2])))
    assert np.allclose(growing.cancelled, [1]) and growing.stability is UNSTABLE
    assert "仍可能持續變大" in growing.notes[-1]

    twice = change(transfer_function(np.poly([-1, -1]), np.poly([-1, -1, -1])))
    assert np.allclose(twice.cancelled, [-1, -1], atol=1e-9)
    once = change(transfer_function(np.poly([-1, -1]), np.poly([-1, -2, -3])))
    assert np.allclose(once.cancelled, [-1]) and len(once.cancelled) == 1
    # 很接近但可以分辨的不算
    assert transfer_function([1, 1.0001], np.poly([-1, -2])).cancelled == ()
    assert transfer_function([1, 1e-4], [1, 1000, 0, 0]).cancelled == ()
    # 兩個相近而分開的極點都離零點很近時，一個零點只能和其中一個相消
    close = 1e-10
    pair = state_space(np.diag([1, 1 + close]), [1, 1], [1, 1], sample_time=0.1)
    assert len(pair.modes) == 2 and len(pair.cancelled) == 1


def routh_changes(coefficients):
    """Routh 表第一行變號的次數，也就是右半平面極點的個數；出現 0 時傳回 None。"""
    a = [Fraction(c) for c in coefficients]
    rows = [a[0::2], a[1::2] + [Fraction(0)] * (len(a) % 2)]
    for _ in range(len(a) - 2):
        above, row = rows[-2:]
        if row[0] == 0:
            return None
        rows.append(
            [above[i + 1] - above[0] * row[i + 1] / row[0] for i in range(len(row) - 1)]
            + [Fraction(0)]
        )
    first = [row[0] for row in rows]
    if 0 in first:
        return None
    return sum((x > 0) != (y > 0) for x, y in zip(first, first[1:], strict=False))


def test_stability_agrees_with_the_exact_routh_table():
    rng = np.random.default_rng(5)
    seen = set()
    for _ in range(400):
        a = [1, *(int(v) for v in rng.integers(1, 30, rng.integers(1, 7)))]
        changes = routh_changes(a)
        system = transfer_function([1], a)
        if changes is None:
            continue
        assert system.stability is (UNSTABLE if changes else STABLE)
        assert sum(m.count for m in system.modes if m.stability is UNSTABLE) == changes
        # 以 s = (z-1)/(z+1) 換成離散，左半平面對應單位圓內。
        n = len(a) - 1
        z = sum(c * np.polymul(np.poly([1] * (n - k)), np.poly([-1] * k)) for k, c in enumerate(a))
        assert transfer_function([1], z, 1.0).stability is system.stability
        seen.add(changes)
    assert {0, 2} <= seen


def test_critical_gain_of_a_known_loop():
    # s³ + 6 s² + 11 s + 6 + K：Routh 準則的臨界增益是 60，此時的頻率是 √11。
    for gain, wanted in ((59.999, STABLE), (60, MARGINAL), (60.001, UNSTABLE)):
        system = transfer_function([gain], [1, 6, 11, 6 + gain])
        assert system.stability is wanted
        assert system.modes[-1].frequency == pytest.approx(math.sqrt(11), rel=1e-4)


# --- 穩態增益 ---


@pytest.mark.parametrize("change", [lambda s: s, rotated])
@pytest.mark.parametrize(
    ("numerator", "denominator", "period", "wanted"),
    [
        ([2, 6], [1, 3, 2], None, 3),
        ([1, 0], [1, 3, 2], None, 0),
        ([1, 2], [1, 1, 0], None, math.inf),
        ([-1, -2], [1, 1, 0], None, -math.inf),
        ([3, 0], [1, 2, 0], None, 1.5),  # 積分和微分相消
        ([1, 0, 0], [1, 2, 0], None, 0),
        ([1, 0], [1, 3, 2, 0, 0], None, math.inf),
        ([1, 0.5], [1, -0.5], 0.1, 3),
        ([1], [1, -1], 0.1, math.inf),
        ([2, -2], [1, -1.5, 0.5], 0.1, 4),
    ],
)
def test_steady_gain(change, numerator, denominator, period, wanted):
    system = change(transfer_function(numerator, denominator, period))
    assert system.steady_gain[0, 0] == pytest.approx(wanted, rel=1e-9, abs=1e-12)


def test_steady_gain_of_each_channel_with_an_integrator():
    # 只有第一個輸入經過積分
    system = state_space([[0, 0], [0, -2]], np.eye(2), [[-1, 0], [0, 3]])
    assert system.steady_gain.tolist() == [[-math.inf, 0], [0, 1.5]]


# --- 轉換，和 python-control 及模組比對 ---


@pytest.mark.parametrize("period", [None, 0.1])
def test_random_systems_against_python_control(period):
    rng = np.random.default_rng(3)
    for k in range(200):
        n, m = int(rng.integers(1, 9)), 1 if k % 2 else int(rng.integers(1, 4))
        a = rng.normal(size=(n, n)) * 10 ** rng.uniform(-2, 2)
        if period:
            a *= 0.9 / max(abs(scipy.linalg.eigvals(a)))
        b, c = rng.normal(size=(n, m)), rng.normal(size=(m, n))
        d = rng.normal(size=(m, m)) * (k % 3 == 0)
        other = control.ss(a, b, c, d, period or 0)
        units = 10 ** rng.uniform(-4, 4, n)  # 狀態改用大小懸殊的單位，結果不變
        system = state_space(a * units[:, None] / units, b * units[:, None], c / units, d, period)
        level = max(1, np.abs(a).max())
        assert farthest(system.poles, other.poles()) < 1e-8 * level
        assert np.allclose(system.steady_gain, other.dcgain(), rtol=1e-8)
        # 沒有直接饋通時，隨機系統有 n - m 個零點，而且每一個都使系統矩陣的秩降低。
        assert len(system.zeros) == (n if d.any() else max(n - m, 0))
        for zero in system.zeros:
            matrix = np.block([[a - zero * np.eye(n), b], [c, d]])
            matrix /= np.linalg.norm(matrix, axis=0)
            assert np.linalg.svd(matrix, compute_uv=False)[-1] < 1e-9
        w = np.geomspace(0.01, 10, 15)
        points = np.exp(1j * w * period) if period else 1j * w
        wanted = np.array([other(p, squeeze=False) for p in points])
        assert np.allclose(system.evaluate(points), wanted, rtol=1e-8, atol=1e-10)
        row, column = rng.integers(m, size=2)
        numerator, denominator = system.channel(int(row), int(column)).as_transfer_function()
        found = np.polyval(numerator, points) / np.polyval(denominator, points)
        assert np.allclose(found, wanted[:, row, column], rtol=1e-6, atol=1e-9)


def test_matrices_are_the_same_as_in_the_modules():
    numerator, denominator = [2, 3, 1], [2, 5, 4, 1]
    params = {"numerator": numerator, "denominator": denominator}
    for block, period in (
        (TransferFunction("G", params), None),
        (DiscreteTransferFunction("G", {**params, "period": 0.1}), 0.1),
    ):
        system = transfer_function(numerator, denominator, period)
        for ours, theirs in zip(
            (system.a, system.b, system.c, system.d), block.matrices, strict=True
        ):
            assert np.array_equal(ours, theirs)
    a, b, c, d = [[0, 1], [-2, -3]], [0, 1], [1, 0], 0
    system = state_space(a, b, c, d)
    block = StateSpace("G", {"a": a, "b": b, "c": c, "d": d})
    for ours, theirs in zip((system.a, system.b, system.c, system.d), block.matrices, strict=True):
        assert np.array_equal(ours, theirs)


def test_zero_pole_gain_keeps_the_values():
    poles = [-0.1, -0.1, -0.1, -2 + 1j, -2 - 1j]
    system = zero_pole_gain([-3], poles, 5)
    assert farthest(system.poles, poles) == 0 and farthest(system.zeros, [-3]) == 0
    assert [m.count for m in system.modes if m.pole.real > -1] == [3]
    assert np.allclose(system.numerator, [5, 15]) and system.order == 5
    assert system.steady_gain[0, 0] == pytest.approx(15 / (0.001 * 5), rel=1e-13)
    s = 0.3j
    wanted = 5 * (s + 3) / ((s + 0.1) ** 3 * ((s + 2) ** 2 + 1))
    assert system.evaluate(s)[0, 0] == pytest.approx(wanted, rel=1e-13)


def test_systems_without_states_or_without_effect():
    gain = transfer_function([3], [2])
    assert (gain.order, len(gain.poles), gain.stable, gain.modes) == (0, 0, True, ())
    assert gain.steady_gain == 1.5 and gain.evaluate(1j) == 1.5
    for system in (transfer_function([0], [1, 1]), state_space(np.diag([-1, -2]), [1, 0], [0, 1])):
        assert len(system.zeros) == 0 and system.steady_gain == 0
        numerator, denominator = system.as_transfer_function()
        assert not numerator.any() and len(denominator) == system.order + 1


def test_leading_zeros_are_ignored():
    system = transfer_function([0, 0, 4], [0, 2, 2])
    assert system.order == 1 and system.steady_gain == 2


# --- 拒絕 ---


def test_conversion_is_refused_when_rounding_changes_the_system():
    rng = np.random.default_rng(1)
    poles = -np.linspace(1, 30, 30)
    basis = np.linalg.qr(rng.normal(size=(30, 30)))[0]
    system = state_space(basis @ np.diag(poles) @ basis.T, basis @ np.ones(30), basis @ np.ones(30))
    assert farthest(system.poles, poles) < 1e-11 and system.stable
    slow = [-1e-3 * k for k in range(1, 13)]
    with pytest.raises(LinearSystemError, match="捨入誤差會改變系統的特性"):
        zero_pole_gain([], np.exp(slow), 1, 1.0)  # 十二個極點都靠近 z = 1


@pytest.mark.parametrize("make", [lambda: transfer_function([1], [1, 0, 4]),
                                  lambda: state_space([[0, 1], [-4, 0]], [0, 1], [1, 0])])  # fmt: skip
def test_no_value_exactly_at_a_pole(make):
    with pytest.raises(LinearSystemError, match="2j 是極點"):
        make().evaluate([1j, 2j])


def test_no_value_at_a_pole_when_rounding_hides_it():
    rng = np.random.default_rng(2)
    for _ in range(20):
        system = state_space(rng.normal(size=(5, 5)), rng.normal(size=5), rng.normal(size=5))
        with pytest.raises(LinearSystemError, match="是極點"):
            system.evaluate(system.poles[0])


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: transfer_function([1, 0, 0], [1, 1]), "分子是 2 次，高於分母的 1 次"),
        (lambda: transfer_function([1], [0, 0]), "分母全部是 0"),
        (lambda: transfer_function([], [1, 1]), "分子不是一列數字"),
        (lambda: transfer_function([[1]], [1, 1]), "分子不是一列數字"),
        (lambda: transfer_function([1j], [1, 1]), "分子 不是實數"),
        (lambda: transfer_function(["1"], [1, 1]), "分子 不是實數"),
        (lambda: transfer_function([math.nan], [1, 1]), "NaN"),
        (lambda: transfer_function([1], [1e-300, 1e300]), "相差太大"),
        (lambda: transfer_function([1], [1, 1], 0), "取樣週期 0 秒"),
        (lambda: transfer_function([1], [1, 1], -1), "取樣週期 -1 秒"),
        (lambda: transfer_function([1], np.ones(102)), "101 個狀態，超過上限 100"),
        (lambda: state_space([[1, 2]], [1], [1]), "A 是"),
        (lambda: state_space([[1, 2], [3]], [1], [1]), "A 不是實數的陣列"),
        (lambda: state_space(np.eye(2), [1], [1, 0]), "B 是"),
        (lambda: state_space(np.eye(2), [1, 0], [1]), "C 是"),
        (lambda: state_space(-1, 1, 1, [[1, 2]]), "D 是"),
        (lambda: state_space([], 1, 1), "A 是空的"),
        (lambda: zero_pole_gain([], [-1 + 2j], 1), r"極點 -1 \+ 2j 沒有對應的共軛"),
        (lambda: zero_pole_gain([], [-1 - 2j], 1), "極點 -1 - 2j 沒有對應的共軛"),
        (lambda: zero_pole_gain([], [2j, 2j, -2j], 1), "極點 2j 沒有對應的共軛"),
        (lambda: zero_pole_gain([], [-1], 0), "倍率是 0"),
        (lambda: zero_pole_gain([], [-1], [1, 2]), "倍率不是一個數字"),
        (lambda: zero_pole_gain(["a"], [-1], 1), "零點不是一列數字"),
        (lambda: zero_pole_gain([math.inf], [-1], 1), "零點含有"),
        (lambda: state_space(-1, [[1, 1]], 1).as_transfer_function(), "2 個輸入、1 個輸出"),
        (lambda: state_space(-1, 1, 1).channel(1, 0), "沒有編號 1 的輸出"),
        (lambda: state_space(-1, 1, 1).channel(0, True), "沒有編號 True 的輸入"),
        (lambda: state_space(-1, 1, 1).evaluate(math.nan), "不是有限的數字"),
    ],
)
def test_wrong_input_is_explained(make, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        make()
    assert caught.value.fix


def test_results_can_not_be_changed():
    system = transfer_function([1, 3], [1, 3, 2])
    for array in (system.a, system.poles, system.zeros, system.steady_gain, system.numerator):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 線性系統\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output


def test_repeated_pole_close_to_another_is_still_an_integrator():
    # 平均值的誤差比捨入誤差大得多；曾經得到 -1e10 的穩態增益
    exact = zero_pole_gain([0.994], [0.99, 1, 1], 4e-4, 0.01)
    system = state_space(exact.a, exact.b, exact.c, exact.d, 0.01)
    assert [(m.pole, m.count) for m in system.modes if m.count > 1] == [(1, 2)]
    assert system.steady_gain[0, 0] == math.inf
