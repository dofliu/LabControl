"""轉換系統的寫法：和手算、直接代入的頻率響應及 python-control 比對。"""

from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.conversion import convert, largest_change
from labcontrol.analysis.discretization import Method, discretize
from labcontrol.analysis.interconnection import series
from labcontrol.analysis.systems import (
    Form,
    LinearSystemError,
    Stability,
    from_parts,
    state_space,
    transfer_function,
    zero_pole_gain,
)

POLYNOMIALS, ROOTS, MATRICES = Form.POLYNOMIALS, Form.ROOTS, Form.MATRICES


def response(system, points):
    """不使用轉換的程式，直接由各種寫法本身的內容計算。"""
    if system.form is ROOTS:
        zeros, poles, gain = system.as_roots()
        top = np.prod(points[:, None] - zeros, axis=1)
        return gain * top / np.prod(points[:, None] - poles, axis=1)
    if system.form is POLYNOMIALS:
        return np.polyval(system.numerator, points) / np.polyval(system.denominator, points)
    eye = np.eye(system.order)
    each = [system.c @ np.linalg.solve(p * eye - system.a, system.b) + system.d for p in points]
    return np.array(each)[:, 0, 0]


def test_spring_in_every_form_matches_hand_calculation():
    # (2 s + 6) / (s² + 2 s + 5)：零點 -3，極點 -1 ± 2j，倍率 2
    matrices = state_space([[0, 1], [-5, -2]], [0, 1], [6, 2])
    for source in (
        matrices,
        transfer_function([4, 12], [2, 4, 10]),
        zero_pole_gain([-3], [-1 + 2j, -1 - 2j], 2),
    ):
        for form in Form:
            if form is source.form:
                continue
            found = convert(source, form)
            assert found.form is form and found.sample_time is None
            if form is ROOTS:
                zeros, poles, gain = found.as_roots()
                assert zeros == pytest.approx([-3]) and gain == pytest.approx(2)
                assert poles == pytest.approx([-1 - 2j, -1 + 2j])
            elif form is POLYNOMIALS:
                scale = found.denominator[0]
                assert found.numerator / scale == pytest.approx([2, 6])
                assert found.denominator / scale == pytest.approx([1, 2, 5])
            else:
                assert found.numerator is None and found.denominator is None
                assert np.array_equal(found.a, source.a) and np.array_equal(found.c, source.c)
                # 第一個狀態是輸出：a = [[-2, 1], [-5, 0]]，b = [2, 6]
                assert np.allclose(found.a, [[-2, 1], [-5, 0]]) and np.allclose(found.b.T, [[2, 6]])


def test_repeated_roots_become_equal():
    # (s + 2)² / (s + 1)³，由係數計算的根會散開
    source = transfer_function(3 * np.poly([-2, -2]), np.poly([-1, -1, -1]))
    assert len(set(source.poles)) == 3
    zeros, poles, gain = convert(source, ROOTS).as_roots()
    assert len(set(poles)) == 1 and poles == pytest.approx([-1] * 3, abs=1e-12)
    assert len(set(zeros)) == 1 and zeros == pytest.approx([-2] * 2, abs=1e-12)
    assert gain == 3
    # 重複的共軛極點完全對稱
    poles = convert(transfer_function([1], np.poly([-1 + 2j, -1 - 2j] * 2).real), ROOTS).poles
    assert len(set(poles)) == 2 and poles[0] == poles[-1].conjugate()


def test_roots_on_the_boundary_are_exact():
    source = transfer_function([1, 0], [1, 0, 4, 0, 0])  # s / (s² (s² + 4))
    zeros, poles, _ = convert(source, ROOTS).as_roots()
    assert np.array_equal(zeros, [0])
    assert np.count_nonzero(poles == 0) == 2 and np.count_nonzero(poles.real) == 0
    # 由矩陣計算的零點有捨入誤差：1/(s+1) + 1/(s+2) - 4.5/(s+3) 在 s = 0 是 0
    inexact = 0
    for seed in range(30):  # 有些剛好沒有誤差，和 NumPy 的版本有關
        turn = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
        a = turn @ np.diag([-1.0, -2.0, -3.0]) @ turn.T
        source = state_space(a, turn @ np.ones(3), np.array([1, 1, -4.5]) @ turn.T)
        inexact += np.abs(source.zeros).min() > 0
        assert np.count_nonzero(convert(source, ROOTS).as_roots()[0] == 0) == 1
    assert inexact
    # z = 1 的雙積分器：T²/2 (z + 1) / (z - 1)²
    held = discretize(transfer_function([1], [1, 0, 0]), 0.01).system
    zeros, poles, gain = convert(held, ROOTS).as_roots()
    assert np.array_equal(poles, [1, 1]) and zeros == pytest.approx([-1])
    assert gain == pytest.approx(5e-5)


@pytest.mark.parametrize("period", [None, 0.5])
def test_random_systems_keep_the_response(period):
    control = pytest.importorskip("control")
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(1, 7))
        pairs = int(rng.integers(0, n // 2 + 1))
        real = -(10 ** rng.uniform(-1, 1, n - pairs))
        poles = real[: n - 2 * pairs].astype(complex)
        up = real[n - 2 * pairs :] + 1j * 10 ** rng.uniform(-1, 1, pairs)
        poles = np.concatenate([poles, up, up.conj()])
        w = np.geomspace(0.03, 30, 40)
        points = 1j * w
        if period is not None:
            poles, points = np.exp(poles * period), np.exp(1j * w * period)
        base = np.diag(rng.uniform(0.5, 2, n)) + rng.normal(0, 0.2, (n, n))
        blocks = np.diag(poles.real)
        for k in range(pairs):  # 共軛的一對換成實數的 2 x 2 區塊
            i, j = n - 2 * pairs + k, n - pairs + k
            blocks[i, j], blocks[j, i] = poles[i].imag, -poles[i].imag
        a = base @ blocks @ np.linalg.inv(base)
        b, c, d = rng.normal(size=(n, 1)), rng.normal(size=(1, n)), rng.normal(size=(1, 1))
        first = state_space(a, b, c, d * rng.integers(0, 2), period)
        exact = control.ss(first.a, first.b, first.c, first.d, period or 0)(points)
        # 由每一種寫法換成每一種寫法
        for middle in (convert(first, POLYNOMIALS), convert(first, ROOTS)):
            for last in (convert(middle, f) for f in Form if f is not middle.form):
                assert last.sample_time == period and last.order == n
                for system in (middle, last):
                    error = np.abs(response(system, points) - exact)
                    assert error.max() <= 1e-7 * np.abs(exact).max()
                    assert largest_change(first, system) <= 1e-6


def test_cancelled_parts_are_kept():
    whole = state_space([[-1, 0], [0, 5]], np.eye(2), np.eye(2))
    for form in (POLYNOMIALS, ROOTS):
        found = convert(whole.channel(0, 0), form)  # 1 / (s + 1)，另有看不到的極點 5
        assert found.poles == pytest.approx([-1, 5]) and found.zeros == pytest.approx([5])
        assert found.stability is Stability.UNSTABLE and any("相消" in n for n in found.notes)


def test_gain_without_states():
    assert convert(transfer_function([3], [2]), ROOTS).as_roots()[2] == 1.5
    path = series([[1, 2], [3, 4]]).channel(1, 0)
    assert convert(path, POLYNOMIALS).as_transfer_function() == ([3], [1])


def test_close_roots_keep_the_matrices_when_a_polynomial_is_inaccurate():
    """取樣很快時不能寫成多項式，仍可以列出零點與極點，存檔的內容也能還原。"""
    slow = zero_pole_gain([-0.5], [-1, -2, -3, -4, -5], 7)
    held = discretize(slow, 1e-4, Method.HOLD).system
    assert held.form is MATRICES
    with pytest.raises(LinearSystemError, match="捨入誤差"):
        convert(held, POLYNOMIALS)
    found = convert(held, ROOTS)
    assert found.form is ROOTS and np.array_equal(found.a, held.a)
    assert found.poles.real == pytest.approx(np.exp(-1e-4 * np.arange(5, 0, -1)), abs=1e-10)
    assert from_parts(found.parts, found.sample_time).form is ROOTS
    points = np.exp(1j * np.geomspace(0.1, 1e4, 50) * 1e-4)
    assert response(found, points) == pytest.approx(response(held, points), rel=1e-6)
    assert largest_change(held, found) <= 1e-6  # 倍率極低的頻率也使用和轉換相同的標準
    assert np.array_equal(convert(found, MATRICES).a, held.a)


@pytest.mark.parametrize(
    ("system", "form", "message"),
    [
        (transfer_function([1], [1, 1]), POLYNOMIALS, "已經是轉移函數"),
        (transfer_function([1], [1, 1]), "ROOTS", "不是系統的寫法"),
        (transfer_function([3], [2]), MATRICES, "沒有狀態"),
        (transfer_function([0], [1, 1]), ROOTS, "輸出和輸入無關"),
        (state_space(np.diag([-1, -2]), [1, 0], [0, 1]), ROOTS, "輸出和輸入無關"),
        (state_space(np.diag([-1, -2]), np.eye(2), np.eye(2)), ROOTS, "2 個輸入、2 個輸出"),
        (state_space(np.diag([-1, -2]), np.eye(2), np.eye(2)), POLYNOMIALS, "2 個輸入、2 個輸出"),
    ],
)
def test_reason_is_explained(system, form, message):
    with pytest.raises(LinearSystemError, match=message) as caught:
        convert(system, form)
    assert caught.value.fix


def test_largest_change_is_the_relative_difference():
    lag = transfer_function([3], [1, 2])
    assert largest_change(lag, lag) == 0
    assert largest_change(lag, transfer_function([3.03], [1, 2])) == pytest.approx(0.01, rel=1e-4)
    none = transfer_function([0], [1, 2])
    assert largest_change(none, none) == 0 and largest_change(none, lag) == np.inf


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    section = text.split("### 轉換系統的寫法\n", 1)[1].split("\n### ", 1)[0]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    exec(code, {})
    assert capsys.readouterr().out == section.split("```text\n", 1)[1].split("```", 1)[0]


def test_pole_that_is_almost_zero():
    """取樣遠慢於系統時，極點是 e^(-40)，頻率響應的比較點不能全部落在範圍之外。"""
    slow = discretize(state_space([[-1000.0]], [[1000.0]], [[1.0]]), 0.04).system
    found = convert(slow, Form.ROOTS)
    assert found.poles[0].real == pytest.approx(np.exp(-40), rel=1e-6)
    assert found.steady_gain[0, 0] == pytest.approx(1, rel=1e-12)
