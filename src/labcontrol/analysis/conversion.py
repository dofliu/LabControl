"""在轉移函數、零點與極點及狀態空間之間轉換，並確認頻率響應沒有改變。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from labcontrol.analysis.systems import (
    Form,
    LinearSystem,
    LinearSystemError,
    _checkpoints,
    _frozen,
    _ordered,
    _product,
    _require_same,
    _unrelated,
    state_space,
    transfer_function,
    zero_pole_gain,
)

_FLOOR = 1e-6  # 比較時，倍率以最高倍率的這個比例為下限
_CHANGED = "轉換成{}時，捨入誤差會改變系統的特性"
_FIX = "保留原本的寫法，或把系統拆成幾個低階的部分"


def convert(system: LinearSystem, form: Form) -> LinearSystem:
    """換成另一種寫法，不移除相消的極點與零點。

    轉移函數與零點、極點只能表示一個輸入與一個輸出，其他的系統先以 ``channel`` 選擇。
    頻率響應的相對差距超過百萬分之一，或系統不能以這種寫法表示時，說明原因並拒絕。
    """
    if not isinstance(form, Form):
        raise LinearSystemError(f"{form!r} 不是系統的寫法", fix="使用 Form 的項目")
    if system.form is form:
        raise LinearSystemError(f"系統已經是{form.value}", fix="選擇另一種寫法")
    if form is Form.MATRICES:
        if not system.order:
            raise LinearSystemError(
                "系統只有倍率，沒有狀態，不能寫成狀態空間", fix="保留原本的寫法"
            )
        result = state_space(system.a, system.b, system.c, system.d, system.sample_time)
    elif form is Form.POLYNOMIALS:
        result = transfer_function(*system.as_transfer_function(), system.sample_time)
    else:
        return _with_roots(system)
    _check(system, result)
    return result


def largest_change(before: LinearSystem, after: LinearSystem) -> float:
    """兩個系統的頻率響應最大的相對差距，頻率涵蓋 ``before`` 的極點與零點附近。

    只用於一個輸入與一個輸出。倍率極低的頻率受捨入誤差影響，因此分母加上最高倍率的百萬分之一；
    和 ``convert`` 使用相同的標準，轉換成功時不超過百萬分之一。
    """
    points = _checkpoints(*before._exact_at_origin, before.sample_time)
    wanted, found = (s.evaluate(points)[:, 0, 0] for s in (before, after))
    size = np.abs(wanted)
    room = size + _FLOOR * size.max(initial=0.0)
    if not room.any():  # 輸出和輸入無關
        return 0.0 if not found.any() else math.inf
    return float((np.abs(found - wanted) / room).max())


def _with_roots(system: LinearSystem) -> LinearSystem:
    if system.d.shape != (1, 1):
        system.as_transfer_function()  # 說明須先選擇一組輸入與輸出
    top, bottom = system.numerator, system.denominator
    zero = _unrelated(system.a, system.b, system.c, system.d) if top is None else not top.any()
    if zero:
        raise LinearSystemError(
            "輸出和輸入無關，不能寫成零點、極點與倍率", fix="保留原本的寫法，或選擇另一條路徑"
        )
    raw = system._exact_at_origin
    # 重複的根計算後會散開；先使用合併後的值，不符合時才使用原本的值。
    for zeros, poles in (_joined(system), raw):
        if (len(zeros), len(poles)) != (len(raw[0]), len(raw[1])):
            continue
        if top is None or bottom is None:
            gain = _fitted_gain(system, zeros, poles)
        else:
            gain = float(top[0] / bottom[0])
        try:
            result = zero_pole_gain(zeros, poles, gain, system.sample_time)
        except LinearSystemError:  # 不能展開成多項式時，沿用原本的矩陣
            roots = _frozen(_ordered(zeros)), _frozen(_ordered(poles))
            result = replace(system, numerator=None, denominator=None, _roots=roots, _lead=gain)
        try:
            _check(system, result)
        except LinearSystemError as error:
            failed = error
        else:
            return result
    raise failed


def _fitted_gain(system: LinearSystem, zeros: np.ndarray, poles: np.ndarray) -> float:
    """使頻率響應相同的倍率。取樣很快時 z 很大處的值幾乎全部相消，因此在極點與零點附近比較。"""
    points = _checkpoints(zeros, poles, system.sample_time)
    shape = _product(zeros, poles, 1.0, points)
    return float(np.median((system.evaluate(points)[:, 0, 0] / shape).real))


def _check(before: LinearSystem, after: LinearSystem) -> None:
    points = _checkpoints(np.zeros(0), before.poles, before.sample_time)
    if before.d.size == 1:
        points = _checkpoints(*before._exact_at_origin, before.sample_time)
    reason = _CHANGED.format(after.form.value)
    _require_same(after.evaluate(points), before.evaluate(points), reason, _FIX)


def _joined(system: LinearSystem) -> tuple[np.ndarray, np.ndarray]:
    """零點與極點，無法分辨的合併成相同的值，太接近界線的放在界線上。"""
    zeros = []
    for center, members in system._zero_roots.groups:
        near = abs(center - system._origin) <= system._zero_roots.room(center)
        zeros.append((complex(system._origin) if near else center, len(members)))
    return _repeated(zeros), _repeated((mode.pole, mode.count) for mode in system.modes)


def _repeated(roots: Iterable[tuple[complex, int]]) -> np.ndarray:
    """依次數重複列出；共軛的一對由虛部為正的產生，兩者才完全對稱。"""
    found: list[complex] = []
    for root, count in roots:
        if root.imag >= 0:
            found += [root] * count
            found += [root.conjugate()] * (count if root.imag else 0)
    return np.array(found, complex)
