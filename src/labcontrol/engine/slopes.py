"""以數值方法求函數的斜率，並分辨轉折、跳變與無限大的斜率。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from labcontrol.core.errors import LabControlError

EPSILON = float(np.finfo(float).eps)
_LEVELS = 6  # 外插使用的步長個數
_CHECK = 2.0**-10  # 另外以小得多的步長確認，才不會被週期性的函數誤導
_WANTED = 1e-9  # 斜率的相對誤差低於這個值就停止
_ACCEPTED = 1e-5  # 縮小步長也達不到上面的要求時，仍可接受的相對誤差

Function = Callable[[float], np.ndarray]


@dataclass(frozen=True)
class Slope:
    """``values`` 是各個結果對輸入的斜率；``problems`` 是沒有確定斜率的結果與原因。

    有問題的斜率是大略的估計值，只供尋找平衡點時決定方向。
    """

    values: np.ndarray
    problems: dict[int, str]


def slope(function: Function, sides: Function, at: float) -> Slope:
    """求 ``function`` 在 ``at`` 的斜率。

    ``sides`` 是在轉折處變號的函數值。目前不為 0 的，改變輸入時不可變號，否則會跨越轉折；
    目前剛好為 0 時，由兩側的斜率是否相同判斷。
    """
    center = _tried(function, at)
    size = center.size
    if not size:
        return Slope(np.zeros(0), {})
    side = np.sign(_tried(sides, at))
    scale = 2.0 ** round(math.log2(max(1.0, abs(at))))
    smallest = max(2.0**-26 * abs(at), 2.0**-60)

    def pair(h: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        """兩側的函數值與實際的步長；跨越轉折時是 None。"""
        above, below = at + h, at - h
        for x in (above, below):
            now = np.sign(_tried(sides, x))
            if now.shape != side.shape or np.any((side != 0) & (now != side)):
                return None
        return _tried(function, above), _tried(function, below), (above - below) / 2

    best, error = np.full(size, np.nan), np.full(size, np.inf)
    left, right = np.zeros(size), np.zeros(size)
    kinked = np.zeros(size, dtype=bool)
    done = np.zeros(size, dtype=bool)
    crossed = True  # 每個步長都跨越轉折
    previous: list[np.ndarray] = []
    h = scale / 32
    while h >= smallest and not done.all():
        found = pair(h)
        if found is None:
            previous = []
            h /= 2
            continue
        crossed = False
        above, below, width = found
        with np.errstate(all="ignore"):
            row = [(above - below) / (2 * width)]
            for order, old in enumerate(previous[: _LEVELS - 1], 1):
                row.append(row[-1] + (row[-1] - old) / (4.0**order - 1))
            noise = 8 * EPSILON * np.maximum(np.abs(above), np.abs(below)) / width
            if len(previous) >= 2:
                change = np.maximum(np.abs(row[-1] - previous[-1]), np.abs(row[-1] - row[-2]))
                better = ~done & (change < error)
                enough = better & (change <= _WANTED * np.abs(row[-1]) + noise)
                if better.any():
                    # 只差在達到要求時才確認；最後仍達不到要求的，另外判斷。
                    wanted = enough.copy()
                    near = pair(width * _CHECK) if enough.any() else None
                    if near is None:
                        enough[:] = False
                    else:
                        up, down, tiny = near
                        rough = 8 * EPSILON * np.maximum(np.abs(up), np.abs(down)) / tiny
                        same = np.abs((up - down) / (2 * tiny) - row[-1])
                        enough &= same <= 1e-4 * np.abs(row[-1]) + rough
                        # 平滑時兩側斜率的差和步長成正比，轉折時不隨步長改變。
                        after, before = (up - center) / tiny, (center - down) / tiny
                        gap = np.abs(after - before)
                        wide = np.abs(above - 2 * center + below) / width
                        bent = (gap > 0.25 * wide) & (
                            gap > 1e-6 * np.maximum(np.abs(after), np.abs(before)) + 4 * rough
                        )
                        kinked |= enough & bent
                        left = np.where(enough, before, left)
                        right = np.where(enough, after, right)
                        done |= enough
                    accept = better & (enough | ~wanted)  # 沒有通過確認的不採用
                    best = np.where(accept, row[-1], best)
                    error = np.where(accept, change, error)
        previous = row
        h /= 2

    problems: dict[int, str] = {}
    fallback = None
    for i in np.flatnonzero(~done | kinked):
        if done[i]:
            problems[int(i)] = (
                f"剛好在轉折點，兩側的斜率不同（輸入減少時 {left[i]:.4g}，增加時 {right[i]:.4g}）"
            )
        elif crossed:
            problems[int(i)] = "太接近轉折點，輸入只要有極小的變化就會跨越"
        elif not error[i] <= _ACCEPTED * abs(best[i]):
            problems[int(i)] = "在這一點沒有確定的斜率，可能是輸出跳變、斜率無限大或沒有定義"
        if not done[i] and int(i) in problems:
            if fallback is None:
                fallback = _rough(function, center, at, scale)
            best[i] = fallback[i]
    return Slope(best, problems)


def _rough(function: Function, center: np.ndarray, at: float, scale: float) -> np.ndarray:
    """較大範圍的平均斜率，任一側算得出來就使用。"""
    h = scale * 2.0**-10
    above, below = _tried(function, at + h), _tried(function, at - h)
    with np.errstate(all="ignore"):
        options = [(above - below) / (2 * h), (above - center) / h, (center - below) / h]
    result = np.zeros(center.size)
    for value in reversed(options):
        result = np.where(np.isfinite(value), value, result)
    return result


def _tried(function: Function, x: float) -> np.ndarray:
    """算不出來時是 NaN，例如自訂程式碼在定義域外丟出例外。"""
    try:
        with np.errstate(all="ignore"):
            return np.asarray(function(x), dtype=np.float64)
    except (LabControlError, ArithmeticError, ValueError):
        return np.full(1, np.nan)
