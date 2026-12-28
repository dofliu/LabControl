"""線性系統的組合：串聯、並聯與回授；檢查可控制性與可觀測性，並移除相消的部分（最小實現）。

組合後保留全部的狀態，依引數的順序排列。相消的極點由輸入與輸出看不到，但在實際的系統中仍然存在，
因此組合時不自動移除，由 ``minimal`` 另外處理並說明移除了什麼。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.linalg

from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Mode,
    Stability,
    _balanced,
    _check_order,
    _checkpoints,
    _frozen,
    _numbers,
    _Roots,
    _written,
)

# 一個倍率也可以直接寫成數字或矩陣
System = LinearSystem | float | np.ndarray

_LOOP = 1e-10  # 代數迴路的條件數倒數低於這個值時，結果的有效位數不足
_STRUCTURE = 1e-10  # 檢查可控制性與可觀測性時，視為 0 的相對大小
_CANCEL = 1e-8  # 移除相消的部分時，輸入與輸出兩側各自視為 0 的相對大小
_SAME = 1e-6  # 移除之後，頻率響應允許的相對差距
_LEAST = 1e-15
_MAX_LISTED = 8
_FLOOR = 1e-12  # 倍率低於最高倍率的這個比例時，受捨入誤差影響，不比較


@dataclass(frozen=True)
class Structure:
    """``uncontrollable`` 是輸入無法改變的模態，``unobservable`` 是由輸出看不到的模態。

    ``count`` 是其中無法控制或觀測的個數，可能少於這個極點重複的次數。
    """

    uncontrollable: tuple[Mode, ...]
    unobservable: tuple[Mode, ...]

    @property
    def controllable(self) -> bool:
        return not self.uncontrollable

    @property
    def observable(self) -> bool:
        return not self.unobservable

    @property
    def stabilizable(self) -> bool:
        """不能控制的模態都會自行衰減，因此仍可用狀態回授使系統穩定。"""
        return all(m.stability is Stability.STABLE for m in self.uncontrollable)

    @property
    def detectable(self) -> bool:
        """看不到的模態都會自行衰減，因此仍可用觀測器估計狀態。"""
        return all(m.stability is Stability.STABLE for m in self.unobservable)

    @property
    def notes(self) -> tuple[str, ...]:
        notes = []
        if self.uncontrollable:
            text = f"輸入無法改變極點 {_listed(self.uncontrollable)}"
            if not self.stabilizable:
                text += "；其中有不會自行衰減的部分，任何控制器都不能使系統穩定，須改變輸入的位置"
            notes.append(text)
        if self.unobservable:
            text = f"由輸出看不到極點 {_listed(self.unobservable)}"
            if not self.detectable:
                text += "；其中有不會自行衰減的部分，無法由輸出得知它的大小，須增加量測"
            notes.append(text)
        return tuple(notes)


@dataclass(frozen=True, eq=False)
class Reduction:
    """``system`` 是移除之後的系統；狀態經過重新組合，不再對應原本的物理量。

    沒有可以移除的部分時，``system`` 就是原本的系統。``difference`` 是頻率響應最大的相對差距。
    """

    system: LinearSystem
    uncontrollable: tuple[Mode, ...]
    unobservable: tuple[Mode, ...]
    difference: float

    @property
    def removed(self) -> tuple[Mode, ...]:
        return self.uncontrollable + self.unobservable

    @property
    def notes(self) -> tuple[str, ...]:
        notes = []
        if self.removed:
            notes.append(
                f"移除極點 {_listed(self.removed)}；狀態經過重新組合，不再對應原本的物理量"
            )
        hidden = [m for m in self.removed if m.stability is not Stability.STABLE]
        if hidden:
            notes.append(
                f"其中極點 {_listed(hidden)} 不會自行衰減：實際的系統內部仍可能持續變大，"
                "不能以移除後的系統判斷穩定性"
            )
        if self.difference > _SAME:
            notes.append(f"移除的部分只是接近相消，頻率響應最多改變 {100 * self.difference:.2g}%")
        return tuple(notes)


# --- 組合 ---


@np.errstate(all="ignore")  # 超出範圍時由 _joined 說明
def series(*systems: System) -> LinearSystem:
    """依訊號經過的順序串聯，前一個的輸出是下一個的輸入。數字表示每個訊號乘上相同的倍率。"""
    first, *others = _parts(systems)
    if isinstance(first, float):  # 大小由後面第一個系統決定
        size = next((s.inputs for s in others if isinstance(s, LinearSystem)), 1)
        first = _gain(first * np.eye(size))
    whole = first
    for number, part in enumerate(others, 2):
        after = _gain(part * np.eye(whole.outputs)) if isinstance(part, float) else part
        if after.inputs != whole.outputs:
            raise LinearSystemError(
                f"第 {number} 個系統有 {after.inputs} 個輸入，前一個有 {whole.outputs} 個輸出",
                fix="依訊號經過的順序填入，並使個數相同；需要選擇時使用 channel",
            )
        whole = _joined(
            whole,
            after,
            [[whole.a, None], [after.b @ whole.c, after.a]],
            [whole.b, after.b @ whole.d],
            [after.d @ whole.c, after.c],
            after.d @ whole.d,
        )
    return whole


@np.errstate(all="ignore")  # 超出範圍時由 _joined 說明
def parallel(*systems: System) -> LinearSystem:
    """使用相同的輸入，輸出相加。要相減時，先以 ``series(系統, -1)`` 改變正負號。"""
    parts = _parts(systems)
    shape = next((s.d.shape for s in parts if isinstance(s, LinearSystem)), (1, 1))
    whole = None
    for number, part in enumerate(parts, 1):
        if isinstance(part, float):
            if shape != (1, 1):
                raise LinearSystemError(
                    f"第 {number} 個是一個數字，但系統有 {shape[1]} 個輸入、{shape[0]} 個輸出",
                    fix="改填每個輸出一列、每個輸入一行的矩陣",
                )
            part = _gain(np.array([[part]]))
        if part.d.shape != shape:
            raise LinearSystemError(
                f"第 {number} 個系統有 {part.inputs} 個輸入、{part.outputs} 個輸出，"
                f"其他的有 {shape[1]} 個輸入、{shape[0]} 個輸出",
                fix="並聯的系統須有相同個數的輸入與輸出",
            )
        if whole is None:
            whole = part
            continue
        whole = _joined(
            whole,
            part,
            [[whole.a, None], [None, part.a]],
            [whole.b, part.b],
            [whole.c, part.c],
            whole.d + part.d,
        )
    assert whole is not None
    return whole


@np.errstate(all="ignore")
def feedback(forward: System, back: System = 1.0, sign: int = -1) -> LinearSystem:
    """閉迴路：``y = forward (r + sign × back y)``，預設是負回授。

    由參考輸入 r 到輸出 y。數字的 ``back`` 表示每個輸出乘上相同的倍率，接回同一個編號的輸入。
    """
    if isinstance(sign, bool) or sign not in (1, -1):
        raise LinearSystemError(f"回授的正負號是 {sign!r}", fix="負回授填 -1，正回授填 1")
    g, h = _parts((forward, back))
    if isinstance(g, float):
        g = _gain(g * np.eye(h.outputs if isinstance(h, LinearSystem) else 1))
    if isinstance(h, float):
        if g.inputs != g.outputs:
            raise LinearSystemError(
                f"系統有 {g.inputs} 個輸入、{g.outputs} 個輸出，不能以一個數字回授",
                fix="改填每個輸入一列、每個輸出一行的矩陣",
            )
        h = _gain(h * np.eye(g.inputs))
    if (h.inputs, h.outputs) != (g.outputs, g.inputs):
        raise LinearSystemError(
            f"回授的系統有 {h.inputs} 個輸入、{h.outputs} 個輸出，"
            f"應為 {g.outputs} 個輸入、{g.inputs} 個輸出",
            fix="回授的輸入是前向系統的輸出，回授的輸出加到前向系統的輸入",
        )
    # 兩邊都有直接饋通時，輸入由聯立方程式 loop · u = r + sign (Ch xh + Dh Cg xg) 決定。
    loop = np.eye(g.inputs) - sign * h.d @ g.d
    if not np.isfinite(loop).all():
        raise _too_large()
    # 各輸入的單位可能不同，先調整大小再判斷；兩項大小相近而抵銷時，也以抵銷之前的大小比較。
    balanced = scipy.linalg.matrix_balance(loop, permute=False)[0]
    size = max(1.0, float(np.linalg.norm(balanced, 2)))
    if np.linalg.svd(balanced, compute_uv=False)[-1] <= _LOOP * size:
        raise LinearSystemError(
            "回授形成沒有唯一解的代數迴路：直接饋通繞一圈的倍率剛好使輸入無法決定",
            fix="改變倍率或正負號，或在迴路中加入延遲、低通濾波等沒有直接饋通的部分",
        )
    solved = np.linalg.solve(loop, np.eye(g.inputs))
    from_g, from_h = sign * solved @ h.d @ g.c, sign * solved @ h.c
    c = [g.c + g.d @ from_g, g.d @ from_h]
    d = g.d @ solved
    return _joined(
        g,
        h,
        [[g.a + g.b @ from_g, g.b @ from_h], [h.b @ c[0], h.a + h.b @ c[1]]],
        [g.b @ solved, h.b @ d],
        c,
        d,
    )


def _parts(systems: tuple[System, ...]) -> list[LinearSystem | float]:
    """檢查取樣週期，並把矩陣換成沒有狀態的系統；數字的大小由相鄰的系統決定，先保留。"""
    if not systems:
        raise LinearSystemError("沒有指定系統", fix="至少填入一個系統")
    parts: list[LinearSystem | float] = []
    for value in systems:
        if isinstance(value, LinearSystem):
            parts.append(value)
            continue
        gain = _numbers("倍率", value)
        if gain.ndim == 1 or not gain.size:
            raise LinearSystemError(
                "倍率不是數字或矩陣", fix="矩陣寫成每個輸出一列，例如 [[1, 0], [0, 2]]"
            )
        parts.append(_gain(gain) if gain.ndim else float(gain))
    # 沒有狀態也沒有指定取樣週期的系統只是倍率，連續與離散都可以使用。
    timed = [p for p in parts if isinstance(p, LinearSystem) and (p.order or not p.continuous)]
    for part in timed[1:]:
        one, other = timed[0].sample_time, part.sample_time
        if one is None or other is None:
            same = one is other
        else:
            same = math.isclose(one, other, rel_tol=1e-9)
        if not same:
            listed = "與".join("連續" if t is None else f"取樣週期 {t:g} 秒" for t in (one, other))
            raise LinearSystemError(
                f"系統的時間不同（{listed}），不能直接組合",
                fix="先把各個系統換成相同的取樣週期，或全部使用連續系統",
            )
    if timed:
        period = timed[0].sample_time
        parts = [replace(p, sample_time=period) if isinstance(p, LinearSystem) and not p.order
                 else p for p in parts]  # fmt: skip
    return parts


def _gain(matrix: np.ndarray) -> LinearSystem:
    outputs, inputs = matrix.shape
    empty = _frozen(np.zeros((0, 0)))
    return LinearSystem(
        empty,
        _frozen(np.zeros((0, inputs))),
        _frozen(np.zeros((outputs, 0))),
        _frozen(matrix),
    )


def _too_large() -> LinearSystemError:
    return LinearSystemError("組合後的係數超出可計算的範圍", fix="檢查各系統的係數與單位")


def _joined(
    first: LinearSystem, second: LinearSystem, a: list, b: list, c: list, d: np.ndarray
) -> LinearSystem:
    """``a`` 的 None 是 0。"""
    n, m = first.order, second.order
    _check_order(n + m)
    whole = np.zeros((n + m, n + m))
    for block, rows, columns in (
        (a[0][0], slice(n), slice(n)),
        (a[0][1], slice(n), slice(n, None)),
        (a[1][0], slice(n, None), slice(n)),
        (a[1][1], slice(n, None), slice(n, None)),
    ):
        if block is not None:
            whole[rows, columns] = block
    matrices = [whole, np.vstack(b), np.hstack(c), d]
    if not all(np.isfinite(m).all() for m in matrices):
        raise _too_large()
    # 倍率沒有取樣週期，由有狀態的一方決定。
    period = first.sample_time if first.sample_time is not None else second.sample_time
    return LinearSystem(*(_frozen(m) for m in matrices), period)


# --- 可控制性、可觀測性與最小實現 ---


def structure(system: LinearSystem) -> Structure:
    """找出不能由輸入控制，以及不能由輸出觀測的模態。

    只有受捨入誤差影響而無法和 0 分辨時才列出；影響很小但不是 0 的仍算可以控制或觀測。
    """
    if not system.order:
        return Structure((), ())
    a, b, c, _, _ = _by_states(system.a, system.b, system.c)
    found = (
        _separate(a, b, c, lambda _: _STRUCTURE)[3],
        _separate(a.T, c.T, b.T, lambda _: _STRUCTURE)[3],
    )
    return Structure(*(_matched(system, poles) for poles in found))


def minimal(system: LinearSystem, tolerance: float | None = None) -> Reduction:
    """移除不能控制或不能觀測的部分，輸入與輸出的關係不變，狀態的個數最少。

    ``tolerance`` 不填時只移除相消的部分，也就是相差在捨入誤差的範圍附近。填入時是頻率響應允許的
    相對變化，例如 0.01，會再移除接近相消的部分；不會自行衰減的模態即使接近相消也保留，
    因為剩餘的影響會隨時間變大。
    """
    if tolerance is not None:
        value = _numbers("允許的變化", tolerance)
        if value.ndim or not _SAME <= value < 1:
            raise LinearSystemError(
                f"允許的變化 {tolerance!r} 不合規定",
                fix=f"填入 {_SAME:g} 以上、小於 1 的數字，或不填",
            )
        tolerance = float(value)
    unchanged = Reduction(system, (), (), 0.0)
    if not system.order:
        return unchanged
    points = _checkpoints(*system._exact_at_origin, system.sample_time)
    wanted = system.evaluate(points)
    level = max(_CANCEL, tolerance or 0.0)
    # 由較寬的標準開始；頻率響應改變太多時，表示移除了有影響的部分，改用較嚴的標準。
    while level >= _LEAST:

        def limit(pole: complex, level: float = level) -> float:
            steady = _nearest(system, pole).stability is Stability.STABLE
            return level if steady else min(level, _CANCEL)

        def strict(pole: complex, level: float = level) -> float:
            return min(level / _CANCEL, 1.0) * _STRUCTURE

        # 先移除 structure 列出的部分，再由輸入與輸出合起來的影響判斷：只有一側的誤差時，
        # 後者會把誤差平均分給兩側而低估它有多接近 0；反過來，前者會受狀態使用的單位影響。
        a, b, c = system.a, system.b, system.c
        first: list[complex] = []
        second: list[complex] = []
        for scale, rule in ((_by_states, strict), (_by_channels, limit)):
            if not len(a):
                break
            a, b, c, of_input, of_output = scale(a, b, c)
            a, b, c, poles = _separate(a, b, c, rule)
            first += poles
            at, ct, bt, poles = _separate(a.T, c.T, b.T, rule)
            second += poles
            a, b, c = at.T, bt.T * of_input, ct.T * of_output[:, None]
        if not first and not second:
            return unchanged
        reduced = LinearSystem(_frozen(a), _frozen(b), _frozen(c), system.d, system.sample_time)
        difference = _difference(reduced._from_matrices(points), wanted)
        if difference <= (tolerance or _SAME):
            whole = _matched(system, first + second)
            left = _matched(system, first)
            return Reduction(reduced, left, _without(whole, left), difference)
        level /= 10
    return unchanged


def _by_states(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """只由 A 調整狀態的大小，並把每個輸入與輸出分別調整成和 A 相同的大小。

    最後兩項是各輸入與輸出的倍率，B 的各行與 C 的各列乘上它們就恢復原本的單位。
    """
    a, (scaling, _) = scipy.linalg.matrix_balance(a, permute=False, separate=True)
    b, c = b / scaling[:, None], c * scaling
    size = float(np.linalg.norm(a)) or 1.0
    of_input, of_output = np.linalg.norm(b, axis=0) / size, np.linalg.norm(c, axis=1) / size
    of_input[of_input == 0], of_output[of_output == 0] = 1.0, 1.0
    return a, b / of_input, c / of_output[:, None], of_input, of_output


def _by_channels(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """使每個狀態由輸入得到的影響和對輸出的影響相同，和狀態使用的單位無關。"""
    a, b, c, _, scaling = _balanced(a, b, c, np.zeros((len(c), b.shape[1])))
    n, m = len(a), b.shape[1]
    return a, b, c, 1 / scaling[n : n + m], scaling[n + m :]


def _separate(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, limit: Callable[[complex], float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[complex]]:
    """反覆移除輸入無法改變的模態，並列出移除的極點。

    極點 p 不能控制時，``[A - p I, B]`` 的秩不足，存在 w 使 ``wᴴ A = p wᴴ`` 且 ``wᴴ B = 0``。
    以正交轉換把 w 排到最後，那一列只和自己有關，也不受輸入影響，因此可以直接移除。
    和由 B、A B、A² B… 組成的矩陣求秩相比，不會因為高次方而損失有效位數。
    """
    removed: list[complex] = []
    while n := len(a):
        size = float(np.linalg.norm(np.hstack([a, b]))) or 1.0
        basis = np.zeros((n, 0))
        for center, _ in _Roots.of(a).groups:
            if center.imag < 0:
                continue
            pole, vector, smallest = _weakest(a, b, center)
            if smallest > limit(center) * size:
                continue
            parts = [vector.real, vector.imag] if pole.imag else [vector.real]
            fresh = np.column_stack(parts)
            # 和已找到的方向太接近時留到下一輪，避免放大誤差。
            fresh = fresh - basis @ (basis.T @ fresh)
            u, s, _ = np.linalg.svd(fresh, full_matrices=False)
            if basis.shape[1] and s[-1] < 0.01:
                continue
            basis = np.hstack([basis, u])
            removed += [pole, pole.conjugate()] if pole.imag else [pole]
        gone = basis.shape[1]
        if not gone:
            break
        keep = np.linalg.qr(basis, mode="complete")[0][:, gone:]
        a, b, c = keep.T @ a @ keep, keep.T @ b, c @ keep
    return a, b, c, removed


def _weakest(a: np.ndarray, b: np.ndarray, pole: complex) -> tuple[complex, np.ndarray, float]:
    """最接近不能控制的方向。計算的極點有誤差，因此由這個方向修正後再算，取較小的結果。"""
    best: tuple[complex, np.ndarray, float] | None = None
    real = not pole.imag
    for _ in range(3):
        at: Any = pole.real if real else pole
        u, s, _ = np.linalg.svd(np.hstack([a - at * np.eye(len(a)), b]), full_matrices=False)
        w = u[:, -1]
        if best is None or s[-1] < best[2]:
            best = (complex(pole), w, float(s[-1]))
        pole = complex(w.conj() @ a @ w)
        if not real and not pole.imag:
            break
    assert best is not None
    return best


def _nearest(system: LinearSystem, pole: complex) -> Mode:
    return min(system.modes, key=lambda mode: abs(mode.pole - pole))


def _matched(system: LinearSystem, poles: list[complex]) -> tuple[Mode, ...]:
    """換成原本系統的模態，並計算個數。"""
    left = {mode: mode.count for mode in system.modes}
    for pole in poles:
        mode = min((m for m in left if left[m]), key=lambda m: abs(m.pole - pole))
        left[mode] -= 1
    return tuple(
        replace(mode, count=mode.count - rest) for mode, rest in left.items() if rest < mode.count
    )


def _without(whole: tuple[Mode, ...], part: tuple[Mode, ...]) -> tuple[Mode, ...]:
    counts = {mode.pole: mode.count for mode in part}
    rest = [replace(m, count=m.count - counts.get(m.pole, 0)) for m in whole]
    return tuple(mode for mode in rest if mode.count)


def _difference(found: np.ndarray, wanted: np.ndarray) -> float:
    """每個輸出與輸入分別比較，傳回最大的相對差距。"""
    if not np.isfinite(found).all():
        return math.inf
    size = np.abs(wanted)
    floor = _FLOOR * size.max(axis=0, initial=0.0)
    gap = np.maximum(np.abs(found - wanted) - floor, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.where(gap > 0, gap / size, 0.0).max(initial=0.0))


def _listed(modes: Any) -> str:
    names = []
    for mode in modes:
        if mode.pole.imag >= 0:
            times = f"（{mode.count} 個）" if mode.count > 1 else ""
            names.append(_written(mode.pole, pair=True) + times)
    names = list(dict.fromkeys(names))
    more = f"…共 {len(names)} 組" if len(names) > _MAX_LISTED else ""
    return "、".join(names[:_MAX_LISTED]) + more
