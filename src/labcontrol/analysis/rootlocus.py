"""根軌跡：開迴路的增益由 0 變大時，閉迴路極點的移動、分離點、和穩定界線的交點。

閉迴路是把 ``增益 × 開迴路`` 以負回授直接接回，極點滿足 ``1 + 增益 × L(s) = 0``。
分離點與交點不由曲線上的點內插：分離點由 L 的微分是 0 的位置求得，
交點由 L 的相位是 180 度的頻率求得。
只處理單輸入單輸出，其他的先以 ``channel`` 選擇一組。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize

from labcontrol.analysis.frequency import (
    _build,
    _Curve,
    _curve,
    _gain_crossings,
    _zeros_on_the_boundary,
)
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _frozen,
    _written,
)

_SAME = 1e-10  # 微分的各項互相抵銷到這個比例時視為 0
_REAL = 1e-7  # 分離點的增益，虛部和大小的比例小於這個值時視為實數
_CLUSTER = 1e-3  # 相距小於這個比例時，檢查是否為同一個重複的分離點
_TURN = 0.1  # 相鄰兩點的移動量，和附近零點、極點的距離相比的上限
_FAR = 20.0  # 和中心的距離超過全部零點、極點範圍的幾倍時，不再加密
_MAX_GRID = 5_000
_MAX_GAINS = 10_000
_BLOCK = 1_000_000


@dataclass(frozen=True)
class BreakPoint:
    """``count`` 個閉迴路極點在 ``point`` 相遇後分開；複數的一對只列出虛部為正的一個。"""

    point: complex
    gain: float
    count: int


@dataclass(frozen=True)
class AxisCrossing:
    """閉迴路極點到達虛軸（離散是單位圓）的增益。

    ``point`` 是 s 或 z，複數的一對只列出虛部為正的一個；連續系統也可能由無限遠處換到另一側。
    ``frequency`` 是該處持續振盪的頻率（rad/s）。
    """

    point: complex
    gain: float
    frequency: float


@dataclass(frozen=True, eq=False)
class RootLocus:
    """``poles`` 每個增益一列、每條軌跡一行；無限遠的極點是 inf。

    ``fixed`` 是和零點相消、不隨增益移動的極點，不包含在 ``poles`` 中。
    ``stable_gains`` 是使閉迴路穩定的增益範圍，兩端本身在穩定的界線上；
    由 0 開始的範圍，只有開迴路穩定時才包含 0。
    ``asymptotes`` 是增益很大時軌跡的方向（度），由實軸上的 ``center`` 向外；
    沒有時 ``center`` 是 None。
    """

    gain: np.ndarray
    poles: np.ndarray
    fixed: tuple[complex, ...]
    breakpoints: tuple[BreakPoint, ...]
    crossings: tuple[AxisCrossing, ...]
    stable_gains: tuple[tuple[float, float], ...]
    center: float | None
    asymptotes: tuple[float, ...]
    notes: tuple[str, ...]
    _locus: _Locus = field(repr=False)
    _whole: tuple[np.ndarray, np.ndarray] = field(repr=False)  # 加密後的增益與極點

    def poles_at(self, gain: float) -> np.ndarray:
        """這個增益的全部閉迴路極點，包含不移動的。"""
        value = float(_gains(gain)[0])
        moving = self._locus.poles(np.array([value]))[0]
        return _frozen(np.concatenate([moving, np.array(self.fixed, complex)]))

    def nearest(self, point: complex) -> tuple[float, complex]:
        """最接近 ``point`` 的軌跡上的位置，傳回增益與該處的極點。

        只在 ``gain`` 的範圍內尋找；``point`` 剛好在軌跡上時沒有這個限制。
        """
        number = isinstance(point, (int, float, complex, np.number))
        if not number or isinstance(point, bool) or not np.isfinite(point):
            raise LinearSystemError(f"位置 {point!r} 不是有限的數字", fix="填入實數或複數")
        at = complex(point)
        exact = self._locus.gain_at(at)
        if exact is not None:
            return exact, at
        gains, rows = self._whole
        distance = np.where(np.isfinite(rows), np.abs(rows - at), math.inf).min(axis=1)
        best = int(distance.argmin())

        def away(gain: float) -> float:
            return float(np.abs(self._locus.poles(np.array([gain]))[0] - at).min())

        low, high = gains[max(best - 1, 0)], gains[min(best + 1, len(gains) - 1)]
        chosen = float(gains[best])
        if high > low:
            found = scipy.optimize.minimize_scalar(
                away, bounds=(low, high), method="bounded", options={"xatol": 1e-12 * high}
            )
            if found.fun < distance[best]:
                chosen = float(found.x)
        poles = self._locus.poles(np.array([chosen]))[0]
        return chosen, complex(poles[np.abs(poles - at).argmin()])


def root_locus(open_loop: LinearSystem, gain: Any = None) -> RootLocus:
    """開迴路乘上各增益並以負回授直接接回時的極點。

    不填增益時，自動由 0 選到軌跡接近零點或漸近線為止，並在轉彎與分離點附近加密。
    增益只能是 0 以上；需要負的增益時，把開迴路乘上 -1。
    """
    curve = _merged(open_loop)
    if not curve.order:
        raise LinearSystemError(
            "開迴路沒有會移動的極點", fix="開迴路只有倍率，或極點全部和零點相消；檢查系統的連接"
        )
    if curve.gain == 0:
        raise LinearSystemError("開迴路的輸出和輸入無關，極點不會移動", fix="檢查輸入與輸出的選擇")
    wanted = None if gain is None else _gains(gain)
    # 先調整成接近 1 的倍率，判斷時才不受增益的單位影響。
    size = float(np.exp(np.median(np.concatenate([curve.log(w) for w in curve.segments]))))
    level = replace(curve, gain=curve.gain / size)
    symmetric = level.flat_phase
    crossings = _crossings(level, size, symmetric)
    locus = _Locus(open_loop, curve, _breakpoints(curve), crossings, 1 / size)
    ranges = () if symmetric else _stable(locus)
    whole = locus.tracked(wanted)
    if wanted is None:
        gains, rows = whole
    else:
        gains, rows = wanted, whole[1][np.searchsorted(whole[0], wanted)]
    center, angles = _asymptotes(curve)
    return RootLocus(
        _frozen(gains),
        _frozen(rows),
        open_loop.cancelled,
        locus.breakpoints,
        crossings,
        ranges,
        center,
        angles,
        _notes(locus, ranges, symmetric),
        locus,
        whole,
    )


# --- 特殊的點 ---


def _merged(system: LinearSystem) -> _Curve:
    """重複的極點與零點換成平均值，才能準確計算微分；相消的移除。"""
    _curve(system)  # 檢查輸入
    poles: list[complex] = []
    zeros: list[complex] = []
    for center, members in system._pole_roots.groups:
        poles += [system._mode(center, members).pole] * len(members)
    origin = system._origin
    for center, members in system._zero_roots.groups:
        at_origin = abs(center - origin) <= system._zero_roots.room(center)
        zeros += [complex(origin) if at_origin else center] * len(members)
    for pole in system.cancelled:
        for roots in (poles, zeros):
            roots.pop(int(np.abs(np.array(roots) - pole).argmin()))
    where = _zeros_on_the_boundary(system, np.array(zeros, complex))
    return _build(system, where, np.array(poles, complex))


def _breakpoints(curve: _Curve) -> tuple[BreakPoint, ...]:
    """L 的微分是 0，而且增益是正數的位置。

    L'/L = Σ 1/(s - 零點) - Σ 1/(s - 極點)，重複的合併成一項，因此不含增益是 0 時就重複的極點。
    """
    roots, weights = _terms(curve)
    n = len(roots)
    if n < 2:
        return ()
    # 部分分式的和是 0 的位置，是這個箭頭形矩陣的廣義特徵值。
    center = roots.mean()
    size = float(np.abs(roots - center).max())
    pencil = np.zeros((n + 1, n + 1), complex)
    pencil[:n, :n] = np.diag((roots - center) / size)
    pencil[:n, n], pencil[n, :n] = 1, weights
    found = scipy.linalg.eigvals(pencil, np.diag([1.0] * n + [0.0]))
    found = found[np.isfinite(found)]
    found = found[np.abs(found) < 1e8] * size + center
    result = []
    for at, times in _polished(found, roots, weights):
        spread = np.abs(at - roots).min()
        if abs(at.imag) <= 1e-9 * spread:
            at = complex(at.real)
        if at.imag < 0:
            continue
        gain = _gain_at(curve, at)
        if gain is not None:
            result.append(BreakPoint(at, gain, times + 1))
    return tuple(sorted(result, key=lambda b: (b.gain, b.point.real)))


def _terms(curve: _Curve) -> tuple[np.ndarray, np.ndarray]:
    zeros, more = np.unique(curve.zeros, return_counts=True)
    poles, less = np.unique(curve.poles, return_counts=True)
    return np.concatenate([zeros, poles]), np.concatenate([more, -less]).astype(float)


def _polished(
    found: np.ndarray, roots: np.ndarray, weights: np.ndarray
) -> list[tuple[complex, int]]:
    """以牛頓法修正，並把因捨入誤差而分開的重根合併，列出位置與重複的次數。"""

    def terms(at: complex, order: int) -> np.ndarray:
        return weights / (at - roots) ** (order + 1)

    def newton(at: complex, order: int) -> complex:
        for _ in range(50):
            slope = (order + 1) * terms(at, order + 1).sum()
            if not slope or not np.isfinite(slope):
                break
            step = terms(at, order).sum() / slope
            if abs(step) > 0.1 * np.abs(at - roots).min():  # 離開原本的位置，保留原值
                break
            at += step
            if abs(step) <= 1e-15 * abs(at):
                break
        return at

    def vanishes(at: complex, order: int) -> bool:
        each = terms(at, order)
        return bool(abs(each.sum()) <= _SAME * np.abs(each).sum())

    result = []
    rest = [complex(v) for v in found if np.abs(v - roots).min() > 0]
    while rest:
        first = rest[0]
        room = _CLUSTER * np.abs(first - roots).min()
        near = [v for v in rest if abs(v - first) <= room]
        for times in range(len(near), 0, -1):
            members = sorted(near, key=lambda v: abs(v - first))[:times]
            at = newton(complex(np.mean(members)), times - 1)
            if times == 1 or all(vanishes(at, k) for k in range(times)):
                break
        for member in members:
            rest.remove(member)
        result.append((at, times))
    return result


def _gain_at(curve: _Curve, at: complex) -> float | None:
    """``at`` 是閉迴路極點時的增益；不在軌跡上時是 None。"""
    s = np.array([at], complex)
    if curve.period is None:
        value = curve.value(s)[0]
    else:
        value = curve.gain
        with np.errstate(all="ignore"):
            for i in range(max(len(curve.zeros), len(curve.poles))):
                if i < len(curve.zeros):
                    value = value * (at - curve.zeros[i])
                if i < len(curve.poles):
                    value = value / (at - curve.poles[i]) if at != curve.poles[i] else math.inf
    if not np.isfinite(value) or value == 0:
        return None
    gain = -1 / complex(value)
    if gain.real <= 0 or abs(gain.imag) > _REAL * abs(gain):
        return None
    return float(gain.real)


def _crossings(curve: _Curve, size: float, symmetric: bool) -> tuple[AxisCrossing, ...]:
    """``curve`` 的倍率已除以 ``size``。"""
    result = []
    for crossing in _gain_crossings(curve):
        w = crossing.frequency
        if symmetric and 0 < w < curve.top:  # 整段軌跡都在界線上，不是交點
            continue
        if w == math.inf:
            point = complex(math.inf)
        elif curve.period is None:
            point = complex(0, w)
        elif w == curve.top:
            point = complex(-1)
        else:
            point = complex(np.exp(1j * w * curve.period))
        result.append(AxisCrossing(point, crossing.factor / size, w))
    return tuple(sorted(result, key=lambda c: (c.gain, c.frequency)))


def _stable(locus: _Locus) -> tuple[tuple[float, float], ...]:
    """交點之間的極點不會越過界線，因此每一段只需要檢查一個增益。"""
    system = locus.system
    if _hidden_unstable(system):
        return ()
    edges = [0.0, *dict.fromkeys(c.gain for c in locus.crossings), math.inf]
    result = []
    for low, high in zip(edges, edges[1:], strict=False):
        if high == math.inf:
            tried = (low or locus.unit) * np.geomspace(1.1, 1e3, 9)
        elif low == 0:
            tried = high * np.geomspace(1e-3, 0.9, 9)
        else:
            tried = low * (high / low) ** np.linspace(0.1, 0.9, 9)
        # 取離界線最遠的一個，不受捨入誤差影響
        rows = locus.poles(tried)
        if system.continuous:
            beyond = (rows.real / np.abs(rows).max(axis=1, keepdims=True)).max(axis=1)
        else:
            beyond = np.abs(rows).max(axis=1) - 1
        if beyond[np.abs(beyond).argmax()] < 0:
            result.append((low, high))
    return tuple(result)


def _hidden_unstable(system: LinearSystem) -> bool:
    hidden = [m for m in system.modes if m.pole in system.cancelled]
    return any(m.stability is not Stability.STABLE for m in hidden)


def _asymptotes(curve: _Curve) -> tuple[float | None, tuple[float, ...]]:
    count = curve.excess
    if not count:
        return None, ()
    center = float((curve.poles.sum() - curve.zeros.sum()).real) / count
    first = 180.0 if curve.gain > 0 else 0.0
    angles = [(first + 360 * k) / count for k in range(count)]
    return center, tuple(sorted(a - 360 if a > 180 else a for a in angles))


def _notes(
    locus: _Locus, ranges: tuple[tuple[float, float], ...], symmetric: bool
) -> tuple[str, ...]:
    system, notes = locus.system, []
    if system.cancelled:
        listed = "、".join(_written(p, pair=True) for p in system.cancelled if p.imag >= 0)
        notes.append(f"極點 {listed} 和零點相消，不隨增益移動")
    if symmetric:
        where = "虛軸" if system.continuous else "單位圓"
        notes.append(f"軌跡對稱於{where}，只調整增益不能使閉迴路穩定；須加入零點，例如微分作用")
    elif _hidden_unstable(system):
        notes.append("相消的極點中有不會自行衰減的，任何增益都不能使閉迴路穩定，須改變系統的結構")
    elif not ranges:
        notes.append("沒有能使閉迴路穩定的增益，須加入補償器或改變結構")
    elif ranges[0][0] > 0:
        notes.append(f"增益低於 {ranges[0][0]:.4g} 時不穩定；致動器飽和相當於降低增益，須特別注意")
    if locus.singular is not None:
        notes.append(
            f"增益是 {locus.singular:.4g} 時，直接饋通形成沒有解的代數迴路，極點經過無限遠；"
            "這個增益附近的結果對誤差非常敏感"
        )
    return tuple(notes)


# --- 軌跡 ---


@dataclass(frozen=True, eq=False)
class _Locus:
    system: LinearSystem
    curve: _Curve
    breakpoints: tuple[BreakPoint, ...]
    crossings: tuple[AxisCrossing, ...]
    unit: float  # 增益的大約大小

    @property
    def singular(self) -> float | None:
        """使直接饋通的代數迴路沒有解的增益。"""
        if self.curve.excess or self.curve.gain >= 0:
            return None
        return -1 / self.curve.gain

    def gain_at(self, point: complex) -> float | None:
        return _gain_at(self.curve, point)

    def poles(self, gains: np.ndarray) -> np.ndarray:
        """每個增益一列，不含不移動的極點，順序沒有意義。"""
        block = max(1, _BLOCK // self.system.order**2)  # 分批計算，避免使用太多記憶體
        return np.concatenate(
            [self._solved(gains[i : i + block]) for i in range(0, len(gains), block)]
        )

    def _solved(self, gains: np.ndarray) -> np.ndarray:
        a, b, c = self.system.a, self.system.b, self.system.c
        direct = self.curve.gain if self.curve.excess == 0 else 0.0
        below = 1 + gains * direct
        singular = np.abs(below) <= 1e-12
        with np.errstate(all="ignore"):
            factor = np.where(singular, 0.0, gains / below)
        whole = a - factor[:, None, None] * (b @ c)
        if not np.isfinite(whole).all():
            raise LinearSystemError("增益太大，無法計算極點", fix="使用較小的增益")
        rows = np.linalg.eigvals(whole).astype(complex)
        for i in np.flatnonzero(singular):
            # 沒有解的代數迴路：其餘的極點是這個系統的零點
            finite = LinearSystem(a, b, gains[i] * c, np.zeros((1, 1))).zeros
            rows[i] = np.append(finite, np.full(len(a) - len(finite), complex(math.inf)))
        for pole in self.system.cancelled:
            keep = np.ones(rows.shape, bool)
            keep[np.arange(len(rows)), np.abs(rows - pole).argmin(axis=1)] = False
            rows = rows[keep].reshape(len(rows), -1)
        rows = self._corrected(rows, gains)
        for i, gain in enumerate(gains):
            self._settle(rows[i], float(gain))
        return rows

    def _corrected(self, rows: np.ndarray, gains: np.ndarray) -> np.ndarray:
        """以開迴路的零點與極點修正特徵值的捨入誤差。

        增益很大或 B、C 很大時，特徵值的誤差和整個矩陣的大小成正比，較小的極點會失去有效位數。
        使用 Aberth 法，各極點同時修正而不會收斂到同一個；沒有變得更準確的保留原值。
        """
        zeros, poles, gain = self.curve.zeros, self.curve.poles, self.curve.gain

        def measured(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            above, below = s[..., None] - zeros, s[..., None] - poles
            loop = np.full(s.shape, gain, complex) * gains[:, None]
            for i in range(len(poles)):
                if i < len(zeros):
                    loop = loop * above[..., i]
                loop = loop / below[..., i]
            slope = (1 / below).sum(axis=-1) + loop * (1 / above).sum(axis=-1)
            return np.abs(1 + loop), (1 + loop) / slope

        with np.errstate(all="ignore"):
            start = error, step = measured(rows)
            now = rows
            for _ in range(6):
                apart = now[:, :, None] - now[:, None, :]
                apart[:, range(len(poles)), range(len(poles))] = math.inf
                step = step / (1 - step * (1 / apart).sum(axis=-1))
                step = np.where(now.imag == 0, step.real, step)
                now = np.where(np.isfinite(step), now - step, now)
                error, step = measured(now)
            return np.where(error < start[0], now, rows)

    def _settle(self, row: np.ndarray, gain: float) -> None:
        """重複或在界線上的極點換成準確的值，不受捨入誤差影響。"""
        if gain == 0:
            row[:] = self.curve.poles
            return
        known = [(b.point, b.count) for b in self.breakpoints if b.gain == gain]
        known += [(c.point, 1) for c in self.crossings if c.gain == gain]
        for point, count in known:
            if not np.isfinite(point) or np.count_nonzero(row == point) >= count:
                continue
            for at in {point, point.conjugate()}:
                row[np.argsort(np.abs(row - at))[:count]] = at

    def tracked(self, wanted: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """加密後的增益與極點，每條軌跡在同一行。"""
        features = np.unique(np.concatenate([_terms(self.curve)[0], *self._special()]))
        center = complex(features.mean().real)
        size = float(np.abs(features - center).max()) or abs(center) or 1.0
        if self.curve.period is not None:
            size = max(size, 1.0)
        gains = self._range(features, center, size) if wanted is None else np.unique(wanted)
        last = gains[-1]
        extra = [b.gain for b in self.breakpoints] + [c.gain for c in self.crossings]
        if self.singular is not None:
            extra.append(self.singular)
        if wanted is not None and last > 0:
            low = min([self.unit, *gains[gains > 0], *extra]) * 1e-3
            extra += np.geomspace(min(low, last * 1e-3), last, 60).tolist()
        gains = np.unique(np.concatenate([[0.0], gains, [g for g in extra if g <= last]]))
        gains, rows = self._refined(gains, features, center, size)
        return gains, _joined(rows, center, size)

    def _special(self) -> list[np.ndarray]:
        points = [b.point for b in self.breakpoints]
        points += [c.point for c in self.crossings if np.isfinite(c.point)]
        found = np.array(points, complex)
        return [found, found.conj()]

    def _range(self, features: np.ndarray, center: complex, size: float) -> np.ndarray:
        """由極點剛開始移動，到接近零點或漸近線的增益。"""
        zeros = self.curve.zeros
        room = self._gaps(zeros, features, size)

        def arrived(gain: float) -> bool:
            row = self.poles(np.array([gain]))[0]
            done = np.abs(row - center) > 5 * size
            if len(zeros):
                done |= (np.abs(row[:, None] - zeros) <= 0.02 * room).any(axis=1)
            return bool(done.all())

        def started(gain: float) -> bool:
            row = self.poles(np.array([gain]))[0]
            away = np.abs(row[:, None] - self.curve.poles).min(axis=1)
            return bool((away > 0.02 * size).any())

        low = high = self.unit
        for _ in range(40):
            if not started(low):
                break
            low /= 10
        most = max([c.gain for c in self.crossings] + [b.gain for b in self.breakpoints] + [0.0])
        high = max(high, 2 * most, 2 * (self.singular or 0.0))
        for _ in range(100):
            if arrived(high):
                break
            high *= 2
        return np.geomspace(min(low, high / 10), high, 100)

    def _refined(
        self, gains: np.ndarray, features: np.ndarray, center: complex, size: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """在相鄰兩點之間加入增益，直到移動量和附近的零點、極點相比夠小。"""
        rows = self.poles(gains)
        gaps = self._gaps(features, features, size)
        open_ = np.ones(len(gains) - 1, bool)
        while open_.any() and len(gains) < _MAX_GRID:
            for i in np.flatnonzero(open_):
                low, high = gains[i], gains[i + 1]
                narrow = high - low <= 1e-8 * high
                if narrow or self._close(rows[i], rows[i + 1], features, gaps, center, size):
                    open_[i] = False
            where = np.flatnonzero(open_)
            if not len(where):
                break
            low, high = gains[where], gains[where + 1]
            middle = np.where(low * 10 < high, np.sqrt(low * high), (low + high) / 2)
            middle = np.where(low == 0, high / 4, middle)
            gains = np.insert(gains, where + 1, middle)
            rows = np.insert(rows, where + 1, self.poles(middle), axis=0)
            open_ = np.insert(open_, where + 1, True)
        return gains, rows

    def _gaps(self, points: np.ndarray, features: np.ndarray, size: float) -> np.ndarray:
        """和最近的其他零點、極點或分離點的距離；幾乎重複時不再細分。"""
        distance = np.abs(points[:, None] - features)
        distance[distance <= 1e-9 * size] = math.inf
        nearest = distance.min(axis=1, initial=math.inf)
        nearest = np.where(np.isfinite(nearest), nearest, size)
        return np.maximum(nearest, 1e-3 * np.abs(points - self.system._origin))

    @staticmethod
    def _close(
        before: np.ndarray,
        after: np.ndarray,
        features: np.ndarray,
        gaps: np.ndarray,
        center: complex,
        size: float,
    ) -> bool:
        after = after[_paired(before, after, center, size)]
        outside = (np.abs(before - center) > _FAR * size) & (np.abs(after - center) > _FAR * size)
        before, after = before[~outside], after[~outside]
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            return False
        moved = np.abs(after - before)
        distance = np.abs(after[:, None] - features)
        nearest = distance.argmin(axis=1)
        local = np.maximum(distance[np.arange(len(after)), nearest], gaps[nearest])
        if (moved > _TURN * local).any():
            return False
        if len(after) < 2:
            return True
        apart = np.abs(after[:, None] - after)
        np.fill_diagonal(apart, math.inf)
        return not ((moved > 0.5 * apart.min(axis=1)) & (moved > 0.01 * local)).any()


def _paired(before: np.ndarray, after: np.ndarray, center: complex, size: float) -> np.ndarray:
    """``after`` 的哪一個接在 ``before`` 的各極點之後。以球面上的距離比較，可以經過無限遠。"""

    def onto(row: np.ndarray) -> np.ndarray:
        x = (np.where(np.isfinite(row), row, center) - center) / size
        square = np.abs(x) ** 2
        sphere = np.stack([2 * x.real, 2 * x.imag, square - 1]) / (square + 1)
        return np.where(np.isfinite(row), sphere, np.array([[0.0], [0.0], [1.0]]))

    cost = ((onto(before)[:, :, None] - onto(after)[:, None, :]) ** 2).sum(axis=0)
    return scipy.optimize.linear_sum_assignment(cost)[1]


def _joined(rows: np.ndarray, center: complex, size: float) -> np.ndarray:
    result = rows.copy()
    for i in range(1, len(result)):
        result[i] = result[i][_paired(result[i - 1], result[i], center, size)]
    return result


def _gains(given: Any) -> np.ndarray:
    try:
        gains = np.asarray(given)
    except (TypeError, ValueError):
        gains = np.array(None)
    if gains.dtype.kind not in "iuf" or gains.ndim > 1 or not gains.size:
        raise LinearSystemError("增益不是實數，或不是一維的", fix="填入一個或一串數字")
    gains = np.atleast_1d(gains).astype(float)
    if not np.isfinite(gains).all():
        raise LinearSystemError("增益含有 NaN 或無限大", fix="填入有限的數字")
    if len(gains) > _MAX_GAINS:
        raise LinearSystemError(
            f"有 {len(gains)} 個增益，超過上限 {_MAX_GAINS} 個", fix="減少增益的個數"
        )
    if (gains < 0).any():
        raise LinearSystemError(
            f"增益 {gains.min():g} 是負值", fix="使用 0 以上的增益；需要負的增益時，把開迴路乘上 -1"
        )
    return gains
