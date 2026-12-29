"""頻域分析：頻率響應（波德圖）、奈奎斯特圖、增益裕度與相位裕度，以及頻寬。

頻率的單位是 rad/s，相位是度。裕度與奈奎斯特圖使用開迴路的系統，假設以負回授直接接回；
頻寬使用由命令到輸出的閉迴路系統。只處理單輸入單輸出，其他的先以 ``channel`` 選擇一組。

交越頻率不由圖上的點內插：先由零點與極點求出倍率與相位的全部轉向處，兩個轉向之間只會變大或變小，
因此可以逐段求解，不會漏掉很窄的共振。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
import scipy.optimize

from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _checkpoints,
    _frozen,
    _require_same,
    _written,
)

HALF_POWER = 1 / math.sqrt(2)

_TOUCH = 1e-10  # 倍率的對數或相位（弧度）和界線相差小於這個值時，視為剛好在界線上
_ONE = 1e-9  # 倍率的界線和 1 的差距小於這個值時，視為剛好是 1
_CLOSEST = 1e-12  # 計算到離虛軸上的極點多近，相對於它的頻率
_STEP = math.radians(15)  # 奈奎斯特圖相鄰兩點的方向最多相差多少
_FLOOR = 1e-12  # 倍率低於這個值時，相位受捨入誤差影響，不當成交越
_MAX_POINTS = 200_000
_MAX_FREQUENCIES = 1_000_000


@dataclass(frozen=True, eq=False)
class FrequencyResponse:
    """``values`` 是各頻率的複數倍率。

    ``phase``（度）隨頻率連續變化，不折回 ±180 度；每經過一個虛軸上的極點減少 180 度。
    倍率是 0 時相位沒有定義，是 NaN。
    """

    frequency: np.ndarray
    values: np.ndarray
    phase: np.ndarray

    @property
    def hertz(self) -> np.ndarray:
        return self.frequency / (2 * math.pi)

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.values)

    @property
    def decibels(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return 20 * np.log10(self.magnitude)


@dataclass(frozen=True)
class GainCrossing:
    """相位是 ±180 度的頻率。開迴路的倍率乘上 ``factor`` 時，閉迴路剛好在穩定的界線上。

    ``frequency`` 可以是 0，連續系統也可以是無限大。
    """

    frequency: float
    factor: float

    @property
    def decibels(self) -> float:
        return 20 * math.log10(self.factor)


@dataclass(frozen=True)
class PhaseCrossing:
    """倍率是 1 的頻率。``phase`` 是該處的相位（度）。

    ``margin`` 是相位加上 180 度，換算到 -180 到 180 之間；正值表示再落後這麼多時到達界線，
    負值表示再超前這麼多時到達界線。``delay`` 是到達界線所需的額外延遲（秒）。
    """

    frequency: float
    phase: float
    margin: float
    delay: float


@dataclass(frozen=True)
class Margins:
    """``closed_loop`` 是目前的閉迴路是否穩定，由閉迴路的極點判斷；不是穩定時，裕度不表示安全的程度。

    閉迴路穩定時，開迴路的倍率乘上 ``lowest_gain`` 到 ``gain_margin`` 之間的任何數字都仍然穩定；
    沒有界線時分別是 0 與無限大。``distance`` 是奈奎斯特圖和 -1 的最短距離，在 ``distance_frequency``；
    它同時考慮倍率與相位，倒數是靈敏度的最大值。
    """

    closed_loop: Stability
    gains: tuple[GainCrossing, ...]
    phases: tuple[PhaseCrossing, ...]
    distance: float
    distance_frequency: float
    delay_margin: float
    notes: tuple[str, ...]

    @property
    def gain_margin(self) -> float:
        """倍率最多可以增加為幾倍。"""
        return min((g.factor for g in self.gains if g.factor >= 1 - _ONE), default=math.inf)

    @property
    def lowest_gain(self) -> float:
        """倍率最少可以減少為幾倍。"""
        return max((g.factor for g in self.gains if g.factor <= 1 + _ONE), default=0.0)

    @property
    def gain_margin_decibels(self) -> float:
        return 20 * math.log10(self.gain_margin)

    @property
    def phase_margin(self) -> float:
        """最接近界線的相位裕度（度）；倍率沒有經過 1 時是無限大。"""
        return min((p.margin for p in self.phases), key=abs, default=math.inf)

    @property
    def sensitivity_peak(self) -> float:
        """閉迴路使擾動或誤差最多放大幾倍。"""
        return 1 / self.distance if self.distance else math.inf


@dataclass(frozen=True, eq=False)
class Nyquist:
    """封閉的奈奎斯特曲線，依頻率由負到正排列。

    ``points`` 是代入的 s 或 z，``values`` 是開迴路的值。``detour`` 標示由右側（離散是單位圓外側）
    繞過虛軸上極點的部分，它的大小只由繞行的半徑決定。連續系統的最後一點是頻率無限大。

    ``encirclements`` 是逆時針圍繞 -1 的圈數，曲線經過 -1 時是 None。
    閉迴路不穩定的極點個數 = ``open_unstable`` - ``encirclements``，不含和零點相消的部分。
    """

    points: np.ndarray
    values: np.ndarray
    detour: np.ndarray
    encirclements: int | None
    open_unstable: int
    closed_loop: Stability
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Bandwidth:
    """``frequency`` 是倍率第一次降到穩態的 ``ratio`` 倍的頻率（rad/s），沒有降到時是無限大。

    ``peak`` 是最大的倍率和穩態的比值，在 ``peak_frequency``；1 表示沒有共振。
    """

    frequency: float
    ratio: float
    peak: float
    peak_frequency: float
    notes: tuple[str, ...]

    @property
    def hertz(self) -> float:
        return self.frequency / (2 * math.pi)


# --- 分析 ---


def frequency_response(system: LinearSystem, frequency: Any = None) -> FrequencyResponse:
    """各頻率（rad/s）的倍率與相位。不填頻率時，自動選擇包含全部變化的範圍，並在共振附近加密。

    系統不穩定時仍可計算，但實際的輸出不會停在這個振幅。
    """
    curve = _curve(system)
    if frequency is None:
        w = curve.plotted()
    else:
        w = _frequencies(frequency, curve.top)
    period = system.sample_time
    at = 1j * w if period is None else np.exp(1j * w * period)
    if curve.gain == 0:
        zero = np.zeros(len(w), complex)
        return FrequencyResponse(_frozen(w), _frozen(zero), _frozen(np.full(len(w), math.nan)))
    on_pole = np.isin(w, [abs(p.imag) for p in curve.poles_s if p.real == 0])
    if on_pole.any():
        raise LinearSystemError(
            f"頻率 {w[on_pole][0]:.6g} rad/s 剛好是極點，倍率是無限大", fix="改用其他的頻率"
        )
    values = system.evaluate(at)[:, 0, 0] if not system.cancelled else curve.value(1j * w)
    values = np.where(np.isin(w, [abs(z.imag) for z in curve.zeros_s if z.real == 0]), 0, values)
    phase = np.where(values == 0, math.nan, np.degrees(curve.phase(w)))
    return FrequencyResponse(_frozen(w), _frozen(values), _frozen(phase))


def margins(open_loop: LinearSystem) -> Margins:
    """開迴路以負回授直接接回時的增益裕度、相位裕度與延遲裕度，列出全部的交越頻率。"""
    curve = _curve(open_loop)
    closed = feedback(open_loop)
    difference = _difference(open_loop, curve, closed)
    gains = _gain_crossings(curve)
    phases = _phase_crossings(curve)
    where, distance = difference.lowest()
    delay = min((p.delay for p in phases), default=math.inf)
    notes = list(_loop_notes(open_loop, closed))
    if open_loop.continuous and abs(curve.gain) >= 1 - _ONE and curve.excess == 0:
        delay = 0.0
        notes.append(
            f"頻率很高時開迴路的倍率仍有 {abs(curve.gain):.4g}，任何微小的延遲都會使閉迴路不穩定；"
            "實際的元件都有延遲，須加入低通濾波"
        )
    result = Margins(
        closed.stability, gains, phases, float(distance), float(where), float(delay), ()
    )
    if closed.stable:
        if len(phases) > 1:
            notes.append(f"倍率有 {len(phases)} 次經過 1，相位裕度取最接近界線的一個")
        if result.lowest_gain > 0:
            notes.append(
                f"倍率降到 {result.lowest_gain:.4g} 倍以下時也會變成不穩定；"
                "致動器飽和相當於降低倍率，須特別注意"
            )
        if result.phase_margin < 0:
            notes.append("相位裕度是負值：閉迴路目前穩定，但相位超前時會先到達界線")
        # 只改變倍率或只改變相位時，由曲線上的交越點到 -1 的距離
        sizes = [abs(1 - 1 / g.factor) for g in gains]
        sizes += [2 * math.sin(math.radians(abs(p.margin)) / 2) for p in phases]
        if result.distance < 0.5 * min(1.0, *sizes, 1.0):
            notes.append(
                f"和 -1 的最短距離只有 {result.distance:.3g}，比增益裕度與相位裕度看起來更接近不穩定；"
                "倍率與相位同時稍微改變時就可能到達界線"
            )
    return replace(result, notes=tuple(notes))


def nyquist(open_loop: LinearSystem) -> Nyquist:
    """封閉的奈奎斯特曲線，以及圍繞 -1 的圈數。"""
    curve = _curve(open_loop)
    closed = feedback(open_loop)
    difference = _difference(open_loop, curve, closed)
    s, detour = _contour(curve, difference)
    s, detour = _refined(curve, s, detour)
    values = curve.value(s)
    # 實數系統的負頻率是正頻率的共軛；兩端是相同的一點時不重複。
    first = 1 if s[0].imag == 0 else 0
    s = np.concatenate([s[first:][::-1].conj(), s])
    values = np.concatenate([values[first:][::-1].conj(), values])
    detour = np.concatenate([detour[first:][::-1], detour])
    if open_loop.continuous:
        s = np.append(s, complex(math.inf))
        values = np.append(values, complex(curve.gain if curve.excess == 0 else 0))
        detour = np.append(detour, False)
    unstable = sum(1 for p in curve.poles_s if p.real > 0)
    notes = list(_loop_notes(open_loop, closed))
    count = None
    if difference.lowest()[1] <= 1e-6 and closed.stability is not Stability.STABLE:
        notes.append("曲線經過 -1，或太接近而無法分辨，圈數沒有定義")
    else:
        around = values + 1
        turns = float(np.angle(np.roll(around, -1) / around).sum() / (2 * math.pi))
        count = round(turns)
        if unstable - count != sum(1 for z in difference.zeros_s if z.real > 0):
            raise LinearSystemError(
                "由曲線得到的圈數和閉迴路的極點不一致，結果受捨入誤差影響",
                fix="檢查係數；必要時拆成多個低階的系統",
            )
    if detour.any():
        side = "虛軸上的極點由右側" if open_loop.continuous else "單位圓上的極點由外側"
        notes.append(f"{side}繞過，因此曲線有很大的圓弧；它的半徑沒有物理意義")
    where = s if open_loop.sample_time is None else np.exp(s * open_loop.sample_time)
    return Nyquist(
        _frozen(where),
        _frozen(values),
        _frozen(detour),
        count,
        unstable,
        closed.stability,
        tuple(notes),
    )


def bandwidth(system: LinearSystem, ratio: float = HALF_POWER) -> Bandwidth:
    """倍率第一次降到穩態的 ``ratio`` 倍的頻率，以及共振的高度。用於由命令到輸出的閉迴路系統。

    預設是 1/√2，也就是功率的一半（約 -3.01 dB）。
    """
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float, np.number)):
        raise LinearSystemError(f"比例 {ratio!r} 不是數字", fix="填入 0 到 1 之間的數字")
    if not 0 < ratio < 1:
        raise LinearSystemError(f"比例 {ratio:g} 不合規定", fix="填入 0 到 1 之間的數字")
    curve = _curve(system)
    if not system.stable:
        raise LinearSystemError(
            f"系統是{system.stability.value}，輸出不會停在固定的振幅，頻寬沒有意義",
            fix="先以回授使系統穩定；開迴路的系統改用 margins",
        )
    steady = abs(float(curve.value(np.zeros(1, complex))[0].real)) if curve.gain else 0.0
    if steady == 0:
        raise LinearSystemError(
            "穩態的倍率是 0，不是低通的系統，沒有這個定義的頻寬",
            fix="以 frequency_response 查看各頻率的倍率",
        )
    level = math.log(steady) + math.log(ratio)
    crossings = curve.crossings(lambda w: curve.log(w) - level, curve.log_turns, abs(level))
    peak_at, peak = curve.highest()
    notes = []
    if len(crossings) > 1:
        notes.append(
            f"倍率有 {len(crossings)} 次經過這個界線，更高的頻率可能再次通過；頻寬是第一次的頻率"
        )
    first = crossings[0] if crossings else math.inf
    return Bandwidth(float(first), float(ratio), float(peak / steady), float(peak_at), tuple(notes))


# --- 共用的部分 ---


def _loop_notes(system: LinearSystem, closed: LinearSystem) -> tuple[str, ...]:
    notes = []
    if closed.stability is not Stability.STABLE:
        bad = [m for m in closed.modes if m.stability is not Stability.STABLE and m.pole.imag >= 0]
        listed = "、".join(_written(m.pole, pair=True) for m in bad[:8])
        notes.append(f"閉迴路是{closed.stability.value}（極點 {listed}），裕度不表示安全的程度")
    hidden = [m for m in system.modes if m.pole in system.cancelled]
    if any(m.stability is not Stability.STABLE for m in hidden):
        notes.append(
            "開迴路有不會自行衰減的極點和零點相消，曲線上看不到，任何倍率都不能使閉迴路穩定"
        )
    return tuple(notes)


def _gain_crossings(curve: _Curve) -> tuple[GainCrossing, ...]:
    """相位是 180 度的奇數倍的頻率。"""
    if curve.gain == 0:
        return ()
    found: list[tuple[float, float]] = []
    if curve.at_zero < 0:
        found.append((0.0, -curve.at_zero))
    if curve.flat_phase:
        # 每個頻率的值都是實數，例如 1/s²：任何倍率都可能在界線上，只列出最接近的。
        for w in curve.segments:
            size = curve.log(w)
            if math.cos(float(curve.phase(w[len(w) // 2 :][:1])[0])) > 0 or not curve.order:
                continue
            crossing = curve.crossings(curve.log, curve.log_turns, only=w)
            near = crossing or [float(w[np.abs(size).argmin()])]
            found += [(at, math.exp(float(curve.log(np.array([at]))[0]))) for at in near]
    else:
        every = np.concatenate([curve.phase(w) for w in curve.segments])
        low = math.ceil((every.min() / math.pi - 1) / 2)
        for k in range(low, math.floor((every.max() / math.pi - 1) / 2) + 1):
            level = (2 * k + 1) * math.pi
            at = curve.crossings(
                lambda w, level=level: curve.phase(w) - level, curve.phase_turns, abs(level)
            )
            found += [(w, math.exp(float(curve.log(np.array([w]))[0]))) for w in at]
    if curve.order:
        last = curve.at_top
        if last < 0:
            found.append((curve.top, -last))
    return tuple(GainCrossing(float(w), float(1 / size)) for w, size in sorted(found) if size > _FLOOR)


def _phase_crossings(curve: _Curve) -> tuple[PhaseCrossing, ...]:
    """倍率是 1 的頻率。"""
    if curve.gain == 0:
        return ()
    if curve.flat_size:  # 每個頻率的倍率都是 1，只列出最接近界線的與延遲最少的
        w = np.concatenate(curve.segments)
        if curve.period is not None:
            w = np.append(w, curve.top)
        crossings = [_phase_crossing(curve, float(at)) for at in w]
        chosen = {min(crossings, key=lambda c: abs(c.margin)), min(crossings, key=lambda c: c.delay)}
        return tuple(sorted(chosen, key=lambda c: c.frequency))
    found = curve.crossings(curve.log, curve.log_turns)
    if curve.period is not None and abs(abs(curve.at_top) - 1) <= _TOUCH:
        found.append(curve.top)
    return tuple(_phase_crossing(curve, w) for w in found)


def _phase_crossing(curve: _Curve, w: float) -> PhaseCrossing:
    phase = math.degrees(float(curve.phase(np.array([w]))[0]))
    lag = (phase + 180) % 360  # 再落後多少時到達 -180 度
    if 360 - lag <= math.degrees(_ONE):  # 捨入誤差使剛好在界線上的值落到另一側
        lag = 0.0
    margin = lag if lag <= 180 else lag - 360
    return PhaseCrossing(w, phase, margin, math.radians(lag) / w)


def _frequencies(given: Any, top: float) -> np.ndarray:
    try:
        w = np.asarray(given)
    except (TypeError, ValueError):
        w = np.array(None)
    if w.dtype.kind not in "iuf" or w.ndim > 1 or not w.size or not np.isfinite(w).all():
        raise LinearSystemError(
            "頻率不是有限的實數，或不是一維的", fix="填入一個或一串數字，單位是 rad/s，不附單位"
        )
    w = np.atleast_1d(w).astype(float)
    if len(w) > _MAX_FREQUENCIES:
        raise LinearSystemError(
            f"有 {len(w)} 個頻率，超過上限 {_MAX_FREQUENCIES} 個", fix="減少頻率的個數"
        )
    if (w < 0).any():
        raise LinearSystemError(f"頻率 {w.min():g} 是負值", fix="使用 0 以上的頻率")
    if (w > top * (1 + 1e-12)).any():
        raise LinearSystemError(
            f"頻率 {w.max():.6g} rad/s 超過取樣頻率的一半 {top:.6g} rad/s",
            fix="使用較低的頻率；更高的頻率取樣後和較低的頻率無法分辨",
        )
    return np.minimum(w, top)


def _contour(curve: _Curve, difference: _Curve) -> tuple[np.ndarray, np.ndarray]:
    """正頻率的路徑（s 平面），以及其中繞過極點的部分。"""
    axis = sorted({abs(p.imag) for p in curve.poles_s if p.real == 0})
    others = np.concatenate([curve.zeros_s, curve.poles_s, difference.zeros_s])
    w = np.unique(np.concatenate([*curve.segments, *difference.segments]))
    if not axis or axis[0] > 0:
        w = np.append(0.0, w)
    if math.isfinite(curve.top):
        w = np.unique(np.append(w, curve.top))
    parts = []
    turn = np.linspace(-math.pi / 2, math.pi / 2, 25)
    for at in axis:
        # 半徑須小於和其他零點、極點及閉迴路極點的距離，圈數才不受影響。
        gap = np.abs(others - 1j * at)
        gap = gap[gap > 0]
        radius = 0.01 * float(min(gap.min(initial=math.inf), at or math.inf))
        if not math.isfinite(radius):
            radius = 0.01
        half = turn
        if at == 0:
            half = turn[turn >= 0]
        elif at == curve.top:
            half = turn[turn <= 0]
        w = w[np.abs(w - at) > radius]
        arc = 1j * at + radius * np.exp(1j * half)
        if at == 0:
            arc[0] = radius
        parts.append((at, arc))
    s, detour = [], []
    start = -1.0
    for at, arc in parts:
        before = w[(w > start) & (w < at)]
        s += [1j * before, arc]
        detour += [np.zeros(len(before), bool), np.ones(len(arc), bool)]
        start = at
    rest = w[w > start]
    s.append(1j * rest)
    detour.append(np.zeros(len(rest), bool))
    return np.concatenate(s), np.concatenate(detour)


def _refined(curve: _Curve, s: np.ndarray, detour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """加入中間的點，直到由原點與 -1 看過去，相鄰兩點的方向都相差不多。"""
    for _ in range(40):
        values = curve.value(s)
        with np.errstate(all="ignore"):
            wide = np.zeros(len(s) - 1, bool)
            for origin in (0, 1):
                seen = values + origin
                step = np.abs(np.angle(seen[1:] / seen[:-1]))
                wide |= np.isfinite(step) & (step > _STEP)
        # 剛好經過原點的零點，方向會跳變，不需要也不能再加密。
        wide &= np.abs(np.diff(s)) > 1e-9 * np.abs(s[1:])
        where = np.flatnonzero(wide)
        if not len(where) or len(s) + len(where) > _MAX_POINTS:
            break
        s = np.insert(s, where + 1, (s[where] + s[where + 1]) / 2)
        detour = np.insert(detour, where + 1, detour[where] & detour[where + 1])
    return s, detour


# --- 以零點與極點表示的曲線 ---


def _curve(system: LinearSystem) -> _Curve:
    if not isinstance(system, LinearSystem):
        raise LinearSystemError(
            f"{system!r} 不是線性系統", fix="以 transfer_function 或 state_space 建立"
        )
    if system.d.shape != (1, 1):
        raise LinearSystemError(
            f"系統有 {system.inputs} 個輸入、{system.outputs} 個輸出",
            fix="先以 channel(輸出, 輸入) 選擇其中一組",
        )
    poles, zeros = _on_the_boundary(system), system._zero_roots.settled(system._origin)
    for pole in system.cancelled:  # 相消的一對不影響曲線
        poles = np.delete(poles, np.abs(poles - pole).argmin())
        zeros = np.delete(zeros, np.abs(zeros - pole).argmin())
    zeros = _zeros_on_the_boundary(system, zeros)
    return _build(system, zeros, poles)


def _build(system: LinearSystem, zeros: np.ndarray, poles: np.ndarray) -> _Curve:
    period = system.sample_time
    unit = _Curve(zeros, poles, 1.0, period)
    # 在離全部的根都很遠的實數上決定倍率。
    far = max(*2 * np.abs(poles), *2 * np.abs(zeros), system._pole_roots.size, 0.0, 0.0) or 1.0
    with np.errstate(all="ignore"):
        rest = 1.0 + 0j
        for i in range(max(len(zeros), len(poles))):
            rest *= (far - zeros[i]) if i < len(zeros) else 1
            rest /= (far - poles[i]) if i < len(poles) else 1
        gain = float((system.evaluate(far)[0, 0] / rest).real)
    if system.numerator is not None and system.denominator is not None:
        gain = float(system.numerator[0] / system.denominator[0])
    curve = replace(unit, gain=gain)
    if gain:
        points = _checkpoints(zeros, poles, period)
        s = points if period is None else np.log(points) / period
        _require_same(
            curve.value(s),
            system.evaluate(points)[:, 0, 0],
            "由零點與極點計算頻率響應時，捨入誤差會改變結果",
            "檢查係數；必要時拆成多個低階的系統",
        )
    return curve


def _difference(system: LinearSystem, curve: _Curve, closed: LinearSystem) -> _Curve:
    """1 + L：零點是閉迴路的極點，極點是開迴路的極點。"""
    zeros = _on_the_boundary(closed)
    for pole in system.cancelled:  # 相消的極點在閉迴路中不變
        zeros = np.delete(zeros, np.abs(zeros - pole).argmin())
    direct = curve.gain if curve.excess == 0 else 0.0
    return _Curve(zeros, curve.poles, 1 + direct, curve.period)


def _on_the_boundary(system: LinearSystem) -> np.ndarray:
    """極點，其中無法和虛軸（單位圓）分辨的換成剛好在上面。"""
    roots: list[complex] = []
    for center, members in system._pole_roots.groups:
        mode = system._mode(center, members)
        if mode.stability is Stability.MARGINAL:
            roots += [mode.pole] * len(members)
        else:
            roots += list(members)
    return np.array(roots, complex)


def _zeros_on_the_boundary(system: LinearSystem, zeros: np.ndarray) -> np.ndarray:
    room = system._zero_roots.rounding
    zeros = zeros.astype(complex)
    if system.continuous:
        near = np.abs(zeros.real) <= room
        zeros[near] = 1j * zeros[near].imag
    else:
        near = (np.abs(np.abs(zeros) - 1) <= room) & (zeros != 0)
        zeros[near] /= np.abs(zeros[near])
    return zeros


@dataclass(frozen=True, eq=False)
class _Curve:
    """``gain × ∏(x - 零點) / ∏(x - 極點)``，x 是 s 或 z。頻率以 s 平面的 ω 表示。"""

    zeros: np.ndarray
    poles: np.ndarray
    gain: float
    period: float | None

    @property
    def order(self) -> int:
        return len(self.poles)

    @property
    def excess(self) -> int:
        """極點比零點多幾個；0 表示頻率很高時倍率不會趨近 0。"""
        return len(self.poles) - len(self.zeros)

    @property
    def top(self) -> float:
        """最高的頻率：連續是無限大，離散是取樣頻率的一半。"""
        return math.inf if self.period is None else math.pi / self.period

    @cached_property
    def zeros_s(self) -> np.ndarray:
        return self._in_s(self.zeros)

    @cached_property
    def poles_s(self) -> np.ndarray:
        return self._in_s(self.poles)

    def _in_s(self, roots: np.ndarray) -> np.ndarray:
        """換算到 s 平面；z = 0 對應實部是負無限大。"""
        if self.period is None:
            return roots.astype(complex)
        result = np.full(len(roots), complex(-math.inf))
        some = roots != 0
        size, angle = np.abs(roots[some]), np.angle(roots[some])
        # 剛好在單位圓上的，實部須剛好是 0，不受平方根的捨入誤差影響。
        rate = np.where(np.abs(size - 1) <= 4e-16, 0.0, np.log(size))
        result[some] = (rate + 1j * angle) / self.period
        return result

    def _factors(self, roots: np.ndarray, roots_s: np.ndarray, s: np.ndarray) -> np.ndarray:
        """x - 根。離散時以 expm1 計算，取樣很快而 z 都接近 1 時才不會失去有效位數。"""
        if self.period is None:
            return s[:, None] - roots
        result = np.empty((len(s), len(roots)), complex)
        for i, (root, at) in enumerate(zip(roots, roots_s, strict=True)):
            if root == 0:
                result[:, i] = np.exp(s * self.period)
            else:
                result[:, i] = root * np.expm1((s - at) * self.period)
        return result

    def value(self, s: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            top = self._factors(self.zeros, self.zeros_s, s)
            bottom = self._factors(self.poles, self.poles_s, s)
            result = np.full(len(s), self.gain, complex)
            for i in range(max(top.shape[1], bottom.shape[1])):
                if i < top.shape[1]:
                    result = result * top[:, i]
                if i < bottom.shape[1]:
                    result = result / bottom[:, i]
        return result

    def log(self, w: np.ndarray) -> np.ndarray:
        """倍率的自然對數。"""
        with np.errstate(all="ignore"):
            s = 1j * w
            return (
                math.log(abs(self.gain))
                + np.log(np.abs(self._factors(self.zeros, self.zeros_s, s))).sum(axis=1)
                - np.log(np.abs(self._factors(self.poles, self.poles_s, s))).sum(axis=1)
            )

    def phase(self, w: np.ndarray) -> np.ndarray:
        """連續的相位（弧度）。頻率趨近 0 時，每個積分是 -90 度；倍率是負值時再減 180 度。"""
        negative = self.gain < 0
        for roots, roots_s in ((self.zeros, self.zeros_s), (self.poles, self.poles_s)):
            at_zero = 0.0 if self.period is None else 1.0
            for root, where in zip(roots, roots_s, strict=True):
                negative ^= bool(where.real > 0 and root.imag == 0 and root.real > at_zero)
        result = np.full(len(w), -math.pi if negative else 0.0)
        for root in self.zeros:
            result += self._angle(root, w)
        for root in self.poles:
            result -= self._angle(root, w)
        return result

    def _angle(self, root: complex, w: np.ndarray) -> np.ndarray:
        """一個根的相位，隨頻率連續變化；共軛的一對在頻率 0 相加是 0。

        右半平面（單位圓外）的實根，固定的正負號另外由 ``phase`` 處理。
        """
        if self.period is None:
            if root.real > 0:
                return -np.arctan2(w - root.imag, root.real)
            return np.arctan2(w - root.imag, -root.real)
        turn = w * self.period
        if root == 0:
            return turn
        at = float(np.angle(root))
        size = abs(root)
        if abs(size - 1) <= 4e-16:  # 剛好在單位圓上：1 - e^(-jx) 的相位
            x = turn - at
            return turn + np.where(x > 0, (math.pi - x) / 2, -(math.pi + x) / 2)
        if size < 1:
            return turn + np.angle(-np.expm1(np.log(root) - 1j * turn))
        return np.angle(-np.expm1(1j * turn - np.log(root)))

    def _slope(self, w: np.ndarray) -> np.ndarray:
        """對數對頻率的微分：實部是倍率的對數，虛部是相位。"""
        s = 1j * w
        with np.errstate(all="ignore"):
            top = 1 / self._factors(self.zeros, self.zeros_s, s)
            bottom = 1 / self._factors(self.poles, self.poles_s, s)
            total = top.sum(axis=1) - bottom.sum(axis=1)
            if self.period is not None:
                total = total * self.period * np.exp(s * self.period)
        return 1j * total

    @cached_property
    def at_zero(self) -> float:
        """頻率 0 的值；有積分時是無限大。"""
        if np.any(self.poles_s == 0):
            return math.inf
        return float(self.value(np.zeros(1, complex))[0].real)

    @cached_property
    def at_top(self) -> float:
        """最高頻率的值；連續系統沒有直接饋通時是 0。"""
        if self.period is None:
            return self.gain if self.excess == 0 else 0.0
        if np.any(np.abs(self.poles_s.imag) == self.top) and np.any(self.poles == -1):
            return math.inf
        return float(self.value(np.array([1j * self.top]))[0].real)

    @cached_property
    def _scales(self) -> np.ndarray:
        """倍率與相位開始改變的頻率。"""
        roots = np.concatenate([self.zeros_s, self.poles_s])
        size = np.abs(roots[np.isfinite(roots)])
        size = size[size > 0]
        return size if len(size) else np.array([1.0 if self.period is None else self.top / 10])

    @cached_property
    def segments(self) -> tuple[np.ndarray, ...]:
        """計算用的頻率，以虛軸上的零點與極點分段；各段之內倍率與相位都連續。

        在每個根的附近，以它和虛軸的距離為單位加密，因此很窄的共振也有足夠的點。
        """
        marks = list(self._scales)
        # 頻率很低與很高時，倍率依固定的次方變化，由此估計經過 1 的頻率。
        if self.gain:
            low, high = min(marks) * 1e-3, max(marks) * 1e3
            powers = [(low, sum(self.zeros_s == 0) - sum(self.poles_s == 0))]
            if self.period is None:
                powers.append((high, -self.excess))
            for at, power in powers:
                if power:
                    size = float(self.log(np.array([at]))[0])
                    exponent = math.log(at) - size / power
                    if abs(exponent) < 600:
                        marks.append(math.exp(exponent))
        # 離散系統搜尋到取樣頻率的一半：z = 0 的極點（延遲）沒有對應的頻率，相位卻一直落後
        low = min(marks) * 1e-3
        high = max(marks) * 1e3 if self.period is None else self.top
        count = int(40 * math.log10(high / low)) + 2
        parts = [np.geomspace(low, high, count)]
        if self.period is not None:
            parts.append(np.linspace(0, self.top, 402)[1:])
        near = np.geomspace(1e-2, 1e2, 81)
        closest = np.geomspace(_CLOSEST, 0.5, 120)
        breaks = {0.0, self.top}
        for root in {complex(r) for r in (*self.zeros_s, *self.poles_s)}:
            if not math.isfinite(root.real) or root.imag < 0:
                continue
            if root.real == 0:
                breaks.add(root.imag)
                offsets = closest * root.imag
            else:
                offsets = near * abs(root.real)
            parts += [root.imag + offsets, root.imag - offsets, [root.imag]]
        w = np.unique(np.concatenate(parts))
        w = w[(w > 0) & (w <= high)]
        edges = sorted(breaks)
        cut = [w[(w > a) & (w < b)] for a, b in zip(edges, edges[1:], strict=False)]
        return tuple(part for part in cut if len(part))

    @cached_property
    def log_turns(self) -> np.ndarray:
        """倍率由變大改成變小，或相反的頻率。"""
        return self._turns(lambda w: self._slope(w).real)

    @cached_property
    def phase_turns(self) -> np.ndarray:
        return self._turns(lambda w: self._slope(w).imag)

    def _turns(self, slope: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        found = []
        for w in self.segments:
            values = slope(w)
            for i in np.flatnonzero(values[:-1] * values[1:] < 0):
                found.append(_solve(slope, w[i], w[i + 1]))
        return np.array(found)

    @cached_property
    def flat_phase(self) -> bool:
        """每個頻率的值都是實數。"""
        w = np.concatenate(self.segments)
        return bool(np.abs(np.sin(self.phase(w))).max() < _TOUCH)

    @cached_property
    def flat_size(self) -> bool:
        """每個頻率的倍率都是 1。"""
        return bool(np.abs(self.log(np.concatenate(self.segments))).max() < _TOUCH)

    def crossings(
        self,
        function: Callable[[np.ndarray], np.ndarray],
        turns: np.ndarray,
        size: float = 1.0,
        only: np.ndarray | None = None,
    ) -> list[float]:
        """``function`` 是 0 的頻率，包含只接觸而沒有穿過的。``turns`` 是它改變方向的頻率。

        趨近 0 而沒有到達的一端不列入，例如相位在頻率無限大時才到 -180 度。
        """
        room = _TOUCH * max(1.0, size)
        found = []
        for part in self.segments if only is None else (only,):
            inside = turns[(turns > part[0]) & (turns < part[-1])]
            w = np.unique(np.concatenate([part, inside]))
            values = function(w)
            clear = np.flatnonzero(np.abs(values) > room)
            for i, j in zip(clear, clear[1:], strict=False):
                if values[i] * values[j] < 0:
                    found.append(_solve(function, w[i], w[j]))
                elif j > i + 1:
                    middle = np.abs(values[i + 1 : j]).argmin() + i + 1
                    found.append(float(w[middle]))
        return found

    def highest(self) -> tuple[float, float]:
        return self._extreme(max)

    def lowest(self) -> tuple[float, float]:
        """倍率最小的頻率與倍率，包含頻率 0 與最高的頻率。"""
        if np.any(self.zeros_s.real == 0):
            return float(np.abs(self.zeros_s[self.zeros_s.real == 0].imag).min()), 0.0
        return self._extreme(min)

    def _extreme(self, choose: Callable[..., Any]) -> tuple[float, float]:
        found = [(0.0, abs(self.at_zero)), (self.top, abs(self.at_top))]
        w = np.concatenate([*self.segments, self.log_turns])
        size = np.exp(self.log(w))
        found += list(zip(w.tolist(), size.tolist(), strict=True))
        best = choose(size for _, size in found)
        # 相同時取較低的頻率；和端點只差捨入誤差時也視為相同
        return min(f for f in found if abs(f[1] - best) <= 1e-12 * best)

    def plotted(self) -> np.ndarray:
        """畫圖用的頻率：包含各個根與經過 1 的頻率，前後各多一個數量級。"""
        marks = list(self._scales)
        if self.gain and not self.flat_size:
            marks += [w for w in self.crossings(self.log, self.log_turns) if w > 0]
        low = min(marks) / 10
        high = max(marks) * 10 if self.period is None else self.top
        extra = [low, high]
        if low >= high:  # 離散系統的變化全部在取樣頻率的一半以上
            low = high / 1000
            extra = np.geomspace(low, high, 100)
        w = np.concatenate([*self.segments, self.log_turns, extra])
        w = np.unique(w[(w >= low) & (w <= high)])
        # 計算時需要緊鄰極點的頻率，畫圖時只會得到沒有意義的極大值。
        for root in (*self.zeros_s, *self.poles_s):
            if root.real == 0 and root.imag > 0:
                w = w[np.abs(w - root.imag) > 1e-4 * root.imag]
        return w


def _solve(function: Callable[[np.ndarray], np.ndarray], low: float, high: float) -> float:
    def one(w: float) -> float:
        return float(function(np.array([w]))[0])

    return float(scipy.optimize.brentq(one, low, high, xtol=1e-15 * high, rtol=1e-14))
