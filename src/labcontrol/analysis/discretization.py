"""離散化：把連續的線性系統換成固定取樣週期的離散系統，並比較前後的頻率響應。

受控體由控制器以固定的取樣週期驅動時使用零階保持，結果在取樣時刻和原本的系統相同。
控制器與濾波器改以程式計算時使用雙線性或匹配極零點，兩者都是近似，取樣愈快愈接近。
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import scipy.linalg

from labcontrol.analysis.frequency import (
    FrequencyResponse,
    _Curve,
    _curve,
    _on_the_boundary,
    _solve,
    _zeros_on_the_boundary,
    frequency_response,
)
from labcontrol.analysis.interconnection import series
from labcontrol.analysis.quantities import Value
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _checkpoints,
    _frozen,
    _numbers,
    _ordered,
    _period,
    _require_same,
    _written,
    zero_pole_gain,
)

_FEWEST = 10.0  # 每個週期的取樣次數少於這個值時提醒
_HALF = 1e-9  # 振盪頻率和取樣頻率一半的相對差距小於這個值時，視為剛好相同
_OUTSIDE = 1e-6  # 零點離單位圓超過這個距離時，才當成在外側
_MAX_LISTED = 8


class Method(enum.Enum):
    """離散化的方法。"""

    HOLD = "零階保持"  # 輸入在兩次取樣之間不變
    BILINEAR = "雙線性"  # 以梯形積分近似，也稱為 Tustin
    MATCHED = "匹配極零點"  # 極點與零點以 z = exp(s × 取樣週期) 換算


@dataclass(frozen=True, eq=False)
class Discretization:
    """``system`` 是離散系統，``original`` 是原本的連續系統。

    ``match_frequency`` 是雙線性對準的頻率（rad/s），沒有指定時是 None。
    """

    system: LinearSystem
    original: LinearSystem
    method: Method
    match_frequency: float | None
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class ResponseChange:
    """同一組頻率上，離散化前後的頻率響應。"""

    before: FrequencyResponse
    after: FrequencyResponse
    _curves: tuple[_Curve, _Curve]

    @property
    def frequency(self) -> np.ndarray:
        return self.before.frequency

    @property
    def decibels(self) -> np.ndarray:
        """倍率改變多少（dB），正值表示離散化後較大。兩者都是 0 時沒有定義，是 NaN。"""
        with np.errstate(invalid="ignore"):
            return self.after.decibels - self.before.decibels

    @property
    def phase(self) -> np.ndarray:
        """相位改變多少（度），負值表示離散化後較落後。"""
        return self.after.phase - self.before.phase

    def agreement(self, error: float = 0.1) -> float:
        """由頻率 0 開始，相對誤差（同時考慮倍率與相位）不超過 ``error`` 的最高頻率（rad/s）。

        0.1 相當於倍率相差約 0.8 dB，或相位相差約 5.7 度。
        一開始就超過時是 0，一直沒有超過時是取樣頻率的一半。
        """
        limit = _numbers("誤差", error)
        if limit.ndim or not 0 < limit < 1:
            raise LinearSystemError("誤差的界線不是 0 到 1 之間的數字", fix="例如 0.1 表示 10%")

        def excess(w: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                before, after = (c.value(1j * w) for c in self._curves)
                found = np.abs(after / before - 1) - limit
            # 剛好在極點或零點上時沒有定義；到達這裡之前就已經超過
            return np.where(np.isfinite(found), found, 1.0)

        top = self._curves[1].top
        w = np.concatenate([*(p for c in self._curves for p in c.segments), [top]])
        w = np.unique(w[w <= top])
        over = np.flatnonzero(excess(w) > 0)
        if not len(over):
            return top
        first = int(over[0])
        return _solve(excess, w[first - 1], w[first]) if first else 0.0

    @cached_property
    def notes(self) -> tuple[str, ...]:
        until, top = self.agreement(), self._curves[1].top
        if until >= top:
            return ()
        return (
            f"頻率 {until:.4g} rad/s 以上，和原本的系統相差超過 10%；"
            f"取樣頻率的一半是 {top:.4g} rad/s",
        )


# --- 離散化 ---


def discretize(
    system: LinearSystem,
    sample_time: Value,
    method: Method = Method.HOLD,
    match_frequency: float | None = None,
) -> Discretization:
    """換成取樣週期是 ``sample_time``（秒）的離散系統。

    ``match_frequency``（rad/s）只用於雙線性：在這個頻率，離散化前後的倍率與相位完全相同。
    零階保持與雙線性保留原本的狀態；匹配極零點只能用於單輸入單輸出，狀態會改變。
    """
    if not isinstance(system, LinearSystem):
        raise LinearSystemError(
            f"{system!r} 不是線性系統", fix="以 transfer_function 或 state_space 建立"
        )
    if not system.continuous:
        raise LinearSystemError(
            f"系統已經是離散的，取樣週期是 {system.sample_time:g} 秒", fix="選擇或填入連續系統"
        )
    if not isinstance(method, Method):
        raise LinearSystemError(
            f"沒有離散化的方法 {method!r}",
            fix="使用 " + "、".join(f"Method.{m.name}（{m.value}）" for m in Method),
        )
    period = _period(sample_time)
    if period is None:
        raise LinearSystemError("沒有填入取樣週期", fix="填入大於 0 的時間（秒）")
    matched = _match(match_frequency, method, period)
    if not system.order:
        found = replace(system, sample_time=period)
    elif method is Method.HOLD:
        found = _hold(system, period)
    elif method is Method.BILINEAR:
        found = _bilinear(system, period, matched)
    else:
        found = _matched(system, period)
    return Discretization(found, system, method, matched, _notes(system, found, method, matched))


def compare_response(
    before: LinearSystem, after: LinearSystem, frequency: object = None
) -> ResponseChange:
    """比較連續系統 ``before`` 和離散系統 ``after`` 的頻率響應，頻率（rad/s）不填時自動選擇。

    只處理單輸入單輸出，頻率最高到取樣頻率的一半。離散系統的輸出假設只看取樣時刻的值。
    """
    curves = _curve(before), _curve(after)
    if not before.continuous or after.continuous:
        raise LinearSystemError(
            "須依序填入一個連續系統與一個離散系統",
            fix="先填入原本的連續系統，再填入 discretize 得到的 system",
        )
    if not curves[0].gain or not curves[1].gain:
        raise LinearSystemError("輸出和輸入無關，沒有可以比較的頻率響應", fix="檢查係數")
    if frequency is None:
        top = curves[1].top
        w = np.unique(np.concatenate([c.plotted() for c in curves]))
        w = w[(w <= top) & (w >= 1e-9 * top)]  # 頻率極低時 z 和 1 只差捨入誤差
        for curve in curves:  # 剛好在虛軸的極點上時沒有值
            for pole in curve.poles_s[curve.poles_s.real == 0]:
                w = w[np.abs(w - abs(pole.imag)) > 1e-4 * abs(pole.imag)]
        frequency = w
    responses = [frequency_response(s, frequency) for s in (before, after)]
    return ResponseChange(responses[0], responses[1], curves)


def _match(value: float | None, method: Method, period: float) -> float | None:
    if value is None:
        return None
    if method is not Method.BILINEAR:
        raise LinearSystemError(
            f"{method.value}不能指定對準的頻率", fix="改用 Method.BILINEAR，或不填對準的頻率"
        )
    w = _numbers("對準的頻率", value)
    top = math.pi / period
    if w.ndim or not 0 < w < top:
        raise LinearSystemError(
            "對準的頻率不在 0 和取樣頻率的一半之間",
            fix=f"使用大於 0、小於 {top:.6g} 的數字，單位是 rad/s；需要更高時縮短取樣週期",
        )
    return float(w)


def _hold(system: LinearSystem, period: float) -> LinearSystem:
    """``[[A, B], [0, 0]] × 取樣週期`` 的矩陣指數，A 不可逆時也能使用。"""
    n, m = system.order, system.inputs
    a, (scaling, _) = scipy.linalg.matrix_balance(system.a, permute=False, separate=True)
    b = system.b / scaling[:, None]
    # 輸入的大小不影響矩陣指數的計算次數與誤差
    level = np.linalg.norm(a) or 1 / period
    size = np.linalg.norm(b, axis=0) / level
    size[size == 0] = 1.0
    whole = np.zeros((n + m, n + m))
    with np.errstate(all="ignore"):
        whole[:n, :n], whole[:n, n:] = a * period, b / size * period
        if not np.isfinite(whole).all():
            raise _too_large()
        whole = scipy.linalg.expm(whole)
        ad = whole[:n, :n] * scaling[:, None] / scaling
        bd = whole[:n, n:] * scaling[:, None] * size
    return _system(ad, bd, system.c, system.d, period)


def _bilinear(system: LinearSystem, period: float, matched: float | None) -> LinearSystem:
    """``s = k (z - 1) / (z + 1)``。狀態的單位不變，輸入固定時的穩態值也和原本相同。"""
    k = 2 / period if matched is None else matched / math.tan(matched * period / 2)
    if any(abs(mode.pole - k) <= 1e-10 * k for mode in system.modes):
        raise LinearSystemError(
            f"極點 {k:.6g} 經雙線性轉換後在無限遠，沒有對應的離散系統",
            fix="改變取樣週期；不穩定的系統須縮短取樣週期",
        )
    a, (scaling, _) = scipy.linalg.matrix_balance(system.a, permute=False, separate=True)
    b, c = system.b / scaling[:, None], system.c * scaling
    one = np.eye(system.order)
    with np.errstate(all="ignore"):
        inside = one - a / k
        ad = np.linalg.solve(inside, one + a / k)
        bd = np.linalg.solve(inside, 2 * b / k)
        cd = np.linalg.solve(inside.T, c.T).T
        dd = system.d + c @ bd / 2
        ad, bd, cd = ad * scaling[:, None] / scaling, bd * scaling[:, None], cd / scaling
    return _system(ad, bd, cd, dd, period)


def _matched(system: LinearSystem, period: float) -> LinearSystem:
    if system.d.shape != (1, 1):
        raise LinearSystemError(
            f"匹配極零點只能用於一個輸入與一個輸出，這個系統有 {system.inputs} 個輸入、"
            f"{system.outputs} 個輸出",
            fix="先以 channel(輸出, 輸入) 選擇其中一組，或改用其他的方法",
        )
    poles = _on_the_boundary(system)
    zeros = _zeros_on_the_boundary(system, system._zero_roots.settled(0.0))
    curve = _curve(system)
    if not curve.gain:
        raise LinearSystemError("輸出和輸入無關，沒有零點可以匹配", fix="檢查係數")
    # 頻率無限大的零點換到取樣頻率的一半（z = -1），但保留一個，使輸出仍比輸入晚一次取樣。
    extra = max(len(poles) - len(zeros) - 1, 0)
    with np.errstate(all="ignore"):
        gain = curve.gain / 2.0**extra
        # 逐一交替乘除，避免超出浮點數的範圍；原點的根以極限計算，積分的速率因此相同。
        for i in range(max(len(poles), len(zeros))):
            if i < len(poles):
                gain = gain * _grown(poles[i], period)
            if i < len(zeros):
                gain = gain / _grown(zeros[i], period)
        roots = [_mapped(r, period) for r in (zeros, poles)]
    # 振盪頻率是取樣頻率的整數倍時，換算後落在 z = 1，憑空產生積分
    around = np.concatenate([zeros, poles]).imag * period / (2 * math.pi)
    if ((np.round(around) != 0) & (np.abs(around - np.round(around)) <= _HALF)).any():
        raise LinearSystemError(
            "極點或零點的頻率是取樣頻率的整數倍，取樣後看起來沒有變化", fix="縮短取樣週期"
        )
    if not (np.isfinite(gain) and gain and all(np.isfinite(r).all() for r in roots)):
        raise _too_large()
    zeros = np.concatenate([roots[0], np.full(extra, -1.0)])
    try:
        return zero_pole_gain(zeros, roots[1], float(gain.real), period)
    except LinearSystemError:  # 取樣很快時極點都接近 1，展開成一個多項式會失去有效位數
        return _cascade(zeros, roots[1], float(gain.real), period)


def _cascade(zeros: np.ndarray, poles: np.ndarray, gain: float, period: float) -> LinearSystem:
    """以一階與二階的部分串聯，不展開高階的多項式。"""
    parts = []
    tops, bottoms = _pairs(zeros), _pairs(poles)
    for i, bottom in enumerate(bottoms):
        top = tops[i] if i < len(tops) else []
        parts.append(zero_pole_gain(top, bottom, gain if i == 0 else 1.0, period))
    exact = _frozen(_ordered(zeros)), _frozen(_ordered(poles))
    whole = replace(series(*parts), _roots=exact, _lead=gain)
    points = _checkpoints(zeros, poles, period)
    _require_same(
        whole._from_matrices(points)[:, 0, 0],
        whole.evaluate(points)[:, 0, 0],
        "離散化後的極點太接近，捨入誤差會改變系統的特性",
        "延長取樣週期，或把系統拆成幾個低階的部分",
    )
    return whole


def _pairs(roots: np.ndarray) -> list[list[complex]]:
    """每兩個一組，共軛的一對在同一組；實數有奇數個時，單獨的一個排在最後。"""
    pairs = [[r, r.conjugate()] for r in roots[roots.imag > 0]]
    real = sorted(roots[roots.imag == 0], key=lambda r: r.real)
    return [*pairs, *(real[i : i + 2] for i in range(0, len(real), 2))]


def _grown(root: complex, period: float) -> complex:
    """``(exp(根 × 取樣週期) - 1) / 根``；根是 0 時的極限是取樣週期。"""
    return complex(np.expm1(root * period) / root) if root else complex(period)


def _mapped(roots: np.ndarray, period: float) -> np.ndarray:
    """``exp(根 × 取樣週期)``，共軛的一對仍然剛好共軛。"""
    result = np.exp(roots.real * period) * np.exp(1j * np.abs(roots.imag) * period)
    return np.where(roots.imag < 0, result.conj(), result)


def _system(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, period: float
) -> LinearSystem:
    if not all(np.isfinite(m).all() for m in (a, b, c, d)):
        raise _too_large()
    return LinearSystem(*(_frozen(m) for m in (a, b, c, d)), period)


def _too_large() -> LinearSystemError:
    return LinearSystemError(
        "離散化後的係數超出可計算的範圍",
        fix="縮短取樣週期；不穩定的系統在一個取樣週期內可能變得極大",
    )


# --- 提醒 ---


def _notes(
    system: LinearSystem, found: LinearSystem, method: Method, matched: float | None
) -> tuple[str, ...]:
    if not system.order:
        return ()
    period = found.sample_time
    assert period is not None
    top = math.pi / period
    notes = []
    roots = {"極點": [m.pole for m in system.modes]}
    if method is not Method.HOLD:  # 零階保持的零點不是由原本的零點換算
        roots["零點"] = [center for center, _ in system._zero_roots.groups]
    folded = {k: [r for r in v if abs(r.imag) >= top * (1 - _HALF)] for k, v in roots.items()}
    slow = {
        k: [r for r in v if r not in folded[k] and abs(r) * period > 2 * math.pi / _FEWEST]
        for k, v in roots.items()
    }
    if any(folded.values()):
        text = f"取樣太慢：{_listed(folded)} 的振盪頻率不低於取樣頻率的一半（{top:.4g} rad/s），"
        if method is Method.BILINEAR:
            text += "雙線性轉換會把它壓縮到較低的頻率"
        else:
            text += "取樣後看起來是較低的頻率，也可能無法控制或觀測"
        highest = max(abs(r.imag) for v in folded.values() for r in v)
        notes.append(f"{text}；取樣週期至少須小於 {math.pi / highest:.4g} 秒")
    if any(slow.values()):
        fastest = max(abs(r) for v in slow.values() for r in v)
        count = 2 * math.pi / (fastest * period)
        effect = (
            "取樣時刻的值仍然準確，但兩次取樣之間的變化看不到，控制器也來不及反應"
            if method is Method.HOLD
            else "結果和原本的系統可能相差很多，請比較前後的頻率響應（compare_response）"
        )
        notes.append(
            f"取樣太慢：{_listed(slow)} 的一個週期最少只取樣 {count:.2g} 次，少於 {_FEWEST:g} 次；"
            f"{effect}。這些部分對用途重要時，取樣週期須小於 "
            f"{2 * math.pi / (_FEWEST * fastest):.4g} 秒"
        )
    if method is Method.BILINEAR:
        k = 2 / period if matched is None else matched / math.tan(matched * period / 2)
        notes += _alternating(system, k)
        rate = k * period / 2
        if abs(rate - 1) > 0.01 and any(m.pole == 0 for m in system.modes):
            notes.append(
                f"系統有積分作用，對準 {matched:.6g} rad/s 後，頻率很低時積分的速率變成 "
                f"{1 / rate:.4g} 倍；速率重要時不指定對準的頻率，或縮短取樣週期"
            )
    if method is Method.HOLD and found.d.shape == (1, 1):
        inside = all(z.real < 0 for z in system.zeros)
        outside = [z for z in found.zeros if abs(z) > 1 + _OUTSIDE]
        if inside and outside:
            listed = "、".join(_written(z, pair=True) for z in outside if z.imag >= 0)
            notes.append(
                f"取樣後產生單位圓外的零點 {listed}，原本的系統沒有；"
                "不可用控制器的極點和它相消，否則控制器的輸出會持續變大"
            )
    if found.stability is not system.stability:
        text = f"原本的系統{system.stability.value}，離散化後判斷為{found.stability.value}："
        if system.stability is Stability.STABLE:
            text += "取樣很快時極點極接近 1，受捨入誤差影響而無法分辨；可以延長取樣週期"
        else:
            text += "極點極接近單位圓，受捨入誤差影響而無法分辨"
        notes.append(text)
    return tuple(notes)


def _alternating(system: LinearSystem, k: float) -> list[str]:
    """遠快於取樣的極點，雙線性轉換後接近 z = -1，輸出每次取樣正負交替。"""
    fast = [m.pole for m in system.modes if m.pole.imag == 0 and m.pole.real < -k]
    if not fast:
        return []
    worst = min(fast, key=lambda p: p.real)
    return [
        f"極點 {'、'.join(_written(p) for p in fast[:_MAX_LISTED])} 換算後是負值，最接近 -1 的是 "
        f"{(k + worst.real) / (k - worst.real):.4g}：輸入突然改變時，輸出會每次取樣正負交替；"
        "可以縮短取樣週期或改用匹配極零點"
    ]


def _listed(roots: dict[str, list[complex]]) -> str:
    parts = []
    for name, values in roots.items():
        shown = [_written(r, pair=True) for r in values if r.imag >= 0]
        if shown:
            more = f" 等 {len(shown)} 個" if len(shown) > _MAX_LISTED else ""
            parts.append(f"{name} {'、'.join(shown[:_MAX_LISTED])}{more}")
    return "與".join(parts)
