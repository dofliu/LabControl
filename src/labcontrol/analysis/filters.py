"""數位濾波器：設計、頻率響應、穩定性，以及套用到時間序列。

頻率以 Hz 表示，也可以用 ``Quantity`` 指定 kHz、rad/s 或 rpm。設計後會以實際的係數確認結果，
不符合要求或受捨入誤差影響時拒絕，其他需要注意的事寫在 ``notes``。
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
from scipy import signal

from labcontrol.analysis.sampling import sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Quantity, Temperature, UnitError, conversion

MAX_ORDER = 20
MAX_TAPS = 10_001
MAX_COEFFICIENTS = 51  # 自行輸入的係數；次數更高時，由係數求得的極點不可靠
_ROUNDING = 1e-6  # 係數的捨入誤差使倍率改變的上限
_ON_CIRCLE = 1e-9  # 零點和單位圓的距離小於這個值時，視為在圓上
_STABLE = 1e-12  # 極點的大小必須比 1 小這麼多
_SETTLED = 0.01  # 起始狀態的影響降到這個比例以下，視為已經消失
_RATE_MISMATCH = 1e-3
_BETWEEN = 0.05  # 只檢查有限個頻率，漣波的最高點在兩者之間時最多少算這麼多 dB

type Frequency = float | Quantity | Variable
type Edges = Frequency | Sequence[Frequency]


class FilterError(LabControlError):
    """不能設計出符合要求的濾波器，或濾波器不能用於這筆資料。"""


class Band(enum.Enum):
    """保留哪些頻率。"""

    LOWPASS = "低通"
    HIGHPASS = "高通"
    BANDPASS = "帶通"
    BANDSTOP = "帶拒"


class Family(enum.Enum):
    """IIR 濾波器的種類，截止頻率的定義各不相同。"""

    BUTTERWORTH = "Butterworth"  # 通帶最平坦；截止頻率的倍率是 -3 dB
    CHEBYSHEV = "Chebyshev"  # 第一型：通帶有漣波，衰減較快；截止頻率是漣波範圍的終點
    BESSEL = "Bessel"  # 波形的失真與過衝最小，衰減較慢；截止頻率的倍率是 -3 dB


_SCIPY_BAND = {
    Band.LOWPASS: "lowpass",
    Band.HIGHPASS: "highpass",
    Band.BANDPASS: "bandpass",
    Band.BANDSTOP: "bandstop",
}
_SCIPY_FAMILY = {Family.BUTTERWORTH: "butter", Family.CHEBYSHEV: "cheby1", Family.BESSEL: "bessel"}


@dataclass(frozen=True, eq=False)
class Response:
    """頻率響應，每個變數的各筆對應 ``frequency`` 的各個頻率。

    ``magnitude`` 是輸出與輸入振幅的比值，``decibels`` 是 ``20 log10(magnitude)``，倍率是 0 時為負無限大。
    ``phase`` 是連續的相位，負值表示落後；``delay`` 是群延遲，也就是該頻率附近的波形延後的時間。
    """

    frequency: Variable
    magnitude: Variable
    decibels: Variable
    phase: Variable
    delay: Variable


@dataclass(frozen=True, eq=False)
class Filtered:
    """濾波後的時間序列。"""

    value: Variable
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Filter:
    """數位濾波器。``sample_rate`` 的單位是 Hz，只能用於相同取樣率的資料。

    IIR 設計的結果是 ``sections``：每一列是一個二階以下的轉移函數 ``b0 b1 b2 a0 a1 a2``，依序串接。
    其他濾波器的 ``sections`` 是 None，直接使用 ``numerator`` 與 ``denominator``。
    係數都由 z 的 0 次方依序排到負次方，也就是 ``b0 + b1 z⁻¹ + b2 z⁻² …``。

    ``zeros`` 與 ``poles`` 是 z 平面上的零點與極點。FIR 設計的點數很多，不計算零點，``zeros`` 是 None。
    """

    sample_rate: float
    numerator: np.ndarray
    denominator: np.ndarray
    sections: np.ndarray | None
    zeros: np.ndarray | None
    poles: np.ndarray
    gain: float
    edges: tuple[float, ...]
    description: str
    notes: tuple[str, ...] = ()

    @property
    def pole_radius(self) -> float:
        """最大的極點和原點的距離；小於 1 時穩定，愈接近 1，起始狀態的影響持續愈久。"""
        return float(np.abs(self.poles).max(initial=0.0))

    @property
    def stable(self) -> bool:
        """輸入有限時，輸出是否必定有限。"""
        return self.pole_radius < 1 - _STABLE

    @cached_property
    def transient(self) -> float:
        """起始狀態的影響降到 1% 以下需要的時間（秒）。"""
        self._require_stable()
        length = len(self.numerator)
        if self.pole_radius > 0:
            length += math.ceil(math.log(1e-9) / math.log(self.pole_radius))
        impulse = np.zeros(min(length, 10_000_000))
        impulse[0] = 1
        left = np.cumsum(np.abs(self._run(impulse, None))[::-1])[::-1]
        return float(np.count_nonzero(left > _SETTLED * left[0])) / self.sample_rate

    def response(self, frequency: Any = None) -> Response:
        """計算頻率響應。

        ``frequency`` 是一個或多個頻率，須在 0 到取樣率的一半之間。沒有指定時，
        由最低截止頻率的 1/100 到取樣率的一半，以對數間隔取 1001 點。
        """
        self._require_stable()
        half = self.sample_rate / 2
        if frequency is None:
            lowest = min(self.edges, default=half / 10)
            hertz = np.geomspace(lowest / 100, half, 1001)
        else:
            hertz = np.atleast_1d(_hertz("頻率", frequency))
            if hertz.ndim != 1 or not hertz.size:
                raise FilterError("頻率不是一維的陣列", fix="使用一個或一列頻率")
            hertz = np.where(np.abs(hertz - half) <= 1e-12 * half, half, hertz)
            outside = (hertz < 0) | (hertz > half)
            if outside.any():
                raise FilterError(
                    f"頻率 {hertz[outside][0]:.6g} Hz 不在 0 到取樣率的一半（{half:.6g} Hz）之間",
                    fix="改用範圍內的頻率；更高的頻率取樣後和範圍內的頻率無法分辨",
                )
        w = 2 * np.pi * hertz / self.sample_rate
        magnitude = self._magnitude(w)
        with np.errstate(divide="ignore"):
            decibels = 20 * np.log10(magnitude)
        phase, delay = self._phase_and_delay(w)
        return Response(
            Variable("頻率", hertz, "Hz"),
            Variable("倍率", magnitude, "1"),
            Variable("倍率_dB", decibels, note="單位是 dB"),
            Variable("相位", np.degrees(phase), "deg"),
            Variable("群延遲", delay / self.sample_rate, "s"),
        )

    def transfer_function(self) -> tuple[np.ndarray, np.ndarray]:
        """合併成一個轉移函數的分子與分母，長度相同，可以直接填入「離散轉移函數」模組。

        階數高或截止頻率低時，合併後的係數受捨入誤差影響，此時拒絕，須改為串接 ``sections``。
        """
        b, a = self.numerator, self.denominator
        if self.sections is not None:
            w = _checkpoints(self.edges, self.sample_rate)
            merged = np.abs(_evaluate(b, w) / _evaluate(a, w))
            if not np.abs(merged - self._magnitude(w)).max() <= _ROUNDING:
                raise FilterError(
                    "合併成一個轉移函數時，係數的捨入誤差會改變濾波器的特性",
                    fix="把 sections 的每一列當成一個轉移函數，依序串接",
                )
        size = max(len(b), len(a))
        return np.pad(b, (0, size - len(b))), np.pad(a, (0, size - len(a)))

    def apply(
        self, variable: Variable, *, zero_phase: bool = False, from_zero: bool = False
    ) -> Filtered:
        """濾波。間隔必須固定，且和設計時的取樣率相同；向量與矩陣的每個元素各自計算。

        預設假設開始之前一直保持第一筆的值，避免一開始出現不存在的變化。``from_zero`` 表示由 0 開始，
        和模擬中的模組相同。``zero_phase`` 表示由前往後、再由後往前各濾波一次：沒有延遲，
        但倍率會套用兩次，而且用到之後的資料，因此不能即時執行。
        """
        self._require_stable()
        if zero_phase and from_zero:
            raise FilterError("zero_phase 與 from_zero 不能同時使用", fix="只選擇其中一個")
        if variable.values.dtype != np.float64:
            raise FilterError(f"「{variable.name}」不是實數，不能濾波", fix="選擇數值的變數")
        rate = sampling_rate(variable)
        if abs(rate / self.sample_rate - 1) > _RATE_MISMATCH:
            raise FilterError(
                f"「{variable.name}」的取樣率是 {rate:.6g} Hz，濾波器則以 {self.sample_rate:.6g} Hz 設計",
                fix="以資料的取樣率重新設計，或先以 resample 改變資料的間隔",
            )
        values = variable.values.reshape(len(variable.values), -1)
        bad = np.flatnonzero(~np.isfinite(values).all(axis=1))
        if len(bad):
            raise FilterError(
                f"「{variable.name}」有 {len(bad)} 筆含有 NaN 或無限大，第一個是第 {bad[0] + 1} 筆",
                fix="缺值先以 resample 內插；濾波後，一個 NaN 會影響之後的全部資料",
            )
        temperature = self._temperature(variable)

        notes = []
        if len(values) / rate < self.transient:
            notes.append(
                f"資料只有 {len(values) / rate:.3g} 秒，短於起始狀態的影響消失所需的"
                f" {self.transient:.3g} 秒，全部的結果都受開始時的假設影響"
            )
        if zero_phase:
            notes.append(
                "往返各濾波一次，倍率套用兩次：原本 -3 dB 的頻率變成 -6 dB；"
                "突然的變化會在發生之前就開始出現"
            )
            result = self._both_ways(values)
        else:
            result = self._run(values, None if from_zero else values[0])
        filtered = replace(
            variable,
            name=f"{variable.name}_濾波",
            values=result.reshape(variable.values.shape),
            temperature=temperature,
        )
        return Filtered(filtered, tuple(notes))

    def _temperature(self, variable: Variable) -> Temperature | None:
        """溫度的零點是任意的，因此只有固定值的倍率是 1 或 0 時，結果才和單位無關。"""
        if variable.temperature is not Temperature.ABSOLUTE:
            return variable.temperature
        steady = abs(self._steady)
        if steady < _ROUNDING:
            return Temperature.DIFFERENCE
        if abs(self._steady - 1) < _ROUNDING:
            return Temperature.ABSOLUTE
        raise FilterError(
            f"固定的輸入經過濾波器後變成 {steady:.6g} 倍，溫度「{variable.name}」的結果會隨單位改變",
            fix="改用奇數階或沒有漣波的濾波器，或先減去一個參考溫度",
        )

    @property
    def _steady(self) -> float:
        """固定輸入的倍率，帶有正負號。"""
        if self.sections is None:
            return float(self.numerator.sum() / self.denominator.sum())
        return float(np.prod(self.sections[:, :3].sum(axis=1) / self.sections[:, 3:].sum(axis=1)))

    def _require_stable(self) -> None:
        if not self.stable:
            raise FilterError(
                f"濾波器不穩定：最大的極點大小是 {self.pole_radius:.6g}，必須小於 1，"
                "否則輸出會持續變大或不停振盪",
                fix="確認分母的係數與正負號；分母是 a0 + a1 z⁻¹ + …",
            )

    def _run(self, values: np.ndarray, before: Any) -> np.ndarray:
        """沿第一個維度濾波。``before`` 是開始之前一直保持的輸入，None 表示 0。"""
        if self.sections is not None:
            sections = self.sections.copy()  # sosfilt 不接受唯讀的陣列
            if before is None:
                return signal.sosfilt(sections, values, axis=0)
            state = signal.sosfilt_zi(sections)[..., None] * before
            return signal.sosfilt(sections, values, axis=0, zi=state)[0]
        coefficients = self.numerator, self.denominator
        b, a = self.transfer_function()
        if before is None:
            return signal.lfilter(*coefficients, values, axis=0)
        # 輸入固定為 1 時的狀態。不使用 lfilter_zi，因為它會建立邊長等於點數的矩陣。
        state = np.cumsum((b - a * self._steady)[:0:-1])[::-1]
        return signal.lfilter(*coefficients, values, axis=0, zi=state[:, None] * before)[0]

    def _both_ways(self, values: np.ndarray) -> np.ndarray:
        # 兩端以端點為中心反轉延長，使開始與結束處的影響留在延長的部分。
        extra = min(math.ceil(self.transient * self.sample_rate), len(values) - 1)
        first, last = values[:1], values[-1:]
        longer = np.concatenate(
            [2 * first - values[extra:0:-1], values, 2 * last - values[-2 : -extra - 2 : -1]]
        )
        once = self._run(longer, longer[0])[::-1]
        return self._run(once, once[0])[::-1][extra : extra + len(values)]

    def _magnitude(self, w: np.ndarray) -> np.ndarray:
        if self.sections is None:
            return np.abs(_evaluate(self.numerator, w) / _evaluate(self.denominator, w))
        assert self.zeros is not None
        return _magnitude_of(self.zeros, self.poles, self.gain, w)

    def _phase_and_delay(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """相位（弧度）與群延遲（取樣數）。

        逐一加總各零點與極點的角度，因此結果連續，不受頻率的間隔影響。
        """
        if self.zeros is None:  # 係數對稱：固定的延遲，另外只有正負號的改變
            delay = (len(self.numerator) - 1) / 2
            real = (_evaluate(self.numerator, w) * np.exp(1j * delay * w)).real
            return -delay * w + np.pi * (real < 0), np.full(len(w), delay)
        # 在 1 以外的正實數零點與負的增益各使頻率為 0 時的正負號反轉，成對時抵銷。
        outside = (self.zeros.real > 1 + _ON_CIRCLE) & (self.zeros.imag == 0)
        negative = (np.count_nonzero(outside) + (self.gain < 0)) % 2
        lag = len(self.poles) - len(self.zeros)
        phase = np.pi * negative - lag * w
        delay_total = np.full(len(w), float(lag))
        for roots, sign in ((self.zeros, 1), (self.poles, -1)):
            for root in roots:
                angle, slope = _factor(complex(root), w)
                phase += sign * angle
                delay_total -= sign * slope
        return phase, delay_total


def _factor(root: complex, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``1 - root e^(-jw)`` 的角度，以及角度對 w 的變化率。大於 1 的正實數根不計入固定的 π。"""
    c = root * np.exp(-1j * w)
    size = abs(root)
    if abs(size - 1) < _ON_CIRCLE:  # 角度在經過零點時跳變 π，其餘以固定的速度變化
        turn = np.mod(np.angle(root) - w, 2 * np.pi)
        at_zero = np.minimum(turn, 2 * np.pi - turn) < 1e-12
        # 剛好在零點上時沒有相位，取經過之前的值；頻率為 0 時沒有之前，取之後的值。
        turn = np.where(at_zero, np.where(w == 0, 2 * np.pi, 0), turn)
        return (turn - np.pi) / 2, np.full(len(w), -0.5)
    slope = (c / (1 - c)).real
    if size < 1:
        return np.angle(1 - c), slope
    start = 0.0 if root.imag == 0 and root.real > 0 else np.angle(-root)
    return start - w + np.angle(1 - 1 / c), slope


def _evaluate(coefficients: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.asarray(np.polynomial.polynomial.polyval(np.exp(-1j * w), coefficients))


def _magnitude_of(zeros: Any, poles: Any, gain: float, w: np.ndarray) -> np.ndarray:
    unit = np.exp(1j * w)[:, None]
    above = np.abs(unit - np.asarray(zeros)).prod(axis=1)
    return abs(gain) * above / np.abs(unit - np.asarray(poles)).prod(axis=1)


def _checkpoints(edges: Sequence[float], rate: float) -> np.ndarray:
    """確認捨入誤差的頻率（每次取樣的弧度）：全部的範圍與截止頻率附近。"""
    spread = [np.linspace(0, rate / 2, 101), np.geomspace(min(edges) / 100, rate / 2, 101)]
    near = [np.linspace(edges[0], edges[-1], 21), *(e * np.linspace(0.9, 1.1, 21) for e in edges)]
    hertz = np.concatenate(spread + near)
    return 2 * np.pi * hertz[hertz <= rate / 2] / rate


# --- 設計 ---


def design_iir(
    band: Band,
    cutoff: Edges,
    sample_rate: Frequency,
    order: int | None = None,
    *,
    family: Family = Family.BUTTERWORTH,
    ripple: float | None = None,
    stopband: Edges | None = None,
    attenuation: float | None = None,
) -> Filter:
    """由類比濾波器以雙線性轉換設計，並預先修正頻率，使截止頻率準確。

    ``cutoff`` 是截止頻率，帶通與帶拒是（低，高）兩個。``order`` 是階數；帶通與帶拒的極點是它的兩倍。
    不指定階數時，以 ``stopband`` 與 ``attenuation`` 說明在哪個頻率至少要衰減多少 dB，
    由程式選擇最低的階數。``ripple`` 是 Chebyshev 通帶的漣波（dB），預設 1。
    """
    _check_choice(band, Band, "頻帶")
    _check_choice(family, Family, "種類")
    rate = _sample_rate(sample_rate)
    edges = _edges("截止頻率", band, cutoff, rate)
    if family is Family.CHEBYSHEV:
        ripple = 1.0 if ripple is None else _number("漣波", ripple, 0.001, 12, "dB")
    elif ripple is not None:
        raise FilterError(f"{family.value} 沒有漣波", fix="移除 ripple，或改用 Family.CHEBYSHEV")

    corner = edges if len(edges) == 2 else edges[0]

    def poles_and_zeros(n: int) -> tuple[np.ndarray, np.ndarray, float]:
        # SciPy 預設的 Bessel 以相位定義截止頻率；改為和 Butterworth 相同的 -3 dB。
        if family is Family.BESSEL:
            return signal.bessel(n, corner, _SCIPY_BAND[band], output="zpk", norm="mag", fs=rate)
        return signal.iirfilter(
            n, corner, ripple, btype=_SCIPY_BAND[band], ftype=_SCIPY_FAMILY[family], output="zpk", fs=rate
        )  # fmt: skip

    if order is not None:
        if stopband is not None or attenuation is not None:
            raise FilterError(
                "已經指定階數，不能再指定 stopband 或 attenuation", fix="只選擇其中一種方式"
            )
        n = _whole("階數", order, 1, MAX_ORDER)
    elif stopband is None or attenuation is None:
        raise FilterError(
            "沒有指定階數", fix="指定 order，或同時指定 stopband 與 attenuation，由程式選擇階數"
        )
    else:
        stops = _edges("阻帶的頻率", band, stopband, rate)
        _check_order(band, edges, stops)
        n = _lowest_order(poles_and_zeros, stops, _number("衰減", attenuation, 3, 200, "dB"), rate)

    zeros, poles, gain = poles_and_zeros(n)
    sections = signal.zpk2sos(zeros, poles, gain)
    w = _checkpoints(edges, rate)
    with np.errstate(all="ignore"):
        actual = np.prod([np.abs(_evaluate(s[:3], w) / _evaluate(s[3:], w)) for s in sections], 0)
        wrong = np.abs(actual - _magnitude_of(zeros, poles, gain, w)).max()
    if not wrong <= _ROUNDING:  # 也包含 NaN
        raise FilterError(
            "截止頻率相對於取樣率太低，或頻帶太窄，係數的捨入誤差會改變濾波器的特性",
            fix="先降低資料的取樣率，再設計濾波器",
        )
    notes = []
    if family is Family.CHEBYSHEV and n % 2 == 0 and band in (Band.LOWPASS, Band.BANDSTOP):
        notes.append(
            f"偶數階的 Chebyshev 會使固定的輸入變成 {10 ** (-ripple / 20):.4g} 倍；"  # type: ignore[operator]
            "需要保持原本的大小時，改用奇數階"
        )
    b, a = signal.zpk2tf(zeros, poles, gain)
    return Filter(
        rate,
        _frozen(b),
        _frozen(a),
        _frozen(sections),
        _frozen(zeros),
        _frozen(poles),
        float(gain),
        edges,
        f"{n} 階 {family.value} {band.value}，{_describe(edges)}",
        tuple(notes),
    )


def design_fir(
    band: Band,
    cutoff: Edges,
    sample_rate: Frequency,
    *,
    transition: Frequency | None = None,
    taps: int | None = None,
    attenuation: float = 60.0,
) -> Filter:
    """以 Kaiser 窗設計係數對稱的 FIR 濾波器：各頻率的延遲相同，波形不失真。

    截止頻率的倍率是 0.5（-6 dB），位於過渡帶的中央。``transition`` 是過渡帶的寬度，
    在它之外，阻帶至少衰減 ``attenuation`` dB，通帶的誤差也小於相同的比例。
    也可以改為指定點數 ``taps``（奇數），由它決定過渡帶的寬度。
    """
    _check_choice(band, Band, "頻帶")
    rate = _sample_rate(sample_rate)
    edges = _edges("截止頻率", band, cutoff, rate)
    wanted = _number("衰減", attenuation, 21, 120, "dB")
    if (transition is None) == (taps is None):
        raise FilterError("transition 與 taps 必須指定其中一個", fix="指定過渡帶的寬度或點數")
    room = 2 * min(edges[0], rate / 2 - edges[-1])
    if len(edges) == 2:
        room = min(room, edges[1] - edges[0])
    if taps is not None:
        count = _whole("點數", taps, 3, MAX_TAPS)
        if count % 2 == 0:
            raise FilterError(f"點數 {count} 是偶數", fix="改用奇數，才能用於每一種頻帶")
        # Kaiser 的經驗式，也就是 scipy.signal.kaiserord 的反函數。
        width = (wanted - 7.95) / (2.285 * (count - 1)) * rate / (2 * np.pi)
        fix = "增加點數，或降低衰減的要求"
    else:
        assert transition is not None
        width = float(_one_frequency("過渡帶的寬度", transition))
        fix = "縮小過渡帶的寬度"
    if not 0 < width <= room:
        raise FilterError(
            f"過渡帶的寬度是 {width:.6g} Hz，必須大於 0，且不超過 {room:.6g} Hz，"
            "否則會和其他頻帶或範圍的界限重疊",
            fix=fix,
        )

    aim = wanted
    for _ in range(20):
        needed, beta = signal.kaiserord(aim, width / (rate / 2))
        if taps is None:
            count = int(needed) | 1
            if count > MAX_TAPS:
                raise FilterError(
                    f"需要 {count:,} 點，超過上限 {MAX_TAPS:,} 點",
                    fix="加寬過渡帶、降低取樣率，或改用 design_iir",
                )
        coefficients = signal.firwin(
            count, edges, window=("kaiser", beta), pass_zero=_SCIPY_BAND[band], fs=rate
        )
        reached = _reached(coefficients, band, edges, width, rate)
        if reached >= wanted + _BETWEEN or taps is not None:
            break
        aim += wanted + 2 * _BETWEEN - reached  # 經驗式略有誤差；提高目標後重新設計
    notes = []
    if reached < wanted:
        notes.append(f"過渡帶之外實際只衰減 {reached:.4g} dB，略少於要求的 {wanted:g} dB")
    return Filter(
        rate,
        _frozen(coefficients),
        _frozen([1.0]),
        None,
        None,
        _frozen(np.zeros(count - 1)),
        float(coefficients[0]),
        edges,
        f"{count} 點 FIR {band.value}，{_describe(edges)}，過渡帶 {width:.6g} Hz",
        tuple(notes),
    )


def from_coefficients(
    numerator: Sequence[float], denominator: Sequence[float], sample_rate: Frequency
) -> Filter:
    """由已知的係數建立，用來檢查穩定性與頻率響應，例如課本或其他裝置的濾波器。

    係數由 z 的 0 次方依序排到負次方，也就是 ``a0 y[n] = b0 x[n] + b1 x[n-1] … - a1 y[n-1] …``。
    不穩定的濾波器也可以建立，但不能計算頻率響應或濾波。
    """
    rate = _sample_rate(sample_rate)
    b, a = (_coefficients(n, c) for n, c in (("分子", numerator), ("分母", denominator)))
    if a[0] == 0:
        raise FilterError("分母的第一個係數是 0，不能計算目前的輸出", fix="移除開頭的 0")
    if not b.any():
        raise FilterError("分子全部是 0", fix="至少填入一個不是 0 的係數")
    with np.errstate(all="ignore"):
        b, a = b / a[0], a / a[0]
    if not (np.isfinite(b).all() and np.isfinite(a).all()):
        raise FilterError("係數的大小相差太多，無法計算", fix="檢查分母的第一個係數")
    size = max(len(b), len(a))
    zeros = np.roots(np.pad(b, (0, size - len(b))))  # roots 會移除開頭的 0，也就是純粹的延遲
    poles = np.roots(np.pad(a, (0, size - len(a))))
    result = Filter(
        rate,
        _frozen(b),
        _frozen(a),
        None,
        _frozen(zeros),
        _frozen(poles),
        float(b[np.flatnonzero(b)[0]]),
        (),
        f"自訂的係數，{size - 1} 階",
    )
    if result.stable:
        return result
    note = f"濾波器不穩定：最大的極點大小是 {result.pole_radius:.6g}，必須小於 1"
    return replace(result, notes=(note,))


def _lowest_order(
    design: Callable[[int], tuple[Any, Any, float]],
    stops: tuple[float, ...],
    attenuation: float,
    rate: float,
) -> int:
    # 這三種濾波器在截止頻率之外都單調衰減，因此只需要檢查阻帶的界限。
    w = 2 * np.pi * np.array(stops) / rate
    reached = 0.0
    for n in range(1, MAX_ORDER + 1):
        worst = float(_magnitude_of(*design(n), w).max())
        reached = math.inf if worst == 0 else -20 * math.log10(worst)
        if reached >= attenuation * (1 - 1e-12):
            return n
    raise FilterError(
        f"{MAX_ORDER} 階仍只衰減 {reached:.4g} dB，不到要求的 {attenuation:g} dB",
        fix="拉開截止頻率與阻帶的距離、降低衰減的要求，或改用衰減較快的 Family.CHEBYSHEV",
    )


def _reached(
    coefficients: np.ndarray, band: Band, edges: tuple[float, ...], width: float, rate: float
) -> float:
    """過渡帶之外，和理想倍率（0 或 1）的最大差距，以衰減的 dB 表示。"""
    size = 1 << (16 * len(coefficients) - 1).bit_length()
    hertz = np.arange(size // 2 + 1) * rate / size
    magnitude = np.abs(np.fft.rfft(coefficients, size))
    limits = [e + side * width / 2 for e in edges for side in (-1, 1)]
    hertz = np.append(hertz, limits)
    magnitude = np.append(
        magnitude, np.abs(_evaluate(coefficients, 2 * np.pi * np.array(limits) / rate))
    )
    keep = band in (Band.LOWPASS, Band.BANDSTOP)
    worst = 0.0
    for low, high in zip([0.0, *limits[1::2]], [*limits[::2], rate / 2], strict=True):
        inside = magnitude[(hertz >= low) & (hertz <= high)]
        worst = max(worst, float(np.abs(inside - keep).max()))
        keep = not keep
    return -20 * math.log10(worst)


# --- 輸入 ---


def _frozen(values: Any) -> np.ndarray:
    result = np.array(values)
    result.flags.writeable = False
    return result


def _describe(edges: tuple[float, ...]) -> str:
    return "截止頻率 " + " 與 ".join(f"{e:.6g}" for e in edges) + " Hz"


def _check_choice(value: Any, kind: type[enum.Enum], name: str) -> None:
    if not isinstance(value, kind):
        options = "、".join(f"{kind.__name__}.{m.name}（{m.value}）" for m in kind)
        raise FilterError(f"沒有{name} {value!r}", fix=f"使用 {options}")


def _hertz(name: str, value: Any) -> np.ndarray:
    """換算成 Hz；沒有單位的數字就是 Hz。角頻率除以 2π。"""
    unit: str | None = None
    if isinstance(value, Variable):
        value, unit = value.values, value.unit
    elif isinstance(value, Quantity):
        value, unit = value.value, value.unit
    try:
        numbers = np.asarray(value)
    except ValueError:
        numbers = np.asarray(None)
    if numbers.dtype.kind not in "iuf":
        raise FilterError(f"{name}不是實數", fix="使用以 Hz 為單位的數字，或 Quantity")
    numbers = numbers.astype(np.float64)
    if unit is not None:
        try:
            factor = conversion(unit, "Hz").factor
        except UnitError:
            try:
                factor = conversion(unit, "rad/s").factor / (2 * np.pi)
            except UnitError as error:
                raise FilterError(
                    f"{name}的單位「{unit}」不是頻率", fix="使用 Hz 或 rad/s"
                ) from error
        numbers = numbers * factor
    if not np.isfinite(numbers).all():
        raise FilterError(f"{name}含有 NaN 或無限大", fix="填入有限的數字")
    return numbers


def _one_frequency(name: str, value: Any) -> float:
    number = _hertz(name, value)
    if number.ndim:
        raise FilterError(f"{name}不是一個數字", fix="只填入一個頻率")
    return float(number)


def _sample_rate(value: Frequency) -> float:
    rate = _one_frequency("取樣率", value)
    if rate <= 0:
        raise FilterError(f"取樣率 {rate:g} Hz 不合規定", fix="使用大於 0 的頻率")
    return rate


def _edges(name: str, band: Band, value: Any, rate: float) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        given = [_one_frequency(name, v) for v in value]
    else:
        given = np.atleast_1d(_hertz(name, value)).ravel().tolist()
    count = 2 if band in (Band.BANDPASS, Band.BANDSTOP) else 1
    if len(given) != count:
        raise FilterError(
            f"{band.value}需要 {count} 個{name}，但有 {len(given)} 個",
            fix="依序填入低與高兩個頻率" if count == 2 else "只填入一個頻率",
        )
    for hertz in given:
        if not 0 < hertz < rate / 2:
            raise FilterError(
                f"{name} {hertz:.6g} Hz 不在 0 到取樣率的一半（{rate / 2:.6g} Hz）之間",
                fix="降低頻率，或以較高的取樣率量測",
            )
    if count == 2 and given[0] >= given[1]:
        raise FilterError(f"{name}的順序不對，或兩者相同", fix="依序填入低與高兩個頻率")
    return tuple(given)


def _check_order(band: Band, edges: tuple[float, ...], stops: tuple[float, ...]) -> None:
    outside = band in (Band.LOWPASS, Band.BANDPASS)  # 阻帶在截止頻率的外側
    right = {
        Band.LOWPASS: lambda: stops[0] > edges[0],
        Band.HIGHPASS: lambda: stops[0] < edges[0],
        Band.BANDPASS: lambda: stops[0] < edges[0] and stops[1] > edges[1],
        Band.BANDSTOP: lambda: stops[0] > edges[0] and stops[1] < edges[1],
    }[band]()
    if right:
        return
    if len(edges) == 1:
        where = "高於" if outside else "低於"
        reason = f"{band.value}的阻帶頻率必須{where}截止頻率"
    else:
        where = "外側" if outside else "內側"
        reason = f"{band.value}的兩個阻帶頻率必須在截止頻率的{where}"
    raise FilterError(reason, fix="修正 stopband 或 cutoff")


def _number(name: str, value: Any, low: float, high: float, unit: str) -> float:
    real = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not real or not low <= value <= high:
        raise FilterError(f"{name} {value!r} 不合規定", fix=f"使用 {low:g} 到 {high:g} {unit}")
    return float(value)


def _whole(name: str, value: Any, low: int, high: int) -> int:
    whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not whole or not low <= value <= high:
        raise FilterError(f"{name} {value!r} 不合規定", fix=f"使用 {low} 到 {high:,} 的整數")
    return int(value)


def _coefficients(name: str, value: Any) -> np.ndarray:
    try:
        array = np.asarray(value)
    except ValueError:
        array = np.asarray(None)
    if array.dtype.kind not in "iuf" or array.ndim != 1 or not array.size:
        raise FilterError(f"{name}不是一列實數", fix="由 z 的 0 次方依序填入係數")
    if array.size > MAX_COEFFICIENTS:
        raise FilterError(
            f"{name}有 {array.size} 個係數，超過 {MAX_COEFFICIENTS} 個", fix="拆成幾個低階的濾波器"
        )
    if not np.isfinite(array).all():
        raise FilterError(f"{name}含有 NaN 或無限大", fix="填入有限的數字")
    return array.astype(np.float64)
