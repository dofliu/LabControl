"""頻譜分析：振幅頻譜、功率頻譜密度、找出弦波成分，以及 RMS 與峰值。

只接受間隔固定的時間序列，頻率以 Hz 表示。取樣時已經混入的高頻無法分辨，須在取樣之前濾除。
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, stats

from labcontrol.analysis.sampling import hertz_of, sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature, combined_unit

MAX_TONES = 20
_MIN_SEGMENT = 8  # 每一段的最少筆數；再少時，窗的主瓣會涵蓋全部的頻率
_NEAR = 3  # 和一個成分相差在這麼多格以內時不能分辨；成分也至少要有這麼多個週期
_REACH = 0.8  # 弦波的頻率和最大的格點最多相差半格，另外留一些受其他成分影響的餘地
_BLOCK = 128  # 估計雜訊大小時，每一段頻率的格數
_FALSE_ALARM = 0.01  # 只有雜訊時，誤認為有弦波的機率
_TRIALS = 3  # 頻率可以在格點之間移動，使最大值變大，相當於格數變成這麼多倍
_ROUNDING = 1e-9  # 比最大的成分小這麼多時，和捨入誤差無法分辨
_UNSTEADY = 0.02  # 成分附近剩下的部分超過振幅的這個比例時提醒


class SpectrumError(LabControlError):
    """資料不能用來計算頻譜，或設定不合規定。"""


class Window(enum.Enum):
    """計算前乘上的窗，使頭尾平順地降到 0，減少頻率不在格點上時擴散到其他頻率的量。"""

    RECTANGULAR = "矩形"  # 不加窗：頻率剛好在格點上時最準確，否則擴散最多
    HANN = "Hann"
    HAMMING = "Hamming"
    BLACKMAN = "Blackman"
    FLATTOP = "平頂"  # 振幅最準確，但分辨不同頻率的能力最差


class Trend(enum.Enum):
    """計算之前先移除的部分，否則會擴散而蓋住低頻的成分。"""

    NONE = "不移除"
    MEAN = "平均值"
    LINEAR = "直線的趨勢"


# 窗是餘弦的和：a0 - a1 cos x + a2 cos 2x - …。平頂窗的係數和 SciPy 相同。
_TERMS = {
    Window.RECTANGULAR: (1.0,),
    Window.HANN: (0.5, 0.5),
    Window.HAMMING: (0.54, 0.46),
    Window.BLACKMAN: (0.42, 0.5, 0.08),
    Window.FLATTOP: (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
}


@dataclass(frozen=True, eq=False)
class Amplitudes:
    """振幅頻譜，``amplitude`` 與 ``phase`` 的各筆對應 ``frequency`` 的各個頻率。

    ``amplitude`` 是弦波的峰值，不是 RMS 或峰對峰值。``phase`` 以第一筆的時刻為準，
    ``A cos(2πf t + phase)``；振幅只剩捨入誤差時是 NaN。``spacing`` 是相鄰頻率的間隔。
    """

    frequency: Variable
    amplitude: Variable
    phase: Variable
    spacing: float


@dataclass(frozen=True, eq=False)
class Density:
    """單邊的功率頻譜密度：對頻率積分得到方均值，也就是 RMS 的平方。

    ``interval`` 是 95% 信賴區間的（下限，上限）倍率：真正的密度約在 ``density`` 乘上兩者之間，
    前提是訊號是特性不隨時間改變的隨機雜訊。不適用於 0 Hz 與取樣率的一半附近。
    """

    frequency: Variable
    density: Variable
    spacing: float
    segments: int
    interval: tuple[float, float]
    sample_rate: float
    source: Variable

    def rms(self, low: Any = 0.0, high: Any = None) -> Variable:
        """``low`` 到 ``high`` 之間各成分合計的 RMS；沒有指定 ``high`` 時到取樣率的一半。

        每個頻率的功率平均分布在它左右各半格的範圍；界限離成分太近時，擴散到界限外的部分不計入。
        """
        top = self.sample_rate / 2
        start = _frequency("下限", low)
        end = top if high is None else _frequency("上限", high)
        if not 0 <= start < end <= top * (1 + 1e-12):
            raise SpectrumError(
                f"範圍 {start:.6g} 到 {end:.6g} Hz 不合規定",
                fix=f"上限必須大於下限，且兩者都在 0 到 {top:.6g} Hz 之間",
            )
        hertz = self.frequency.values
        edges = np.concatenate([[0.0], (hertz[1:] + hertz[:-1]) / 2, [top]])
        left, right = edges[:-1], edges[1:]
        inside = np.clip(np.minimum(right, end) - np.maximum(left, start), 0, None)
        share = inside / (right - left)
        power = np.tensordot(share, self.density.values, axes=1) * self.spacing
        return _like(self.source, "RMS", np.sqrt(power))


@dataclass(frozen=True, eq=False)
class Tones:
    """訊號中的弦波 ``amplitude cos(2πf t + phase)``，依振幅由大到小；t 由第一筆的時刻開始。

    三個變數的筆數相同，沒有找到時都是 0 筆。
    """

    frequency: Variable
    amplitude: Variable
    phase: Variable
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Levels:
    """訊號的大小。``deviation`` 是標準差，也就是減去平均值之後的 RMS。

    ``peak`` 是絕對值的最大值，``crest`` 是峰值因數（``peak`` 除以 ``rms``），全部是 0 時為 NaN。
    絕對溫度的零點是任意的，因此這時 ``rms``、``peak`` 與 ``crest`` 是 None。
    """

    mean: Variable
    deviation: Variable
    peak_to_peak: Variable
    rms: Variable | None
    peak: Variable | None
    crest: Variable | None


def amplitude_spectrum(
    variable: Variable, window: Window = Window.HANN, *, remove: Trend = Trend.MEAN
) -> Amplitudes:
    """以 FFT 計算各頻率的振幅，已修正窗對振幅的影響。向量的每個元素各自計算。

    頻率不在格點上時，最近的格點仍會偏低，最多偏低多少由窗決定；要得到準確的頻率與振幅時使用
    ``find_tones``。
    """
    _check_choice(window, Window, "窗")
    rate, values = _prepared(variable, remove)
    count = len(values)
    shape = _window(window, count)
    lines = np.fft.rfft(_across(shape, values) * values, axis=0) / shape.sum()
    size = np.abs(lines) * _across(_sides(count), values)
    _check_finite(variable, size)
    # 平均值已經移除時，全部的值相同也會剩下捨入誤差，因此和原本的大小比較。
    rounding = _ROUNDING * np.abs(variable.values).max(axis=0)
    phase = np.where(size > rounding, np.degrees(np.angle(lines)), np.nan)
    return Amplitudes(
        _frequencies(count, rate),
        _like(variable, "振幅", size),
        Variable("相位", phase, "deg"),
        rate / count,
    )


def power_density(
    variable: Variable,
    window: Window = Window.HANN,
    *,
    segments: int = 8,
    remove: Trend = Trend.MEAN,
) -> Density:
    """以 Welch 的方法計算功率頻譜密度：分成重疊一半的幾段，各自計算後平均。

    ``segments`` 是段數：愈多則雜訊的起伏愈小，但頻率的間隔愈大。1 表示不分段。
    """
    _check_choice(window, Window, "窗")
    if not isinstance(segments, (int, np.integer)) or isinstance(segments, bool) or segments < 1:
        raise SpectrumError(f"段數 {segments!r} 不合規定", fix="使用 1 以上的整數")
    rate, values = _prepared(variable, remove)
    length = 2 * len(values) // (int(segments) + 1)
    if length < _MIN_SEGMENT:
        most = max(2 * len(values) // _MIN_SEGMENT - 1, 1)
        raise SpectrumError(
            f"分成 {segments} 段時每段只有 {length} 筆，至少需要 {_MIN_SEGMENT} 筆",
            fix=f"把段數減少到 {most} 以下，或增加資料",
        )
    shape = _window(window, length)
    hop = length // 2 if segments > 1 else length
    sides = _across(_sides(length), values)
    power = np.zeros((length // 2 + 1, *values.shape[1:]))
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(int(segments)):
            part = values[i * hop : i * hop + length]
            power += sides * np.abs(np.fft.rfft(_across(shape, part) * part, axis=0)) ** 2
    power /= segments * rate * (shape**2).sum()
    _check_finite(variable, power)
    unit = None if variable.unit is None else combined_unit((variable.unit, 2), ("Hz", -1))
    # 相鄰兩段共用一半的資料，因此不是完全獨立，有效的自由度比段數的兩倍少。
    shared = float((shape[hop:] * shape[: length - hop]).sum() / (shape**2).sum()) ** 2
    freedom = 2 * segments / (1 + 2 * (1 - 1 / segments) * shared)
    low, high = (freedom / stats.chi2.ppf(p, freedom) for p in (0.975, 0.025))
    return Density(
        _frequencies(length, rate),
        Variable("功率頻譜密度", power, unit),
        rate / length,
        int(segments),
        (float(low), float(high)),
        rate,
        variable,
    )


def find_tones(variable: Variable, count: int = 5, *, remove: Trend = Trend.MEAN) -> Tones:
    """找出最多 ``count`` 個弦波，得到頻率、振幅與相位；頻率不受 FFT 的間隔限制。

    由最大的開始，每加入一個就一起重新計算全部的成分，因此其他成分擴散過來的部分不會被當成弦波。
    和附近頻率的雜訊無法分辨的不列入。頻率或振幅隨時間改變時，結果只是近似，寫在 ``notes``。
    """
    if (
        not isinstance(count, (int, np.integer))
        or isinstance(count, bool)
        or not 1 <= count <= MAX_TONES
    ):
        raise SpectrumError(f"個數 {count!r} 不合規定", fix=f"使用 1 到 {MAX_TONES} 的整數")
    rate, values = _prepared(variable, remove)
    if values.ndim > 1:
        raise SpectrumError(f"「{variable.name}」是向量", fix="選擇其中一個元素，另外建立變數")
    size = len(values)
    needed = 4 * (2 * _NEAR + 1) * (int(count) + 1)  # 扣除成分附近的格點後，至少留下一半估計雜訊
    if size < needed:
        raise SpectrumError(
            f"「{variable.name}」只有 {size} 筆，尋找 {count} 個弦波至少需要 {needed} 筆",
            fix="減少個數，或增加資料",
        )
    scale = float(np.abs(values).max())
    if scale <= _ROUNDING * float(np.abs(variable.values).max()):  # 固定的值，只剩捨入誤差
        return _tones(variable, np.empty(0), np.empty(0, complex), rate / size, ())
    # 移除的平均值與趨勢含有弦波的一部分，因此和弦波一起重新估計。
    slow = [np.ones(size)] + [np.linspace(-1, 1, size)] * (remove is Trend.LINEAR)
    fit = _Fit(values / scale, slow)

    floor = _ROUNDING * float(np.abs(fit.lines).max())
    peaks = np.empty(0, int)
    rest = np.abs(fit.lines)
    for _ in range(int(count) + 1):  # 多找一個，才知道是否還有沒列出的成分
        left = np.where(_allowed(peaks, rest), rest, 0)
        largest = int(left.argmax())
        if left[largest] <= floor:
            break
        peaks = np.append(peaks, largest)
        rest = fit.solve(peaks, 1e-4)[2]
    # 找齊之後才判斷：一開始時，其他成分的擴散也會被當成雜訊。
    while True:
        places, weights, rest = fit.solve(peaks, 1e-13)
        limit = np.maximum(_noise_limit(rest, peaks), floor)
        clear = np.abs(weights) / 2 > limit[peaks]
        if clear.all():
            break
        peaks = peaks[clear]

    notes = []
    order = np.argsort(-np.abs(weights), kind="stable")
    if len(order) > count:
        notes.append(f"還有其他較小的成分沒有列出；目前只列出最大的 {count} 個")
    order = order[: int(count)]
    for i in order:
        near = _around(peaks[i], len(rest))
        if (rest[near] > np.maximum(_UNSTEADY * abs(weights[i]) / 2, limit[near])).any():
            notes.append(
                f"{places[i] * rate / size:.6g} Hz 附近還有其他變化：可能有頻率很接近的成分，"
                "或頻率、振幅隨時間改變，因此這個結果只是近似"
            )
    ends = np.r_[0:_NEAR, len(rest) - _NEAR : len(rest)]
    if (rest[ends] > limit[ends]).any():
        notes.append(
            f"低於 {_NEAR * rate / size:.4g} Hz 或接近取樣率的一半處還有變化，"
            "資料太短，無法分辨是不是弦波"
        )
    return _tones(variable, places[order], weights[order] * scale, rate / size, tuple(notes))


def levels(variable: Variable) -> Levels:
    """平均值、標準差、RMS、峰值、峰對峰值與峰值因數。向量與矩陣的每個元素各自計算。

    週期性的訊號應包含整數個週期或許多週期，否則平均值與 RMS 會隨擷取的範圍改變。
    """
    _, values = _checked(variable)
    absolute = variable.temperature is Temperature.ABSOLUTE
    with np.errstate(over="ignore", invalid="ignore"):
        mean = values.mean(axis=0)
        deviation = np.sqrt(((values - mean) ** 2).mean(axis=0))
        rms = np.sqrt((values**2).mean(axis=0))
        spread = values.max(axis=0) - values.min(axis=0)
    _check_finite(variable, np.stack([mean, deviation, rms, spread]))
    peak = np.abs(values).max(axis=0)
    crest = np.divide(peak, rms, out=np.full_like(peak, np.nan), where=rms > 0)
    return Levels(
        Variable(_named(variable, "平均"), mean, variable.unit, temperature=variable.temperature),
        _like(variable, "標準差", deviation),
        _like(variable, "峰對峰", spread),
        None if absolute else _like(variable, "RMS", rms),
        None if absolute else _like(variable, "峰值", peak),
        None if absolute else Variable(_named(variable, "峰值因數"), crest, "1"),
    )


# --- 弦波的計算 ---


def _leak(offset: np.ndarray, size: int) -> np.ndarray:
    """頻率和格點相差 ``offset`` 格、振幅是 1 的複數弦波，加上 Hann 窗後在該格點的值。"""
    x = offset[..., None] + np.array([0.0, -1.0, 1.0])
    x -= size * np.round(x / size)
    bare = np.exp(-1j * np.pi * x * (size - 1) / size) * np.sinc(x) / np.sinc(x / size)
    return np.asarray(bare @ np.array([1.0, -0.5, -0.5]))


class _Fit:
    """以最小平方估計弦波的位置（單位是格）與振幅，``slow`` 是另外一起估計的固定值與趨勢。"""

    def __init__(self, values: np.ndarray, slow: list[np.ndarray]) -> None:
        self._values = values
        self._slow = slow
        self._shape = _window(Window.HANN, len(values))
        self.lines = self._spectrum(values)
        self._slow_lines = np.stack([self._spectrum(s) for s in slow], axis=1)

    def _spectrum(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(np.fft.rfft(self._shape * values)) / self._shape.sum()

    def solve(
        self, peaks: np.ndarray, tolerance: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """傳回位置、複數振幅，以及扣除之後剩下的頻譜的大小。

        只使用各峰值附近的格點。位置限制在各自的峰值附近：兩個成分太接近時，
        振幅會變得很大而互相抵銷。
        """
        size, height = len(self._values), len(self.lines)
        bins = np.unique(np.concatenate([np.arange(_NEAR), *(_around(p, height) for p in peaks)]))
        seen = np.concatenate([self.lines[bins].real, self.lines[bins].imag])
        largest = np.abs(seen).max()

        def linear(places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            above = _leak(bins[:, None] - places, size) / 2
            below = _leak(bins[:, None] + places, size) / 2  # 負頻率的部分
            columns = np.hstack([self._slow_lines[bins], above + below, 1j * (above - below)])
            columns = np.vstack([columns.real, columns.imag])
            found = np.linalg.lstsq(columns, seen)[0]
            return found, (columns @ found - seen) / largest

        places = peaks.astype(float)
        if len(peaks):
            places = optimize.least_squares(
                lambda where: linear(where)[1],
                places,
                bounds=(places - _REACH, places + _REACH),
                xtol=tolerance,
                ftol=tolerance,
                gtol=tolerance,
                max_nfev=30,
            ).x
        steady, cosine, sine = np.split(
            linear(places)[0], [len(self._slow), len(self._slow) + len(places)]
        )
        weights = cosine + 1j * sine
        rest = self._values - sum(a * s for a, s in zip(steady, self._slow, strict=True))
        turn = 2 * np.pi * np.arange(size) / size
        for place, weight in zip(places, weights, strict=True):
            rest = rest - abs(weight) * np.cos(place * turn + np.angle(weight))
        return places, weights, np.abs(self._spectrum(rest))


def _around(peak: int, height: int) -> np.ndarray:
    return np.arange(max(peak - _NEAR, 0), min(peak + _NEAR + 1, height))


def _allowed(peaks: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """可以加入新成分的格點：局部的最大值，且離兩端與既有的成分夠遠。

    不是局部的最大值時，只是附近某個成分沒有扣除乾淨的部分。
    """
    result = np.zeros(len(rest), bool)
    result[1:-1] = (rest[1:-1] >= rest[:-2]) & (rest[1:-1] >= rest[2:])
    result[:_NEAR] = result[-_NEAR:] = False
    for peak in peaks:
        result[_around(peak, len(rest))] = False
    return result


def _noise_limit(rest: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """各格點在只有雜訊時幾乎不會超過的大小，由附近一段頻率的中位數估計。

    雜訊的功率是指數分布，中位數是平均的 ln 2 倍，不受少數的大值影響。估計的平均也有誤差，
    以相同變異數的 gamma 分布計入，否則格數多時會有許多誤判。
    """
    free = np.ones(len(rest), bool)
    free[:_NEAR] = free[-_NEAR:] = False
    for peak in peaks:
        free[_around(peak, len(rest))] = False
    places = np.flatnonzero(free)
    blocks = np.array_split(places, max(len(places) // _BLOCK, 1))
    mean = np.array([np.median(rest[b] ** 2) for b in blocks]) / math.log(2)
    # Hann 窗使相鄰格點的功率相關（4/9 與 1/36），獨立的格數約是 1/1.94。
    variance = (1 + 2 * (4 / 9 + 1 / 36)) / math.log(2) ** 2 / min(len(b) for b in blocks)
    chance = math.log(_TRIALS * len(rest) / _FALSE_ALARM)
    middle = [b.mean() for b in blocks]
    usual = np.interp(np.arange(len(rest)), middle, mean)
    return np.asarray(np.sqrt(usual * math.expm1(chance * variance) / variance))


def _tones(
    variable: Variable, places: np.ndarray, weights: np.ndarray, spacing: float, notes: Any
) -> Tones:
    return Tones(
        Variable("頻率", places * spacing, "Hz"),
        _like(variable, "振幅", np.abs(weights)),
        Variable("相位", np.degrees(np.angle(weights)), "deg"),
        notes,
    )


# --- 輸入與輸出 ---


def _checked(variable: Variable) -> tuple[float, np.ndarray]:
    if variable.values.dtype != np.float64:
        raise SpectrumError(f"「{variable.name}」不是實數", fix="選擇數值的變數")
    rate = sampling_rate(variable)
    values = variable.values
    if not values.size:
        raise SpectrumError(f"「{variable.name}」沒有任何元素", fix="選擇有資料的變數")
    bad = np.flatnonzero(~np.isfinite(values).reshape(len(values), -1).all(axis=1))
    if len(bad):
        raise SpectrumError(
            f"「{variable.name}」有 {len(bad)} 筆含有 NaN 或無限大，第一個是第 {bad[0] + 1} 筆",
            fix="缺值先以「時間整理」（resample）換成固定的間隔，由前後的資料內插",
        )
    return rate, values


def _prepared(variable: Variable, remove: Trend) -> tuple[float, np.ndarray]:
    """取樣率，以及移除平均值或趨勢後的值。"""
    _check_choice(remove, Trend, "移除的方式")
    rate, values = _checked(variable)
    if values.ndim > 2:
        raise SpectrumError(f"「{variable.name}」是矩陣", fix="選擇其中一列，另外建立變數")
    if len(values) < _MIN_SEGMENT:
        raise SpectrumError(
            f"「{variable.name}」只有 {len(values)} 筆，至少需要 {_MIN_SEGMENT} 筆", fix="增加資料"
        )
    if remove is Trend.NONE:
        if variable.temperature is Temperature.ABSOLUTE:
            raise SpectrumError(
                f"「{variable.name}」是溫度，沒有移除平均值時，結果會隨單位改變",
                fix="改成移除平均值（Trend.MEAN）或直線的趨勢（Trend.LINEAR）",
            )
        return rate, values
    with np.errstate(over="ignore", invalid="ignore"):
        values = values - values.mean(axis=0)
        if remove is Trend.LINEAR:
            ramp = np.linspace(-1, 1, len(values))
            slope = np.tensordot(ramp, values, axes=1) / (ramp @ ramp)
            values = values - np.multiply.outer(ramp, slope)
    _check_finite(variable, values)
    return rate, values


def _window(window: Window, size: int) -> np.ndarray:
    # 週期性的窗（不重複最後一點），使頻率在格點上時不會擴散到主瓣之外。
    angle = 2 * np.pi * np.arange(size) / size
    terms = ((-1) ** k * a * np.cos(k * angle) for k, a in enumerate(_TERMS[window]))
    return np.asarray(sum(terms))


def _sides(size: int) -> np.ndarray:
    """正負頻率合併成單邊的倍數；0 Hz 與取樣率的一半只有一個，不加倍。"""
    result = np.full(size // 2 + 1, 2.0)
    result[0] = 1
    if size % 2 == 0:
        result[-1] = 1
    return result


def _across(column: np.ndarray, values: np.ndarray) -> np.ndarray:
    return column.reshape(-1, *[1] * (values.ndim - 1))


def _frequencies(size: int, rate: float) -> Variable:
    return Variable("頻率", np.arange(size // 2 + 1) * rate / size, "Hz")


def _frequency(name: str, value: Any) -> float:
    number = hertz_of(name, value, SpectrumError)
    if number.ndim:
        raise SpectrumError(f"{name}不是一個數字", fix="只填入一個頻率")
    return float(number)


def _named(variable: Variable, what: str) -> str:
    return f"{variable.name}_{what}"


def _like(variable: Variable, what: str, values: np.ndarray) -> Variable:
    """和 ``variable`` 相同單位的變化量；溫度的振幅與標準差是溫差。"""
    temperature = None if variable.temperature is None else Temperature.DIFFERENCE
    return Variable(_named(variable, what), values, variable.unit, temperature=temperature)


def _check_finite(variable: Variable, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise SpectrumError(f"「{variable.name}」的數值太大，無法計算", fix="換算成較大的單位")


def _check_choice(value: Any, kind: type[enum.Enum], name: str) -> None:
    if not isinstance(value, kind):
        options = "、".join(f"{kind.__name__}.{m.name}（{m.value}）" for m in kind)
        raise SpectrumError(f"沒有{name} {value!r}", fix=f"使用 {options}")
