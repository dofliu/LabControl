"""系統識別：由輸入與輸出的時間序列估計離散的線性系統，並說明結果有多可靠。

輸出是系統的響應加上量測的雜訊（輸出誤差模型）：雜訊不經過系統，因此只有量測雜訊時沒有偏差。
先以子空間法求起點，再使模擬和量測的誤差平方和最小；一開始的狀態與固定的偏移一起估計。

不確定度的前提：階數足夠、輸入準確而且和雜訊無關，各次與各輸出的雜訊互相獨立。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg
import scipy.signal
import scipy.stats

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.fitting import aligned
from labcontrol.analysis.interconnection import series
from labcontrol.analysis.linear import EPSILON
from labcontrol.analysis.quantities import Value, scalar
from labcontrol.analysis.sampling import sampling_rate
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    _frozen,
    _written,
    state_space,
    transfer_function,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature

MAX_STATES = 10  # 更高階時，一般的量測資料不足以決定全部的極點
_MOST = 40_000_000  # 靈敏度矩陣的元素個數上限，約 320 MB
_LOST = 1e-12  # 奇異值和最大值相比低於這個比例時，資料不能決定該方向
_VAGUE = 0.5  # 極點的標準差超過它和 z = 1 的距離的這個比例時，視為不能確定
_RARE = 1e-3  # 殘差的檢定：正確的模型被誤判的機率
_NONE = 1e-7  # 輸入的一種變化和最大的相比，低於這個比例時視為沒有
_WEAK = 0.01  # 低於這個比例時提醒，可能只是輸入的雜訊

type Series = Variable | Sequence[Variable]


class IdentificationError(LabControlError):
    """資料不能用於識別，或不足以決定系統。"""


@dataclass(frozen=True)
class EstimatedPole:
    """一個極點與它的標準差，實部與虛部分開列出。

    ``equivalent`` 是相同衰減的連續極點（rad/s）；極點在 0 時沒有對應的值，是 NaN。
    """

    pole: complex
    real_deviation: float
    imag_deviation: float
    equivalent: complex
    equivalent_real_deviation: float
    equivalent_imag_deviation: float


@dataclass(frozen=True, eq=False)
class Validation:
    """模型的模擬和量測比較的結果，每個輸出一項。

    模擬只使用輸入；一開始的狀態與固定的偏移由這組資料估計。``residual`` 是量測減去模擬。
    ``fit`` 是符合的百分比：100 是完全相同，0 和固定不變的平均值一樣，可以是負值。
    """

    simulated: tuple[Variable, ...]
    residual: tuple[Variable, ...]
    residual_std: tuple[float, ...]
    fit: tuple[float, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Identification(Validation):
    """識別的結果。係數使用各變數原本的單位；標準差都是一倍標準差。

    ``system`` 是離散系統，不含延遲；``delay`` 是另外指定的延遲（秒）。
    ``numerator_deviation`` 與 ``denominator_deviation`` 是係數的標準差，和 ``system`` 的
    ``numerator`` 與 ``denominator`` 對應；識別狀態空間時是 None，因為矩陣有無限多種寫法。
    ``offset`` 是輸入為 0 時各輸出的值，沒有估計時是 0。
    ``criterion`` 是貝氏資訊準則（BIC），用來比較同一組資料的不同階數，較小的較適合。
    """

    system: LinearSystem
    delay: float
    numerator_deviation: np.ndarray | None
    denominator_deviation: np.ndarray | None
    poles: tuple[EstimatedPole, ...]
    steady_gain: np.ndarray
    steady_gain_deviation: np.ndarray
    offset: tuple[float, ...]
    criterion: float
    _state: LinearSystem = field(repr=False)
    _half: np.ndarray = field(repr=False)
    _lost: np.ndarray = field(repr=False)
    _inputs: tuple[Variable, ...] = field(repr=False)
    _offset: bool = field(repr=False)

    @property
    def delayed_system(self) -> LinearSystem:
        """包含延遲的離散系統，每個取樣週期的延遲增加一個在 0 的極點。"""
        period = self.system.sample_time
        assert period is not None
        count = round(self.delay / period)
        if not count:
            return self.system
        return series(transfer_function([1], [1] + [0] * count, period), self.system)

    def frequency_response(self, frequencies: Any) -> tuple[np.ndarray, np.ndarray]:
        """各頻率（rad/s）的響應與標準差，不含延遲；最後兩個維度是輸出與輸入。

        標準差是複數誤差的均方根，和響應的大小相比就是相對的誤差。
        """
        w = np.asarray(frequencies)
        period = self.system.sample_time
        assert period is not None
        if w.dtype.kind not in "iuf" or not np.isfinite(w).all():
            raise IdentificationError("頻率不是有限的實數", fix="使用以 rad/s 為單位的數字")
        if (np.abs(w) > math.pi / period * (1 + 1e-9)).any():
            raise IdentificationError(
                f"頻率超過取樣頻率的一半 {math.pi / period:.6g} rad/s", fix="降低頻率"
            )
        points = np.exp(1j * w.astype(float) * period)
        errors = [
            _deviation(_response_slope(self._state, z), self._half, self._lost)
            for z in points.ravel()
        ]
        size = (*w.shape, *self.system.d.shape)
        return self._state.evaluate(points), np.reshape([np.hypot(*e) for e in errors], size)

    def continuous(self) -> LinearSystem:
        """輸入在兩次取樣之間保持不變時，在取樣時刻輸出相同的連續系統，不含延遲。"""
        system, period = self._state, self.system.sample_time
        assert period is not None
        poles = np.linalg.eigvals(system.a)
        wrong = poles[(poles.real <= 0) & (np.abs(poles.imag) <= 1e-9)]
        if len(wrong):
            raise IdentificationError(
                f"極點 {_written(complex(wrong[0]))} 是 0 或負的實數，沒有對應的連續系統",
                fix="降低階數；系統的變化比取樣快時縮短取樣間隔",
            )
        n, m = system.order, system.inputs
        whole = np.eye(n + m)
        whole[:n, :n], whole[:n, n:] = system.a, system.b
        found = np.real(scipy.linalg.logm(whole))
        if np.abs(scipy.linalg.expm(found) - whole).max() > 1e-8 * np.abs(whole).max():
            raise IdentificationError("換成連續系統時捨入誤差太大", fix="降低階數或加長取樣間隔")
        found = found / period
        return state_space(found[:n, :n], found[:n, n:], system.c, system.d)


# --- 識別 ---


def identify_transfer_function(
    output: Variable,
    input: Variable,
    poles: int,
    zeros: int | None = None,
    *,
    delay: Value = 0.0,
    offset: bool = True,
) -> Identification:
    """估計一個輸入與一個輸出的離散轉移函數。

    ``poles`` 是分母的次數，``zeros`` 是分子的次數，預設少一次，也就是輸入在下一次取樣才影響輸出。
    ``delay`` 是另外的延遲（秒），須是取樣間隔的整數倍。``offset`` 表示同時估計輸出固定的偏移。
    """
    n = _whole("極點的個數", poles, 1, MAX_STATES)
    k = n - 1 if zeros is None else _whole("零點的個數", zeros, 0, n)
    data = _Data([output], [input], delay)
    return _identified(_Polynomials(n, k, offset), data, offset)


def identify_state_space(
    outputs: Series, inputs: Series, order: int, *, feedthrough: bool = False, offset: bool = True
) -> Identification:
    """估計離散的狀態空間，可以有多個輸入與輸出，共用相同的極點。

    狀態沒有物理意義，只有由輸入到輸出的關係是確定的。``feedthrough`` 表示輸入會立刻影響輸出。
    """
    n = _whole("狀態的個數", order, 1, MAX_STATES)
    data = _Data(_listed("輸出", outputs), _listed("輸入", inputs), 0.0)
    return _identified(_Matrices(n, len(data.u), len(data.y), feedthrough, offset), data, offset)


def validate(
    model: Identification | LinearSystem, outputs: Series, inputs: Series, *, delay: Value = 0.0
) -> Validation:
    """以另一組資料檢查模型。須使用沒有參與識別的資料，才能發現階數太高或條件改變。

    也可以檢查由公式得到的 ``LinearSystem``，這時不檢查單位；連續系統以零階保持換算，
    ``delay`` 是模型沒有包含的延遲。
    """
    outs, ins = _listed("輸出", outputs), _listed("輸入", inputs)
    known, with_offset = None, True
    if isinstance(model, Identification):
        known, system, with_offset = model, model.system, model._offset
        if float(_seconds(delay)):
            raise IdentificationError("識別的結果已經包含延遲", fix="不填 delay")
        delay = model.delay
    elif isinstance(model, LinearSystem):
        system = model
    else:
        raise IdentificationError(
            f"{model!r} 不是模型", fix="使用識別的結果，或以 state_space 等函式建立的系統"
        )
    if (len(outs), len(ins)) != (system.outputs, system.inputs):
        raise IdentificationError(
            f"模型有 {system.inputs} 個輸入、{system.outputs} 個輸出，"
            f"但提供了 {len(ins)} 個輸入、{len(outs)} 個輸出",
            fix="依識別時的順序提供全部的變數",
        )
    if known is not None:
        outs = [v.matched(old) for v, old in zip(outs, known.simulated, strict=True)]
        ins = [v.matched(old) for v, old in zip(ins, known._inputs, strict=True)]
    data = _Data(outs, ins, delay)
    if system.sample_time is None:
        system = discretize(system, data.period).system
    elif abs(system.sample_time / data.period - 1) > 1e-3:
        raise IdentificationError(
            f"模型的取樣週期是 {system.sample_time:.6g} 秒，資料的間隔是 {data.period:.6g} 秒",
            fix="以「時間整理」（resample）換成相同的間隔，或使用連續的模型",
        )
    n, p = system.order, system.outputs
    if data.count * p < 2 * (n + p):
        raise IdentificationError(f"只有 {data.count} 筆資料，不足以檢查模型", fix="增加資料")
    # 模擬、一開始的狀態與偏移都是線性的關係，可以直接求解。
    base, slope = _simulate(system.a, system.b, system.c, system.d, np.zeros(n), data)
    rest = slope[:, -(n + p) :] if with_offset else slope[:, -(n + p) : -p]
    if not np.isfinite(base).all() or not np.isfinite(rest).all():
        raise IdentificationError(
            "模型不穩定，模擬的輸出超出浮點數的範圍", fix="縮短資料，或改用穩定的模型"
        )
    weight = np.repeat(1 / data.size, data.count)
    found = _least(rest * weight[:, None], (data.target - base) * weight)
    residual = (data.target - base - rest @ found).reshape(p, -1)
    deviation = np.sqrt(np.square(residual).sum(axis=1) / (data.count - len(found) / p))
    parts = _compared(data, residual, deviation)
    notes = list(parts["notes"])
    if known is not None:
        # 兩組雜訊的大小相同時，比值服從 F 分布。
        for v, new, old in zip(outs, deviation, known.residual_std, strict=True):
            limit = scipy.stats.f.isf(_RARE, data.count, len(known.residual[0].values))
            if new > old * math.sqrt(limit) and new > 1e-9 * np.abs(v.values).max():
                notes.append(
                    f"「{v.name}」的誤差是識別時的 {new / old if old else math.inf:.3g} 倍："
                    "階數可能太高，或系統與操作條件已經改變"
                )
    return Validation(**{**parts, "notes": tuple(notes)})


# --- 資料 ---


class _Data:
    """時刻一致的輸入與輸出。延遲以錯開兩者的方式處理，因此模型本身不含延遲。"""

    def __init__(self, outputs: list[Variable], inputs: list[Variable], delay: Value) -> None:
        self.outputs, self.inputs = outputs, inputs
        rate = sampling_rate(outputs[0])
        columns, _ = aligned([*outputs, *inputs])
        self.period = float(f"{1 / rate:.12g}")  # 移除時刻相減的捨入誤差
        lag = _seconds(delay)
        self.lag = round(lag / self.period)
        if lag < 0 or abs(lag / self.period - self.lag) > 1e-3:
            raise IdentificationError(
                f"延遲 {lag:.6g} 秒不是取樣間隔 {self.period:.6g} 秒的整數倍",
                fix="使用 0 或整數倍；不足一個間隔的延遲以增加一個零點表示",
            )
        self.count = len(columns[0]) - self.lag
        if self.count < 2:
            raise IdentificationError("延遲比資料的長度還長", fix="縮短延遲或增加資料")
        split = len(outputs)
        self.y = np.array([c[self.lag :] for c in columns[:split]])
        self.u = np.array([c[: self.count] for c in columns[split:]])
        self.target = self.y.ravel()
        self.size = np.std(self.y, axis=1)
        for v, spread, values in zip(outputs, self.size, self.y, strict=True):
            if spread <= 8 * EPSILON * np.abs(values).max():
                raise IdentificationError(
                    f"「{v.name}」沒有變化，不能估計系統", fix="檢查輸入是否有作用，或加大輸入"
                )

    def check_inputs(self) -> None:
        for v, values in zip(self.inputs, self.u, strict=True):
            if np.ptp(values) <= 8 * EPSILON * np.abs(values).max():
                raise IdentificationError(
                    f"「{v.name}」沒有變化，激發不足，不能分辨它的作用",
                    fix="讓輸入改變，例如多次步階、掃頻或隨機的方波",
                )

    def excitation(self, rows: int, offset: bool, limit: float) -> int:
        """輸入在連續 ``rows`` 次取樣中有幾種獨立的變化；單一頻率的弦波是 2。

        取樣很快時相鄰的值幾乎相同，因此也使用較大的間隔，取最多的一種。
        ``offset`` 表示同時估計偏移，這時固定不變的部分不算。
        """
        most = 0
        scaled = self.u / self.u.std(axis=1, keepdims=True)
        for stride in (1, 4, 16, 64, 256):
            if stride > 1 and rows * stride > self.count // 4:
                break
            table = _hankel(scaled, rows, stride)
            if offset:
                table = table - table.mean(axis=1, keepdims=True)
            s = np.linalg.svd(table @ table.T, compute_uv=False, hermitian=True)
            most = max(most, int(np.count_nonzero(s > limit**2 * s[0])))
        return most


def _simulate(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, x0: np.ndarray, data: _Data
) -> tuple[np.ndarray, np.ndarray]:
    """模擬的輸出，以及它對 A、B、C、D、起始狀態與偏移（各依列排列）的偏微分。

    輸出依序是第一個輸出的全部時刻、第二個輸出的全部時刻……。
    先把 A 化成上三角（Schur），各狀態就可以由下而上逐一以一階濾波計算，不需要逐筆的迴圈。
    """
    n, (m, count), p = len(a), data.u.shape, len(c)
    upper, basis = scipy.linalg.schur(a, output="complex")
    into, out = basis.conj().T, c @ basis

    def run(drive: np.ndarray) -> np.ndarray:
        """``drive[:, …, k]`` 直接加到時刻 k 的狀態。"""
        states = np.empty(drive.shape, complex)
        for i in range(n - 1, -1, -1):
            total = drive[i].astype(complex)
            if i < n - 1:
                above = np.tensordot(upper[i, i + 1 :], states[i + 1 :, ..., :-1], 1)
                total[..., 1:] += above
            states[i] = scipy.signal.lfilter([1.0], [1.0, -upper[i, i]], total)
        return states

    def later(signals: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((len(signals), 1)), signals[:, :-1]], axis=1)

    with np.errstate(all="ignore"):
        drive = into @ (b @ later(data.u))
        drive[:, 0] += into @ x0
        x = np.real(np.tensordot(basis, run(drive), 1))
        simulated = c @ x + d @ data.u
        slope = np.zeros((p, count, n * n + n * m + p * n + p * m + n + p))
        signals = later(np.concatenate([x, data.u]))
        at_b, at_c = n * n, n * n + n * m
        at_d = at_c + p * n
        at_x = at_d + p * m
        for i in range(n):
            found = np.real(np.tensordot(out, run(into[:, i, None, None] * signals), 1))
            slope[:, :, i * n : (i + 1) * n] = found[:, :n].transpose(0, 2, 1)
            slope[:, :, at_b + i * m : at_b + (i + 1) * m] = found[:, n:].transpose(0, 2, 1)
        start = np.zeros((n, n, count), complex)
        start[:, :, 0] = into
        slope[:, :, at_x : at_x + n] = np.real(np.tensordot(out, run(start), 1)).transpose(0, 2, 1)
        for o in range(p):
            slope[o, :, at_c + o * n : at_c + (o + 1) * n] = x.T
            slope[o, :, at_d + o * m : at_d + (o + 1) * m] = data.u.T
            slope[o, :, at_x + n + o] = 1.0
    return simulated.ravel(), slope.reshape(p * count, -1)


# --- 模型的形式 ---


class _Matrices:
    """狀態空間：參數是全部的矩陣。狀態的選擇不影響輸出，因此有 n² 個方向沒有作用。"""

    def __init__(self, n: int, m: int, p: int, feedthrough: bool, offset: bool) -> None:
        self.n, self.m, self.p = n, m, p
        sizes = [n * n, n * m, p * n, p * m, n, p]
        used = [True, True, True, bool(feedthrough), True, bool(offset)]
        self.kept = np.concatenate([np.full(s, k) for s, k in zip(sizes, used, strict=True)])
        self.ends = np.cumsum(sizes)[:-1]
        linear = np.concatenate([np.full(s, i not in (0, 2)) for i, s in enumerate(sizes)])
        self.linear = linear[self.kept]
        self.free = int(self.kept.sum()) - n * n
        self.rows = 2 * n + bool(feedthrough)
        # 分母由全部的輸出共用，每一對輸入與輸出另有自己的分子
        self.needed = n * m + math.ceil(n / p) + m * bool(feedthrough)

    def full(self, theta: np.ndarray) -> np.ndarray:
        whole = np.zeros(len(self.kept))
        whole[self.kept] = theta
        return whole

    def split(self, theta: np.ndarray) -> tuple[np.ndarray, ...]:
        a, b, c, d, x0, offset = np.split(self.full(theta), self.ends)
        n, m, p = self.n, self.m, self.p
        return (
            a.reshape(n, n), b.reshape(n, m), c.reshape(p, n), d.reshape(p, m), x0, offset
        )  # fmt: skip

    def chain(self, theta: np.ndarray) -> np.ndarray:
        """全部的矩陣元素對參數的偏微分。"""
        return np.eye(len(self.kept))[:, self.kept]

    def start(self, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        whole = np.zeros(len(self.kept))
        whole[: self.n**2] = a.ravel()
        whole[self.ends[1] : self.ends[2]] = c.ravel()
        return whole[self.kept]

    def near(self, a: np.ndarray) -> _Matrices:
        """適合計算極點接近 ``a`` 的系統的形式。"""
        return self


class _Polynomials(_Matrices):
    """轉移函數：參數依序是分母（不含第一個 1）、分子、起始狀態與偏移。

    計算時使用 ``(z - 1) / step`` 的多項式，而不是 z：取樣比系統的變化快很多時，
    z 的係數互相抵銷，只有最後幾位有效。``step`` 大約是極點和 z = 1 的距離。
    """

    def __init__(self, n: int, zeros: int, offset: bool, step: float = 1.0) -> None:
        super().__init__(n, 1, 1, True, True)
        self.zeros, self.offset, self.step = zeros, bool(offset), step
        self.linear = np.arange(n + zeros + 1 + n + self.offset) >= n
        self.free = len(self.linear)
        self.rows = self.needed = n + zeros + 1

    def polynomials(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, k = self.n, self.zeros
        return np.concatenate([np.zeros(n - k), theta[n : n + k + 1]]), theta[:n]

    def full(self, theta: np.ndarray) -> np.ndarray:
        n = self.n
        b, f = self.polynomials(theta)
        a = np.eye(n, k=1)
        a[:, 0] -= f
        a = np.eye(n) + self.step * a
        rest = theta[n + self.zeros + 1 :]
        offset = rest[n:] if self.offset else np.zeros(1)
        into = self.step * (b[1:] - b[0] * f)
        return np.concatenate([a.ravel(), into, np.eye(1, n)[0], b[:1], rest[:n], offset])

    def chain(self, theta: np.ndarray) -> np.ndarray:
        n, k = self.n, self.zeros
        b, f = self.polynomials(theta)
        at_b, _, at_d, at_x, _ = self.ends
        matrix = np.zeros((len(self.kept), len(theta)))
        for i in range(n):
            matrix[i * n, i] = -self.step
            matrix[at_b + i, i] = -self.step * b[0]
        for j in range(k + 1):
            power = n - k + j  # 在 b 的位置
            if power:
                matrix[at_b + power - 1, n + j] = self.step
            else:
                matrix[at_b : at_b + n, n + j] = -self.step * f
                matrix[at_d, n + j] = 1.0
        for i in range(n + self.offset):
            matrix[at_x + i, n + k + 1 + i] = 1.0
        return matrix

    def near(self, a: np.ndarray) -> _Polynomials:
        away = np.abs(1 - np.linalg.eigvals(a))
        step = float(np.exp(np.mean(np.log(np.clip(away, 1e-9, 2)))))
        return _Polynomials(self.n, self.zeros, self.offset, step)

    def start(self, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        theta = np.zeros(len(self.linear))
        moved = (np.linalg.eigvals(a) - 1) / self.step
        theta[: self.n] = np.real(np.poly(moved))[1:]
        return theta

    def _in_z(self, degree: int) -> np.ndarray:
        """``degree`` 次多項式換成 z 的係數，兩者都由最高次開始排列，並乘上 ``step ** n``。"""
        columns = []
        for power in range(degree, -1, -1):
            part = np.poly(np.ones(power)) * self.step ** (self.n - power)
            columns.append(np.concatenate([np.zeros(degree - power), np.atleast_1d(part)]))
        return np.column_stack(columns)

    def coefficients(self, theta: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, ...]:
        """z 的分子與分母，以及各係數誤差的平方根因子。"""
        n, k = self.n, self.zeros
        top, bottom = self._in_z(k), self._in_z(n)
        inside = slice(n, n + k + 1)
        whole = np.concatenate([[1.0], theta[:n]])
        return top @ theta[inside], bottom @ whole, top @ half[inside], bottom[:, 1:] @ half[:n]


# --- 估計 ---


def _identified(form: _Matrices, data: _Data, offset: bool) -> Identification:
    data.check_inputs()
    n, p = form.n, len(data.y)
    least = max(3 * form.free, 10 * n * p)
    if data.count * p < least:
        raise IdentificationError(
            f"只有 {data.count} 筆資料，不足以估計 {form.free} 個未知數",
            fix=f"至少使用 {math.ceil(least / p)} 筆，或降低階數",
        )
    if data.count * p * len(form.kept) > _MOST:
        raise IdentificationError(
            f"資料有 {data.count} 筆，超過這個階數可以處理的 {_MOST // (p * len(form.kept))} 筆",
            fix="以「時間整理」（resample）加長取樣間隔，或只取出一段資料",
        )
    kinds = data.excitation(form.rows, offset, _NONE)
    if kinds < form.needed:
        raise IdentificationError(
            f"激發不足，資料不能決定系統：輸入只有 {kinds} 種獨立的變化，"
            f"這個階數需要 {form.needed} 種（單一頻率的弦波是 2 種）",
            fix="讓輸入包含更多頻率，例如多次步階、掃頻或隨機的方波；"
            "有多個輸入時各自獨立改變；或降低階數",
        )
    deviation = data.size.copy()
    form, theta, cost = _best(form, _starts(data, n), data, deviation)
    for _ in range(n if len(theta) else 0):
        again = _slower(*form.split(theta)[:3:2])
        if not again:
            break
        other = _best(form, again, data, deviation)
        if not other[2] < cost * (1 - 1e-6):
            break
        form, theta, cost = other
    if not len(theta):
        raise IdentificationError(
            "找不到可以重現資料的系統", fix="檢查輸入與輸出是否對應，或降低階數"
        )
    floor = 1e-13 * np.abs(data.y).max(axis=1)  # 沒有雜訊的資料只剩捨入誤差
    freedom = data.count - form.free / p
    for _ in range(20 if p > 1 else 1):  # 各輸出的雜訊大小不同，依殘差調整比重
        residual = _residual(form, theta, data).reshape(p, -1)
        new = np.maximum(np.sqrt(np.square(residual).sum(axis=1) / freedom), floor)
        settled = np.abs(new / deviation - 1).max() < 1e-6
        deviation = new
        if settled:
            break
        # 比重只改變一點，幾步就足夠；階數太高時沒有明確的最小值，每次都算到收斂會很久
        theta = _refined(form, theta, data, deviation, 20)[0]
    return _summary(form, theta, data, deviation, offset)


def _best(
    form: _Matrices, starts: list[tuple[np.ndarray, np.ndarray]], data: _Data, deviation: np.ndarray
) -> tuple[_Matrices, np.ndarray, float]:
    """由幾個起點各走幾步，再由最好的一個算到收斂。"""
    tried = []
    for a, c in starts:
        near = form.near(a)
        theta, cost = _solved(near, near.start(a, c), data, deviation)
        if math.isfinite(cost):
            tried.append((near, theta, cost))
    if not tried:
        return form, np.zeros(0), math.inf
    tried.sort(key=lambda item: item[2])
    tried = [(f, *_refined(f, t, data, deviation, 8)) for f, t, _ in tried[:4]]
    form, theta, _ = min(tried, key=lambda item: item[2])
    return form, *_refined(form, theta, data, deviation)


def _slower(a: np.ndarray, c: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """最快的極點比最慢的快很多時，移到較慢的位置當成新的起點。

    高階的系統常以很快的極點擬合雜訊，因而少了一個實際的極點，停在不是最好的結果。
    """
    values, vectors = np.linalg.eig(a)
    away = np.abs(1 - values)
    least, most = max(float(away.min()), 1e-9), float(away.max())
    if most < 10 * least or np.linalg.cond(vectors) > 1e10:
        return []
    fastest = away > most * (1 - 1e-9)
    found = []
    for times in (1.5, 4.0):
        moved = values.astype(complex)
        moved[fastest] = 1 - times * least * (1 + 0.5j * np.sign(values[fastest].imag))
        found.append((np.real(vectors @ np.diag(moved) @ np.linalg.inv(vectors)), c))
    return found


def _residual(form: _Matrices, theta: np.ndarray, data: _Data) -> np.ndarray:
    *matrices, x0, offset = form.split(theta)
    return data.target - _simulate(*matrices, x0, data)[0] - np.repeat(offset, data.count)


def _weighted(
    form: _Matrices, theta: np.ndarray, data: _Data, deviation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """除以雜訊大小的殘差，以及模擬對各參數的偏微分。"""
    *matrices, x0, offset = form.split(theta)
    simulated, slope = _simulate(*matrices, x0, data)
    weight = np.repeat(1 / deviation, data.count)
    with np.errstate(all="ignore"):
        rest = (data.target - simulated - np.repeat(offset, data.count)) * weight
        return rest, (slope @ form.chain(theta)) * weight[:, None]


def _least(slope: np.ndarray, target: np.ndarray) -> np.ndarray:
    """最小平方；各欄先調整成相同的大小，不受單位影響。"""
    size = np.linalg.norm(slope, axis=0)
    size[size == 0] = 1.0
    return np.linalg.lstsq(slope / size, target, rcond=_LOST)[0] / size


def _cost(rest: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        total = float(rest @ rest)
    return total if math.isfinite(total) else math.inf


def _solved(
    form: _Matrices, theta: np.ndarray, data: _Data, deviation: np.ndarray
) -> tuple[np.ndarray, float]:
    """極點（與 C）固定時，其餘的參數是線性的，可以直接求解。"""
    theta = theta.copy()
    theta[form.linear] = 0
    rest, slope = _weighted(form, theta, data, deviation)
    part = slope[:, form.linear]
    # 不穩定的起點可能大到平方後超出浮點數的範圍；NaN 也不符合這個條件
    if not (np.abs(part) < 1e100).all() or not (np.abs(rest) < 1e100).all():
        return theta, math.inf
    theta[form.linear] = _least(part, rest)
    return theta, _cost(rest - part @ theta[form.linear])


def _refined(
    form: _Matrices, theta: np.ndarray, data: _Data, deviation: np.ndarray, steps: int = 200
) -> tuple[np.ndarray, float]:
    """Levenberg–Marquardt。沒有作用的方向（狀態的選擇）因阻尼而不移動。"""
    rest, slope = _weighted(form, theta, data, deviation)
    cost, damping = _cost(rest), 1e-3
    for _ in range(steps):
        size = np.linalg.norm(slope, axis=0)
        size[size == 0] = 1.0
        u, s, vh = np.linalg.svd(slope / size, full_matrices=False)
        toward = u.T @ rest
        used = s > _LOST * s[0]
        expected = 0.0
        while damping < 1e12:
            filtered = np.where(used, s / (s**2 + damping * s[0] ** 2), 0.0)
            step = (vh.T @ (filtered * toward)) / size
            expected = float(np.square(toward[used]).sum())
            new, new_slope = _weighted(form, theta + step, data, deviation)
            new_cost = _cost(new)
            if new_cost < cost and np.isfinite(new_slope).all():
                break
            damping *= 10
        else:
            break  # 沒有更好的方向
        gained = cost - new_cost
        theta, rest, slope, cost = theta + step, new, new_slope, new_cost
        damping = max(damping / 10, 1e-15)
        # 剩下的移動遠小於參數的標準差
        if gained <= 1e-10 * cost and expected <= 1e-6 * cost / len(rest):
            break
    return theta, cost


def _starts(data: _Data, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """以子空間法由不同的長度與間隔估計 A 與 C，作為計算的起點。

    取樣比系統的變化快很多時，相鄰的資料幾乎相同而被雜訊掩蓋，因此也使用平均後的資料。
    """
    found = []
    m, p = len(data.u), len(data.y)
    y = (data.y - data.y.mean(axis=1, keepdims=True)) / data.size[:, None]
    u = data.u - data.u.mean(axis=1, keepdims=True)
    u = u / u.std(axis=1, keepdims=True)
    for group in (1, 4, 16, 64, 256):
        count = data.count // group
        if group > 1 and count < 20 * (n + 1):
            break
        few = [v[:, : count * group].reshape(len(v), count, group).mean(axis=2) for v in (u, y)]
        for rows in {n + 1, 2 * n + 4, 6 * n + 10}:
            if count - 2 * rows + 1 < 2 * rows * (m + p) + n:
                continue
            a, c = _subspace(*few, n, rows)
            values, vectors = np.linalg.eig(a)
            if group > 1:  # 在 0 或負實軸上的不能開方
                values = np.where((values.real <= 0) & (abs(values.imag) < 1e-9), 1e-3, values)
                values = values.astype(complex) ** (1 / group)
            if np.linalg.cond(vectors) > 1e10:
                continue
            # 雜訊常使穩定的系統得到不穩定的起點，因此另外使用對稱的穩定位置。
            size = np.abs(values)
            choices = [values]
            if (size > 1).any():
                choices.append(np.where(size > 1, values / size**2, values))
            for chosen in choices:
                a = np.real(vectors @ np.diag(chosen) @ np.linalg.inv(vectors))
                found.append((a, c * data.size[:, None]))
    return found


def _subspace(u: np.ndarray, y: np.ndarray, n: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """以過去的資料為工具變數的 MOESP（Verhaegen，1994）。"""
    p = len(y)
    past = np.vstack([_hankel(u, 2 * rows)[: rows * len(u)], _hankel(y, 2 * rows)[: rows * p]])
    after_u, after_y = _hankel(u, 2 * rows)[rows * len(u) :], _hankel(y, 2 * rows)[rows * p :]
    lower = np.linalg.qr(np.vstack([after_u, past, after_y]).T, mode="r").T
    first, second = len(after_u), len(after_u) + len(past)
    left, s, _ = np.linalg.svd(lower[second:, first:second], full_matrices=False)
    observed = left[:, :n] * np.sqrt(np.maximum(s[:n], 1e-12 * s[0]))
    a = np.linalg.lstsq(observed[:-p], observed[p:], rcond=None)[0]
    return a, observed[:p]


def _hankel(signals: np.ndarray, rows: int, stride: int = 1) -> np.ndarray:
    """每一行是每隔 ``stride`` 次取樣的 ``rows`` 個值，由舊到新排列。"""
    length = (rows - 1) * stride + 1
    windows = np.lib.stride_tricks.sliding_window_view(signals, length, axis=1)[..., ::stride]
    return windows.transpose(2, 0, 1).reshape(rows * len(signals), -1)


# --- 不確定度 ---


def _spread(slope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """共變異數的平方根（乘上自己的轉置就是共變異數），以及資料不能決定的方向（每列一個）。

    保留平方根：係數互相抵銷時，由共變異數計算會損失全部的有效位數。
    """
    size = np.linalg.norm(slope, axis=0)
    size[size == 0] = 1.0
    _, s, vh = np.linalg.svd(slope / size, full_matrices=False)
    kept = s > _LOST * s[0]
    half = (vh[kept].T / s[kept]) / size[:, None]
    return half, vh[~kept] / size


def _deviation(
    slope: np.ndarray, half: np.ndarray, lost: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """實部與虛部的標準差；``slope`` 每列是一個結果的偏微分。資料不能決定的結果是無限大。"""
    unknown = ~np.isfinite(slope).all(axis=1)
    slope = np.where(unknown[:, None], 0, slope)
    # 狀態的選擇也在 lost 中，但不影響這些結果：各項互相抵銷，只剩捨入誤差。
    moved, terms = np.abs(slope @ lost.T), np.abs(slope) @ np.abs(lost.T)
    unknown |= (moved > 1e-6 * terms).any(axis=1)
    found = []
    for part in (slope.real, slope.imag):
        found.append(np.where(unknown, math.inf, np.linalg.norm(part @ half, axis=1)))
    return found[0], found[1]


def _response_slope(system: LinearSystem, point: complex) -> np.ndarray:
    """轉移函數在 ``point`` 的值對 A、B、C、D 的偏微分，每個輸出與輸入的組合一列。"""
    n, m, p = system.order, system.inputs, system.outputs
    try:
        inverse = np.linalg.inv(point * np.eye(n) - system.a)
    except np.linalg.LinAlgError:  # 剛好在極點上
        return np.full((p * m, n * n + n * m + p * n + p * m), math.inf)
    left, right = system.c @ inverse, inverse @ system.b
    rows = []
    for o in range(p):
        for i in range(m):
            at_o, at_i = np.eye(p)[o], np.eye(m)[i]
            rows.append(
                np.concatenate(
                    [
                        np.outer(left[o], right[:, i]).ravel(),
                        np.outer(left[o], at_i).ravel(),
                        np.outer(at_o, right[:, i]).ravel(),
                        np.outer(at_o, at_i).ravel(),
                    ]
                )
            )
    return np.array(rows, complex)


def _pole_slope(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """極點，以及各極點對 A 的偏微分；重複的極點沒有定義，是無限大。"""
    poles, left, right = scipy.linalg.eig(a, left=True, right=True)
    order = np.lexsort((poles.imag, poles.real))
    poles, left, right = poles[order], left[:, order], right[:, order]
    with np.errstate(all="ignore"):
        size = np.sum(left.conj() * right, axis=0)
        slope = np.einsum("ik,jk->kij", left.conj(), right) / size[:, None, None]
    return poles, slope.reshape(len(a), -1)


def _summary(
    form: _Matrices, theta: np.ndarray, data: _Data, deviation: np.ndarray, offset: bool
) -> Identification:
    state = system = state_space(*form.split(theta)[:4], data.period)
    _, slope = _weighted(form, theta, data, deviation)
    half, lost = _spread(slope)
    chain = form.chain(theta)
    size = form.ends[3]  # 起始狀態與偏移不影響以下的結果
    whole = chain[:size] @ half
    whole_lost = lost @ chain[:size].T

    poles, pole_slope = _pole_slope(state.a)
    padded = np.zeros((form.n, size), complex)
    padded[:, : form.n**2] = pole_slope
    spread = np.transpose(_deviation(padded, whole, whole_lost))
    with np.errstate(all="ignore"):
        equivalent = np.where(poles == 0, math.nan, np.log(poles.astype(complex)) / data.period)
        moved = np.where(poles[:, None] == 0, math.nan, padded / (poles[:, None] * data.period))
    equal = np.transpose(_deviation(moved, whole, whole_lost))
    estimated = tuple(
        EstimatedPole(complex(z), float(r), float(i), complex(s), float(q), float(v))
        for z, (r, i), s, (q, v) in zip(poles, spread, equivalent, equal, strict=True)
    )
    shape = system.d.shape
    gain_spread = _deviation(_response_slope(state, 1.0), whole, whole_lost)[0].reshape(shape)

    residual = _residual(form, theta, data).reshape(len(data.y), -1)
    parts = _compared(data, residual, deviation)
    notes = _reliability(form, data, state, poles, spread, whole, whole_lost, offset)
    notes += parts["notes"]

    top = bottom = None
    if isinstance(form, _Polynomials):
        numerator, denominator, *halves = form.coefficients(theta, half)
        try:
            system = transfer_function(numerator, denominator, data.period)
        except LinearSystemError:
            raise IdentificationError(
                "轉移函數的係數沒有足夠的有效位數：階數太高，或取樣比系統的變化快很多",
                fix="降低階數、以「時間整理」（resample）加長取樣間隔，或改用狀態空間",
            ) from None
        # 有任何係數不能決定時，換算後的係數互相影響，全部不能決定。
        part = lost[:, : form.n + form.zeros + 1]
        unknown = (np.abs(part) > 1e-6 * np.abs(lost).max(axis=1, keepdims=True)).any()
        top, bottom = (np.linalg.norm(h, axis=1) for h in halves)
        if unknown:
            top[:], bottom[1:] = math.inf, math.inf
        top, bottom = _frozen(top), _frozen(bottom)
    return Identification(
        **{**parts, "notes": tuple(notes)},
        system=system,
        delay=data.lag * data.period,
        numerator_deviation=top,
        denominator_deviation=bottom,
        poles=estimated,
        steady_gain=state.steady_gain,
        steady_gain_deviation=_frozen(gain_spread),
        offset=tuple(float(v) for v in form.split(theta)[5]),
        criterion=_criterion(form, residual, data),
        _state=state,
        _half=whole,
        _lost=whole_lost,
        _inputs=tuple(data.inputs),
        _offset=offset,
    )


def _criterion(form: _Matrices, residual: np.ndarray, data: _Data) -> float:
    power = np.maximum(np.square(residual).mean(axis=1), (1e-13 * data.size) ** 2)
    return float(data.count * np.log(power).sum() + form.free * math.log(residual.size))


def _reliability(
    form: _Matrices,
    data: _Data,
    system: LinearSystem,
    poles: np.ndarray,
    spread: np.ndarray,
    half: np.ndarray,
    lost: np.ndarray,
    offset: bool,
) -> list[str]:
    """資料是否足以決定系統；完全不能決定時拒絕。"""
    # 比整段資料還慢的變化，和積分無法分辨。
    room = np.maximum(np.abs(1 - poles), 2 / data.count)
    size = spread.max(axis=1)
    # 兩個極點很接近時，個別的位置不準，但兩者合起來的作用仍然確定。
    gap = np.abs(poles[:, None] - poles) + np.diag(np.full(len(poles), math.inf))
    crowded = size > gap.min(axis=1, initial=math.inf) / 2
    vague = size > _VAGUE * room
    middle = np.exp(1j * np.array([0.3, 1.0, 2.0]))
    unseen = any(
        np.isinf(_deviation(_response_slope(system, z), half, lost)[0]).any() for z in middle
    )
    if unseen:
        raise IdentificationError(
            "資料不能決定系統：估計的極點比整段資料還慢，或有極點沒有作用",
            fix="降低階數，或延長紀錄",
        )
    notes = []
    kinds = data.excitation(form.rows, offset, _WEAK)
    if kinds < form.needed:
        notes.append(
            f"輸入明顯的變化只有 {kinds} 種，這個階數需要 {form.needed} 種，其餘的可能只是雜訊："
            "結果可能錯誤，標準差也不可靠；讓輸入包含更多頻率"
        )
    if (vague & ~crowded).any():
        listed = "、".join(
            _written(complex(p), pair=True) for p in poles[vague & ~crowded] if p.imag >= 0
        )
        notes.append(
            f"極點 {listed} 的不確定度很大：階數可能太高，或輸入的變化太小、太慢；"
            "先降低階數，再以另一組資料比較"
        )
    if (vague & crowded).any():
        notes.append("有些極點太接近，個別的位置與不確定度不可靠；由頻率響應檢查整體的作用")
    if (np.abs(1 - poles) <= 3 * size).any():
        notes.append(
            "有極點和 1 無法分辨，可能有積分作用：穩態增益沒有意義；"
            "輸入有固定的偏差時輸出會持續改變，須先由輸入扣除"
        )
    if (np.abs(poles) - 1 > 3 * size).any():
        notes.append(
            "估計的系統不穩定。不穩定的系統須在閉迴路中量測，"
            "這時雜訊會經由控制器影響輸入，結果可能有偏差"
        )
    return notes


def _compared(data: _Data, residual: np.ndarray, deviation: np.ndarray) -> dict[str, Any]:
    simulated, rest, fit, notes = [], [], [], []
    for v, y, e in zip(data.outputs, data.y, residual, strict=True):
        assert v.time is not None
        time = v.time[data.lag :]
        difference = None if v.temperature is None else Temperature.DIFFERENCE
        simulated.append(Variable(f"{v.name}_模擬", y - e, v.unit, time, v.temperature))
        rest.append(Variable(f"{v.name}_殘差", e, v.unit, time, difference))
        moved = np.linalg.norm(y - y.mean())
        fit.append(float(100 * (1 - np.linalg.norm(e) / moved)))
        notes += _residual_notes(v.name, y, e, data)
    return {
        "simulated": tuple(simulated),
        "residual": tuple(rest),
        "residual_std": tuple(float(v) for v in deviation),
        "fit": tuple(fit),
        "notes": tuple(notes),
    }


def _residual_notes(name: str, y: np.ndarray, e: np.ndarray, data: _Data) -> list[str]:
    """殘差是否還有輸入的作用，或前後相關。"""
    if np.linalg.norm(e) <= 1e-10 * np.linalg.norm(y):
        return [f"「{name}」的殘差和計算的捨入誤差一樣小，標準差沒有意義"]
    count, most = len(e), min(20, len(e) // 5)
    e = e - e.mean()

    def related(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``b`` 比 ``a`` 晚 0、1……``most`` 筆時的相關係數。"""
        size = np.linalg.norm(a) * np.linalg.norm(b)
        return np.array([a[: count - k] @ b[k:] for k in range(most + 1)]) / size

    own = related(e, e)
    lags = np.arange(1, most + 1)
    ljung_box = count * (count + 2) * float(np.sum(own[1:] ** 2 / (count - lags)))
    notes = []
    if ljung_box > scipy.stats.chi2.isf(_RARE, most):
        notes.append(
            f"「{name}」前後的殘差互相關聯，實際的誤差會大於列出的標準差：階數或延遲可能不對，"
            "系統可能不是線性，或雜訊本身會持續一段時間"
        )
    limit = scipy.stats.norm.isf(_RARE / 2 / (most + 1))
    for v, u in zip(data.inputs, data.u, strict=True):
        u = u - u.mean()
        if not u.any():
            continue
        # 兩者各自前後相關時，相關係數的變異數會變大（Bartlett 的公式）。
        both = own * related(u, u)
        allowed = limit * math.sqrt(max(1 + 2 * float(both[1:].sum()), 1) / count)
        if np.abs(related(u, e)).max() > allowed:
            notes.append(
                f"「{name}」的殘差還有「{v.name}」的作用，模型沒有完全描述系統："
                "增加階數，或檢查延遲"
            )
    return notes


# --- 輸入 ---


def _whole(name: str, value: Any, least: int, most: int) -> int:
    whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not whole or not least <= value <= most:
        raise IdentificationError(
            f"{name} {value!r} 不合規定", fix=f"使用 {least} 到 {most} 的整數"
        )
    return int(value)


def _listed(name: str, value: Series) -> list[Variable]:
    found = [value] if isinstance(value, Variable) else list(value)
    if not found or not all(isinstance(v, Variable) for v in found):
        raise IdentificationError(f"{name}不是變數", fix="使用一個時間序列，或一列時間序列")
    return found


def _seconds(value: Value) -> float:
    one = scalar("延遲", value, IdentificationError)
    return float(one.values if one.unit is None else one.to("s").values)
