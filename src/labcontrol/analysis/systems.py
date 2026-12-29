"""線性系統：狀態空間與轉移函數，互相轉換，以及極點、零點、穩定性與穩態增益。

連續系統的變數是 s，單位 rad/s；離散系統的變數是 z，須指定取樣週期。係數一律使用 SI 單位。
重複或在穩定界線上的極點受捨入誤差影響，無法分辨時說明，不直接當成穩定或不穩定。
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import scipy.linalg

from labcontrol.analysis.linear import EPSILON
from labcontrol.analysis.quantities import Value, scalar
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import describe_shape

MAX_ORDER = 100
_AGREE = 1e-6  # 轉換前後的頻率響應允許的相對差距
_SAFETY = 100.0  # 由條件數估計的計算誤差再放大的倍數
_NEAR = 1e-3  # 和零點或極點的相對距離小於這個值的頻率，不用來比較


class LinearSystemError(LabControlError):
    """不能組成線性系統，或結果不可靠。"""


class Stability(enum.Enum):
    """沒有輸入時，狀態隨時間的變化。"""

    STABLE = "穩定"  # 回到 0
    MARGINAL = "臨界"  # 有極點在界線上，或受捨入誤差影響而無法判斷
    UNSTABLE = "不穩定"  # 持續變大


class Form(enum.Enum):
    """建立系統時使用的寫法。"""

    POLYNOMIALS = "轉移函數"
    ROOTS = "零點與極點"
    MATRICES = "狀態空間"


@dataclass(frozen=True)
class Mode:
    """一個極點，``count`` 是重複的次數。共軛的一對分成兩項。

    ``frequency`` 是自然頻率（rad/s），``damping`` 是阻尼比，``time_constant`` 是衰減到 1/e 的時間（秒）；
    離散系統先換算成相同衰減的連續極點。極點在原點（離散是 z = 1）時沒有阻尼比，是 NaN。
    ``time_constant`` 在臨界時是無限大，變大時是負值。
    """

    pole: complex
    count: int
    frequency: float
    damping: float
    time_constant: float
    stability: Stability


@dataclass(frozen=True, eq=False)
class LinearSystem:
    """``x' = A x + B u``、``y = C x + D u``；離散系統的 ``x'`` 是下一個取樣時刻的狀態。

    以 ``state_space``、``transfer_function`` 或 ``zero_pole_gain`` 建立。
    ``sample_time`` 是取樣週期（秒），None 表示連續。
    ``numerator`` 與 ``denominator`` 是建立時的多項式，由最高次排到常數項；以矩陣建立時是 None。
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    sample_time: float | None = None
    numerator: np.ndarray | None = None
    denominator: np.ndarray | None = None
    _roots: tuple[np.ndarray, np.ndarray] | None = None  # 直接指定的零點與極點
    _lead: float | None = None  # 有零點與極點但沒有多項式時，最高次係數的比值

    @property
    def order(self) -> int:
        """狀態的個數。"""
        return len(self.a)

    @property
    def inputs(self) -> int:
        return self.d.shape[1]

    @property
    def outputs(self) -> int:
        return self.d.shape[0]

    @property
    def continuous(self) -> bool:
        return self.sample_time is None

    @property
    def form(self) -> Form:
        if self._roots is not None and self._gain is not None:
            return Form.ROOTS
        return Form.MATRICES if self.numerator is None else Form.POLYNOMIALS

    def as_roots(self) -> tuple[np.ndarray, np.ndarray, float]:
        """建立時指定的零點、極點與倍率；只能用於 ``form`` 是 ``Form.ROOTS`` 的系統。"""
        if self._roots is None or self._gain is None:
            raise LinearSystemError(
                "系統不是由零點與極點建立", fix="以 zeros、poles 與 as_transfer_function 取得"
            )
        return *self._roots, self._gain

    @property
    def parts(self) -> dict[str, np.ndarray]:
        """完整表示系統的陣列，用於存檔；``from_parts`` 得到逐位元相同的系統。"""
        found = {"a": self.a, "b": self.b, "c": self.c, "d": self.d}
        if self.numerator is not None and self.denominator is not None:
            found |= {"numerator": self.numerator, "denominator": self.denominator}
        if self._roots is not None:
            found |= {"zeros": self._roots[0], "poles": self._roots[1]}
        if self._lead is not None:
            found["lead"] = np.array(self._lead)
        return found

    @cached_property
    def poles(self) -> np.ndarray:
        """全部的極點，也就是 A 的特徵值，包含和零點相消的部分。"""
        return self._pole_roots.values

    @cached_property
    def zeros(self) -> np.ndarray:
        """零點。多輸入多輸出時是使系統矩陣的秩降低的頻率（不變零點），不是各元素的零點。

        輸出和輸入完全無關時沒有定義，傳回空的陣列。
        """
        return self._zero_roots.values

    @cached_property
    def modes(self) -> tuple[Mode, ...]:
        """合併重複的極點，並換算成自然頻率、阻尼比與時間常數。"""
        found = [self._mode(center, members) for center, members in self._pole_roots.groups]
        return tuple(sorted(found, key=lambda m: (m.pole.real, m.pole.imag)))

    @cached_property
    def stability(self) -> Stability:
        """由全部的極點判斷，包含輸出看不到的部分。界線上有極點時是臨界，不論是否重複。"""
        found = {mode.stability for mode in self.modes}
        for worst in (Stability.UNSTABLE, Stability.MARGINAL):
            if worst in found:
                return worst
        return Stability.STABLE

    @property
    def stable(self) -> bool:
        return self.stability is Stability.STABLE

    @cached_property
    def steady_gain(self) -> np.ndarray:
        """固定的輸入經過很久之後，輸出是輸入的幾倍；每個輸出一列、每個輸入一行。

        有積分作用時是帶正負號的無限大。只由轉移函數計算，系統不穩定時輸出不會停在這個值。
        """
        origin = self._origin
        if all(m.pole != origin for m in self.modes):
            return _frozen(self.evaluate(origin).real)
        gain = np.empty(self.d.shape)
        for row, column in np.ndindex(gain.shape):
            gain[row, column] = _limit(self.channel(row, column))
        return _frozen(gain)

    @cached_property
    def cancelled(self) -> tuple[complex, ...]:
        """和零點相消的極點，也就是由輸入到輸出的關係中看不到的部分。只檢查單輸入單輸出。"""
        if self.inputs != 1 or self.outputs != 1:
            return ()
        zeros = [center for center, members in self._zero_roots.groups for _ in members]
        rounding = self._pole_roots.rounding + self._zero_roots.rounding
        found = []
        for mode in self.modes:
            room = max(1e-9 * abs(mode.pole), rounding)
            for _ in range(mode.count):  # 一個零點只能和一個極點相消
                nearest = min(zeros, key=lambda z: abs(z - mode.pole), default=math.inf)
                if abs(nearest - mode.pole) > room:
                    break
                zeros.remove(nearest)
                found.append(mode.pole)
        return tuple(found)

    @cached_property
    def notes(self) -> tuple[str, ...]:
        """使用結果之前需要注意的事。"""
        notes = []
        for mode in self.modes:
            if mode.count > 1 and mode.pole.imag >= 0:
                notes.append(
                    f"極點 {_written(mode.pole, pair=True)} 重複 {mode.count} 次；"
                    "重複的極點對係數的誤差很敏感，有少許誤差時會分開成不同的極點"
                )
        marginal = [m for m in self.modes if m.stability is Stability.MARGINAL]
        if marginal:
            where = "虛軸" if self.continuous else "單位圓"
            listed = "、".join(_written(m.pole, pair=True) for m in marginal if m.pole.imag >= 0)
            notes.append(
                f"極點 {listed} 在{where}上，或太接近而無法分辨："
                "沒有輸入時狀態不會回到 0，係數有少許誤差時可能變成不穩定"
            )
        if self.cancelled:
            listed = "、".join(_written(p, pair=True) for p in self.cancelled if p.imag >= 0)
            text = f"極點 {listed} 和零點相消，由輸入與輸出看不到"
            hidden = {m.stability for m in self.modes if m.pole in self.cancelled}
            if hidden - {Stability.STABLE}:
                text += "；但它不會自行衰減，實際的系統內部仍可能持續變大，不能當成不存在"
            notes.append(text)
        return tuple(notes)

    def evaluate(self, points: Any) -> np.ndarray:
        """轉移函數在複數平面上的值，連續系統代入 s，離散系統代入 z。

        頻率 ω（rad/s）對應 ``s = 1j * ω`` 或 ``z = exp(1j * ω * 取樣週期)``。
        結果的最後兩個維度是輸出與輸入。剛好在極點上時沒有定義，會拒絕。
        """
        at = np.asarray(points)
        if at.dtype.kind not in "iufc" or not np.isfinite(at).all():
            raise LinearSystemError("代入的值不是有限的數字", fix="使用實數或複數")
        flat = at.astype(np.complex128).ravel()
        with np.errstate(all="ignore"):
            if self._roots is not None and self._gain is not None:
                values = _product(self._roots[0], self._roots[1], self._gain, flat)[:, None, None]
            elif self.numerator is not None and self.denominator is not None:
                values = _ratio(self.numerator, self.denominator, flat)[:, None, None]
            else:
                values = self._from_matrices(flat)
        bad = np.flatnonzero(~np.isfinite(values).all(axis=(1, 2)))
        if len(bad):
            raise LinearSystemError(
                f"{_written(flat[bad[0]])} 是極點，或太接近極點，轉移函數沒有有限的值",
                fix="改用其他的頻率",
            )
        return values.reshape(*at.shape, *self.d.shape)

    def channel(self, output: int = 0, input: int = 0) -> LinearSystem:
        """只保留一個輸入與一個輸出，編號由 0 開始；狀態不變。"""
        for name, index, count in (("輸出", output, self.outputs), ("輸入", input, self.inputs)):
            whole = isinstance(index, (int, np.integer)) and not isinstance(index, bool)
            if not whole or not 0 <= index < count:
                raise LinearSystemError(
                    f"沒有編號 {index!r} 的{name}", fix=f"使用 0 到 {count - 1} 的整數"
                )
        if self.d.shape == (1, 1):
            return self
        b, c = self.b[:, [input]], self.c[[output]]
        return LinearSystem(
            self.a, _frozen(b), _frozen(c), _frozen(self.d[[output]][:, [input]]), self.sample_time
        )

    def as_transfer_function(self) -> tuple[np.ndarray, np.ndarray]:
        """分子與分母，由最高次排到常數項，可以直接填入「轉移函數」或「離散轉移函數」模組。

        只能用於單輸入單輸出；多輸入多輸出時先以 ``channel`` 選擇。分母的次數等於狀態的個數，
        不移除相消的極點與零點。係數受捨入誤差影響而改變頻率響應時拒絕。
        """
        if self.numerator is not None and self.denominator is not None:
            return self.numerator, self.denominator
        if self.d.shape != (1, 1):
            raise LinearSystemError(
                f"系統有 {self.inputs} 個輸入、{self.outputs} 個輸出，不是一個轉移函數",
                fix="先以 channel(輸出, 輸入) 選擇其中一組",
            )
        zeros, poles = self._exact_at_origin
        denominator = np.atleast_1d(np.real(np.poly(poles)))
        if _unrelated(self.a, self.b, self.c, self.d):
            return _frozen([0.0]), _frozen(denominator)
        # 在離全部的根都很遠的實數上決定倍率，不受相消或相近的根影響。
        far = max(1e-300, *2 * np.abs(poles), *2 * np.abs(zeros), self._pole_roots.size)
        rest = _product(zeros, poles, 1.0, np.array([far], complex))[0]
        gain = float((self.evaluate(far)[0, 0] / rest).real)
        numerator = gain * np.atleast_1d(np.real(np.poly(zeros)))
        points = _checkpoints(zeros, poles, self.sample_time)
        _require_same(
            _ratio(numerator, denominator, points),
            self.evaluate(points)[:, 0, 0],
            "轉換成轉移函數時，係數的捨入誤差會改變系統的特性",
            "保留狀態空間的形式，或把系統拆成幾個低階的部分",
        )
        return _frozen(numerator), _frozen(denominator)

    @property
    def _gain(self) -> float | None:
        if self._roots is None or self.numerator is None:
            return self._lead
        return float(self.numerator[0])

    @cached_property
    def _pole_roots(self) -> _Roots:
        if self._roots is not None:
            return _Roots.exact(self._roots[1])
        return _Roots.of(self.a)

    @cached_property
    def _zero_roots(self) -> _Roots:
        if self._roots is not None:
            return _Roots.exact(self._roots[0])
        if self.numerator is not None:  # 由分子直接計算，比由矩陣計算準確
            if len(self.numerator) < 2:
                return _Roots.exact(np.zeros(0))
            return _Roots.of(scipy.linalg.companion(self.numerator))
        a, b, c, d = _reduced(self.a, self.b, self.c, self.d)
        if not len(a) or not d.size:
            return _Roots.exact(np.zeros(0))
        # 這個矩陣由原本的 A 相減得到，可能小得多，但捨入誤差仍和 A 成正比。
        return _Roots.of(a - b @ np.linalg.solve(d, c), self._pole_roots.size)

    @property
    def _origin(self) -> float:
        """固定的輸入對應的 s 或 z。"""
        return 0.0 if self.continuous else 1.0

    @property
    def _exact_at_origin(self) -> tuple[np.ndarray, np.ndarray]:
        """零點與極點，其中無法和原點（離散是 z = 1）分辨的換成準確的值，低頻才不受捨入誤差影響。"""
        zeros, poles = self._zero_roots, self._pole_roots
        return zeros.settled(self._origin), poles.settled(self._origin)

    def _mode(self, center: complex, members: np.ndarray) -> Mode:
        """``center`` 是一組無法分辨的極點的平均值。"""
        room = self._pole_roots.room(center)
        if self.continuous:
            distance, each = center.real, members.real
        else:
            distance, each = abs(center) - 1, np.abs(members) - 1
        # 成員分布在界線的兩側，而平均值離界線又不夠遠時，無法確定是否真的重複。
        astride = len(members) > 1 and each.min() <= 0 <= each.max()
        if abs(distance) <= room or astride:
            stability = Stability.MARGINAL
        else:
            stability = Stability.UNSTABLE if distance > 0 else Stability.STABLE
        origin = self._origin
        if stability is Stability.MARGINAL:
            if abs(center - origin) <= room:
                center = complex(origin)
            elif abs(distance) <= room:
                center = complex(0, center.imag) if self.continuous else center / abs(center)
        if self.sample_time is None:
            equivalent = center
        elif center == 0:  # 一個取樣週期之後就完全消失
            return Mode(center, len(members), math.inf, 1.0, 0.0, stability)
        else:
            equivalent = np.log(center) / self.sample_time
            if stability is Stability.MARGINAL and abs(distance) <= room:
                equivalent = complex(0, equivalent.imag)
        frequency, rate = abs(equivalent), equivalent.real
        return Mode(
            center,
            len(members),
            float(frequency),
            float(-rate / frequency) + 0.0 if frequency else math.nan,
            float(-1 / rate) if rate else math.inf,
            stability,
        )

    def _from_matrices(self, points: np.ndarray) -> np.ndarray:
        """在平衡後的座標計算，不受狀態使用的單位影響。"""
        result = np.broadcast_to(self.d.astype(complex), (len(points), *self.d.shape)).copy()
        if not self.order:
            return result
        a, (scaling, _) = scipy.linalg.matrix_balance(self.a, permute=False, separate=True)
        b, c = self.b / scaling[:, None], self.c * scaling
        for i, point in enumerate(points):
            shifted = point * np.eye(self.order) - a
            try:
                result[i] += c @ np.linalg.solve(shifted, b)
            except np.linalg.LinAlgError:
                result[i] = np.nan
                continue
            # 剛好在極點上時，捨入誤差可能使矩陣不是奇異的，得到很大而沒有意義的數字。
            if np.abs(point - self.poles).min() <= 4 * EPSILON * abs(point):
                result[i] = np.nan
        return result


# --- 建立 ---


def state_space(
    a: Any, b: Any, c: Any, d: Any = 0.0, sample_time: Value | None = None
) -> LinearSystem:
    """由矩陣建立，寫法和「狀態空間」模組相同：一維的 B 是一行，一維的 C 是一列，D 可以只填 0。"""
    a, b, c, d = (_numbers(n, v) for n, v in zip("ABCD", (a, b, c, d), strict=True))
    a, c = np.atleast_2d(a), np.atleast_2d(c)
    b = b[:, None] if b.ndim == 1 else np.atleast_2d(b)
    if a.size == 0:
        raise LinearSystemError(
            "A 是空的", fix="至少填入一個狀態；只有倍率時改用 transfer_function"
        )
    n = len(a)
    shape = (len(c), b.shape[1])
    if d.ndim == 0 and d == 0:
        d = np.zeros(shape)
    d = np.atleast_2d(d)
    for name, matrix, wanted in (
        ("A", a, (n, n)),
        ("B", b, (n, shape[1])),
        ("C", c, (shape[0], n)),
        ("D", d, shape),
    ):
        if matrix.shape != wanted or not matrix.size:
            raise LinearSystemError(
                f"{name} 是{describe_shape(matrix.shape)}，應為{describe_shape(wanted)}",
                fix="A 的列數與行數是狀態個數；B 每個狀態一列、每個輸入一行；"
                "C 每個輸出一列、每個狀態一行；D 每個輸出一列、每個輸入一行",
            )
    _check_order(n)
    return LinearSystem(_frozen(a), _frozen(b), _frozen(c), _frozen(d), _period(sample_time))


def transfer_function(
    numerator: Sequence[float] | np.ndarray,
    denominator: Sequence[float] | np.ndarray,
    sample_time: Value | None = None,
) -> LinearSystem:
    """由分子與分母建立，係數由最高次排到常數項，寫法和「轉移函數」模組相同。

    離散系統的係數是 z 的次方，不是 z⁻¹。狀態的選擇也和模組相同，第一個狀態是輸出（不含直接饋通）。
    """
    b, a = _polynomial("分子", numerator), _polynomial("分母", denominator)
    if not a.any():
        raise LinearSystemError("分母全部是 0", fix="至少填入一個不為 0 的係數")
    return _from_polynomials(b, a, _period(sample_time), None)


def zero_pole_gain(
    zeros: Iterable[complex],
    poles: Iterable[complex],
    gain: float,
    sample_time: Value | None = None,
) -> LinearSystem:
    """由零點、極點與倍率建立：``倍率 × (s - 零點)… / (s - 極點)…``。複數必須成對共軛。

    倍率是最高次係數的比值，不是穩態增益。極點與零點保持輸入的值，不受展開多項式的捨入誤差影響。
    """
    period = _period(sample_time)
    roots = _roots_of("零點", zeros), _roots_of("極點", poles)
    k = _numbers("倍率", gain)
    if k.ndim:
        raise LinearSystemError("倍率不是一個數字", fix="只填入一個實數")
    if k == 0:
        raise LinearSystemError("倍率是 0，輸出和輸入無關", fix="填入不為 0 的倍率")
    with np.errstate(all="ignore"):
        b, a = float(k) * np.real(np.poly(roots[0])), np.real(np.poly(roots[1]))
    return _from_polynomials(np.atleast_1d(b), np.atleast_1d(a), period, roots)


def from_parts(parts: Mapping[str, np.ndarray], sample_time: float | None = None) -> LinearSystem:
    """由 ``LinearSystem.parts`` 還原。只檢查型別與大小，不重新計算，因此不會改變任何位元。"""
    fix = "使用 LinearSystem.parts 的內容"
    pairs = ({"numerator", "denominator"}, {"zeros", "poles"})
    names = set(parts)
    if not {"a", "b", "c", "d"} <= names or any(len(pair & names) == 1 for pair in pairs):
        raise LinearSystemError("系統的內容不完整", fix=fix)
    if names - {"a", "b", "c", "d", "lead"}.union(*pairs):
        raise LinearSystemError("系統含有不認識的內容", fix=fix)
    n = len(parts["a"]) if np.ndim(parts["a"]) else 0
    _check_order(n)
    outputs, inputs = np.shape(parts["d"]) if np.ndim(parts["d"]) == 2 else (0, 0)
    shapes = {"a": (n, n), "b": (n, inputs), "c": (outputs, n), "d": (outputs, inputs)}
    single = (outputs, inputs) == (1, 1)
    for name, value in parts.items():
        kind = np.complex128 if name in ("zeros", "poles") else np.float64
        length = len(value) if np.ndim(value) == 1 else -1
        right = {
            "numerator": 1 <= length <= n + 1,
            "denominator": length == n + 1 and value[0] != 0,
            "zeros": 0 <= length <= n,
            "poles": length == n,
            "lead": np.shape(value) == (),
        }.get(name, np.shape(value) == shapes.get(name))
        if value.dtype != kind or not np.isfinite(value).all() or not right:
            raise LinearSystemError(f"系統的「{name}」型別或大小不正確", fix=fix)
    if not outputs or not inputs or (len(parts) > 4 and not single):
        raise LinearSystemError("系統的輸入或輸出的個數不正確", fix=fix)

    def pair(first: str, second: str) -> tuple[np.ndarray, np.ndarray] | None:
        return (_frozen(parts[first]), _frozen(parts[second])) if first in parts else None

    return LinearSystem(
        *(_frozen(parts[name]) for name in "abcd"),
        _period(sample_time),
        *(pair("numerator", "denominator") or (None, None)),
        pair("zeros", "poles"),
        float(parts["lead"]) if "lead" in parts else None,
    )


def _from_polynomials(
    numerator: np.ndarray,
    denominator: np.ndarray,
    period: float | None,
    roots: tuple[np.ndarray, np.ndarray] | None,
) -> LinearSystem:
    b, a = np.trim_zeros(numerator, "f"), np.trim_zeros(denominator, "f")
    order = len(a) - 1
    if len(b) - 1 > order:
        raise LinearSystemError(
            f"分子是 {len(b) - 1} 次，高於分母的 {order} 次，無法實現",
            fix="讓分母的次數不低於分子；連續系統需要微分時加上濾波，例如 s / (0.01 s + 1)",
        )
    _check_order(order)
    b = b if b.size else np.zeros(1)
    with np.errstate(all="ignore"):
        normal = a[1:] / a[0]
        full = np.pad(b, (len(a) - len(b), 0)) / a[0]
        d = full[0]
        column = full[1:] - d * normal
        matrix = np.eye(order, k=1)
        matrix[:, :1] -= normal[:, None]
    if not all(np.isfinite(m).all() for m in (matrix, column, d)):
        raise LinearSystemError(
            "分子與分母的係數相差太大，無法計算", fix="檢查係數；必要時拆成多個低階的系統"
        )
    system = LinearSystem(
        _frozen(matrix),
        _frozen(column[:, None]),
        _frozen(np.eye(1, order)),
        _frozen([[d]]),
        period,
        _frozen(b),
        _frozen(a),
        roots,
    )
    if order and b.any():
        points = _checkpoints(*system._exact_at_origin, period)
        exact = system.evaluate(points)[:, 0, 0]
        fix = "檢查係數；必要時拆成多個低階的系統"
        with np.errstate(all="ignore"):
            _require_same(
                _ratio(b, a, points), exact, "展開成多項式時，捨入誤差會改變系統的特性", fix
            )
            _require_same(
                system._from_matrices(points)[:, 0, 0],
                exact,
                "轉換成狀態空間時，捨入誤差會改變系統的特性",
                fix,
            )
    return system


# --- 零點 ---


def _unrelated(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    """輸出和輸入是否完全無關，也就是轉移函數是 0。"""
    return not _reduced(a, b, c, d)[3].size


def _reduced(*system: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """逐步移除無限遠的零點，直到 D 是可逆的方陣，零點不變。

    依 Emami-Naeini 與 Van Dooren（1982）的方法：先使 D 的各列獨立，再對轉置的系統做一次。
    直接解廣義特徵值時，無限遠的零點會因捨入誤差變成很大的有限值。
    """
    a, b, c, d, _ = _balanced(*system)
    whole = np.block([[a, b], [c, d]])
    room = 10 * max(whole.shape) * EPSILON * float(np.linalg.norm(whole))
    a, b, c, d = _full_row_rank(a, b, c, d, room)
    a, c, b, d = (m.T for m in _full_row_rank(a.T, c.T, b.T, d.T, room))
    return a, b, c, d


def _full_row_rank(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, room: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    while len(d):
        u, s, _ = np.linalg.svd(d)
        rank = int(np.count_nonzero(s > room))
        c, d = u.T @ c, u.T @ d
        rest, c, d = c[rank:], c[:rank], d[:rank]
        if not len(rest) or not len(a):
            break
        _, s, vh = np.linalg.svd(rest)
        bound = int(np.count_nonzero(s > room))
        if not bound:
            break
        # 這些輸出是 0 時，前 bound 個座標固定是 0，它們的方程式成為新的輸出。
        a, b, c = vh @ a @ vh.T, vh @ b, c @ vh.T
        c = np.vstack([c[:, bound:], a[:bound, bound:]])
        d = np.vstack([d, b[:bound]])
        a, b = a[bound:, bound:], b[bound:]
    return a, b, c, d


def _balanced(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """調整狀態、輸入與輸出的大小，使判斷是否為 0 時和各自的單位無關；零點不變。

    最後一項依序是各狀態、輸入與輸出的倍率 t：第 i 列除以 t[i]，第 j 行乘以 t[j]。
    """
    n, m, p = len(a), b.shape[1], len(c)
    whole = np.zeros((n + m + p, n + m + p))
    whole[:n, :n], whole[:n, n : n + m] = a, b
    whole[n + m :, :n], whole[n + m :, n : n + m] = c, d
    level = float(np.linalg.norm(a)) or 1.0
    whole[n : n + m, n + m :] = level  # 假設由輸出接回輸入，輸入與輸出才會一起調整
    whole, (scaling, _) = scipy.linalg.matrix_balance(whole, permute=False, separate=True)
    b, d = whole[:n, n : n + m], whole[n + m :, n : n + m]
    return whole[:n, :n], b, whole[n + m :, :n], d, scaling


# --- 數值 ---


@dataclass(frozen=True, eq=False)
class _Roots:
    """一組特徵值，也就是極點或零點，以及各自的計算誤差。

    重複 m 次的根，計算結果會散開，誤差約是捨入誤差的 m 次方根；
    但各自的誤差互相抵銷，平均值仍然準確。
    """

    values: np.ndarray
    errors: np.ndarray
    size: float  # 計算誤差和它成正比，通常是矩陣的大小
    matrix: np.ndarray | None = None  # 由這個矩陣的特徵值得到；直接指定時是 None

    @staticmethod
    def exact(values: np.ndarray) -> _Roots:
        roots = _frozen(_ordered(np.asarray(values, complex)))
        return _Roots(roots, np.zeros(len(roots)), 0.0)

    @staticmethod
    def of(matrix: np.ndarray, least: float = 0.0) -> _Roots:
        n = len(matrix)
        if not matrix.any():
            return _Roots.exact(np.zeros(n))
        balanced = scipy.linalg.matrix_balance(matrix, permute=False)[0]
        size = max(float(np.linalg.norm(balanced)), least)
        values, left, right = scipy.linalg.eig(balanced, left=True, right=True)
        with np.errstate(divide="ignore"):
            sensitivity = 1 / np.abs(np.sum(left.conj() * right, axis=0))
        # 條件數趨近無限大時，誤差以捨入誤差的 n 次方根為上限。
        most = (_SAFETY * EPSILON) ** (1 / n) * size
        errors = np.minimum(_SAFETY * EPSILON * size * sensitivity, most)
        order = np.lexsort((values.imag, values.real))
        return _Roots(_frozen(values.astype(np.complex128)[order]), errors[order], size, balanced)

    @property
    def rounding(self) -> float:
        """不重複的根，或重複的根的平均值，計算誤差的範圍。"""
        return _SAFETY * EPSILON * self.size

    def room(self, center: complex) -> float:
        """一組根的平均值的誤差範圍；只有一個時使用它自己的誤差。"""
        alone = self.errors[self.values == center]
        single = float(alone.min(initial=math.inf)) if len(alone) == 1 else 0.0
        return max(self.rounding, single, self._means.get(center, 0.0))

    @cached_property
    def _means(self) -> dict[complex, float]:
        """重複的根的平均值的誤差。附近有其他的根時，它比捨入誤差大得多，例如取樣很快的雙積分器。"""
        if self.matrix is None:
            return {}
        found = {}
        for center, members in self.groups:
            if 1 < len(members) < len(self.values):
                inside = np.isin(self.values, members)
                form, _, count = scipy.linalg.schur(
                    self.matrix,
                    output="complex",
                    sort=lambda x, inside=inside: bool(inside[np.abs(self.values - x).argmin()]),
                )
                if count != len(members):  # 分不開時不放寬
                    continue
                # 投影到這一組的方向時，誤差放大的倍數
                tilt = scipy.linalg.solve_sylvester(
                    form[:count, :count], -form[count:, count:], -form[:count, count:]
                )
                larger = math.sqrt(1 + float(np.linalg.norm(tilt)) ** 2)
                most = float(self.errors[inside].max())
                found[center] = min(self.rounding * larger, most)
        return found

    def settled(self, origin: float) -> np.ndarray:
        values = self.values.copy()
        for center, members in self.groups:
            if abs(center - origin) <= self.room(center):
                values[np.isin(values, members)] = origin
        return values

    @cached_property
    def groups(self) -> tuple[tuple[complex, np.ndarray], ...]:
        """把無法分辨的根合併，列出平均值與成員。兩者都對誤差敏感，才表示原本可能相同。"""
        groups: list[list[int]] = []
        for i, root in enumerate(self.values):
            joined, apart = [i], []
            for group in groups:
                near = any(
                    abs(root - self.values[j])
                    <= 2 * max(self.rounding, min(self.errors[i], self.errors[j]))
                    for j in group
                )
                if near:
                    joined = group + joined
                else:
                    apart.append(group)
            groups = [*apart, joined]
        result = []
        for group in groups:
            members = self.values[group]
            center = complex(members[0] if len(group) == 1 else members.mean())
            if len(group) > 1 and abs(center.imag) <= self.rounding:
                center = complex(center.real)
            result.append((center, members))
        return tuple(result)


def _limit(channel: LinearSystem) -> float:
    """極點與零點在原點（離散是 z = 1）相消之後的值，或帶正負號的無限大。"""
    numerator, denominator = channel.as_transfer_function()
    if not numerator.any():
        return 0.0
    origin = channel._origin
    zeros, poles = channel._exact_at_origin
    more = np.count_nonzero(poles == origin) - np.count_nonzero(zeros == origin)
    if more < 0:
        return 0.0
    gain = float(numerator[0] / denominator[0])
    at = np.array([origin], complex)
    rest = float(_product(zeros[zeros != origin], poles[poles != origin], gain, at)[0].real)
    return math.copysign(math.inf, rest) if more else rest


def _product(zeros: Any, poles: Any, gain: float, points: np.ndarray) -> np.ndarray:
    """逐一交替乘除，避免高階時超出浮點數的範圍。"""
    result = np.full(len(points), gain, complex)
    for i in range(max(len(zeros), len(poles))):
        if i < len(zeros):
            result = result * (points - zeros[i])
        if i < len(poles):
            result = result / (points - poles[i])
    return result


def _ratio(numerator: np.ndarray, denominator: np.ndarray, points: np.ndarray) -> np.ndarray:
    """多項式的比值；離原點很遠時改用倒數的次方，避免超出浮點數的範圍。"""
    far = np.abs(points) > 1
    result = np.empty(len(points), complex)
    result[~far] = np.polyval(numerator, points[~far]) / np.polyval(denominator, points[~far])
    inverse = 1 / points[far]
    result[far] = (
        np.polyval(numerator[::-1], inverse)
        / np.polyval(denominator[::-1], inverse)
        * inverse ** (len(denominator) - len(numerator))
    )
    return result


def _checkpoints(zeros: np.ndarray, poles: np.ndarray, period: float | None) -> np.ndarray:
    """比較頻率響應的位置：包含各極點與零點附近的頻率，避開剛好在上面的點。"""
    roots = np.concatenate([zeros, poles]).astype(complex)
    if period is not None:
        nonzero = roots[roots != 0]
        roots_at = np.abs(np.log(nonzero)) if len(nonzero) else np.zeros(0)
    else:
        roots_at = np.abs(roots)
    marks = roots_at[roots_at > 0]
    if not len(marks):
        marks = np.ones(1)
    w = np.concatenate(
        [np.geomspace(marks.min() / 10, marks.max() * 10, 201), *(marks * k for k in (0.9, 1, 1.1))]
    )
    if period is not None:
        w = w[w <= np.pi]
        if not len(w):  # 極點全部非常接近 0，只剩下延遲
            w = np.geomspace(np.pi / 1000, np.pi, 201)
    points = 1j * w if period is None else np.exp(1j * w)
    if len(roots):
        distance = np.abs(points[:, None] - roots).min(axis=1)
        points = points[distance > _NEAR * w]
    return points


def _require_same(found: np.ndarray, wanted: np.ndarray, reason: str, fix: str) -> None:
    size = np.abs(wanted)
    # 倍率極低的頻率受捨入誤差影響，和最高的倍率相比可以忽略。
    wrong = np.abs(found - wanted) > _AGREE * size + 1e-12 * size.max(initial=0.0)
    if wrong.any() or not np.isfinite(found).all():
        raise LinearSystemError(reason, fix=fix)


# --- 輸入 ---


def _numbers(name: str, value: Any) -> np.ndarray:
    try:
        array = np.asarray(value)
    except ValueError:
        array = np.asarray(None)
    if array.dtype.kind not in "iuf" or array.ndim > 2:
        raise LinearSystemError(f"{name} 不是實數的陣列", fix="使用數字，矩陣的每一列長度須相同")
    if not np.isfinite(array).all():
        raise LinearSystemError(f"{name} 含有 NaN 或無限大", fix="填入有限的數字")
    return array.astype(np.float64)


def _polynomial(name: str, value: Any) -> np.ndarray:
    array = np.atleast_1d(_numbers(name, value))
    if array.ndim != 1 or not array.size:
        raise LinearSystemError(f"{name}不是一列數字", fix="由最高次到常數項依序填入係數")
    return array


def _roots_of(name: str, value: Iterable[complex]) -> np.ndarray:
    try:
        roots = np.atleast_1d(np.asarray(list(value)))
    except (TypeError, ValueError):
        roots = np.asarray([None])
    if roots.ndim != 1 or (roots.size and roots.dtype.kind not in "iufc"):
        raise LinearSystemError(f"{name}不是一列數字", fix="使用一列實數或複數，沒有時填入 []")
    roots = roots.astype(np.complex128)
    if not np.isfinite(roots).all():
        raise LinearSystemError(f"{name}含有 NaN 或無限大", fix="填入有限的數字")
    rest = list(roots[roots.imag > 0])
    for root in roots[roots.imag < 0]:
        if root.conjugate() not in rest:
            rest.append(root)
            break
        rest.remove(root.conjugate())
    if rest:
        raise LinearSystemError(
            f"{name} {_written(rest[0])} 沒有對應的共軛複數，係數會變成複數",
            fix="複數成對填入，例如 -1+2j 與 -1-2j",
        )
    return _frozen(_ordered(roots))


def _period(value: Value | None) -> float | None:
    if value is None:
        return None
    one = scalar("取樣週期", value, LinearSystemError)
    seconds = float(one.values if one.unit is None else one.to("s").values)
    if seconds <= 0:
        raise LinearSystemError(
            f"取樣週期 {seconds:g} 秒不合規定", fix="使用大於 0 的時間；連續系統不填"
        )
    return seconds


def _check_order(order: int) -> None:
    if order > MAX_ORDER:
        raise LinearSystemError(
            f"系統有 {order} 個狀態，超過上限 {MAX_ORDER} 個", fix="拆成幾個較小的系統"
        )


def _ordered(roots: np.ndarray) -> np.ndarray:
    return roots[np.lexsort((roots.imag, roots.real))]


def _frozen(values: Any) -> np.ndarray:
    result = np.array(values)
    result.flags.writeable = False
    return result


def _written(value: complex, pair: bool = False) -> str:
    real, imaginary = value.real, abs(value.imag)
    if not imaginary:
        return f"{real:.6g}"
    start = f"{real:.6g} " if real else ""
    if pair:
        return f"{start}± {imaginary:.6g}j".strip()
    if value.imag > 0:
        return f"{start}+ {imaginary:.6g}j" if start else f"{imaginary:.6g}j"
    return f"{start}- {imaginary:.6g}j" if start else f"-{imaginary:.6g}j"
