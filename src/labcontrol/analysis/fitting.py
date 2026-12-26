"""曲線擬合：由量測資料估計係數，並說明係數有多可靠。

適用於係數為線性的算式：多項式，以及由數個變數組成的 ``y = c1·x1 + c2·x2 + …``。
其他的算式使用 ``expression_fitting``，兩者的結果都是 ``Fit``。
輸入是工作區的 ``Variable``，每個係數有自己的單位。

信賴區間的前提：算式的形式正確、x 沒有誤差，y 的誤差互相獨立、大小一致且接近常態分布。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import scipy.linalg
import scipy.stats

from labcontrol.analysis.linear import EPSILON, ILL_CONDITIONED, exponents, scale
from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature, combined_unit, conversion, is_temperature

MAX_DEGREE = 15  # 更高次的多項式在資料點之間大幅擺動，結果沒有意義
CONSTANT = "常數"


class FitError(LabControlError):
    """資料不能用於擬合，或不足以決定係數。"""


# 由各變數的數值計算 y，以及 y 的標準誤差是殘差標準差的幾倍。
type Curve = Callable[[list[np.ndarray]], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True, eq=False)
class Coefficient:
    """一個係數。``value`` 是有單位的純量，其餘的單位和它相同。

    ``standard_error`` 是標準誤差，``low`` 與 ``high`` 是信賴區間。
    資料筆數和係數個數相同時無法估計誤差，三者都是 NaN。
    """

    value: Variable
    standard_error: float
    low: float
    high: float


@dataclass(frozen=True, eq=False)
class Prediction:
    """由擬合結果計算的 y。

    ``low`` 與 ``high`` 是曲線本身的信賴區間；``new_low`` 與 ``new_high`` 是再量測一次時，
    單一讀值的預測區間，另外包含量測的誤差，因此較寬。
    """

    value: Variable
    low: Variable
    high: Variable
    new_low: Variable
    new_high: Variable
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Fit:
    """擬合的結果；``residual`` 是 ``y - fitted``。

    ``residual_std`` 是殘差的標準差（除以自由度 ``freedom``），單位和 y 相同，用來估計量測的誤差。

    ``r_squared`` 是判定係數；``adjusted_r_squared`` 另外扣除係數個數的影響，用來比較不同的算式。
    線性的算式沒有常數項時，兩者以 0 為基準，而不是 y 的平均。y 完全沒有變化時是 NaN。

    ``correlation`` 是各係數估計誤差之間的相關係數，順序和 ``coefficients`` 相同；
    接近 1 或 -1 時，兩個係數難以分辨。
    """

    coefficients: Mapping[str, Coefficient]
    fitted: Variable
    residual: Variable
    freedom: int
    residual_std: float
    r_squared: float
    adjusted_r_squared: float
    correlation: np.ndarray
    confidence: float
    notes: tuple[str, ...]
    _name: str = field(repr=False)
    _terms: tuple[Variable, ...] = field(repr=False)
    _curve: Curve = field(repr=False)

    def __getitem__(self, name: str) -> Coefficient:
        return self.coefficients[name]

    def predict(self, *terms: Variable) -> Prediction:
        """計算其他條件下的 y。``terms`` 的順序和擬合時相同，單位可以不同，會自動換算。

        使用這個函式而不要自行代入係數：x 遠離 0 時，代入係數會損失有效位數。
        """
        if len(terms) != len(self._terms):
            names = "、".join(term.name for term in self._terms)
            raise FitError(
                f"需要 {len(self._terms)} 個變數，但提供了 {len(terms)} 個",
                fix=f"依序提供 {names}",
            )
        used = [_converted(new, old) for new, old in zip(terms, self._terms, strict=True)]
        columns, time = aligned(used)
        with np.errstate(over="ignore", invalid="ignore"):
            value, spread = self._curve(columns)
            error = spread * self.residual_std
            new = np.hypot(error, self.residual_std)
        check_result(value)
        factor = quantile(self.confidence, self.freedom)
        y, notes = self.fitted, []
        outside = []
        for column, old in zip(columns, self._terms, strict=True):
            least, most = old.values.min(), old.values.max()
            margin = 1e-9 * max(abs(least), abs(most))  # 換算單位的捨入誤差不算超出
            if column.min() < least - margin or column.max() > most + margin:
                outside.append(old.name)
        if outside:
            notes.append(
                f"「{'、'.join(outside)}」超出擬合時的資料範圍：外插的誤差可能遠大於列出的區間"
            )

        def result(suffix: str, values: np.ndarray) -> Variable:
            return Variable(f"{self._name}_{suffix}", values, y.unit, time, y.temperature)

        return Prediction(
            result("預測", value),
            result("下限", value - factor * error),
            result("上限", value + factor * error),
            result("新讀值下限", value - factor * new),
            result("新讀值上限", value + factor * new),
            tuple(notes),
        )


def fit_polynomial(
    x: Variable | None, y: Variable, degree: int, *, confidence: float = 0.95
) -> Fit:
    """以多項式 ``y = c0 + c1·x + c2·x² + …`` 擬合。x 是 None 時使用 y 的時間。

    係數的名稱是 ``c0``、``c1``……，數字是次方。
    """
    if isinstance(degree, bool) or not isinstance(degree, int) or not 0 <= degree <= MAX_DEGREE:
        raise FitError(f"多項式的次數 {degree!r} 不合規定", fix=f"使用 0 到 {MAX_DEGREE} 的整數")
    if x is None:
        if y.time is None:
            raise FitError(f"「{y.name}」不是時間序列，沒有時間可以當成 x", fix="指定 x")
        x = Variable("時間", y.time, "s", y.time)
    columns, _ = aligned([x, y])
    different = len(np.unique(columns[0]))
    if different <= degree:
        raise FitError(
            f"「{x.name}」只有 {different} 個不同的值，不能決定 {degree} 次多項式的"
            f" {degree + 1} 個係數",
            fix="增加不同條件的資料，或降低次數",
        )
    names = tuple(f"c{k}" for k in range(degree + 1))
    return _fit(_Basis((x,), names, (columns[0],), degree), y, columns[-1], confidence)


def fit_linear(
    y: Variable, terms: Mapping[str, Variable], *, constant: bool = False, confidence: float = 0.95
) -> Fit:
    """估計 ``y = 係數1·變數1 + 係數2·變數2 + …`` 的各個係數。

    ``terms`` 是係數名稱與對應的變數，例如 ``{"質量": 加速度, "阻尼": 速度}``。
    ``constant`` 表示另外估計一個常數項，例如感測器的零點偏移，名稱是「常數」。
    """
    given = list(terms.items())
    if not given:
        raise FitError("沒有指定變數", fix="至少指定一個係數與對應的變數")
    names = tuple(checked_name(name) for name, _ in given) + ((CONSTANT,) if constant else ())
    repeated = [name for i, name in enumerate(names) if name in names[:i]]
    if repeated:
        raise FitError(f"係數的名稱「{repeated[0]}」重複", fix="改用不同的名稱")
    variables = tuple(variable for _, variable in given)
    if not constant:
        for variable in (*variables, y):
            _refuse_shifted_temperature(variable)
    columns, _ = aligned([*variables, y])
    return _fit(
        _Basis(variables, names, tuple(columns[:-1]), None, constant), y, columns[-1], confidence
    )


class _Basis:
    """把係數換成較適合計算的形式。

    有常數項時，先把各變數移到中央再調整大小。例如 x 在 1000 與 1001 之間時，
    1、x、x² 幾乎成比例；移動之後則很容易分辨。``raw`` 把計算用的係數換回原本的係數。
    """

    def __init__(
        self,
        terms: tuple[Variable, ...],
        names: tuple[str, ...],
        columns: tuple[np.ndarray, ...],
        degree: int | None,
        constant: bool = True,
    ) -> None:
        self.terms, self.names = terms, names
        self.degree, self.constant = degree, constant
        self.centers: list[float] = []
        self.sizes: list[float] = []  # 0 表示沒有變化
        self.noise = 1.0  # 移到中央後，捨入誤差相對於剩下的大小增加幾倍
        for x in columns:
            center = float(x.min() / 2 + x.max() / 2) if constant else 0.0
            size = float(np.abs(x - center).max())
            if size <= 8 * EPSILON * abs(center):  # 只剩捨入誤差
                size = 0.0
            else:
                self.noise = max(self.noise, abs(center) / size)
            self.centers.append(center)
            self.sizes.append(size)

    def design(self, columns: list[np.ndarray]) -> np.ndarray:
        """每一列是一筆資料，每一欄對應一個計算用的係數；擬合時的元素都在 -1 與 1 之間。"""
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            moved = [
                (x - center) / size if size else np.zeros(len(x))
                for x, center, size in zip(columns, self.centers, self.sizes, strict=True)
            ]
            if self.degree is not None:
                return np.vander(moved[0], self.degree + 1, increasing=True)
            ones = [np.ones(len(columns[0]))] if self.constant else []
            return np.column_stack(moved + ones)

    def raw(self) -> np.ndarray:
        """原本的係數 = ``raw()`` @ 計算用的係數；只在每個變數都有變化時使用。"""
        count = len(self.names)
        matrix = np.zeros((count, count))
        try:
            if self.degree is not None:
                size = self.sizes[0] or 1.0  # 0 次時 x 可以沒有變化
                shift, factor = -self.centers[0] / size, 1 / size
                for j in range(count):
                    for k in range(j + 1):  # 展開 ((x - center) / size)^j
                        matrix[k, j] = math.comb(j, k) * shift ** (j - k) * factor**k
                return matrix
            for i, (center, size) in enumerate(zip(self.centers, self.sizes, strict=True)):
                matrix[i, i] = 1 / size
                if self.constant:
                    matrix[-1, i] = -center / size
        except OverflowError:
            raise overflow() from None
        if self.constant:
            matrix[-1, -1] = 1.0
        return matrix


def _fit(basis: _Basis, y: Variable, target: np.ndarray, confidence: float) -> Fit:
    count, unknowns = len(target), len(basis.names)
    check_settings(count, unknowns, confidence)
    notes: list[str] = []
    columns = [term.values for term in basis.terms]
    design = basis.design(columns)
    u, s, vh = scipy.linalg.svd(design, full_matrices=False)
    lost = s <= max(design.shape) * EPSILON * basis.noise * s[0]
    if lost.any():
        raise _undetermined(basis, vh[lost])
    if s[0] / s[-1] >= ILL_CONDITIONED:
        notes.append(
            f"有些係數的作用幾乎相同（條件數約 {s[0] / s[-1]:.2g}），難以分辨：各係數不宜單獨解讀，"
            "可增加不同條件的資料或減少係數"
        )

    level = int(exponents(target))  # 乘上 2 的次方，避免平方後溢位
    scaled = scale(target, level)
    spread = vh.T / s
    work = spread @ (u.T @ scaled)
    fitted = design @ work
    residual = scaled - fitted
    freedom = count - unknowns
    deviation, r_squared, adjusted = goodness(scaled, residual, freedom, constant=basis.constant)

    raw = basis.raw()
    with np.errstate(over="ignore", invalid="ignore"):
        values = scale(raw @ work, -level)
        to_raw = raw @ spread
        lengths = np.linalg.norm(to_raw, axis=1)
        deviation_y = float(scale(np.array(deviation), -level))
        errors = lengths * deviation_y
        fitted_y, residual_y = scale(fitted, -level), scale(residual, -level)
    check_result(values, lengths, fitted_y, residual_y)
    if not lengths.all():  # 係數小到只能存成 0
        raise overflow()
    directions = to_raw / lengths[:, None]
    correlation = np.clip(directions @ directions.T, -1, 1)

    x = basis.terms[0] if basis.degree is not None else None
    notes += residual_notes(scaled, residual, freedom, x)
    if not basis.constant:
        notes.append("算式沒有常數項，R² 以 0 為基準，不能和有常數項的算式比較")
    if basis.degree is not None:
        notes += _lost_digits(basis, values, columns[0], target)

    units = [_coefficient_unit(basis, i, y) for i in range(unknowns)]
    missing = [v.name for v in (*basis.terms, y) if v.unit is None]
    if missing and any(v.unit is not None for v in (*basis.terms, y)):
        notes.append(f"「{'、'.join(missing)}」沒有指定單位，因此相關的係數也沒有單位")

    def curve(columns: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        design = basis.design(columns)
        return scale(design @ work, -level), np.linalg.norm(design @ spread, axis=1)

    return build_fit(
        y,
        coefficients=intervals(basis.names, units, values, errors, freedom, confidence),
        fitted=fitted_y,
        residual=residual_y,
        freedom=freedom,
        residual_std=deviation_y,
        r_squared=(r_squared, adjusted),
        correlation=correlation,
        confidence=confidence,
        notes=notes,
        terms=basis.terms,
        curve=curve,
    )


def _undetermined(basis: _Basis, null: np.ndarray) -> FitError:
    """``null`` 的每一列是一個不影響結果的方向。"""
    if basis.degree is not None:
        return FitError(
            f"「{basis.terms[0].name}」的值太集中，不能決定 {basis.degree} 次多項式",
            fix="增加不同條件的資料，或降低次數",
        )
    involved = np.abs(null).max(axis=0) > 1e-6
    names = [name for name, used in zip(basis.names, involved, strict=True) if used]
    if len(names) == 1:
        index = basis.names.index(names[0])
        what = "沒有變化，不能和常數項分辨" if basis.constant else "全部是 0"
        return FitError(
            f"「{basis.terms[index].name}」{what}，不能決定係數「{names[0]}」",
            fix="增加不同條件的資料，或移除這個係數",
        )
    return FitError(
        f"資料不能分辨係數「{'、'.join(names)}」：對應的變數成比例，或其中一個是其他的組合",
        fix="增加不同條件的資料，或移除其中一個係數",
    )


def _lost_digits(basis: _Basis, values: np.ndarray, x: np.ndarray, target: np.ndarray) -> list[str]:
    """自行代入係數時，各項是否大到互相抵銷而損失有效位數。"""
    with np.errstate(over="ignore", invalid="ignore"):
        powers = np.abs(x).max() ** np.arange(len(values))
        largest = float((np.abs(values) * powers).max())
    size = float(np.abs(target).max())
    if not size or largest < ILL_CONDITIONED * size:
        return []
    digits = f"約 {math.log10(largest / size):.0f} 位" if math.isfinite(largest) else "全部的"
    note = (
        f"「{basis.terms[0].name}」離 0 很遠，直接代入係數時各項互相抵銷，會損失{digits}有效數字；"
        "改用 predict 計算"
    )
    return [note]


def _coefficient_unit(
    basis: _Basis, index: int, y: Variable
) -> tuple[str | None, Temperature | None]:
    if basis.degree is not None:
        term, power = basis.terms[0], index
    elif index < len(basis.terms):
        term, power = basis.terms[index], 1
    else:
        term, power = basis.terms[0], 0
    if power == 0:  # 常數項就是 x 為 0 時的 y
        return y.unit, y.temperature
    if y.unit is None or term.unit is None:
        return None, None
    unit = combined_unit((y.unit, 1), (term.unit, -power))
    if not is_temperature(unit):
        return unit, None
    if not basis.constant and y.temperature is not None:  # 變數沒有單位，係數和 y 是同一種量
        return unit, y.temperature
    return unit, Temperature.DIFFERENCE


def _refuse_shifted_temperature(variable: Variable) -> None:
    if variable.temperature is not Temperature.ABSOLUTE or variable.unit is None:
        return
    if conversion(variable.unit, temperature=Temperature.ABSOLUTE).offset != 0.0:
        raise FitError(
            f"「{variable.name}」是以 {variable.unit} 表示的溫度，零點不是絕對零度，"
            "沒有常數項時不能直接相乘",
            fix="加上 constant=True，或先以 to 換算成 K；是溫差時以 with_unit 指明",
        )


def _converted(new: Variable, old: Variable) -> Variable:
    """換算成擬合時的單位。"""
    if new.unit == old.unit and new.temperature is old.temperature:
        return new
    if new.unit is None or old.unit is None:
        missing, other = (new, old) if new.unit is None else (old, new)
        raise FitError(
            f"「{missing.name}」沒有指定單位，但「{other.name}」的單位是 {other.unit}",
            fix="以 with_unit 指定單位",
        )
    if new.temperature is not old.temperature:
        raise FitError(
            f"「{new.name}」和擬合時的「{old.name}」一個是溫度，另一個是溫差",
            fix="以 with_unit 指明",
        )
    return new.to(old.unit)


# --- 和 expression_fitting 共用 ---


def check_settings(count: int, unknowns: int, confidence: float) -> None:
    if not (isinstance(confidence, (int, float)) and 0 < confidence < 1):
        raise FitError(f"信賴水準 {confidence!r} 不合規定", fix="使用 0 與 1 之間的數，例如 0.95")
    if count < unknowns:
        raise FitError(
            f"只有 {count} 筆資料，不能決定 {unknowns} 個係數", fix="增加資料，或減少係數"
        )


def goodness(
    y: np.ndarray, residual: np.ndarray, freedom: int, *, constant: bool
) -> tuple[float, float, float]:
    """殘差的標準差、判定係數與調整後的判定係數。"""
    squares = float(residual @ residual)
    deviation = math.sqrt(squares / freedom) if freedom else math.nan
    base = y - y.mean() if constant else y
    total = float(base @ base) if np.ptp(y) or not constant else 0.0
    if not total:
        return deviation, math.nan, math.nan
    adjusted = 1 - (squares / freedom) / (total / (len(y) - constant)) if freedom else math.nan
    return deviation, 1 - squares / total, adjusted


def residual_notes(
    y: np.ndarray, residual: np.ndarray, freedom: int, x: Variable | None
) -> list[str]:
    """由殘差檢查算式是否適合。``x`` 是決定順序的變數，None 表示依資料的順序。

    獨立的誤差使相鄰殘差的相關係數超過 3 倍標準差的機率約千分之一。
    """
    if not freedom:
        return ["資料筆數和係數個數相同，曲線必定通過每一點，無法估計誤差"]
    if math.sqrt(residual @ residual / freedom) <= 32 * EPSILON * float(np.abs(y).max()):
        return ["殘差和計算的捨入誤差一樣小，信賴區間沒有意義"]
    if x is not None:
        residual = residual[np.argsort(x.values, kind="stable")]
    related = float(residual[1:] @ residual[:-1]) / float(residual @ residual)
    if related <= 3 / math.sqrt(len(residual)):
        return []
    order = f"依「{x.name}」排列" if x is not None else "依資料順序"
    note = (
        f"{order}，相鄰的殘差有相同的趨勢（相關係數約 {related:.2f}）："
        "算式的形式可能不適合，或誤差不獨立，實際的誤差會大於信賴區間"
    )
    return [note]


def intervals(
    names: Sequence[str],
    units: Sequence[tuple[str | None, Temperature | None]],
    values: np.ndarray,
    errors: np.ndarray,
    freedom: int,
    confidence: float,
) -> dict[str, Coefficient]:
    margins = quantile(confidence, freedom) * errors
    return {
        name: Coefficient(
            Variable(name, value, unit, temperature=temperature),
            float(error),
            float(value - margin),
            float(value + margin),
        )
        for name, (unit, temperature), value, error, margin in zip(
            names, units, values, errors, margins, strict=True
        )
    }


def build_fit(
    y: Variable,
    *,
    coefficients: dict[str, Coefficient],
    fitted: np.ndarray,
    residual: np.ndarray,
    freedom: int,
    residual_std: float,
    r_squared: tuple[float, float],
    correlation: np.ndarray,
    confidence: float,
    notes: list[str],
    terms: tuple[Variable, ...],
    curve: Curve,
) -> Fit:
    difference = None if y.temperature is None else Temperature.DIFFERENCE
    correlation.flags.writeable = False
    return Fit(
        MappingProxyType(coefficients),
        Variable(f"{y.name}_擬合", fitted, y.unit, y.time, y.temperature),
        Variable(f"{y.name}_殘差", residual, y.unit, y.time, difference),
        freedom,
        residual_std,
        *r_squared,
        correlation,
        float(confidence),
        tuple(notes),
        y.name,
        terms,
        curve,
    )


def aligned(variables: list[Variable]) -> tuple[list[np.ndarray], np.ndarray | None]:
    """各變數的數值與共用的時間；每筆資料必須是一個實數，且各變數的筆數與時刻相同。"""
    first = variables[0]
    for variable in variables:
        values, name = variable.values, variable.name
        if values.dtype != np.float64:
            raise FitError(f"「{name}」不是實數", fix="先換成實數，例如以 astype(float) 轉換")
        if values.ndim != 1:
            raise FitError(
                f"「{name}」每筆資料不是一個數值", fix="一個變數只放一個量，例如把各欄拆成多個變數"
            )
        if values.size == 0:
            raise FitError(f"「{name}」沒有資料", fix="選擇有資料的變數")
        bad = np.flatnonzero(~np.isfinite(values))
        if len(bad):
            raise FitError(
                f"「{name}」含有 {len(bad)} 個 NaN 或無限大，第一個在第 {bad[0] + 1} 筆",
                fix="先移除這些資料，各變數要移除相同的筆",
            )
        if len(values) != len(first.values):
            raise FitError(
                f"「{first.name}」有 {len(first.values)} 筆，「{name}」有 {len(values)} 筆",
                fix="讓每個變數的筆數相同",
            )
        if (variable.time is None) != (first.time is None) or (
            variable.time is not None
            and first.time is not None
            and not np.array_equal(variable.time, first.time)
        ):
            raise FitError(
                f"「{first.name}」和「{name}」的時刻不同，或只有其中一個是時間序列",
                fix="使用同一次記錄的資料，或先內插到相同的時刻",
            )
    return [variable.values for variable in variables], first.time


def quantile(confidence: float, freedom: int) -> float:
    return float(scipy.stats.t.ppf((1 + confidence) / 2, freedom)) if freedom else math.nan


def check_result(*arrays: np.ndarray) -> None:
    if not all(np.isfinite(array).all() for array in arrays):
        raise overflow()


def overflow() -> FitError:
    return FitError("計算結果超出浮點數的範圍", fix="改用大小較適中的單位")
