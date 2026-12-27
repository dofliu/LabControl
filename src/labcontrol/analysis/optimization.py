"""最佳化：在各參數的範圍內，找出使目標函數最小或最大、並符合限制條件的參數。

只由一個起始值改善，常停在附近的低點。因此先在整個範圍取樣，再由許多不同的位置分別改善，
取其中最好的結果。結果另外以一階條件確認：附近沒有符合限制條件又更好的方向；不成立時拒絕。
這仍不能證明是整個範圍中最好的，得到相同結果的起始值太少時寫在 ``notes``。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.optimize
import scipy.stats

from labcontrol.analysis.linear import EPSILON
from labcontrol.analysis.quantities import Value, change, scalar, si
from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import Expression, is_variable_name, normalize
from labcontrol.core.units import Temperature, conversion, rescaled

_MOST_RANGES = 20  # 參數更多時，取樣已不足以代表整個範圍
_SAMPLES = 2048  # 取樣的點數，須是 2 的次方
_STARTS = 24  # 由幾個位置分別改善
_LOGARITHMIC = 100  # 上下限都是正數且相差超過這個倍數時，以對數取樣，例如 1 Ω 到 1 MΩ
_MET = 1e-12  # 限制條件的容許誤差：相對於兩邊的大小，或各參數移動範圍的這個比例所造成的變化
_NEAR = 1e-6  # 確認結果時，檢查的距離（以各參數的範圍為 1）
_AROUND = 1e-2  # 以這個距離內目標函數的變化，判斷剩下的變化率是否夠小
_FLAT = 1e-4  # 變化率和附近的平均變化率相比，小於這個比例時視為已到最佳的位置
_APART = 1e-2  # 兩組參數相距超過範圍的這個比例時，視為不同的結果
_JUMP = 0.1  # 極短的距離內，變化達到附近的這個比例時，視為不連續或趨近無限大
_TANGENTS = 200  # 確認結果時，最多使用幾條切線
_HUGE = 1e10  # 不能計算的點，以很差的數值代替，使求解器縮短步長


class OptimizationError(LabControlError):
    """問題不合規定、找不到符合限制條件的參數，或沒有收斂。"""


@dataclass(frozen=True)
class Range:
    """一個參數可以選擇的範圍，``low`` 與 ``high`` 都使用 ``unit``。

    溫度的單位須以 ``temperature`` 指明是溫度或溫差。
    """

    low: float
    high: float
    unit: str | None = None
    temperature: Temperature | None = None


@dataclass(frozen=True, eq=False)
class Slice:
    """只改變一個參數的結果。``at`` 由下限到上限，單位和範圍相同；``goal`` 的單位和目標相同，
    不能計算的位置是 NaN。``met`` 是符合全部限制條件的位置；``logarithmic`` 表示 ``at`` 以等比排列。
    """

    at: np.ndarray
    goal: np.ndarray
    met: np.ndarray
    logarithmic: bool


@dataclass(frozen=True, eq=False)
class Optimum:
    """最佳化的結果。

    ``value`` 是目標函數的值，``variables`` 是各參數，單位和範圍相同。``active`` 是剛好達到界線的
    限制條件，放寬它們可能得到更好的結果；``sides`` 是各限制條件左邊與右邊的值（SI），依寫出的順序。
    ``starts`` 組起始值中有 ``agreed`` 組得到相同的結果。
    """

    value: Variable
    variables: tuple[Variable, ...]
    active: tuple[str, ...]
    sides: tuple[tuple[float, float], ...]
    starts: int
    agreed: int
    notes: tuple[str, ...]
    _along: Callable[[int, int], Slice] = field(repr=False)

    def along(self, name: str, count: int = 1001) -> Slice:
        """只改變一個參數、其他固定在最佳值時，目標函數在整個範圍的變化。"""
        self[name]  # 名稱不存在時說明原因
        return self._along([v.name for v in self.variables].index(name), count)

    def __getitem__(self, name: str) -> Variable:
        for variable in self.variables:
            if variable.name == name:
                return variable
        raise OptimizationError(
            f"沒有參數「{name}」", fix=f"可用：{'、'.join(v.name for v in self.variables)}"
        )


def optimize(
    goal: str,
    ranges: Mapping[str, Range | tuple[float, float]],
    *,
    constraints: Sequence[str] = (),
    parameters: Mapping[str, Value] | None = None,
    maximize: bool = False,
    unit: str | None = None,
) -> Optimum:
    """在 ``ranges`` 的範圍內，找出使算式 ``goal`` 最小的參數；``maximize`` 改為最大。

    ``constraints`` 是限制條件，以 ``<=``、``>=`` 或 ``=`` 連接兩個算式；``parameters`` 是固定的值。
    例如體積固定時，表面積最小的圓柱::

        optimize("2 * pi * r**2 + 2 * pi * r * h",
                 {"r": Range(1, 50, "cm"), "h": Range(1, 50, "cm")},
                 constraints=["pi * r**2 * h = V"],
                 parameters={"V": Quantity(1, "L")}, unit="cm**2")

    有單位的量都先換算成 SI 再計算，沒有單位的數字直接使用。``unit`` 是目標函數值要使用的單位，
    沒有指定時是 SI 的數值。
    """
    wanted = _expression(goal)
    limits = tuple(_Constraint.parse(text) for text in constraints)
    spans = {
        _usable(name): _checked_range(name, one if isinstance(one, Range) else Range(*_pair(one)))
        for name, one in ranges.items()
    }
    constants = {
        _usable(name): scalar(name, value, OptimizationError)
        for name, value in (parameters or {}).items()
    }
    _check_names(wanted, limits, spans, constants, (len(ranges), len(parameters or {})))
    shown = None if unit is None else conversion(unit)  # 先檢查單位，不要等到計算完才拒絕
    problem = _Problem(
        wanted,
        limits,
        tuple(spans),
        np.array([si(low) for low, _ in spans.values()]),
        np.array([si(high) for _, high in spans.values()]),
        {name: si(one) for name, one in constants.items()},
        -1.0 if maximize else 1.0,
        np.ones(len(limits)),
    )
    found = _solved(problem)

    best = found.best
    raw = problem.raw(best.at)

    def restored(i: int, at: np.ndarray, x: np.ndarray) -> np.ndarray:
        """換回範圍的單位；兩端直接使用填寫的界限，避免捨入誤差。"""
        low, high = tuple(spans.values())[i]
        x = change(low).invert(x)
        return np.where(at == 0, low.values, np.where(at == 1, high.values, x))

    def goal_shown(size: np.ndarray) -> np.ndarray:
        size = size * problem.sign + 0.0
        return size if shown is None else shown.invert(size)

    def along(i: int, count: int) -> Slice:
        places = np.tile(best.at, (count, 1))
        places[:, i] = np.linspace(0, 1, count)
        points = problem.points(places)
        size = np.where(np.isfinite(points.goal), points.goal, np.nan)
        x = restored(i, places[:, i], problem.raw(places)[:, i])
        return Slice(x, goal_shown(size), points.met, bool(problem.wide[i]))

    variables = [
        Variable(name, restored(i, best.at[i], raw[i]), low.unit, temperature=low.temperature)
        for i, (name, (low, _)) in enumerate(spans.items())
    ]
    size = float(goal_shown(best.goal))
    notes = [
        *_result_notes(problem, found, variables),
        *_unit_notes(problem, spans, constants, unit),
    ]
    return Optimum(
        Variable("目標", np.asarray(size), unit),
        tuple(variables),
        tuple(one.text for one, tight in zip(limits, best.tight, strict=True) if tight),
        problem.sides(best.at),
        found.starts,
        found.agreed,
        tuple(notes),
        along,
    )


# --- 檢查輸入 ---


def _expression(text: str) -> Expression:
    if not isinstance(text, str):
        raise OptimizationError(f"{text!r} 不是算式", fix='以文字寫出算式，例如 "x**2 + y"')
    if re.search("[=<>≤≥]", normalize(text)):
        raise OptimizationError(
            f"算式「{text}」含有比較符號",
            fix="把條件放在 constraints，每個條件只使用一個 <=、>= 或 =",
        )
    return Expression(text)


def split_constraint(text: str) -> tuple[str, str, str]:
    """限制條件的左邊、比較符號與右邊；不檢查兩邊的算式。"""
    parts = []
    if isinstance(text, str):
        clean = normalize(text).replace("≤", "<=").replace("≥", ">=")
        parts = re.split("(<=|>=|==|=|<|>)", clean)
    if len(parts) != 3 or parts[1] in "<>":
        raise OptimizationError(
            f"限制條件 {text!r} 的寫法不正確",
            fix="以一個 <=、>= 或 = 連接兩個算式，例如 x + y <= 3；上下限分成兩個條件",
        )
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True, eq=False)
class _Constraint:
    """``low <= high``，或兩者相等。``swapped`` 表示寫成 ``high >= low``。"""

    text: str
    low: Expression
    high: Expression
    equal: bool
    swapped: bool

    @classmethod
    def parse(cls, text: str) -> _Constraint:
        parts = split_constraint(text)
        left, sign, right = Expression(parts[0]), parts[1], Expression(parts[2])
        swapped = sign == ">="
        low, high = (right, left) if swapped else (left, right)
        return cls("".join(parts), low, high, sign in ("=", "=="), swapped)

    @property
    def names(self) -> frozenset[str]:
        return self.low.names | self.high.names


def _usable(name: str) -> str:
    normal = checked_name(name)
    if not is_variable_name(normal):
        raise OptimizationError(
            f"「{name}」是算式中的函數或常數，不能當成名稱", fix="改用其他名稱，例如加上數字"
        )
    return normal


def _pair(one: object) -> tuple[float, float]:
    if not isinstance(one, tuple) or len(one) != 2:
        raise OptimizationError(
            f"範圍 {one!r} 不合規定", fix='寫成（下限, 上限），或 Range(下限, 上限, "單位")'
        )
    return one


def _checked_range(name: str, one: Range) -> tuple[Variable, Variable]:
    low, high = (
        scalar(
            name,
            Variable(checked_name(name), np.asarray(n), one.unit, None, one.temperature),
            OptimizationError,
        )
        for n in (one.low, one.high)
    )
    if not (low.values < high.values and math.isfinite(si(high) - si(low))):
        raise OptimizationError(
            f"「{name}」的範圍 {one.low} 到 {one.high} 不合規定",
            fix="讓下限小於上限；不需要調整時改成固定的值（parameters）",
        )
    return low, high


def _check_names(
    goal: Expression,
    limits: Sequence[_Constraint],
    spans: Mapping[str, object],
    constants: Mapping[str, object],
    given: tuple[int, int],
) -> None:
    if not spans:
        raise OptimizationError("沒有要調整的參數", fix="在 ranges 列出參數與範圍")
    if len(spans) > _MOST_RANGES:
        raise OptimizationError(
            f"有 {len(spans)} 個參數，超過上限 {_MOST_RANGES} 個",
            fix="把影響較小的改成固定的值（parameters）",
        )
    both = [name for name in constants if name in spans]
    if both or (len(spans), len(constants)) != given:
        repeated = f"「{'、'.join(both)}」" if both else ""
        raise OptimizationError(f"名稱{repeated}重複", fix="讓每個參數使用不同的名稱")
    used = goal.names.union(*(one.names for one in limits))
    unknown = sorted(used - set(spans) - set(constants))
    if unknown:
        raise OptimizationError(
            f"算式中的「{'、'.join(unknown)}」沒有定義",
            fix="在 ranges 填入範圍，或在 parameters 填入固定的值",
        )
    unused = [name for name in (*spans, *constants) if name not in used]
    if unused:
        raise OptimizationError(
            f"算式沒有用到「{'、'.join(unused)}」", fix="檢查名稱是否相同，或移除沒有用到的項目"
        )
    if not goal.names & set(spans):
        raise OptimizationError("目標函數沒有用到任何可以調整的參數", fix="檢查算式與參數的名稱")


# --- 計算 ---


@dataclass(frozen=True, eq=False)
class _Points:
    """許多點的計算結果；第一個維度是點。

    ``over`` 是各限制條件超出的量，負數是餘裕（只有不等式）；``sizes`` 是判斷它時的大小。
    ``met`` 是全部的限制條件都成立；``valid`` 是數值與導數都能計算。sqrt(x) 在 0 沒有導數，
    但仍可能是最好的點，因此 ``met`` 不要求導數。
    """

    at: np.ndarray
    goal: np.ndarray
    slope: np.ndarray
    over: np.ndarray
    slopes: np.ndarray
    sizes: np.ndarray
    missed: np.ndarray
    met: np.ndarray
    valid: np.ndarray

    def __getitem__(self, i: int) -> _Point:
        tight = np.abs(self.over[i]) <= 1e-6 * self.sizes[i]
        return _Point(
            self.at[i],
            float(self.goal[i]),
            self.slope[i],
            self.over[i],
            self.slopes[i],
            float(self.missed[i].sum()),
            bool(self.met[i]),
            bool(self.valid[i]),
            tight,
        )


@dataclass(frozen=True, eq=False)
class _Point:
    """``missed`` 是各限制條件還差多少的總和，大約是須移動的距離（以範圍為 1）。"""

    at: np.ndarray
    goal: float
    slope: np.ndarray
    over: np.ndarray
    slopes: np.ndarray
    missed: float
    met: bool
    valid: bool
    tight: np.ndarray


@dataclass(frozen=True, eq=False)
class _Problem:
    """計算時各參數的範圍都換成 0 到 1，因此和使用的單位無關；目標函數一律求最小。

    ``scales`` 是各限制條件在整個範圍中常見的變化，用來比較不同的點還差多少。
    """

    goal: Expression
    limits: tuple[_Constraint, ...]
    names: tuple[str, ...]
    low: np.ndarray
    high: np.ndarray
    constants: Mapping[str, float]
    sign: float
    scales: np.ndarray

    @property
    def equal(self) -> np.ndarray:
        return np.array([one.equal for one in self.limits], dtype=bool)

    def raw(self, at: np.ndarray) -> np.ndarray:
        return self._stretched(at)[0]

    def _stretched(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """實際的參數，以及它對 0 到 1 的座標的導數。"""
        wide = self.wide
        ratio = np.log(np.where(wide, self.high, 1.0) / np.where(wide, self.low, 1.0))
        x = np.where(wide, self.low * np.exp(at * ratio), self.low + at * (self.high - self.low))
        x = np.where(at >= 1, self.high, np.clip(x, self.low, self.high))
        return x, np.where(wide, x * ratio, self.high - self.low)

    @property
    def wide(self) -> np.ndarray:
        return (self.low > 0) & (self.high / _LOGARITHMIC > self.low)

    def points(self, at: np.ndarray) -> _Points:
        """``at`` 的每一列是一個點。"""
        x, stretch = self._stretched(at)
        inputs = {**self.constants, **dict(zip(self.names, x.T, strict=True))}

        def evaluated(expression: Expression) -> tuple[np.ndarray, np.ndarray]:
            value, slopes = expression.derivatives(
                inputs, expression.names.intersection(self.names)
            )
            table = np.zeros(at.shape)
            for name, slope in slopes.items():
                table[:, self.names.index(name)] = slope
            return np.broadcast_to(value, len(at)), table * stretch

        count = len(self.limits)
        over, sizes = np.zeros((len(at), count)), np.ones((len(at), count))
        slopes = np.zeros((len(at), count, len(self.names)))
        with np.errstate(all="ignore"):
            goal, slope = evaluated(self.goal)
            for i, one in enumerate(self.limits):
                (low, low_slope), (high, high_slope) = evaluated(one.low), evaluated(one.high)
                over[:, i], slopes[:, i] = low - high, low_slope - high_slope
                moved = np.abs(slopes[:, i]).sum(axis=1)
                moved[~np.isfinite(moved)] = 0.0
                sizes[:, i] = np.max([np.abs(low), np.abs(high), moved], axis=0)
            usable = np.isfinite(goal)
            valid = (
                usable
                & np.isfinite(over).all(axis=1)
                & np.isfinite(slope).all(axis=1)
                & np.isfinite(slopes).all(axis=(1, 2))
            )
            beyond = np.where(self.equal, np.abs(over), np.maximum(over, 0.0))
            missed = beyond / self.scales
        met = usable & (beyond <= _MET * sizes).all(axis=1)
        return _Points(
            at, self.sign * goal, self.sign * slope, over, slopes, sizes, missed, met, valid
        )

    def sides(self, at: np.ndarray) -> tuple[tuple[float, float], ...]:
        """各限制條件左邊與右邊的值。"""
        inputs = {**self.constants, **dict(zip(self.names, self.raw(at), strict=True))}
        found = []
        for one in self.limits:
            low, high = float(one.low.array(inputs)), float(one.high.array(inputs))
            found.append((high, low) if one.swapped else (low, high))
        return tuple(found)

    def point(self, at: np.ndarray) -> _Point:
        return self.points(at[None])[0]


# --- 求解 ---


@dataclass(frozen=True, eq=False)
class _Found:
    """``other`` 是另一組相距很遠、結果相同的參數。"""

    best: _Point
    starts: int
    agreed: int
    other: _Point | None


def _solved(problem: _Problem) -> _Found:
    count = len(problem.names)
    grid = scipy.stats.qmc.Sobol(count, rng=np.random.default_rng(1)).random(_SAMPLES)
    samples = problem.points(grid)
    if not samples.valid.any():
        raise OptimizationError(
            "範圍內的算式都不能計算",
            fix="檢查是否除以 0、超出定義域或數值太大，並確認各參數的範圍與單位",
        )
    changes = np.abs(samples.slopes[samples.valid]).sum(axis=2)
    # 條件可能在大部分的範圍中幾乎不變，因此另外以最大的變化限制尺度的下限。
    scales = np.maximum(np.median(changes, axis=0), 1e-6 * changes.max(axis=0))
    problem = replace(problem, scales=np.where(scales > 0, scales, 1.0))
    samples = problem.points(grid)
    starts = _starts(samples)
    ends = [_improved(problem, start) for start in starts]
    met = sorted((end for end in ends if end.met), key=lambda end: end.goal)
    if not met:
        raise _unmet(problem, min(ends, key=lambda end: end.missed))
    best, around = _confirmed(problem, met[0])
    best = _snapped(problem, best)
    same = 1e-6 * around + 1e-12 * abs(best.goal)
    equal = [end for end in met if end.goal <= best.goal + same]
    other = max(equal, key=lambda end: _distance(end, best), default=best)
    return _Found(
        best,
        len(starts),
        max(len(equal), 1),
        other if _distance(other, best) > _APART else None,
    )


def _confirmed(problem: _Problem, one: _Point) -> tuple[_Point, float]:
    """再改善到捨入誤差的程度，並確認附近沒有更好的方向；另外傳回附近的變化。"""
    for _ in range(5):
        one = min(one, _descended(problem, one.at, 1e-15, 300), key=_order)
        around = _variation(problem, one, _AROUND)
        better = _better(problem, one, around)
        if better is one:
            return one, around
        if better is None:
            break
        one = better
    raise OptimizationError(
        f"沒有收斂，停在 {_listed(problem, one)}，目標函數是 {problem.sign * one.goal:.6g}",
        fix="目標函數可能在這附近變成無限大，或有不連續的變化；檢查算式，或縮小參數的範圍",
    )


def _distance(one: _Point, other: _Point) -> float:
    return float(np.abs(one.at - other.at).max())


def _starts(samples: _Points) -> list[np.ndarray]:
    """三分之一是最好的點，三分之一最接近符合限制條件，其餘平均分布；彼此保持距離。"""
    valid = np.flatnonzero(samples.valid)
    missed = samples.missed.sum(axis=1)
    met = valid[samples.met[valid]]
    orders = (
        met[np.argsort(samples.goal[met], kind="stable")],
        valid[np.lexsort((samples.goal[valid], missed[valid]))],
        valid,
    )
    spacing = 0.5 * _SAMPLES ** (-1 / samples.at.shape[1])
    chosen: list[np.ndarray] = []
    for k, order in enumerate(orders, start=1):
        for i in order:
            if len(chosen) >= k * _STARTS // 3:
                break
            if all(np.abs(samples.at[i] - one).max() > spacing for one in chosen):
                chosen.append(samples.at[i])
    return chosen


def _improved(problem: _Problem, start: np.ndarray) -> _Point:
    """由一個位置改善；找不到符合限制條件的點時，傳回最接近的點。"""
    end = _descended(problem, start)
    if end.met:
        return end
    nearest = _nearest(problem, start)
    return min(_descended(problem, nearest.at), nearest, end, key=_order)


def _order(one: _Point) -> tuple[bool, float]:
    """先比較是否符合限制條件，再比較目標函數或還差多少。"""
    return not one.met, one.goal if one.met else (one.missed if one.valid else math.inf)


def _descended(
    problem: _Problem, start: np.ndarray, change: float = 1e-11, rounds: int = 100
) -> _Point:
    """以逐次二次規劃改善，傳回途中最好的點；改善的量小於 ``change`` 時停止。"""
    best = begin = problem.point(start)
    if not begin.valid:
        return begin
    # 各式除以起始位置的變化率，使大小接近 1。
    goal_size = float(np.abs(begin.slope).max()) + 1e-6 * abs(begin.goal) or 1.0
    sizes = np.abs(begin.slopes).max(axis=1)
    sizes[sizes == 0] = 1.0
    last = begin

    def at(x: np.ndarray) -> _Point:
        nonlocal best, last
        if not np.array_equal(x, last.at):
            last = problem.point(np.clip(x, 0.0, 1.0))
            best = min(best, last, key=_order)
        return last

    def goal(x: np.ndarray) -> float:
        one = at(x)
        return (one.goal - begin.goal) / goal_size if one.valid else _HUGE

    def room(x: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        one = at(x)
        return (-one.over / sizes)[chosen] if one.valid else np.full(chosen.sum(), -_HUGE)

    def slopes(x: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        return np.nan_to_num((-at(x).slopes / sizes[:, None])[chosen])

    limits = [
        {"type": kind, "fun": room, "jac": slopes, "args": (chosen,)}
        for kind, chosen in (("eq", problem.equal), ("ineq", ~problem.equal))
        if chosen.any()
    ]
    with np.errstate(all="ignore"):
        result = scipy.optimize.minimize(
            goal,
            start,
            jac=lambda x: np.nan_to_num(at(x).slope / goal_size),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(start),
            constraints=limits,
            options={"ftol": change, "maxiter": rounds},
        )
    if np.isfinite(result.x).all():
        best = min(best, _restored(problem, problem.point(np.clip(result.x, 0, 1))), key=_order)
    return best


def _nearest(problem: _Problem, start: np.ndarray) -> _Point:
    """不管目標函數，只減少違反限制條件的程度。"""

    def missed(x: np.ndarray) -> np.ndarray:
        one = problem.points(x[None])
        return one.missed[0] if one.valid[0] else np.full(len(problem.limits), _HUGE)

    with np.errstate(all="ignore"):
        result = scipy.optimize.least_squares(
            missed, np.clip(start, 1e-9, 1 - 1e-9), bounds=(0.0, 1.0), xtol=1e-14, ftol=1e-14
        )
    return problem.point(result.x)


def _restored(problem: _Problem, one: _Point) -> _Point:
    """以最小的移動，修正剩下的少量違反。"""
    for _ in range(8):
        if one.met or not one.valid:
            break
        broken = np.where(problem.equal, one.over != 0, one.over > 0)
        lengths = np.abs(one.slopes[broken]).max(axis=1)
        if not lengths.all():
            break
        with np.errstate(all="ignore"):  # 幾乎沒有斜率時，步長可能溢位
            step = scipy.optimize.lsq_linear(
                one.slopes[broken] / lengths[:, None],
                -one.over[broken] / lengths,
                bounds=(-one.at - 1e-300, 1 - one.at + 1e-300),
                tol=1e-14,
            ).x
        new = problem.point(np.clip(one.at + step, 0, 1))
        if not new.valid or new.missed >= one.missed:
            break
        one = new
    return one


def _better(problem: _Problem, one: _Point, around: float) -> _Point | None:
    """附近沒有更好的方向時傳回 ``one`` 本身，有的話傳回更好的點；不能判斷時是 None。

    以線性近似找出能改善最多的移動，再計算實際的結果。沒有改善時，表示中間有 max 或 abs 的轉折，
    把那裡的切線也加入後重新計算，直到線性近似也不能改善為止。
    """
    noise = 64 * EPSILON * abs(one.goal)
    if _variation(problem, one, _NEAR) > _JUMP * around + noise:
        return None
    count = len(one.at)
    enough = _FLAT * around * _NEAR / _AROUND + noise
    offsets = np.vstack([np.zeros(count), np.eye(count), -np.eye(count)])
    places = np.clip(one.at + _NEAR * offsets, 0, 1)
    for _ in range(_TANGENTS):
        points = problem.points(places)
        met = np.flatnonzero(points.met)
        if len(met) and points.goal[met].min() < one.goal - enough:
            return points[int(met[np.argmin(points.goal[met])])]
        step, expected = _first_order(problem, one, points)
        if expected <= enough:
            return one
        place = np.clip(one.at + step, 0, 1)
        new = _restored(problem, problem.point(place))
        if new.met and new.goal < one.goal - max(expected / 10, enough):
            return new
        places = np.vstack([places, place])
    return None


def _first_order(problem: _Problem, one: _Point, points: _Points) -> tuple[np.ndarray, float]:
    """在 ``_NEAR`` 的距離內，依各點的切線能改善最多的移動，以及改善的量。

    目標函數與不等式取全部切線中最大的，因此能表示轉折兩側的斜率。
    """
    good = np.flatnonzero(points.valid)
    count = len(one.at)
    slope = points.slope[good]
    # 未知數是移動量（以 _NEAR 為 1）與目標函數的改變量（以 size 為 1）。
    size = float(np.abs(slope).max(initial=0.0)) * _NEAR
    if size == 0:
        return np.zeros(count), 0.0
    moved = points.at[good] - one.at
    begin = points.goal[good] - one.goal - (slope * moved).sum(axis=1)
    rows, limits = [np.column_stack([slope * _NEAR / size, -np.ones(len(good))])], [-begin / size]
    equal_rows: list[np.ndarray] = []
    equal_limits: list[np.ndarray] = []
    for i, equal in enumerate(problem.equal):
        chosen = slice(0, 1) if equal else slice(None)
        table = points.slopes[good, i][chosen]
        length = float(np.abs(table).max()) * _NEAR
        if length == 0:
            continue
        rest = points.over[good, i][chosen] - (table * moved[chosen]).sum(axis=1)
        row = np.column_stack([table * _NEAR / length, np.zeros(len(table))])
        (equal_rows if equal else rows).append(row)
        (equal_limits if equal else limits).append(-rest / length)
    ends = [(max(-1.0, -a / _NEAR), min(1.0, (1 - a) / _NEAR)) for a in one.at.tolist()]
    result = scipy.optimize.linprog(
        [0.0] * count + [1.0],
        np.vstack(rows),
        np.concatenate(limits),
        np.vstack(equal_rows) if equal_rows else None,
        np.concatenate(equal_limits) if equal_limits else None,
        [*ends, (None, None)],
        method="highs",
    )
    if result.x is None:  # 只能停在原處
        return np.zeros(count), 0.0
    return result.x[:-1] * _NEAR, max(0.0, -float(result.x[-1]) * size)


def _variation(problem: _Problem, one: _Point, reach: float) -> float:
    """各參數移動 ``reach`` 時，目標函數最多改變多少。"""
    steps = reach * np.vstack([np.eye(len(one.at)), -np.eye(len(one.at))])
    around = problem.points(np.clip(one.at + steps, 0, 1))
    return float(np.abs(around.goal[around.valid] - one.goal).max(initial=0.0))


def _snapped(problem: _Problem, one: _Point) -> _Point:
    """和範圍的界限只差捨入誤差的參數，直接使用界限。"""
    at = np.where(one.at < 1e-8, 0.0, np.where(one.at > 1 - 1e-8, 1.0, one.at))
    new = problem.point(at)
    close = new.goal <= one.goal + 1e-7 * abs(one.goal)
    return new if new.met and close else one


def _listed(problem: _Problem, one: _Point) -> str:
    values = zip(problem.names, problem.raw(one.at), strict=True)
    return "、".join(f"{name} = {value:.4g}" for name, value in values) + "（SI 單位）"


def _unmet(problem: _Problem, one: _Point) -> OptimizationError:
    points = problem.points(one.at[None])
    broken = [
        f"「{limit.text}」"
        for limit, missed in zip(problem.limits, points.missed[0], strict=True)
        if not missed <= 1e-9
    ]
    return OptimizationError(
        f"找不到符合全部限制條件的參數；最接近的是 {_listed(problem, one)}，"
        f"仍違反{'、'.join(broken or [f'「{limit.text}」' for limit in problem.limits])}",
        fix="確認條件是否互相矛盾、單位是否正確，並放寬條件或參數的範圍",
    )


# --- 說明 ---


def _result_notes(problem: _Problem, found: _Found, variables: Sequence[Variable]) -> list[str]:
    notes = []
    at_end = [
        name for name, at in zip(problem.names, found.best.at, strict=True) if at in (0.0, 1.0)
    ]
    if at_end:
        notes.append(f"「{'、'.join(at_end)}」停在範圍的界限；放寬範圍可能得到更好的結果")
    if found.other is not None:
        raw = problem.raw(found.other.at)
        other = "、".join(
            f"{one.name} = {float(change(one).invert(x)):.4g}"
            + (f" {one.unit}" if one.unit else "")
            for one, x in zip(variables, raw, strict=True)
        )
        notes.append(f"最佳的參數不只一組，例如 {other} 的結果相同；可以增加條件來選擇")
    if found.agreed < 3:
        notes.append(
            f"{found.starts} 組起始值中只有 {found.agreed} 組得到這個結果，其餘停在較差的位置，"
            "或不符合限制條件，因此可能還有更好的參數；縮小範圍後再計算一次"
        )
    return notes


def _unit_notes(
    problem: _Problem,
    spans: Mapping[str, tuple[Variable, Variable]],
    constants: Mapping[str, Variable],
    unit: str | None,
) -> list[str]:
    """改用另一組單位後，同一個算式在各處的倍數必須相同，並等於它的單位的倍數。"""
    units = {name: low.unit for name, (low, _) in spans.items()}
    units |= {name: one.unit for name, one in constants.items()}
    missing = [name for name, one in units.items() if one is None]
    if len(missing) == len(units) and unit is None:
        return []
    if missing:
        return [f"「{'、'.join(missing)}」沒有指定單位，因此沒有檢查算式的單位"]
    *factors, goal_factor = rescaled([*(str(one) for one in units.values()), unit or "1"])
    ratios = dict(zip(units, factors, strict=True))
    grid = scipy.stats.qmc.Sobol(len(spans), rng=np.random.default_rng(3)).random(64)
    inputs = {**problem.constants, **dict(zip(problem.names, problem.raw(grid).T, strict=True))}
    changed = {name: value * ratios[name] for name, value in inputs.items()}

    def factor(expression: Expression) -> float | None:
        """算式的倍數；各處不同時是 None，一直是 0 時是 NaN（可以是任何單位）。"""
        before, after = expression.array(inputs), expression.array(changed)
        with np.errstate(all="ignore"):
            found = np.atleast_1d(after / before)[np.atleast_1d(before != 0)]
        found = found[np.isfinite(found)]
        if not len(found):
            return math.nan
        return float(found[0]) if np.ptp(found) <= 1e-6 * abs(found[0]) else None

    def same(one: float | None, other: float | None) -> bool:
        if one is None or other is None:
            return False
        return math.isnan(one) or math.isnan(other) or math.isclose(one, other, rel_tol=1e-6)

    goal = factor(problem.goal)
    wrong = []
    if not same(goal, goal if unit is None else goal_factor):
        wrong.append(problem.goal.text)
    wrong += [one.text for one in problem.limits if not same(factor(one.low), factor(one.high))]
    if not wrong:
        return []
    return [
        f"「{'」、「'.join(wrong)}」的單位不一致：確認算式與各參數的單位；"
        "算式中的數字若代表有單位的量，須是 SI 的數值，或改用固定的值（parameters）並指定單位"
    ]
