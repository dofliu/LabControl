"""內插：由已知的資料點計算兩點之間的值，把不同時刻的時間序列換到相同的時刻，或只取出一段時間。

只計算資料範圍以內的值，不外插。結果可能不可靠的情形寫在 ``notes``。
資料含有明顯的量測誤差時應使用擬合（``fitting``）：內插的曲線通過每一點，也包含誤差。
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError

MAX_SAMPLES = 10_000_000  # 避免步長填錯時用完記憶體
_LONG_GAP = 5  # 間隔超過一般間隔的幾倍時，視為中間缺少資料
_OVERSHOOT = 0.1  # 樣條超出相鄰兩點的量，達到全部變化範圍的幾倍時提醒
_SAME_POINT = 1e-9  # 和資料點的距離小於間隔的這個比例時，視為同一點


class InterpolationError(LabControlError):
    """資料不能用於內插，或要求的位置沒有資料。"""


class Method(enum.Enum):
    """兩個資料點之間的計算方式；每一種都通過全部的資料點。"""

    LINEAR = "線性"
    MONOTONE = "保形三次"  # 不超出相鄰兩點，也不產生原本沒有的起伏
    SPLINE = "三次樣條"  # 一次與二次導數連續
    PREVIOUS = "沿用前值"  # 保持到下一個資料點，適合開關、列舉與數位輸出


_LEAST_POINTS = {Method.LINEAR: 2, Method.MONOTONE: 2, Method.SPLINE: 4, Method.PREVIOUS: 1}


@dataclass(frozen=True, eq=False)
class Interpolated:
    """內插的結果。"""

    value: Variable
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Section:
    """取出的一段時間，順序和輸入相同；各變數保留自己的時刻。"""

    variables: tuple[Variable, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Resampled:
    """相同時刻的時間序列，順序和輸入相同；``time`` 是共用的時刻，單位為秒。"""

    variables: tuple[Variable, ...]
    time: np.ndarray
    notes: tuple[str, ...]


def interpolate(
    x: Variable | None,
    y: Variable,
    at: Variable,
    method: Method = Method.LINEAR,
    *,
    outside_as_nan: bool = False,
) -> Interpolated:
    """由資料點 ``(x, y)`` 計算 x 是 ``at`` 時的 y。x 是 None 時使用 y 的時間。

    x 不必排序，但不可重複。y 的每一筆可以是純量、向量或矩陣。``at`` 的單位會換算成 x 的單位；
    ``at`` 是時間序列時，結果也是。超出資料範圍時拒絕，``outside_as_nan`` 表示改為 NaN。
    """
    series = x is None
    if x is None:
        if y.time is None:
            raise InterpolationError(f"「{y.name}」不是時間序列，沒有時間可以當成 x", fix="指定 x")
        x = Variable("時間", y.time, "s", y.time)
    if x.time is not None and y.time is not None and not np.array_equal(x.time, y.time):
        raise InterpolationError(
            f"「{x.name}」和「{y.name}」的時刻不同",
            fix="先以「時間整理」（resample）換到相同的時刻",
        )
    at = at.matched(x)
    for variable in (x, at):
        _check_position(variable)
    if x.values.ndim == 0 or y.values.ndim == 0 or len(x.values) != len(y.values):
        counts = [np.atleast_1d(v.values).shape[0] for v in (x, y)]
        raise InterpolationError(
            f"「{x.name}」有 {counts[0]} 筆，「{y.name}」有 {counts[1]} 筆",
            fix="讓兩者的筆數相同，且各是一個陣列",
        )
    order = np.argsort(x.values, kind="stable")
    known = x.values[order]
    same = np.flatnonzero(known[1:] == known[:-1])
    if len(same):
        first, second = order[same[0]] + 1, order[same[0] + 1] + 1
        raise InterpolationError(
            f"「{x.name}」的第 {first} 筆與第 {second} 筆都是 {float(known[same[0]])!r}，"
            "不能決定該處的值",
            fix="移除重複的資料或取平均；重複量測的資料適合改用擬合",
        )
    points, notes = _Points.of(y, known, y.values[order], method, x.name)

    wanted = np.atleast_1d(at.values)
    if not len(wanted):
        raise InterpolationError(f"「{at.name}」沒有資料", fix="選擇有資料的變數")
    inside, wanted = points.locate(wanted)
    missing = np.flatnonzero(~inside)
    if len(missing):
        message = (
            f"「{at.name}」有 {len(missing)} 個值超出「{x.name}」的範圍"
            f" {points.x[0]:.6g} 到 {points.x[-1]:.6g}，"
            f"第一個是第 {missing[0] + 1} 筆的 {float(np.atleast_1d(at.values)[missing[0]]):.6g}"
        )
        if not outside_as_nan or y.values.dtype.kind not in "fc":
            only = "" if y.values.dtype.kind in "fc" else "；布林與列舉不能以 NaN 表示"
            raise InterpolationError(
                message + only,
                fix="縮小範圍或增加資料"
                + ("" if only else "，或把這些位置填入 NaN（outside_as_nan=True）"),
            )
        notes.append(message + "，已填入 NaN")
    fill = np.nan if len(missing) else 0
    result = np.full((len(wanted), *y.values.shape[1:]), fill, y.values.dtype)
    result[inside], more = points.evaluate(wanted[inside], gaps=series)
    notes += more
    if at.values.ndim == 0:
        result = result[0]
    return Interpolated(
        replace(y, name=f"{y.name}_內插", values=result, time=at.time), tuple(notes)
    )


def select_time(
    variables: Variable | Sequence[Variable],
    start: float | None = None,
    stop: float | None = None,
    *,
    from_zero: bool = False,
) -> Section:
    """只保留 ``start`` 到 ``stop`` 秒的資料，包含兩端；None 表示到資料的一端。數值不變。

    ``from_zero`` 表示把時間減去 ``start``；沒有指定 ``start``，或資料都在它之後時，減去最早的一筆。
    全部的變數減去相同的時間，因此先後關係不變。
    """
    given = _series(variables)
    for name, limit in (("開始", start), ("結束", stop)):
        if limit is not None and not (_is_number(limit) and math.isfinite(limit)):
            raise InterpolationError(f"{name}的時間 {limit!r} 不合規定", fix="使用以秒為單位的數字")
    if start is not None and stop is not None and start >= stop:
        raise InterpolationError(
            f"開始的時間 {start:.6g} 秒沒有早於結束的 {stop:.6g} 秒", fix="讓開始早於結束"
        )
    low, high = -math.inf if start is None else start, math.inf if stop is None else stop
    parts, notes = [], []
    for variable in given:
        time = variable.time
        assert time is not None
        margin = _margin(time)  # 例如 3 * 0.1 略大於 0.3，仍視為 0.3
        inside = (time >= low - margin) & (time <= high + margin)
        if not inside.any():
            raise InterpolationError(
                f"「{variable.name}」在指定的時段沒有資料，它的時間是 {time[0]:.6g} 到"
                f" {time[-1]:.6g} 秒",
                fix="把開始與結束改到這個範圍",
            )
        short = [
            text
            for text, wrong in (
                (f"由 {time[0]:.6g} 秒才開始", start is not None and time[0] - margin[0] > low),
                (f"只到 {time[-1]:.6g} 秒", stop is not None and time[-1] + margin[-1] < high),
            )
            if wrong
        ]
        if short:
            notes.append(f"「{variable.name}」的資料{'，'.join(short)}，沒有包含整個指定的時段")
        parts.append((variable, inside, time[inside]))
    zero = max(low, min(float(v.time[0]) for v in given)) if from_zero else 0.0
    return Section(
        tuple(
            replace(
                variable,
                name=f"{variable.name}_區段",
                values=variable.values[inside],
                time=np.maximum(time - zero, 0.0) if from_zero else time,
            )
            for variable, inside, time in parts
        ),
        tuple(notes),
    )


def _series(variables: Variable | Sequence[Variable]) -> list[Variable]:
    """確認都是有資料的時間序列。"""
    given = [variables] if isinstance(variables, Variable) else list(variables)
    if not given:
        raise InterpolationError("沒有指定變數", fix="至少指定一個時間序列")
    for variable in given:
        if variable.time is None:
            raise InterpolationError(
                f"「{variable.name}」不是時間序列", fix="使用有時間的變數，或改用 interpolate"
            )
        if not len(variable.time):
            raise InterpolationError(f"「{variable.name}」沒有資料", fix="選擇有資料的變數")
    return given


def resample(
    variables: Variable | Sequence[Variable],
    *,
    step: float | None = None,
    like: Variable | None = None,
    method: Method = Method.LINEAR,
) -> Resampled:
    """把時間序列換到相同的時刻，只保留全部變數都有資料的時段。

    ``step`` 是固定的間隔（秒），由共同時段的起點開始；``like`` 表示使用這個變數的時刻。
    兩者指定一個。布林與列舉一律沿用前值，其他變數使用 ``method``。
    """
    given = _series(variables)
    if (step is None) == (like is None):
        raise InterpolationError(
            "step 與 like 必須指定其中一個", fix="固定的間隔使用 step，沿用其他變數的時刻使用 like"
        )
    if like is not None:
        _series(like)

    notes: list[str] = []
    series = []
    for variable in given:
        assert variable.time is not None
        discrete = variable.values.dtype.kind not in "fc"
        used = Method.PREVIOUS if discrete else method
        points, more = _Points.of(variable, variable.time, variable.values, used, "時間")
        series.append(points)
        notes += more
    start = max(points.x[0] for points in series)
    stop = min(points.x[-1] for points in series)
    if start > stop:
        latest = next(p for p in series if p.x[0] == start)
        earliest = next(p for p in series if p.x[-1] == stop)
        raise InterpolationError(
            f"沒有共同的時段：「{latest.y.name}」由 {start:.6g} 秒開始，"
            f"「{earliest.y.name}」到 {stop:.6g} 秒為止",
            fix="確認各變數的時間使用相同的起點",
        )
    if like is not None:
        assert like.time is not None
        time = like.time[(like.time >= start) & (like.time <= stop)]
        if not len(time):
            raise InterpolationError(
                f"「{like.name}」在共同的時段 {start:.6g} 到 {stop:.6g} 秒沒有資料",
                fix="改用其他變數的時刻，或以 step 指定間隔",
            )
        if len(time) < len(like.time):
            notes.append(
                f"「{like.name}」的 {len(like.time)} 個時刻中，有 {len(like.time) - len(time)} 個"
                "不在全部變數共同的時段，沒有使用"
            )
    else:
        time = even_times(start, stop, step)

    results = []
    for points in series:
        inside = points.x[(points.x >= time[0]) & (points.x <= time[-1])]
        if len(inside) > 1.1 * len(time) + 1:
            notes.append(
                f"「{points.y.name}」在這段時間有 {len(inside)} 筆，只取 {len(time)} 個時刻："
                "較短的變化會遺失，較高的頻率會變成不存在的低頻；需要時先濾波，或縮小間隔"
            )
        values, more = points.evaluate(points.locate(time)[1], gaps=True)
        notes += more
        y = points.y
        results.append(replace(y, name=f"{y.name}_重取樣", values=values, time=time))
    shared = results[0].time
    assert shared is not None
    return Resampled(tuple(results), shared, tuple(notes))


def even_times(start: float, stop: float, step: float | None) -> np.ndarray:
    """由 ``start`` 開始、間隔 ``step`` 秒，不超過 ``stop`` 的時刻。"""
    if not _is_number(step) or not math.isfinite(step) or step <= 0:  # type: ignore[arg-type,operator]
        raise InterpolationError(f"間隔 {step!r} 不合規定", fix="使用大於 0 的秒數")
    interval = float(step)  # type: ignore[arg-type]
    # 稍微加長，避免捨入誤差使最後一筆消失。
    ratio = (stop - start + 4 * float(np.spacing(max(abs(start), abs(stop))))) / interval
    if ratio >= MAX_SAMPLES:
        raise InterpolationError(
            f"間隔 {interval:.6g} 秒會產生超過 {MAX_SAMPLES:,} 筆資料",
            fix="增加間隔，單位是秒，或先縮短資料的時段",
        )
    count = math.floor(ratio) + 1
    time = np.minimum(start + interval * np.arange(count), stop)
    if (np.diff(time) <= 0).any():
        raise InterpolationError(
            f"間隔 {interval:.6g} 秒太小，在 {start:.6g} 秒附近無法表示",
            fix="增加間隔，或先把時間減去起點",
        )
    return time


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _margin(x: np.ndarray) -> np.ndarray:
    """和各資料點相差多少以內時，視為捨入誤差造成的同一點。"""
    if len(x) > 1:
        steps = np.diff(x)
        nearest = np.minimum(np.append(steps, steps[-1]), np.insert(steps, 0, steps[0]))
    else:
        nearest = np.zeros(1)
    return np.maximum(_SAME_POINT * nearest, 4 * np.spacing(np.abs(x)))


def missing_fix(variable: Variable) -> str:
    """不接受缺值時的修正方式；沒有時間的資料不能由前後的資料推測。"""
    if variable.time is None:
        return "在檔案中刪除有缺值的行，再重新匯入；各變數要刪除相同的筆"
    return "缺值先以「時間整理」（resample）換成固定的間隔，由前後的資料內插"


def _check_position(variable: Variable) -> None:
    if variable.values.dtype != np.float64 or variable.values.ndim > 1:
        raise InterpolationError(
            f"「{variable.name}」的每一筆不是一個實數", fix="使用一維的實數陣列"
        )
    bad = np.flatnonzero(~np.isfinite(variable.values))
    if len(bad):
        raise InterpolationError(
            f"「{variable.name}」含有 {len(bad)} 個 NaN 或無限大，第一個在第 {bad[0] + 1} 筆",
            fix=missing_fix(variable),
        )


@dataclass(frozen=True, eq=False)
class _Points:
    """可以使用的資料點，``x`` 嚴格遞增；``y`` 是原本的變數。"""

    y: Variable
    x: np.ndarray
    values: np.ndarray
    method: Method

    @classmethod
    def of(
        cls, y: Variable, x: np.ndarray, values: np.ndarray, method: Method, axis: str
    ) -> tuple[_Points, list[str]]:
        """移除缺值，並確認資料適合這個方法。"""
        if not isinstance(method, Method):
            raise InterpolationError(
                f"沒有內插方法 {method!r}",
                fix="使用 " + "、".join(f"Method.{m.name}（{m.value}）" for m in Method),
            )
        kind = values.dtype.kind
        if kind not in "fc" and method is not Method.PREVIOUS:
            raise InterpolationError(
                f"「{y.name}」是布林或列舉，兩筆之間的值沒有意義", fix="使用 Method.PREVIOUS"
            )
        if kind == "c" and method is Method.MONOTONE:
            raise InterpolationError(
                f"「{y.name}」是複數，沒有大小順序，不能使用保形三次",
                fix="使用 Method.LINEAR 或 Method.SPLINE，或把實部與虛部拆成兩個變數",
            )
        notes = []
        if kind in "fc":
            rows = values.reshape(len(values), -1)
            if np.isinf(rows).any():
                first = np.flatnonzero(np.isinf(rows).any(axis=1))[0]
                raise InterpolationError(
                    f"「{y.name}」在{axis} {float(x[first]):.6g} 處是無限大", fix="先移除這些資料"
                )
            missing = np.isnan(rows).any(axis=1)
            if missing.any():
                notes.append(
                    f"「{y.name}」有 {np.count_nonzero(missing)} 筆含有 NaN，已略過，由前後的資料內插"
                )
                x, values = x[~missing], values[~missing]
        least = _LEAST_POINTS[method]
        if len(x) < least:
            raise InterpolationError(
                f"「{y.name}」只有 {len(x)} 筆可以使用的資料，{method.value}至少需要 {least} 筆",
                fix="增加資料"
                + ("，或改用保形三次（Method.MONOTONE）" if method is Method.SPLINE else ""),
            )
        return cls(y, x, values, method), notes

    def locate(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """各位置是否在範圍內，以及移除捨入誤差後的位置。

        例如 ``3 * 0.1`` 略大於 0.3；不修正時，沿用前值會取到相差一筆的資料。
        """
        after = np.searchsorted(self.x, at).clip(1, max(len(self.x) - 1, 1))
        after = np.minimum(after, len(self.x) - 1)
        before = np.maximum(after - 1, 0)
        closest = np.where(at - self.x[before] < self.x[after] - at, before, after)
        point = self.x[closest]
        moved = np.where(np.abs(at - point) <= _margin(self.x)[closest], point, at)
        return (moved >= self.x[0]) & (moved <= self.x[-1]), moved

    def evaluate(self, at: np.ndarray, *, gaps: bool) -> tuple[np.ndarray, list[str]]:
        """計算 ``at`` 的值，必須都在範圍內；``gaps`` 表示檢查中間是否缺少資料。"""
        before = np.searchsorted(self.x, at, side="right") - 1
        exact = self.x[before] == at
        if self.method is Method.PREVIOUS:
            result = self.values[before]
        else:
            with np.errstate(all="ignore"):
                result = self._between(at, np.minimum(before, len(self.x) - 2))
            result[exact] = self.values[before[exact]]  # 資料點的值不受捨入誤差影響
            if not np.isfinite(result).all():
                raise InterpolationError(
                    f"「{self.y.name}」的計算結果超出浮點數的範圍", fix="改用大小較適中的單位"
                )
        notes = self._gap_note(at, before, exact) if gaps else []
        if self.method is Method.SPLINE:
            notes += self._overshoot_note(at, result, before, exact)
        return result, notes

    def _between(self, at: np.ndarray, left: np.ndarray) -> np.ndarray:
        if self.method is Method.SPLINE:
            return CubicSpline(self.x, self.values)(at)
        if self.method is Method.MONOTONE:
            return PchipInterpolator(self.x, self.values)(at)
        weight = (at - self.x[left]) / (self.x[left + 1] - self.x[left])
        weight = weight.reshape(-1, *[1] * (self.values.ndim - 1))
        start, end = self.values[left], self.values[left + 1]
        return start + weight * (end - start)

    def _gap_note(self, at: np.ndarray, before: np.ndarray, exact: np.ndarray) -> list[str]:
        steps = np.diff(self.x)
        if not len(steps):
            return []
        usual = float(np.median(steps))
        long = np.append(steps > _LONG_GAP * usual, False)
        used = long[before] & ~exact
        if not used.any():
            return []
        start = before[used][0]
        note = (
            f"「{self.y.name}」有 {np.count_nonzero(used)} 個結果位於缺少資料的時段，只是推測；"
            f"第一段是 {self.x[start]:.6g} 到 {self.x[start + 1]:.6g} 秒，一般間隔約 {usual:.3g} 秒"
        )
        return [note]

    def _overshoot_note(
        self, at: np.ndarray, result: np.ndarray, before: np.ndarray, exact: np.ndarray
    ) -> list[str]:
        between = ~exact
        known, found = _real_columns(self.values), _real_columns(result[between])
        left = before[between]
        low = np.minimum(known[left], known[left + 1])
        high = np.maximum(known[left], known[left + 1])
        beyond = np.maximum(low - found, found - high)
        size = np.ptp(known, axis=0)
        over = (beyond > _OVERSHOOT * size).any(axis=1)
        if not over.any():
            return []
        where = at[between][np.flatnonzero(over)[0]]
        note = (
            f"三次樣條在「{self.y.name}」的資料點之間有明顯的起伏，第一處在 {where:.6g}，"
            f"超出相鄰兩點達全部變化範圍的 {_OVERSHOOT:.0%} 以上：可能不是真實的變化，"
            "資料有突然的改變時改用保形三次（Method.MONOTONE）"
        )
        return [note]


def _real_columns(values: np.ndarray) -> np.ndarray:
    """每一列是一筆資料；複數拆成實部與虛部兩欄。"""
    flat = values.reshape(len(values), math.prod(values.shape[1:]))
    return np.column_stack([flat.real, flat.imag]) if np.iscomplexobj(flat) else flat
