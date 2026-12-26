"""以自訂的算式擬合，例如 ``a * exp(-t / tau) + c``；係數可以出現在算式的任何位置。

這類問題沒有直接的解法，必須由起始值逐步改善。起始值離答案太遠時，可能停在不是最佳的位置，
因此沒有收斂時拒絕，不給出數值；收斂時仍須畫圖確認。

信賴區間的前提和 ``fitting`` 相同，另外以直線近似算式在答案附近的變化；近似不好時寫在 ``notes``。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.optimize

from labcontrol.analysis.fitting import (
    Fit,
    FitError,
    aligned,
    build_fit,
    check_result,
    check_settings,
    goodness,
    intervals,
    quantile,
    residual_notes,
)
from labcontrol.analysis.linear import EPSILON, ILL_CONDITIONED, exponents, scale
from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.core.expression import Expression, is_variable_name
from labcontrol.core.units import Temperature, conversion, dimensions

_ROUNDS = 30  # 最後修正的次數上限；接近答案時通常只需要 2 到 5 次
_CLOSE = 1e-3  # 和答案的距離小於標準誤差的千分之一時，視為收斂
_BENT = 1.25  # 區間的端點和實際相差超過這個倍數時提醒
_MOST_CHECKED = 100_000  # 資料更多時不檢查端點：很花時間，而且區間通常已經很窄


@dataclass(frozen=True)
class Start:
    """一個係數的起始值、單位與允許的範圍。

    ``value``、``low`` 與 ``high`` 都使用 ``unit``。溫度的單位須以 ``temperature`` 指明。
    """

    value: float
    unit: str | None = None
    low: float = -math.inf
    high: float = math.inf
    temperature: Temperature | None = None


def fit_expression(
    y: Variable,
    expression: str,
    variables: Mapping[str, Variable | None],
    start: Mapping[str, Start | float],
    *,
    confidence: float = 0.95,
) -> Fit:
    """調整係數，使 ``y`` 和算式的差距平方和最小。

    ``variables`` 是算式中的名稱與對應的變數，None 表示 y 的時間；``start`` 是各係數的起始值，
    不需要單位與範圍時可以直接給數字。例如::

        fit_expression(電壓, "a * exp(-t / tau)", {"t": None}, {"a": 5, "tau": Start(0.1, "s")})

    算式直接使用各變數的數值，不換算單位。全部都指定單位時，會檢查算式兩邊的單位是否一致。
    """
    parsed = Expression(expression)
    given = {_usable(name): variable for name, variable in variables.items()}
    starts = {
        _usable(name): _checked_start(name, one if isinstance(one, Start) else Start(one))
        for name, one in start.items()
    }
    _check_names(parsed, given, starts, (len(variables), len(start)))
    terms = tuple(_or_time(variable, y) for variable in given.values())
    columns, _ = aligned([*terms, y])
    target = columns[-1]
    names = tuple(starts)
    check_settings(len(target), len(names), confidence)

    level = int(exponents(target))
    begin, low, high = np.array(
        [[float(one.value), float(one.low), float(one.high)] for one in starts.values()]
    ).T
    sizes = exponents(begin[None, :], axis=0)
    begin, low, high = (scale(values, sizes) for values in (begin, low, high))
    problem = _Problem(
        parsed, tuple(given), names, columns[:-1], scale(target, level), level, sizes
    )
    problem.check_start(begin, terms)
    found = _solved(problem, begin, low, high)

    freedom = len(target) - len(names)
    deviation, r_squared, adjusted = goodness(
        problem.target, found.residual, freedom, constant=True
    )
    notes = residual_notes(
        problem.target, found.residual, freedom, terms[0] if len(terms) == 1 else None
    )
    meaningful = freedom > 0 and deviation > 32 * EPSILON * float(np.abs(problem.target).max())
    if found.condition >= ILL_CONDITIONED:
        notes.append(
            f"有些係數的作用幾乎相同（條件數約 {found.condition:.2g}），難以分辨："
            "各係數不宜單獨解讀，可增加不同條件的資料或減少係數"
        )
    if found.fixed.any():
        stopped = "、".join(n for n, fixed in zip(names, found.fixed, strict=True) if fixed)
        notes.append(
            f"係數「{stopped}」停在範圍的界限，沒有信賴區間；其他係數的區間是把它固定在界限時的結果。"
            "確認範圍是否合理"
        )
    if meaningful and len(target) <= _MOST_CHECKED:
        reach = quantile(confidence, freedom) * deviation
        bent = _bent(problem, found, reach, low, high)
        if bent:
            notes.append(
                f"係數「{'、'.join(bent)}」的信賴區間只是粗略的近似：算式在區間內彎曲明顯，"
                "實際的範圍可能不對稱或更寬。增加資料可以改善"
            )

    with np.errstate(over="ignore", invalid="ignore"):
        deviation_y = float(scale(np.array(deviation), -level))
        lengths = np.linalg.norm(found.spread, axis=1)
        errors = np.where(found.fixed, np.nan, scale(lengths * deviation, -sizes))
        values = problem.raw(found.at)
        fitted = scale(problem.values(found.at), -level)
        directions = found.spread / lengths[:, None]  # 停在界限的係數沒有方向，得到 NaN
    check_result(fitted, values)
    notes += _unit_notes(problem, found.at, tuple(starts.values()), terms, y)

    def curve(new: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        value, slopes = problem.at(found.at, new)
        value = scale(value, -level)
        if not (np.isfinite(value).all() and np.isfinite(slopes).all()):
            raise FitError("算式在這些條件下無法計算", fix="檢查是否除以 0、超出定義域或數值太大")
        return value, np.linalg.norm(slopes @ found.spread, axis=1)

    return build_fit(
        y,
        coefficients=intervals(
            names,
            [(one.unit, one.temperature) for one in starts.values()],
            values,
            errors,
            freedom,
            confidence,
        ),
        fitted=fitted,
        residual=target - fitted,
        freedom=freedom,
        residual_std=deviation_y,
        r_squared=(r_squared, adjusted),
        correlation=np.clip(directions @ directions.T, -1, 1),
        confidence=confidence,
        notes=notes,
        terms=terms,
        curve=curve,
    )


# --- 檢查輸入 ---


def _usable(name: str) -> str:
    normal = checked_name(name)
    if not is_variable_name(normal):
        raise FitError(
            f"「{name}」是算式中的函數或常數，不能當成名稱", fix="改用其他名稱，例如加上數字"
        )
    return normal


def _checked_start(name: str, one: Start) -> Start:
    numbers = (one.value, one.low, one.high)
    if any(isinstance(n, bool) or not isinstance(n, (int, float, np.number)) for n in numbers):
        raise FitError(f"係數「{name}」的起始值或範圍不是數值", fix="使用數字")
    if not math.isfinite(one.value):
        raise FitError(f"係數「{name}」的起始值不是有限的數", fix="填入大小接近答案的數字")
    if not one.low < one.high:
        raise FitError(f"係數「{name}」的下限沒有小於上限", fix="修改範圍；要固定時直接寫在算式中")
    if not one.low <= one.value <= one.high:
        raise FitError(f"係數「{name}」的起始值 {one.value} 不在範圍內", fix="修改起始值或範圍")
    Variable(
        checked_name(name), np.asarray(one.value), one.unit, temperature=one.temperature
    )  # 檢查單位
    return one


def _check_names(
    expression: Expression,
    variables: Mapping[str, object],
    start: Mapping[str, object],
    given: tuple[int, int],
) -> None:
    if not start:
        raise FitError("沒有指定係數", fix="在 start 中列出要估計的係數與起始值")
    both = [name for name in start if name in variables]
    if both or (len(variables), len(start)) != given:
        repeated = f"「{'、'.join(both)}」" if both else ""
        raise FitError(f"名稱{repeated}重複", fix="讓每個變數與係數使用不同的名稱")
    unknown = sorted(expression.names - set(variables) - set(start))
    if unknown:
        raise FitError(
            f"算式中的「{'、'.join(unknown)}」不是變數也不是係數",
            fix="在 variables 指定對應的變數，或在 start 指定起始值",
        )
    unused = [name for name in (*variables, *start) if name not in expression.names]
    if unused:
        raise FitError(
            f"算式沒有用到「{'、'.join(unused)}」", fix="檢查名稱是否相同，或移除沒有用到的項目"
        )


def _or_time(variable: Variable | None, y: Variable) -> Variable:
    if variable is not None:
        return variable
    if y.time is None:
        raise FitError(f"「{y.name}」不是時間序列，沒有時間可以使用", fix="指定變數")
    return Variable("時間", y.time, "s", y.time)


# --- 求解 ---


@dataclass(frozen=True, eq=False)
class _Problem:
    """計算時 y 與各係數乘上 2 的次方（``level`` 與 ``sizes``），使大小接近 1。

    2 的次方不產生捨入誤差。因此結果和使用的單位無關，平方後也不會溢位。
    """

    expression: Expression
    variables: tuple[str, ...]
    names: tuple[str, ...]
    columns: Sequence[np.ndarray]
    target: np.ndarray
    level: int
    sizes: np.ndarray

    def values(self, at: np.ndarray) -> np.ndarray:
        result = self.expression.array(self._inputs(at, self.columns))
        with np.errstate(over="ignore", invalid="ignore"):
            return np.broadcast_to(scale(result, self.level), self.target.shape)

    def raw(self, at: np.ndarray) -> np.ndarray:
        """換回原本大小的係數。"""
        return scale(at, -self.sizes)

    def at(self, at: np.ndarray, columns: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """算式的值，以及對各係數的導數（每一欄一個係數）。"""
        value, slopes = self.expression.derivatives(self._inputs(at, columns), self.names)
        shape = columns[0].shape if columns else self.target.shape
        table = np.column_stack([np.broadcast_to(slopes[name], shape) for name in self.names])
        with np.errstate(over="ignore", invalid="ignore"):
            value = np.broadcast_to(scale(value, self.level), shape)
            return value, scale(table, self.level - self.sizes)

    def _inputs(self, at: np.ndarray, columns: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
        inputs = dict(zip(self.variables, columns, strict=True))
        return inputs | dict(zip(self.names, self.raw(at), strict=True))

    def check_start(self, begin: np.ndarray, terms: tuple[Variable, ...]) -> None:
        value, slopes = self.at(begin, self.columns)
        bad = np.flatnonzero(~np.isfinite(value) | ~np.isfinite(slopes).all(axis=1))
        if len(bad):
            i = int(bad[0])
            where = "、".join(f"{v.name} = {v.values[i]:.6g}" for v in terms)
            raise FitError(
                f"以起始值計算時，有 {len(bad)} 筆不能計算，第一筆是第 {i + 1} 筆"
                + (f"（{where}）" if where else ""),
                fix="檢查是否除以 0、超出定義域或數值太大，並修改起始值",
            )


@dataclass(frozen=True, eq=False)
class _State:
    """某一組係數的狀態。``fixed`` 是停在界限的係數。

    ``step`` 是下一次的修正量，``slope`` 是殘差中還能以調整係數消除的大小，在答案處是 0。
    係數的共變異數是 ``spread @ spread.T`` 乘以殘差標準差的平方。
    """

    at: np.ndarray
    fixed: np.ndarray
    residual: np.ndarray
    slopes: np.ndarray
    squares: float
    step: np.ndarray
    slope: float
    spread: np.ndarray
    condition: float
    unclear: tuple[str, ...]


def _state(problem: _Problem, at: np.ndarray, fixed: np.ndarray) -> _State | None:
    """無法計算時是 None。"""
    value, slopes = problem.at(at, problem.columns)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = problem.target - value
        squares = float(residual @ residual)
    if not (math.isfinite(squares) and np.isfinite(slopes).all()):
        return None
    free = np.flatnonzero(~fixed)
    count = len(at)
    step, spread = np.zeros(count), np.zeros((count, count))
    if not len(free):
        return _State(at, fixed, residual, slopes, squares, step, 0.0, spread, 1.0, ())
    # 各欄調整為長度 1，結果和各係數使用什麼單位無關。
    columns = slopes[:, free]
    lengths = np.linalg.norm(columns, axis=0)
    empty = lengths == 0
    lengths[empty] = 1.0
    u, s, vh = scipy.linalg.svd(columns / lengths, full_matrices=False)
    lost = s <= 10 * max(columns.shape) * EPSILON * s[0]
    inverse = np.where(lost, 0.0, 1 / np.where(lost, 1.0, s))
    along = u.T @ residual
    part = vh.T * inverse / lengths[:, None]
    spread[np.ix_(free, free)] = part
    step[free] = part @ along
    involved = np.abs(vh[lost]).max(axis=0, initial=0.0) > 1e-6
    unclear = tuple(problem.names[i] for i, used in zip(free, involved, strict=True) if used)
    condition = math.inf if lost.any() else float(s[0] / s[-1])
    slope = float(np.linalg.norm(along))
    return _State(at, fixed, residual, slopes, squares, step, slope, spread, condition, unclear)


def _solved(problem: _Problem, begin: np.ndarray, low: np.ndarray, high: np.ndarray) -> _State:
    """調整步長的方式有兩種，適合不同的起始值，因此第一種失敗時再試另一種。"""
    try:
        return _attempt(problem, begin, low, high, "jac")
    except FitError as error:
        try:
            return _attempt(problem, begin, low, high, 1.0)
        except FitError:
            raise error from None


def _attempt(
    problem: _Problem, begin: np.ndarray, low: np.ndarray, high: np.ndarray, steps: str | float
) -> _State:
    at = _search(problem, begin, low, high, steps)
    state = _refined(problem, at, np.zeros(len(at), dtype=bool), low, high, _ROUNDS)
    if state is not None:
        if state.unclear:
            raise FitError(
                f"資料不能決定係數「{'、'.join(state.unclear)}」：它們對結果沒有影響，"
                f"或作用完全相同（停在 {_listed(problem, state.at)}）",
                fix="減少係數、增加不同條件的資料，或改用較接近答案的起始值",
            )
        if _converged(problem, state, low):
            return state
        at = state.at
    raise FitError(
        f"沒有收斂，找不到最適合的係數，停在 {_listed(problem, at)}",
        fix="先畫圖，改用較接近答案的起始值；或限制係數的範圍、減少係數，並確認算式的形式適合這組資料",
    )


def _converged(problem: _Problem, state: _State, low: np.ndarray) -> bool:
    """再調整係數也不能明顯減少差距；停在界限的係數，往範圍內移動也不行。"""
    count, unknowns = state.slopes.shape
    freedom = count - unknowns
    deviation = math.sqrt(state.squares / freedom) if freedom else 0.0
    noise = 64 * EPSILON * float(np.linalg.norm(problem.target))
    if state.slope > math.sqrt(unknowns) * max(_CLOSE * deviation, noise):
        return False
    pull = np.where(state.at == low, 1, -1) * (state.slopes.T @ state.residual)
    enough = max(_CLOSE * deviation, noise) * np.linalg.norm(state.slopes, axis=0)
    return not (state.fixed & (pull > enough)).any()


def _listed(problem: _Problem, at: np.ndarray) -> str:
    return "、".join(
        f"{name} = {value:.4g}" for name, value in zip(problem.names, problem.raw(at), strict=True)
    )


def _search(
    problem: _Problem, begin: np.ndarray, low: np.ndarray, high: np.ndarray, steps: str | float
) -> np.ndarray:
    """由起始值找到答案附近。每一步都使差距減小，因此起始值可以離答案較遠。"""

    def difference(at: np.ndarray) -> np.ndarray:
        return problem.values(at) - problem.target

    def slopes(at: np.ndarray) -> np.ndarray:
        return problem.at(at, problem.columns)[1]

    try:
        with np.errstate(all="ignore"):
            result = scipy.optimize.least_squares(
                difference,
                begin,
                slopes,
                bounds=(low, high),
                x_scale=steps,
                ftol=1e-14,
                xtol=1e-14,
                gtol=None,
                max_nfev=10000,
            )
    except (ValueError, np.linalg.LinAlgError):  # 途中的導數不是有限的數
        raise FitError(
            "計算途中，算式的變化率變成無限大或無法計算",
            fix="限制係數的範圍，避開除以 0 或超出定義域的情形，或改用其他起始值",
        ) from None
    return np.clip(result.x, low, high)


def _refined(
    problem: _Problem,
    at: np.ndarray,
    fixed: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    rounds: int,
) -> _State | None:
    """在答案附近修正到捨入誤差的程度；超出範圍的係數停在界限。"""
    state = _state(problem, at, fixed)
    if state is None:
        return None
    tiny = EPSILON * float(np.linalg.norm(problem.target))
    for _ in range(rounds):
        if state.slope <= tiny:
            break
        new = _next(problem, state, low, high, tiny)
        if new is None:
            break
        if new.slope >= state.slope and new.squares >= state.squares * (1 - 1e-12):
            break
        state = new
    return state


def _next(
    problem: _Problem, state: _State, low: np.ndarray, high: np.ndarray, tiny: float
) -> _State | None:
    """下一步；差距不能再減小時是 None。"""

    def better(at: np.ndarray, fixed: np.ndarray) -> _State | None:
        new = _state(problem, at, fixed)
        # 接近答案時平方和只剩捨入誤差的變化，因此容許極小的增加。
        limit = state.squares * (1 + 1e-12) + tiny**2
        return new if new is not None and new.squares <= limit else None

    wanted = state.at + state.step
    beyond = np.flatnonzero((wanted < low) | (wanted > high))
    if len(beyond):  # 走到最先碰到的界限為止，並讓該係數停在那裡
        bound = np.where(state.step < 0, low, high)
        parts = (bound[beyond] - state.at[beyond]) / state.step[beyond]
        part, first = float(parts.min()), beyond[parts.argmin()]
        at, fixed = state.at + part * state.step, state.fixed.copy()
        at[first], fixed[first] = bound[first], True
        return better(np.clip(at, low, high), fixed)
    for k in range(8):
        new = better(state.at + state.step / 2**k, state.fixed)
        if new is not None:
            return new
    return None


def _bent(
    problem: _Problem, found: _State, reach: float, low: np.ndarray, high: np.ndarray
) -> list[str]:
    """區間不準確的係數。

    把一個係數固定在區間的端點，重新調整其他係數；算式接近直線時，
    平方和增加的量是 ``reach`` 的平方。
    """
    result = []
    for i, name in enumerate(problem.names):
        if found.fixed[i]:
            continue
        direction = found.spread @ found.spread[i]
        direction *= reach / math.sqrt(direction[i])
        fixed = found.fixed.copy()
        fixed[i] = True
        for end in (found.at + direction, found.at - direction):
            if not low[i] <= end[i] <= high[i]:
                continue
            state = _refined(problem, np.clip(end, low, high), fixed, low, high, 5)
            increase = -1.0 if state is None else state.squares - found.squares
            if not 1 / _BENT**2 <= increase / reach**2 <= _BENT**2:
                result.append(name)
                break
    return result


# --- 單位 ---


def _unit_notes(
    problem: _Problem,
    at: np.ndarray,
    starts: Sequence[Start],
    terms: Sequence[Variable],
    y: Variable,
) -> list[str]:
    """檢查算式兩邊的單位：改用其他單位時，正確的算式得到的結果必定相同。"""
    given = [(v.name, v.unit, v.temperature) for v in (*terms, y)]
    given += [
        (name, one.unit, one.temperature) for name, one in zip(problem.names, starts, strict=True)
    ]
    missing = [name for name, unit, _ in given if unit is None]
    if len(missing) == len(given):
        return []
    if missing:
        return [f"「{'、'.join(missing)}」沒有指定單位，因此沒有檢查算式的單位"]
    kinds: dict[str, float] = {}
    powers, factors, shifted = {}, {}, []
    for name, unit, temperature in given:
        assert unit is not None
        change = conversion(unit, temperature=temperature)
        if change.offset:
            shifted.append(name)
        factors[name] = change.factor
        powers[name] = dimensions(unit)
        for kind in powers[name]:
            kinds.setdefault(kind, 1.1 + 0.07 * len(kinds))
    if shifted:
        return [f"「{'、'.join(shifted)}」的零點不是絕對零度，因此沒有檢查算式的單位"]
    other = {
        name: math.prod(kinds[kind] ** power for kind, power in one.items())
        for name, one in powers.items()
    }
    names = [name for name, _, _ in given]
    before, raw = problem.values(at), problem.raw(at)
    size = float(np.abs(before).max())

    def same(change: dict[str, float]) -> bool:
        ratios = [change[name] for name in names]
        count = len(terms)
        columns = [c * r for c, r in zip(problem.columns, ratios[:count], strict=True)]
        inputs = dict(zip(problem.variables, columns, strict=True))
        inputs |= dict(zip(problem.names, raw * ratios[count + 1 :], strict=True))
        after = scale(problem.expression.array(inputs) / ratios[count], problem.level)
        return bool(np.abs(after - before).max() <= 1e-6 * size)

    with np.errstate(over="ignore", invalid="ignore"):
        if not same(other):
            return [
                "算式兩邊的單位不一致：確認各係數的單位；算式中的數字若代表有單位的量，"
                "這項檢查並不適用"
            ]
        if not same(factors):
            return [
                "算式混用了大小不同的單位，例如 ms 與 s，或以度計算 sin："
                "算式直接使用數值，不會換算。先以 to 換算變數，或修改係數的單位"
            ]
    return []
