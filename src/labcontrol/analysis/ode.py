"""常微分方程式的初始值問題：由算式定義方程式，計算各變數隨時間的變化。

以逐漸縮小的容許誤差重複計算，直到前後兩次的結果相差小於要求的準確度，因此準確度是結果的誤差，
不是求解器每一步的容許誤差。無法達到時寫在 ``notes``，不能計算到結束時刻時拒絕並說明原因。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.integrate import DOP853, OdeSolver, Radau

from labcontrol.analysis.interpolation import even_times
from labcontrol.analysis.linear import EPSILON
from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import Expression, is_variable_name
from labcontrol.core.units import Conversion, Quantity, conversion, rescaled

TIME = "t"  # 算式中代表時間的名稱
MAX_STEPS = 100_000  # 一次計算的步數上限，避免無法結束
_INTERVALS = 1000  # 沒有指定間隔時，把時段分成幾等份
_TIGHTEST = 1e-13  # 求解器每一步的相對容許誤差的下限；更小時只剩捨入誤差
_DIVERGED = 1e-3  # 最嚴格的兩次計算仍相差超過這個比例時，誤差是被方程式放大，不是要求太嚴
_LOST = 1e4  # 變數的大小不到捨入誤差的這個倍數時，沒有足夠的有效位數
_LONGEST_STEP = 1 / 100  # 算式含有時間時，步長不超過時段的這個比例，避免跳過短暫的變化
_CHECK_EVERY = 20  # 每隔幾步檢查一次方程式是否僵硬
_STIFF = 4.0  # 步長乘以最快的衰減速度超過這個值時，步長是受穩定性限制，不是受準確度限制


class OdeError(LabControlError):
    """方程式不合規定，或不能計算到結束時刻。"""


@dataclass(frozen=True, eq=False)
class Solution:
    """求解的結果。

    ``variables`` 依方程式的順序，是單位和初始值相同的時間序列。``errors`` 是估計的最大誤差，
    使用相同的單位；它是前後兩次計算的差距，通常比實際的誤差大。
    """

    variables: tuple[Variable, ...]
    errors: Mapping[str, float]
    notes: tuple[str, ...]

    def __getitem__(self, name: str) -> Variable:
        for variable in self.variables:
            if variable.name == name:
                return variable
        raise OdeError(
            f"沒有「{name}」的方程式", fix=f"可用：{'、'.join(v.name for v in self.variables)}"
        )


type _Value = Variable | Quantity | float


def solve_ode(
    equations: Mapping[str, str],
    start: Mapping[str, _Value],
    time: float | tuple[float, float] | Variable,
    *,
    parameters: Mapping[str, _Value] | None = None,
    step: float | None = None,
    accuracy: float = 1e-6,
) -> Solution:
    """由初始值計算聯立的常微分方程式。

    ``equations`` 是各變數對時間的變化率，``t`` 是時間（秒）；二階方程式拆成位置與速度兩個。例如::

        solve_ode({"x": "v", "v": "-k / m * x"}, {"x": Quantity(5, "mm"), "v": Quantity(0, "m/s")},
                  10, parameters={"k": Quantity(200, "N/m"), "m": Quantity(500, "g")})

    ``time`` 是結束時刻（由 0 開始）、開始與結束時刻，或一個時間序列，表示使用它的時刻。
    ``step`` 是結果的間隔（秒），不影響準確度。``accuracy`` 是相對於各變數最大絕對值的誤差。

    有單位的量都先換算成 SI 再計算，因此可以混用 mm 與 m；沒有單位的數字直接使用。
    """
    rates = {_usable(name): Expression(text) for name, text in equations.items()}
    begin = {_usable(name): _quantity(name, value) for name, value in start.items()}
    constants = {
        _usable(name): _quantity(name, value) for name, value in (parameters or {}).items()
    }
    given = (len(equations), len(start), len(parameters or {}))
    _check_names(rates, begin, constants, given)
    begin = {name: begin[name] for name in rates}
    if isinstance(accuracy, bool) or not 1e-10 <= accuracy <= 1e-2:
        raise OdeError(f"準確度 {accuracy!r} 不合規定", fix="使用 1e-10 到 1e-2 之間的數字")
    times = _times(time, step)

    problem = _Problem(
        rates, {name: _si(one) for name, one in constants.items()}, float(times[-1] - times[0])
    )
    first = np.array([_si(one) for one in begin.values()])
    problem.check_start(float(times[0]), first)
    states, gaps, notes = _refined(problem, first, times, accuracy)

    variables, errors = [], {}
    for (name, one), values, gap in zip(begin.items(), states.T, gaps, strict=True):
        change = _change(one)
        with np.errstate(over="ignore"):
            shown = np.asarray(change.invert(values))
        if not np.isfinite(shown).all():
            raise OdeError(f"「{name}」以 {one.unit} 表示時超出浮點數的範圍", fix="改用較大的單位")
        shown[0] = one.values  # 換算後再換回來，會有捨入誤差
        variables.append(Variable(name, shown, one.unit, time=times, temperature=one.temperature))
        errors[name] = float(gap / change.factor)
    notes += _unit_notes(problem, begin, constants, states, times)
    return Solution(tuple(variables), errors, tuple(notes))


# --- 檢查輸入 ---


def _usable(name: str) -> str:
    normal = checked_name(name)
    if normal == TIME:
        raise OdeError(f"「{TIME}」代表時間，不能當成其他名稱", fix="改用其他名稱")
    if not is_variable_name(normal):
        raise OdeError(
            f"「{name}」是算式中的函數或常數，不能當成名稱", fix="改用其他名稱，例如加上數字"
        )
    return normal


def _quantity(name: str, value: _Value) -> Variable:
    """換成純量的變數，同時檢查數值與單位。"""
    if isinstance(value, Variable):
        if value.time is not None:
            raise OdeError(
                f"「{name}」是時間序列，不是一個固定的值",
                fix=f"選擇一個值，或在算式中以 {TIME} 寫出隨時間的變化",
            )
        one = value
    elif isinstance(value, Quantity):
        one = Variable(name, value.value, value.unit)
    else:
        one = Variable(name, np.asarray(value))
    if one.values.ndim or one.values.dtype != np.float64:
        raise OdeError(f"「{name}」不是一個實數", fix="使用一個數字；向量拆成多個變數")
    if not math.isfinite(one.values):
        raise OdeError(f"「{name}」是 NaN 或無限大", fix="填入有限的數字")
    return one


def _change(one: Variable) -> Conversion:
    return Conversion(1.0) if one.unit is None else conversion(one.unit, None, one.temperature)


def _si(one: Variable) -> float:
    return float(_change(one).apply(float(one.values)))


def _check_names(
    rates: Mapping[str, Expression],
    begin: Mapping[str, object],
    constants: Mapping[str, object],
    given: tuple[int, int, int],
) -> None:
    if not rates:
        raise OdeError("沒有方程式", fix="在 equations 列出各變數的變化率")
    both = [name for name in constants if name in rates]
    if both or (len(rates), len(begin), len(constants)) != given:
        repeated = f"「{'、'.join(both)}」" if both else ""
        raise OdeError(f"名稱{repeated}重複", fix="讓每個變數與參數使用不同的名稱")
    missing = [name for name in rates if name not in begin]
    if missing:
        raise OdeError(f"「{'、'.join(missing)}」沒有初始值", fix="在 start 填入開始時的值")
    extra = [name for name in begin if name not in rates]
    if extra:
        raise OdeError(
            f"「{'、'.join(extra)}」有初始值但沒有方程式",
            fix="在 equations 加上方程式；固定的值改放在 parameters",
        )
    used = frozenset().union(*(rate.names for rate in rates.values()))
    unknown = sorted(used - {TIME, *rates, *constants})
    if unknown:
        raise OdeError(
            f"算式中的「{'、'.join(unknown)}」沒有定義",
            fix=f"在 parameters 填入數值，或在 equations 加上方程式；時間寫成 {TIME}",
        )
    unused = [name for name in constants if name not in used]
    if unused:
        raise OdeError(
            f"算式沒有用到參數「{'、'.join(unused)}」", fix="檢查名稱是否相同，或移除沒有用到的項目"
        )


def _times(time: float | tuple[float, float] | Variable, step: float | None) -> np.ndarray:
    if isinstance(time, Variable):
        if time.time is None or len(time.time) < 2:
            raise OdeError(f"「{time.name}」不是至少兩筆的時間序列", fix="改為指定結束時刻")
        if step is not None:
            raise OdeError(
                "已經使用時間序列的時刻，不能再指定間隔", fix="移除 step，或改為指定開始與結束時刻"
            )
        return time.time
    ends = time if isinstance(time, tuple) else (0.0, time)
    numbers = all(
        isinstance(n, (int, float, np.integer, np.floating)) and not isinstance(n, bool)
        for n in ends
    )
    if not numbers or len(ends) != 2 or not all(map(math.isfinite, ends)) or ends[0] >= ends[1]:
        raise OdeError(
            f"時段 {time!r} 不合規定", fix="填入結束時刻，或（開始, 結束），以秒為單位且結束較晚"
        )
    begin, end = float(ends[0]), float(ends[1])
    if step is None:
        times = np.linspace(begin, end, _INTERVALS + 1)
        if (np.diff(times) <= 0).any():
            raise OdeError(f"時段 {time!r} 太短，無法表示", fix="讓時間由 0 開始")
        return times
    try:
        times = even_times(begin, end, step)
    except LabControlError as error:
        raise OdeError(error.reason, fix=error.fix) from None
    if len(times) < 2:
        raise OdeError(f"間隔 {step!r} 秒比整個時段長", fix="縮短間隔")
    return times


# --- 求解 ---


@dataclass(frozen=True, eq=False)
class _Problem:
    """以 SI 數值計算的方程式。"""

    rates: Mapping[str, Expression]
    constants: Mapping[str, float]
    span: float

    @property
    def uses_time(self) -> bool:
        return any(TIME in rate.names for rate in self.rates.values())

    def rate(self, time: float, state: np.ndarray) -> np.ndarray:
        values = {**self.constants, **dict(zip(self.rates, state.tolist(), strict=True))}
        values[TIME] = float(time)
        return np.array([rate(values) for rate in self.rates.values()])

    def slopes(self, time: float, state: np.ndarray) -> np.ndarray:
        """每一列是一個方程式對各變數的導數；不能計算的是 0。"""
        names = tuple(self.rates)
        values = {**self.constants, **dict(zip(names, state, strict=True)), TIME: time}
        table = np.zeros((len(self.rates), len(names)))
        for row, rate in zip(table, self.rates.values(), strict=True):
            found = rate.derivatives(values, rate.names.intersection(names))[1]
            for name, slope in found.items():
                row[names.index(name)] = slope
        return np.where(np.isfinite(table), table, 0.0)

    def check_start(self, time: float, state: np.ndarray) -> None:
        for name, value in zip(self.rates, self.rate(time, state), strict=True):
            if not math.isfinite(value):
                raise OdeError(
                    f"開始時不能計算「{name}」的算式「{self.rates[name].text}」",
                    fix="檢查初始值是否造成除以 0、超出定義域或數值太大",
                )

    def rounding(
        self, places: Sequence[tuple[float, np.ndarray]], sizes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """變化率的捨入誤差，以及它累積的時間。

        各項相減後可能只剩捨入誤差，例如由靜止的平衡點開始時，重力與彈力抵銷，速度約是
        10 的 -16 次方。這時不能要求速度的相對誤差，否則求解器會追逐捨入誤差而停不下來。
        """
        slopes = np.max([np.abs(self.slopes(time, state)) for time, state in places], axis=0)
        each = 8 * EPSILON * (slopes @ sizes)
        # 會自行衰減的變數，誤差只累積到衰減所需的時間。
        lasting = 1 / np.maximum(np.diag(slopes), 1 / self.span)
        return each, lasting


class _Stopped(Exception):
    """不能計算到結束時刻；``final`` 表示提高準確度也沒有幫助。"""

    def __init__(self, error: OdeError, final: bool) -> None:
        self.error, self.final = error, final


def _refined(
    problem: _Problem, first: np.ndarray, times: np.ndarray, accuracy: float
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """重複計算到前後兩次的差距小於 ``accuracy``；傳回結果、各變數的差距與說明。"""
    begin = float(times[0])
    sizes = np.abs(first) + problem.span * np.abs(problem.rate(begin, first))
    sizes[sizes == 0] = 1.0  # 還不知道大小；之後以前一次計算的最大值為準
    rounding, lasting = problem.rounding([(begin, first)], sizes)

    def compared(one: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """各時刻的差距，以及它是容許的幾倍；只剩捨入誤差的變數不要求準確度。"""
        gaps = np.abs(one - other)
        return gaps, np.where(sizes > _LOST * rounding * lasting, gaps / (accuracy * sizes), 0.0)

    def small() -> list[str]:
        lost = sizes <= _LOST * rounding * lasting
        names = "、".join(name for name, one in zip(problem.rates, lost, strict=True) if one)
        if not names:
            return []
        return [f"「{names}」和算式中互相抵銷的各項相比極小，大多是捨入誤差，視為接近 0"]

    tolerance = last = accuracy / 10
    before = None
    while True:
        try:
            states, sizes = _run(problem, first, times, tolerance, sizes, rounding, lasting)
        except _Stopped as stopped:
            if stopped.final or tolerance <= _TIGHTEST:
                raise stopped.error from None
            before, tolerance = None, max(tolerance / 1000, _TIGHTEST)
            continue
        sizes[sizes == 0] = 1.0  # 一直是 0 的變數
        rounding, lasting = problem.rounding(
            [(begin, first), (float(times[-1]), states[-1])], sizes
        )
        if before is None and tolerance <= _TIGHTEST:  # 較寬鬆的計算都沒有成功
            last = math.inf
            break
        if before is None:
            before, last, tolerance = states, tolerance, max(tolerance / 10, _TIGHTEST)
            continue
        gaps, ratios = compared(states, before)
        ratio = float(ratios.max())
        if ratio <= 1:
            return states, gaps.max(axis=0), small()
        if tolerance <= _TIGHTEST:
            break
        before, last = states, tolerance
        tolerance = max(tolerance / min(max(10 * ratio, 10), 1000), _TIGHTEST)

    if last > 5 * _TIGHTEST:
        # 差距反映的是較寬鬆的那一次的誤差；改和接近極限的一次比較，才不會高估最後的誤差。
        try:
            other = _run(problem, first, times, 5 * _TIGHTEST, sizes, rounding, lasting)[0]
        except _Stopped as stopped:
            raise stopped.error from None
        gaps, ratios = compared(states, other)
        ratio = float(ratios.max())
        if ratio <= 1:
            return states, gaps.max(axis=0), small()
    when = float(times[int(np.argmax((ratios > 1).any(axis=1)))])
    note = f"約 {when:.4g} 秒之後的結果沒有達到要求的準確度"
    if ratio * accuracy > _DIVERGED:
        note += (
            "：微小的誤差會快速放大，縮小容許誤差後的結果仍然不同。"
            "這之後只能看出變化的樣子，不能當成該時刻的數值"
        )
    else:
        note += f"：估計的相對誤差約 {ratio * accuracy:.1g}，已接近計算的極限"
    return states, gaps.max(axis=0), [note, *small()]


def _run(
    problem: _Problem,
    first: np.ndarray,
    times: np.ndarray,
    tolerance: float,
    sizes: np.ndarray,
    rounding: np.ndarray,
    lasting: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """計算一次，傳回各時刻的值，以及途中各變數的最大絕對值。

    一般使用 DOP853。方程式僵硬時，它的步長會受穩定性限制而遠小於準確度需要的步長，
    因此改用 Radau 由當時的狀態繼續。
    """
    end = float(times[-1])
    longest = problem.span * _LONGEST_STEP if problem.uses_time else math.inf

    def solver(kind: type[OdeSolver], time: float, state: np.ndarray, step: float) -> OdeSolver:
        more = {}
        if kind is Radau:
            more["jac"] = problem.slopes
        return kind(
            problem.rate,
            time,
            state,
            end,
            rtol=tolerance,
            atol=tolerance * sizes,
            first_step=step,
            max_step=longest,
            **more,
        )

    states = np.empty((len(times), len(first)))
    states[0], done = first, 1
    largest = np.abs(first)
    stiff = 0
    # 求解器會自行處理途中的 NaN 與溢位：縮短步長後重試。
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        work = solver(DOP853, float(times[0]), first, 1e-6 * problem.span)
        for count in range(1, MAX_STEPS + 1):
            work.atol = tolerance * sizes + np.minimum(work.h_abs, lasting) * rounding
            work.step()
            if work.status == "failed":
                raise _Stopped(_failure(problem, work.t, work.y, largest), final=False)
            largest = np.maximum(largest, np.abs(work.y))
            reached = int(np.searchsorted(times, work.t, side="right"))
            if reached > done:
                states[done:reached] = work.dense_output()(times[done:reached]).T
                done = reached
            if work.status == "finished":
                return states, largest
            if isinstance(work, DOP853) and count % _CHECK_EVERY == 0:
                stiff = stiff + 1 if _is_stiff(problem, work) else 0
                if stiff == 3:
                    work = solver(Radau, work.t, work.y, work.step_size)
    raise _Stopped(
        OdeError(
            f"計算了 {MAX_STEPS:,} 步，只到 {work.t:.6g} 秒",
            fix="縮短時段或降低準確度；並檢查算式是否在某個值的兩側來回切換，例如 x / abs(x)",
        ),
        final=True,
    )


def _is_stiff(problem: _Problem, work: OdeSolver) -> bool:
    fastest = -np.linalg.eigvals(problem.slopes(work.t, work.y)).real.min()
    return bool(work.step_size * fastest > _STIFF)


def _failure(problem: _Problem, time: float, state: np.ndarray, largest: np.ndarray) -> OdeError:
    """步長縮到最小仍不能繼續時，由停住的位置判斷原因。"""
    at = "、".join(
        f"{name} = {value:.4g}" for name, value in zip(problem.rates, state, strict=True)
    )
    where = f"只能計算到約 {time:.6g} 秒，無法繼續（以 SI 單位，{at}）"
    rate = problem.rate(time, state)
    # 往前一小段，看是哪一個算式不能計算。
    for ahead in problem.span * np.logspace(-12, -3, 10):
        beyond = problem.rate(time + ahead, state + ahead * rate)
        bad = [
            f"「{problem.rates[name].text}」"
            for name, value in zip(problem.rates, beyond, strict=True)
            if not math.isfinite(value)
        ]
        if bad and (np.abs(ahead * rate) <= largest).all():
            return OdeError(
                f"{where}：再往前時，算式{'、'.join(bad)}超出定義域、除以 0 或太大",
                fix="確認這是否是實際的情形，例如水已流光。需要繼續時限制範圍，"
                "例如 sqrt(max(h, 0))；否則縮短時段",
            )
    return OdeError(
        f"{where}：變化愈來愈快，步長已縮到最小",
        fix="方程式的解可能在這個時刻變成無限大；檢查算式的正負號與參數，或縮短時段",
    )


# --- 單位 ---


def _unit_notes(
    problem: _Problem,
    begin: Mapping[str, Variable],
    constants: Mapping[str, Variable],
    states: np.ndarray,
    times: np.ndarray,
) -> list[str]:
    """改用另一組單位後，變化率的倍數必須等於該變數除以時間的倍數。"""
    units = {name: one.unit for name, one in (*begin.items(), *constants.items())}
    missing = [name for name, unit in units.items() if unit is None]
    if len(missing) == len(units):
        return []
    if missing:
        return [f"「{'、'.join(missing)}」沒有指定單位，因此沒有檢查算式的單位"]
    ratios = dict(
        zip((TIME, *units), rescaled(["s", *(str(unit) for unit in units.values())]), strict=True)
    )
    # 在結果附近選幾個點。各變數乘以不同的倍數，避免恰好在平衡點，使各項互相抵銷。
    chosen = np.linspace(0, len(times) - 1, 7).astype(int)
    spread = 0.8 + 0.1 * ((np.arange(7)[:, None] * np.arange(1, 1 + states.shape[1])) % 5)
    sizes = np.abs(states).max(axis=0)
    points = np.where(states[chosen] == 0, np.where(sizes > 0, sizes, 1.0), states[chosen]) * spread
    clock = np.linspace(times[0], times[-1], 8)[1:]
    inputs = {**problem.constants, TIME: clock, **dict(zip(begin, points.T, strict=True))}
    changed = {name: value * ratios[name] for name, value in inputs.items()}
    wrong = []
    for name, rate in problem.rates.items():
        before = rate.array(inputs)
        with np.errstate(all="ignore"):
            after = rate.array(changed) * (ratios[TIME] / ratios[name])
            apart = np.abs(after - before) > 1e-6 * np.nanmax(np.abs(before), initial=0.0)
        if apart.any():
            wrong.append(name)
    if not wrong:
        return []
    return [
        f"「{'、'.join(wrong)}」的方程式兩邊單位不一致：算式的單位應是該變數的單位除以秒。"
        "確認算式與各參數的單位；算式中的數字若代表有單位的量，這項檢查並不適用"
    ]
