"""模擬與量測的比對：對齊時間後計算誤差，並檢查結果是否足以判斷。

誤差一律是「模擬減量測」，在量測的時刻計算：只內插模擬，不改變量測的數值。
延遲是量測比模擬晚的時間，也就是量測在 t 的值對應模擬在 ``t - delay`` 的值。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar

from labcontrol.analysis.interpolation import interpolate
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature

_LEAST_SEARCH = 10  # 求延遲至少需要幾筆共同的資料
_MOST_DELAYS = 20_000  # 最多嘗試幾個延遲
_MOST_SAMPLES = 4000  # 尋找大概的位置時最多使用幾筆
_CANDIDATES = 8  # 使用全部的資料再確認的位置
_SIMILAR = 0.5  # 相關係數低於這個值時，視為形狀不相似
_EXACT = 1e-6  # 沒有雜訊時，形狀相差（平方）在這個範圍內視為相同
_RIVAL = (1.2, 1e-4)  # 另一個延遲的形狀相差（平方）在幾倍加上多少以內時提醒
_STEADY_SHARE = 0.1  # 沒有指定穩態時，使用最後的這個比例
_STEADY_CHANGE = 0.02  # 穩態期間的改變達到量測範圍的這個比例時提醒
_BLOCKS = 5
_EDGE = 1e-9  # 和資料兩端相差這個比例以內時，視為捨入誤差


class ComparisonError(LabControlError):
    """兩組資料不能比對，或不足以判斷延遲。"""


@dataclass(frozen=True, eq=False)
class Comparison:
    """比對的結果，單位和量測相同。``error`` 是各時刻的「模擬減量測」。

    ``measured`` 是用到的量測，``simulated`` 是移動 ``delay`` 之後在相同時刻的模擬。
    ``mean`` 是平均誤差（固定的偏移），``deviation`` 是扣除平均後的部分：
    ``rmse² = mean² + deviation²``。``largest`` 是絕對值最大的誤差，保留正負號。
    ``steady`` 是 ``steady_start`` 秒以後的平均誤差。``relative`` 是 RMSE 和量測變化範圍的比，
    量測沒有改變時是 None。``within`` 是誤差不超過量測誤差範圍的比例，沒有提供範圍時是 None。
    ``uncertainty`` 是用到的誤差範圍。``searched`` 是求延遲使用的量測時段（秒），直接指定延遲時是 None。
    """

    measured: Variable
    simulated: Variable
    error: Variable
    delay: Variable
    rmse: Variable
    mean: Variable
    deviation: Variable
    largest: Variable
    largest_time: float
    steady: Variable
    steady_start: float
    relative: float | None
    within: float | None
    uncertainty: Variable | None
    searched: tuple[float, float] | None
    notes: tuple[str, ...]


def compare(
    simulated: Variable,
    measured: Variable,
    *,
    delay: float | tuple[float, float] = 0.0,
    start: float | None = None,
    stop: float | None = None,
    steady: float | None = None,
    at_rest: bool = False,
    uncertainty: Variable | None = None,
) -> Comparison:
    """比對模擬與量測。兩者都是每筆一個實數的時間序列，時刻可以不同，單位會自動換算。

    ``delay`` 是量測比模擬晚的秒數；兩個數字表示在這個範圍內尋找形狀最相似的延遲，
    固定的偏移與倍率不影響尋找的結果。``start``、``stop`` 是要比對的時段，``steady`` 是穩態開始的
    時刻，都以量測的時間為準；沒有指定 ``steady`` 時使用最後 10% 的時間。
    ``at_rest`` 表示模擬開始之前保持在第一筆的值，否則沒有模擬的時刻不比對，也不外插。
    ``uncertainty`` 是量測的誤差範圍，時刻須和量測相同，例如影片量測的「誤差範圍」。
    """
    for variable in (simulated, measured):
        _check_series(variable)
    model = _converted(simulated, measured)
    notes: list[str] = []
    time, values, limits = _usable(measured, uncertainty, start, stop, notes)
    known = np.isfinite(model.values)
    if not known.any():
        raise ComparisonError(f"「{model.name}」沒有可以使用的數值", fix="選擇有資料的模擬")
    model_time, model_values = model.time[known], model.values[known]  # type: ignore[index]

    searched = None
    if isinstance(delay, tuple):
        low, high = _checked_range(delay)
        shift, searched, more = _find_delay(
            (model_time, model_values), (time, values), (low, high), at_rest, (model, measured)
        )
        notes += more
    else:
        shift = _finite(delay, "延遲")

    at, covered = _positions(time, shift, model_time, at_rest)
    if not covered.any():
        first, last = model_time[0] + shift, model_time[-1] + shift
        raise ComparisonError(
            f"沒有共同的時段：「{measured.name}」是 {time[0]:.6g} 到 {time[-1]:.6g} 秒，"
            f"「{model.name}」移動延遲後是 {first:.6g} 到 {last:.6g} 秒",
            fix="以「時間整理」讓兩者使用相同的起點，或修改延遲",
        )
    if not covered.all():
        notes.append(
            f"量測的 {len(time)} 筆中，有 {np.count_nonzero(~covered)} 筆的時刻沒有模擬，沒有比對"
        )
    time, values, at = time[covered], values[covered], at[covered]
    limits = None if limits is None else limits[covered]
    matched = interpolate(None, model, Variable("時刻", at, "s"))
    notes += matched.notes
    error = matched.value.values - values
    return _measures(measured, time, values, matched.value, error, shift, searched, steady, limits,
                     notes)  # fmt: skip


def _measures(
    measured: Variable,
    time: np.ndarray,
    values: np.ndarray,
    model: Variable,
    error: np.ndarray,
    shift: float,
    searched: tuple[float, float] | None,
    steady: float | None,
    limits: np.ndarray | None,
    notes: list[str],
) -> Comparison:
    """由各時刻的誤差計算指標。"""

    def result(what: str, value: np.ndarray | float, at: np.ndarray | None = None) -> Variable:
        difference = None if measured.temperature is None else Temperature.DIFFERENCE
        return Variable(f"{measured.name}_{what}", value, measured.unit, at, difference)

    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(error.mean())
        deviation = float(np.sqrt(((error - mean) ** 2).mean()))
        rmse = float(np.sqrt((error**2).mean()))
        size = float(np.ptp(values))
    if not np.isfinite([mean, deviation, rmse, size]).all():
        raise ComparisonError("數值太大，無法計算誤差", fix="換算成較大的單位")
    top = int(np.abs(error).argmax())

    if steady is None:
        begin = float(time[-1] - _STEADY_SHARE * (time[-1] - time[0]))
    else:
        begin = _finite(steady, "穩態開始的時刻")
    last = time >= begin - _EDGE * max(1.0, abs(begin))
    if not last.any():
        raise ComparisonError(
            f"穩態由 {begin:.6g} 秒開始，但比對的資料只到 {time[-1]:.6g} 秒",
            fix="把穩態開始的時刻提早",
        )
    notes += _steady_notes(
        ((measured.name, values[last]), (model.name.removesuffix("_內插"), (values + error)[last])),
        size,
    )
    within = None
    if limits is not None:
        given = np.isfinite(limits)
        if given.any():
            within = float(np.mean(np.abs(error[given]) <= limits[given]))
        if not given.all():
            notes.append(
                f"有 {np.count_nonzero(~given)} 筆沒有量測誤差的範圍，不列入「在量測誤差內」的比例"
            )
    return Comparison(
        measured=replace(measured, values=values, time=time),
        simulated=replace(model, name=f"{measured.name}_對齊模擬", time=time),
        error=result("比對誤差", error, time),
        delay=Variable(f"{measured.name}_延遲", shift, "s"),
        rmse=result("RMSE", rmse),
        mean=result("平均誤差", mean),
        deviation=result("誤差標準差", deviation),
        largest=result("最大誤差", float(error[top])),
        largest_time=float(time[top]),
        steady=result("穩態誤差", float(error[last].mean())),
        steady_start=begin,
        relative=rmse / size if size > 0 else None,
        within=within,
        uncertainty=None if limits is None else result("誤差範圍", limits, time),
        searched=searched,
        notes=tuple(notes),
    )


# --- 檢查資料 ---


def _check_series(variable: Variable) -> None:
    if variable.time is None:
        raise ComparisonError(f"「{variable.name}」不是時間序列", fix="使用有時間的變數")
    if variable.values.dtype != np.float64 or variable.values.ndim != 1:
        raise ComparisonError(
            f"「{variable.name}」的每一筆不是一個實數", fix="選擇實數的變數，向量與矩陣只取一個元素"
        )
    if not len(variable.time):
        raise ComparisonError(f"「{variable.name}」沒有資料", fix="選擇有資料的變數")
    infinite = np.flatnonzero(np.isinf(variable.values))
    if len(infinite):
        raise ComparisonError(
            f"「{variable.name}」在 {variable.time[infinite[0]]:.6g} 秒是無限大",
            fix="先移除這些資料，或以「時間整理」取出正常的時段",
        )


def _converted(variable: Variable, target: Variable) -> Variable:
    """換算成 ``target`` 的單位；單位不能互換時，說明是哪兩個變數。"""
    try:
        return variable.matched(target)
    except LabControlError as error:
        raise ComparisonError(
            f"「{variable.name}」與「{target.name}」不能比對：{error.reason}", fix=error.fix
        ) from error


def _usable(
    measured: Variable,
    uncertainty: Variable | None,
    start: float | None,
    stop: float | None,
    notes: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """指定時段內不是缺值的量測：時刻、數值與誤差範圍。"""
    time, values = measured.time, measured.values
    assert time is not None
    limits = None
    if uncertainty is not None:
        _check_series(uncertainty)
        if not np.array_equal(uncertainty.time, time):  # type: ignore[arg-type]
            raise ComparisonError(
                f"「{uncertainty.name}」和「{measured.name}」的時刻不同",
                fix="使用同一次量測得到的誤差範圍",
            )
        # 誤差範圍是差值：溫度的範圍是溫差。
        kind = None if measured.temperature is None else Temperature.DIFFERENCE
        limits = _converted(uncertainty, replace(measured, temperature=kind)).values
        if (limits < 0).any():
            raise ComparisonError(
                f"「{uncertainty.name}」有負值，不是誤差的範圍", fix="選擇量測的誤差範圍"
            )
    low = -math.inf if start is None else _finite(start, "開始的時間")
    high = math.inf if stop is None else _finite(stop, "結束的時間")
    if low >= high:
        raise ComparisonError(
            f"開始的時間 {low:.6g} 秒沒有早於結束的 {high:.6g} 秒", fix="讓開始早於結束"
        )
    slack = _EDGE * max(1.0, float(np.abs(time[[0, -1]]).max()))
    inside = (time >= low - slack) & (time <= high + slack)
    if not inside.any():
        raise ComparisonError(
            f"「{measured.name}」在指定的時段沒有資料，它的時間是 {time[0]:.6g} 到"
            f" {time[-1]:.6g} 秒",
            fix="把開始與結束改到這個範圍",
        )
    missing = inside & np.isnan(values)
    kept = inside & ~missing
    if not kept.any():
        raise ComparisonError(
            f"「{measured.name}」在這段時間都是缺值", fix="改用有資料的時段或變數"
        )
    if missing.any():
        notes.append(f"「{measured.name}」有 {np.count_nonzero(missing)} 筆缺值，沒有比對")
    return time[kept], values[kept], None if limits is None else limits[kept]


def _finite(value: object, name: str) -> float:
    number = isinstance(value, (int, float, np.integer, np.floating))
    if not number or isinstance(value, bool) or not math.isfinite(value):  # type: ignore[arg-type]
        raise ComparisonError(f"{name} {value!r} 不合規定", fix="使用以秒為單位的數字")
    return float(value)  # type: ignore[arg-type]


def _checked_range(delay: tuple[float, ...]) -> tuple[float, float]:
    if len(delay) != 2:
        raise ComparisonError(f"延遲的範圍 {delay!r} 不合規定", fix="使用最小與最大兩個數字")
    low, high = _finite(delay[0], "最小的延遲"), _finite(delay[1], "最大的延遲")
    if low >= high:
        raise ComparisonError(
            f"最小的延遲 {low:.6g} 秒沒有小於最大的 {high:.6g} 秒", fix="讓最小值小於最大值"
        )
    return low, high


def _positions(
    time: np.ndarray, shift: float, known: np.ndarray, at_rest: bool
) -> tuple[np.ndarray, np.ndarray]:
    """量測的各時刻對應模擬的哪個時刻，以及該處有沒有模擬。"""
    at = time - shift
    slack = _EDGE * max(1.0, float(np.abs(known[[0, -1]]).max()), abs(shift))
    covered = at <= known[-1] + slack
    if not at_rest:
        covered &= at >= known[0] - slack
    return np.clip(at, known[0], known[-1]), covered


# --- 延遲 ---


def _find_delay(
    model: tuple[np.ndarray, np.ndarray],
    data: tuple[np.ndarray, np.ndarray],
    limits: tuple[float, float],
    at_rest: bool,
    variables: tuple[Variable, Variable],
) -> tuple[float, tuple[float, float], list[str]]:
    """範圍內形狀最相似的延遲，求解使用的時段，以及提醒。

    每個延遲都使用相同的量測資料，否則會偏向重疊較少、剛好較容易符合的延遲。
    """
    (known, model_values), (time, values) = model, data
    low, high = limits
    first, last = known[0] + high, known[-1] + low
    slack = _EDGE * max(1.0, abs(first), abs(last))
    common = time <= last + slack
    if not at_rest:
        common &= time >= first - slack
    count = np.count_nonzero(common)
    if count < _LEAST_SEARCH:
        raise ComparisonError(
            f"延遲由 {low:.6g} 到 {high:.6g} 秒時，都有模擬的量測只有 {count} 筆，"
            f"至少需要 {_LEAST_SEARCH} 筆",
            fix="縮小延遲的範圍，或增加模擬的時間",
        )
    whole = float(np.ptp(values))
    time, values = time[common], values[common]
    used = float(np.ptp(values))
    if used == 0 or np.ptp(model_values) == 0:
        still = variables[1] if used == 0 else variables[0]
        raise ComparisonError(
            f"「{still.name}」在這段時間沒有改變，不能判斷延遲",
            fix="使用包含變化的時段，或直接指定延遲",
        )

    def unlike(at: np.ndarray, of: np.ndarray) -> Callable[[float], float]:
        """1 減相關係數的平方；相關是負的時候是 1 以上。"""
        centred = of - of.mean()
        centred /= np.sqrt(centred @ centred)

        def cost(shift: float) -> float:
            shifted = np.interp(at - shift, known, model_values)
            shifted = shifted - shifted.mean()
            size = np.sqrt(shifted @ shifted)
            if size <= 1e-12 * scale * math.sqrt(len(at)):
                return 1.0
            likeness = float(centred @ shifted / size)
            # 直接由殘差計算；1 - r² 在 r 接近 1 時會失去有效位數。
            rest = centred - likeness * shifted / size
            return float(rest @ rest) if likeness > 0 else 1.0 - likeness

        return cost

    scale = float(np.abs(model_values).max())
    # 形狀的變化不會比較慢的取樣更快，因此以它的一半為間隔。
    spacing = max(float(np.median(np.diff(x))) for x in (known, time))
    steps = max(50, math.ceil(2 * (high - low) / spacing))
    if steps > _MOST_DELAYS:
        raise ComparisonError(
            f"延遲的範圍 {low:.6g} 到 {high:.6g} 秒，超過取樣間隔的 {_MOST_DELAYS // 2:,} 倍",
            fix="縮小延遲的範圍",
        )
    tried = np.linspace(low, high, steps + 1)
    some, some_values = time, values
    if len(time) > _MOST_SAMPLES:
        # 固定間隔的抽樣遇到週期性的訊號，可能每次都取到相同的相位。
        chosen = np.random.default_rng(0).choice(len(time), _MOST_SAMPLES, replace=False)
        chosen.sort()  # 依順序內插快很多
        some, some_values = time[chosen], values[chosen]
    rough = unlike(some, some_values)
    costs = np.array([rough(shift) for shift in tried])

    padded = np.concatenate([[np.inf], costs, [np.inf]])
    lowest = np.flatnonzero((costs <= padded[:-2]) & (costs <= padded[2:]))
    lowest = lowest[np.argsort(costs[lowest], kind="stable")][:_CANDIDATES]
    exact = unlike(time, values)
    step = float(tried[1] - tried[0])
    found = []
    for i in lowest:
        near = (max(low, tried[i] - step), min(high, tried[i] + step))
        best = minimize_scalar(exact, bounds=near, method="bounded", options={"xatol": 1e-6 * step})
        # 有界的搜尋不會剛好落在端點。
        options = [(float(best.fun), float(best.x)), *((exact(x), float(x)) for x in near)]
        found.append(min([(exact(float(tried[i])), float(tried[i])), *options]))
    found.sort()
    cost, shift = found[0]
    if cost > 1 - _SIMILAR**2:
        raise ComparisonError(
            f"在 {low:.6g} 到 {high:.6g} 秒的範圍內，模擬和量測的形狀都不相似，不能判斷延遲",
            fix="確認選取的變數與正負號是否對應，擴大延遲的範圍，或直接指定延遲",
        )
    hidden = ""
    if used < whole / 2:
        hidden = (
            f"求延遲只使用 {time[0]:.6g} 到 {time[-1]:.6g} 秒，沒有包含量測大部分的變化；"
            "縮小延遲的範圍，或讓模擬提早開始"
        )
    # 多大的延遲差異是資料分不出來的：殘差平方和的增加不到約 95% 的界限。
    limit = cost * (1 + 4 / max(1, len(some) - 3)) + _EXACT
    # 週期性的訊號有好幾個一樣符合的延遲，選擇最小的，並在下方提醒其他的。
    shift = min((x for c, x in found if c <= cost + _EXACT), key=abs)
    if np.count_nonzero(costs <= limit) * step > (high - low) / 2:
        raise ComparisonError(
            f"在 {low:.6g} 到 {high:.6g} 秒的範圍內，各個延遲幾乎一樣符合，不能判斷延遲",
            fix=(f"{hidden}。或" if hidden else "")
            + "使用包含明顯轉折的時段，例如命令改變前後；或直接指定延遲",
        )

    notes = [hidden] if hidden else []
    if min(shift - low, high - shift) < 1e-3 * step:
        notes.append(
            f"延遲 {shift:.6g} 秒剛好在範圍的邊緣，真正的延遲可能在範圍之外；確認後擴大範圍"
        )
    rivals = [x for c, x in found if c <= _RIVAL[0] * cost + _RIVAL[1] and
              abs(x - shift) > 2 * step]  # fmt: skip
    if rivals:
        notes.append(
            f"延遲 {rivals[0]:.6g} 秒也幾乎一樣符合，週期性的訊號常有這種情形；"
            "請依實際情況縮小延遲的範圍"
        )
    return shift, (float(time[0]), float(time[-1])), notes


# --- 穩態 ---


def _steady_notes(parts: tuple[tuple[str, np.ndarray], ...], size: float) -> list[str]:
    """穩態期間資料太少，或數值仍在改變時提醒。"""
    count = len(parts[0][1])
    if count < _BLOCKS:
        return [f"穩態期間只有 {count} 筆資料，穩態誤差容易受單筆的雜訊影響"]
    moving = []
    for name, values in parts:
        means = np.array([part.mean() for part in np.array_split(values, _BLOCKS)])
        # 相鄰兩筆的差主要是雜訊；分段平均的差異要明顯大於雜訊，才是真正的改變。
        noise = float(np.std(np.diff(values))) / math.sqrt(2)
        change = float(np.ptp(means))
        if change > max(_STEADY_CHANGE * size, 5 * noise / math.sqrt(count / _BLOCKS)):
            moving.append(f"「{name}」")
    if not moving:
        return []
    return [f"{'與'.join(moving)}在穩態期間仍在改變，穩態誤差會隨選取的時刻而不同"]
