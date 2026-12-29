"""時域分析：步階與脈衝響應，以及上升時間、超越量、安定時間與穩態誤差。

線性系統的指標由矩陣指數直接求解，不受畫圖用的時間間隔影響；模擬或量測的時間序列只知道各筆的值，
兩筆之間以直線連接。時間的單位是秒，由步階開始的時刻起算。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize

from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _frozen,
    _product,
    _written,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError

_STEP = 0.1  # 每一步相當於最快的成分轉動或衰減多少（弧度或時間常數）
_GONE = 40.0  # 經過幾個時間常數後，一個成分小到不必再細分時間
_SHOWN = 8.0  # 自動選擇的時間包含最慢成分的幾個時間常數
_GROWTH = 7.0  # 不穩定時，畫到最快的成分變成 e 的幾次方倍
_EQUAL = 1e-9  # 和界線相差小於變化量的這個比例時，視為剛好在界線上
_MAX_SHOWN = 200_000
_MAX_POINTS = 2_000_000
_BLOCK = 256

_TAIL = 0.1  # 沒有指定最終值時，使用最後的這個比例
_FEW = 5  # 平均或上升期間少於這個筆數時提醒


class TimeResponseError(LabControlError):
    """時間序列不能求得步階響應的指標。"""


@dataclass(frozen=True, eq=False)
class TimeResponse:
    """``values`` 是各時刻的輸出，開始之前的狀態是 0。

    自動選擇的時刻間隔不固定，變化快的部分較密。離散系統只有取樣時刻的值，畫圖時須畫成階梯。
    ``impulse`` 是時刻 0 的無限高脈衝的面積，只有連續系統的脈衝響應且有直接饋通時不是 0，
    沒有包含在 ``values`` 中。
    """

    time: np.ndarray
    values: np.ndarray
    impulse: float
    notes: tuple[str, ...]


@dataclass(frozen=True)
class StepMetrics:
    """步階響應的指標，時間（秒）由步階開始起算，數值的單位和輸出相同。

    ``rise_time`` 是第一次到達變化量的 10% 到第一次到達 90% 的時間（可以改變比例）。
    ``settling_time`` 是最後一次進入最終值 ± ``band`` × 變化量的時刻；結束時仍在範圍外是無限大。
    ``overshoot`` 與 ``undershoot`` 是超過最終值與往反方向的最大量，和變化量的比，0.1 是 10%。
    ``peak`` 是超過最終值最多的輸出，在 ``peak_time``；沒有超過時兩者都是 NaN。
    ``steady_error`` 是命令減去最終值，沒有命令或單位不同時是 NaN。
    ``span`` 是步階的時刻與分析的最後一筆，使用紀錄本身的時間；線性系統是 0 與無限大。
    """

    initial: float
    final: float
    rise_time: float
    settling_time: float
    overshoot: float
    undershoot: float
    peak: float
    peak_time: float
    steady_error: float
    band: float
    span: tuple[float, float]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class SteadyErrors:
    """以負回授直接接回後，誤差（命令減輸出）最後停在多少。

    ``type`` 是開迴路中積分的個數，``constant`` 是誤差常數：依個數為 0、1、2，是位置、速度與加速度常數。
    ``step``、``ramp`` 與 ``parabola`` 的命令分別是 1、t 與 t²/2；持續變大時是無限大。
    """

    type: int
    constant: float
    step: float
    ramp: float
    parabola: float


# --- 線性系統 ---


def step_response(system: LinearSystem, time: Any = None) -> TimeResponse:
    """輸入在時刻 0 由 0 變成 1 時的輸出。

    ``time`` 是一列遞增的時刻（秒），也可以是一個數字，表示結束的時刻；不填時自動選擇。
    不穩定的系統也可以計算。
    """
    _single(system)
    at, notes = _instants(system, time)
    if system.sample_time is not None:
        # 多加一個固定不變的狀態，代表輸入
        states = _augmented(system)
        values = _picked(states, at, system.sample_time)
    else:
        values = _continuous(_augmented(system), at)
    return _response(system, at, values, 0.0, notes)


def impulse_response(system: LinearSystem, time: Any = None) -> TimeResponse:
    """脈衝輸入的輸出，也就是步階響應的變化率。``time`` 的用法和 ``step_response`` 相同。

    連續系統的脈衝面積是 1；離散系統的輸入是第一個取樣時刻為 1、其餘為 0，不除以取樣週期。
    """
    _single(system)
    at, notes = _instants(system, time)
    a, b, c = _scaled(system)
    d = float(system.d[0, 0])
    if system.sample_time is None:
        if d:
            notes.append(f"系統有直接饋通，時刻 0 另有面積 {d:.6g} 的脈衝，沒有包含在數值中")
        return _response(system, at, _continuous((a, b, c), at), d, notes)
    # 第 k 個取樣時刻的輸出是 C A^(k-1) B；以延遲一步的狀態表示
    n = len(a)
    shifted = np.zeros((n + 1, n + 1))
    shifted[:n, :n], shifted[:n, n] = a, b
    values = _picked((shifted, np.eye(n + 1)[n], np.append(c, d)), at, system.sample_time)
    return _response(system, at, values, 0.0, notes)


def step_metrics(
    system: LinearSystem, band: float = 0.02, levels: tuple[float, float] = (0.1, 0.9)
) -> StepMetrics:
    """線性系統步階響應的指標，命令是 1。穩態誤差只有輸出和命令是同一個量時才有意義。

    離散系統只使用取樣時刻的值，時間都是取樣週期的倍數。沒有穩定值時拒絕並說明原因。
    """
    _single(system)
    band, levels = _checked(band, levels, LinearSystemError)
    if not system.stable:
        bad = [m for m in system.modes if m.stability is not Stability.STABLE and m.pole.imag >= 0]
        listed = "、".join(_written(m.pole, pair=True) for m in bad[:8])
        reason = f"系統是{system.stability.value}（極點 {listed}），輸出沒有穩定值，不能計算指標"
        if any(m.pole in system.cancelled for m in bad):
            reason += "；和零點相消的極點由輸出看不到，但內部的狀態不會停止"
        raise LinearSystemError(reason, fix="先以回授使系統穩定；只需要曲線時使用 step_response")
    final = float(system.steady_gain[0, 0])
    course = _Course(system)
    time, away = course.nodes(band * abs(final))
    if abs(final) <= 1e-12 * float(np.abs(away + final).max()):
        raise LinearSystemError(
            "穩態的倍率是 0，輸出最後回到原來的值，百分比沒有意義",
            fix="以 step_response 查看曲線",
        )
    ratio = 1 + away / final
    begin, rise, settling = _measure(time, ratio, band, levels, course.locator(time, final))
    top, highest = course.turn(time, ratio, final, int(ratio.argmax()))
    _, lowest = course.turn(time, ratio, final, int(ratio.argmin()))
    over = highest - 1 if highest - 1 > _EQUAL else 0.0
    under = -lowest if -lowest > _EQUAL else 0.0
    return StepMetrics(
        initial=0.0,
        final=final,
        rise_time=rise - begin,
        settling_time=settling,
        overshoot=over,
        undershoot=under,
        peak=final * (1 + over) if over else math.nan,
        peak_time=top if over else math.nan,
        steady_error=1 - final,
        band=band,
        span=(0.0, math.inf),
        notes=(),
    )


def steady_errors(open_loop: LinearSystem) -> SteadyErrors:
    """開迴路以負回授直接接回時，對步階、斜坡與拋物線命令的穩態誤差。"""
    _single(open_loop)
    closed = feedback(open_loop)
    if not closed.stable:
        raise LinearSystemError(
            f"閉迴路是{closed.stability.value}，誤差不會停在固定的值",
            fix="先以 margins 檢查，調整控制器使閉迴路穩定",
        )
    numerator, denominator = open_loop.as_transfer_function()
    if not numerator.any():
        return SteadyErrors(0, 0.0, 1.0, math.inf, math.inf)
    origin = open_loop._origin
    zeros, poles = open_loop._exact_at_origin
    count = int(np.count_nonzero(poles == origin) - np.count_nonzero(zeros == origin))
    if count < 0:  # 微分作用使固定的命令沒有效果
        return SteadyErrors(0, 0.0, 1.0, math.inf, math.inf)
    gain = float(numerator[0] / denominator[0])
    rest = _product(
        zeros[zeros != origin], poles[poles != origin], gain, np.array([origin], complex)
    )
    # 離散系統的積分是 T / (z - 1)
    constant = float(rest[0].real) / (open_loop.sample_time or 1.0) ** count
    errors = [0.0 if k < count else math.inf for k in range(3)]
    if count < 3:
        errors[count] = 1 / (1 + constant) if count == 0 else 1 / constant
    return SteadyErrors(count, constant, *errors)


# --- 時間序列 ---


def measure_step(
    output: Variable,
    command: Variable | None = None,
    *,
    at: float | None = None,
    stop: float | None = None,
    initial: float | None = None,
    final: float | None = None,
    band: float = 0.02,
    levels: tuple[float, float] = (0.1, 0.9),
) -> StepMetrics:
    """由模擬或量測的時間序列求得步階響應的指標。

    ``command`` 是命令的時間序列，用來找出步階的時刻與穩態誤差；只改變一次時不必填 ``at``。
    沒有命令時以 ``at`` 指定步階的時刻。``stop`` 是分析到哪個時刻，預設到命令下一次改變或資料結束。

    ``initial`` 與 ``final`` 的單位和 ``output`` 相同。沒有指定時，分別是步階之前與最後 10% 時間的平均；
    最後仍在改變而沒有穩定值時拒絕並說明原因。
    """
    band, levels = _checked(band, levels, TimeResponseError)
    time, values = _series(output)
    notes: list[str] = []
    missing = np.isnan(values)
    if missing.any():
        notes.append(f"「{output.name}」有 {np.count_nonzero(missing)} 筆缺值，以前後的值直線連接")
        time, values = time[~missing], values[~missing]
        if not len(time):
            raise TimeResponseError(f"「{output.name}」都是缺值", fix="改用有資料的變數")
    begin, before, end, target = _command(output, command, at, notes)
    if stop is not None:
        last = _number("結束的時間", stop)
        if command is not None and last > end:
            raise TimeResponseError(
                f"結束的時間 {last:.6g} 秒晚於命令下一次改變的 {end:.6g} 秒",
                fix="提早結束的時間，或不填",
            )
        end = last
    room = 1e-9 * max(1.0, abs(begin), float(np.abs(time[[0, -1]]).max()))
    # 命令在 end 再次改變時，那一刻的輸出可能已經受影響
    ending = time < end - room if stop is None else time <= end + room
    after = (time >= begin - room) & ending
    if np.count_nonzero(after) < 2:
        raise TimeResponseError(
            f"「{output.name}」在步階的時刻 {begin:.6g} 秒之後只有 {np.count_nonzero(after)} 筆資料",
            fix=f"它的時間是 {time[0]:.6g} 到 {time[-1]:.6g} 秒；修改步階或結束的時刻",
        )
    t, y = time[after], values[after]
    length = float(t[-1]) - begin
    if initial is None:
        start = _start(output, time, values, begin, before, length, room, notes)
    else:
        start = _number("起始值", initial)
    if t[0] > begin + room:  # 步階的時刻沒有資料，此時還沒有改變
        t, y = np.concatenate([[begin], t]), np.concatenate([[start], y])
    if final is None:
        end_value, ripple = _final(t, y, start, band)
        if ripple[1]:
            notes.append(ripple[1])
    else:
        end_value, ripple = _number("最終值", final), (0.0, "")
    change = end_value - start
    if abs(change) <= 1e-12 * max(abs(end_value), abs(start), float(np.abs(y).max())):
        raise TimeResponseError(
            f"最終值和起始值相同（{end_value:.6g}），沒有變化量可以計算比例",
            fix="檢查步階的時刻，或指定起始值與最終值",
        )
    ratio = (y - start) / change
    since = np.maximum(t - begin, 0.0)

    def between(i: int, level: float) -> float:
        share = (level - ratio[i]) / (ratio[i + 1] - ratio[i])
        return float(since[i] + share * (since[i + 1] - since[i]))

    low, high, settling = _measure(since, ratio, band, levels, between)
    highest, lowest = int(ratio.argmax()), int(ratio.argmin())
    over = float(ratio[highest]) - 1
    over = over if over > _EQUAL else 0.0
    under = -float(ratio[lowest]) if -ratio[lowest] > _EQUAL else 0.0
    if math.isinf(high):
        notes.append(f"輸出沒有到達變化量的 {100 * levels[1]:g}%，沒有上升時間")
    elif np.count_nonzero((since > low) & (since < high)) < _FEW:
        notes.append("上升期間只有很少的資料，上升時間受取樣間隔影響")
    if math.isinf(settling):
        notes.append("資料結束時輸出仍在安定的範圍之外，沒有安定時間")
    if over and over <= 2 * ripple[0]:
        notes.append("超越量和最後的起伏大小相近，可能只是雜訊")
    return StepMetrics(
        initial=start,
        final=end_value,
        rise_time=high - low if math.isfinite(high) else math.inf,
        settling_time=settling,
        overshoot=over,
        undershoot=under,
        peak=float(y[highest]) if over else math.nan,
        peak_time=float(since[highest]) if over else math.nan,
        steady_error=target - end_value,
        band=band,
        span=(begin, float(t[-1])),
        notes=tuple(notes),
    )


def _command(
    output: Variable, command: Variable | None, at: float | None, notes: list[str]
) -> tuple[float, float, float, float]:
    """步階的時刻、命令上一次改變的時刻、下一次改變的時刻，以及步階之後的命令。"""
    begin = None if at is None else _number("步階的時刻", at)
    if command is None:
        if begin is None:
            raise TimeResponseError(
                "不知道步階由哪個時刻開始", fix="提供命令的時間序列，或指定步階的時刻"
            )
        return begin, -math.inf, math.inf, math.nan
    time, values = _series(command)
    if np.isnan(values).any():
        raise TimeResponseError(
            f"命令「{command.name}」有缺值", fix="移除缺值，或不使用命令而指定步階的時刻"
        )
    size = float(np.ptp(values))
    changed = np.flatnonzero(np.abs(np.diff(values)) > _EQUAL * size) + 1
    if not len(changed):
        raise TimeResponseError(f"命令「{command.name}」沒有改變", fix="選擇有步階的命令")
    listed = "、".join(f"{time[i]:.6g}" for i in changed[:5]) + (" 等" if len(changed) > 5 else "")
    if begin is None:
        if len(changed) > 1:
            raise TimeResponseError(
                f"命令「{command.name}」改變了 {len(changed)} 次（{listed} 秒），不知道要分析哪一次",
                fix="指定其中一個步階的時刻；逐漸改變的命令不是步階",
            )
        k = 0
    else:
        k = int(np.abs(time[changed] - begin).argmin())
        i = changed[k]
        if not time[i - 1] - _EQUAL <= begin <= time[i] + _EQUAL * max(1.0, abs(begin)):
            raise TimeResponseError(
                f"命令「{command.name}」在 {begin:.6g} 秒沒有改變，它在 {listed} 秒改變",
                fix="把步階的時刻改成命令改變的時刻",
            )
    i = int(changed[k])
    previous = float(time[changed[k - 1]]) if k else -math.inf
    following = float(time[changed[k + 1]]) if k + 1 < len(changed) else math.inf
    try:
        target = float(command.matched(output).values[i])
    except LabControlError as error:
        notes.append(f"沒有計算穩態誤差：{error.reason}")
        target = math.nan
    return (float(time[i]) if begin is None else begin), previous, following, target


def _start(
    output: Variable,
    time: np.ndarray,
    values: np.ndarray,
    begin: float,
    previous: float,
    length: float,
    room: float,
    notes: list[str],
) -> float:
    """步階之前的平均。最多使用分析長度的 10%，之前的步階還沒有穩定時才不會影響太多。"""
    earlier = (time < begin - room) & (time >= max(previous, begin - _TAIL * length) - room)
    if earlier.any():
        return float(values[earlier].mean())
    exact = np.flatnonzero(np.abs(time - begin) <= room)
    if len(exact):
        notes.append("步階之前沒有資料，以步階時刻的輸出當成起始值；有直接饋通時須指定起始值")
        return float(values[exact[0]])
    raise TimeResponseError(f"「{output.name}」在步階之前沒有資料，不知道起始值", fix="指定起始值")


def _final(
    time: np.ndarray, values: np.ndarray, start: float, band: float
) -> tuple[float, tuple[float, str]]:
    """最後一段的平均、起伏和變化量的比，以及提醒。還沒有穩定時丟出錯誤。

    只看最後一段的變化不夠：慢慢接近最終值時每一段都改變很少。因此比較連續三段的平均，
    以等比級數估計之後還會改變多少。
    """
    length = float(time[-1] - time[0])
    edges = time[-1] - _TAIL * length * np.arange(4)
    parts = [(time <= high) & (time > low) for high, low in zip(edges[:-1], edges[1:], strict=True)]
    last, middle, first = parts
    count = np.count_nonzero(last)
    average = float(values[last].mean())
    size = abs(average - start)
    fix = "延長紀錄的時間，或指定最終值；雜訊太大時先濾波，或加大安定的範圍"
    offset = time[last] - time[last].mean()
    slope = float(offset @ values[last] / (offset @ offset)) if count > 1 else 0.0
    rest = values[last] - average - slope * offset
    swing = float(np.ptp(rest)) / 2
    if swing > band * size:
        raise TimeResponseError(
            f"最後 {100 * _TAIL:g}% 的時間仍在 {average:.6g} 附近上下 {swing:.3g} 起伏，"
            f"超過安定的範圍 ±{band * size:.3g}，沒有穩定值",
            fix=fix,
        )
    note = ""
    if count < _FEW:
        note = f"最終值只由 {count} 筆資料平均，容易受單筆的雜訊影響"
    if middle.any() and first.any():
        recent = average - float(values[middle].mean())
        earlier = float(values[middle].mean() - values[first].mean())
        noise = 4 * float(rest.std()) * math.sqrt(2 / count)
        ratio = recent / earlier if earlier else math.inf
        if abs(recent) > max(noise, _EQUAL * size) and ratio > 0:
            left = abs(recent) * ratio / (1 - ratio) if ratio < 1 else math.inf
            if left > band / 2 * size and abs(recent) > band / 20 * size:
                more = "，而且沒有變慢" if math.isinf(left) else f"，估計還會再改變約 {left:.3g}"
                raise TimeResponseError(
                    f"資料結束時輸出仍持續往同一個方向改變{more}，沒有穩定值", fix=fix
                )
            if left > band / 10 * size:
                note = "資料結束時輸出仍稍微改變，最終值與安定時間有誤差；延長紀錄可以改善"
    return average, (swing / size if size else 0.0, note)


def _series(variable: Variable) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(variable, Variable) or variable.time is None:
        name = f"「{variable.name}」" if isinstance(variable, Variable) else repr(variable)
        raise TimeResponseError(f"{name}不是時間序列", fix="使用有時間的變數")
    if variable.values.dtype != np.float64 or variable.values.ndim != 1:
        raise TimeResponseError(
            f"「{variable.name}」的每一筆不是一個實數", fix="選擇實數的變數，向量與矩陣只取一個元素"
        )
    if not len(variable.time):
        raise TimeResponseError(f"「{variable.name}」沒有資料", fix="選擇有資料的變數")
    infinite = np.flatnonzero(np.isinf(variable.values))
    if len(infinite):
        raise TimeResponseError(
            f"「{variable.name}」在 {variable.time[infinite[0]]:.6g} 秒是無限大",
            fix="先移除這些資料，或提早結束的時刻",
        )
    return variable.time, variable.values


def _number(name: str, value: Any) -> float:
    number = isinstance(value, (int, float, np.integer, np.floating))
    if not number or isinstance(value, bool) or not math.isfinite(value):
        raise TimeResponseError(f"{name} {value!r} 不合規定", fix="使用有限的數字")
    return float(value)


# --- 共用的部分 ---


def _checked(
    band: Any, levels: Any, error: type[LabControlError]
) -> tuple[float, tuple[float, float]]:
    def usable(value: Any) -> bool:
        real = isinstance(value, (int, float, np.integer, np.floating))
        return real and not isinstance(value, bool) and 0 < value < 1

    if not usable(band):
        raise error(f"安定的範圍 {band!r} 不合規定", fix="使用 0 到 1 之間的數字，例如 0.02")
    if not isinstance(levels, (tuple, list)) or len(levels) != 2 or not all(map(usable, levels)):
        raise error(f"上升的比例 {levels!r} 不合規定", fix="使用兩個 0 到 1 之間的數字")
    if levels[0] >= levels[1]:
        raise error(f"上升的比例 {levels!r} 沒有由小到大", fix="例如 (0.1, 0.9)")
    return float(band), (float(levels[0]), float(levels[1]))


def _measure(
    time: np.ndarray,
    ratio: np.ndarray,
    band: float,
    levels: tuple[float, float],
    locate: Callable[[int, float], float],
) -> tuple[float, float, float]:
    """第一次到達兩個比例的時刻，以及安定時間。

    相鄰兩點之間只會變大或變小，``locate`` 求出第 i 點之後經過界線的時刻。
    """

    def reached(level: float) -> float:
        above = ratio >= level - _EQUAL
        if not above.any():
            return math.inf
        i = int(above.argmax())
        return float(time[0]) if i == 0 else locate(i - 1, level)

    low, high = map(reached, levels)
    outside = np.flatnonzero(np.abs(ratio - 1) > band + _EQUAL)
    if not len(outside):
        settling = float(time[0])
    elif outside[-1] == len(ratio) - 1:
        settling = math.inf
    else:
        i = int(outside[-1])
        settling = locate(i, 1 + math.copysign(band, ratio[i] - 1))
    return low, high, settling


class _Course:
    """穩定的系統在步階之後和最終值的差距：``c exp(A t) z``，離散系統是 ``c A^k z``。"""

    def __init__(self, system: LinearSystem) -> None:
        self.system = system
        self.period = system.sample_time
        self.a, b, self.c = _scaled(system)
        n = len(self.a)
        if self.period is None:
            self.z = np.linalg.solve(self.a, b) if n else b
            self.slope = self.c @ self.a
        else:
            self.z = np.linalg.solve(self.a - np.eye(n), b) if n else b

    def nodes(self, room: float) -> tuple[np.ndarray, np.ndarray]:
        """各時刻的差距，包含全部的轉向處，因此相鄰兩點之間只會變大或變小。"""
        if not self.system.order:
            return np.array([0.0]), np.array([0.0])
        slowest = max(m.time_constant for m in self.system.modes)
        repeated = max(m.count for m in self.system.modes)
        many = 15.0 + 5 * (repeated - 1)
        while True:
            time, away, slope = self._sampled(many * slowest)
            tail = np.abs(away[time >= 0.75 * time[-1]]).max()
            # 差距持續變小到遠低於安定的範圍，之後不會再離開
            if tail <= 1e-3 * room or many > 100:
                break
            many *= 2
        if self.period is not None:
            return time, away
        return _with_turns(time, away, slope)

    def _sampled(self, length: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.period is not None:
            count = math.ceil(length / self.period) + self.system.order + 1
            _check_count(count)
            away = _stepped(self.a, self.z, self.c, count)
            return self.period * np.arange(len(away)), away, away
        time = _grid(self.system, length)
        rows = _continuous((self.a, self.z, np.stack([self.c, self.slope])), time)
        return time, rows[:, 0], rows[:, 1]

    def _exact(self, row: np.ndarray, time: float) -> float:
        return float(row @ scipy.linalg.expm(self.a * time) @ self.z)

    def locator(self, time: np.ndarray, final: float) -> Callable[[int, float], float]:
        def locate(i: int, level: float) -> float:
            if self.period is not None:  # 到下一個取樣時刻才看得到
                return float(time[i + 1])
            wanted = (level - 1) * final
            return _root(lambda t: self._exact(self.c, t) - wanted, time[i], time[i + 1])

        return locate

    def turn(
        self, time: np.ndarray, ratio: np.ndarray, final: float, i: int
    ) -> tuple[float, float]:
        """第 i 點是最大或最小的值，求出附近轉向處準確的時刻與數值。"""
        if self.period is not None or not 0 < i < len(time) - 1:
            return float(time[i]), float(ratio[i])
        at = _root(lambda t: self._exact(self.slope, t), time[i - 1], time[i + 1], float(time[i]))
        return at, 1 + self._exact(self.c, at) / final


def _with_turns(
    time: np.ndarray, values: np.ndarray, slope: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """加入轉向處，由兩端的值與斜率決定的三次多項式求得。"""
    width = np.diff(time)
    p, q = slope[:-1] * width, slope[1:] * width
    rise = np.diff(values)
    # 斜率是 p + 2 (3 rise - 2 p - q) u + 3 (p + q - 2 rise) u²，u 由 0 到 1
    first, second = 2 * (3 * rise - 2 * p - q), 3 * (p + q - 2 * rise)
    with np.errstate(all="ignore"):
        root = np.sqrt(first**2 - 4 * second * p)
        half = -(first + np.copysign(root, first)) / 2
        shares = np.stack([half / second, p / half])
    inside = (shares > 0) & (shares < 1)
    which = np.nonzero(inside)[1]
    u = shares[inside]
    turns = values[:-1][which] + u * (p[which] + u * (first[which] / 2 + u * second[which] / 3))
    at = np.concatenate([time, time[:-1][which] + u * width[which]])
    order = np.argsort(at, kind="stable")
    return at[order], np.concatenate([values, turns])[order]


def _root(
    function: Callable[[float], float], low: float, high: float, otherwise: float | None = None
) -> float:
    start, end = function(low), function(high)
    if start == 0 or end == 0 or (start > 0) == (end > 0):
        # 差距小於計算的誤差，較接近界線的一端就是答案
        if otherwise is not None:
            return otherwise
        return float(low if abs(start) <= abs(end) else high)
    return float(scipy.optimize.brentq(function, low, high, xtol=1e-15 * high, rtol=1e-13))


def _single(system: LinearSystem) -> None:
    if not isinstance(system, LinearSystem):
        raise LinearSystemError(f"{system!r} 不是線性系統", fix="先以 transfer_function 等函式建立")
    if system.d.shape != (1, 1):
        raise LinearSystemError(
            f"系統有 {system.inputs} 個輸入、{system.outputs} 個輸出",
            fix="先以 channel(輸出, 輸入) 選擇其中一組",
        )


def _scaled(system: LinearSystem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平衡後的 A、B、C，計算誤差不受狀態使用的單位影響。"""
    if not system.order:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0)
    a, (scaling, _) = scipy.linalg.matrix_balance(system.a, permute=False, separate=True)
    return a, system.b[:, 0] / scaling, system.c[0] * scaling


def _augmented(system: LinearSystem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """多加一個狀態代表固定的輸入，它的大小調整到和 A 相近。"""
    a, b, c = _scaled(system)
    n = len(a)
    largest = float(np.abs(b).max(initial=0.0))
    size = float(np.abs(a).max(initial=0.0)) / largest if largest and a.any() else 1.0
    whole = np.zeros((n + 1, n + 1))
    whole[:n, :n], whole[:n, n] = a, b * size
    if not system.continuous:
        whole[n, n] = 1.0
    start = np.zeros(n + 1)
    start[n] = 1 / size
    return whole, start, np.append(c, float(system.d[0, 0]) * size)


def _powers(
    step: np.ndarray, state: np.ndarray, rows: np.ndarray, count: int
) -> Iterator[np.ndarray]:
    """``rows @ step^k @ state``，k 由 0 到 count - 1，每次傳回一段。"""
    block = min(_BLOCK, count)
    # 先算出列向量乘上各次方，再逐段推進狀態，每段只需要一次矩陣乘法
    table = np.empty((block, *rows.shape))
    current = rows
    for k in range(block):
        table[k] = current
        current = current @ step
    jump = np.linalg.matrix_power(step, block)
    for first in range(0, count, block):
        yield (table @ state)[: count - first]
        state = jump @ state


def _stepped(a: np.ndarray, state: np.ndarray, c: np.ndarray, count: int) -> np.ndarray:
    """``c A^k x``，k 由 0 到 count - 1，和差分方程一樣逐步計算。

    不可先算 A 的高次方：取樣很快的轉移函數，極點都很接近 1，次方的捨入誤差會放大許多倍。
    """
    states = np.empty((count, len(state)))
    for k in range(count):
        states[k] = state
        state = a @ state
    return states @ c


def _continuous(system: tuple[np.ndarray, np.ndarray, np.ndarray], time: np.ndarray) -> np.ndarray:
    """``c exp(A t) x``。間隔相同的連續時刻只計算一次矩陣指數。"""
    a, state, c = system
    rows = np.atleast_2d(c)
    result = np.empty((len(time), len(rows)))
    width = np.diff(time)
    with np.errstate(all="ignore"):
        state = scipy.linalg.expm(a * time[0]) @ state if len(a) else state
        result[0] = rows @ state
        near = 1e-9 * width[1:] + 8 * np.finfo(float).eps * np.abs(time[2:])
        breaks = np.flatnonzero(np.abs(np.diff(width)) > near) + 1
        edges = [0, *breaks.tolist(), len(width)] if len(width) else [0]
        for first, last in zip(edges[:-1], edges[1:], strict=True):
            count = last - first
            each = float(time[last] - time[first]) / count
            step = scipy.linalg.expm(a * each) if len(a) else a
            result[first : last + 1] = np.concatenate(list(_powers(step, state, rows, count + 1)))
            state = np.linalg.matrix_power(step, count) @ state
    return result if np.ndim(c) == 2 else result[:, 0]


def _picked(
    system: tuple[np.ndarray, np.ndarray, np.ndarray], time: np.ndarray, period: float
) -> np.ndarray:
    """離散系統在各取樣時刻的輸出。"""
    a, state, c = system
    index = np.rint(time / period).astype(int)
    with np.errstate(all="ignore"):
        return _stepped(a, state, c, int(index[-1]) + 1)[index]


def _response(
    system: LinearSystem, time: np.ndarray, values: np.ndarray, impulse: float, notes: list[str]
) -> TimeResponse:
    bad = np.flatnonzero(~np.isfinite(values))
    if len(bad):
        raise LinearSystemError(
            f"系統不穩定，{time[bad[0]]:.6g} 秒之後的輸出超出可以計算的範圍",
            fix="縮短時間",
        )
    if system.stability is Stability.UNSTABLE:
        notes.append("系統不穩定，輸出或內部的狀態會持續變大")
    return TimeResponse(_frozen(time), _frozen(values), impulse, tuple(notes))


# --- 時刻 ---


def _instants(system: LinearSystem, time: Any) -> tuple[np.ndarray, list[str]]:
    notes: list[str] = []
    if time is None:
        length = _length(system)
        if system.sample_time is None:
            # 阻尼很小時縮短時間，不減少每個週期的點數
            while len(at := _grid(system, length, limit=_MAX_SHOWN)) > _MAX_SHOWN:
                length /= 2
                notes = ["阻尼很小，只包含一部分的時間；須看到更後面時指定時間"]
            return at, notes
        count = math.ceil(length / system.sample_time) + system.order
        if count > _MAX_SHOWN:
            count = _MAX_SHOWN
            notes.append("變化比取樣週期慢很多，只包含一部分的時間；須看到更後面時指定時間")
        return system.sample_time * np.arange(count + 1), notes
    try:
        given = np.asarray(time)
    except ValueError:
        given = np.asarray(None)
    if given.dtype.kind not in "iuf" or given.ndim > 1 or not given.size:
        raise LinearSystemError("時間不是一列數字", fix="使用以秒為單位、遞增的時刻，或結束的時刻")
    given = given.astype(np.float64)
    if not np.isfinite(given).all() or given.min() < 0:
        raise LinearSystemError(
            "時間含有負值、NaN 或無限大", fix="步階由 0 秒開始，使用 0 以上的時刻"
        )
    if given.ndim == 0:
        if given == 0:
            raise LinearSystemError("結束的時刻是 0", fix="使用大於 0 的時間")
        if system.sample_time is None:
            return _grid(system, float(given)), notes
        count = math.floor(float(given) / system.sample_time * (1 + 1e-12))
        _check_count(count)
        return system.sample_time * np.arange(count + 1), notes
    if (np.diff(given) <= 0).any():
        raise LinearSystemError("時間沒有遞增", fix="由小到大排列，並移除重複的時刻")
    _check_count(len(given))
    if system.sample_time is not None:
        index = given / system.sample_time
        _check_count(float(index[-1]))
        off = np.flatnonzero(np.abs(index - np.rint(index)) > 1e-6)
        if len(off):
            raise LinearSystemError(
                f"{given[off[0]]:.6g} 秒不是取樣週期 {system.sample_time:g} 秒的倍數",
                fix="離散系統只有取樣時刻的輸出，使用取樣週期的倍數",
            )
    return given, notes


def _length(system: LinearSystem) -> float:
    """自動選擇的時間長度。"""
    decays = [m.time_constant for m in system.modes if 0 < m.time_constant < math.inf]
    grows = [-m.time_constant for m in system.modes if m.time_constant < 0]
    if grows:
        return _GROWTH * min(grows)
    around = [
        2 * math.pi / m.frequency
        for m in system.modes
        if math.isinf(m.time_constant) and m.frequency > 0
    ]
    lengths = [_SHOWN * max(decays, default=0.0), 5 * max(around, default=0.0)]
    return max(lengths) or 10 * (system.sample_time or 1.0)


def _grid(system: LinearSystem, length: float, limit: int = _MAX_POINTS) -> np.ndarray:
    """每一段的間隔固定，由當時還沒有消失的成分中最快的決定。超過上限時只傳回足以判斷的長度。"""
    modes = [(m.frequency, _GONE * m.time_constant) for m in system.modes if m.frequency > 0]
    # 不會消失的成分一直列入
    modes = [(w, end if end > 0 else math.inf) for w, end in modes]
    edges = sorted({0.0, length, *(end for _, end in modes if end < length)})
    pieces = [np.zeros(1)]
    total = 0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        fastest = max((w for w, end in modes if end > low), default=0.0)
        count = max(math.ceil((high - low) * fastest / _STEP), 20)
        total += count
        if total > limit:
            if limit == _MAX_POINTS:
                _check_count(total)
            return np.zeros(limit + 1)
        pieces.append(low + (high - low) * np.arange(1, count + 1) / count)
    return np.concatenate(pieces)


def _check_count(count: float) -> None:
    if count > _MAX_POINTS:
        raise LinearSystemError(
            f"需要計算 {count:.3g} 個時刻，超過上限 {_MAX_POINTS} 個",
            fix="縮短時間；阻尼極小或取樣遠快於變化的系統，改以極點的時間常數估計",
        )
