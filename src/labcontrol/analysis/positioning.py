"""由量測的位置估計定位機構的速度上限、延遲與死區，並列出不確定度。

適用於收到命令後以固定的速度移動到目標的機構，例如伺服機、滑台與電動閥。
不確定度分成兩部分再相加：隨機的部分是 95% 信賴區間；量測的誤差範圍可能整段偏向同一邊，
不會因為筆數增加而變小，因此以最不利的情形計算上限。
"""

from __future__ import annotations

import enum
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2
from scipy.stats import t as student

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import combined_unit

_LEVEL = 0.95
_SETTLED = 0.2  # 以兩次命令之間的最後這個比例作為停止時的位置
_MIDDLE = 0.2  # 計算速度時，不使用開始與最後的這個比例，避開加速與減速
_LEAST_REST = 3  # 停止時至少需要幾筆
_LEAST_MOVING = 5  # 等速的部分至少需要幾筆
_CLEAR = 8.0  # 移動的距離至少是停止時起伏（標準差）的幾倍
_STILL = 0.05  # 停止期間的改變超過移動距離的這個比例時，視為還沒有停止
_BENT = 0.1  # 中段的速度改變超過這個比例時提醒
_RESOLVED = 3.5  # 兩次讀值的差超過讀值誤差的幾倍時，視為有移動；命令很多時也不會誤判
_LEAST_STILL = 5  # 至少有幾次沒有移動，才由它們估計讀值的誤差
_ONE_WAY = 0.8  # 改變的平均達到方均根的這個比例時，都朝同一個方向，是移動而不是誤差


class PositioningError(LabControlError):
    """資料不足以估計速度、延遲或死區。"""


class Change(enum.Enum):
    """哪些改變是命令。指示燈閃一下代表一次命令時，只使用亮起或熄滅。"""

    ANY = "每次改變"
    RISE = "只有增加或亮起"
    FALL = "只有減少或熄滅"


@dataclass(frozen=True)
class Estimate:
    """估計值與不確定度：真正的值約有 95% 的機會在 ``value ± error`` 以內。

    ``random`` 是隨機的部分，由資料的起伏計算；``error`` 另外包含量測的誤差範圍造成的上限。
    """

    value: float
    error: float
    random: float
    unit: str | None

    def variable(self, name: str) -> Variable:
        return Variable(name, self.value, self.unit, note=f"不確定度 ±{self.error:.6g}")

    def margin(self, name: str) -> Variable:
        """不確定度本身。"""
        return Variable(name, self.error, self.unit, note="不確定度（95%）")


@dataclass(frozen=True)
class Move:
    """一次移動。``speed`` 有正負號，``delay`` 是命令到開始移動的時間（s）。"""

    command: float
    start: float
    stop: float
    speed: Estimate
    delay: Estimate
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Motion:
    """全部移動的整理。``speed`` 是速度大小的平均，``delay`` 是平均延遲。

    ``shortest`` 與 ``longest`` 是各次延遲的最小與最大值（s）。
    """

    moves: tuple[Move, ...]
    speed: Estimate
    delay: Estimate
    shortest: float
    longest: float
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class DeadBand:
    """死區，單位和命令相同。

    ``below`` 是沒有造成移動的最大差距，``above`` 是造成移動的最小差距，死區在兩者之間。
    ``slope`` 是每單位命令的位置改變，``shortfall`` 是停止的位置和命令的差距：接近 0 表示會到達
    目標，和死區相近表示停在死區的邊緣。``moved`` 是各個命令有沒有造成移動，``gap`` 是命令和
    送出之前停止的位置的差距；第一個命令不使用，分別是 False 與缺值。
    """

    band: Estimate
    below: float
    above: float
    slope: Estimate
    shortfall: Estimate
    moved: np.ndarray
    gap: np.ndarray
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Rests:
    """各個命令之後停止的位置。``noise`` 是每個位置隨機的誤差（95%），``notes`` 說明它的依據。"""

    commands: Variable
    positions: Variable
    noise: float
    notes: tuple[str, ...]


# --- 命令的時刻 ---


def command_times(
    command: Variable, change: Change = Change.ANY
) -> tuple[tuple[float, ...], float]:
    """命令每次改變的時刻，以及時刻的最大誤差（s）。

    ``command`` 是命令或指示燈的時間序列。改變發生在前後兩筆之間，因此取中間，誤差是間隔的一半。
    """
    time, values = _series(command, "命令", (np.float64, np.bool_, np.int64))
    if values.dtype == np.float64 and not np.isfinite(values).all():
        raise PositioningError(f"「{command.name}」有缺值", fix="使用完整的命令，或直接填入時刻")
    before, after = values[:-1], values[1:]
    if change is Change.RISE:
        changed = np.flatnonzero(after > before)
    elif change is Change.FALL:
        changed = np.flatnonzero(after < before)
    else:
        changed = np.flatnonzero(after != before)
    if not len(changed):
        kind = {Change.ANY: "改變", Change.RISE: "增加或亮起", Change.FALL: "減少或熄滅"}[change]
        raise PositioningError(f"「{command.name}」沒有{kind}", fix="選擇包含命令改變的資料")
    if len(changed) > 1 and (np.diff(changed) == 1).any():
        raise PositioningError(
            f"「{command.name}」連續改變，不是一次到位的命令",
            fix="使用步階的命令；指示燈只亮一格或曾被遮住時，只使用亮起的時刻並移除多餘的",
        )
    early, late = time[changed], time[changed + 1]
    return tuple(((early + late) / 2).tolist()), float((late - early).max() / 2)


# --- 速度與延遲 ---


def measure_motion(
    position: Variable,
    commands: Sequence[float],
    *,
    command_error: float = 0.0,
    uncertainty: Variable | None = None,
) -> Motion:
    """由每次命令之後的移動估計速度與延遲。

    ``commands`` 是各次命令的時刻（s），``command_error`` 是時刻的最大誤差；由指示燈或命令的
    時間序列以 ``command_times`` 取得。機構在每次命令之前與下一次命令之前都必須已經停止。
    ``uncertainty`` 是位置的誤差範圍，時刻須和位置相同，例如影片量測的「誤差範圍」。
    """
    time, values, limits = _position(position, uncertainty)
    late = _amount(command_error, "命令時刻的誤差")
    at = _times(commands, time)
    unit = None if position.unit is None else combined_unit((position.unit, 1), ("s", -1))
    edges = [float(time[0]), *at, float(time[-1])]
    moves = tuple(
        _move((time, values, limits), edges[i : i + 3], late, unit, first=i == 0)
        for i in range(len(at))
    )
    notes = [f"{move.command:.6g} 秒的命令：{note}" for move in moves for note in move.notes]
    speeds = [_absolute(move.speed) for move in moves]
    speed, differs = _average(speeds)
    if differs:
        notes.append(
            f"各次的速度由 {min(s.value for s in speeds):.4g} 到 {max(s.value for s in speeds):.4g}，"
            "差異大於不確定度；可能和方向、負載或電源有關，平均值不代表每一次"
        )
    delay, differs = _average([move.delay for move in moves])
    delays = [move.delay.value for move in moves]
    if differs:
        notes.append(
            f"各次的延遲由 {min(delays):.4g} 到 {max(delays):.4g} 秒，差異大於不確定度；"
            "每隔固定時間才讀取命令的機構會有這種情形"
        )
    if len(moves) == 1:
        notes.append("只有一次移動，看不出每次的差異；重複數次並包含兩個方向，結果較可靠")
    if delay.value + delay.error < 0:
        notes.append("延遲是負值，移動比命令早；確認命令的時刻與位置使用相同的時間起點")
    return Motion(moves, speed, delay, min(delays), max(delays), tuple(notes))


def _move(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
    edges: Sequence[float],
    late: float,
    unit: str | None,
    first: bool,
) -> Move:
    """``edges`` 是前一次命令（或資料的開始）、這次命令、下一次命令（或資料的結束）。"""
    time, values, limits = data
    previous, command, following = edges
    where = f"{command:.6g} 秒的命令"
    # 第一次命令之前沒有移動，因此全部可以使用。
    begin = previous if first else command - _SETTLED * (command - previous)
    before = (time >= begin) & (time <= command - late)
    # 剛好在下一次命令的時刻，還沒有受到它的影響。
    after = (time >= following - _SETTLED * (following - command)) & (time <= following - late)
    for rest, name in ((before, "之前"), (after, "移動之後")):
        if np.count_nonzero(rest) < _LEAST_REST:
            raise PositioningError(
                f"{where}{name}，停止時的資料不到 {_LEAST_REST} 筆",
                fix="讓機構在每次命令之前與移動之後多停留一段時間，或移除這次命令",
            )
    start, stop = float(values[before].mean()), float(values[after].mean())
    distance = stop - start
    spread = max(float(values[before].std(ddof=1)), float(values[after].std(ddof=1)))
    least = 1e-9 * float(np.abs(values).max())  # 捨入誤差
    for rest, name in ((before, "之前還在移動"), (after, "之後沒有停止")):
        if abs(_drift(time[rest], values[rest])) > _STILL * abs(distance) + 2 * spread + least:
            raise PositioningError(f"{where}{name}", fix="讓兩次命令之間的時間更長，或移除這次命令")
    if abs(distance) <= max(_CLEAR * spread, least):
        raise PositioningError(
            f"{where}之後，位置只改變 {abs(distance):.4g}，和停止時的起伏分不出來",
            fix="確認位置與命令使用相同的時間起點；使用較大的移動，或移除這次命令",
        )

    chosen = _middle(time, values, (command - late, following), start, distance, where)
    x, y, e = time[chosen], values[chosen], limits[chosen]
    count = len(x)
    centre = float(x.mean())
    offset = x - centre
    weights = offset / float(offset @ offset)
    level, slope = float(y.mean()), float(weights @ y)
    if slope * distance <= 0:
        raise PositioningError(f"{where}之後，移動的方向不一致", fix="檢查位置的資料是否正確")
    variance = float(np.sum((y - level - slope * offset) ** 2)) / (count - 2)
    quantile = float(student.ppf((1 + _LEVEL) / 2, count - 2))
    speed_random = quantile * math.sqrt(variance * float(weights @ weights))

    # 延遲是中段的直線往回延伸到起始位置的時刻。
    begun = centre + (start - level) / slope
    line = 1 / count + (begun - centre) * weights
    rest_variance = float(values[before].var(ddof=1)) / np.count_nonzero(before)
    delay_random = quantile * math.sqrt(variance * float(line @ line) + rest_variance) / abs(slope)
    bias = float(limits[before].max() + np.abs(line) @ e) / abs(slope)
    delay = begun - command
    return Move(
        command,
        start,
        stop,
        Estimate(slope, speed_random + float(np.abs(weights) @ e), speed_random, unit),
        Estimate(delay, delay_random + bias + late, delay_random, "s"),
        tuple(_speed_notes(offset, y, variance)),
    )


def _middle(
    time: np.ndarray,
    values: np.ndarray,
    window: tuple[float, float],
    start: float,
    distance: float,
    where: str,
) -> np.ndarray:
    """等速的部分：直線由距離的 20% 到 80% 之間的各筆。"""
    inside = np.flatnonzero((time >= window[0]) & (time <= window[1]))
    done = (values[inside] - start) / distance
    half = int(np.argmax(done >= 0.5))
    low = np.flatnonzero(done[:half] <= _MIDDLE)
    high = np.flatnonzero(done[half:] >= 1 - _MIDDLE)
    first = int(low[-1]) + 1 if len(low) else 0
    last = half + int(high[0]) if len(high) else len(inside)
    chosen = inside[first:last]
    # 依數值選取時，剛好在邊緣的雜訊會使斜率偏小，因此改以直線到達邊緣的時刻選取。
    for _ in range(3):
        if len(chosen) < 2:
            break
        slope, level = np.polyfit(time[chosen] - time[chosen[0]], values[chosen], 1)
        if slope * distance <= 0:
            break
        limits = [
            time[chosen[0]] + (start + share * distance - level) / slope
            for share in (_MIDDLE, 1 - _MIDDLE)
        ]
        again = inside[(time[inside] >= limits[0]) & (time[inside] <= limits[1])]
        if np.array_equal(again, chosen):
            break
        chosen = again
    if len(chosen) < _LEAST_MOVING:
        raise PositioningError(
            f"{where}之後，等速移動的部分只有 {len(chosen)} 筆，至少需要 {_LEAST_MOVING} 筆",
            fix="使用較大的移動，或提高取樣率（影片的影格率）",
        )
    return chosen


def _speed_notes(offset: np.ndarray, y: np.ndarray, variance: float) -> list[str]:
    """中段仍在加速或減速時，斜率不是速度的上限。"""
    count = len(y)
    design = np.stack([np.ones(count), offset, offset**2], axis=1)
    found, *_ = np.linalg.lstsq(design, y, rcond=None)
    rest = float(np.sum((y - design @ found) ** 2)) / (count - 3)
    change = 2 * abs(found[2]) * float(np.ptp(offset)) / abs(found[1])
    total = variance * (count - 2)
    gained = max(0.0, total - rest * (count - 3))
    noisy = gained <= float(student.ppf(0.995, count - 3)) ** 2 * rest
    if change <= _BENT or noisy:
        return []
    note = (
        f"中段的速度改變約 {100 * change:.0f}%，沒有維持固定的速度，"
        "得到的是平均速度，可能低於上限；使用較大的移動再確認"
    )
    return [note]


def _drift(time: np.ndarray, values: np.ndarray) -> float:
    """停止期間由頭到尾的改變。"""
    x = time - time.mean()
    return float(x @ values / (x @ x) * np.ptp(time))


def _absolute(estimate: Estimate) -> Estimate:
    return Estimate(abs(estimate.value), estimate.error, estimate.random, estimate.unit)


def _average(parts: Sequence[Estimate]) -> tuple[Estimate, bool]:
    """各次的平均，以及各次的差異是否大於不確定度。

    量測的誤差範圍在每一次可能偏向同一邊，因此不隨次數變小。
    """
    values = np.array([p.value for p in parts])
    random = np.array([p.random for p in parts])
    bias = max(p.error - p.random for p in parts)
    count = len(parts)
    mean = float(values.mean())
    margin = float(np.sqrt(random @ random)) / count
    differs = False
    if count > 1:
        # 差異很小時不視為不同，否則沒有雜訊的資料會因捨入誤差而被當成不同。
        size = np.maximum(random / 2 + bias, 1e-6 * max(abs(mean), float(np.abs(values).max())))
        excess = float(np.sum(((values - mean) / size) ** 2))
        differs = excess > float(chi2.ppf(0.99, count - 1))
        if differs:
            quantile = float(student.ppf((1 + _LEVEL) / 2, count - 1))
            margin = max(margin, quantile * float(values.std(ddof=1)) / math.sqrt(count))
    return Estimate(mean, margin + bias, margin, parts[0].unit), differs


# --- 死區 ---


def resting_positions(position: Variable, command: Variable) -> Rests:
    """每次命令改變之後停止的位置，用於 ``measure_dead_band``。

    ``command`` 是命令的時間序列，使用相同的時間起點。取每次命令期間最後 20% 的平均，
    第一個位置是命令第一次改變之前的位置。

    讀值的誤差取停止期間的起伏與各次停止之間的偏差較大的一個。後者由沒有移動的命令估計，
    分不出哪些命令沒有移動時，在 ``notes`` 說明。
    """
    time, values, _ = _position(position, None)
    at, late = command_times(command)
    given_time, given = _series(command, "命令", (np.float64,))
    changed = [0, *(np.searchsorted(given_time, at)).tolist()]
    edges = [float(time[0]), *at, float(time[-1])]
    means, variances, counts = [], [], []
    for begin, end in itertools.pairwise(edges):
        rest = (time >= end - _SETTLED * (end - begin)) & (time <= end - late)
        if np.count_nonzero(rest) < _LEAST_REST:
            raise PositioningError(
                f"{begin:.6g} 到 {end:.6g} 秒之間，停止時的資料不到 {_LEAST_REST} 筆",
                fix="讓每個命令停留更久，並確認位置與命令的時間重疊",
            )
        means.append(float(values[rest].mean()))
        variances.append(float(values[rest].var(ddof=1)))
        counts.append(np.count_nonzero(rest) - 1)
    # 相鄰影格的誤差不一定互相獨立，因此不因筆數多而縮小。
    noise = 2 * math.sqrt(float(np.average(variances, weights=counts)))
    between, notes = _between_rests(given[changed], np.array(means)), []
    if between is None:
        if not _always_moves(given[changed], np.array(means)):
            notes.append(
                "分不出哪些命令沒有造成移動，讀值的誤差只包含停止期間的起伏，可能太小；"
                "在同一個位置重複讀取數次，自行填入誤差"
            )
    elif between > noise:
        notes.append(
            f"沒有移動時，各次停止的位置相差比停止期間的起伏（{noise:.2g}）大，"
            f"因此讀值的誤差使用 {between:.2g}"
        )
        noise = between
    return Rests(
        Variable(command.name, given[changed], command.unit),
        Variable(position.name, means, position.unit),
        noise,
        tuple(notes),
    )


def _between_rests(u: np.ndarray, y: np.ndarray) -> float | None:
    """由沒有造成移動的命令，估計各次停止的讀值誤差（95%）；分不出來時是 None。

    沒有移動時的改變只有讀值的誤差，和移動之間有明顯的空隙。依改變的大小排列，
    逐一假設最小的幾次沒有移動，選擇空隙最明顯的一種。
    """
    change = np.diff(y)
    size = np.abs(change)
    along = change * np.sign(np.diff(u))
    order = np.argsort(size, kind="stable")
    best, noise = 0.0, None
    for count in range(_LEAST_STILL, len(order)):
        still = np.zeros(len(order), dtype=bool)
        still[order[:count]] = True
        # 兩次移動之間的讀值都在同一個位置，自由度的總和剛好是沒有移動的次數。
        place = np.r_[0, np.cumsum(~still)]
        mean = np.bincount(place, y) / np.bincount(place)
        spread = math.sqrt(float(np.sum((y - mean[place]) ** 2)) / count)
        found = float(student.ppf((1 + _LEVEL) / 2, count)) * spread
        following = float(size[order[count]])
        if following <= _RESOLVED * found:
            continue
        rms = math.sqrt(float(np.mean(along[still] ** 2)))
        if rms > 0 and abs(float(along[still].mean())) > _ONE_WAY * rms:
            continue
        clear = following / found if found > 0 else math.inf
        if clear > best:
            best, noise = clear, found
    return noise


def _always_moves(u: np.ndarray, y: np.ndarray) -> bool:
    """每次命令都造成大小相近、方向一致的移動，因此讀值的誤差不影響有沒有移動的判斷。"""
    ratio = np.diff(y) / np.diff(u)
    middle = float(np.median(ratio))
    return middle != 0 and bool((ratio / middle > 0.5).all())


def measure_dead_band(commands: Variable, positions: Variable, noise: float) -> DeadBand:
    """由逐步改變的命令與每次停止的位置估計死區。

    兩者依時間順序排列，長度相同。命令要以小的間隔先往一個方向、再往另一個方向改變，
    各自至少造成 2 次移動；間隔愈小，死區愈準確。``noise`` 是同一個位置重複讀取時的誤差
    （95%，單位和位置相同），不包含每次都相同的偏移。
    """
    u, y = _readings(commands, "命令"), _readings(positions, "位置")
    if len(u) != len(y):
        raise PositioningError(
            f"命令有 {len(u)} 個，位置有 {len(y)} 個", fix="每個命令對應一個停止的位置"
        )
    slack = _amount(noise, "讀值的誤差")
    threshold = max(_RESOLVED * slack, 1e-9 * float(np.abs(y).max(initial=0.0)))
    moved = np.zeros(len(u), dtype=bool)
    settled = float(y[0]) if len(y) else 0.0  # 上次移動之後的位置
    smallest = math.inf
    for k in range(1, len(u)):
        if abs(y[k] - settled) > threshold:
            moved[k] = True
            smallest = min(smallest, abs(float(y[k]) - settled))
            settled = float(y[k])
    line = _line(u, y, moved, slack / 2)
    level, slope, lag = (float(v) for v in line.value)
    spread, freedom = line.spread, line.freedom
    quantile = float(student.ppf(1 - (1 - _LEVEL) / (2 * len(u)), freedom))
    # 每次命令之前，停止的位置所對應的命令，以及和新命令的差距。
    held = (y[:-1] - level) / slope
    gap = np.abs(u[1:] - held)
    design = np.stack([np.ones(len(held)), held], axis=1)
    fitted = np.einsum("ij,jk,ik->i", design, spread[:2, :2], design)
    margin = quantile * np.sqrt(fitted + line.variance) / abs(slope)

    still, went = ~moved[1:], moved[1:]
    notes = []
    above = float(gap[went].min())
    above_error = float(margin[went][gap[went].argmin()])
    if still.any():
        below = float(gap[still].max())
        below_error = float(margin[still][gap[still].argmax()])
    else:
        below = below_error = 0.0
        notes.append("每次命令都造成移動，只知道死區小於最小的差距；使用更小的間隔")
    random = max(below_error, above_error)
    middle, half = (below + above) / 2, abs(above - below) / 2

    ordinary = float(student.ppf((1 + _LEVEL) / 2, freedom))
    slope_error = ordinary * math.sqrt(spread[1, 1])
    shortfall = lag / slope
    gradient = np.array([0.0, -shortfall, 1.0]) / slope
    shortfall_error = ordinary * math.sqrt(max(0.0, float(gradient @ spread @ gradient)))
    short = shortfall > max(shortfall_error, 0.1 * middle)
    # 小於門檻的移動會被當成沒有移動。會到達目標時，移動都大於死區，只有移動接近門檻時才可能；
    # 停在死區的邊緣時，移動可以是任何大小。
    faint = smallest < 2 * threshold
    missed = threshold / abs(slope) if faint or short else 0.0
    if below - above > below_error + above_error + missed:
        notes.append(
            f"差距 {above:.4g} 時有移動，{below:.4g} 時卻沒有，死區不是固定的值；"
            "可能和方向、位置或摩擦有關，不確定度已包含兩者"
        )
    if faint:
        notes.append(
            "最小的移動和讀值的誤差相近，可能漏掉更小的移動，已計入不確定度；提高位置的準確度"
        )
    if short:
        notes.append(
            f"停止的位置和命令相差約 {shortfall:.4g}（命令的單位），沒有準確到達目標；"
            "「位置伺服」模組假設會到達目標，兩者會有這個差異"
        )
    unit = commands.unit
    ratio = None
    if positions.unit is not None and unit is not None:
        ratio = combined_unit((positions.unit, 1), (unit, -1))
    gaps = np.r_[math.nan, gap]
    moved.flags.writeable = gaps.flags.writeable = False
    return DeadBand(
        Estimate(middle, half + random + missed, random, unit),
        below,
        above,
        Estimate(slope, slope_error, slope_error, ratio),
        Estimate(shortfall, shortfall_error + missed, shortfall_error, unit),
        moved,
        gaps,
        tuple(notes),
    )


@dataclass(frozen=True, eq=False)
class _Line:
    """移動後的位置 = 截距 + 斜率 × 命令 - 落後 × 方向。

    ``variance`` 是每個讀值的變異數，``spread`` 是三個係數的共變異數，``freedom`` 是自由度。
    """

    value: np.ndarray
    spread: np.ndarray
    variance: float
    freedom: float


def _line(u: np.ndarray, y: np.ndarray, moved: np.ndarray, reading: float) -> _Line:
    index = np.flatnonzero(moved)
    way = np.sign(y[index] - y[index - 1])
    ups, downs = np.count_nonzero(way > 0), np.count_nonzero(way < 0)
    if min(ups, downs) < 2 or len(index) < 5:
        raise PositioningError(
            f"往一個方向移動 {ups} 次，往另一個方向 {downs} 次，不足以估計死區",
            fix="讓命令先逐步增加再逐步減少，兩個方向各至少移動 2 次，合計至少 5 次",
        )
    centre, size = float(u[index].mean()), float(np.ptp(u[index]))
    if size == 0:
        raise PositioningError("造成移動的命令都相同", fix="使用逐步改變的命令")
    # 方向和命令的正負號可能相反，因此落後的項以移動的方向表示，再由斜率決定意義。
    design = np.stack([np.ones(len(index)), (u[index] - centre) / size, -way], axis=1)
    if np.linalg.cond(design) > 1e6:
        raise PositioningError(
            "分不出斜率與方向的影響", fix="讓兩個方向的命令範圍重疊，並各自移動數次"
        )
    found, *_ = np.linalg.lstsq(design, y[index], rcond=None)
    freedom = float(len(index) - 3)
    variance = float(np.sum((y[index] - design @ found) ** 2)) / freedom
    # 起伏和讀值的誤差相符時，使用已知的誤差；明顯較大時由起伏估計，包含沒有成直線的部分。
    if variance * freedom <= reading**2 * float(chi2.ppf(0.99, freedom)):
        variance, freedom = reading**2, math.inf
    sign = math.copysign(1.0, found[1])
    back = np.array([[1.0, -centre / size, 0.0], [0.0, 1 / size, 0.0], [0.0, 0.0, sign]])
    value = back @ found
    if abs(found[1]) <= 1e-9 * float(np.abs(y).max()):
        raise PositioningError("位置沒有隨命令改變", fix="確認命令與位置的順序互相對應")
    spread = back @ np.linalg.inv(design.T @ design) @ back.T * variance
    return _Line(value, spread, variance, freedom)


# --- 檢查資料 ---


def _series(
    variable: Variable, what: str, kinds: tuple[type, ...]
) -> tuple[np.ndarray, np.ndarray]:
    if variable.time is None or variable.values.ndim != 1:
        raise PositioningError(
            f"{what}「{variable.name}」不是每筆一個數值的時間序列", fix="使用有時間的純量變數"
        )
    if variable.values.dtype not in kinds:
        raise PositioningError(f"{what}「{variable.name}」的型別不能使用", fix="選擇實數的變數")
    if not len(variable.time):
        raise PositioningError(f"{what}「{variable.name}」沒有資料", fix="選擇有資料的變數")
    return variable.time, variable.values


def _position(
    position: Variable, uncertainty: Variable | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """不是缺值的時刻、位置與誤差範圍。"""
    time, values = _series(position, "位置", (np.float64,))
    if position.temperature is not None:
        raise PositioningError(f"「{position.name}」是溫度，不是位置", fix="選擇位置或角度")
    if np.isinf(values).any():
        raise PositioningError(f"「{position.name}」有無限大的數值", fix="先移除這些資料")
    known = ~np.isnan(values)
    limits = np.zeros(len(values))
    if uncertainty is not None:
        other, _ = _series(uncertainty, "誤差範圍", (np.float64,))
        if not np.array_equal(other, time):
            raise PositioningError(
                f"「{uncertainty.name}」和「{position.name}」的時刻不同",
                fix="使用同一次量測得到的誤差範圍",
            )
        limits = uncertainty.matched(position).values
        if not (limits[known] >= 0).all() or np.isinf(limits[known]).any():
            raise PositioningError(
                f"「{uncertainty.name}」有負值或缺值，不是誤差的範圍", fix="選擇量測的誤差範圍"
            )
    if not known.any():
        raise PositioningError(f"「{position.name}」都是缺值", fix="選擇有資料的變數")
    return time[known], values[known], limits[known]


def _times(commands: Sequence[float], time: np.ndarray) -> list[float]:
    try:
        at = np.array(commands, dtype=float)
    except (TypeError, ValueError):
        at = np.array([math.nan])
    if at.ndim != 1 or not len(at) or not np.isfinite(at).all() or (np.diff(at) <= 0).any():
        raise PositioningError(
            "命令的時刻不合規定", fix="以秒為單位，由早到晚列出每次命令的時刻，不可重複"
        )
    if at[0] <= time[0] or at[-1] >= time[-1]:
        raise PositioningError(
            f"命令的時刻須在位置的時間 {time[0]:.6g} 到 {time[-1]:.6g} 秒之間",
            fix="確認兩者使用相同的時間起點，並包含命令之前與停止之後的資料",
        )
    return at.tolist()  # type: ignore[no-any-return]


def _readings(variable: Variable, what: str) -> np.ndarray:
    values = variable.values
    if values.ndim != 1 or values.dtype != np.float64 or not np.isfinite(values).all():
        raise PositioningError(
            f"{what}「{variable.name}」不是一列沒有缺值的實數", fix="每個命令填入一個數值"
        )
    if variable.temperature is not None:
        raise PositioningError(f"「{variable.name}」是溫度", fix="選擇命令與位置")
    return values


def _amount(value: float, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number < 0:
        raise PositioningError(f"{what} {value!r} 不合規定", fix="填入 0 以上的數字")
    return number
