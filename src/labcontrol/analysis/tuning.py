"""PID 整定：由受控體或步階響應求增益，使交越頻率（或頻寬）與相位裕度符合指定的值。

控制器的形式和 PID 模組相同，因此增益可以直接填入。每種控制器都先化成只有一個未知的時間
（PI 是積分時間，PD 與 PID 是微分時間），由所需的相位求出時間，再由倍率求出比例增益。
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.frequency import Bandwidth, Margins, _curve, bandwidth, margins
from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.quantities import Value
from labcontrol.analysis.systems import (
    LinearSystem,
    LinearSystemError,
    Stability,
    _check_order,
    _frozen,
    _numbers,
    _period,
    _written,
    state_space,
    transfer_function,
)
from labcontrol.analysis.timeresponse import (
    StepMetrics,
    TimeResponse,
    TimeResponseError,
    _command,
    _number,
    _series,
    measure_step,
    step_metrics,
    step_response,
)
from labcontrol.analysis.workspace import Variable

_MARGIN = 60.0  # 沒有指定時的相位裕度（度）
_RATIO = 4.0  # 積分時間是微分時間的幾倍；4 使控制器的兩個零點重合（不計濾波）
_FILTER = 10.0  # 微分時間是濾波時間的幾倍
_PADE = 6  # 延遲的近似階數；相位落後 180 度以內時，誤差小於 10⁻⁶ 弧度
_SHORTEST = 1e-8  # 延遲和受控體最快的變化相比，低於這個比例時忽略
_STEPS = 10_000  # 有延遲時，指標以大約幾步計算
_LEAST_PER_DELAY = 20
_MOST_STEPS = 60_000
_SENSITIVE = 2.0  # 靈敏度的最大值超過這個值時提醒
_POOR = 0.05  # 一階加延遲的殘差超過變化量的這個比例時提醒


class ControllerKind(enum.Enum):
    P = "P"
    PI = "PI"
    PD = "PD"
    PID = "PID"


# 自動選擇交越頻率時，控制器在該處的相位（度）。
_CONTRIBUTION = {
    ControllerKind.P: 0.0,
    ControllerKind.PI: -15.0,
    ControllerKind.PD: 30.0,
    ControllerKind.PID: 20.0,
}


@dataclass(frozen=True)
class StepModel:
    """一階加延遲：``gain × exp(-delay s) / (time_constant s + 1)``，時間的單位是秒。

    ``gain`` 是輸出的變化量除以輸入的變化量，使用兩個變數原本的單位。
    ``residual`` 是資料和模型相差的均方根，除以輸出的變化量；0.05 是 5%。

    其餘是紀錄的情形：輸入在 ``begin`` 秒由 ``before`` 改變 ``change``，輸出由 ``initial`` 開始，
    分析到 ``end`` 秒為止。
    """

    gain: float
    time_constant: float
    delay: float
    residual: float = 0.0
    notes: tuple[str, ...] = ()
    initial: float = 0.0
    begin: float = 0.0
    end: float = math.inf
    before: float = 0.0
    change: float = 1.0

    def response(self, time: np.ndarray) -> np.ndarray:
        """紀錄中各個時刻的輸出，用來和資料比對。"""
        since = np.maximum(np.asarray(time, float) - self.begin - self.delay, 0)
        return self.initial - self.gain * self.change * np.expm1(-since / self.time_constant)

    @property
    def system(self) -> LinearSystem:
        """不含延遲的部分。"""
        return transfer_function([self.gain], [self.time_constant, 1])


@dataclass(frozen=True, eq=False)
class Tuning:
    """整定的結果。

    ``crossover`` 是交越頻率（rad/s），``phase_margin`` 是該處的相位裕度（度）；``margins`` 列出
    整個迴路的裕度。``step`` 是命令改變 1 時的指標，``bandwidth`` 是閉迴路的頻寬，
    不能計算時是 None。
    ``first_output`` 是命令改變 1 時，控制器輸出一開始改變多少，用來檢查致動器是否會飽和。

    ``output`` 與 ``effort`` 是命令在時刻 0 改變 1 時，受控體的輸出與控制器的輸出；連續執行且有延遲時
    也以準確的延遲計算，只有延遲相對極短時使用近似。離散時只有取樣時刻的值。

    ``controller``、``open_loop`` 與 ``closed_loop`` 是線性系統；指定取樣週期時都是離散的。
    """

    kind: ControllerKind
    kp: float
    ki: float
    kd: float
    filter_time: float
    sample_time: float | None
    crossover: float
    phase_margin: float
    margins: Margins
    step: StepMetrics | None
    bandwidth: Bandwidth | None
    first_output: float
    output: TimeResponse
    effort: TimeResponse
    controller: LinearSystem
    open_loop: LinearSystem
    closed_loop: LinearSystem
    notes: tuple[str, ...]

    @property
    def parameters(self) -> dict[str, Any]:
        """可以直接填入「PID」模組的參數。"""
        found: dict[str, Any] = {"kp": self.kp, "ki": self.ki, "kd": self.kd}
        if self.kd:
            found["filter_time"] = self.filter_time
        if self.sample_time is not None:
            found |= {"timing": "discrete", "period": self.sample_time}
        return found

    @property
    def integral_time(self) -> float:
        """積分時間 Ti = kp / ki（秒），沒有積分時是無限大。"""
        return self.kp / self.ki if self.ki else math.inf

    @property
    def derivative_time(self) -> float:
        """微分時間 Td = kd / kp（秒）。"""
        return self.kd / self.kp if self.kd else 0.0


# --- 由步階響應求模型 ---


def fit_step_model(
    output: Variable, command: Variable, *, at: float | None = None, stop: float | None = None
) -> StepModel:
    """由受控體（開迴路）的步階響應估計一階加延遲的模型。

    ``command`` 是受控體的輸入，改變多次時以 ``at`` 指定其中一次；分析到下一次改變或 ``stop`` 為止。
    步階之前輸出須已經穩定。
    """
    time, values = _series(output)
    missing = np.isnan(values)
    time, values = time[~missing], values[~missing]
    notes: list[str] = []
    begin, before, end, _ = _command(output, command, at, [])
    moment, level = _series(command)
    room = 1e-9 * max(1.0, abs(begin))
    changed = np.flatnonzero(np.diff(level)) + 1
    i = int(changed[np.abs(moment[changed] - begin).argmin()])
    change = float(level[i] - level[i - 1])
    if stop is not None:
        last = _number("結束的時間", stop)
        if last > end:
            raise TimeResponseError(
                f"結束的時間 {last:.6g} 秒晚於輸入下一次改變的 {end:.6g} 秒", fix="提早結束的時間"
            )
        end = last
    length = min(end, float(time[-1]) if len(time) else -math.inf) - begin
    # 之前的步階可能還沒有完全穩定，因此只使用一小段。
    used = (time < end - room) & (time >= max(before, begin - 0.1 * length) - room)
    t, y = time[used] - begin, values[used]
    after = np.count_nonzero(t > room)
    if after < 10:
        raise TimeResponseError(
            f"「{output.name}」在輸入改變之後只有 {after} 筆資料，不足以估計模型",
            fix="縮短取樣間隔、延長紀錄，或檢查步階的時刻（at）與結束的時間（stop）",
        )

    def solved(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """固定時間常數與延遲時，起始值與變化量是線性的最小平方。"""
        shape = -np.expm1(-np.maximum(t - p[1] * length, 0) / (math.exp(p[0]) * length))
        columns = np.column_stack([np.ones(len(t)), shape])
        found = np.linalg.lstsq(columns, y, rcond=None)[0]
        return found, columns @ found - y

    size = float(np.ptp(y))
    if not size:
        raise TimeResponseError(f"「{output.name}」沒有改變", fix="檢查輸入是否有作用，或加大步階")
    starts = [
        np.array([math.log(tau), delay])
        for tau in np.geomspace(1e-3, 3, 15)
        for delay in (0, 0.003, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6)
    ]
    starts.sort(key=lambda p: float(np.square(solved(p)[1]).sum()))
    bounds = ([math.log(1e-6), 0.0], [math.log(1e3), 0.95])
    best = min(
        (
            scipy.optimize.least_squares(
                lambda p: solved(p)[1] / size, p, bounds=bounds, xtol=1e-14, ftol=1e-14, gtol=1e-14
            )
            for p in (np.clip(s, [bounds[0][0], 1e-9], bounds[1]) for s in starts[:4])
        ),
        key=lambda r: r.cost,
    )
    (initial, rise), rest = solved(best.x)
    tau, delay = math.exp(best.x[0]) * length, float(best.x[1]) * length
    spread = float(np.sqrt(np.mean(np.square(rest))))
    if length < delay + tau:
        raise TimeResponseError(
            "輸出一直往同一個方向改變，資料結束時離穩定值還很遠，不能估計穩態的倍率",
            fix="延長紀錄；有積分作用的受控體改以轉移函數表示",
        )
    if abs(rise) <= 6 * spread / math.sqrt(after) or abs(rise) <= spread:
        raise TimeResponseError(
            f"輸出的變化 {rise:.3g} 和雜訊 {spread:.3g} 相近，不能分辨輸入的作用",
            fix="加大步階，或先濾波",
        )
    residual = spread / abs(rise)
    interval = float(np.median(np.diff(t)))
    if length < delay + 3 * tau:
        notes.append("資料結束時還沒有接近穩定值，倍率與時間常數是推估的；延長紀錄較可靠")
    if residual > _POOR:
        notes.append(
            f"資料和模型相差 {100 * residual:.2g}%（均方根），一階加延遲可能不適合，"
            "例如輸出有振盪或先往反方向改變；也可能是雜訊"
        )
    if delay < 1e-6 * interval:
        delay = 0.0
    if delay < interval:
        notes.append(
            f"延遲比取樣間隔 {interval:.3g} 秒短，不能準確估計；整定時須指定交越頻率，"
            "自動選擇的頻率可能太高"
        )
    if tau < interval:
        notes.append(f"時間常數比取樣間隔 {interval:.3g} 秒短，不能準確估計")
    return StepModel(
        float(rise) / change,
        tau,
        delay,
        residual,
        tuple(notes),
        float(initial),
        begin,
        begin + length,
        float(level[i - 1]),
        change,
    )


# --- 整定 ---


def tune_pid(
    plant: LinearSystem | StepModel,
    kind: ControllerKind = ControllerKind.PID,
    *,
    crossover: float | None = None,
    bandwidth: float | None = None,
    phase_margin: float | None = None,
    delay: Value = 0.0,
    sample_time: Value | None = None,
    filter_time: Value | None = None,
    time_ratio: float = _RATIO,
) -> Tuning:
    """求 PID 的增益，使負回授的迴路在交越頻率有指定的相位裕度（度，預設 60）。

    ``crossover`` 是開迴路倍率為 1 的頻率，``bandwidth`` 是閉迴路的頻寬，單位都是 rad/s，
    只能填一個。都不填時依受控體的相位自動選擇。P 控制器只有一個增益，只能指定其中一項。

    ``delay`` 是受控體的延遲（秒），``StepModel`` 已經包含。``sample_time`` 是控制器離散執行的週期，
    連續的受控體以零階保持換算；離散的受控體使用它本身的週期。``filter_time`` 是微分的濾波時間，
    預設是微分時間的十分之一。``time_ratio`` 是 PID 的積分時間除以微分時間。
    """
    if not isinstance(kind, ControllerKind):
        raise LinearSystemError(
            f"沒有控制器 {kind!r}",
            fix="使用 " + "、".join(f"ControllerKind.{k.name}" for k in ControllerKind),
        )
    lag = _seconds("延遲", delay)
    warned: tuple[str, ...] = ()
    if isinstance(plant, StepModel):
        warned = plant.notes
        if lag:
            raise LinearSystemError("步階響應的模型已經包含延遲", fix="不填 delay")
        plant, lag = plant.system, plant.delay
    if _curve(plant).gain == 0:
        raise LinearSystemError("受控體的輸出和輸入無關，無法控制", fix="檢查係數")
    if crossover is not None and bandwidth is not None:
        raise LinearSystemError("同時指定了交越頻率與頻寬", fix="只填其中一個")
    if kind is ControllerKind.P and phase_margin is not None and (crossover or bandwidth):
        raise LinearSystemError(
            "P 控制器只有一個增益，不能同時指定頻率與相位裕度",
            fix="只填其中一項，或改用 PI、PD 或 PID",
        )
    wanted = _MARGIN if phase_margin is None else _positive("相位裕度", phase_margin)
    if wanted >= 180:
        raise LinearSystemError(
            f"相位裕度 {wanted:g} 度不合規定", fix="填入 0 到 180 度之間的數字，一般是 45 到 70"
        )
    design = _Design(
        kind,
        *_sampled(plant, lag, sample_time),
        wanted,
        None if filter_time is None else _seconds("濾波時間", filter_time),
        _positive("積分時間與微分時間的比", time_ratio),
    )
    if crossover is not None:
        found = design.at(design.frequency("交越頻率", crossover))
    elif bandwidth is not None:
        found = design.with_bandwidth(design.frequency("頻寬", bandwidth))
    else:
        found = design.automatic()
    result = _summary(design, found, plant)
    return replace(result, notes=(*warned, *result.notes))


@dataclass(frozen=True)
class _Gains:
    kp: float
    ki: float
    kd: float
    filter_time: float
    crossover: float


class _Design:
    """``plant`` 不包含 ``delay``；離散時延遲已經併入 ``plant``，``delay`` 是 0。"""

    def __init__(
        self,
        kind: ControllerKind,
        plant: LinearSystem,
        delay: float,
        wanted: float,
        filter_time: float | None,
        ratio: float,
    ) -> None:
        self.kind, self.wanted = kind, wanted
        self.filter_time, self.ratio = filter_time, ratio
        self.curve = _curve(plant)
        # 比受控體的變化短很多的延遲沒有作用，近似的極點卻大到使其他極點失去有效位數
        self.delay = delay if delay * self.curve._scales.max() > _SHORTEST else 0.0
        self.period = plant.sample_time
        self.plant = plant
        if filter_time == 0 and self.period is None and kind.value.endswith("D"):
            raise LinearSystemError(
                "濾波時間是 0，連續執行時無法計算微分",
                fix="填入大於 0 的時間，或指定取樣週期，改為離散執行",
            )

    def frequency(self, name: str, value: Any) -> float:
        w = _positive(name, value)
        if w >= self.curve.top:
            raise LinearSystemError(
                f"{name} {w:.6g} rad/s 不低於取樣頻率的一半 {self.curve.top:.6g} rad/s",
                fix="降低頻率，或縮短取樣週期",
            )
        return w

    # --- 頻率響應 ---

    def value(self, w: np.ndarray) -> np.ndarray:
        """受控體在各頻率的值，延遲以準確的公式計算。"""
        s = 1j * w
        with np.errstate(all="ignore"):
            return self.curve.value(s) * np.exp(-s * self.delay)

    def needed(self, w: np.ndarray, sign: int) -> np.ndarray:
        """控制器須提供的相位（度），在 -180 到 180 之間。"""
        with np.errstate(invalid="ignore"):
            angle = np.degrees(np.angle(sign * self.value(w)))
        return (self.wanted - angle) % 360 - 180

    def filtered(self, x: np.ndarray) -> np.ndarray:
        """微分時間是 ``x`` 時的濾波時間。"""
        if self.filter_time is not None:
            return np.full(np.shape(x), self.filter_time)
        return x / _FILTER

    def shape(self, x: np.ndarray, w: float) -> np.ndarray:
        """比例增益是 1 時，控制器在頻率 ``w`` 的值。"""
        s = 1j * w
        lag = self.filtered(x)
        if self.period is None:
            integral, derivative = 1 / s, s / (lag * s + 1)
        else:
            h, step = self.period, np.expm1(s * self.period)
            integral, derivative = h / step, step / ((lag + h) * step + h)
        if self.kind is ControllerKind.PI:
            return 1 + integral / x
        if self.kind is ControllerKind.PD:
            return 1 + x * derivative
        return 1 + integral / (self.ratio * x) + x * derivative

    def solve(self, w: float, sign: int) -> _Gains | tuple[float, float]:
        """在頻率 ``w`` 符合條件的增益；相位不可能符合時，傳回可以得到的相位裕度範圍。"""
        size = abs(complex(self.value(np.array([w]))[0]))
        if not 0 < size < math.inf:
            raise LinearSystemError(
                f"受控體在 {w:.6g} rad/s 的倍率是 0 或無限大，不能當成交越頻率",
                fix="改用其他的頻率",
            )
        if self.kind is ControllerKind.P:
            return _Gains(sign / size, 0.0, 0.0, 0.0, w)
        needed = float(self.needed(np.array([w]), sign)[0])

        def angle(log_x: np.ndarray) -> np.ndarray:
            return np.degrees(np.angle(self.shape(np.exp(log_x), w)))

        # 時間由短到長時相位先上升；PD 與 PID 受濾波影響，最後會下降，因此只使用上升的部分。
        x = np.linspace(math.log(1e-6 / w), math.log(1e6 / w), 1201)
        phases = angle(x)
        top = int(phases.argmax())
        if 0 < top < len(x) - 1:
            peak = scipy.optimize.minimize_scalar(
                lambda v: -float(angle(np.array([v]))[0]),
                bounds=(x[top - 1], x[top + 1]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            x = np.append(x[:top], peak.x)
            phases = np.append(phases[:top], -peak.fun)
        above = np.flatnonzero(phases >= needed)
        if not len(above) or not above[0]:
            base = self.wanted - needed
            return base + float(phases[0]), base + float(phases[-1])
        i = int(above[0])
        found = scipy.optimize.brentq(
            lambda v: float(angle(np.array([v]))[0]) - needed, x[i - 1], x[i], xtol=1e-14
        )
        time = math.exp(found)
        kp = sign / size / abs(complex(self.shape(np.array(time), w)))
        if self.kind is ControllerKind.PI:
            return _Gains(kp, kp / time, 0.0, 0.0, w)
        ki = kp / (self.ratio * time) if self.kind is ControllerKind.PID else 0.0
        return _Gains(kp, ki, kp * time, float(self.filtered(np.array(time))), w)

    # --- 控制器與迴路 ---

    def controller(self, g: _Gains) -> LinearSystem:
        """和 PID 模組相同的控制器。積分與微分各用一個狀態，不展開多項式。"""
        h = self.period
        a, c, d = [], [], g.kp
        if g.ki:
            a.append(0.0 if h is None else 1.0)
            c.append(g.ki * (h or 1.0))
        if g.kd:
            lag = g.filter_time + (h or 0.0)
            a.append(-1 / lag if h is None else g.filter_time / lag)
            c.append(-g.kd / lag**2 * (h or 1.0))
            d += g.kd / lag
        if not a:
            return transfer_function([d], [1], h)
        return state_space(np.diag(a), np.ones(len(a)), c, d, h)

    def loop(self, g: _Gains) -> LinearSystem:
        controller = self.controller(g)
        parts = [controller, self.plant]
        if not self.delay:
            return series(*parts)
        parts.append(_pade(self.delay))
        # 延遲很短時，由矩陣反求零點會失去有效位數，因此保留各部分已知的零點與極點。
        zeros, poles = zip(*(p._exact_at_origin for p in parts), strict=True)
        lead = _curve(controller).gain * self.curve.gain
        roots = _frozen(np.concatenate(zeros)), _frozen(np.concatenate(poles))
        return replace(series(*parts), _roots=roots, _lead=lead)

    def closed(self, loop: LinearSystem) -> LinearSystem:
        whole = feedback(loop)
        if loop._roots is None:
            return whole
        lead = loop._lead / (1 + float(loop.d[0, 0]))
        return replace(whole, _roots=(loop._roots[0], whole.poles), _lead=lead)

    # --- 選擇頻率 ---

    def at(self, w: float) -> _Gains:
        if self.delay * w >= math.pi:
            raise LinearSystemError(
                f"交越頻率 {w:.6g} rad/s 太高：延遲在這個頻率已經落後超過 180 度",
                fix=f"使用低於 {math.pi / self.delay:.4g} rad/s 的頻率，一般須再低數倍",
            )
        ranges, unstable = {}, []
        for sign in (1, -1):
            found = self.solve(w, sign)
            if isinstance(found, tuple):
                ranges[sign] = found
                continue
            closed = self.closed(self.loop(found))
            if closed.stable:
                return found
            unstable.append(closed)
        if unstable:
            raise LinearSystemError(
                f"交越頻率 {w:.6g} rad/s 的增益使閉迴路不穩定（{_unstable(unstable[0])}），"
                "這個頻率的相位裕度沒有意義",
                fix="改變交越頻率或控制器的種類，並以根軌跡與頻域分析查看受控體",
            )
        raise self.unreachable(w, ranges[self.sign])

    @property
    def sign(self) -> int:
        """增益應有的正負號，只用於說明。不穩定的受控體須以高頻的倍率判斷。"""
        curve = self.curve
        if (curve.poles_s.real > 0).any():
            return 1 if curve.gain > 0 else -1
        low = np.array([curve.segments[0][0]])
        integrals = int((curve.poles_s == 0).sum() - (curve.zeros_s == 0).sum())
        return 1 if (curve.value(1j * low)[0] * 1j**integrals).real > 0 else -1

    def unreachable(self, w: float, limits: tuple[float, float]) -> LinearSystemError:
        low, high = min(
            ((limits[0] + k, limits[1] + k) for k in (-360, 0, 360)),
            key=lambda r: max(r[0] - self.wanted, self.wanted - r[1]),
        )
        name = self.kind.value
        if self.wanted > high:
            limit = f"最多只有 {round(high, 2) + 0.0:.4g} 度"
            fix = "降低交越頻率或相位裕度"
            if (self.curve.poles_s.real > 0).any():
                fix = "提高交越頻率，使控制器比不穩定的極點快，或降低相位裕度"
            fix += "，或改用 PID" if self.kind is ControllerKind.PI else ""
            fix += "；縮短濾波時間也可以增加相位" if self.kind.value.endswith("D") else ""
        else:
            limit = f"至少有 {round(low, 2) + 0.0:.4g} 度"
            fix = "提高交越頻率或相位裕度"
            fix += "，或改用 PI 或 PID" if self.kind is ControllerKind.PD else ""
        return LinearSystemError(
            f"{name} 控制器在 {w:.6g} rad/s 不能得到 {self.wanted:g} 度的相位裕度，{limit}", fix=fix
        )

    def automatic(self) -> _Gains:
        """控制器只需要提供固定相位的最低頻率，也就是由受控體的相位決定的速度。

        延遲比時間常數長時，這個頻率太高，因此再逐次降低，直到靈敏度的最大值不超過提醒的界線。
        P 控制器降低頻率會改變相位裕度，因此不降低。
        """
        w = np.concatenate(self.curve.segments)
        if self.delay:
            extra = np.geomspace(1e-4, 1, 400) * math.pi / self.delay
            w = np.unique(np.concatenate([w, extra]))
            w = w[w <= math.pi / self.delay]
        goal = _CONTRIBUTION[self.kind]
        only_gain = self.kind is ControllerKind.P
        # 相位裕度本身就決定了靈敏度的下限，指定很小的裕度時須放寬。
        limit = max(_SENSITIVE, 0.75 / math.sin(math.radians(self.wanted) / 2))
        failed: LinearSystemError | None = None
        for sign in (1, -1):

            def excess(v: np.ndarray, sign: int = sign) -> np.ndarray:
                return self.needed(v, sign) - goal

            values = excess(w)
            # 相差 360 度的跳躍不是通過
            rising = (values[:-1] < 0) & (values[1:] >= 0) & (np.diff(values) < 180)
            for i in np.flatnonzero(rising)[:1]:
                at = scipy.optimize.brentq(
                    lambda v: float(excess(np.array([v]))[0]), w[i], w[i + 1], rtol=1e-13
                )
                for w_try in at * 0.9 ** np.arange(1 if only_gain else 40):
                    found = self.solve(float(w_try), sign)
                    if isinstance(found, tuple):
                        break
                    loop = self.loop(found)
                    closed = self.closed(loop)
                    if closed.stable and (only_gain or margins(loop).sensitivity_peak <= limit):
                        return found
                failed = failed or LinearSystemError(
                    f"自動選擇的交越頻率 {at:.4g} rad/s 使閉迴路不穩定"
                    if only_gain
                    else f"由 {at:.4g} rad/s 逐次降低交越頻率，"
                    f"仍不能使閉迴路穩定且靈敏度的最大值在 {limit:.3g} 以下",
                    fix="指定交越頻率或閉迴路的頻寬，或改變控制器的種類與相位裕度",
                )
        lowest = float(self.needed(w[:1], self.sign)[0])
        if failed is None and lowest > goal - 1e-3:
            failed = LinearSystemError(
                f"不能自動選擇交越頻率：相位裕度是 {self.wanted:g} 度時，頻率很低就需要控制器提供 "
                f"{lowest:.3g} 度的相位，已經超過自動選擇使用的 {goal:g} 度",
                fix="降低相位裕度、改用含微分的控制器，或指定交越頻率或閉迴路的頻寬",
            )
        raise failed or LinearSystemError(
            "不能由受控體決定交越頻率：它的相位沒有限制速度，例如一階系統可以任意加快；"
            "實際的限制是致動器、雜訊與延遲",
            fix="指定交越頻率或閉迴路的頻寬，或填入取樣週期；受控體有延遲時須包含在內",
        )

    def with_bandwidth(self, wanted: float) -> _Gains:
        """逐一嘗試交越頻率，找出閉迴路的頻寬剛好是指定值的一個。"""

        def excess(log_w: float, sign: int) -> tuple[float, _Gains | None]:
            found = self.solve(math.exp(log_w), sign)
            if isinstance(found, tuple):
                return math.nan, None
            closed = self.closed(self.loop(found))
            if not closed.stable:
                return math.nan, None
            try:
                at = bandwidth(closed).frequency
            except LinearSystemError:
                return math.nan, None
            return math.log(min(at, 1e6 * wanted) / wanted), found

        highest = min(5 * wanted, self.curve.top * (1 - 1e-9))
        if self.delay:
            highest = min(highest, math.pi / self.delay * (1 - 1e-9))
        grid = np.linspace(math.log(wanted / 30), math.log(highest), 60)
        seen: list[float] = []
        for sign in (1, -1):
            values = [excess(float(v), sign)[0] for v in grid]
            seen += [wanted * math.exp(v) for v in values if math.isfinite(v)]
            for i in range(len(grid) - 1):
                if not values[i] <= 0 <= values[i + 1]:
                    continue
                low, high = float(grid[i]), float(grid[i + 1])
                for _ in range(60):
                    middle = (low + high) / 2
                    value = excess(middle, sign)[0]
                    if math.isnan(value):
                        break
                    low, high = (middle, high) if value < 0 else (low, middle)
                # 頻寬可能跳過指定的值，例如共振使它突然變大
                error, found = excess(high, sign)
                if found is not None and abs(error) < 1e-6:
                    return found
        text = f"，嘗試過的頻寬是 {min(seen):.3g} 到 {max(seen):.3g} rad/s" if seen else ""
        reason = f"符合 {self.wanted:g} 度的相位裕度"
        if self.kind is ControllerKind.P:
            reason = "有交越頻率（開迴路的倍率須超過 1）"
        raise LinearSystemError(
            f"{self.kind.value} 控制器不能使頻寬是 {wanted:.6g} rad/s 且{reason}{text}",
            fix="改變頻寬、相位裕度或控制器的種類，或改為指定交越頻率",
        )


def _summary(design: _Design, g: _Gains, plant: LinearSystem) -> Tuning:
    controller, loop = design.controller(g), design.loop(g)
    closed = design.closed(loop)
    found = margins(loop)
    at = np.array([g.crossover])
    kernel = complex(design.value(at)[0]) * complex(
        controller.evaluate(
            1j * g.crossover if design.period is None else np.exp(1j * g.crossover * design.period)
        )[0, 0]
    )
    margin = (math.degrees(np.angle(kernel)) + 180) % 360
    margin = margin if margin <= 180 else margin - 360
    notes: list[str] = []
    if design.period is not None and plant.continuous and plant.order:
        notes += discretize(plant, design.period).notes
    notes += found.notes
    if abs(found.phase_margin) < abs(margin) - 1e-3:
        others = min(found.phases, key=lambda p: abs(p.margin))
        notes.append(
            f"在 {others.frequency:.4g} rad/s 的相位裕度只有 {others.margin:.3g} 度，"
            f"小於交越頻率 {g.crossover:.4g} rad/s 的 {margin:.3g} 度"
        )
    if found.sensitivity_peak > _SENSITIVE:
        notes.append(
            f"靈敏度的最大值是 {found.sensitivity_peak:.3g}，超過 {_SENSITIVE:g}："
            "受控體和模型稍有不同時，響應可能改變很多；可降低交越頻率或提高相位裕度"
        )
    curves = _delayed_response(design, controller, closed) if design.delay else None
    exact = curves is not None
    output, effort = curves or _response(design, controller, closed)
    step, width = None, None
    try:
        step = _delayed_metrics(output, closed) if exact else step_metrics(closed)
        width = bandwidth(closed)
    except LinearSystemError as error:
        notes.append(f"沒有計算響應指標：{error.reason}")
    first, through = float(controller.d[0, 0]), float(design.plant.d[0, 0])
    return Tuning(
        kind=design.kind,
        kp=g.kp,
        ki=g.ki,
        kd=g.kd,
        filter_time=g.filter_time,
        sample_time=design.period,
        crossover=g.crossover,
        phase_margin=margin,
        margins=found,
        step=step,
        bandwidth=width,
        first_output=first / (1 + first * through),
        output=output,
        effort=effort,
        controller=controller,
        open_loop=loop,
        closed_loop=closed,
        notes=tuple(dict.fromkeys(notes)),
    )


# --- 延遲與取樣 ---


def _response(
    design: _Design, controller: LinearSystem, closed: LinearSystem
) -> tuple[TimeResponse, TimeResponse]:
    """命令改變 1 時，受控體與控制器的輸出；延遲使用近似。"""
    output = step_response(closed)
    plant = series(design.plant, _pade(design.delay)) if design.delay else design.plant
    return output, step_response(feedback(controller, plant), output.time)


def _delayed_response(
    design: _Design, controller: LinearSystem, closed: LinearSystem
) -> tuple[TimeResponse, TimeResponse] | None:
    """連續執行且有延遲時，命令改變 1 時受控體與控制器的輸出；延遲相對很短時是 None。

    近似的延遲在延遲期間有不實的起伏，因此以準確的延遲逐步計算，每一步的輸入以直線變化。
    """
    stop = float(step_response(closed).time[-1])
    count = max(_LEAST_PER_DELAY, math.ceil(design.delay * _STEPS / stop))
    dt = design.delay / count
    steps = math.ceil(stop / dt)
    if steps > _MOST_STEPS:  # 延遲相對很短，不實的起伏也很短
        return None
    plant = design.plant
    (ap, bp, cp), (ac, bc, cc) = _ramped(plant, dt), _ramped(controller, dt)
    dp, dc = float(plant.d[0, 0]), float(controller.d[0, 0])
    xp, xc = np.zeros(plant.order), np.zeros(controller.order)
    command, output = np.zeros(steps + 1), np.zeros(steps + 1)
    command[0] = dc
    for k in range(steps):
        before = command[k - count] if k >= count else 0.0
        after = command[k + 1 - count] if k >= count else 0.0
        xp = ap @ xp + bp[0] * before + bp[1] * after
        arrived = command[k + 1 - count] if k + 1 >= count else 0.0
        output[k + 1] = cp @ xp + dp * arrived
        xc = ac @ xc + bc[0] * (1 - output[k]) + bc[1] * (1 - output[k + 1])
        command[k + 1] = cc @ xc + dc * (1 - output[k + 1])
    time = np.arange(steps + 1) * dt
    return TimeResponse(time, output, 0.0, ()), TimeResponse(time, command, 0.0, ())


def _delayed_metrics(output: TimeResponse, closed: LinearSystem) -> StepMetrics:
    final = float(closed.steady_gain[0, 0])
    record = Variable("輸出", output.values, time=output.time)
    found = measure_step(record, at=0.0, initial=0.0, final=final)
    return replace(found, steady_error=1 - final, notes=())


def _ramped(
    system: LinearSystem, dt: float
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], np.ndarray]:
    """輸入在一步之內以直線變化時的狀態轉移，兩個輸入矩陣分別乘上這一步開始與結束的輸入。"""
    n = system.order
    whole = np.zeros((n + 2, n + 2))
    whole[:n, :n], whole[:n, n] = system.a * dt, system.b[:, 0] * dt
    whole[n, n + 1] = 1
    moved = scipy.linalg.expm(whole)
    end = moved[:n, n + 1]
    return moved[:n, :n], (moved[:n, n] - end, end), system.c[0]


def _sampled(
    plant: LinearSystem, delay: float, sample_time: Value | None
) -> tuple[LinearSystem, float]:
    """換成離散的受控體，並把延遲併入；連續執行時不改變。"""
    period = _period(sample_time)
    if not plant.continuous:
        own = plant.sample_time
        assert own is not None
        if period is not None and not math.isclose(period, own, rel_tol=1e-9):
            raise LinearSystemError(
                f"取樣週期 {period:g} 秒和受控體的 {own:g} 秒不同", fix="不填取樣週期"
            )
        count = round(delay / own)
        if not math.isclose(count * own, delay, rel_tol=1e-9, abs_tol=1e-12 * own):
            raise LinearSystemError(
                f"延遲 {delay:g} 秒不是取樣週期 {own:g} 秒的整數倍",
                fix="離散的受控體只能延遲整數個週期；否則填入連續的受控體",
            )
        return _delayed(plant, plant.b, 0 * plant.b, count), 0.0
    if period is None:
        return plant, delay
    held = discretize(plant, period).system
    count = math.ceil(delay / period * (1 - 1e-12))
    rest = count * period - delay  # 每個週期最後有多久使用較新的輸入
    if not count or rest <= 1e-9 * period or not plant.order:
        return _delayed(held, held.b, 0 * held.b, count), 0.0
    newer = discretize(plant, rest).system.b
    return _delayed(held, held.b - newer, newer, count), 0.0


def _delayed(system: LinearSystem, old: np.ndarray, new: np.ndarray, count: int) -> LinearSystem:
    """輸入晚 ``count`` 個週期；``old`` 使用晚 count 個週期的輸入，``new`` 晚 count - 1 個。"""
    if not count:
        return system
    n = system.order
    _check_order(n + count)
    a, b = np.zeros((n + count, n + count)), np.zeros((n + count, 1))
    a[:n, :n] = system.a
    # 第 n + k 個狀態是 k + 1 個週期之前的輸入
    a[:n, [n + count - 1]] = old
    if count > 1:
        a[:n, [n + count - 2]] = new
        a[range(n + 1, n + count), range(n, n + count - 1)] = 1
    else:
        b[:n] = new
    b[n] = 1
    c = np.zeros((1, n + count))
    c[:, :n] = system.c
    c[0, -1] = system.d[0, 0]
    return LinearSystem(*(_frozen(m) for m in (a, b, c, np.zeros((1, 1)))), system.sample_time)


def _pade(delay: float) -> LinearSystem:
    """延遲的 Padé 近似：每個頻率的倍率都是 1，只有相位不準確。

    每一對共軛的極點各用兩個大小相近的狀態，不展開多項式，延遲很短時才不會受捨入誤差影響。
    """
    n = _PADE
    x = [
        math.factorial(2 * n - k) / (math.factorial(k) * math.factorial(n - k))
        for k in range(n, -1, -1)
    ]
    sections = []
    for pole in np.roots(x) / delay:
        if pole.imag > 0:  # 階數是偶數時沒有實根
            size = math.sqrt(-4 * pole.real)
            a = [[pole.real, pole.imag], [-pole.imag, pole.real]]
            c = [-size, size * pole.real / pole.imag]
            sections.append(state_space(a, [size, 0], c, 1))
    return series(*sections)


# --- 輸入 ---


def _unstable(closed: LinearSystem) -> str:
    bad = [m for m in closed.modes if m.stability is not Stability.STABLE and m.pole.imag >= 0]
    return "極點 " + "、".join(_written(m.pole, pair=True) for m in bad[:4])


def _positive(name: str, value: Any) -> float:
    number = _numbers(name, value)
    if number.ndim or number <= 0:
        raise LinearSystemError(f"{name}不是大於 0 的數字", fix="填入一個大於 0 的數字")
    return float(number)


def _seconds(name: str, value: Value) -> float:
    if isinstance(value, (int, float)) and value == 0 and not isinstance(value, bool):
        return 0.0
    try:
        period = _period(value)
    except LinearSystemError as error:
        raise LinearSystemError(f"{name}不合規定", fix="使用 0 以上的時間（秒）") from error
    assert period is not None
    return period
