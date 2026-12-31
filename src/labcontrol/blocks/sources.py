"""訊號源模組：常數、步階、斜坡、正弦、方波、脈衝、時鐘、雜訊。

不連續點一律取跳變後的值：在跳變的時刻，輸出已經是新的值。跳變時刻以有理數計算，與引擎
的主要時間步用同一種捨入方式，因此兩者相等時不會因捨入誤差而差一步。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from labcontrol.blocks.discrete import TIMING, Sampled
from labcontrol.blocks.noise import (
    NoiseSequence,
    noise_params,
    noise_size,
    noise_unit,
    sample_number,
)
from labcontrol.core.block import Block, BlockState, InitContext, Signals, Units
from labcontrol.core.signalunits import (
    SECOND,
    Known,
    agree,
    difference,
    levels,
    multiply,
    named,
    total,
)
from labcontrol.core.spec import (
    BlockSpec,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)
from labcontrol.core.units import Temperature

_CATEGORY = "訊號源"
_Y = PortSpec("y", "輸出")
# 更快的訊號不是這套軟體的用途；設定上限也能避免時刻與週期相除時溢位。
_MIN_PERIOD = 1e-9


def _spec(name: str, label: str, description: str, *params: ParamSpec, **kw: Any) -> BlockSpec:
    settings = {"outputs": (_Y,), "sample_time": SampleTime.continuous(), **kw}
    return BlockSpec(
        f"labcontrol.sources.{name}", label, _CATEGORY, description, params=params, **settings
    )


def _param(name: str, label: str, default: Any, unit: str | None = None, **kw: Any) -> ParamSpec:
    return ParamSpec(name, label, default, unit=unit, tunable=True, **kw)


class Constant(Block):
    """固定的純量、向量或矩陣。"""

    spec = _spec(
        "constant",
        "常數",
        "輸出固定的純量、向量或矩陣",
        _param(
            "value",
            "數值",
            1.0,
            kind=ParamKind.ARRAY,
            ndim=(0, 1, 2),
            temperature=Temperature.ABSOLUTE,
        ),
        outputs=(PortSpec("y", "輸出", shape=None),),
        sample_time=SampleTime.constant(),
    )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        # 維度寫在埠上，執行中改變維度的調整才會被拒絕。
        return (PortSpec("y", "輸出", shape=self.params["value"].shape),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": p["value"]}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self.params["value"][()],)


class Step(Block):
    """在指定時刻由初始值跳到最終值。"""

    spec = _spec(
        "step",
        "步階",
        "在步階時刻由初始值跳到最終值",
        _param("step_time", "步階時刻", 1.0, "s"),
        _param("initial_value", "初始值", 0.0, temperature=Temperature.ABSOLUTE),
        _param("final_value", "最終值", 1.0, temperature=Temperature.ABSOLUTE),
    )

    def prepare(self) -> None:
        self._at = float(exact_seconds(self.params["step_time"]))
        self._before = np.float64(self.params["initial_value"])
        self._after = np.float64(self.params["final_value"])

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": levels(self.spec, p, "initial_value", "final_value")}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._after if t >= self._at else self._before,)

    def next_jump(self, t: float) -> float:
        return self._at if t < self._at else math.inf


class Ramp(Block):
    """由指定時刻開始，以固定斜率變化。"""

    spec = _spec(
        "ramp",
        "斜坡",
        "開始時刻之前維持初始值，之後以固定斜率變化",
        _param("start_time", "開始時刻", 0.0, "s"),
        _param("slope", "斜率（每秒）", 1.0),
        _param("initial_value", "初始值", 0.0, temperature=Temperature.ABSOLUTE),
    )

    def prepare(self) -> None:
        self._start = float(exact_seconds(self.params["start_time"]))

    def infer_units(self, u: Units, p: Units) -> Units:
        change = named(multiply((p["slope"], 1), (SECOND, 1)), "斜率乘上時間")
        return {"y": agree(p["initial_value"], change)}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        elapsed = max(0.0, t - self._start)
        return (np.float64(self.params["initial_value"] + self.params["slope"] * elapsed),)

    def next_jump(self, t: float) -> float:
        return self._start if t < self._start else math.inf  # 斜率在此改變


def _around_bias(p: Units) -> Known:
    """在偏移的上下變化；偏移是溫度時，振幅是溫差。"""
    return total((1, p["bias"]), (1, difference(p["amplitude"])))


class Sine(Block):
    """正弦波。"""

    spec = _spec(
        "sine",
        "正弦",
        "輸出 = 偏移 + 振幅 × sin(2π × 頻率 × 時間 + 相位)",
        _param("amplitude", "振幅", 1.0, temperature=Temperature.DIFFERENCE),
        _param("frequency", "頻率", 1.0, "Hz", minimum=0.0, maximum=1 / _MIN_PERIOD),
        _param("phase", "相位", 0.0, "rad"),
        _param("bias", "偏移", 0.0, temperature=Temperature.ABSOLUTE),
    )

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": _around_bias(p)}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        # 先去掉整數圈再乘 2π，長時間執行時相位較準確。
        angle = math.tau * math.fmod(p["frequency"] * t, 1.0) + p["phase"]
        return (np.float64(p["bias"] + p["amplitude"] * math.sin(angle)),)


class _Edges:
    """週期訊號的跳變時刻。第 n 個週期由 ``rise(n)`` 開始，在 ``fall(n)`` 轉為低位。"""

    def __init__(self, start: float, period: float, duty: float) -> None:
        begin, length = exact_seconds(start), exact_seconds(period)
        width = exact_seconds(duty) * length
        self._scale = math.lcm(begin.denominator, length.denominator, width.denominator)
        self._begin, self._length, self._width = (
            int(x * self._scale) for x in (begin, length, width)
        )
        self._start, self._period = float(begin), float(length)

    # 整數相除只捨入一次，與引擎計算主要時間步的方式相同。
    def rise(self, n: int) -> float:
        return (self._begin + n * self._length) / self._scale

    def fall(self, n: int) -> float:
        return (self._begin + self._width + n * self._length) / self._scale

    def segment(self, t: float) -> int:
        """``t`` 所在的區段：第 n 個週期的高位是 2n，低位是 2n + 1。"""
        n = math.floor((t - self._start) / self._period)  # 估計值，可能因捨入差一個週期
        while self.rise(n) > t:
            n -= 1
        while self.rise(n + 1) <= t:
            n += 1
        return 2 * n + (t >= self.fall(n))

    def end(self, segment: int) -> float:
        """區段結束的時刻，也就是下一次跳變。"""
        n, low = divmod(segment, 2)
        return self.rise(n + 1) if low else self.fall(n)


class _Periodic(Block):
    """方波與脈衝的共同部分。輸出只由時間決定，沒有狀態。"""

    _edges: _Edges

    def _segment(self, t: float) -> int:
        return self._edges.segment(t)

    def next_jump(self, t: float) -> float:
        return self._edges.end(self._segment(t))


class Square(_Periodic):
    """高低各占半個週期的方波。"""

    spec = _spec(
        "square",
        "方波",
        "在「偏移 + 振幅」與「偏移 - 振幅」之間切換，各占半個週期",
        _param("amplitude", "振幅", 1.0, temperature=Temperature.DIFFERENCE),
        _param("period", "週期", 1.0, "s", minimum=_MIN_PERIOD),
        _param("start_time", "起始時刻", 0.0, "s", description="高位半週期開始的時刻"),
        _param("bias", "偏移", 0.0, temperature=Temperature.ABSOLUTE),
    )

    def prepare(self) -> None:
        p = self.params
        self._edges = _Edges(p["start_time"], p["period"], 0.5)
        self._levels = (
            np.float64(p["bias"] + p["amplitude"]),
            np.float64(p["bias"] - p["amplitude"]),
        )

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": _around_bias(p)}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._levels[self._segment(t) % 2],)


class Pulse(_Periodic):
    """可設定占空比與次數的脈衝。"""

    spec = _spec(
        "pulse",
        "脈衝",
        "由起始時刻開始，每個週期先輸出高位再回到低位，可限制次數",
        _param("low", "低位", 0.0, temperature=Temperature.ABSOLUTE),
        _param("high", "高位", 1.0, temperature=Temperature.ABSOLUTE),
        _param("period", "週期", 1.0, "s", minimum=_MIN_PERIOD),
        _param("duty", "占空比", 0.5, "1", minimum=0.0, maximum=1.0),
        _param("start_time", "起始時刻", 0.0, "s"),
        _param("count", "次數", 0, kind=ParamKind.INTEGER, minimum=0, description="0 表示不限次數"),
    )

    def prepare(self) -> None:
        p = self.params
        self._edges = _Edges(p["start_time"], p["period"], p["duty"])
        self._levels = (np.float64(p["high"]), np.float64(p["low"]))
        # 最後一個脈衝結束後的區段；不限次數時為 None。
        self._last = 2 * p["count"] - 1 if p["count"] else None

    def _segment(self, t: float) -> int:
        segment = max(-1, self._edges.segment(t))  # -1 是第一個脈衝之前的低位
        return segment if self._last is None else min(segment, self._last)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": levels(self.spec, p, "low", "high")}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._levels[self._segment(t) % 2],)

    def next_jump(self, t: float) -> float:
        return math.inf if self._segment(t) == self._last else super().next_jump(t)


class Clock(Block):
    """目前的模擬時間。"""

    spec = _spec(
        "clock", "時鐘", "輸出目前的模擬時間（秒）", outputs=(PortSpec("y", "時間", unit="s"),)
    )

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.float64(t),)


class Noise(Sampled):
    """每次取樣產生一個互相獨立的亂數，並保持到下一次取樣。

    數值只由名稱、種子與取樣的次數決定，因此沒有狀態。
    """

    spec = _spec(
        "noise",
        "雜訊",
        "每次取樣輸出一個互相獨立的亂數，種子相同時可以重現",
        _param("mean", "平均", 0.0, temperature=Temperature.ABSOLUTE),
        *noise_params(1.0),
        ParamSpec(
            "distribution",
            "分布",
            "normal",
            ParamKind.CHOICE,
            choices={"normal": "常態分布", "uniform": "均勻分布"},
        ),
        *TIMING,
        sample_time=SampleTime.discrete("0.1"),
    )

    def prepare(self) -> None:
        self._std = noise_size(self.params)

    def initialize(self, context: InitContext) -> BlockState:
        p = self.params
        self._sequence = NoiseSequence(self.name, p["seed"], p["distribution"] == "uniform")
        return BlockState()

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": total((1, p["mean"]), (1, noise_unit(self.params, p)))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        k = sample_number(t, p["period"], p["offset"])
        return (np.float64(p["mean"] + self._std * self._sequence[k]),)


BLOCKS: tuple[type[Block], ...] = (Constant, Step, Ramp, Sine, Square, Pulse, Clock, Noise)
