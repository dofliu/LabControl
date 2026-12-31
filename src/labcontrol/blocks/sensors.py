"""感測模組：感測器的共同特性（倍率誤差、偏移、雜訊、延遲、解析度與範圍）。

參數都是一般的物理量，不包含特定產品的數值。
"""

from __future__ import annotations

import math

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
from labcontrol.core.signals import SignalKind
from labcontrol.core.signalunits import agree, levels, total
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)
from labcontrol.core.units import Temperature

_CATEGORY = "感測與致動"
_MAX_DELAY = 10_000  # 每次取樣都要移動全部的資料
# 上下限剛好在刻度上時，不受捨入誤差影響。
_TOLERANCE = 1e-9
_OUTSIDE = PortSpec("outside", "超出範圍", SignalKind.BOOLEAN)


class SensorCharacteristics(Sampled):
    """把真實的數值變成感測器的讀值。

    離散狀態依序是已經取樣的次數（最多到延遲的次數），以及由舊到新的真實數值。
    """

    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.characteristics",
        "感測器特性",
        _CATEGORY,
        "把真實的數值變成讀值，包含倍率誤差、偏移、雜訊、延遲、解析度與範圍",
        (PortSpec("u", "真實值"),),
        (PortSpec("y", "讀值"),),
        (
            ParamSpec("gain_error", "倍率誤差", 0.0, unit="1", tunable=True),
            ParamSpec("bias", "偏移", 0.0, tunable=True, temperature=Temperature.DIFFERENCE),
            *noise_params(0.0),
            ParamSpec(
                "delay",
                "延遲",
                0.0,
                unit="s",
                minimum=0.0,
                description="必須是取樣週期的整數倍",
            ),
            ParamSpec(
                "resolution",
                "解析度",
                0.0,
                minimum=0.0,
                tunable=True,
                description="讀值每一格的大小，四捨五入到最近的一格；0 表示沒有限制",
                temperature=Temperature.DIFFERENCE,
            ),
            ParamSpec(
                "origin",
                "基準值",
                0.0,
                tunable=True,
                description="倍率誤差與解析度由此值起算；以 °C 標示的溫度感測器填 0 degC",
                temperature=Temperature.ABSOLUTE,
            ),
            ParamSpec(
                "limit",
                "範圍",
                "none",
                ParamKind.CHOICE,
                choices={
                    "none": "沒有限制",
                    "both": "上下限都有",
                    "upper": "只有上限",
                    "lower": "只有下限",
                },
            ),
            ParamSpec(
                "lower",
                "下限",
                0.0,
                tunable=True,
                description="範圍包含下限時使用",
                temperature=Temperature.ABSOLUTE,
            ),
            ParamSpec(
                "upper",
                "上限",
                1.0,
                tunable=True,
                description="範圍包含上限時使用",
                temperature=Temperature.ABSOLUTE,
            ),
            *TIMING,
        ),
        SampleTime.discrete("0.1"),
    )

    def prepare(self) -> None:
        p = self.params
        self._std = noise_size(p)
        self._length = self._delay_samples()
        low = p["lower"] if p["limit"] in ("both", "lower") else -math.inf
        high = p["upper"] if p["limit"] in ("both", "upper") else math.inf
        if low >= high:
            raise ParameterError(
                f"參數「下限」{low:g} 沒有小於「上限」{high:g}",
                fix="讓下限小於上限",
                block=self.name,
            )
        self._low, self._high = low, high
        step, origin = p["resolution"], p["origin"]
        if step:
            with np.errstate(over="ignore"):
                ends = np.array([low - origin, high - origin]) / step
            # 範圍內的第一格與最後一格
            self._first = np.ceil(ends[0] - _TOLERANCE)
            self._last = np.floor(ends[1] + _TOLERANCE)
            if self._first > self._last:
                raise ParameterError(
                    f"上下限之間沒有任何一格：由「基準值」{origin:g} 起，每 {step:g} 一格",
                    fix="減小解析度的數值，或加大範圍",
                    block=self.name,
                )

    def _delay_samples(self) -> int:
        delay, period = (exact_seconds(self.params[name]) for name in ("delay", "period"))
        count = delay / period
        if count.denominator != 1:
            near = [f"{float(n * period):g} s" for n in (math.floor(count), math.ceil(count))]
            raise ParameterError(
                f"參數「延遲」{float(delay):g} s 不是「取樣週期」{float(period):g} s 的整數倍",
                fix=f"延遲改成 {near[0]} 或 {near[1]}，或縮短取樣週期",
                block=self.name,
            )
        if count > _MAX_DELAY:
            raise ParameterError(
                f"參數「延遲」是取樣週期的 {int(count):,} 倍，最多 {_MAX_DELAY:,} 倍",
                fix="縮短延遲，或加長取樣週期",
                block=self.name,
            )
        return int(count)

    def port_mark(self, port: str) -> str:
        return "超出" if port == "outside" else ""  # 完整的名稱在圖上放不下

    def define_outputs(self) -> tuple[PortSpec, ...]:
        limited = self.params["limit"] != "none"
        return (*self.spec.outputs, _OUTSIDE) if limited else self.spec.outputs

    def infer_units(self, u: Units, p: Units) -> Units:
        q = self.params
        used = [x for x in ("lower", "upper") if q["limit"] in (x, "both")]
        if q["gain_error"] or q["resolution"]:
            used.append("origin")
        level = agree(u["u"], levels(self.spec, p, *used))
        # 偏移、雜訊與解析度是差值；真實值是溫度時，它們是溫差。
        change = agree(p["bias"], noise_unit(q, p), p["resolution"])
        return {"y": total((1, level), (1, change))}

    def initialize(self, context: InitContext) -> BlockState:
        self._sequence = NoiseSequence(self.name, self.params["seed"])
        return BlockState(discrete=np.zeros(1 + self._length if self._length else 0))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 1  # 已經取樣的次數

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        true = u[0]
        if self._length and xd[0]:
            # 次數不足時使用第一筆：開始之前視為一直是第一筆的值。
            true = xd[1 + self._length - int(xd[0])]
        y = true + p["gain_error"] * (true - p["origin"]) + p["bias"]
        if self._std:
            y += self._std * self._sequence[sample_number(t, p["period"], p["offset"])]
        outside = y < self._low or y > self._high
        if step := p["resolution"]:
            place = np.floor((y - p["origin"]) / step + 0.5)
            y = p["origin"] + step * np.minimum(np.maximum(place, self._first), self._last)
        y = np.float64(np.minimum(np.maximum(y, self._low), self._high))
        return (y, np.bool_(outside)) if len(self.output_ports) == 2 else (y,)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._length:
            return xd
        return np.concatenate(([min(xd[0] + 1, self._length)], xd[2:], [u[0]]))


BLOCKS: tuple[type[Block], ...] = (SensorCharacteristics,)
