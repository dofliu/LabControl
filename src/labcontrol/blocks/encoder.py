"""編碼器模組：角度換成計數，以及把計數換算成角度與角速度。

參數都是一般的物理量，不包含特定產品的數值。計數都是整數，以浮點數表示；48 位元以內可以準確
表示。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from labcontrol.blocks.discrete import TIMING, Sampled
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime

_CATEGORY = "感測與致動"
_MAX_SPAN = 10_000  # 每次取樣都要移動全部的資料
_COUNT = PortSpec("count", "計數", unit="1")

# 兩個模組的這些參數必須填得相同，因此共用規格。
_DISC = (
    ParamSpec(
        "pulses",
        "每轉脈波數",
        1000,
        ParamKind.INTEGER,
        minimum=1,
        maximum=10_000_000,
        description="一個相位每轉的週期數（常寫成 PPR 或線數）；絕對式編碼器填每轉的格數",
    ),
    ParamSpec(
        "decoding",
        "解碼倍數",
        "4",
        ParamKind.CHOICE,
        choices={"4": "4 倍", "2": "2 倍", "1": "1 倍"},
        description="每個週期計數幾次；絕對式編碼器選 1 倍",
    ),
    ParamSpec(
        "reversed",
        "反向",
        False,
        ParamKind.BOOLEAN,
        description="角度增加時計數減少，例如 A、B 兩相對調",
    ),
    ParamSpec(
        "range",
        "計數的範圍",
        "signed",
        ParamKind.CHOICE,
        choices={
            "signed": "有正負號的整數",
            "unsigned": "沒有負數的整數",
            "turn": "每轉由 0 重新開始",
            "none": "沒有限制",
        },
    ),
    ParamSpec(
        "bits",
        "位元數",
        16,
        ParamKind.INTEGER,
        minimum=8,
        maximum=48,
        description="有正負號或沒有負數的整數使用；超出範圍時由另一端繼續",
    ),
)


def _per_turn(params: Mapping[str, Any]) -> int:
    """每轉的計數。"""
    return int(params["pulses"]) * int(params["decoding"])


def _modulus(params: Mapping[str, Any]) -> float:
    """計數每隔多少會重複；沒有限制時是 0。"""
    kind = params["range"]
    if kind == "none":
        return 0.0
    return float(_per_turn(params) if kind == "turn" else 2 ** params["bits"])


class Encoder(Sampled):
    """離散狀態是「是否已經取樣」與第一次取樣的格數，只在計數由 0 開始時使用。"""

    spec = BlockSpec(
        "labcontrol.sensors.encoder",
        "編碼器",
        _CATEGORY,
        "把角度換成編碼器的計數，包含解碼倍數、方向與計數器的溢位",
        (PortSpec("angle", "角度", unit="rad"),),
        (_COUNT,),
        (
            *_DISC,
            ParamSpec(
                "reference",
                "計數的起點",
                "start",
                ParamKind.CHOICE,
                choices={"start": "第一次取樣時是 0", "zero": "在零點角度是 0"},
                description="增量式編碼器通電後由 0 開始；絕對式，或已經回到原點的，由零點角度起算",
            ),
            ParamSpec(
                "zero",
                "零點角度",
                0.0,
                unit="rad",
                description="第 0 格中央的角度",
            ),
            *TIMING,
        ),
        SampleTime.discrete("0.1"),
    )

    def prepare(self) -> None:
        p = self.params
        self._scale = _per_turn(p) / math.tau
        self._modulus = _modulus(p)
        self._low = -self._modulus / 2 if p["range"] == "signed" else 0.0
        self._from_start = p["reference"] == "start"

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(discrete=np.zeros(2 if self._from_start else 0))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.ones(size, dtype=bool)

    def _cell(self, angle: float) -> float:
        """角度在第幾格；每一格的中央是整數，靜止在刻度的角度時才不會在兩格之間跳動。"""
        return float(np.floor((angle - self.params["zero"]) * self._scale + 0.5))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        count = self._cell(u[0])
        if self._from_start:
            count -= xd[1] if xd[0] else count
        if self.params["reversed"]:
            count = -count
        if self._modulus:
            count = np.mod(count - self._low, self._modulus) + self._low
        return (np.float64(count + 0.0),)  # 加 0 使 −0 成為 0

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._from_start or xd[0]:
            return xd
        return np.array([1.0, self._cell(u[0])])


class EncoderReading(Sampled):
    """離散狀態依序是「是否已經取樣」，以及前幾次取樣時展開後的計數，由舊到新。

    展開後的計數和收到的計數相差溢位範圍的整數倍，因此不必另外記錄前一次收到的計數。
    """

    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.encoder_reading",
        "編碼器換算",
        _CATEGORY,
        "把編碼器的計數換算成連續的角度與角速度，計數溢位時仍然正確",
        (_COUNT,),
        (PortSpec("angle", "角度", unit="rad"), PortSpec("w", "角速度", unit="rad/s")),
        (
            *_DISC,
            ParamSpec(
                "zero",
                "零點角度",
                0.0,
                unit="rad",
                tunable=True,
                description="計數是 0 時的角度",
            ),
            ParamSpec(
                "span",
                "計算轉速的間隔",
                1,
                ParamKind.INTEGER,
                minimum=1,
                maximum=_MAX_SPAN,
                description="和幾次取樣之前的角度相比；加大時解析度較細，但較慢反應",
            ),
            *TIMING,
        ),
        SampleTime.discrete("0.1"),
    )

    def prepare(self) -> None:
        p = self.params
        self._step = (-1 if p["reversed"] else 1) * math.tau / _per_turn(p)
        self._modulus = _modulus(p)
        self._time = p["span"] * p["period"]

    @property
    def factors(self) -> tuple[float, float, float]:
        """每個計數的角度（含方向）、計數重複的範圍（沒有限制時是 0），以及計算轉速的時間。"""
        return self._step, self._modulus, self._time

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(discrete=np.zeros(1 + self.params["span"]))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 1  # 是否已經取樣

    def _unwrap(self, count: float, xd: np.ndarray) -> float:
        """最接近前一次的展開值：兩次取樣之間假設轉動不到溢位範圍的一半。"""
        if not (xd[0] and self._modulus):
            return count
        return count + self._modulus * np.floor((xd[-1] - count) / self._modulus + 0.5)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        total = self._unwrap(u[0], xd)
        change = total - xd[1] if xd[0] else 0.0
        return (
            np.float64(self.params["zero"] + self._step * total),
            np.float64(self._step * change / self._time),
        )

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        total = self._unwrap(u[0], xd)
        if not xd[0]:  # 開始之前視為靜止
            return np.concatenate(([1.0], np.full(len(xd) - 1, total)))
        return np.concatenate(([1.0], xd[2:], [total]))


BLOCKS: tuple[type[Block], ...] = (Encoder, EncoderReading)
