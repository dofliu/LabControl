"""座標轉換：平面座標的旋轉，以及三相和 d-q 軸的互換。

都是逐元素運算，純量可配合任何維度。三相使用振幅不變的係數：平衡的三相，d-q 向量的長度
等於相的峰值，因此功率是 1.5 × (vd id + vq iq)。
"""

from __future__ import annotations

import math

import numpy as np

from labcontrol.core.block import Block, Signals, Units
from labcontrol.core.signalunits import agree
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec

_CATEGORY = "數學"
_HALF_ROOT3 = math.sqrt(3) / 2
_ANGLE = PortSpec("angle", "角度", shape=None, unit="rad")
_MULTIPLE = ParamSpec(
    "multiple",
    "角度的倍數",
    1.0,
    tunable=True,
    description="輸入的角度先乘以這個數；接馬達的機械角度時填極對數",
)


def _port(name: str, label: str) -> PortSpec:
    return PortSpec(name, label, shape=None)


class _Transform(Block):
    """最後一個輸入是角度，其餘的輸入與所有的輸出單位相同。"""

    outputs_are_readings = True

    def prepare(self) -> None:
        self._multiple = self.params["multiple"]

    def infer_units(self, u: Units, p: Units) -> Units:
        same = agree(*(unit for name, unit in u.items() if name != _ANGLE.name))
        return {port.name: same for port in self.output_ports}

    def _turn(self, angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = self._multiple * angle
        return np.cos(scaled), np.sin(scaled)


class Rotation(_Transform):
    """同一個平面向量在兩組座標軸上的分量互換。"""

    spec = BlockSpec(
        "labcontrol.math.rotation",
        "座標旋轉",
        _CATEGORY,
        "平面向量的分量在固定座標與旋轉座標之間互換",
        (_port("x1", "x 分量"), _port("y1", "y 分量"), _ANGLE),
        (_port("x2", "旋轉後的 x 分量"), _port("y2", "旋轉後的 y 分量")),
        (
            ParamSpec(
                "direction",
                "方向",
                "to_fixed",
                ParamKind.CHOICE,
                choices={"to_fixed": "旋轉座標到固定座標", "to_rotating": "固定座標到旋轉座標"},
                tunable=True,
                description="角度是旋轉座標的 x 軸相對於固定座標的 x 軸，逆時針為正",
            ),
            _MULTIPLE,
        ),
    )

    def prepare(self) -> None:
        super().prepare()
        self._sign = 1.0 if self.params["direction"] == "to_fixed" else -1.0

    def port_mark(self, port: str) -> str:
        return "θ" if port == _ANGLE.name else port[0]

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        x, y, angle = u
        cos, sin = self._turn(angle)
        sin = self._sign * sin
        return x * cos - y * sin, x * sin + y * cos


class AbcToDq(_Transform):
    """三相換成 d-q 軸與零序（Clarke 與 Park 轉換）。角度是 0 時，d 軸對齊 a 相。"""

    spec = BlockSpec(
        "labcontrol.math.abc_to_dq",
        "三相轉 d-q",
        _CATEGORY,
        "把三相的電壓或電流換成跟著轉子旋轉的 d-q 軸分量",
        (_port("a", "a 相"), _port("b", "b 相"), _port("c", "c 相"), _ANGLE),
        (_port("d", "d 軸"), _port("q", "q 軸"), _port("zero", "零序")),
        (_MULTIPLE,),
    )

    def port_mark(self, port: str) -> str:
        return {_ANGLE.name: "θ", "zero": "0"}.get(port, port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        a, b, c, angle = u
        cos, sin = self._turn(angle)
        alpha, beta = (2.0 * a - b - c) / 3.0, (b - c) / math.sqrt(3)
        return alpha * cos + beta * sin, beta * cos - alpha * sin, (a + b + c) / 3.0


class DqToAbc(_Transform):
    """d-q 軸與零序換成三相，是 ``AbcToDq`` 的反向。"""

    spec = BlockSpec(
        "labcontrol.math.dq_to_abc",
        "d-q 轉三相",
        _CATEGORY,
        "把 d-q 軸的分量換成三相的電壓或電流",
        (
            _port("d", "d 軸"),
            _port("q", "q 軸"),
            PortSpec("zero", "零序", shape=None, required=False, default=0.0),
            _ANGLE,
        ),
        (_port("a", "a 相"), _port("b", "b 相"), _port("c", "c 相")),
        (_MULTIPLE,),
    )

    def port_mark(self, port: str) -> str:
        return {_ANGLE.name: "θ", "zero": "0"}.get(port, port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        d, q, zero, angle = u
        cos, sin = self._turn(angle)
        alpha, beta = d * cos - q * sin, d * sin + q * cos
        middle, side = zero - 0.5 * alpha, _HALF_ROOT3 * beta
        return alpha + zero, middle + side, middle - side


BLOCKS: tuple[type[Block], ...] = (Rotation, AbcToDq, DqToAbc)
