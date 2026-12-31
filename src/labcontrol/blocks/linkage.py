"""滑塊曲柄：轉動和往復的直線運動互換。

和傳動相同，沒有自己的狀態，負載與慣性折算到輸入側的「慣量」；不同的是比例隨角度改變。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.blocks.transmission import Reflecting
from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec


class SliderCrank(Reflecting):
    """曲柄半徑 ``r``、連桿長 ``l``、偏置 ``e``，滑塊到軸心的距離 ``x = r cos θ + √(l² − (r sin θ − e)²)``。

    ``k = dx/dθ`` 隨角度改變，因此質量 ``m`` 的滑塊除了折算慣量 ``m k²``，還要加上曲柄等速時也存在的
    慣性力矩 ``m k k′ ω²``。它只由速度與角度決定，併入傳回的力矩，不需要知道加速度。
    """

    spec = BlockSpec(
        "labcontrol.mechanical.slider_crank",
        "滑塊曲柄",
        "機械",
        "曲柄與連桿帶動滑塊來回移動，或由滑塊的力推動曲柄；可以包含滑塊的質量與摩擦",
        (
            PortSpec("w1", "曲柄角速度", unit="rad/s"),
            PortSpec("angle1", "曲柄角度", unit="rad"),
            PortSpec("f2", "負載力", unit="N", required=False, default=0.0),
        ),
        (
            PortSpec("v2", "滑塊速度", unit="m/s"),
            PortSpec("x2", "滑塊位置", unit="m"),
            PortSpec("t1", "傳回的力矩", unit="N*m"),
        ),
        (
            ParamSpec(
                "crank",
                "曲柄半徑",
                0.03,
                unit="m",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
                description="軸心到曲柄銷的距離；沒有偏置時行程是它的 2 倍",
            ),
            ParamSpec(
                "rod",
                "連桿長度",
                0.1,
                unit="m",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
                description="兩個銷的距離；須大於曲柄半徑加上偏置，曲柄才能轉完整圈",
            ),
            ParamSpec(
                "offset",
                "偏置",
                0.0,
                unit="m",
                tunable=True,
                description="滑塊的路徑偏離軸心的距離，曲柄轉到 90° 的那一側為正",
            ),
            ParamSpec(
                "zero",
                "位置的零點",
                "axis",
                ParamKind.CHOICE,
                choices={"axis": "曲柄的軸心", "near": "離軸心最近的死點"},
                description="由最近的死點起算時，位置在 0 與行程之間",
            ),
            ParamSpec(
                "load",
                "滑塊的質量",
                0.0,
                unit="kg",
                minimum=0.0,
                tunable=True,
                description="和滑塊一起移動的物體；大於 0 時多一個輸出，接到曲柄慣量的折算慣量",
            ),
            ParamSpec(
                "friction",
                "滑塊的摩擦力",
                0.0,
                unit="N",
                minimum=0.0,
                tunable=True,
                description="和速度無關的摩擦；大於 0 時多一個輸出，接到曲柄慣量的外加摩擦",
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        self._r, self._l, self._e = r, rod, offset = p["crank"], p["rod"], p["offset"]
        if rod <= r + abs(offset):
            raise ParameterError(
                f"參數「連桿長度」{rod:g} m 不大於曲柄半徑與偏置的和 {r + abs(offset):g} m，"
                "曲柄轉不過去",
                fix="加長連桿，或縮短曲柄半徑與偏置",
                block=self.name,
            )
        # 最近的死點：曲柄和連桿重疊成一直線。
        self._start = np.sqrt((rod - r) ** 2 - offset**2) if p["zero"] == "near" else 0.0

    def has_friction(self) -> bool:
        return self.params["friction"] > 0

    def define_dependencies(self) -> Mapping[str, Sequence[str]]:
        moving = self.params["load"] > 0
        used = {
            "v2": ("w1", "angle1"),
            "x2": ("angle1",),
            "t1": ("w1", "angle1", "f2") if moving else ("angle1", "f2"),
            "added": ("angle1",),
            "friction": ("angle1",),
        }
        return {p.name: used[p.name] for p in self.define_outputs()}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        w, angle, load = u
        mass = self.params["load"]
        if angle is None:
            return (None,) * len(self.output_ports)
        across, along = self._r * np.sin(angle), self._r * np.cos(angle)
        q = across - self._e  # 曲柄銷到滑塊路徑的距離
        s = np.sqrt(self._l**2 - q * q)  # 連桿在滑塊路徑上的長度
        k = -across - q * along / s
        back = None if load is None else k * load
        if mass > 0 and back is not None:
            bend = -along - (along**2 - q * across) / s - (q * along) ** 2 / s**3  # dk/dθ
            back = None if w is None else back + mass * k * bend * w * w
        found = [None if w is None else np.float64(k * w), np.float64(along + s - self._start)]
        found.append(None if back is None else np.float64(back))
        if mass > 0:
            found.append(np.float64(mass * k * k))
        if self.has_friction():
            found.append(np.float64(self.params["friction"] * abs(k)))
        return tuple(found)


BLOCKS: tuple[type[Block], ...] = (SliderCrank,)
