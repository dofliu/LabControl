"""慣性量測單元（IMU）：裝在平面運動物體上的加速度計與陀螺儀。

只計算理想的讀值；誤差、雜訊與取樣由「感測器特性」加上，因為加速度計和陀螺儀的規格不同。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec

_ACCELERATION = "m/s**2"
_TURNING = PortSpec(
    "angular_acceleration", "角加速度", unit="rad/s**2", required=False, default=0.0
)


class PlanarImu(Block):
    """固定座標的 x 軸水平、y 軸向上，逆時針為正。

    加速度計量到的是比力 ``a − g``：靜止時向上 1 g，自由落下時是 0。安裝點的加速度是參考點的
    加速度，加上切線方向的 ``α × r`` 與向心的 ``−ω² r``。
    """

    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.imu",
        "平面 IMU",
        "感測與致動",
        "裝在平面運動物體上的兩軸加速度計與陀螺儀，包含重力、安裝位置造成的向心與切線加速度",
        (
            PortSpec("angle", "角度", unit="rad"),
            PortSpec("w", "角速度", unit="rad/s"),
            _TURNING,
            PortSpec(
                "ax",
                "參考點的水平加速度",
                unit=_ACCELERATION,
                required=False,
                default=0.0,
            ),
            PortSpec(
                "ay",
                "參考點的垂直加速度",
                unit=_ACCELERATION,
                required=False,
                default=0.0,
            ),
        ),
        (
            PortSpec("fx", "加速度計 x 軸", unit=_ACCELERATION),
            PortSpec("fy", "加速度計 y 軸", unit=_ACCELERATION),
            PortSpec("gyro", "陀螺儀 z 軸", unit="rad/s"),
        ),
        (
            ParamSpec(
                "x",
                "安裝位置 x",
                0.0,
                unit="m",
                description="角度是 0 時，IMU 在參考點（例如轉軸）右方多遠",
            ),
            ParamSpec(
                "y",
                "安裝位置 y",
                0.0,
                unit="m",
                description="角度是 0 時，IMU 在參考點上方多遠；垂下的擺填負值",
            ),
            ParamSpec(
                "mounting",
                "安裝角度",
                0.0,
                unit="rad",
                tunable=True,
                description="角度是 0 時，IMU 的 x 軸由水平向右逆時針轉了多少；也可以表示沒有裝正",
            ),
            ParamSpec(
                "direction",
                "輸入角度的方向",
                "ccw",
                ParamKind.CHOICE,
                choices={"ccw": "逆時針為正", "cw": "順時針為正"},
                description="由直立起算的單擺是順時針；陀螺儀的讀值一律逆時針為正",
            ),
            ParamSpec(
                "gravity",
                "重力加速度",
                9.80665,
                unit=_ACCELERATION,
                minimum=0.0,
                tunable=True,
                description="在水平面上運動時填 0",
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        self._sign = 1.0 if p["direction"] == "ccw" else -1.0

    def define_inputs(self) -> tuple[PortSpec, ...]:
        if not (self.params["x"] or self.params["y"]):
            return self.spec.inputs
        # 不在參考點上時，漏接角加速度會少算切線加速度而看不出來，因此必須連接。
        turning = PortSpec(_TURNING.name, _TURNING.label, unit=_TURNING.unit)
        return tuple(turning if port is _TURNING else port for port in self.spec.inputs)

    def define_dependencies(self) -> Mapping[str, Sequence[str]]:
        everything = tuple(port.name for port in self.spec.inputs)
        return {"fx": everything, "fy": everything, "gyro": ("w",)}

    def port_mark(self, port: str) -> str:
        return {
            "angle": "θ",
            "w": "ω",
            _TURNING.name: "α",
            "fx": "fx",
            "fy": "fy",
            "gyro": "ω",
        }.get(port, port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        angle, w, turning, ax, ay = u
        gyro = None if w is None else np.float64(self._sign * w)
        if any(value is None for value in u):  # 只計算陀螺儀
            return None, None, gyro
        p = self.params
        x, y, alpha = p["x"], p["y"], self._sign * turning
        # 安裝點相對於參考點的加速度，沿著物體的座標軸
        along, across = -alpha * y - w * w * x, alpha * x - w * w * y
        up = ay + p["gravity"]
        theta, mounting = self._sign * angle, p["mounting"]
        cos, sin = math.cos(theta + mounting), math.sin(theta + mounting)
        cm, sm = math.cos(mounting), math.sin(mounting)
        return (
            np.float64(ax * cos + up * sin + along * cm + across * sm),
            np.float64(up * cos - ax * sin + across * cm - along * sm),
            gyro,
        )


BLOCKS: tuple[type[Block], ...] = (PlanarImu,)
