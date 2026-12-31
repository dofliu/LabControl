"""傳動元件：齒輪、皮帶、齒條與螺桿。

理想的比例，沒有狀態：負載側的位置與速度直接由輸入側決定，負載的力或力矩傳回輸入側。負載側的
慣性折算成固定的慣量，效率造成的損失以摩擦力矩的大小表示，兩者都交給輸入側的「慣量」計算，
因此停住、反向與自鎖都由同一個地方判斷。做法見 docs/ARCHITECTURE.md「物理元件的介面」。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec

_ADDED = PortSpec("added", "折算慣量", unit="kg*m**2")
_FRICTION = PortSpec("friction", "摩擦力矩", unit="N*m")
_MARKS = {"added": "J", "friction": "Tf"}  # 和「慣量」的輸入相同


def _positive(name: str, label: str, default: float, unit: str, description: str = "") -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        unit=unit,
        minimum=0.0,
        exclusive_minimum=True,
        tunable=True,
        description=description,
    )


def _spec(
    name: str, label: str, description: str, linear: bool, reverse: str, *sizes: ParamSpec
) -> BlockSpec:
    """``linear`` 決定負載側是直線運動或轉動；``reverse`` 是反向的例子。"""
    load, speed, place = (
        (PortSpec("f2", "負載力", unit="N", required=False, default=0.0), ("v2", "m/s"), "x2")
        if linear
        else (
            PortSpec("t2", "負載力矩", unit="N*m", required=False, default=0.0),
            ("w2", "rad/s"),
            "angle2",
        )
    )
    return BlockSpec(
        f"labcontrol.mechanical.{name}",
        label,
        "機械",
        description,
        (
            PortSpec("w1", "輸入角速度", unit="rad/s"),
            PortSpec("angle1", "輸入角度", unit="rad"),
            load,
        ),
        (
            PortSpec(speed[0], "輸出速度" if linear else "輸出角速度", unit=speed[1]),
            PortSpec(place, "輸出位置" if linear else "輸出角度", unit="m" if linear else "rad"),
            PortSpec("t1", "傳回的力矩", unit="N*m"),
        ),
        (
            *sizes,
            ParamSpec(
                "reversed", "反向", False, ParamKind.BOOLEAN, tunable=True, description=reverse
            ),
            ParamSpec(
                "load",
                "負載側的質量" if linear else "負載側的慣量",
                0.0,
                unit="kg" if linear else "kg*m**2",
                minimum=0.0,
                tunable=True,
                description="和輸出一起運動的物體；大於 0 時多一個輸出，接到輸入側慣量的折算慣量",
            ),
            ParamSpec(
                "efficiency",
                "效率",
                1.0,
                unit="1",
                minimum=0.0,
                maximum=1.0,
                exclusive_minimum=True,
                tunable=True,
                description="輸入側帶動負載時；小於 1 時多一個輸出，接到輸入側慣量的外加摩擦",
            ),
        ),
    )


class Reflecting(Block):
    """把負載折算到輸入側的慣量。負載的慣性與摩擦各自是選用的輸出，和「滑塊曲柄」共用。"""

    def has_friction(self) -> bool:
        raise NotImplementedError

    def define_outputs(self) -> tuple[PortSpec, ...]:
        # 沒有用到的輸出不出現；出現而沒有接上時，檢查模型會提醒，才不會漏掉慣量或損失。
        extra = []
        if self.params["load"] > 0:
            extra.append(_ADDED)
        if self.has_friction():
            extra.append(_FRICTION)
        return (*self.spec.outputs, *extra)

    def port_mark(self, port: str) -> str:
        return _MARKS.get(port, port)


class _Transmission(Reflecting):
    """每 1 rad 的輸入對應固定的輸出量 ``k``（``travel`` 加上方向）。

    輸入側帶動負載時須提供 ``k T / η``，因此損失是 ``|k T| (1/η − 1)``，方向和運動相反。負載反過來
    帶動時減去相同的損失，剩下 ``k T (2 − 1/η)``；小於 0 就是自鎖。
    """

    def travel(self) -> float:
        raise NotImplementedError

    def prepare(self) -> None:
        p = self.params
        size = self.travel()
        self._k = -size if p["reversed"] else size
        self._added = np.float64(p["load"] * size**2)
        self._loss = size * (1 / p["efficiency"] - 1)

    def has_friction(self) -> bool:
        return self.params["efficiency"] < 1

    def define_dependencies(self) -> Mapping[str, Sequence[str]]:
        speed, place, back = (p.name for p in self.spec.outputs)
        turn, angle, load = (p.name for p in self.spec.inputs)
        # 轉速往前傳、力矩往回傳，互不影響。
        used = {speed: (turn,), place: (angle,), back: (load,), "added": (), "friction": (load,)}
        return {p.name: used[p.name] for p in self.define_outputs()}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        w, angle, load = u
        k = self._k
        found = [None if x is None else np.float64(k * x) for x in (w, angle, load)]
        if self.params["load"] > 0:
            found.append(self._added)
        if self.has_friction():
            found.append(None if load is None else np.float64(self._loss * abs(load)))
        return tuple(found)


class Gear(_Transmission):
    spec = _spec(
        "gear",
        "齒輪",
        "以固定的減速比改變轉速與力矩，可以包含負載的慣量與效率",
        False,
        "輸出和輸入的轉向相反，例如一對外齒輪",
        _positive("ratio", "減速比", 5.0, "1", "輸入轉速除以輸出轉速；增速時小於 1"),
    )

    def travel(self) -> float:
        return 1 / self.params["ratio"]


class Belt(_Transmission):
    spec = _spec(
        "belt",
        "皮帶與鏈條",
        "以兩個輪子的直徑決定轉速與力矩，可以包含負載的慣量與效率",
        False,
        "輸出和輸入的轉向相反，例如交叉的皮帶",
        _positive("driver", "主動輪直徑", 0.02, "m", "節圓直徑；鏈條與同步皮帶也可以都填齒數"),
        _positive("driven", "從動輪直徑", 0.06, "m", "節圓直徑，和主動輪使用相同的量"),
    )

    def travel(self) -> float:
        return self.params["driver"] / self.params["driven"]


class Rack(_Transmission):
    spec = _spec(
        "rack",
        "齒條與皮帶滑台",
        "輪子的轉動換成直線運動，也可以表示捲筒與車輪，可以包含負載的質量與效率",
        True,
        "輸入正轉時往負方向移動",
        _positive("diameter", "輪子直徑", 0.02, "m", "齒輪與皮帶輪使用節圓直徑"),
    )

    def travel(self) -> float:
        return self.params["diameter"] / 2


class Screw(_Transmission):
    spec = _spec(
        "screw",
        "螺桿",
        "轉動換成直線運動，可以包含負載的質量與效率，效率低時會自鎖",
        True,
        "輸入正轉時往負方向移動，例如左旋的螺桿",
        _positive("lead", "導程", 0.005, "m", "每轉一圈移動的距離；多線螺紋是螺距乘以線數"),
    )

    def travel(self) -> float:
        return self.params["lead"] / (2 * math.pi)


BLOCKS: tuple[type[Block], ...] = (Gear, Belt, Rack, Screw)
