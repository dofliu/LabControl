"""流體元件：水槽、管路與閥，用於水等不可壓縮的液體。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。水槽輸入流量，輸出底部的壓力與
水位；管路與閥輸入兩端的壓力，輸出由 a 到 b 的體積流量。壓力都是表壓（和大氣的差）。參數的預設值
不是特定產品的規格。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)

CATEGORY = "流體與熱"

_FLOW = PortSpec("q", "流量", unit="m**3/s")


def _amount(
    name: str,
    label: str,
    default: float,
    unit: str,
    description: str = "",
    *,
    zero: bool = False,
) -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        unit=unit,
        minimum=0.0,
        exclusive_minimum=not zero,
        tunable=True,
        description=description,
    )


_DENSITY = _amount("density", "液體密度", 1000.0, "kg/m**3")
_GRAVITY = _amount("gravity", "重力加速度", 9.80665, "m/s**2")


class Tank(Block):
    """截面積固定、上方開口的直立水槽。

    離散狀態記住水位停在哪裡：1 是滿、-1 是空、0 是都沒有。和「積分」的上下限相同，它在一個時間步內
    不變，求解器在步長中間的試算不會時而流動、時而停止。滿的時候多出的流量是溢流；空的時候還要流出的
    流量實際上不存在，以「不足的流量」指出。
    """

    outputs_are_readings = True
    spec = BlockSpec(
        "labcontrol.fluid.tank",
        "水槽",
        CATEGORY,
        "由流量計算水位與底部的壓力；水位不會低於 0，超過高度時溢流",
        (PortSpec("q1", "流量 1", unit="m**3/s"),),
        (
            PortSpec("p", "底部的壓力（表壓）", unit="Pa"),
            PortSpec("h", "水位", unit="m"),
            PortSpec("overflow", "溢流的流量", unit="m**3/s"),
            PortSpec("shortage", "不足的流量", unit="m**3/s"),
        ),
        (
            _amount("area", "截面積", 0.01, "m**2", "液面的面積，水位不同時都相同"),
            _amount("height", "高度", 1.0, "m", "由底部到溢流口的高度"),
            ParamSpec(
                "signs",
                "正負號",
                "+-",
                ParamKind.TEXT,
                tunable=True,
                description="每個流量一個符號，例如 +--：流入填 +，流出填 -；沒有流量輸入時留空",
            ),
            ParamSpec(
                "initial_level",
                "初始水位",
                0.0,
                unit="m",
                minimum=0.0,
                description="不可超過高度",
            ),
            _DENSITY,
            _GRAVITY,
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        self._area, self._height = p["area"], p["height"]
        self._weight = p["density"] * p["gravity"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return tuple(
            PortSpec(f"q{k}", f"流量 {k}", unit="m**3/s")
            for k in range(1, len(self.params["signs"]) + 1)
        )

    def define_dependencies(self) -> Mapping[str, Sequence[str]]:
        # 壓力與水位只由狀態決定，管路與閥接回來才不會形成代數迴路。
        flows = tuple(p.name for p in self.define_inputs())
        return {"p": (), "h": (), "overflow": flows, "shortage": flows}

    def port_mark(self, port: str) -> str:
        # 完整的名稱在圖上放不下。
        short = {"p": "p", "h": "h", "overflow": "溢流", "shortage": "不足"}
        return short.get(port) or mark(self.input_ports, self.params["signs"], port)

    def initialize(self, context: InitContext) -> BlockState:
        level = self.params["initial_level"]
        if level > self._height:  # 不在 prepare 檢查，否則執行中無法把高度調到初始水位以下
            raise ParameterError(
                f"參數「初始水位」{level:g} m 超過「高度」{self._height:g} m",
                fix="降低初始水位，或增加高度",
                block=self.name,
            )
        return BlockState(np.array([level]), np.array([self._place(level)]))

    def _place(self, level: float) -> float:
        return float(level >= self._height) - float(level <= 0)

    def _net(self, u: Signals) -> float:
        """流入的流量總和。"""
        total = 0.0
        for sign, value in zip(self._signs, u, strict=True):
            total = total + value if sign == "+" else total - value
        return total

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        level = np.float64(min(max(xc[0], 0.0), self._height))
        over = short = None
        if all(value is not None for value in u):
            net, place = self._net(u), xd[0]
            over = np.float64(max(net, 0.0) if place > 0 else 0.0)
            short = np.float64(max(-net, 0.0) if place < 0 else 0.0)
        return self._weight * level, level, over, short

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        net, place = self._net(u), xd[0]
        if (place > 0 and net > 0) or (place < 0 and net < 0):
            net = 0.0
        return np.array([net / self._area])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        place = self._place(xc[0])
        return xd if place == xd[0] else np.array([place])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return xc if 0 <= xc[0] <= self._height else np.clip(xc, 0.0, self._height)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """滿與空各一個：停在該處時是往內的流量，否則是距離。"""
        net, place, level = self._net(u), xd[0], xc[0]
        return np.array([-net if place > 0 else self._height - level, net if place < 0 else level])


class _Link(Block):
    """接在兩點之間，沒有狀態，輸出由 a 到 b 的流量。"""

    outputs_are_readings = True

    def port_mark(self, port: str) -> str:
        return port if port in ("a", "b") else ""


_ENDS = (
    PortSpec("a", "a 的壓力（表壓）", unit="Pa"),
    PortSpec("b", "b 的壓力（表壓）", unit="Pa", required=False, default=0.0),
)

# 層流到這個雷諾數為止，紊流由下一個開始；兩者之間實際上不穩定，以直線連接。
_LAMINAR, _TURBULENT = 2000.0, 4000.0


class Pipe(_Link):
    """充滿液體的圓管，忽略液體的慣性。

    以 ``s = Re √f = (D / ν) √(2 Δp D / (ρ L))`` 計算：它只和壓差有關，因此不必疊代。層流是
    ``Re = s² / 64``；紊流的 Colebrook 公式寫成 ``Re = -2 s log₁₀(ε / 3.7 D + 2.51 / s)``。
    """

    spec = BlockSpec(
        "labcontrol.fluid.pipe",
        "管路",
        CATEGORY,
        "由兩端的壓力差計算圓管的流量，包含層流與紊流的摩擦；b 不接時通往大氣",
        _ENDS,
        (_FLOW,),
        (
            _amount("length", "長度", 1.0, "m", "彎頭與接頭等以等效長度加在這裡"),
            _amount("diameter", "內徑", 0.01, "m"),
            _amount(
                "roughness",
                "粗糙度",
                1.5e-6,
                "m",
                "管壁的絕對粗糙度，0 是光滑管；不可超過內徑的 5%",
                zero=True,
            ),
            ParamSpec(
                "rise",
                "b 比 a 高",
                0.0,
                unit="m",
                tunable=True,
                description="兩端的高度差，b 較低時填負值",
            ),
            _DENSITY,
            _amount("viscosity", "動力黏度", 1e-3, "Pa*s", "預設是約 20 °C 的水"),
            _GRAVITY,
            ParamSpec(
                "reynolds",
                "輸出雷諾數",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，用來判斷是層流或紊流",
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        diameter, density, viscosity = p["diameter"], p["density"], p["viscosity"]
        relative = p["roughness"] / diameter
        if relative > 0.05:
            raise ParameterError(
                f"參數「粗糙度」是「內徑」的 {relative:.1%}，超過摩擦公式適用的 5%",
                fix="減小粗糙度，或增加內徑",
                block=self.name,
            )
        self._head = density * p["gravity"] * p["rise"]
        self._scale = diameter / viscosity * math.sqrt(2 * diameter * density / p["length"])
        self._area = math.pi * diameter**2 / 4
        self._speed = viscosity / (density * diameter)  # 流速 = 雷諾數 × 這個數值
        self._rough = relative / 3.7
        self._first = math.sqrt(64 * _LAMINAR)
        # 紊流開始時的 s；疊代式的斜率遠小於 1，很快就收斂。
        second = 800.0
        for _ in range(60):
            second = _TURBULENT / (-2 * math.log10(self._rough + 2.51 / second))
        self._second = second

    def define_outputs(self) -> tuple[PortSpec, ...]:
        if not self.params["reynolds"]:
            return (_FLOW,)
        return _FLOW, PortSpec("re", "雷諾數", unit="1")

    def _reynolds(self, drop: float) -> float:
        """壓差的大小 ``drop`` 對應的雷諾數。"""
        s = self._scale * math.sqrt(drop)
        if s <= self._first:
            return s * s / 64
        if s < self._second:
            part = (s - self._first) / (self._second - self._first)
            return _LAMINAR + part * (_TURBULENT - _LAMINAR)
        return -2 * s * math.log10(self._rough + 2.51 / s)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        drop = u[0] - u[1] - self._head
        number = self._reynolds(abs(drop))
        flow = np.float64(math.copysign(number * self._speed * self._area, drop))
        return (flow, np.float64(number)) if len(self.output_ports) == 2 else (flow,)


class Valve(_Link):
    """流量和壓差的平方根成正比，壓差很小時改為正比，因此壓差是 0 時也有固定的斜率。"""

    spec = BlockSpec(
        "labcontrol.fluid.valve",
        "閥與孔口",
        CATEGORY,
        "由兩端的壓力差與開度計算流量，也用於水槽的出口；b 不接時通往大氣",
        (
            *_ENDS,
            PortSpec("opening", "開度", unit="1", required=False, default=1.0),
        ),
        (_FLOW,),
        (
            ParamSpec(
                "sizing",
                "大小的表示方式",
                "area",
                ParamKind.CHOICE,
                choices={"area": "開口面積與流量係數", "kv": "資料手冊的 Kv"},
            ),
            _amount("area", "開口面積", 1e-4, "m**2", "全開時的面積；以面積表示時使用"),
            _amount(
                "discharge",
                "流量係數",
                0.6,
                "1",
                "實際流量與理想流量的比；銳緣的孔口約 0.6。以面積表示時使用",
            ),
            _amount(
                "kv",
                "Kv 值",
                1.0,
                "1",
                "全開、壓差 1 bar 時，每小時流過幾立方公尺的水；以 Kv 表示時使用",
            ),
            _DENSITY,
            _amount(
                "transition",
                "轉換壓差",
                10.0,
                "Pa",
                "壓差遠大於它時和平方根成正比，遠小於它時和壓差成正比；0 是理想的平方根",
                zero=True,
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        if p["sizing"] == "kv":  # Kv 以 1 bar 與密度 1000 kg/m³ 的水定義
            self._size = p["kv"] / 3600 * math.sqrt(1000 / p["density"] / 1e5)
        else:
            self._size = p["discharge"] * p["area"] * math.sqrt(2 / p["density"])
        self._transition = p["transition"]

    def port_mark(self, port: str) -> str:
        return "開度" if port == "opening" else super().port_mark(port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        drop, opening = u[0] - u[1], min(max(u[2], 0.0), 1.0)
        size = math.hypot(drop, self._transition)
        root = drop / math.sqrt(size) if size > 0 else 0.0
        return (np.float64(self._size * opening * root),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([u[2], u[2] - 1])  # 開度在此停住，斜率改變


BLOCKS: tuple[type[Block], ...] = (Tank, Pipe, Valve)
