"""流體元件：水槽、管路、閥與泵，用於水等不可壓縮的液體。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。水槽輸入流量，輸出底部的壓力與
水位；管路、閥與泵輸入兩端的壓力，輸出由 a 到 b 的體積流量。壓力都是表壓（和大氣的差）。參數的預設值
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
        root = drop / math.sqrt(size) if size else 0.0  # NaN 照常傳出
        return (np.float64(self._size * opening * root),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([u[2], u[2] - 1])  # 開度在此停住，斜率改變


class Pump(_Link):
    """離心泵：揚程隨流量下降的曲線，轉速不同時依相似定律縮放。

    令 ``s`` 是轉速比，``x`` 是流量與額定轉速時最大流量的比，則揚程與最大揚程的比是
    ``s² - α s x - (1 - α) x²``；管路的損失和 ``x²`` 成正比，直接併入，因此流量是二次方程式的解，
    不必疊代。``α`` 是 0 時為拋物線，愈接近 1 愈像直線。流量反向時使用相同的阻力。

    額定轉速的軸功率是 ``P₀ + (P₁ - P₀) x``，依相似定律和轉速的三次方成正比，因此軸的力矩是
    ``s² [P₀ + (P₁ - P₀) x / s] / ω₀``。``x / s`` 限制在 0 到 1，不外插到沒有資料的範圍。
    """

    spec = BlockSpec(
        "labcontrol.fluid.pump",
        "泵",
        CATEGORY,
        "由電壓或轉速與兩端的壓力計算離心泵的流量，出口壓力愈大流量愈小；b 不接時通往大氣",
        (*_ENDS, PortSpec("drive", "電壓", unit="V")),
        (_FLOW,),
        (
            ParamSpec(
                "drive",
                "驅動的方式",
                "voltage",
                ParamKind.CHOICE,
                choices={"voltage": "電壓", "speed": "轉速", "ratio": "和額定轉速的比例"},
                description="決定第三個輸入的內容；以電壓驅動時，假設轉速和電壓成正比",
            ),
            _amount("rated_voltage", "額定電壓", 12.0, "V", "性能曲線的電壓；以電壓驅動時使用"),
            _amount(
                "rated_speed",
                "額定轉速",
                300.0,
                "rad/s",
                "性能曲線的轉速；以轉速驅動，或輸出軸的力矩時使用",
            ),
            _amount("max_head", "最大揚程", 3.0, "m", "額定轉速、流量是 0 時的揚程"),
            _amount("max_flow", "最大流量", 1e-4, "m**3/s", "額定轉速、兩端沒有壓力差時的流量"),
            ParamSpec(
                "half_head",
                "一半流量時的揚程比例",
                0.75,
                unit="1",
                minimum=0.55,
                maximum=0.75,
                tunable=True,
                description="流量是最大流量的一半時，揚程是最大揚程的幾倍；"
                "0.75 是拋物線，0.55 接近直線",
            ),
            _amount(
                "line_loss",
                "管路的損失",
                0.0,
                "m",
                "和泵串聯的管路在最大流量時損失的揚程，和流量的平方成正比",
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
            ParamSpec(
                "check_valve",
                "逆止閥",
                False,
                ParamKind.BOOLEAN,
                description="開啟後流量不會反向；關閉時，停止的泵會讓液體流回來",
            ),
            _DENSITY,
            _GRAVITY,
            _amount(
                "transition",
                "轉換壓差",
                10.0,
                "Pa",
                "流量接近 0 時改為和壓差成正比的範圍；0 是理想的曲線",
                zero=True,
            ),
            ParamSpec(
                "torque",
                "輸出軸的力矩",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，是轉動泵所需的力矩，接到馬達的負載力矩",
            ),
            _amount(
                "shutoff_power",
                "流量是 0 時的軸功率",
                2.0,
                "W",
                "額定轉速、出口關閉時的軸功率，不是馬達的輸入功率；輸出軸的力矩時使用",
            ),
            _amount(
                "full_power",
                "最大流量時的軸功率",
                4.0,
                "W",
                "額定轉速、最大流量時的軸功率，兩者之間以直線連接；輸出軸的力矩時使用",
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        rated = {"voltage": p["rated_voltage"], "speed": p["rated_speed"], "ratio": 1.0}
        self._rated = rated[p["drive"]]
        weight = p["density"] * p["gravity"]
        self._shutoff = weight * p["max_head"]
        self._static = weight * p["rise"]
        self._linear = 3 - 4 * p["half_head"]
        self._square = 1 - self._linear + p["line_loss"] / p["max_head"]
        self._transition = p["transition"] / self._shutoff
        self._most = p["max_flow"]
        self._one_way = p["check_valve"]
        self._torque = p["torque"]
        if self._torque:
            self._idle = p["shutoff_power"] / p["rated_speed"]
            self._more = p["full_power"] / p["rated_speed"] - self._idle
            self._check_power()

    def _check_power(self) -> None:
        """水得到的功率不可超過軸功率。兩者的差是流量的凹函數，只要檢查最大值。"""
        p = self.params
        water, bend = self._shutoff * self._most, self._linear
        idle, more = p["shutoff_power"], p["full_power"] - p["shutoff_power"]
        # 斜率 water (1 - 2 bend x - 3 (1 - bend) x²) - more 是 0 的位置
        rest = max(1 - more / water, 0.0)
        x = (
            min(rest / (bend + math.sqrt(bend * bend + 3 * (1 - bend) * rest)), 1.0)
            if rest
            else 0.0
        )
        gained, shaft = water * x * (1 - bend * x - (1 - bend) * x * x), idle + more * x
        if gained > shaft:
            raise ParameterError(
                f"軸功率太小：流量是最大流量的 {x:.0%} 時，水得到 {gained:.4g} W，"
                f"超過軸功率 {shaft:.4g} W",
                fix="增加「流量是 0 時的軸功率」或「最大流量時的軸功率」，"
                "並確認最大揚程、最大流量與密度的單位",
                block=self.name,
            )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (_FLOW, PortSpec("t", "軸的力矩", unit="N*m")) if self._torque else (_FLOW,)

    def define_inputs(self) -> tuple[PortSpec, ...]:
        label, unit = {
            "voltage": ("電壓", "V"),
            "speed": ("轉速", "rad/s"),
            "ratio": ("和額定轉速的比例", "1"),
        }[self.params["drive"]]
        return *_ENDS, PortSpec("drive", label, unit=unit)

    def port_mark(self, port: str) -> str:
        if port == "drive":
            return {"voltage": "電壓", "speed": "轉速", "ratio": "比例"}[self.params["drive"]]
        if self._torque and port in ("q", "t"):
            return {"q": "q", "t": "T"}[port]
        return super().port_mark(port)

    def _excess(self, u: Signals) -> tuple[float, float]:
        """轉速比，以及流量是 0 時多出的揚程（和最大揚程的比）；後者是負的時候流量反向。"""
        speed = max(u[2], 0.0) / self._rated
        return speed, speed * speed - (u[1] - u[0] + self._static) / self._shutoff

    def _flow(self, u: Signals) -> float:
        """流量和額定轉速時最大流量的比。"""
        speed, excess = self._excess(u)
        if self._one_way and excess < 0:
            return 0.0
        first = self._linear * speed
        size = math.hypot(excess, self._transition)
        below = first + math.sqrt(first * first + 4 * self._square * size)
        return 2 * excess / below if below else 0.0  # NaN 照常傳出

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        flow = self._flow(u)
        found = np.float64(self._most * flow)
        if not self._torque:
            return (found,)
        # 反轉時沒有流量，力矩仍阻擋轉動。
        speed = u[2] / self._rated
        part = min(max(flow, 0.0), speed) if speed > 0 else 0.0
        return found, np.float64(self._idle * speed * abs(speed) + self._more * speed * part)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 反轉的命令視為停止；有逆止閥時，流量在 0 停住。
        found = [u[2]]
        if self._one_way or self._torque:
            found.append(self._excess(u)[1])
        return np.array(found)


BLOCKS: tuple[type[Block], ...] = (Tank, Pipe, Valve, Pump)
