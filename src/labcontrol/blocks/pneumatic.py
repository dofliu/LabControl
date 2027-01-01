"""氣壓元件：氣壓缸、閥與方向閥，用於壓縮空氣。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。氣壓缸儲存空氣，輸入質量流量，輸出
兩個氣室的壓力與活塞的力；閥輸入兩端的壓力，輸出質量流量。壓力都是絕對壓力，和 fluid.py 的表壓不同。
參數的預設值不是特定產品的規格。
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from labcontrol.blocks.fluid import CATEGORY
from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)
from labcontrol.core.units import Temperature

GAS = 287.05  # 乾空氣的氣體常數，J/(kg·K)
GAMMA = 1.4  # 比熱比
ATMOSPHERE = 101325.0
# ISO 6358 的參考狀態：聲速傳導係數以這個密度的體積流量表示。
REFERENCE_DENSITY, REFERENCE_TEMPERATURE = 1.185, 293.15
_LEAST = 0.1  # 計算時，氣室的體積不低於餘隙的這個比例


def _positive(
    name: str, label: str, default: float, unit: str, description: str = "", *, zero: bool = False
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


_TEMPERATURE = ParamSpec(
    "temperature",
    "空氣溫度",
    293.15,
    unit="K",
    minimum=0.0,
    exclusive_minimum=True,
    tunable=True,
    temperature=Temperature.ABSOLUTE,
    description="固定的數值；同一個系統的元件應該相同",
)
_ATMOSPHERE = _positive("atmosphere", "大氣壓力", ATMOSPHERE, "Pa", "絕對壓力")


class Cylinder(Block):
    """活塞兩側各有一個氣室，活塞的質量、摩擦與行程的終點由機械元件表示。

    每個氣室是 ``dp/dt = n (R T q − p dV/dt) / V``。``n`` 是 1 時就是等溫的理想氣體，``p V`` 和空氣的質量
    成正比；1.4 是絕熱的近似。

    求解器在步長中間的試算可能暫時超出行程，因此體積不低於餘隙的一小部分；主要時間步仍超出時才停止。
    """

    outputs_are_readings = True
    spec = BlockSpec(
        "labcontrol.pneumatic.cylinder",
        "氣壓缸",
        CATEGORY,
        "由進出兩個氣室的空氣與活塞的運動計算壓力與活塞的力；接上「質量」",
        (
            PortSpec("q1_1", "氣室 1 的流量 1", unit="kg/s", feedthrough=False),
            PortSpec("q2_1", "氣室 2 的流量 1", unit="kg/s", feedthrough=False),
            PortSpec("x", "活塞的位置", unit="m", feedthrough=False),
            PortSpec("v", "活塞的速度", unit="m/s", feedthrough=False),
        ),
        (
            PortSpec("f", "活塞的力", unit="N"),
            PortSpec("p1", "氣室 1 的壓力（絕對壓力）", unit="Pa"),
            PortSpec("p2", "氣室 2 的壓力（絕對壓力）", unit="Pa"),
        ),
        (
            _positive("bore", "缸徑", 0.032, "m", "活塞的直徑"),
            _positive("rod", "桿徑", 0.012, "m", "活塞桿的直徑，須小於缸徑", zero=True),
            _positive("stroke", "行程", 0.1, "m"),
            ParamSpec(
                "retracted",
                "縮回時的位置",
                0.0,
                unit="m",
                tunable=True,
                description="活塞完全縮回時，輸入的位置是多少",
            ),
            *(
                _positive(
                    f"dead{k}",
                    f"氣室 {k} 的餘隙",
                    5e-6,
                    "m**3",
                    f"{end}時仍有的體積，包含閥到氣壓缸的管子",
                )
                for k, end in ((1, "完全縮回"), (2, "完全伸出"))
            ),
            *(
                ParamSpec(
                    f"signs{k}",
                    f"氣室 {k} 的正負號",
                    "+",
                    ParamKind.TEXT,
                    tunable=True,
                    description="每個流量一個符號，流入填 +，流出填 -；沒有空氣進出時留空",
                )
                for k in (1, 2)
            ),
            *(
                ParamSpec(
                    f"initial_pressure{k}",
                    f"氣室 {k} 的初始壓力",
                    ATMOSPHERE,
                    unit="Pa",
                    minimum=0.0,
                    description="絕對壓力",
                )
                for k in (1, 2)
            ),
            ParamSpec(
                "exponent",
                "多變指數",
                1.0,
                unit="1",
                minimum=1.0,
                maximum=GAMMA,
                tunable=True,
                description="1 是等溫（動作慢），1.4 是絕熱（動作快）；實際在兩者之間",
            ),
            _TEMPERATURE,
            _ATMOSPHERE,
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        if p["rod"] >= p["bore"]:
            raise ParameterError(
                f"參數「桿徑」{p['rod']:g} m 沒有小於「缸徑」{p['bore']:g} m",
                fix="減小桿徑，或增加缸徑；沒有桿的一側填 0",
                block=self.name,
            )
        self._signs = [read_symbols(self, f"signs{k}", "+-", minimum=0) for k in (1, 2)]
        self._count = len(self._signs[0])
        full = math.pi * p["bore"] ** 2 / 4
        self._areas = full, full - math.pi * p["rod"] ** 2 / 4
        self._dead = p["dead1"], p["dead2"]
        self._stroke, self._retracted = p["stroke"], p["retracted"]
        self._exponent = p["exponent"]
        self._energy = GAS * p["temperature"]
        self._outside = p["atmosphere"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        flows = (
            PortSpec(f"q{k}_{i}", f"氣室 {k} 的流量 {i}", unit="kg/s", feedthrough=False)
            for k in (1, 2)
            for i in range(1, len(self.params[f"signs{k}"]) + 1)
        )
        return *flows, *self.spec.inputs[-2:]

    def port_mark(self, port: str) -> str:
        if port in ("x", "v", "f", "p1", "p2"):
            return port
        symbols = self.params["signs1"] + self.params["signs2"]
        # 只有符號時，分不出是哪一個氣室。
        return f"{port[1]}{mark(self.input_ports, symbols, port)}"

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.array([self.params[f"initial_pressure{k}"] for k in (1, 2)]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        first, second = xc
        outside = self._outside  # 大氣也作用在活塞桿的截面，因此兩側都減去大氣壓力
        force = (first - outside) * self._areas[0] - (second - outside) * self._areas[1]
        return force, first, second

    def _volumes(self, x: float) -> tuple[float, float]:
        out = x - self._retracted
        return (
            self._dead[0] + self._areas[0] * out,
            self._dead[1] + self._areas[1] * (self._stroke - out),
        )

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        x, v = u[-2], u[-1]
        flows = u[: self._count], u[self._count : -2]
        rates = []
        for k, volume in enumerate(self._volumes(x)):
            total = 0.0
            for sign, value in zip(self._signs[k], flows[k], strict=True):
                total = total + value if sign == "+" else total - value
            growth = self._areas[k] * (v if k == 0 else -v)
            volume = max(volume, _LEAST * self._dead[k])
            rates.append(self._exponent * (self._energy * total - xc[k] * growth) / volume)
        return np.array(rates)

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        for k, volume in enumerate(self._volumes(u[-2])):
            if volume <= _LEAST * self._dead[k]:
                start, end = self._retracted, self._retracted + self._stroke
                raise SignalError(
                    f"活塞的位置 {u[-2]:g} m 超出行程（{start:g} 到 {end:g} m），"
                    f"氣室 {k + 1} 已經沒有體積",
                    fix="以「擋塊」限制活塞的位置；已經有擋塊時，增加剛度、餘隙或縮小步長，"
                    "並確認「縮回時的位置」",
                    block=self.name,
                    port="x",
                )
            if xc[k] < 0:
                raise SignalError(
                    f"氣室 {k + 1} 的空氣已經抽完，仍有空氣流出",
                    fix="以「氣壓閥」計算流出的流量；已經使用時縮小步長",
                    block=self.name,
                )
        return xc


_SIZING = (
    ParamSpec(
        "sizing",
        "大小的表示方式",
        "conductance",
        ParamKind.CHOICE,
        choices={"conductance": "資料手冊的 C 與 b（ISO 6358）", "area": "開口面積與流量係數"},
    ),
    _positive(
        "conductance",
        "聲速傳導係數 C",
        1e-8,
        "m**3/(s*Pa)",
        "全開時的數值，1e-8 等於 1 dm**3/(s*bar)；以 C 與 b 表示時使用",
    ),
    ParamSpec(
        "critical",
        "臨界壓力比 b",
        0.3,
        unit="1",
        minimum=0.0,
        maximum=1.0,
        exclusive_maximum=True,
        tunable=True,
        description="下游與上游的絕對壓力比低於它時，流量不再增加；以 C 與 b 表示時使用",
    ),
    _positive("area", "開口面積", 5e-6, "m**2", "全開時的面積；以面積表示時使用"),
    _positive("discharge", "流量係數", 0.8, "1", "實際流量與理想噴嘴的比；以面積表示時使用"),
    _TEMPERATURE,
    _positive(
        "transition",
        "轉換壓差",
        1000.0,
        "Pa",
        "壓差遠小於它時，流量和壓差成正比；0 是理想的公式",
        zero=True,
    ),
)
# 理想噴嘴的最大流量發生在這個壓力比，也就是喉部到達聲速。
_CHOKED = (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1))


class _Restriction(Block):
    """空氣流過開口，沒有狀態。下游的壓力夠低時流量只和上游的壓力有關（阻塞流）。"""

    outputs_are_readings = True
    pressures: ClassVar[tuple[str, ...]]  # 壓力的輸入埠，排在最前面

    def prepare(self) -> None:
        p = self.params
        self._transition = p["transition"]
        temperature = p["temperature"]
        if p["sizing"] == "conductance":
            self._ideal = False
            self._limit = p["critical"]
            correction = math.sqrt(REFERENCE_TEMPERATURE / temperature)
            self._size = p["conductance"] * REFERENCE_DENSITY * correction
        else:
            self._ideal = True
            self._limit = _CHOKED
            speed = math.sqrt(GAMMA / (GAS * temperature))
            shape = (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))
            self._size = p["discharge"] * p["area"] * speed * shape

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """檢查壓力。求解器在步長中間的試算可能暫時小於 0，因此只在主要時間步檢查。"""
        for port, value in zip(self.pressures, u, strict=False):
            if value < -1.0:  # 接近真空時，允許求解器的誤差
                raise SignalError(
                    f"壓力是 {value:g} Pa，絕對壓力不可小於 0",
                    fix="使用絕對壓力；表壓須先加上大氣壓力 101325 Pa",
                    block=self.name,
                    port=port,
                )
        return xd

    def _flow(self, a: float, b: float) -> float:
        """全開時由 ``a`` 到 ``b`` 的質量流量。"""
        a, b = max(a, 0.0), max(b, 0.0)
        drop = abs(a - b)
        if not drop > 0:
            return drop  # 0，或 NaN：不可以當成沒有流量，引擎才會指出來源
        high, low = max(a, b), min(a, b)
        part = 1.0
        if low > self._limit * high:
            lost = drop / high  # 1 − 壓力比；直接相減，壓差很小時才準確
            if self._ideal:
                part = _nozzle(lost) / _nozzle(1 - _CHOKED)
            else:
                rest = lost / (1 - self._limit)
                part = math.sqrt(rest * (2 - rest))
        part *= math.sqrt(drop / math.hypot(drop, self._transition))
        return math.copysign(self._size * high * part, a - b)


def _nozzle(lost: float) -> float:
    """等熵流動的 ``√(r^(2/γ) − r^((γ+1)/γ))``，``r = 1 − lost``。"""
    log = math.log1p(-lost)
    return math.sqrt(math.exp(2 / GAMMA * log) * -math.expm1((GAMMA - 1) / GAMMA * log))


class AirValve(_Restriction):
    pressures = ("a", "b")
    spec = BlockSpec(
        "labcontrol.pneumatic.valve",
        "氣壓閥",
        CATEGORY,
        "由兩端的絕對壓力與開度計算空氣的質量流量，包含阻塞流；b 不接時通往大氣",
        (
            PortSpec("a", "a 的壓力（絕對壓力）", unit="Pa"),
            PortSpec("b", "b 的壓力（絕對壓力）", unit="Pa", required=False, default=ATMOSPHERE),
            PortSpec("opening", "開度", unit="1", required=False, default=1.0),
        ),
        (PortSpec("q", "質量流量", unit="kg/s"),),
        _SIZING,
    )

    def port_mark(self, port: str) -> str:
        return {"a": "a", "b": "b", "opening": "開度"}.get(port, "")

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        opening = min(max(u[2], 0.0), 1.0)
        return (np.float64(opening * self._flow(u[0], u[1])),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([u[2], u[2] - 1])  # 開度在此停住，斜率改變


class DirectionalValve(_Restriction):
    """命令是正時供氣到 1、2 排氣，負時相反，0 時全部關閉。"""

    pressures = ("supply", "p1", "p2")
    spec = BlockSpec(
        "labcontrol.pneumatic.directional_valve",
        "方向閥",
        CATEGORY,
        "依命令把供氣接到氣壓缸的其中一個氣室，另一個氣室排氣到大氣",
        (
            PortSpec("supply", "供氣壓力（絕對壓力）", unit="Pa"),
            PortSpec("p1", "接口 1 的壓力（絕對壓力）", unit="Pa"),
            PortSpec("p2", "接口 2 的壓力（絕對壓力）", unit="Pa"),
            PortSpec("command", "命令", unit="1"),
        ),
        (
            PortSpec("q1", "由接口 1 流出的流量", unit="kg/s"),
            PortSpec("q2", "由接口 2 流出的流量", unit="kg/s"),
            PortSpec("used", "供氣的流量", unit="kg/s"),
        ),
        (
            *_SIZING,
            _positive(
                "exhaust",
                "排氣的大小比例",
                1.0,
                "1",
                "排氣的 C 或面積是供氣的幾倍；排氣節流時小於 1",
            ),
            _ATMOSPHERE,
        ),
    )

    def port_mark(self, port: str) -> str:
        return {"supply": "供氣", "command": "命令", "used": "供氣"}.get(port, port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        supply, first, second, command = u
        opening = min(abs(command), 1.0)
        forward = command >= 0
        fed, other = (first, second) if forward else (second, first)
        used = np.float64(opening * self._flow(supply, fed))
        out = self._flow(self.params["atmosphere"], other)
        back = np.float64(opening * self.params["exhaust"] * out)
        return (used, back, used) if forward else (back, used, used)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([u[3], u[3] - 1, u[3] + 1])


BLOCKS: tuple[type[Block], ...] = (Cylinder, AirValve, DirectionalValve)
