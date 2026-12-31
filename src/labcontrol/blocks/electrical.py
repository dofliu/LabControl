"""電路元件：電阻、電感、串聯的電阻與電感、電容、有內阻的電源，以及 H 橋。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。電阻與電感輸入兩端的電壓，輸出
由 a 到 b 的電流；電容與電源輸入電流，輸出對地的電壓。H 橋接在電源與負載
之間，輸入電源的電壓與負載的電流，輸出負載的電壓與電源的電流。參數的預設值不是特定產品的規格。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime

CATEGORY = "電氣與馬達"

_CURRENT = PortSpec("i", "電流", unit="A")
_VOLTAGE = PortSpec("v", "電壓", unit="V")
_POWER = PortSpec("power", "發熱功率", unit="W")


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


def _ends(*, direct: bool) -> tuple[PortSpec, ...]:
    return (
        PortSpec("a", "a 的電壓", unit="V", feedthrough=direct),
        PortSpec("b", "b 的電壓", unit="V", feedthrough=direct, required=False, default=0.0),
    )


_HEAT = ParamSpec(
    "heat",
    "輸出發熱功率",
    False,
    ParamKind.BOOLEAN,
    description="開啟後多一個輸出，是電阻轉成熱的功率",
)


class _Branch(Block):
    """接在兩點之間的元件，輸出由 a 到 b 的電流。"""

    outputs_are_readings = True

    def port_mark(self, port: str) -> str:
        return port if port in ("a", "b") else ""

    def define_outputs(self) -> tuple[PortSpec, ...]:
        # 電感沒有這個參數。
        return (_CURRENT, _POWER) if self.params.get("heat") else (_CURRENT,)

    def _readings(self, current: float) -> Signals:
        if len(self.output_ports) == 1:
            return (np.float64(current),)
        return np.float64(current), np.float64(self.params["resistance"] * current * current)


class Resistor(_Branch):
    spec = BlockSpec(
        "labcontrol.electrical.resistor",
        "電阻",
        CATEGORY,
        "由兩端的電壓差計算電流；b 不接時接地",
        _ends(direct=True),
        (_CURRENT,),
        (_amount("resistance", "電阻值", 100.0, "ohm"), _HEAT),
    )

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._readings((u[0] - u[1]) / self.params["resistance"])


class _Coil(_Branch):
    """電流是連續狀態，因此輸出沒有直接饋通。"""

    def prepare(self) -> None:
        self._resistance = self.params.get("resistance", 0.0)

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.array([self.params["initial_current"]]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._readings(xc[0])

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([(u[0] - u[1] - self._resistance * xc[0]) / self.params["inductance"]])


_INDUCTANCE = _amount("inductance", "電感值", 0.01, "H")
_INITIAL_CURRENT = ParamSpec(
    "initial_current", "初始電流", 0.0, unit="A", description="由 a 到 b 為正"
)


class Inductor(_Coil):
    spec = BlockSpec(
        "labcontrol.electrical.inductor",
        "電感",
        CATEGORY,
        "由兩端的電壓差計算電流的變化；b 不接時接地",
        _ends(direct=False),
        (_CURRENT,),
        (_INDUCTANCE, _INITIAL_CURRENT),
        SampleTime.continuous(),
    )


class SeriesRL(_Coil):
    spec = BlockSpec(
        "labcontrol.electrical.series_rl",
        "串聯的電阻與電感",
        CATEGORY,
        "電阻與電感串聯成一個元件，例如線圈與馬達的繞組；b 不接時接地",
        _ends(direct=False),
        (_CURRENT,),
        (
            _amount("resistance", "電阻值", 1.0, "ohm", zero=True),
            _INDUCTANCE,
            _INITIAL_CURRENT,
            _HEAT,
        ),
        SampleTime.continuous(),
    )


class _Node(Block):
    """輸入流入這一點的電流，輸出對地的電壓。"""

    def prepare(self) -> None:
        self._signs = read_symbols(self, "signs", "+-", minimum=0)

    def _currents(self, *, direct: bool) -> tuple[PortSpec, ...]:
        return tuple(
            PortSpec(f"i{k}", f"電流 {k}", unit="A", feedthrough=direct)
            for k in range(1, len(self.params["signs"]) + 1)
        )

    def port_mark(self, port: str) -> str:
        currents = [p for p in self.input_ports if p.unit == "A"]
        return mark(currents, self.params["signs"], port)

    def _total(self, currents: Signals) -> float:
        """流入的電流總和。"""
        total = 0.0
        for sign, value in zip(self._signs, currents, strict=True):
            total = total + value if sign == "+" else total - value
        return total


def _signs(default: str) -> ParamSpec:
    return ParamSpec(
        "signs",
        "正負號",
        default,
        ParamKind.TEXT,
        tunable=True,
        description="每個電流一個符號，例如 +--：流入填 +，流出填 -；沒有電流輸入時留空",
    )


class Capacitor(_Node):
    spec = BlockSpec(
        "labcontrol.electrical.capacitor",
        "電容",
        CATEGORY,
        "由流入的電流計算電壓，另一端接地",
        (PortSpec("i1", "電流 1", unit="A", feedthrough=False),),
        (_VOLTAGE,),
        (
            _amount("capacitance", "電容值", 1e-4, "F"),
            _signs("+"),
            ParamSpec("initial_voltage", "初始電壓", 0.0, unit="V"),
        ),
        SampleTime.continuous(),
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return self._currents(direct=False)

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.array([self.params["initial_voltage"]]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (xc[0],)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([self._total(u) / self.params["capacitance"]])


class Source(_Node):
    """電池與電源供應器：端電壓隨負載的電流下降，充電時上升。"""

    spec = BlockSpec(
        "labcontrol.electrical.source",
        "有內阻的電源",
        CATEGORY,
        "端電壓 = 沒有負載時的電壓 − 內阻 × 負載電流，另一端接地",
        (PortSpec("i1", "電流 1", unit="A"),),
        (_VOLTAGE,),
        (
            ParamSpec(
                "voltage",
                "沒有負載時的電壓",
                12.0,
                unit="V",
                tunable=True,
                description="電壓由輸入決定時不使用",
            ),
            _amount(
                "resistance",
                "內阻",
                0.1,
                "ohm",
                "0 是理想的電源，電壓不受電流影響",
                zero=True,
            ),
            _signs("-"),
            ParamSpec(
                "external",
                "電壓由輸入決定",
                False,
                ParamKind.BOOLEAN,
                description="多一個輸入，用於會改變的電壓，例如正弦與方波",
            ),
        ),
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        # 沒有內阻時電流不影響電壓，不宣告直接饋通，才不會被當成代數迴路。
        currents = self._currents(direct=self.params["resistance"] > 0)
        if not self.params["external"]:
            return currents
        return PortSpec("e", "沒有負載時的電壓", unit="V"), *currents

    def port_mark(self, port: str) -> str:
        return "E" if port == "e" else super().port_mark(port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        external, resistance = self.params["external"], self.params["resistance"]
        voltage = u[0] if external else self.params["voltage"]
        if resistance > 0:
            voltage = voltage + resistance * self._total(u[1:] if external else u)
        return (np.float64(voltage),)


class HBridge(Block):
    """一個 PWM 週期的平均值，不含切換的漣波。

    任何時刻都有兩個開關和負載串聯（驅動時是對角的兩個，續流時是同一側的兩個），因此壓降固定是
    ``R i``；電源只在驅動的時間供電，平均電流是 ``d i``。電源的功率 ``Vs d i`` 等於輸出的
    ``v i`` 加上損失 ``R i²``。
    """

    outputs_are_readings = True
    spec = BlockSpec(
        "labcontrol.electrical.h_bridge",
        "H 橋",
        CATEGORY,
        "由占空比與電源電壓決定負載的電壓，並計算向電源取用的電流；使用平均值，沒有切換的漣波",
        (
            PortSpec("duty", "占空比", unit="1"),
            PortSpec("supply", "電源電壓", unit="V"),
            PortSpec("i", "負載電流", unit="A"),
        ),
        (
            PortSpec("v", "輸出電壓", unit="V"),
            PortSpec("i_supply", "電源電流", unit="A"),
            PortSpec("limited", "占空比受限", SignalKind.BOOLEAN),
        ),
        (
            _amount(
                "resistance",
                "導通電阻",
                0.1,
                "ohm",
                "電流經過的兩個開關相加；0 是理想的開關",
                zero=True,
            ),
            ParamSpec(
                "maximum",
                "最大占空比",
                1.0,
                unit="1",
                minimum=0.0,
                maximum=1.0,
                exclusive_minimum=True,
                tunable=True,
                description="正反兩個方向相同，超出時停在這個數值",
            ),
            _HEAT,
        ),
    )

    def port_mark(self, port: str) -> str:
        return "受限" if port == "limited" else ""  # 完整的名稱在圖上放不下

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (*self.spec.outputs, _POWER) if self.params["heat"] else self.spec.outputs

    def define_dependencies(self) -> Mapping[str, Sequence[str]]:
        # 電源電流不受電源電壓影響，有內阻的電源才不會形成代數迴路；沒有導通電阻時，負載電流也不影響電壓。
        drop = ("i",) if self.params["resistance"] > 0 else ()
        used = {
            "v": ("duty", "supply", *drop),
            "i_supply": ("duty", "i"),
            "limited": ("duty",),
            "power": ("i",),
        }
        return {p.name: used[p.name] for p in self.define_outputs()}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        duty, supply, current = u
        resistance, maximum = self.params["resistance"], self.params["maximum"]
        voltage = drawn = limited = heat = None
        if duty is not None:
            limited = np.bool_(abs(duty) > maximum)
            used = np.minimum(np.maximum(duty, -maximum), maximum)
            if supply is not None:
                voltage = used * supply
                if resistance > 0:
                    voltage = None if current is None else voltage - resistance * current
            if current is not None:
                drawn = np.float64(used * current)
        if current is not None:
            heat = np.float64(resistance * current * current)
        return (voltage, drawn, limited, heat)[: len(self.output_ports)]

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        maximum = self.params["maximum"]
        return np.array([u[0] - maximum, u[0] + maximum])  # 斜率在此改變


BLOCKS: tuple[type[Block], ...] = (Resistor, Inductor, SeriesRL, Capacitor, Source, HBridge)
