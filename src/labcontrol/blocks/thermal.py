"""熱元件：熱容、熱阻、對流與輻射，以及電熱的加熱器。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。熱容輸入熱流，輸出溫度；熱阻與對流
輸入兩端的溫度，輸出由 a 到 b 的熱流；加熱器輸入比例或電壓，輸出產生的熱流。溫度都是絕對溫度。參數的
預設值不是特定產品的規格。
"""

from __future__ import annotations

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError, SignalKind
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime
from labcontrol.core.units import Temperature

CATEGORY = "流體與熱"
STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m²·K⁴)，CODATA 2018

_HEAT = PortSpec("q", "熱流", unit="W")


def _amount(
    name: str,
    label: str,
    default: float,
    unit: str,
    description: str = "",
    *,
    zero: bool = False,
    maximum: float | None = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        unit=unit,
        minimum=0.0,
        maximum=maximum,
        exclusive_minimum=not zero,
        tunable=True,
        description=description,
    )


def _temperature(name: str, label: str) -> PortSpec:
    return PortSpec(name, label, unit="K", temperature=Temperature.ABSOLUTE)


class HeatCapacity(Block):
    """整個物體的溫度相同。溫度只由狀態決定，熱阻接回來才不會形成代數迴路。"""

    spec = BlockSpec(
        "labcontrol.thermal.capacity",
        "熱容",
        CATEGORY,
        "由流入的熱流計算物體的溫度；整個物體的溫度相同",
        (PortSpec("q1", "熱流 1", unit="W", feedthrough=False),),
        (_temperature("t", "溫度"),),
        (
            ParamSpec(
                "sizing",
                "大小的表示方式",
                "total",
                ParamKind.CHOICE,
                choices={"total": "整個物體的熱容", "mass": "質量與比熱"},
            ),
            _amount("capacity", "熱容值", 500.0, "J/K", "以整個物體的熱容表示時使用"),
            _amount("mass", "質量", 0.5, "kg", "以質量與比熱表示時使用"),
            _amount(
                "specific_heat",
                "比熱",
                900.0,
                "J/(kg*K)",
                "預設約是鋁；水約 4180。以質量與比熱表示時使用",
            ),
            ParamSpec(
                "signs",
                "正負號",
                "+-",
                ParamKind.TEXT,
                tunable=True,
                description="每個熱流一個符號，例如 +--：流入填 +，流出填 -；沒有熱流輸入時留空",
            ),
            ParamSpec(
                "initial_temperature",
                "初始溫度",
                293.15,
                unit="K",
                minimum=0.0,
                exclusive_minimum=True,
                temperature=Temperature.ABSOLUTE,
                description="可以輸入 20 degC；只填數字時單位是 K",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        total = p["sizing"] == "total"
        self._capacity = p["capacity"] if total else p["mass"] * p["specific_heat"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return tuple(
            PortSpec(f"q{k}", f"熱流 {k}", unit="W", feedthrough=False)
            for k in range(1, len(self.params["signs"]) + 1)
        )

    def port_mark(self, port: str) -> str:
        return mark(self.input_ports, self.params["signs"], port)

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.array([self.params["initial_temperature"]]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (xc[0],)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        total = 0.0
        for sign, value in zip(self._signs, u, strict=True):
            total = total + value if sign == "+" else total - value
        return np.array([total / self._capacity])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 只檢查主要時間步；求解器在步長中間的試算可能暫時超出範圍。
        if xc[0] < 0:
            raise SignalError(
                "溫度低於絕對零度，流出的熱比物體擁有的多",
                fix="固定的吸熱改用熱阻或對流計算；確認正負號與熱容的單位，或縮小步長",
                block=self.name,
            )
        return xc


class _Link(Block):
    """接在兩點之間，沒有狀態，輸出由 a 到 b 的熱流。"""

    outputs_are_readings = True

    def port_mark(self, port: str) -> str:
        return port if port in ("a", "b", "h") else ""

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        for port, value in zip("ab", u[:2], strict=True):
            if value < 0:
                raise SignalError(
                    f"溫度是 {value:g} K，低於絕對零度",
                    fix="溫度的來源須填寫單位，例如 -5 degC；只填 -5 時單位是 K",
                    block=self.name,
                    port=port,
                )
        return xd


class ThermalResistance(_Link):
    spec = BlockSpec(
        "labcontrol.thermal.resistance",
        "熱阻",
        CATEGORY,
        "由兩端的溫度差計算傳導的熱流",
        (_temperature("a", "a 的溫度"), _temperature("b", "b 的溫度")),
        (_HEAT,),
        (
            ParamSpec(
                "sizing",
                "大小的表示方式",
                "total",
                ParamKind.CHOICE,
                choices={"total": "熱阻值", "plate": "平板的尺寸與熱傳導係數"},
            ),
            _amount("resistance", "熱阻值", 1.0, "K/W", "以熱阻值表示時使用"),
            _amount("thickness", "厚度", 0.01, "m", "熱流方向的長度；以平板表示時使用"),
            _amount("area", "截面積", 0.01, "m**2", "和熱流垂直的面積；以平板表示時使用"),
            _amount(
                "conductivity",
                "熱傳導係數",
                0.2,
                "W/(m*K)",
                "預設約是塑膠；以平板表示時使用",
            ),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        if p["sizing"] == "total":
            self._resistance = p["resistance"]
        else:
            self._resistance = p["thickness"] / (p["conductivity"] * p["area"])

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.float64((u[0] - u[1]) / self._resistance),)


class Convection(_Link):
    """輻射的對象假設和流體的溫度相同，而且遠大於這個表面。"""

    spec = BlockSpec(
        "labcontrol.thermal.convection",
        "對流與輻射",
        CATEGORY,
        "由表面與流體的溫度差計算散熱，可以加上輻射",
        (_temperature("a", "a 的溫度（表面）"), _temperature("b", "b 的溫度（流體）")),
        (_HEAT,),
        (
            _amount(
                "coefficient",
                "對流係數",
                10.0,
                "W/(m**2*K)",
                "靜止的空氣約 2 到 25；對流係數由輸入決定時不使用",
                zero=True,
            ),
            _amount("area", "表面積", 0.01, "m**2", "接觸流體的面積"),
            _amount(
                "emissivity",
                "放射率",
                0.0,
                "1",
                "0 是不計算輻射；塗漆與塑膠約 0.9，光亮的金屬約 0.1 以下",
                zero=True,
                maximum=1.0,
            ),
            ParamSpec(
                "external",
                "對流係數由輸入決定",
                False,
                ParamKind.BOOLEAN,
                description="多一個輸入，用於風扇等會改變的對流",
            ),
        ),
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        if not self.params["external"]:
            return self.spec.inputs
        return *self.spec.inputs, PortSpec("h", "對流係數", unit="W/(m**2*K)")

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p, (a, b) = self.params, u[:2]
        flux = (u[2] if p["external"] else p["coefficient"]) * (a - b)
        if p["emissivity"] > 0:
            # 因式分解後，兩個溫度接近時不會因相減失去有效位數。
            flux += p["emissivity"] * STEFAN_BOLTZMANN * (a * a + b * b) * (a + b) * (a - b)
        return (np.float64(p["area"] * flux),)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if self.params["external"] and u[2] < 0:
            raise SignalError(
                f"對流係數是 {u[2]:g} W/(m²·K)，不可小於 0，否則熱會由低溫流向高溫",
                fix="檢查對流係數的來源，或以「飽和」限制下限",
                block=self.name,
                port="h",
            )
        return super().update(t, u, xc, xd)


class Heater(Block):
    """電阻值固定的加熱器，電能全部變成熱。

    以比例控制時是一個週期的平均值：導通的時間成正比，功率也成正比。以電壓驅動時功率和電壓的平方
    成正比，因此兩者不能互換。
    """

    outputs_are_readings = True
    spec = BlockSpec(
        "labcontrol.thermal.heater",
        "加熱器",
        CATEGORY,
        "由導通的比例或電壓計算電熱的功率與電流",
        (PortSpec("drive", "導通比例", unit="1"),),
        (
            _HEAT,
            PortSpec("i", "電流", unit="A"),
            PortSpec("limited", "比例受限", SignalKind.BOOLEAN),
        ),
        (
            ParamSpec(
                "mode",
                "驅動方式",
                "ratio",
                ParamKind.CHOICE,
                choices={"ratio": "導通比例（開關或 PWM）", "voltage": "電壓"},
            ),
            _amount("rated_power", "額定功率", 50.0, "W", "額定電壓時的功率"),
            _amount("rated_voltage", "額定電壓", 12.0, "V", "交流電使用有效值"),
        ),
    )

    def prepare(self) -> None:
        self._ratio = self.params["mode"] == "ratio"

    def define_inputs(self) -> tuple[PortSpec, ...]:
        if self.params["mode"] == "ratio":
            return self.spec.inputs
        return (PortSpec("drive", "電壓", unit="V"),)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return self.spec.outputs if self.params["mode"] == "ratio" else self.spec.outputs[:2]

    def port_mark(self, port: str) -> str:
        if port == "drive":
            return "比例" if self.params["mode"] == "ratio" else "V"
        return "受限" if port == "limited" else port

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        power, rated = self.params["rated_power"], self.params["rated_voltage"]
        if self._ratio:
            heat = min(max(u[0], 0.0), 1.0) * power
            return np.float64(heat), np.float64(heat / rated), np.bool_(not 0 <= u[0] <= 1)
        current = u[0] * power / rated**2
        return np.float64(u[0] * current), np.float64(current)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 比例超出範圍時，斜率在此改變。
        return np.array([u[0], u[0] - 1.0]) if self._ratio else np.empty(0)


BLOCKS: tuple[type[Block], ...] = (HeatCapacity, ThermalResistance, Convection, Heater)
