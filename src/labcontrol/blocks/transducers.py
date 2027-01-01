"""輸出電壓或電流的感測器，以及把電壓或電流換算回物理量的模組。

線性傳送器用於壓力、流量、溫度等輸出和量測值成正比的感測器；荷重元與電阻溫度計另有自己的公式。
只計算理想的關係，誤差、雜訊與取樣由「感測器特性」加上。預設值不是特定產品的規格。
"""

from __future__ import annotations

import math

import numpy as np

from labcontrol.core.block import Block, Signals, Units
from labcontrol.core.signals import SignalKind
from labcontrol.core.signalunits import agree, levels
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec
from labcontrol.core.units import Temperature

_CATEGORY = "感測與致動"
# 訊號剛好停在上下限時，不因捨入誤差而被當成超出；以量程的比例表示，單精度也適用。
SPAN_TOLERANCE = 1e-6
_OUTSIDE = PortSpec("outside", "超出範圍", SignalKind.BOOLEAN)


def _real(
    name: str, label: str, default: float, unit: str | None, description: str = "", **more: object
) -> ParamSpec:
    return ParamSpec(name, label, default, unit=unit, tunable=True, description=description, **more)


def _clip(value: float, low: float, high: float) -> np.float64:
    return np.float64(np.minimum(np.maximum(value, low), high))


# --- 輸出和量測值成正比的感測器 ---


def _line(*, reading: bool) -> tuple[ParamSpec, ...]:
    """傳送器與換算使用相同的參數，兩邊填得相同時互為反函數。"""
    what = "換算後的數值" if reading else "輸出"
    return (
        _real(
            "low",
            "量程起點",
            0.0,
            None,
            "對應到訊號起點的物理量，例如 0 bar、-50 degC",
            temperature=Temperature.ABSOLUTE,
        ),
        _real(
            "high",
            "量程終點",
            1.0,
            None,
            "對應到訊號終點的物理量，例如 10 bar、150 degC",
            temperature=Temperature.ABSOLUTE,
        ),
        ParamSpec(
            "signal",
            "訊號",
            "voltage",
            ParamKind.CHOICE,
            choices={"voltage": "電壓", "current": "電流"},
        ),
        _real("voltage_low", "電壓起點", 0.0, "V", "訊號是電壓時使用"),
        _real("voltage_high", "電壓終點", 5.0, "V", "訊號是電壓時使用"),
        _real("current_low", "電流起點", 0.004, "A", "訊號是電流時使用"),
        _real("current_high", "電流終點", 0.02, "A", "訊號是電流時使用"),
        _real(
            "under",
            "起點以外的餘裕",
            0.0,
            "1",
            f"{what}可以低於起點多少，以量程的比例表示",
            minimum=0.0,
            maximum=1.0,
        ),
        _real(
            "over",
            "終點以外的餘裕",
            0.0,
            "1",
            f"{what}可以超過終點多少，以量程的比例表示",
            minimum=0.0,
            maximum=1.0,
        ),
    )


class _Linear(Block):
    """以「量程的比例」表示位置：起點是 0，終點是 1。終點可以小於起點（反向輸出）。"""

    def prepare(self) -> None:
        p = self.params
        kind = p["signal"]
        self._physical = p["low"], p["high"]
        self._electrical = p[f"{kind}_low"], p[f"{kind}_high"]
        self._bounds = -p["under"], 1.0 + p["over"]
        name = {"voltage": "電壓", "current": "電流"}[kind]
        for label, (start, end) in (("量程", self._physical), (name, self._electrical)):
            if start == end or not math.isfinite(end - start):
                raise ParameterError(
                    f"參數「{label}起點」{start:g} 和「{label}終點」{end:g} 不能換算",
                    fix="讓起點和終點不同，並確認單位",
                    block=self.name,
                )

    def _signal(self, name: str, label: str) -> PortSpec:
        unit = "V" if self.params["signal"] == "voltage" else "A"
        return PortSpec(name, label, unit=unit)

    def _place(self, value: float, ends: tuple[float, float]) -> float:
        return (value - ends[0]) / (ends[1] - ends[0])

    def _value(self, place: float, ends: tuple[float, float]) -> np.float64:
        return np.float64(ends[0] + _clip(place, *self._bounds) * (ends[1] - ends[0]))


class Transmitter(_Linear):
    spec = BlockSpec(
        "labcontrol.sensors.transmitter",
        "線性傳送器",
        _CATEGORY,
        "把壓力、流量、溫度等物理量換成成正比的電壓或電流，超出量程時停在上下限",
        (PortSpec("u", "物理量"),),
        (PortSpec("y", "訊號", unit="V"),),
        _line(reading=False),
    )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (self._signal("y", "訊號"),)

    def infer_units(self, u: Units, p: Units) -> Units:
        agree(u["u"], levels(self.spec, p, "low", "high"))
        return {}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._value(self._place(u[0], self._physical), self._electrical),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._place(u[0], self._physical) - np.array(self._bounds)


class AnalogScaling(_Linear):
    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.analog_scaling",
        "類比換算",
        _CATEGORY,
        "把讀到的電壓或電流換算成物理量，並指出訊號是否超出範圍，例如斷線",
        (PortSpec("u", "訊號", unit="V"),),
        (PortSpec("y", "物理量"), _OUTSIDE),
        _line(reading=True),
    )

    def port_mark(self, port: str) -> str:
        return "超出" if port == "outside" else ""  # 完整的名稱在圖上放不下

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (self._signal("u", "訊號"),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": levels(self.spec, p, "low", "high")}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        place = self._place(u[0], self._electrical)
        low, high = self._bounds
        outside = place < low - SPAN_TOLERANCE or place > high + SPAN_TOLERANCE
        return self._value(place, self._physical), np.bool_(outside)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        low, high = self._bounds
        ends = np.array([low, high, low - SPAN_TOLERANCE, high + SPAN_TOLERANCE])
        return self._place(u[0], self._electrical) - ends


# --- 荷重元 ---


class LoadCell(Block):
    """惠斯登電橋的輸出和激勵電壓成正比，再經過儀表放大器。"""

    spec = BlockSpec(
        "labcontrol.sensors.load_cell",
        "荷重元",
        _CATEGORY,
        "把力換成電橋的電壓並放大，超出放大器的範圍時停在上下限",
        (PortSpec("f", "力", unit="N"),),
        (PortSpec("v", "電壓", unit="V"),),
        (
            _real(
                "capacity",
                "額定荷重",
                50.0,
                "N",
                "可以輸入 5 kgf；kg 是質量，不能使用",
                minimum=0.0,
                exclusive_minimum=True,
            ),
            _real(
                "sensitivity",
                "靈敏度",
                2e-3,
                "1",
                "額定荷重時，電橋的輸出除以激勵電壓，例如 2 mV/V；受力方向相反時填負值",
            ),
            _real(
                "zero",
                "零點輸出",
                0.0,
                "1",
                "沒有受力時，電橋的輸出除以激勵電壓，例如 0.02 mV/V",
            ),
            _real("excitation", "激勵電壓", 5.0, "V", minimum=0.0, exclusive_minimum=True),
            _real("gain", "放大倍率", 400.0, "1", "填 1 表示直接輸出電橋的電壓"),
            _real("reference", "參考電壓", 0.0, "V", "電橋輸出是 0 時，放大器的輸出"),
            _real("lower", "輸出下限", 0.0, "V", "放大器能輸出的最低電壓"),
            _real("upper", "輸出上限", 5.0, "V", "放大器能輸出的最高電壓"),
        ),
    )

    def prepare(self) -> None:
        p = self.params
        if p["lower"] >= p["upper"]:
            raise ParameterError(
                f"參數「輸出下限」{p['lower']:g} V 沒有小於「輸出上限」{p['upper']:g} V",
                fix="讓輸出下限小於輸出上限",
                block=self.name,
            )

    def _amplified(self, force: float) -> float:
        p = self.params
        bridge = p["excitation"] * (p["zero"] + p["sensitivity"] * force / p["capacity"])
        return p["reference"] + p["gain"] * bridge

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (_clip(self._amplified(u[0]), self.params["lower"], self.params["upper"]),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._amplified(u[0]) - np.array([self.params["lower"], self.params["upper"]])


# --- 電阻隨溫度改變的感測器 ---

_ICE = 273.15
# IEC 60751 的白金電阻係數，溫度以 °C 計算；C 只用於 0 °C 以下。
_PT_A, _PT_B, _PT_C = 3.9083e-3, -5.775e-7, -4.183e-12
_PT_RANGE = _ICE - 200.0, _ICE + 850.0


def _platinum(celsius: float) -> float:
    """電阻和 0 °C 時的比值。"""
    ratio = 1.0 + celsius * (_PT_A + _PT_B * celsius)
    if celsius < 0:
        ratio += _PT_C * (celsius - 100.0) * celsius**3
    return ratio


def _platinum_celsius(ratio: float) -> float:
    x = (-_PT_A + math.sqrt(_PT_A * _PT_A - 4 * _PT_B * (1.0 - ratio))) / (2 * _PT_B)
    if ratio < 1:  # 0 °C 以下是四次式，以二次式的解為起點，用牛頓法修正
        for _ in range(5):
            slope = _PT_A + 2 * _PT_B * x + _PT_C * (4 * x - 300.0) * x * x
            x -= (_platinum(x) - ratio) / slope
    return x


def _thermometer() -> tuple[ParamSpec, ...]:
    """感測與換算使用相同的參數，兩邊填得相同時互為反函數。"""
    temperature = {"temperature": Temperature.ABSOLUTE, "exclusive_minimum": True}
    positive = {"minimum": 0.0, "exclusive_minimum": True}
    steinhart = "以 A、B、C 係數表示時使用；電阻以 Ω 計算"
    return (
        ParamSpec(
            "element",
            "元件",
            "beta",
            ParamKind.CHOICE,
            choices={
                "beta": "熱敏電阻，以 B 值表示",
                "steinhart": "熱敏電阻，以 A、B、C 係數表示",
                "platinum": "白金電阻，例如 Pt100",
            },
        ),
        _real(
            "resistance",
            "標稱電阻",
            1e4,
            "ohm",
            "熱敏電阻是參考溫度時的電阻，白金電阻是 0 °C 時的電阻；以係數表示時不使用",
            **positive,
        ),
        _real(
            "reference_temperature",
            "參考溫度",
            298.15,
            "K",
            "以 B 值表示時使用，通常是 25 degC；只填數字時單位是 K",
            **temperature,
        ),
        _real(
            "beta",
            "B 值",
            3950.0,
            "K",
            "以 B 值表示時使用",
            temperature=Temperature.DIFFERENCE,
            **positive,
        ),
        _real("a", "係數 A", 1.129148e-3, "1/K", steinhart),
        _real("b", "係數 B", 2.34125e-4, "1/K", steinhart, **positive),
        _real("c", "係數 C", 8.76741e-8, "1/K", steinhart, minimum=0.0),
        _real("series", "分壓電阻", 1e4, "ohm", "和感測器串聯的固定電阻", **positive),
        _real("supply", "分壓的電源電壓", 5.0, "V", **positive),
        ParamSpec(
            "position",
            "感測器的位置",
            "ground",
            ParamKind.CHOICE,
            choices={"ground": "接地的一側", "supply": "接電源的一側"},
            description="輸出是兩個電阻中間的電壓",
        ),
        _real(
            "lower",
            "溫度下限",
            233.15,
            "K",
            "可以使用的最低溫度，超出時停在下限；只填數字時單位是 K",
            **temperature,
        ),
        _real(
            "upper",
            "溫度上限",
            398.15,
            "K",
            "可以使用的最高溫度，超出時停在上限；只填數字時單位是 K",
            **temperature,
        ),
    )


class _Divider(Block):
    """感測器和固定電阻分壓。電阻隨溫度單調改變，因此電壓也是單調的。"""

    def prepare(self) -> None:
        p = self.params
        lower, upper = p["lower"], p["upper"]
        if lower >= upper:
            raise ParameterError(
                f"參數「溫度下限」{lower:g} K 沒有小於「溫度上限」{upper:g} K",
                fix="讓溫度下限小於溫度上限",
                block=self.name,
            )
        if p["element"] == "platinum" and (lower < _PT_RANGE[0] or upper > _PT_RANGE[1]):
            raise ParameterError(
                f"溫度範圍 {lower:g} 到 {upper:g} K 超出白金電阻公式的範圍",
                fix="讓溫度上下限在 -200 到 850 °C 以內",
                block=self.name,
            )
        try:
            ends = [self._voltage(self._resistance(x)) for x in (lower, upper)]
        except OverflowError:
            ends = [math.nan]
        # 電阻太大或太小時，電壓不再隨溫度改變，不能換算回溫度。
        if not (min(ends) > 0 and max(ends) < p["supply"] and min(ends) < max(ends)):
            raise ParameterError(
                "在溫度上下限時，感測器的電阻太大或太小，不能計算分壓",
                fix="縮小溫度上下限的範圍，並確認電阻、B 值或係數的單位",
                block=self.name,
            )
        self._ends = min(ends), max(ends)

    def _resistance(self, kelvin: float) -> float:
        p = self.params
        if p["element"] == "platinum":
            return p["resistance"] * _platinum(kelvin - _ICE)
        if p["element"] == "beta":
            change = p["beta"] * (1 / kelvin - 1 / p["reference_temperature"])
            return p["resistance"] * math.exp(change)
        # 1/T = A + B x + C x³，x = ln R；B > 0、C ≥ 0 時只有一個實根。
        rest = (1 / kelvin - p["a"]) / p["b"]
        cubic = p["c"] / p["b"]
        if not cubic:
            return math.exp(rest)
        size = 2 / math.sqrt(3 * cubic)
        return math.exp(size * math.sinh(math.asinh(3 * rest / size) / 3))

    def _temperature(self, resistance: float) -> float:
        p = self.params
        if p["element"] == "platinum":
            return _ICE + _platinum_celsius(resistance / p["resistance"])
        if p["element"] == "beta":
            change = math.log(resistance / p["resistance"]) / p["beta"]
            return 1 / (1 / p["reference_temperature"] + change)
        x = math.log(resistance)
        return 1 / (p["a"] + x * (p["b"] + p["c"] * x * x))

    def _voltage(self, resistance: float) -> float:
        p = self.params
        part = resistance if p["position"] == "ground" else p["series"]
        return p["supply"] * (part / (resistance + p["series"]))


class ResistanceThermometer(_Divider):
    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.resistance_thermometer",
        "電阻溫度計",
        _CATEGORY,
        "熱敏電阻或白金電阻和固定電阻分壓，由溫度計算電壓",
        (PortSpec("t", "溫度", unit="K", temperature=Temperature.ABSOLUTE),),
        (PortSpec("v", "電壓", unit="V"), PortSpec("r", "電阻", unit="ohm")),
        _thermometer(),
    )

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        resistance = self._resistance(float(_clip(u[0], p["lower"], p["upper"])))
        return np.float64(self._voltage(resistance)), np.float64(resistance)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return u[0] - np.array([self.params["lower"], self.params["upper"]])


class ThermometerReading(_Divider):
    outputs_are_readings = True

    spec = BlockSpec(
        "labcontrol.sensors.thermometer_reading",
        "測溫換算",
        _CATEGORY,
        "由熱敏電阻或白金電阻的分壓換算溫度，並指出是否超出範圍，例如斷線或短路",
        (PortSpec("v", "電壓", unit="V"),),
        (PortSpec("t", "溫度", unit="K", temperature=Temperature.ABSOLUTE), _OUTSIDE),
        _thermometer(),
    )

    def port_mark(self, port: str) -> str:
        return "超出" if port == "outside" else ""

    def prepare(self) -> None:
        super().prepare()
        low, high = self._ends
        self._margin = SPAN_TOLERANCE * (high - low)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        low, high = self._ends
        outside = u[0] < low - self._margin or u[0] > high + self._margin
        ratio = float(_clip(u[0], low, high)) / p["supply"]
        if p["position"] == "supply":
            ratio = 1 - ratio
        kelvin = self._temperature(p["series"] * ratio / (1 - ratio))
        return _clip(kelvin, p["lower"], p["upper"]), np.bool_(outside)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        low, high = self._ends
        return u[0] - np.array([low, high, low - self._margin, high + self._margin])


BLOCKS: tuple[type[Block], ...] = (
    Transmitter,
    AnalogScaling,
    LoadCell,
    ResistanceThermometer,
    ThermometerReading,
)
