"""訊號處理模組：濾波器、二階區段濾波器、FIR 濾波器、移動平均、RMS、峰值。

都在取樣時刻計算，向量與矩陣的每個元素各自計算。濾波器的係數由 ``analysis/filters.py`` 設計，
``add_filter`` 把設計的結果加入模型。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.blocks.discrete import TIMING, Sampled
from labcontrol.core.block import Block, BlockState, InitContext, Signals, Units
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.signals import Shape
from labcontrol.core.signalunits import difference, multiply
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec, SampleTime

if TYPE_CHECKING:
    from labcontrol.analysis.filters import Filter

# analysis/filters.py 會載入 scipy.signal，約需 0.5 秒，因此使用濾波器時才載入。
# 以下的上限與名稱和它相同，由 test_signal_processing.py 確認。
MAX_ORDER = 20
MAX_TAPS = 10_001
MAX_WINDOW = 10_000
MAX_SECTIONS = 50
_STABLE = 1e-12  # 極點的大小必須比 1 小這麼多，和 analysis/filters.py 相同
_PERIOD_MISMATCH = 1e-3

_BANDS = {"lowpass": "低通", "highpass": "高通", "bandpass": "帶通", "bandstop": "帶拒"}
_FAMILIES = {"butterworth": "Butterworth", "chebyshev": "Chebyshev", "bessel": "Bessel"}
_INITIAL = ParamSpec(
    "initial",
    "起始狀態",
    "hold",
    ParamKind.CHOICE,
    choices={"hold": "視為先前一直是第一筆的值", "zero": "由 0 開始"},
)
_COUNT = ParamSpec(
    "count",
    "筆數",
    10,
    ParamKind.INTEGER,
    minimum=1,
    maximum=MAX_WINDOW,
    description="計算最近幾筆，包含目前這一筆；時間長度是筆數 × 取樣週期",
)


def _spec(name: str, label: str, description: str, *params: ParamSpec) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.signal.{name}",
        label,
        "訊號處理",
        description,
        (PortSpec("u", "輸入", shape=None),),
        (PortSpec("y", "輸出", shape=None),),
        (*params, *TIMING),
        SampleTime.discrete("0.1"),
    )


class _Elementwise(Sampled):
    """輸入可以是任何維度。``_shape`` 是輸入的維度，``_size`` 是元素的個數。"""

    _shape: Shape
    _size: int

    def _measure(self, context: InitContext) -> None:
        (self._shape,) = context.input_shapes
        self._size = int(np.prod(self._shape, dtype=int))

    def _shaped(self, y: np.ndarray) -> Signals:
        return (y.reshape(self._shape)[()],)


# --- 濾波器 ---


class _Cascade(_Elementwise):
    """二階區段依序串接。子類別在 ``prepare`` 呼叫 ``_set_sections``。

    離散狀態的第一個元素表示是否已經開始，其餘是（狀態, 元素）的矩陣：濾波器的輸入與各區段的輸出，
    各記住前一筆與前兩筆。這些值的意義不隨係數改變，因此執行中調整係數時，輸出不會突然跳動。
    全部的區段合併成一組矩陣，每一步只需要乘一次。
    """

    def _set_sections(self, sections: np.ndarray) -> None:
        """每一列是 b0 b1 b2 a0 a1 a2，a0 是 1。``sections`` 另供產生控制板的程式使用。"""
        self.sections = sections
        size = 2 * len(sections) + 2
        unit = np.eye(size)
        a, b, steady = np.zeros((size, size)), np.zeros(size), np.ones(size)
        # 目前這個區段的輸入 = row · x + direct × u；輸入一直是 1 時，它的值是 level。
        row, direct, level = np.zeros(size), 1.0, 1.0
        a[1], b[0] = unit[0], 1.0
        for i, (b0, b1, b2, _, a1, a2) in enumerate(sections):
            old, new = 2 * i, 2 * i + 2
            row = b0 * row + b1 * unit[old] + b2 * unit[old + 1] - a1 * unit[new] - a2 * unit[new + 1]
            direct *= b0
            level *= (b0 + b1 + b2) / (1 + a1 + a2)
            a[new], a[new + 1], b[new] = row, unit[new], direct
            steady[new : new + 2] = level
        self._a, self._b, self._c, self._d, self._steady = a, b, row, direct, steady
        self._hold = self.params["initial"] == "hold"

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", shape=None, feedthrough=self._hold or bool(self._d)),)

    def initialize(self, context: InitContext) -> BlockState:
        self._measure(context)
        return BlockState(discrete=np.zeros(1 + len(self._a) * self._size))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 1  # 是否已經開始

    def _state(self, u: Any, xd: np.ndarray) -> np.ndarray:
        if self._hold and not xd[0]:
            return np.outer(self._steady, u)
        return xd[1:].reshape(-1, self._size)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = np.dot(self._c, self._state(u[0], xd))
        return self._shaped(y + self._d * np.ravel(u[0]) if self._d else y)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        x = np.dot(self._a, self._state(u[0], xd)) + np.outer(self._b, u[0])
        return np.concatenate(([1.0], x.ravel()))


class DesignedFilter(_Cascade):
    """由截止頻率與階數設計的 IIR 濾波器。"""

    spec = _spec(
        "filter",
        "濾波器",
        "保留或移除某個範圍的頻率，由截止頻率與階數設計",
        ParamSpec("band", "頻帶", "lowpass", ParamKind.CHOICE, choices=_BANDS),
        ParamSpec("family", "種類", "butterworth", ParamKind.CHOICE, choices=_FAMILIES),
        ParamSpec("order", "階數", 2, ParamKind.INTEGER, minimum=1, maximum=MAX_ORDER),
        ParamSpec(
            "cutoff",
            "截止頻率",
            1.0,
            unit="Hz",
            minimum=0.0,
            exclusive_minimum=True,
            tunable=True,
            description="必須低於取樣頻率的一半；帶通與帶拒時是較低的一個",
        ),
        ParamSpec(
            "upper",
            "上截止頻率",
            2.0,
            unit="Hz",
            minimum=0.0,
            exclusive_minimum=True,
            tunable=True,
            description="只用於帶通與帶拒，必須高於截止頻率",
        ),
        ParamSpec(
            "ripple",
            "漣波",
            1.0,
            minimum=0.001,
            maximum=12.0,
            description="通帶的起伏（dB），只用於 Chebyshev",
        ),
        _INITIAL,
    )

    def prepare(self) -> None:
        from labcontrol.analysis.filters import Band, Family, design_iir

        p = self.params
        band, family = Band[p["band"].upper()], Family[p["family"].upper()]
        two = band in (Band.BANDPASS, Band.BANDSTOP)
        try:
            self.design = design_iir(
                band,
                (p["cutoff"], p["upper"]) if two else p["cutoff"],
                1 / p["period"],
                p["order"],
                family=family,
                ripple=p["ripple"] if family is Family.CHEBYSHEV else None,
            )
        except LabControlError as error:
            raise ParameterError(error.reason, fix=error.fix, block=self.name) from error
        # 設計的結果把全部的倍率放在第一個區段，調整截止頻率時，區段之間的訊號大小會改變。
        # 改為讓每個區段在通帶中的一個頻率倍率都是 1，剩下的倍率放在最後一個區段。
        assert self.design.sections is not None
        sections = self.design.sections.copy()
        edges = 2 * np.pi * np.array(self.design.edges) * p["period"]
        w = {"highpass": np.pi, "bandpass": np.sqrt(edges.prod())}.get(p["band"], 0.0)
        z = np.exp(-1j * w * np.arange(3))
        gains = np.abs(sections[:, :3] @ z / (sections[:, 3:] @ z))
        sections[:, :3] /= gains[:, None]
        sections[-1, :3] *= gains.prod()
        self._set_sections(sections)

    def infer_units(self, u: Units, p: Units) -> Units:
        # 高通與帶通去除了固定的部分，溫度因此變成溫差。
        keeps = self.params["band"] in ("lowpass", "bandstop")
        return {"y": u["u"] if keeps else difference(u["u"])}


class SectionFilter(_Cascade):
    """直接填入二階區段的係數。"""

    spec = _spec(
        "sections",
        "二階區段濾波器",
        "由已有的係數計算，每一列是一個二階以下的區段，依序串接",
        ParamSpec(
            "sections",
            "區段",
            [[0.2, 0.0, 0.0, 1.0, -0.8, 0.0]],
            ParamKind.ARRAY,
            ndim=(2,),
            description="每一列依序是 b0 b1 b2 a0 a1 a2，由 z 的 0 次方排到負次方",
        ),
        _INITIAL,
    )

    def prepare(self) -> None:
        sections = self.params["sections"]
        if sections.shape[1] != 6 or not 1 <= len(sections) <= MAX_SECTIONS:
            rows, columns = sections.shape
            raise ParameterError(
                f"參數「區段」是 {rows}×{columns} 的矩陣，必須有 6 欄與 1 到 {MAX_SECTIONS} 列",
                fix="每一列填入 b0 b1 b2 a0 a1 a2；一階的區段在 b2 與 a2 填 0",
                block=self.name,
            )
        for number, row in enumerate(sections, 1):
            where = f"參數「區段」的第 {number} 列"
            if row[3] == 0:
                raise ParameterError(
                    f"{where} a0 是 0，不能計算目前的輸出", fix="改填不為 0 的 a0", block=self.name
                )
            with np.errstate(all="ignore"):
                scaled = row / row[3]
            if not np.isfinite(scaled).all():
                raise ParameterError(
                    f"{where}的係數相差太大，無法計算", fix="檢查 a0", block=self.name
                )
            radius = float(np.abs(np.roots(scaled[3:])).max(initial=0.0))
            if radius >= 1 - _STABLE:
                raise ParameterError(
                    f"{where}不穩定：最大的極點大小是 {radius:.6g}，必須小於 1",
                    fix="確認 a1 與 a2 的正負號；需要積分等不穩定的系統時，改用離散轉移函數",
                    block=self.name,
                )
        self._set_sections(sections / sections[:, 3:4])


class _Window(_Elementwise):
    """記住先前的輸入。離散狀態是已有的筆數，以及由舊到新的（筆, 元素）矩陣。"""

    _length: int  # 需要記住的筆數

    def initialize(self, context: InitContext) -> BlockState:
        self._measure(context)
        return BlockState(discrete=np.zeros(1 + self._length * self._size))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 1  # 已有的筆數

    def _window(self, u: Any, xd: np.ndarray) -> np.ndarray:
        """已有的資料，最後一列是目前的輸入。"""
        past = xd[1:].reshape(self._length, self._size)
        return np.concatenate((past[self._length - int(xd[0]) :], np.reshape(u, (1, -1))))

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        known = min(xd[0] + 1, self._length)
        return np.concatenate(([known], xd[1 + self._size :], np.ravel(u[0])))[: xd.size]


class FirFilter(_Window):
    """輸出是最近幾筆輸入的加權和。"""

    spec = _spec(
        "fir",
        "FIR 濾波器",
        "輸出是最近幾筆輸入乘上係數的總和",
        ParamSpec(
            "coefficients",
            "係數",
            [0.25, 0.5, 0.25],
            ParamKind.ARRAY,
            description="第一個乘上目前的輸入，第二個乘上前一筆，依此類推",
        ),
        _INITIAL,
    )

    def prepare(self) -> None:
        coefficients = self.params["coefficients"]
        if not 1 <= coefficients.size <= MAX_TAPS:
            raise ParameterError(
                f"參數「係數」有 {coefficients.size} 個，必須是 1 到 {MAX_TAPS:,} 個",
                fix="減少點數，或改用濾波器模組",
                block=self.name,
            )
        self._length = coefficients.size - 1
        self._now, self._past = coefficients[0], coefficients[:0:-1]
        # 累計的係數：第 i 個是比「已有 i 筆」更早的輸入的係數總和。
        self._before = np.append(np.cumsum(self._past)[::-1], 0.0)
        self._hold = self.params["initial"] == "hold"

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", shape=None, feedthrough=self._hold or bool(self._now)),)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        past = xd[1:].reshape(self._length, self._size)
        y = np.dot(self._past, past)
        if self._now:
            y = y + self._now * np.ravel(u[0])
        known = int(xd[0])
        if self._hold and known < self._length:  # 開始之前視為第一筆的值
            first = past[self._length - known] if known else np.ravel(u[0])
            y = y + self._before[known] * first
        return self._shaped(y)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": multiply((p["coefficients"], 1), (u["u"], 1))}


# --- 最近幾筆的統計 ---


class _Statistic(_Window):
    def prepare(self) -> None:
        self._length = self.params["count"] - 1

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": u["u"]}


class MovingAverage(_Statistic):
    """最近幾筆的平均。"""

    spec = _spec("moving_average", "移動平均", "最近幾筆輸入的平均值", _COUNT)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._shaped(self._window(u[0], xd).mean(axis=0))


class Rms(_Statistic):
    """最近幾筆的均方根。"""

    spec = _spec(
        "rms",
        "RMS",
        "最近幾筆輸入的均方根",
        _COUNT,
        ParamSpec(
            "remove_mean",
            "先減去平均值",
            False,
            ParamKind.BOOLEAN,
            description="只計算變動的部分，也就是標準差",
        ),
    )

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": difference(u["u"]) if self.params["remove_mean"] else u["u"]}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        window = self._window(u[0], xd)
        if self.params["remove_mean"]:
            window = window - window.mean(axis=0)
        largest = np.abs(window).max(axis=0)
        scale = np.where(largest > 0, largest, 1.0)  # 先縮放，平方才不會溢位
        return self._shaped(scale * np.sqrt(np.square(window / scale).mean(axis=0)))


class Peak(_Statistic):
    """最近幾筆的最大值、最小值、最大絕對值或峰對峰值。"""

    spec = _spec(
        "peak",
        "峰值",
        "最近幾筆輸入的最大絕對值、最大值、最小值或峰對峰值",
        _COUNT,
        ParamSpec(
            "kind",
            "計算方式",
            "absolute",
            ParamKind.CHOICE,
            choices={
                "absolute": "最大絕對值",
                "maximum": "最大值",
                "minimum": "最小值",
                "peak_to_peak": "峰對峰值",
            },
        ),
    )

    def infer_units(self, u: Units, p: Units) -> Units:
        spread = self.params["kind"] == "peak_to_peak"
        return {"y": difference(u["u"]) if spread else u["u"]}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        window, kind = self._window(u[0], xd), self.params["kind"]
        if kind == "absolute":
            return self._shaped(np.abs(window).max(axis=0))
        if kind == "minimum":
            return self._shaped(window.min(axis=0))
        highest = window.max(axis=0)
        return self._shaped(highest if kind == "maximum" else highest - window.min(axis=0))


# --- 由設計的結果建立 ---


def add_filter(
    model: Model, design: Filter, name: str | None = None, *, period: float | None = None
) -> str:
    """把 ``analysis/filters.py`` 設計的濾波器加入模型，回傳模組的識別碼。

    IIR 使用「二階區段濾波器」，沒有分母的使用「FIR 濾波器」，其他自行輸入的係數使用
    「離散轉移函數」（起始狀態固定是 0）。``period`` 是取樣週期（秒），預設是設計時取樣率的倒數；
    取樣率由量測資料求得而有尾數時，可以指定整齊的值，相差不可超過 0.1%。
    """
    if not design.stable:
        raise ParameterError(
            f"濾波器不穩定：最大的極點大小是 {design.pole_radius:.6g}，必須小於 1",
            fix="確認分母的係數與正負號",
        )
    exact = 1 / design.sample_rate
    if period is None:
        period = exact
    elif not abs(period / exact - 1) <= _PERIOD_MISMATCH:
        raise ParameterError(
            f"取樣週期 {period:g} s 和設計時的 {exact:g} s 不同，截止頻率會改變",
            fix="以這個取樣週期重新設計濾波器",
        )
    params: dict[str, Any] = {"period": period}
    kind: type[Block]
    if design.sections is not None:
        kind, params["sections"] = SectionFilter, design.sections
    elif not design.denominator[1:].any():
        kind, params["coefficients"] = FirFilter, design.numerator / design.denominator[0]
    else:
        numerator, denominator = design.transfer_function()
        params |= {"numerator": numerator, "denominator": denominator}
        return model.add("labcontrol.discrete.transfer_function", name, params)
    return model.add(kind.spec.type_id, name, params)


BLOCKS: tuple[type[Block], ...] = (
    DesignedFilter,
    SectionFilter,
    FirFilter,
    MovingAverage,
    Rms,
    Peak,
)
