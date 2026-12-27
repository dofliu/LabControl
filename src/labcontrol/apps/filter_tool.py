"""運算工作台的濾波器設計：整理成圖與表格，以及對應的模組與 Python 程式。"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from labcontrol.analysis.filters import (
    Band,
    Family,
    Filter,
    FilterError,
    design_fir,
    design_iir,
)
from labcontrol.analysis.sampling import sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Script,
    Trace,
    element,
    labelled,
    named,
    number,
)
from labcontrol.blocks.signal_processing import DesignedFilter, FirFilter

_TWO_EDGES = (Band.BANDPASS, Band.BANDSTOP)
_PERIOD_ROUNDING = 1e-6  # 模組的取樣週期可以和資料相差的比例
_MAX_POINTS = 4001  # 為了 FIR 的漣波另外加入的頻率數


class Method(enum.Enum):
    BUTTERWORTH = "Butterworth（通帶最平坦）"
    CHEBYSHEV = "Chebyshev（衰減較快，有漣波）"
    BESSEL = "Bessel（過衝最小）"
    FIR = "FIR（各頻率的延遲相同）"


class Sizing(enum.Enum):
    """階數（IIR）或點數（FIR）如何決定。"""

    GIVEN = "自行指定"
    NEEDED = "由需要的衰減決定"


class Run(enum.Enum):
    HOLD = "先前一直是第一筆的值"
    ZERO = "由 0 開始"
    BOTH_WAYS = "往返各一次，沒有延遲"


@dataclass(frozen=True)
class FilterSettings:
    """各種設計只使用和它有關的設定，頻率的單位是 Hz。``element`` 只決定圖中顯示哪一個元素。

    ``stopband``（IIR）與 ``transition``（FIR）只在由衰減決定階數或點數時使用。
    """

    band: Band
    cutoff: tuple[float, ...]
    method: Method = Method.BUTTERWORTH
    sizing: Sizing = Sizing.GIVEN
    order: int = 2
    taps: int = 101
    ripple: float = 1.0
    attenuation: float = 40.0
    stopband: tuple[float, ...] = ()
    transition: float | None = None
    run: Run = Run.HOLD
    element: tuple[int, ...] = ()

    @property
    def uses_attenuation(self) -> bool:
        return self.method is Method.FIR or self.sizing is Sizing.NEEDED


def default_cutoff(rate: float) -> tuple[float, float]:
    """沒有填入截止頻率時使用的值：取樣率的 1/10 與 1/5，取兩位有效數字。"""
    low, high = (float(f"{rate / part:.2g}") for part in (10, 5))
    return low, high


def analyse(variable: Variable, settings: FilterSettings) -> Outcome:
    function, edges, options = _design_call(settings)
    design = function(settings.band, edges, sampling_rate(variable), **options)
    filtered = design.apply(variable, **_apply_options(settings))
    result = named(filtered.value, filtered.value.name, _note(variable, settings, design))
    notes = (*design.notes, *filtered.notes)
    if variable.temperature is not result.temperature:
        notes = (*notes, "平均值已經移除，因此結果是溫差")
    return Outcome(
        (result,),
        (_comparison(variable, result, settings), *_response_charts(design, settings)),
        ("項目", "數值", "單位"),
        _rows(design, settings),
        notes,
        _block(design, settings),
    )


# --- 設計與套用的參數，計算與產生的程式共用 ---


def _design_call(settings: FilterSettings) -> tuple[Any, float | tuple[float, ...], dict[str, Any]]:
    options: dict[str, Any] = {}
    needed = settings.sizing is Sizing.NEEDED
    if settings.method is Method.FIR:
        if not needed:
            options["taps"] = settings.taps
        elif settings.transition is None:
            raise FilterError("沒有填入過渡帶的寬度", fix="填入保留與移除的頻率之間可以相隔多少 Hz")
        else:
            options["transition"] = settings.transition
        options["attenuation"] = settings.attenuation
        return design_fir, _plain(settings.cutoff), options
    if needed:
        if not settings.stopband:
            raise FilterError("沒有填入阻帶的頻率", fix="填入需要達到指定衰減的頻率")
        options["stopband"] = _plain(settings.stopband)
        options["attenuation"] = settings.attenuation
    else:
        options["order"] = settings.order
    options["family"] = Family[settings.method.name]
    if settings.method is Method.CHEBYSHEV:
        options["ripple"] = settings.ripple
    return design_iir, _plain(settings.cutoff), options


def _apply_options(settings: FilterSettings) -> dict[str, bool]:
    return {
        Run.HOLD: {},
        Run.ZERO: {"from_zero": True},
        Run.BOTH_WAYS: {"zero_phase": True},
    }[settings.run]


def _plain(edges: tuple[float, ...]) -> float | tuple[float, ...]:
    return edges[0] if len(edges) == 1 else edges


# --- 圖與表格 ---


def _comparison(source: Variable, result: Variable, settings: FilterSettings) -> Chart:
    traces = []
    for name, variable in (("濾波前", source), ("濾波後", result)):
        part = element(variable, settings.element)
        assert part.time is not None
        traces.append(Trace(name, part.time, part.values))
    return Chart(tuple(traces), "時間 (s)", labelled("數值", source.unit), title="濾波前後")


def _response_charts(design: Filter, settings: FilterSettings) -> tuple[Chart, ...]:
    curve = design.response(_frequencies(design))
    x = curve.frequency.values
    floor = -max(100.0, settings.attenuation + 40 if settings.uses_attenuation else 0.0)
    traces = [Trace("倍率", x, _above(curve.decibels.values, floor))]
    marks = [("截止頻率", design.edges)]
    if settings.method is not Method.FIR and settings.sizing is Sizing.NEEDED:
        marks.append(("阻帶的頻率", settings.stopband))
    for name, places in marks:
        height = design.response(places).decibels.values
        traces.append(Trace(name, np.array(places), _above(height, floor), marks=True))

    def chart(title: str, unit: str, *traces: Trace) -> Chart:
        return Chart(traces, "頻率 (Hz)", f"{title} ({unit})", title=title, log_x=True)

    return (
        chart("倍率", "dB", *traces),
        chart("相位", "deg", Trace("相位", x, curve.phase.values)),
        chart("群延遲", "s", Trace("群延遲", x, curve.delay.values)),
    )


def _above(decibels: np.ndarray, floor: float) -> np.ndarray:
    """不畫出比 ``floor`` 更低的部分，否則倍率接近 0 的頻率會把通帶壓成一條線。"""
    return np.where(decibels >= floor, decibels, np.nan)


def _frequencies(design: Filter) -> np.ndarray:
    """畫頻率響應的頻率。頻帶很窄時須在附近加密，否則會畫不出來。"""
    half = design.sample_rate / 2
    first, last = design.edges[0], design.edges[-1]
    width = last - first if len(design.edges) == 2 else first
    points = [
        np.geomspace(first / 100, half, 1001),
        np.linspace(first - 2 * width, last + 2 * width, 1001),
    ]
    if design.sections is None:
        points.append(np.linspace(0, half, min(8 * len(design.numerator), _MAX_POINTS)))
    every = np.unique(np.concatenate(points))
    return every[(every >= first / 100) & (every <= half)]


def _rows(design: Filter, settings: FilterSettings) -> tuple[tuple[str, str, str], ...]:
    if settings.method is Method.FIR:
        size = ("點數", str(len(design.numerator)), "")
    else:
        size = ("階數", str(_order(design, settings)), "")
    rows = [size, ("取樣率", number(design.sample_rate), "Hz")]
    places = [("截止頻率", design.edges)]
    if settings.method is not Method.FIR and settings.sizing is Sizing.NEEDED:
        places.append(("阻帶", settings.stopband))
    for name, hertz in places:
        for f, level in zip(hertz, design.response(hertz).decibels.values, strict=True):
            rows.append((f"{name} {f:.6g} Hz 的倍率", number(level), "dB"))
    rows += [
        ("固定輸入的倍率", number(_steady(design)), ""),
        ("通帶中最長的延遲", number(_longest_delay(design, settings)), "s"),
        ("起始狀態影響的時間", number(design.transient), "s"),
    ]
    return tuple(rows)


def _order(design: Filter, settings: FilterSettings) -> int:
    return len(design.poles) // (2 if settings.band in _TWO_EDGES else 1)


def _steady(design: Filter) -> float:
    level = float(design.response(0).magnitude.values[0])
    return level if level > 1e-9 else 0.0  # 高通與帶通只剩捨入誤差


def _longest_delay(design: Filter, settings: FilterSettings) -> float:
    half = design.sample_rate / 2
    first, last = design.edges[0], design.edges[-1]
    kept = {
        Band.LOWPASS: [(0, first)],
        Band.HIGHPASS: [(first, half)],
        Band.BANDPASS: [(first, last)],
        Band.BANDSTOP: [(0, first), (last, half)],
    }[settings.band]
    hertz = np.concatenate([np.linspace(low, high, 501) for low, high in kept])
    return float(design.response(hertz).delay.values.max())


def _note(source: Variable, settings: FilterSettings, design: Filter) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""
    parts = [f"由「{source.name}」濾波", design.description]
    if settings.method is Method.CHEBYSHEV:
        parts.append(f"漣波 {settings.ripple:g} dB")
    if settings.run is Run.HOLD:
        return "，".join(parts)
    return "，".join([*parts, settings.run.value])


# --- 對應的模組 ---


def _block(design: Filter, settings: FilterSettings) -> tuple[str, dict[str, Any]]:
    """IIR 使用可以再修改截止頻率的「濾波器」，不填入固定的係數。"""
    params: dict[str, Any] = {
        "period": _tidy(1 / design.sample_rate),
        "initial": "zero" if settings.run is Run.ZERO else "hold",
    }
    if settings.method is Method.FIR:
        return FirFilter.spec.type_id, {"coefficients": design.numerator, **params}
    params |= {
        "band": settings.band.name.lower(),
        "family": settings.method.name.lower(),
        "order": _order(design, settings),
        "cutoff": design.edges[0],
    }
    if len(design.edges) == 2:
        params["upper"] = design.edges[1]
    if settings.method is Method.CHEBYSHEV:
        params["ripple"] = settings.ripple
    return DesignedFilter.spec.type_id, params


def _tidy(period: float) -> float:
    """位數最少的相近值。由量測時刻求得的週期有尾數，不會是模擬步長的整數倍。"""
    for digits in range(1, 18):
        short = float(f"{period:.{digits}g}")
        if math.isclose(short, period, rel_tol=_PERIOD_ROUNDING):
            return short
    return period


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: FilterSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    result = f"{variable.name}_濾波"
    function, edges, options = _design_call(settings)
    script = Script(variable, [result])
    rate, design, filtered = (script.temporary(n) for n in ("rate", "design", "filtered"))
    script.add(f"{rate} = {script.call(sampling_rate, variable.name)}")
    band = script.literal(settings.band)
    script.add(f"{design} = {script.call(function, band, repr(edges), rate, **options)}")
    given = [variable.name, *(f"{k}={v!r}" for k, v in _apply_options(settings).items())]
    script.add(f"{filtered} = {design}.apply({', '.join(given)})")
    script.add(f"{result} = {filtered}.value")
    script.add(f"print({design}.description)")
    script.add(f'print(*{design}.notes, *{filtered}.notes, sep="\\n")')
    return script.text()
