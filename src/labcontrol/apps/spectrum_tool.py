"""運算工作台的頻譜分析：依設定計算並整理成圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.spectrum import (
    Trend,
    Window,
    amplitude_spectrum,
    find_tones,
    levels,
    power_density,
)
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
    value_row,
)
from labcontrol.core.units import Temperature

_ITEMS = ("項目", "數值", "單位")


class Kind(enum.Enum):
    TONES = "找出弦波"
    AMPLITUDE = "振幅頻譜"
    DENSITY = "功率頻譜密度"
    LEVELS = "RMS、峰值與平均值"


@dataclass(frozen=True)
class SpectrumSettings:
    """各種分析只使用和它有關的設定。``low`` 與 ``high`` 是計算 RMS 的頻率範圍（Hz）。

    ``high`` 為 None 表示到取樣率的一半。
    """

    kind: Kind = Kind.TONES
    element: tuple[int, ...] = ()
    remove: Trend = Trend.MEAN
    count: int = 5
    window: Window = Window.HANN
    segments: int = 8
    low: float = 0.0
    high: float | None = None


# 結果的屬性，以及加入工作區時接在變數名稱後面的文字。
_TONES = {"frequency": "弦波頻率", "amplitude": "弦波振幅", "phase": "弦波相位"}
_LINES = {"frequency": "頻譜頻率", "amplitude": "頻譜振幅", "phase": "頻譜相位"}
_DENSITY = {"frequency": "密度頻率", "density": "功率密度"}
_BAND = "頻帶RMS"
_LEVELS = {
    "rms": "RMS",
    "peak": "峰值",
    "peak_to_peak": "峰對峰值",
    "mean": "平均值",
    "deviation": "標準差",
    "crest": "峰值因數",
}


def usable(variable: Variable) -> bool:
    """能否分析：有資料的實數時間序列。間隔是否固定在計算時檢查，並說明原因。"""
    return (
        variable.time is not None
        and variable.values.dtype == np.float64
        and variable.values.size > 0
    )


def analyse(variable: Variable, settings: SpectrumSettings) -> Outcome:
    source = element(variable, settings.element)
    return _ANALYSES[settings.kind](source, settings)


def _tones(source: Variable, settings: SpectrumSettings) -> Outcome:
    tones = find_tones(source, settings.count, remove=settings.remove)
    lines = amplitude_spectrum(source, remove=settings.remove)
    order = np.argsort(tones.frequency.values)
    found = Trace(
        "找到的弦波", tones.frequency.values[order], tones.amplitude.values[order], marks=True
    )
    unit = tones.amplitude.unit
    rows = tuple(
        (str(i + 1), *(number(getattr(tones, field).values[i]) for field in _TONES))
        for i in range(len(tones.frequency.values))
    )
    notes = tones.notes if rows else ("沒有找到可以和雜訊分辨的弦波", *tones.notes)
    return Outcome(
        _collected(source, tones, _TONES, settings),
        _spectrum_chart(lines.frequency, lines.amplitude, "振幅", found),
        ("編號", "頻率 (Hz)", labelled("振幅", unit), "相位 (deg)"),
        rows,
        notes,
    )


def _amplitude(source: Variable, settings: SpectrumSettings) -> Outcome:
    lines = amplitude_spectrum(source, settings.window, remove=settings.remove)
    top = int(lines.amplitude.values.argmax())
    rows = (
        ("頻率的間隔", number(lines.spacing), "Hz"),
        ("最高點的頻率", number(lines.frequency.values[top]), "Hz"),
        ("最高點的振幅", number(lines.amplitude.values[top]), lines.amplitude.unit or ""),
    )
    return Outcome(
        _collected(source, lines, _LINES, settings),
        _spectrum_chart(lines.frequency, lines.amplitude, "振幅"),
        _ITEMS,
        rows,
    )


def _density(source: Variable, settings: SpectrumSettings) -> Outcome:
    density = power_density(
        source, settings.window, segments=settings.segments, remove=settings.remove
    )
    band = density.rms(settings.low, settings.high)
    high = density.sample_rate / 2 if settings.high is None else settings.high
    low_factor, high_factor = density.interval
    rows = (
        ("頻率的間隔", number(density.spacing), "Hz"),
        ("95% 信賴區間的倍率", f"{low_factor:.3g} 到 {high_factor:.3g}", ""),
        value_row(f"{settings.low:.6g} 到 {high:.6g} Hz 的 RMS", band),
    )
    return Outcome(
        (
            *_collected(source, density, _DENSITY, settings),
            named(band, f"{source.name}_{_BAND}", _note(source, settings)),
        ),
        _spectrum_chart(density.frequency, density.density, "功率密度", logarithmic=True),
        _ITEMS,
        rows,
    )


def _levels(source: Variable, settings: SpectrumSettings) -> Outcome:
    found = levels(source)
    present = {f: name for f, name in _LEVELS.items() if getattr(found, f) is not None}
    notes = ()
    if len(present) < len(_LEVELS):
        notes = ("溫度的零點是任意的，因此不計算 RMS、峰值與峰值因數",)
    return Outcome(
        _collected(source, found, present, settings),
        Chart(
            (Trace(source.name, source.time, source.values),),
            "時間 (s)",
            labelled("數值", source.unit),
        ),
        _ITEMS,
        tuple(value_row(name, getattr(found, field)) for field, name in present.items()),
        notes,
    )


_ANALYSES = {
    Kind.TONES: _tones,
    Kind.AMPLITUDE: _amplitude,
    Kind.DENSITY: _density,
    Kind.LEVELS: _levels,
}


def _spectrum_chart(
    frequency: Variable, size: Variable, name: str, *others: Trace, logarithmic: bool = False
) -> Chart:
    curve = Trace(name, frequency.values, size.values)
    return Chart((curve, *others), "頻率 (Hz)", labelled(name, size.unit), logarithmic)


def _note(source: Variable, settings: SpectrumSettings) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""
    parts = [f"由「{source.name}」計算", settings.kind.value]
    if settings.kind is not Kind.LEVELS:
        parts.append(f"移除：{settings.remove.value}")
    if settings.kind in (Kind.AMPLITUDE, Kind.DENSITY):
        parts.append(f"窗：{settings.window.value}")
    if settings.kind is Kind.DENSITY:
        end = "取樣率的一半" if settings.high is None else f"{settings.high:.6g} Hz"
        parts += [f"{settings.segments} 段", f"RMS 由 {settings.low:.6g} Hz 到{end}"]
    return "，".join(parts)


def _collected(
    source: Variable, result: object, fields: dict[str, str], settings: SpectrumSettings
) -> tuple[Variable, ...]:
    note = _note(source, settings)
    return tuple(
        named(getattr(result, field), f"{source.name}_{name}", note)
        for field, name in fields.items()
    )


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: SpectrumSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    kind = settings.kind
    fields = {
        Kind.TONES: _TONES,
        Kind.AMPLITUDE: _LINES,
        Kind.DENSITY: _DENSITY,
        Kind.LEVELS: _LEVELS,
    }[kind]
    base = element(variable, settings.element)
    if kind is Kind.LEVELS and base.temperature is Temperature.ABSOLUTE:
        fields = {f: name for f, name in fields.items() if f not in ("rms", "peak", "crest")}
    results = {field: f"{base.name}_{name}" for field, name in fields.items()}
    band = f"{base.name}_{_BAND}"
    script = Script(variable, [*results.values(), band])
    source = script.element(settings.element)
    remove = {"remove": settings.remove}
    if kind is Kind.TONES:
        call = script.call(find_tones, source, count=settings.count, **remove)
    elif kind is Kind.AMPLITUDE:
        call = script.call(amplitude_spectrum, source, window=settings.window, **remove)
    elif kind is Kind.DENSITY:
        options = {"window": settings.window, "segments": settings.segments}
        call = script.call(power_density, source, **options, **remove)
    else:
        call = script.call(levels, source)
    result = script.temporary("result")
    script.add(f"{result} = {call}")
    for field, name in results.items():
        script.add(f"{name} = {result}.{field}")
    if kind is Kind.DENSITY:
        limits = [settings.low] if settings.high is None else [settings.low, settings.high]
        script.add(f"{band} = {result}.rms({', '.join(map(repr, limits))})")
    if kind is Kind.TONES:
        script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
