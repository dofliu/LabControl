"""運算工作台的離散化：把連續系統換成離散系統，比較前後的頻率響應，以及對應的程式。不依賴 Qt。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.discretization import (
    Discretization,
    Method,
    ResponseChange,
    compare_response,
    discretize,
)
from labcontrol.analysis.frequency import FrequencyResponse, frequency_response
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystem, LinearSystemError, Mode
from labcontrol.apps.frequency_tool import base_name
from labcontrol.apps.system_tool import pair_text
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    in_range,
    number,
)

TITLES = ("項目", "原本", "離散化後", "說明")
_DISCRETE = "離散"  # 加入工作區時接在系統名稱後面的文字
_SAMPLES = 20.0  # 自動選擇的取樣週期，使最快的極點每個週期至少取樣這麼多次
_USUAL = 0.1  # 沒有可以參考的極點時使用的取樣週期（秒）


@dataclass(frozen=True)
class DiscretizeSettings:
    """``sample_time`` 的單位是秒，``match_frequency`` 是 rad/s，只用於雙線性。

    ``place`` 是比較頻率響應的輸出與輸入的編號，由 0 開始。
    """

    sample_time: float
    method: Method = Method.HOLD
    match_frequency: float | None = None
    place: tuple[int, int] = (0, 0)


def suggested_period(system: LinearSystem) -> float:
    """依最快的極點選擇的取樣週期，是 1、2 或 5 乘上 10 的次方。"""
    fastest = max((mode.frequency for mode in system.modes), default=0.0)
    if not system.continuous or not fastest:
        return _USUAL
    most = 2 * math.pi / (_SAMPLES * fastest)
    power = math.floor(math.log10(most))
    # 由文字換算，0.05 等數值才沒有捨入的尾數
    steps = [float(f"{digit}e{power}") for digit in (1, 2, 5)]
    return max((step for step in steps if step <= most), default=steps[0])


def read_number(name: str, text: str, unit: str, example: str) -> float | None:
    """欄位中大於 0 的數字；空白時是 None。"""
    if not text.strip():
        return None
    fix = f"填入大於 0 的數字，單位是 {unit}，例如 {example}"
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise SettingsError(f"{name}「{text.strip()}」不是有限的數字", fix=fix)
    if value <= 0:
        raise SettingsError(f"{name} {value:g} 沒有大於 0", fix=fix)
    return in_range(name, value)


# --- 計算 ---


def _one_path(item: NamedSystem, settings: DiscretizeSettings) -> bool:
    """匹配極零點只能處理一個輸入與一個輸出，因此只換算選擇的一組。"""
    return settings.method is Method.MATCHED and item.system.d.size > 1


def _result_name(item: NamedSystem, settings: DiscretizeSettings) -> str:
    base = base_name(item, settings.place) if _one_path(item, settings) else item.name
    return f"{base}_{_DISCRETE}"


def _note(item: NamedSystem, settings: DiscretizeSettings) -> str:
    base = base_name(item, settings.place) if _one_path(item, settings) else item.name
    matched = settings.match_frequency
    more = "" if matched is None else f"，對準 {matched:.6g} rad/s"
    return f"「{base}」以{settings.method.value}離散化，取樣週期 {settings.sample_time:.6g} s{more}"


def analyse(item: NamedSystem, settings: DiscretizeSettings) -> Outcome:
    system = item.system
    if _one_path(item, settings):
        system = system.channel(*settings.place)
    found = discretize(
        system, settings.sample_time, settings.method, match_frequency=settings.match_frequency
    )
    before, after = system, found.system
    if system.d.size > 1:
        before, after = (s.channel(*settings.place) for s in (before, after))
    notes = list(found.notes)
    if _one_path(item, settings):
        notes.insert(0, "匹配極零點只換算選擇的路徑；需要全部的路徑時改用其他的方法")
    change, charts = None, ()
    try:
        change = compare_response(before, after)
        charts = _charts(change, after, found.match_frequency)
    except LinearSystemError as error:  # 離散系統仍然可以使用
        notes.append(f"沒有比較頻率響應：{error.reason}")
    else:
        notes += change.notes
    result = NamedSystem(_result_name(item, settings), found.system, _note(item, settings))
    rows = [*_system_rows(found, before, after), *_response_rows(found, change)]
    return Outcome((result,), charts, TITLES, tuple(rows), tuple(notes))


def _system_rows(
    found: Discretization, before: LinearSystem, after: LinearSystem
) -> list[tuple[str, ...]]:
    period = found.system.sample_time
    settled = "固定的輸入經過很久之後，輸出是輸入的幾倍"
    if not found.original.stable:
        settled = "系統沒有穩定，輸出不會停在這個值"
    steady = [_steady(s) for s in (before, after)]
    rows = [
        ("取樣週期", "", f"{number(period)} s", f"取樣頻率 {number(1 / period)} Hz"),
        ("穩定性", found.original.stability.value, found.system.stability.value, ""),
        ("穩態倍率", *steady, settled),
    ]
    for mode in found.original.modes:
        if mode.pole.imag >= 0:
            name = "極點" if mode.count == 1 else f"極點（重複 {mode.count} 次）"
            moved = pair_text(_moved(mode.pole, found))
            rows.append((name, pair_text(mode.pole), moved, _pace(mode, period)))
    zeros = [_listed(s.zeros) for s in (before, after)]
    if zeros != ["沒有", "沒有"]:
        more = "取樣會增加零點" if len(after.zeros) > len(before.zeros) else ""
        rows.append(("零點", *zeros, more))
    return rows


def _steady(system: LinearSystem) -> str:
    value = float(system.steady_gain[0, 0])
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return number(value + 0.0)


def _moved(pole: complex, found: Discretization) -> complex:
    """連續的極點換算到 z 之後的位置，取離散系統中最接近的極點。"""
    period, matched = found.system.sample_time, found.match_frequency
    if found.method is Method.BILINEAR:
        k = 2 / period if matched is None else matched / math.tan(matched * period / 2)
        wanted = (k + pole) / (k - pole)
    else:
        wanted = complex(np.exp(pole * period))
    centers = [mode.pole for mode in found.system.modes]
    return min(centers, key=lambda z: abs(z - wanted))


def _pace(mode: Mode, period: float) -> str:
    if not mode.frequency:
        return "積分作用"
    return f"每個週期取樣 {2 * math.pi / (mode.frequency * period):.3g} 次"


def _listed(roots: np.ndarray) -> str:
    return "、".join(pair_text(complex(r)) for r in roots if r.imag >= 0) or "沒有"


def _response_rows(found: Discretization, change: ResponseChange | None) -> list[tuple[str, ...]]:
    rows = []
    if found.match_frequency is not None:
        text = f"{number(found.match_frequency)} rad/s"
        rows.append(("對準的頻率", "", text, "倍率與相位和原本相同"))
    top = math.pi / found.system.sample_time
    if change is not None:
        until = change.agreement()
        text = "倍率與相位合計的誤差"
        if until >= top:
            shown = "全部的頻率"
        elif until:
            shown = f"{number(until)} rad/s 以下"
        else:
            shown, text = "沒有", "頻率很低時就相差超過 10%"
        rows.append(("相差不超過 10%", "", shown, text))
    rows.append(
        ("取樣頻率的一半", "", f"{number(top)} rad/s", "更高的頻率在取樣後看起來是較低的頻率")
    )
    return rows


# --- 圖 ---


def _charts(
    change: ResponseChange, after: LinearSystem, matched: float | None
) -> tuple[Chart, Chart]:
    x = change.frequency
    sizes = [
        Trace(name, x, _decibels(each), layer=layer)
        for name, each, layer in (("原本", change.before, 0), ("離散化後", change.after, 1))
    ]
    phases = [
        Trace(name, x, each.phase, layer=layer)
        for name, each, layer in (("原本", change.before, 0), ("離散化後", change.after, 1))
    ]
    until = change.agreement()
    for name, at in (("相差 10%", until), ("對準的頻率", matched)):
        # 圖以外的頻率（0 與取樣頻率的一半）只列在表格。
        if at is not None and x[0] <= at < math.pi / after.sample_time:
            place = np.array([at])
            here = frequency_response(after, place)
            sizes.append(Trace(name, place, _decibels(here), marks=True, layer=2))
            phases.append(Trace(name, place, here.phase, marks=True, layer=2))

    def chart(title: str, unit: str, traces: list[Trace]) -> Chart:
        label = "頻率 (rad/s)"
        return Chart(tuple(traces), label, f"{title} ({unit})", title=title, log_x=True)

    return chart("倍率", "dB", sizes), chart("相位", "deg", phases)


def _decibels(response: FrequencyResponse) -> np.ndarray:
    return np.where(response.values == 0, np.nan, response.decibels)


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: DiscretizeSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。"""
    kept = _result_name(item, settings)
    script = Script(None, (kept,), (item,))
    channel = f".channel{settings.place!r}"
    source = item.name
    if _one_path(item, settings):
        source = script.temporary("part")
        script.add(f"{source} = {item.name}{channel}  # 輸出與輸入的編號")
    found, change = script.temporary("found"), script.temporary("change")
    options = {"method": settings.method}
    if settings.match_frequency is not None:
        options["match_frequency"] = settings.match_frequency
    period = repr(settings.sample_time)
    script.add(f"{found} = {script.call(discretize, source, period, **options)}")
    script.add(f"{kept} = {found}.system")
    script.add(f'print("極點", {kept}.poles)')
    script.add(f'print(*{found}.notes, sep="\\n")')
    pair = (source, kept)
    if item.system.d.size > 1 and not _one_path(item, settings):
        script.add("# 比較其中一組輸出與輸入")
        pair = tuple(f"{name}{channel}" for name in pair)
    script.add(f"{change} = {script.call(compare_response, *pair)}")
    script.add(f'print("相差不超過 10% 的最高頻率（rad/s）", {change}.agreement())')
    return script.text()
