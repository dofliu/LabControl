"""由工作區的線性系統串聯、並聯或接成回授，移除相消的部分，並寫出對應的 Python 程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
import unicodedata
from dataclasses import dataclass, replace

import numpy as np

from labcontrol.analysis.interconnection import (
    Reduction,
    System,
    feedback,
    minimal,
    parallel,
    series,
    structure,
)
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystem, LinearSystemError, Mode, Stability
from labcontrol.apps.entry import parse_values
from labcontrol.apps.system_tool import pair_text, summary
from labcontrol.apps.workbench import Outcome, Script, SettingsError
from labcontrol.core.errors import LabControlError

_FORWARD, _BACK = "前向路徑", "回授路徑"


class Way(enum.Enum):
    SERIES = "串聯（依序經過）"
    PARALLEL = "並聯（輸入相同，輸出相加）"
    FEEDBACK = "回授（接成閉迴路）"


class Sign(enum.Enum):
    NEGATIVE = -1
    POSITIVE = 1


@dataclass(frozen=True)
class Part:
    """一個系統乘上倍率；``item`` 是 None 時只有倍率。

    ``gain`` 是填寫的文字：一個數字，或矩陣（每個輸出一列，各列以分號分隔），乘在系統的輸出。
    """

    item: NamedSystem | None = None
    gain: str = "1"


@dataclass(frozen=True)
class ComposeSettings:
    """``back`` 與 ``sign`` 只用於回授；``back`` 是空的表示輸出直接接回。

    ``tolerance`` 是移除時頻率響應允許的相對變化；None 表示只移除相消的部分。
    """

    name: str = "S"
    way: Way = Way.SERIES
    parts: tuple[Part, ...] = ()
    back: tuple[Part, ...] = ()
    sign: Sign = Sign.NEGATIVE
    reduce: bool = False
    tolerance: float | None = None


# --- 倍率 ---


def gain_of(part: Part, where: str) -> float | np.ndarray:
    """``where`` 是錯誤說明中的位置。"""
    text = unicodedata.normalize("NFKC", part.gain).replace(";", "\n")
    if not text.strip():
        raise SettingsError(f"{where}還沒有填寫倍率", fix="填入數字；不改變大小時填 1")
    try:
        values = parse_values(text, matrix=True)
    except LabControlError as error:
        raise SettingsError(f"{where}的倍率：{error.reason}", fix=error.fix) from error
    if values.dtype.kind == "c" or not np.isfinite(values).all():
        raise SettingsError(
            f"{where}的倍率不是有限的實數", fix="填入一個數字，或以分號分隔各列的矩陣"
        )
    return float(values[0, 0]) if values.size == 1 else values


def _written(gain: float | np.ndarray) -> str:
    """程式中的寫法，可以還原成相同的數值。"""
    return repr(gain) if isinstance(gain, float) else repr(gain.tolist())


# --- 組合 ---


@dataclass(frozen=True, eq=False)
class _Term:
    """組合時使用的內容、程式中的寫法，以及給人看的文字。"""

    value: System
    code: str
    text: str


def _term(part: Part, where: str, script: Script) -> _Term:
    gain = gain_of(part, where)
    code = _written(gain)
    matrix = not isinstance(gain, float)
    shown = "矩陣" if matrix else f"{gain:.6g}"
    if part.item is None:
        return _Term(gain, code, shown)
    name = part.item.name
    if not matrix and gain == 1:
        return _Term(part.item.system, name, name)
    try:
        value = series(part.item.system, gain)
    except LinearSystemError as error:
        if matrix and gain.shape[1] != part.item.system.outputs:
            raise SettingsError(
                f"{where}的倍率有 {gain.shape[1]} 行，但「{name}」有 "
                f"{part.item.system.outputs} 個輸出",
                fix="倍率的每一行對應系統的一個輸出；相同的倍率只填一個數字",
            ) from error
        raise SettingsError(f"{where}：{error.reason}", fix=error.fix) from error
    return _Term(value, f"{script.use(series)}({name}, {code})", f"{name} × {shown}")


def _terms(parts: tuple[Part, ...], path: str, script: Script) -> list[_Term]:
    return [_term(part, f"{path}第 {i} 列", script) for i, part in enumerate(parts, 1)]


def _chain(parts: tuple[Part, ...], path: str, script: Script) -> _Term:
    """依序串聯。只有一個時直接使用，數字才能配合另一條路徑的大小。"""
    terms = _terms(parts, path, script)
    text = " → ".join(term.text for term in terms)
    if len(terms) == 1:
        return replace(terms[0], text=text)
    if all(isinstance(term.value, float) for term in terms):
        value = math.prod(term.value for term in terms)
        return _Term(value, " * ".join(term.code for term in terms), text)
    code = f"{script.use(series)}({', '.join(term.code for term in terms)})"
    try:
        return _Term(series(*(term.value for term in terms)), code, text)
    except LinearSystemError as error:
        if not path:
            raise
        raise SettingsError(f"{path}：{error.reason}", fix=error.fix) from error


def _needs(parts: tuple[Part, ...], where: str) -> None:
    if not parts:
        raise SettingsError(f"{where}還沒有系統", fix="按「加入一列」，再選擇系統或倍率")


def _composed(settings: ComposeSettings, script: Script) -> _Term:
    if settings.way is Way.FEEDBACK:
        _needs(settings.parts, _FORWARD)
        forward = _chain(settings.parts, _FORWARD, script)
        kind = "正回授" if settings.sign is Sign.POSITIVE else "負回授"
        text = f"{kind}，前向：{forward.text}"
        given, codes = [forward.value], [forward.code]
        if settings.back:
            back = _chain(settings.back, _BACK, script)
            text += f"，回授：{back.text}"
            given.append(back.value)
            codes.append(back.code)
        options = {} if settings.sign is Sign.NEGATIVE else {"sign": settings.sign.value}
        return _Term(feedback(*given, **options), script.call(feedback, *codes, **options), text)
    _needs(settings.parts, "表格中")
    if settings.way is Way.SERIES:
        found = _chain(settings.parts, "", script)
        if isinstance(found.value, LinearSystem):
            return found
        return _Term(series(found.value), f"{script.use(series)}({found.code})", found.text)
    terms = _terms(settings.parts, "", script)
    code = f"{script.use(parallel)}({', '.join(term.code for term in terms)})"
    value = parallel(*(term.value for term in terms))
    return _Term(value, code, " + ".join(term.text for term in terms))


def _used(settings: ComposeSettings) -> tuple[NamedSystem, ...]:
    """用到的系統，依出現的順序。"""
    back = settings.back if settings.way is Way.FEEDBACK else ()
    found = {p.item.name: p.item for p in (*settings.parts, *back) if p.item is not None}
    return tuple(found.values())


# --- 結果 ---


def analyse(settings: ComposeSettings) -> Outcome:
    whole = _composed(settings, Script(None, ()))
    system, note = whole.value, whole.text
    assert isinstance(system, LinearSystem)
    before: list[tuple[str, ...]] = []
    notes = [f"組合：{whole.text}"]
    if settings.reduce:
        reduction = minimal(system, settings.tolerance)
        before = _removed_rows(reduction, system)
        notes += reduction.notes or ("沒有可以移除的部分，系統不變",)
        if reduction.removed:
            hidden = any(m.stability is not Stability.STABLE for m in reduction.removed)
            count = sum(m.count for m in reduction.removed)
            what = "含不會自行衰減的部分" if hidden else "都會自行衰減"
            note += f"；已移除 {count} 個極點，{what}"
        system = reduction.system
    else:
        notes += structure(system).notes
    item = NamedSystem(settings.name.strip(), system, note)
    found = summary(system)
    notes += [text for text in found.notes if text not in notes]
    return replace(found, variables=(item,), rows=(*before, *found.rows), notes=tuple(notes))


def _removed_rows(reduction: Reduction, whole: LinearSystem) -> list[tuple[str, ...]]:
    """移除前的穩定性一律列出：移除後的系統看不出內部仍會變大。"""
    rows = [("移除之前", f"{whole.order} 階", "", "", "", whole.stability.value)]
    for modes, why in (
        (reduction.uncontrollable, "輸入無法改變"),
        (reduction.unobservable, "由輸出看不到"),
    ):
        rows += [_removed_row(mode, why) for mode in modes if mode.pole.imag >= 0]
    if reduction.removed:
        text = "移除後最大的相對差距"
        rows.append(("頻率響應的改變", f"{100 * reduction.difference:.2g}%", "", "", "", text))
    return rows


def _removed_row(mode: Mode, why: str) -> tuple[str, ...]:
    times = f"（{mode.count} 個）" if mode.count > 1 else ""
    return f"移除的極點{times}", pair_text(mode.pole), "", "", "", f"{mode.stability.value}，{why}"


# --- 對應的 Python 程式 ---


def program(settings: ComposeSettings) -> str:
    """和 ``analyse`` 得到相同系統的程式。"""
    used = _used(settings)
    name = NamedSystem(settings.name.strip(), series(1.0)).name
    script = Script(None, (name,), used)
    code = _composed(settings, script).code
    if name in {item.name for item in used}:
        script.add(f"# 結果取代原本的 {name}；再執行一次時，會由新的 {name} 計算")
    if settings.reduce:
        whole, found = script.temporary("whole"), script.temporary("reduction")
        options = {} if settings.tolerance is None else {"tolerance": settings.tolerance}
        script.add(f"{whole} = {code}")
        script.add(f"{found} = {script.call(minimal, whole, **options)}")
        script.add(f"{name} = {found}.system")
        script.add(f'print("移除之前", {whole}.stability.value)')
        script.add(f'print(*{found}.notes, sep="\\n")')
    else:
        script.add(f"{name} = {code}")
        script.add(f'print(*{script.call(structure, name)}.notes, sep="\\n")')
    script.add(f'print("穩定性", {name}.stability.value)')
    script.add(f'print("穩態增益", {name}.steady_gain)')
    script.add(f'print("極點", {name}.poles)')
    script.add(f'print(*{name}.notes, sep="\\n")')
    return script.text()
