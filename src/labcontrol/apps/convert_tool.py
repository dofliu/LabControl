"""運算工作台的轉換寫法：轉移函數、零點與極點及狀態空間，以及對應的程式。不依賴 Qt。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

import numpy as np

from labcontrol.analysis.conversion import convert, largest_change
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import Form, LinearSystem
from labcontrol.apps.frequency_tool import base_name, place_label
from labcontrol.apps.system_tool import pair_text, summary
from labcontrol.apps.workbench import Outcome, Script, number

TITLES = ("項目", "原本", "轉換後", "說明")
# 加入工作區時接在系統名稱後面的文字
_SUFFIXES = {Form.POLYNOMIALS: "轉移函數", Form.ROOTS: "零極點", Form.MATRICES: "狀態空間"}
_MOST_STATES = 10  # 狀態更多時，矩陣的一列太長，不列在表格


@dataclass(frozen=True)
class ConvertSettings:
    """``place`` 是輸出與輸入的編號，由 0 開始，只用於有多個輸入或輸出的系統。"""

    form: Form
    place: tuple[int, int] = (0, 0)


def other_form(form: Form) -> Form:
    """一開始選擇的寫法，和原本的不同。"""
    return Form.ROOTS if form is Form.POLYNOMIALS else Form.POLYNOMIALS


def _one_path(item: NamedSystem, settings: ConvertSettings) -> bool:
    """有多個輸入或輸出的系統只能是狀態空間，換成其他的寫法時須選擇一條路徑。"""
    return item.system.d.size > 1 and settings.form is not Form.MATRICES


def _result_name(item: NamedSystem, settings: ConvertSettings) -> str:
    return f"{base_name(item, settings.place)}_{_SUFFIXES[settings.form]}"


# --- 計算 ---


def analyse(item: NamedSystem, settings: ConvertSettings) -> Outcome:
    before, notes = item.system, []
    source = f"「{item.name}」"
    if _one_path(item, settings):
        before = before.channel(*settings.place)
        source += f"的{place_label(settings.place)}"
        notes.append("只轉換選擇的路徑，並保留全部的狀態；可以在「組合系統」移除相消的部分")
    after = convert(before, settings.form)
    shown = summary(after)
    note = f"{source}由{before.form.value}換成{settings.form.value}"
    result = NamedSystem(_result_name(item, settings), after, note)
    if before.stability is not after.stability:
        notes.append(
            f"穩定性由{before.stability.value}變成{after.stability.value}："
            "極點太接近界線，捨入誤差已經影響判斷，以原本的系統為準"
        )
    rows = [
        ("寫法", before.form.value, after.form.value, ""),
        ("穩定性", before.stability.value, after.stability.value, ""),
        ("頻率響應的差距", "", number(largest_change(before, after)), "最大的相對差距"),
        *_content_rows(after),
        *_root_rows("極點", _poles(before), _poles(after)),
        *_root_rows("零點", _zeros(before), _zeros(after)),
    ]
    return Outcome((result,), shown.charts, TITLES, tuple(rows), (*notes, *shown.notes))


def _content_rows(system: LinearSystem) -> list[tuple[str, ...]]:
    """新的寫法的內容。"""
    if system.form is Form.ROOTS:
        return [("倍率", "", number(system.as_roots()[2]), "最高次係數的比值，不是穩態增益")]
    if system.numerator is not None and system.denominator is not None:
        variable = "s" if system.continuous else "z"
        return [
            (f"{name} {_power(variable, len(row) - 1 - i)}", "", number(value), "")
            for name, row in (("分子", system.numerator), ("分母", system.denominator))
            for i, value in enumerate(row)
        ]
    if system.order > _MOST_STATES:
        return [("矩陣", "", f"{system.order} 個狀態", "加入工作區後按 F2 查看")]
    return [
        (f"{name.upper()} 第 {i + 1} 列", "", "  ".join(map(number, row)), "")
        for name in "abcd"
        for i, row in enumerate(getattr(system, name))
    ]


def _power(variable: str, power: int) -> str:
    if not power:
        return "常數項"
    return f"{variable} 的係數" if power == 1 else f"{variable}^{power} 的係數"


def _poles(system: LinearSystem) -> list[str]:
    return [
        pair_text(mode.pole) + (f"（重複 {mode.count} 次）" if mode.count > 1 else "")
        for mode in system.modes
        if mode.pole.imag >= 0
    ]


def _zeros(system: LinearSystem) -> list[str]:
    return [pair_text(complex(zero)) for zero in system.zeros if np.imag(zero) >= 0]


def _root_rows(name: str, before: Sequence[str], after: Sequence[str]) -> list[tuple[str, ...]]:
    return [(name, *pair, "") for pair in zip_longest(before, after, fillvalue="")]


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: ConvertSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。"""
    kept = _result_name(item, settings)
    script = Script(None, (kept,), (item,))
    source = item.name
    if _one_path(item, settings):
        source = script.temporary("part")
        script.add(f"{source} = {item.name}.channel{settings.place!r}  # 輸出與輸入的編號")
    script.add(f"{kept} = {script.call(convert, source, script.literal(settings.form))}")
    if settings.form is Form.POLYNOMIALS:
        script.add(f'print("分子", {kept}.numerator)')
        script.add(f'print("分母", {kept}.denominator)')
    elif settings.form is Form.ROOTS:
        script.add(f'print("零點、極點與倍率", *{kept}.as_roots())')
    else:
        for name in "abcd":
            script.add(f'print("{name.upper()}", {kept}.{name})')
    script.add(f'print("頻率響應最大的相對差距", {script.call(largest_change, source, kept)})')
    return script.text()
