"""單位換算。pint 只在編輯與檢查時使用，並延後到第一次換算才載入。

目前只支援純倍率換算；攝氏等有零點偏移的單位與分貝由 M0-3 處理，在那之前一律拒絕。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from labcontrol.core.errors import LabControlError

_ANGLE = re.compile(r"radian|degree(?!_)|turn|revolution|grade|arcminute|arcsecond")
_CYCLE = re.compile(r"hertz")


class UnitError(LabControlError):
    """單位無法辨識，或與需要的單位不相容。"""


@dataclass(frozen=True)
class Quantity:
    """使用者輸入的數值與單位，例如 ``Quantity(100, "rpm")``。"""

    value: Any
    unit: str

    def __str__(self) -> str:
        return f"{self.value} {self.unit}"


@lru_cache(maxsize=1)
def _registry() -> Any:
    import pint

    return pint.UnitRegistry()


def _parse(unit: str) -> Any:
    if not isinstance(unit, str) or not unit.strip():
        raise UnitError("單位是空白的", fix="填入單位；沒有單位時填 1")
    try:
        return _registry().parse_units(unit)
    except Exception as error:  # pint 對不同的錯誤寫法會丟出多種例外，包含 tokenize 的例外
        raise UnitError(
            f"無法辨識單位「{unit}」", fix="確認單位的拼法與大小寫，例如 ms、rad/s、N*m"
        ) from error


@lru_cache(maxsize=1024)
def si_factor(unit: str, target: str | None = None) -> float:
    """回傳 ``unit`` 換算為 ``target`` 要乘上的倍率；``target`` 為 None 時換算為 SI 基本單位。"""
    source = _parse(unit)
    ureg = _registry()
    destination = None if target is None else _parse(target)
    if destination is not None:
        # pint 把弧度視為 1，會讓 1 Hz 變成 1 rad/s（正確為 2π rad/s），因此不自動互換。
        for a, b in ((source, destination), (destination, source)):
            if _CYCLE.search(str(a)) and _ANGLE.search(str(b)):
                raise UnitError(
                    f"「{unit}」與「{target}」不能自動互換：頻率與角速度相差 2π",
                    fix=f"自行換算後，以「{target}」輸入",
                )
    try:
        zero, one = (
            float((q.to_base_units() if destination is None else q.to(destination)).magnitude)
            for q in (ureg.Quantity(0.0, source), ureg.Quantity(1.0, source))
        )
    except Exception as error:
        raise UnitError(
            f"單位「{unit}」不能換算為「{target or 'SI 單位'}」",
            fix=f"改用與「{target}」同類的單位" if target else "改用可直接相乘換算的單位",
        ) from error
    if zero != 0.0:
        raise UnitError(
            f"目前不支援「{unit}」：它不能只用倍率換算", fix="改用 SI 單位，例如溫度用 K"
        )
    return one


def is_si(unit: str) -> bool:
    """單位是否不需倍率就等於 SI，計算迴圈使用的單位都必須如此。"""
    return abs(si_factor(unit) - 1.0) < 1e-12
