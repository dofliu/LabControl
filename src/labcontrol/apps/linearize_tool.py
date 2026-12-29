"""由模型取得線性系統：整理選擇的訊號與工作點，計算並列出結果，以及對應的程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import checked_name
from labcontrol.apps.entry import parse_values
from labcontrol.apps.system_tool import digits, summary
from labcontrol.apps.workbench import Outcome, Script, SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model
from labcontrol.engine.linearization import (
    Linearization,
    OperatingPoint,
    SignalKey,
    choices,
    equilibrium,
    linearize,
    operating_point,
)

_MOST_NOTED = 8  # 說明中最多列出的名稱
_UNSAVED = "模型.lcmodel"  # 還沒有存檔時，程式中的檔名


class PointKind(enum.Enum):
    """工作點的來源。"""

    BALANCED = "平衡點"
    SIMULATED = "模擬到指定的時刻"


class Role(enum.Enum):
    """尋找平衡點時，一個訊號的條件。"""

    MODEL = "依模型"
    FIXED = "固定為"
    FREE = "由程式決定"
    WANTED = "希望達到"
    PART = "只算相關部分"

    @property
    def valued(self) -> bool:
        return self in (Role.FIXED, Role.FREE, Role.WANTED)


class ModelSource:
    """開啟的模型在某個時刻的副本，之後編輯模型不影響它。

    自訂程式碼須由使用者先同意，``model`` 的同意狀態會帶過來。``modified`` 表示和 ``path`` 的檔案
    不同；``adjusted`` 是操作面板調整過、沒有寫入模型的參數個數。
    """

    def __init__(
        self,
        model: Model,
        settings: SimulationSettings,
        title: str,
        path: Path | None = None,
        modified: bool = False,
        adjusted: int = 0,
    ) -> None:
        if model.pending_code:
            raise SettingsError(
                "模型的自訂程式碼還沒有同意執行", fix="檢視程式碼並同意後，再線性化模型"
            )
        self.model = model.copy()
        code = self.model.pending_code
        self.has_code = bool(code)
        self.model.approve_code(code)
        self.settings, self.title, self.path = settings, title, path
        self.modified, self.adjusted = modified, adjusted
        self.signals, self.states = choices(self.model)

    @property
    def notes(self) -> tuple[str, ...]:
        if not self.adjusted:
            return ()
        return (
            f"使用方塊圖中的參數，不包含操作面板調整過的 {self.adjusted} 個；"
            "要使用調整後的數值時，先在方塊圖修改",
        )


@dataclass(frozen=True)
class LinearizeSettings:
    """``inputs`` 等都以 ``SignalChoice.key`` 或 ``StateChoice.key`` 指定。

    ``wanted`` 的 None 表示只處理影響這個訊號的模組。``time`` 是以秒為單位的文字：尋找平衡點時是
    訊號源的時刻，否則是模擬結束的時刻。
    """

    name: str
    inputs: tuple[SignalKey, ...]
    outputs: tuple[SignalKey, ...]
    closed: bool = False
    point: PointKind = PointKind.BALANCED
    time: str = "0"
    fixed: Mapping[SignalKey, Any] = field(default_factory=dict)
    free: Mapping[SignalKey, Any] = field(default_factory=dict)
    wanted: Mapping[SignalKey, Any] = field(default_factory=dict)
    states: Mapping[str, Any] = field(default_factory=dict)


# --- 欄位的文字 ---


def value_text(values: np.ndarray) -> str:
    """能還原成相同數值的文字；矩陣的各列以分號分隔。沒有有限的數值時空白。"""
    values = np.asarray(values) + 0.0  # 不顯示 -0
    if not values.size or not np.isfinite(values).all():
        return ""
    if (values == values.flat[0]).all():  # 一個數字套用到全部的元素
        return digits(values.flat[0])
    lines = [" ".join(map(digits, row)) for row in np.atleast_2d(values)]
    return "; ".join(lines)


def parse_text(name: str, text: str, shape: tuple[int, ...]) -> Any:
    """欄位中的數值：一個數字，或個數和 ``shape`` 相同的數字。"""
    if not text.strip():
        raise SettingsError(f"還沒有填寫「{name}」的數值", fix="填入數字，例如 0.5")
    try:
        values = parse_values(text.replace("；", "\n").replace(";", "\n"))
    except LabControlError as error:
        raise SettingsError(f"「{name}」：{error.reason}", fix=error.fix) from error
    count = math.prod(shape)
    if values.dtype.kind == "c" or not np.isfinite(values).all():
        raise SettingsError(f"「{name}」的數值不是有限的實數", fix="填入數字，例如 0.5")
    if values.ndim == 2 == len(shape) and values.shape != shape:
        raise SettingsError(
            f"「{name}」填了 {values.shape[0]} 列、{values.shape[1]} 行，"
            f"應為 {shape[0]} 列、{shape[1]} 行",
            fix="以分號分隔各列，或只填一個套用到全部",
        )
    if values.ndim and values.size != count:
        raise SettingsError(
            f"「{name}」填了 {values.size} 個數字，應為 {count} 個",
            fix="填入相同個數的數字，或只填一個套用到全部",
        )
    return values.reshape(shape).tolist() if values.ndim else float(values)


def check_time(text: str) -> str:
    """不合規定時丟出錯誤。"""
    text = text.strip() or "0"
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value >= 0):
        raise SettingsError(f"時刻「{text}」不合規定", fix="填入 0 或正的秒數，例如 5")
    return text


# --- 計算 ---


def _check(settings: LinearizeSettings) -> None:
    """計算之前先檢查，指出要填寫的欄位。"""
    checked_name(settings.name.strip())
    for what, chosen in (("輸入", settings.inputs), ("輸出", settings.outputs)):
        if not chosen:
            raise SettingsError(
                f"還沒有選擇{what}", fix=f"在訊號的表格勾選「{what}」，可以勾選多個"
            )


def _point_options(settings: LinearizeSettings) -> dict[str, Any]:
    """``equilibrium`` 的引數，只列出有指定的。"""
    given = {
        "inputs": settings.fixed,
        "free": settings.free,
        "outputs": settings.wanted,
        "states": settings.states,
        "time": float(settings.time),
    }
    return {name: value for name, value in given.items() if value}


def analyse(
    source: ModelSource,
    settings: LinearizeSettings,
    cancelled: Callable[[], bool] | None = None,
) -> Outcome:
    """``cancelled`` 傳回 True 時中止模擬，結果不再需要。"""
    model = source.model
    if settings.point is PointKind.BALANCED:
        point = equilibrium(model, **_point_options(settings))
    else:
        point = operating_point(model, settings.time, source.settings, cancelled=cancelled)
    result = linearize(
        model, list(settings.inputs), list(settings.outputs), point, closed=settings.closed
    )
    found = summary(result.system)
    item = NamedSystem(settings.name.strip(), result.system, _note(source, result))
    rows = _point_rows(source, settings, point, result)
    # 線性系統自己的提醒也包含在 found；同一句只列一次。
    notes = dict.fromkeys([*source.notes, *point.notes, *result.notes, *found.notes])
    return replace(found, variables=(item,), rows=(*rows, *found.rows), notes=tuple(notes))


def _point_rows(
    source: ModelSource,
    settings: LinearizeSettings,
    point: OperatingPoint,
    result: Linearization,
) -> list[tuple[str, ...]]:
    """工作點的數值；輸入與輸出的編號和其他分析的「輸入 1 到輸出 1」相同。"""
    units = {signal.key: signal for signal in source.signals}
    rows = []

    def add(what: str, text: str, value: float) -> None:
        rows.append((what, f"{float(value) + 0.0:.6g}", "", "", "", text))

    for what, keys, names, values in (
        ("輸入", settings.inputs, result.inputs, result.input_values),
        ("輸出", settings.outputs, result.outputs, result.output_values),
    ):
        each = [units[key].unit for key in keys for _ in range(math.prod(units[key].shape))]
        for i, (name, unit, value) in enumerate(zip(names, each, values, strict=True), 1):
            add(f"{what} {i}", _with_unit(name, unit), value)
    for i, (name, value) in enumerate(zip(result.states, result.state_values, strict=True), 1):
        add(f"狀態 {i}", name, value)
    if settings.point is PointKind.BALANCED:
        for key in settings.free:
            if key in settings.inputs:
                continue
            signal = units[key]
            for at, value in np.ndenumerate(np.asarray(point.value(key))):
                name = signal.label + (f"[{', '.join(map(str, at))}]" if at else "")
                add("由程式決定", _with_unit(name, signal.unit), value)
    return rows


def _with_unit(name: str, unit: str | None) -> str:
    return f"{name}（{unit}）" if unit and unit != "1" else name


def _note(source: ModelSource, result: Linearization) -> str:
    """線性系統不含名稱，因此把順序與工作點記在說明。"""
    parts = [f"由「{source.title}」線性化"]
    for what, names, values in (
        ("輸入", result.inputs, result.input_values),
        ("輸出", result.outputs, result.output_values),
        ("狀態", result.states, result.state_values),
    ):
        if not names:
            continue
        shown = [f"{n} = {float(v) + 0.0:.6g}" for n, v in zip(names, values, strict=True)]
        more = f"等 {len(shown)} 個" if len(shown) > _MOST_NOTED else ""
        parts.append(f"{what}：{'、'.join(shown[:_MOST_NOTED])}{more}")
    return "；".join(parts)


# --- 對應的 Python 程式 ---


def program(source: ModelSource, settings: LinearizeSettings) -> str:
    """和 ``analyse`` 得到相同系統的程式；由存檔的模型開始。"""
    _check(settings)
    name = checked_name(settings.name.strip())
    script = Script(None, (name,))
    if source.path is None:
        script.add("# 模型還沒有存檔：先在主視窗儲存，並把下面的檔名改成它的位置")
    elif source.modified:
        script.add("# 模型有還沒有儲存的修改：先在主視窗儲存，才會得到相同的結果")
    opened, model = script.temporary("opened"), script.temporary("model")
    path = str(source.path or _UNSAVED)
    library = script.call(load_library)
    script.add(f"{opened} = {script.call(load_model, repr(path), library)}")
    script.add(f"{model} = {opened}.model")
    if source.has_code:
        script.add(f"{model}.approve_code({model}.pending_code)  # 同意執行模型中的自訂程式碼")
    point, result = script.temporary("point"), script.temporary("result")
    if settings.point is PointKind.BALANCED:
        call = script.call(equilibrium, model, **_point_options(settings))
    else:
        call = script.call(operating_point, model, repr(settings.time), f"{opened}.settings")
    script.add(f"{point} = {call}")
    chosen = [repr(list(settings.inputs)), repr(list(settings.outputs))]
    options = {"closed": True} if settings.closed else {}
    script.add(f"{result} = {script.call(linearize, model, *chosen, point, **options)}")
    script.add(f"{name} = {result}.system")
    for what, field_ in (("輸入", "input"), ("輸出", "output"), ("狀態", "state")):
        script.add(f'print("{what}", {result}.{field_}s, {result}.{field_}_values)')
    script.add(f'print("穩定性", {name}.stability.value)')
    script.add(f'print(*{point}.notes, *{result}.notes, sep="\\n")')
    return script.text()
