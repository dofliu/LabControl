"""找出執行中調整過、和模型不同的參數，並可還原。調整不會寫回模型。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from labcontrol.apps.levels import Moves, relocate
from labcontrol.core.model import Model
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.engine.execution import Execution

_SAME = 1e-9  # 單位換算來回後的捨入誤差不算調整


@dataclass(frozen=True)
class Adjustment:
    """一個調整過的參數；數值都是 SI。"""

    block_id: str
    block_name: str
    spec: ParamSpec
    original: Any
    current: Any


def adjustments(execution: Execution, model: Model) -> tuple[Adjustment, ...]:
    """``execution`` 中和 ``model`` 不同的參數，包含還沒有套用的調整。

    由控制板計算的模組不能調整，因此不列入。
    """
    found = []
    for path, name, node in model.walk():
        tunable = [spec for spec in node.block.spec.params if spec.tunable]
        if not tunable or execution.simulation.plan.is_external(path):
            continue
        current = execution.params(path)
        for spec in tunable:
            original, value = node.block.params[spec.name], current[spec.name]
            if not _same(spec, original, value):
                found.append(Adjustment(path, name, spec, original, value))
    return tuple(found)


def unchanged(model: Model, item: Adjustment) -> bool:
    """模型中這個參數的值是否和調整時相同；不同時以模型的值為準，調整不再適用。"""
    params = model.find(item.block_id).block.params
    return item.spec.name in params and _same(item.spec, item.original, params[item.spec.name])


def relocated(item: Adjustment, model: Model, moves: Moves) -> Adjustment:
    """模組的路徑改變後的調整；``model`` 是改變之後的模型。"""
    path = relocate(item.block_id, moves)
    if path == item.block_id:
        return item
    names = {path: name for path, name, _ in model.walk()}
    return replace(item, block_id=path, block_name=names.get(path, item.block_name))


def restore(execution: Execution, items: Iterable[Adjustment]) -> None:
    """改回模型的值。同一個模組的參數一起改回，互相限制的參數（例如上下限）才不會被拒絕。"""
    changes: dict[str, dict[str, Any]] = {}
    for item in items:
        changes.setdefault(item.block_id, {})[item.spec.name] = item.original
    for block_id, values in changes.items():
        execution.tune(block_id, values)


def _same(spec: ParamSpec, a: Any, b: Any) -> bool:
    if spec.kind not in (ParamKind.REAL, ParamKind.ARRAY):
        return a == b
    return np.shape(a) == np.shape(b) and bool(np.allclose(a, b, rtol=_SAME, atol=0.0))
