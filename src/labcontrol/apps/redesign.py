"""把重新設計的結果填入方塊圖中已有的控制器模組，其他設定不變。

設計只決定增益與執行方式；上下限、抗積分飽和與初始值等由使用者設定，因此保留。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from labcontrol.apps.paramtext import describe_param
from labcontrol.blocks.control import PID, StateEstimator, StateFeedback
from labcontrol.core.model import Model, Node
from labcontrol.core.spec import ParamKind, ParamSpec

_SAME = 1e-12  # 單位換算的捨入誤差不算改變
_FEEDBACK = StateFeedback.spec.type_id
# 設計的結果沒有列出時，代表的值；沒有填入會留下舊的設定。
_IMPLIED: dict[str, dict[str, Any]] = {
    PID.spec.type_id: {"timing": "continuous"},
    _FEEDBACK: {"command": "gain"},
    StateEstimator.spec.type_id: {},
}
_INITIAL = ("initial_integral", "initial_state")


class Target(NamedTuple):
    """可以更新的模組；``path`` 與 ``name`` 都包含各層子系統。"""

    path: str
    name: str


class Update(NamedTuple):
    """``params`` 是更新後全部的參數，``designed`` 是由設計決定的參數，``notes`` 是要顯示的說明。"""

    params: dict[str, Any]
    designed: frozenset[str]
    notes: tuple[str, ...]


def targets(model: Model, type_id: str) -> tuple[Target, ...]:
    """各層中同一種、可以使用的模組，依加入的順序。"""
    return tuple(
        Target(path, name)
        for path, name, node in model.walk()
        if node.type_id == type_id and node.problem is None
    )


def updated(node: Node, design: Mapping[str, Any]) -> Update:
    """``design`` 是 ``Outcome.block`` 的參數。值沒有改變的參數保留原本的寫法與單位。"""
    wanted = {**_IMPLIED[node.type_id], **design}
    if node.type_id == _FEEDBACK and wanted["command"] == "gain":
        wanted.setdefault("reference_gain", 0.0)  # 設計時不跟隨命令
    specs = {spec.name: spec for spec in node.block.spec.params}
    params, changes = dict(node.params), []
    for name, value in wanted.items():
        spec, old = specs[name], node.block.params[name]
        if not same_setting(spec, old, value):
            params[name] = value
            changes.append(
                f"{spec.label}：{describe_param(spec, old)} → {describe_param(spec, value)}"
            )
    notes = changes or ["參數和設計的結果相同，沒有改變"]
    if "limit" in specs:
        if node.block.params["limit"] == "none":
            notes.append("模組沒有設定輸出的上下限，須依致動器的範圍填入")
        else:
            notes.append("輸出的上下限沒有改變")
    for name in _INITIAL:
        if name in specs and np.any(node.block.params[name]):
            text = describe_param(specs[name], node.block.params[name])
            notes.append(f"「{specs[name].label}」仍是 {text}，須確認是否適用新的設計")
    return Update(params, frozenset(wanted), tuple(notes))


def same_setting(spec: ParamSpec, a: Any, b: Any) -> bool:
    """兩個計算用的值（SI）是否相同，不計單位換算的捨入誤差。"""
    if spec.kind not in (ParamKind.REAL, ParamKind.ARRAY):
        return a == b
    return np.shape(a) == np.shape(b) and bool(np.allclose(a, b, rtol=_SAME, atol=0.0))
