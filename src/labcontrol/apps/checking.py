"""執行模型之前的檢查，以及自訂程式碼的顯示；命令列與圖形介面共用。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import Simulation


@dataclass(frozen=True)
class Notice:
    """給使用者看的一項訊息。``text`` 已處理過，可以直接顯示。"""

    severity: Severity
    text: str

    def __str__(self) -> str:
        return f"[{self.severity.label}] {self.text}"


def prepare(model: Model, settings: SimulationSettings) -> Simulation:
    """編譯並檢查模擬設定；不執行模型中的自訂程式碼。"""
    simulation = Simulation(
        compile_model(model),
        settings.step,
        settings.solver,
        rtol=settings.rtol,
        atol=settings.atol,
    )
    simulation.steps_until(settings.stop_time)
    return simulation


def examine(model: Model, settings: SimulationSettings) -> tuple[Notice, ...]:
    """列出模型與模擬設定的所有問題；沒有錯誤時可以模擬。

    自訂程式碼視為已經同意，才能繼續檢查其他問題；是否需要同意由 ``Model.pending_code`` 判斷。
    同意只發生在另外建立的模型，檢查與編譯都不會執行程式碼，``model`` 的同意狀態不變。
    """
    if model.pending_code:
        model = parse_model(dump_model(model, settings), model.registry).model
        model.approve_code(model.pending_code)
    result = model.check()
    notices = [Notice(p.severity, visible(str(p.error))) for p in result.problems]
    if result.ok:
        try:
            if not prepare(model, settings).result.records:
                text = "沒有記錄模組，執行後不會有資料；先加入示波器資料"
                notices.append(Notice(Severity.WARNING, text))
        except CompileError as error:
            notices += [Notice(p.severity, visible(str(p.error))) for p in error.problems]
        except LabControlError as error:
            notices.append(Notice(Severity.ERROR, visible(str(error))))
    return tuple(notices)


def code_listing(model: Model) -> str:
    """尚未同意的自訂程式碼全文。每行都有行號，程式碼無法假冒成其他內容。"""
    lines = []
    for block_id, code in model.pending_code.items():
        node = model.node(block_id)
        lines.append(visible(f"模組「{node.name}」（{node.type_id}）的程式碼："))
        # 換行的規則與 Python 相同。
        for number, line in enumerate(re.split(r"\r\n|\r|\n", code), 1):
            lines.append(f"{number:5} | {visible(line)}")
        lines.append("")
    return "\n".join(lines[:-1])
