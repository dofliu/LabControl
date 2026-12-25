"""執行模型之前的檢查，以及自訂程式碼的顯示；命令列與圖形介面共用。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model
from labcontrol.core.spec import exact_seconds
from labcontrol.engine.compiler import CompileError, Plan, compile_model
from labcontrol.engine.simulation import Simulation, check_options, check_periods, count_steps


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
    model = _with_consent(model)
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


def _with_consent(model: Model) -> Model:
    """有自訂程式碼時，回傳另外建立且已經同意的模型；只能用來檢查，不可執行。"""
    if model.pending_code:
        model = parse_model(dump_model(model), model.registry).model
        model.approve_code(model.pending_code)
    return model


def plan_to_check(model: Model) -> Plan | None:
    """供 ``check_settings`` 使用的計畫；模型有錯誤時為 None。不可用來執行。"""
    try:
        return compile_model(_with_consent(model))
    except LabControlError:
        return None


def check_settings(settings: SimulationSettings) -> int:
    """檢查和模型無關的模擬設定，回傳步數；不合規定時丟出錯誤。"""
    step = check_options(settings.step, settings.solver, settings.rtol, settings.atol)
    return count_steps(settings.stop_time, step)


def sampling_problem(plan: Plan, settings: SimulationSettings) -> LabControlError | None:
    """已通過 ``check_settings`` 的步長不能整除模組的取樣時間時，回傳原因。"""
    try:
        check_periods(plan, exact_seconds(settings.step))
    except LabControlError as error:
        return error
    return None


def count_text(model: Model) -> str:
    """模組與連線的個數；有子系統時另外列出包含內層的總數。"""
    text = f"{len(model.nodes)} 個模組、{len(model.connections)} 條連線"
    total = sum(1 for _ in model.walk())
    return text if total == len(model.nodes) else f"{text}（含子系統內共 {total} 個模組）"


def code_listing(model: Model) -> str:
    """尚未同意的自訂程式碼全文。每行都有行號，程式碼無法假冒成其他內容。"""
    lines = []
    names = {path: name for path, name, _ in model.walk()}
    for path, code in model.pending_code.items():
        type_id = model.find(path).type_id
        lines.append(visible(f"模組「{names[path]}」（{type_id}）的程式碼："))
        # 換行的規則與 Python 相同。
        for number, line in enumerate(re.split(r"\r\n|\r|\n", code), 1):
            lines.append(f"{number:5} | {visible(line)}")
        lines.append("")
    return "\n".join(lines[:-1])
