"""工作區中的線性系統：名稱、系統與說明，和變數一起存放。"""

from __future__ import annotations

from dataclasses import dataclass

from labcontrol.analysis.systems import Form, LinearSystem
from labcontrol.analysis.workspace import WorkspaceError, checked_name


@dataclass(frozen=True, eq=False)
class NamedSystem:
    """建立後不可修改。``note`` 是給人看的說明，例如系統的來源。"""

    name: str
    system: LinearSystem
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", checked_name(self.name))
        if not isinstance(self.system, LinearSystem):
            raise WorkspaceError(
                f"「{self.name}」不是線性系統",
                fix="使用 transfer_function、zero_pole_gain 或 state_space 建立",
            )
        if not isinstance(self.note, str):
            raise WorkspaceError(f"系統「{self.name}」的說明不是文字", fix="改用文字")

    def describe(self) -> str:
        return describe_system(self.system)


def describe_system(system: LinearSystem) -> str:
    """種類與大小，例如「連續系統，轉移函數，2 階」。"""
    period = system.sample_time
    parts = ["連續系統" if period is None else f"離散系統（{period:.6g} s）", system.form.value]
    parts.append(f"{system.order} 階")
    if system.form is Form.MATRICES:
        parts.append(f"{system.inputs} 個輸入、{system.outputs} 個輸出")
    return "，".join(parts)
