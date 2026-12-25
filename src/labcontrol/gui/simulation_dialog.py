"""修改模擬設定：求解器、步長、結束時間與容許誤差。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout, QWidget

from labcontrol.apps.checking import check_settings, sampling_problem
from labcontrol.apps.paramtext import normalized, parse_number
from labcontrol.core.errors import LabControlError
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.engine.compiler import Plan
from labcontrol.engine.solvers import FIXED_STEP_SOLVERS, SOLVER_LABELS
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.gui.property_form import PropertyForm

_DEFAULT = SimulationSettings()
_TOLERANCES = {"rtol": "相對容許誤差", "atol": "絕對容許誤差"}
_SPECS = (
    ParamSpec("solver", "求解器", _DEFAULT.solver, ParamKind.CHOICE, choices=SOLVER_LABELS),
    ParamSpec("step", "步長（秒）", _DEFAULT.step, ParamKind.TEXT, description="例如 0.01 或 1/3"),
    ParamSpec(
        "stop_time",
        "結束時間（秒）",
        _DEFAULT.stop_time,
        ParamKind.TEXT,
        description="須是步長的整數倍，例如 10",
    ),
    ParamSpec("rtol", _TOLERANCES["rtol"], _DEFAULT.rtol, description="例如 1e-6"),
    ParamSpec("atol", _TOLERANCES["atol"], _DEFAULT.atol, description="例如 1e-9"),
)
_FIXED = "定步長：每次都前進一個步長，不使用容許誤差，也不尋找兩步之間的切換時刻。"
_VARIABLE = (
    "變步長：步長是最大的間隔，求解器在其中自行縮小，使誤差符合容許誤差；"
    "切換發生在兩步之間時，會在該時刻多計算一次。"
)
_MANY = 10**12  # 超過時不列出實際的步數


class SimulationDialog(QDialog):
    """按「套用」時才修改。

    ``plan`` 用來檢查步長能否整除模組的取樣時間；模型有錯誤時為 None，不檢查這一項。
    ``apply`` 接受新的設定。
    """

    def __init__(
        self,
        settings: SimulationSettings,
        plan: Plan | None,
        apply: Callable[[SimulationSettings], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("模擬設定")
        self.resize(480, 360)
        self._plan, self._apply = plan, apply
        self.form = PropertyForm(_SPECS)
        self.form.fill({spec.name: getattr(settings, spec.name) for spec in _SPECS})
        self.about = plain_label()
        self.message = Hint()
        buttons = QDialogButtonBox()
        self.apply_button = buttons.addButton("套用", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.setDefault(True)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.form)
        layout.addWidget(self.about)
        layout.addWidget(self.message)
        layout.addStretch(1)
        layout.addWidget(buttons)
        self.form.edited.connect(self._explain)
        self._explain()

    def settings(self) -> SimulationSettings:
        """欄位的內容；不合規定時丟出說明原因的錯誤。"""
        solver = self.form.raw("solver")
        if solver is None:  # 檔案中的求解器不存在
            raise ParameterError("還沒有選擇求解器", fix="選擇其中一項")
        settings = SimulationSettings(
            solver,
            normalized(self.form.raw("step")),
            normalized(self.form.raw("stop_time")),
            **{name: parse_number(self.form.raw(name), what) for name, what in _TOLERANCES.items()},
        )
        check_settings(settings)
        return settings

    def _explain(self) -> None:
        solver = self.form.raw("solver")
        self.about.setText(
            "" if solver is None else _FIXED if solver in FIXED_STEP_SOLVERS else _VARIABLE
        )
        try:
            settings = self.settings()
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        problem = None if self._plan is None else sampling_problem(self._plan, settings)
        if problem is not None:
            text = f"可以套用，但模型要配合修改才能執行。\n{problem}"
            self.message.show_text(text, problem=True)
            return
        count = check_settings(settings)
        self.message.show_text(
            f"共 {count:,} 步" if count <= _MANY else "超過一兆步，計算時間會非常長"
        )

    def accept(self) -> None:
        try:
            settings = self.settings()
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        self._apply(settings)
        super().accept()
