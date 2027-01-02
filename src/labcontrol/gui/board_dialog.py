"""選擇由控制板計算的子系統、執行方式與連接埠，並可儲存要燒錄的控制器程式。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.board import BoardChoice, BoardLink, examine_lockstep, subsystems
from labcontrol.apps.controller_code import (
    UNO_MEMORY,
    ControllerCode,
    generate_controller,
    save_controller,
)
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.gui.device_dialog import Selection, Sources
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.drivers import DriverRegistry, load_drivers

_ABOUT = (
    "受控體由電腦模擬，控制器由控制板計算，用來確認燒錄的程式和模擬相同。控制板不驅動任何腳位。\n"
    "先儲存控制器程式，和韌體一起燒錄；修改模型的參數後須重新燒錄。連接時資料會送到所選的"
    "位置；使用序列埠時，控制板可能重新開機。只選擇確定是控制板的位置。"
    "經由網路時內容沒有加密，只能用於受信任的網路。"
)
_MODES = (
    ("鎖步：等控制板算完才前進，不代表即時效能", False),
    ("即時：配合實際時間，量測週期與逾時", True),
)


class BoardDialog(QDialog):
    """按「連接」後，``choice`` 是選擇的內容，``link`` 是正在連接的控制板。"""

    def __init__(
        self,
        model: Model,
        settings: SimulationSettings,
        choice: BoardChoice,
        parent: QWidget | None = None,
        *,
        folder: Path | None = None,
        drivers: DriverRegistry | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("由控制板計算控制器")
        self.resize(720, 430)
        self._model, self._settings, self._folder = model, settings, folder
        self.link: BoardLink | None = None
        self._code: ControllerCode | None = None  # 可以產生的程式，即使目前的設定不能執行
        self._problem: LabControlError | None = None  # 這個子系統不能執行的原因

        self.system, self.mode = QComboBox(), QComboBox()
        self.system.setAccessibleName("由控制板計算的子系統")
        for path, name in subsystems(model).items():
            self.system.addItem(visible(name), path)
        self.system.setCurrentIndex(max(self.system.findData(choice.path), 0))
        self.system.setEnabled(self.system.count() > 0)
        self.mode.setAccessibleName("執行方式")
        for text, realtime in _MODES:
            self.mode.addItem(text, realtime)
        self.mode.setCurrentIndex(int(choice.realtime))
        self.sources = Sources(
            load_drivers() if drivers is None else drivers,
            None,
            Selection(driver=choice.driver, address=choice.address),
        )
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.program = Hint()  # 要燒錄的程式
        self.program.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton(
            "儲存控制器程式…", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.save_button.setAutoDefault(False)
        self.save_button.setToolTip("產生 controller.cpp，放進韌體的資料夾後燒錄")
        self.connect_button = buttons.addButton("連接", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        self.save_button.clicked.connect(self.save_program)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        rows = QFormLayout()
        rows.addRow("子系統", self.system)
        rows.addRow("執行方式", self.mode)
        layout = QVBoxLayout(self)
        layout.addWidget(plain_label(_ABOUT))
        layout.addLayout(rows)
        layout.addWidget(self.sources)
        layout.addWidget(self.program)
        layout.addWidget(self.message, 1)
        layout.addWidget(buttons)

        self.system.currentIndexChanged.connect(self._examine)
        self.mode.currentIndexChanged.connect(self._examine)
        self.sources.changed.connect(self._explain)
        self._examine()

    @property
    def choice(self) -> BoardChoice:
        driver, address = self.sources.key
        path = self.system.currentData() or ""
        return BoardChoice(path, self.mode.currentData(), driver or "", address)

    def _examine(self) -> None:
        """檢查子系統；只和模型有關，因此輸入連接埠時不重做。"""
        choice, self._code, self._problem = self.choice, None, None
        try:
            if not choice.path:
                raise LabControlError(
                    "模型中沒有子系統",
                    fix="在方塊圖選取控制器的模組，收成子系統後再使用這個功能",
                )
            self._code = generate_controller(self._model, choice.path)
            examine_lockstep(self._model, self._settings, choice.path, realtime=choice.realtime)
        except LabControlError as error:
            self._problem = error
        self._explain()

    def _explain(self) -> None:
        code, issue = self._code, self.sources.issue
        self.save_button.setEnabled(code is not None)
        self.connect_button.setEnabled(self._problem is None and issue is None)
        text = ""
        if code is not None:
            text = f"控制器程式的識別碼是 {code.id:08x}，取樣週期 {float(code.period):g} 秒。"
            if code.skipped:
                text += f"\n控制板不執行只記錄訊號的模組：{'、'.join(code.skipped)}"
            if code.memory > UNO_MEMORY:
                text += (
                    f"\n最多使用 {code.memory} 個位元組的記憶體，超過 Uno 與 Nano 可用的"
                    f"約 {UNO_MEMORY} 個；改用 ESP32，或減少狀態與係數"
                )
        self.program.show_text(text)
        found = [str(problem) for problem in (self._problem, issue) if problem is not None]
        self.message.show_text(
            "\n\n".join(found) or "可以連接；連接後會比對控制板上的程式和模型是否相符。",
            problem=bool(found),
        )

    def save_program(self) -> None:
        folder = self._folder or Path()
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存控制器程式", str(folder / "controller.cpp"), "C++ 程式 (*.cpp)"
        )
        if not path:
            return
        try:
            save_controller(path, self._code)
        except LabControlError as error:
            box = QMessageBox(
                QMessageBox.Icon.Warning, "無法儲存控制器程式", visible(str(error)), parent=self
            )
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.exec()

    def accept(self) -> None:
        if not self.connect_button.isEnabled():  # 按 Enter 也不可略過
            return
        self.link = BoardLink(self.sources.driver, self.choice.address, self.sources.given_secrets)
        super().accept()
