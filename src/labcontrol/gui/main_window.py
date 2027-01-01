"""主視窗：新增、開啟與儲存模型檔，並控制執行。只放已經能用的功能，未完成的功能不出現在介面上。"""

from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Mapping
from contextlib import closing, suppress
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from labcontrol import __version__
from labcontrol.apps.adjustments import Adjustment, relocated, unchanged
from labcontrol.apps.board import examine_lockstep, prepare_lockstep
from labcontrol.apps.checking import (
    Notice,
    blocks_named,
    count_text,
    describe,
    describe_error,
    examine,
    plan_to_check,
    prepare,
)
from labcontrol.apps.hardware import needs
from labcontrol.apps.levels import Moves, relocate, reversed_moves
from labcontrol.apps.lockstep import program_problem
from labcontrol.apps.panelfile import SUFFIX as PANEL_SUFFIX
from labcontrol.apps.panelfile import (
    PanelFile,
    PanelFileError,
    bound_names,
    dump_panel,
    load_panel,
    panel_path,
    relocated_names,
    renamed,
    save_panel,
)
from labcontrol.apps.paramtext import describe_param
from labcontrol.apps.partlibrary import Part, PartLibrary, compare, new_values
from labcontrol.apps.partlibrary import default_folder as default_parts_folder
from labcontrol.apps.recovery import Leftover, Origin, RecoveryStore, Snapshot
from labcontrol.apps.redesign import Target, targets, updated
from labcontrol.apps.userlibrary import UserLibrary, default_folder, notices, uses
from labcontrol.apps.workbench import SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.files import fingerprint, fingerprint_of, keep_copy
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import (
    SUFFIX,
    ModelFile,
    ModelFileError,
    SimulationSettings,
    dump_model,
    load_model,
    save_model,
)
from labcontrol.engine.execution import Execution, RunState, RunStatus
from labcontrol.engine.pacing import CycleStats
from labcontrol.engine.recording import Result
from labcontrol.gui.board_bar import BoardBar
from labcontrol.gui.board_dialog import BoardDialog
from labcontrol.gui.code_dialog import CodeDialog
from labcontrol.gui.device_bar import DeviceBar
from labcontrol.gui.device_dialog import DeviceDialog, Setup
from labcontrol.gui.device_manager import DeviceManager
from labcontrol.gui.diagram_view import EXTERNAL, DiagramView
from labcontrol.gui.file_prompts import FilePrompts
from labcontrol.gui.message_panel import MessagePanel
from labcontrol.gui.panel_view import PanelView
from labcontrol.gui.parts_dialog import PartsDialog, PartTarget
from labcontrol.gui.placing_dialog import ExistingBlocks
from labcontrol.gui.signal_table import SignalTable
from labcontrol.gui.waveform import Waveform
from labcontrol.gui.workspace_window import WorkspaceWindow

if TYPE_CHECKING:
    from labcontrol.apps.modelsource import ModelCopy

SPEEDS = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, None)
_REFRESH_MS = 50
# 計算與介面輪流使用直譯器的間隔（秒）。畫一次圖要交接近百次，用預設的 5 毫秒時，
# 不限速執行會讓介面停頓將近 1 秒；量測結果見 docs/TESTING.md。
_SWITCH_INTERVAL = 0.0005
# 關閉視窗時等待目前這一步算完的上限（秒）；算不完時執行緒隨程式結束。
_CLOSE_TIMEOUT = 1.0
# 關閉視窗時等待裝置確認安全值的上限（秒）；超過時提醒使用者切斷動力。
_DEVICE_TIMEOUT = 5.0
_UNTITLED = "未命名"
_MODEL_FILTER = f"LabControl 模型檔 (*{SUFFIX});;所有檔案 (*)"
_PANEL_FILTER = f"LabControl 面板檔 (*{PANEL_SUFFIX});;所有檔案 (*)"
_MESSAGE_MS = 5000  # 狀態列暫時訊息的顯示時間
_RECOVERY_MS = 10_000  # 內容改變後，最久多少時間內寫入復原檔


class MainWindow(FilePrompts, QMainWindow):
    def __init__(
        self, recovery_folder: Path | None = None, library_folder: Path | None = None
    ) -> None:
        """``recovery_folder`` 是自動復原檔的資料夾；沒有指定時不使用自動復原。

        ``library_folder`` 是使用者模組庫的資料夾；沒有指定時使用預設的位置。
        """
        super().__init__()
        sys.setswitchinterval(_SWITCH_INTERVAL)
        self.resize(1200, 760)
        self._registry = load_library()
        self._library = UserLibrary(library_folder or default_folder(), self._registry)
        self._parts: PartLibrary | None = None  # 元件規格庫，第一次使用時才讀取
        self._library_notices: tuple[Notice, ...] = ()  # 模型和模組庫不同的地方
        self._update_notices: tuple[Notice, ...] = ()  # 更新使用者模組的影響，下次編輯後清除
        self._path: Path | None = None  # 模型存檔的位置；還沒有模型或沒有存檔時是 None
        self._digest: str | None = None  # 模型檔在開啟或存檔時的指紋
        self._saved_text: str | None = None  # 上次存檔或開啟時的內容
        self._model_modified = False
        self._opened: ModelFile | None = None
        self._execution: Execution | None = None
        # ``_execution`` 使用的裝置或控制板；None 表示使用模擬值，全部由電腦計算
        self._linked = None
        self._board_link = None  # 上次更新畫面時可以使用的控制板
        self._device_setup: Setup | None = None  # 上次填寫的裝置設定，不存檔
        # 裝置或控制板已連線，但模型不能用它執行的原因
        self._device_problem: tuple[Notice, ...] = ()
        self._speed_before: int | None = None  # 固定倍速之前的選擇
        self._notices: tuple[Notice, ...] = ()
        self._file_notices: tuple[Notice, ...] = ()  # 開啟檔案時的說明，編輯模型後仍保留
        # 編輯模型前調整的參數，準備好模擬時套用
        self._adjusted: dict[str, dict[str, Adjustment]] = {}
        # 正在以設計的結果更新的模組與參數；這些參數不再使用操作面板的調整，即使模型的值沒有改變
        self._designed: tuple[str, frozenset[str]] = ("", frozenset())
        self._panel_path: Path | None = None  # 面板存檔的位置；還沒存檔時是 None
        self._panel_digest: str | None = None
        self._panel_notices: tuple[Notice, ...] = ()
        self._store = None if recovery_folder is None else RecoveryStore(recovery_folder)
        self._recovered: tuple[Notice, ...] = ()  # 內容是取回的，存檔後清除
        self._recovery_problem: tuple[Notice, ...] = ()
        self._moves: list[Moves] = []  # 模型存檔後改變的路徑；放棄改變時，面板的綁定須改回來
        self._block_names: dict[str, str] = {}  # 面板綁定的模組，存檔或加入時的名稱
        self._breakpoint_notices: tuple[Notice, ...] = ()  # 沒有作用的斷點
        self._unused_notices: tuple[Notice, ...] = ()  # 控制板沒有使用的調整
        self._hit_notices: tuple[Notice, ...] = ()  # 目前觸發的斷點
        self._outcome: tuple[Notice, ...] = ()  # 上次執行的結果，下次執行或編輯後清除
        self._hit_at: tuple = ()  # 上面的內容是哪些斷點、在哪一個時刻
        self._hold = False  # 使用者要求停在每一步，或斷點觸發；單步計算中也視為暫停，按鈕才不會閃爍
        self._stopping = False
        self._decimals = 2
        self._workspace: WorkspaceWindow | None = None  # 第一次使用時才建立

        self.diagram = DiagramView(self._registry, self._library)
        self._build_actions()
        self._build_central()
        self._build_status_bar()
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setInterval(_RECOVERY_MS)
        self._recovery_timer.setSingleShot(True)
        self._recovery_timer.timeout.connect(self._write_recovery)
        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_MS)
        self._timer.timeout.connect(self._refresh)
        self._show_model()

    # --- 建立畫面 ---

    def _build_actions(self) -> None:
        def action(text: str, shortcut: str | None, slot) -> QAction:
            item = QAction(text, self)
            if shortcut:
                item.setShortcut(QKeySequence(shortcut))
                item.setToolTip(f"{text}（{shortcut}）")
            if slot is not None:
                item.triggered.connect(slot)
            return item

        self.new_action = action("新增模型", "Ctrl+N", self.new_model)
        self.new_action.setIconText("新增")
        self.open_action = action("開啟模型檔…", "Ctrl+O", self.choose_file)
        self.open_action.setIconText("開啟")
        self.save_action = action("儲存", "Ctrl+S", self.save)
        self.save_action.setToolTip("儲存模型與操作面板，沒有改變的檔案不會改寫（Ctrl+S）")
        self.save_as_action = action("另存模型…", "Ctrl+Shift+S", self.save_as)
        self.recover_action = action("取回未儲存的內容…", None, self.choose_recovery)
        self.recover_action.setToolTip("取回程式異常結束前自動保存的內容")
        self.open_panel_action = action("開啟面板檔…", None, self.choose_panel)
        self.save_panel_action = action("儲存面板", None, self.save_panel)
        self.save_panel_as_action = action("另存面板…", None, self.save_panel_as)
        self.run_action = action("執行", "F5", self.run_model)
        self.pause_action = action("暫停", "F6", self.pause_model)
        self.step_action = action("單步", "F10", self.step_model)
        # 按住不放時不重複，才不會在到達結束時間後又重新開始。
        self.step_action.setAutoRepeat(False)
        self.stop_action = action("停止", "Shift+F5", self.stop_model)
        self.quit_action = action("結束", "Ctrl+Q", self.close)
        self.next_action = action("下一個問題", "F8", None)
        self.previous_action = action("上一個問題", "Shift+F8", None)
        self.clear_breakpoints_action = action(
            "清除所有斷點", None, self.diagram.canvas.diagram.clear_breakpoints
        )
        self.side_action = action("並排檢視", "F9", None)
        self.side_action.setCheckable(True)
        self.side_action.setToolTip("同時顯示方塊圖、操作面板與波形圖（F9）")
        self.side_action.toggled.connect(self._show_side_by_side)
        self.workspace_action = action("工作區", "Ctrl+Shift+W", self.show_workspace)
        self.workspace_action.setToolTip("檢視、繪圖與儲存計算用的變數（Ctrl+Shift+W）")
        self.console_action = action("Python 主控台", None, self.show_console)
        self.console_action.setToolTip("在工作區視窗中執行 Python 程式與腳本")
        self.about_action = action("關於 LabControl", None, self.show_about)
        self.settings_action = action("模擬設定…", "Ctrl+E", self.diagram.edit_simulation)
        self.settings_action.setIconText("模擬設定")
        self.settings_action.setToolTip("修改求解器、步長、結束時間與容許誤差（Ctrl+E）")
        self.board_action = action("由控制板計算控制器…", None, self._set_up_board)
        self.devices_action = action("裝置管理…", None, self._manage_devices)
        self.devices_action.setToolTip("新增、修改與刪除裝置設定，並查看驅動的情形；不會連線")
        self.store_action = action("存入模組庫…", None, self.diagram.canvas.request_store)
        self.store_action.setToolTip("把選取的子系統存成檔案，在其他模型重複使用")
        self.update_action = action("更新使用者模組…", None, self._update_modules)
        self.parts_action = action("元件規格庫…", "Ctrl+K", self.diagram.canvas.request_parts)
        self.parts_action.setToolTip("查看元件的數值與來源，並填入選取的模組（Ctrl+K）")
        self.reload_action = action("重新讀取模組庫", None, self._reload_library)
        self.diagram.canvas.diagram.selectionChanged.connect(self._show_library_actions)
        controls = [self.run_action, self.pause_action, self.step_action, self.stop_action]

        panel = [self.open_panel_action, self.save_panel_action, self.save_panel_as_action]
        files = self.menuBar().addMenu("檔案")
        files.addActions([self.new_action, self.open_action])
        files.addSeparator()
        files.addActions([self.save_action, self.save_as_action])
        files.addSeparator()
        files.addActions(panel)
        files.addSeparator()
        files.addAction(self.recover_action)
        files.addSeparator()
        files.addAction(self.quit_action)
        simulation = self.menuBar().addMenu("模擬")
        simulation.addActions(controls)
        simulation.addSeparator()
        simulation.addActions([self.settings_action, self.board_action, self.devices_action])
        simulation.addSeparator()
        simulation.addActions([self.next_action, self.previous_action])
        simulation.addSeparator()
        simulation.addAction(self.clear_breakpoints_action)
        self.menuBar().addMenu("檢視").addActions(
            [self.side_action, self.workspace_action, self.console_action]
        )
        library = self.menuBar().addMenu("模組庫")
        library.addActions([self.store_action, self.update_action])
        library.addSeparator()
        library.addAction(self.reload_action)
        library.addSeparator()
        library.addAction(self.parts_action)
        self.menuBar().addMenu("說明").addAction(self.about_action)

        bar = self.addToolBar("執行控制")
        bar.setMovable(False)
        bar.toggleViewAction().setEnabled(False)  # 不讓工具列被隱藏後找不回來
        bar.addActions([self.new_action, self.open_action, self.save_action])
        bar.addSeparator()
        bar.addActions(controls)
        bar.addSeparator()
        bar.addWidget(QLabel(" 倍速 "))
        self.speed_box = QComboBox()
        for speed in SPEEDS:
            self.speed_box.addItem("不限速" if speed is None else f"{speed:g} 倍", speed)
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.setToolTip("1 倍與實際時間相同；不影響計算結果")
        self.speed_box.currentIndexChanged.connect(self._change_speed)
        bar.addWidget(self.speed_box)
        self.endless_box = QCheckBox("持續執行")
        self.endless_box.setToolTip("到達結束時間後不停止，直到按「停止」；不會寫回模型檔")
        self.endless_box.toggled.connect(self._change_stop_time)
        bar.addWidget(self.endless_box)
        bar.addAction(self.settings_action)
        bar.addActions([self.side_action, self.workspace_action])

    def _build_central(self) -> None:
        welcome = QLabel(
            "還沒有開啟模型\n\n按「新增」由空白的方塊圖開始，或按「開啟」選擇模型檔，"
            "例如專案 examples 資料夾中的範例。"
        )
        welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome.setWordWrap(True)

        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)  # 檔名不可被當成 HTML
        self.summary.setWordWrap(True)
        self.waveform = Waveform()
        self.diagram.settings_changed.connect(self._change_settings)
        self.diagram.relocated.connect(self._relocate)
        self.diagram.edited.connect(self._model_edited)
        self.diagram.touched.connect(self._check_modified)
        self.diagram.edit_requested.connect(self._edit_block)
        self.diagram.panel_requested.connect(self._add_to_panel)
        self.diagram.canvas.parts_requested.connect(self._show_parts)
        self.diagram.failed.connect(self._show_error)
        self.diagram.library_changed.connect(self._compare_library)
        self.diagram.breakpoints_changed.connect(self._apply_breakpoints)
        self.views = QTabWidget()
        self.views.addTab(self.waveform, "波形圖")
        self.views.addTab(self.diagram, "方塊圖")
        self.table = SignalTable()
        self.panel = PanelView()
        self.panel.failed.connect(self._show_error)
        self.panel.changed.connect(self._refresh)
        self.panel.located.connect(self._reveal)
        self.panel.panel.history_changed.connect(self._show_files)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.table, "訊號目前值")
        self.tabs.addTab(self.panel, "操作面板")
        signals = QSplitter(Qt.Orientation.Horizontal)
        signals.addWidget(self.views)
        self.side = QSplitter(Qt.Orientation.Vertical)  # 並排檢視時，波形圖在操作面板下方
        self.side.addWidget(self.tabs)
        self.side.setChildrenCollapsible(False)
        signals.addWidget(self.side)
        signals.setStretchFactor(0, 5)
        signals.setStretchFactor(1, 3)
        signals.setSizes([680, 500])  # 操作面板可排成兩欄
        signals.setChildrenCollapsible(False)
        self.messages = MessagePanel()
        self.messages.located.connect(self._reveal)
        self.next_action.triggered.connect(self.messages.go_on)
        self.previous_action.triggered.connect(self.messages.go_back)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(signals)
        splitter.addWidget(self.messages)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 150])  # 至少看得到三項訊息
        splitter.setChildrenCollapsible(False)  # 訊息不可被收起而看不到
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.summary)
        layout.addWidget(splitter, 1)

        self.pages = QStackedWidget()
        self.pages.addWidget(welcome)
        self.pages.addWidget(page)
        self.device_bar = DeviceBar()
        self.device_bar.setup_requested.connect(self._set_up_device)
        self.device_bar.changed.connect(self._device_changed)
        self.board_bar = BoardBar()
        self.board_bar.changed.connect(self._board_changed)
        whole = QWidget()
        outer = QVBoxLayout(whole)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.device_bar)  # 沒有開啟模型時也看得到緊急停止
        outer.addWidget(self.board_bar)
        outer.addWidget(self.pages, 1)
        self.setCentralWidget(whole)

    def _show_side_by_side(self, together: bool) -> None:
        """波形圖移到操作面板下方，方塊圖因此不會被它蓋住；取消時移回分頁。"""
        if together:
            self.views.removeTab(self.views.indexOf(self.waveform))
            self.side.addWidget(self.waveform)
            self.waveform.show()  # 原本可能是沒有顯示的分頁
            half = self.side.height() // 2
            self.side.setSizes([half, half])
            self.tabs.setCurrentWidget(self.panel)
        else:
            self.views.insertTab(0, self.waveform, "波形圖")

    def _build_status_bar(self) -> None:
        self.state_label, self.time_label, self.speed_label = QLabel(), QLabel(), QLabel()
        for label in (self.state_label, self.time_label, self.speed_label):
            self.statusBar().addWidget(label)
        self.statusBar().addPermanentWidget(QLabel(f"版本 {__version__}"))

    # --- 新增與開啟 ---

    def start(self, model: str | None = None) -> None:
        """程式啟動時：先詢問是否取回未儲存的內容，再開啟指定的模型檔。"""
        self.offer_recovery()
        if model is not None and not self._is_current(model):  # 剛取回的就是這個檔案時，不必再開啟
            self.open_file(model)

    def new_model(self) -> bool:
        """由空白的模型開始；第一次存檔時才決定位置。執行中不能新增。"""
        if self._active or not self._may_discard():
            return False
        self._reset_panel()
        self._file_notices = ()
        self._use(None, ModelFile(Model(self._registry), SimulationSettings()))
        self.views.setCurrentWidget(self.diagram)
        return True

    def choose_file(self) -> None:
        folder = "" if self._path is None else str(self._path.parent)
        path, _ = QFileDialog.getOpenFileName(self, "開啟模型檔", folder, _MODEL_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str | os.PathLike[str]) -> bool:
        """開啟模型檔；失敗時顯示原因並保留目前的模型。執行中不能開啟。

        有未儲存的改變時先詢問；檔案有問題時不必問。重新開啟同一個檔案時保留面板的元件；其他檔案的識別碼可能指向不同的模組，因此清除，
        並載入旁邊同名的面板檔。
        """
        if self._active:
            return False
        try:
            digest = fingerprint(path)  # 在讀取之前：讀取途中被改過時，寧可多提醒一次
            opened = load_model(path, self._registry)
            same = self._is_current(path)
            asked = self._model_modified or (self.panel.panel.modified and not same)
            if asked:
                if not self._may_discard(panel=not same):
                    return False
                digest = fingerprint(path)
                opened = load_model(path, self._registry)  # 剛才可能存成同一個檔案
        except LabControlError as error:
            self._show_error("無法開啟模型檔", error)
            return False
        if not same:
            self._reset_panel()
        else:
            # 先前的名稱優先，存檔前每次重新開啟都會指出模組已改變。
            self._block_names = self._bound_names() | self._block_names
            for moves in reversed(self._moves):
                self._relocate_panel(opened.model, reversed_moves(moves))
        self._file_notices = ()
        if opened.upgraded_from is not None:
            text = f"檔案是第 {opened.upgraded_from} 版格式，已在記憶體中升級；磁碟上的檔案沒有改變"
            self._file_notices = (Notice(Severity.HINT, text),)
        self._use(Path(path), opened, digest)
        return True

    def _use(self, path: Path | None, opened: ModelFile, digest: str | None = None) -> None:
        """換成另一個模型。裝置的設定屬於原本的模型，因此中斷連線。"""
        self.device_bar.release()
        self.board_bar.release()
        self.board_bar.choice = replace(self.board_bar.choice, path="")
        self._device_setup = None
        self._path, self._opened, self._digest = path, opened, digest
        self._moves = []
        self._notices = examine(opened.model, opened.settings)
        self._execution, self._adjusted, self._update_notices = None, {}, ()
        self._library.reload()  # 上次讀取後可能又有新版
        self.diagram.palette_view.show_library(self._library)
        self._library_notices = self._compared()
        self.panel.set_execution(None, None)  # 載入的元件不可連到先前的模型
        self._panel_notices = self._renamed_notices()
        if path is not None and self._panel_path is None and not self.panel.panel.modified:
            self._load_panel_beside_model()
        self.diagram.set_model(opened.model, opened.settings)
        self._saved_text = self._model_text()  # 包含自動排列的位置：不是使用者的改變
        self._check_modified()
        self._show_model()
        self._prepare_early()

    def _is_current(self, path: str | os.PathLike[str]) -> bool:
        return _same_file(self._path, path)

    def _prepare_early(self) -> None:
        """執行前先列出訊號；含有自訂程式碼時，同意後才能準備。"""
        if self._runnable and not self._opened.model.pending_code:
            self._prepare()
            self._refresh()

    def _change_settings(self, settings: SimulationSettings) -> None:
        self._opened = replace(self._opened, settings=settings)

    def _relocate(self, moves: Moves) -> None:
        """收成子系統，或把它復原與重做後，面板的綁定與調整改用新的路徑。"""
        model = self._opened.model
        self._moves.append(moves)
        self._relocate_panel(model, moves)
        board = self.board_bar
        board.choice = replace(board.choice, path=relocate(board.choice.path, moves))
        items = [item for found in self._adjusted.values() for item in found.values()]
        self._adjusted = {}
        for item in items:
            item = relocated(item, model, moves)
            self._adjusted.setdefault(item.block_id, {})[item.spec.name] = item

    def _relocate_panel(self, model: Model, moves: Moves) -> None:
        self._block_names = relocated_names(self._block_names, model, moves)
        self.panel.relocate(model, moves)

    def _model_edited(self) -> None:
        """模型改變後重新檢查。先前的結果不再對應這個模型，因此清除；調整過的參數保留。

        已刪除的模組的調整也留著，復原刪除後才會一起回來；識別碼不重複使用，不會套用到其他模組。
        模型中的參數值改變時（修改、復原或重做），以模型的值為準，不再使用這個參數的調整。
        """
        self._keep_adjusted()
        self._execution = None
        self.device_bar.disable("模型已修改")  # 確認修改後，須由操作者重新啟用
        model = self._opened.model
        dropped = []
        path, designed = self._designed
        for block_id in {path for path, _, _ in model.walk()} & self._adjusted.keys():
            for item in list(self._adjusted[block_id].values()):
                by_design = block_id == path and item.spec.name in designed
                if by_design or not unchanged(model, item):
                    dropped.append(self._adjusted[block_id].pop(item.spec.name))
        self._notices = (*examine(model, self._opened.settings), *map(_dropped, dropped))
        self._library_notices, self._update_notices = self._compared(), ()
        self._show_model()
        self._prepare_early()

    def _keep_adjusted(self) -> None:
        """重新建立模擬之前，留下操作面板調整過的參數。"""
        for item in self.panel.adjusted:
            self._adjusted.setdefault(item.block_id, {})[item.spec.name] = item

    def _adjustments(self, path: str) -> list[Adjustment]:
        """操作面板對一個模組的調整，包含模型不能執行、還沒套用的。"""
        items = [*self._adjusted.get(path, {}).values()]
        return items + [item for item in self.panel.adjusted if item.block_id == path]

    def _edit_block(self, block_id: str) -> None:
        items = self._adjustments(block_id)
        self.diagram.edit_block(block_id, {item.spec.name: item.current for item in items})

    def _add_to_panel(self, block_id: str, port: str | None) -> None:
        """以方塊圖中選取的模組加入面板的元件。"""
        if self._execution is None:
            self.diagram.canvas.tell(self._panel_hint(False))
            return
        if port is None and self._execution.simulation.plan.is_external(block_id):
            self.diagram.canvas.tell(EXTERNAL)
            return
        self.tabs.setCurrentWidget(self.panel)
        self.panel.add_for((block_id, port))

    # --- 使用者模組庫 ---

    def _compared(self) -> tuple[Notice, ...]:
        """模型和模組庫不同的地方；都不影響模擬。"""
        if self._opened is None:
            return ()
        model = self._opened.model
        found = notices(model, self._library)
        if any(use.replaceable for use in uses(model, self._library)):
            text = "由選單「模組庫」的「更新使用者模組…」可以檢視差異並更新"
            found += (Notice(Severity.HINT, text),)
        return found

    def _compare_library(self) -> None:
        found = self._compared()
        if found != self._library_notices:
            self._library_notices = found
            self._show_messages()

    def _reload_library(self) -> None:
        self.diagram.reload_library()
        library = self._library
        text = f"模組庫有 {len(library.modules)} 個模組"
        if library.problems:
            text += f"，另有 {len(library.problems)} 個檔案無法使用，原因列在模組面板的後面"
        self.statusBar().showMessage(visible(f"{text}：{library.folder}"), _MESSAGE_MS)

    def _update_modules(self) -> None:
        if self._opened is None or self._active:
            return
        names = self._bound_names()
        lost = self.diagram.update_modules()
        if lost is None:
            return
        found = [
            Notice(
                Severity.WARNING,
                visible(
                    f"模組「{name}」更新後，無法判斷埠「{port}」對應哪一個埠，因此刪除了它的連線\n"
                    "修正方式：重新連接；也可以復原這次更新"
                ),
                blocks_named(self._opened.model, name),
            )
            for name, port in lost
        ]
        # 內層的識別碼可能已經屬於另一個模組，綁定它的面板元件要由使用者確認。
        self._update_notices = (*found, *self._renamed_notices(names))
        self._show_messages()

    def _show_library_actions(self) -> None:
        self.store_action.setEnabled(self.diagram.canvas.can_store())
        self.update_action.setEnabled(not self._active and self._opened is not None)

    # --- 儲存 ---

    def _model_text(self) -> str | None:
        """目前的內容存檔後的文字；不能存檔時是 None。"""
        try:
            return dump_model(self._opened.model, self._opened.settings)
        except LabControlError:
            return None

    def _check_modified(self) -> None:
        """比較存檔的文字，因此復原到存檔時的樣子就不需要存檔。"""
        if self._opened is None:
            return
        self._model_modified = self._model_text() != self._saved_text
        self._show_files()

    def save(self) -> bool:
        """儲存有改變的模型與面板；還沒有檔案時先詢問位置。回傳是否全部存好。"""
        if self._opened is None:
            return False
        if self._path is None:
            return self.save_as()
        written = self._model_modified
        if written and not self._write_model(self._path):
            return False
        if not self._save_panel_beside():
            return False
        self._tell_saved(model=written)
        return True

    def save_as(self) -> bool:
        """模型改存到其他位置，面板也另存成同名的檔案；原有的檔案不變。"""
        if self._opened is None:
            return False
        suggested = self._path or Path(_UNTITLED + SUFFIX)
        path = self._choose_path("儲存模型", suggested, _MODEL_FILTER, SUFFIX)
        if path is None:
            return False
        moved = not self._is_current(path)
        if not self._write_model(path):
            return False
        if moved:
            self._panel_path = None
            panel, beside = self.panel.panel, panel_path(path)
            if panel.items:
                panel.mark_unsaved()
            else:
                panel.mark_saved()
                if beside.is_file():
                    text = (
                        f"旁邊已有同名的面板檔「{beside.name}」，下次開啟這個模型時會自動載入\n"
                        "修正方式：不需要時改名或刪除它"
                    )
                    self._panel_notices = (Notice(Severity.WARNING, visible(text)),)
                    self._show_messages()
        if not self._save_panel_beside():
            return False
        self._tell_saved(model=True)
        return True

    def _save_panel_beside(self) -> bool:
        """面板有改變時存檔；沒有指定過位置時和模型檔同名，不會未經詢問就取代既有的檔案。"""
        if not self.panel.panel.modified:
            return True
        if self._panel_path is None and panel_path(self._path).exists():
            return self.save_panel_as()
        return self._write_panel(self._panel_path or panel_path(self._path))

    def _write_model(self, path: Path) -> bool:
        opened, kept = self._opened, None
        old = opened.upgraded_from
        try:
            if path.suffix.lower() == PANEL_SUFFIX:
                raise ModelFileError(
                    f"「{path.name}」是面板檔的名稱，存檔會取代面板", fix=f"改用副檔名 {SUFFIX}"
                )
            if self._is_current(path) and not self._may_replace(path, self._digest):
                return False
            if old is not None and self._is_current(path) and path.exists():
                answer = self._ask_to_keep(old)
                if answer == QMessageBox.StandardButton.Cancel:
                    return False
                if answer == QMessageBox.StandardButton.Yes:
                    kept = self._keep_original(path, old)
            save_model(path, opened.model, opened.settings)
        except LabControlError as error:
            self._show_error("無法儲存模型檔", error)
            return False
        self._path, self._opened = path, replace(opened, upgraded_from=None)
        self._moves = []
        self._saved_text = self._model_text()
        self._digest = fingerprint_of(self._saved_text.encode())
        self._check_modified()
        if old is not None:
            self._file_notices = ()
            if kept is not None:
                text = visible(f"升級前的檔案保留為「{kept.name}」")
                self._file_notices = (Notice(Severity.HINT, text),)
            self._show_messages()
        return True

    def _tell_saved(self, *, model: bool) -> None:
        """``model`` 表示這次寫入了模型檔，因此說明面板調整過的參數不在其中。"""
        text = f"已儲存：{self._path.name}"
        if self._panel_path is not None:
            text += f"、{self._panel_path.name}"
        count = self._adjusted_count
        if model and count:
            text += f"（操作面板調整過的 {count} 個參數不會寫入模型）"
        self.statusBar().showMessage(visible(text), _MESSAGE_MS)

    def _keep_original(self, path: Path, version: int) -> Path:
        try:
            return keep_copy(path, f"v{version}")
        except OSError as error:
            raise ModelFileError(
                f"無法保留原檔「{path.name}」，因此沒有存檔：{error.strerror or error}",
                fix="確認資料夾有寫入權限，且磁碟還有空間；也可以用「另存模型…」存成其他名稱",
            ) from error

    def _may_discard(self, *, panel: bool = True) -> bool:
        """有未儲存的改變時先詢問；回傳是否可以繼續。``panel`` 表示面板也會被換掉。"""
        panel = panel and self.panel.panel.modified
        names = ["模型"] * self._model_modified + ["操作面板"] * panel
        if not names:
            return True
        answer = self._ask_to_save("與".join(names))
        if answer == QMessageBox.StandardButton.Save:
            return self.save() if panel or self._path is None else self._write_model(self._path)
        return answer == QMessageBox.StandardButton.Discard

    def _ask_to_keep(self, version: int) -> int:
        buttons = QMessageBox.StandardButton
        text = (
            f"這個檔案是第 {version} 版格式，存檔後舊版的 LabControl 無法開啟。\n"
            "要在旁邊保留一份原檔嗎？"
        )
        labels = {buttons.Yes: "保留原檔", buttons.No: "不保留", buttons.Cancel: "取消存檔"}
        return self._ask("儲存舊版格式的檔案", text, labels)

    # --- 自動復原 ---

    @property
    def _unsaved(self) -> bool:
        return self._opened is not None and (self._model_modified or self.panel.panel.modified)

    def _keep_recovery(self) -> None:
        """有未儲存的改變時，稍後寫入復原檔；存檔、復原或放棄後立即刪除，才不會取回過時的內容。"""
        if self._unsaved:
            if self._store is not None and not self._recovery_timer.isActive():
                self._recovery_timer.start()
            return
        self._recovery_timer.stop()
        problem: tuple[Notice, ...] = ()
        if self._store is not None:
            try:
                self._store.clear()
            except LabControlError as error:
                problem = (Notice(Severity.WARNING, visible(str(error))),)
        self._set_recovery_notices((), problem)

    def _set_recovery_notices(
        self, recovered: tuple[Notice, ...], problem: tuple[Notice, ...]
    ) -> None:
        if (recovered, problem) != (self._recovered, self._recovery_problem):
            self._recovered, self._recovery_problem = recovered, problem
            self._show_messages()

    def _write_recovery(self) -> bool:
        """寫入復原檔；失敗時列在訊息中，不打斷使用者。"""
        if self._store is None or not self._unsaved:
            return False
        panel = self.panel.panel
        problem: tuple[Notice, ...] = ()
        try:
            self._store.write(
                Snapshot(
                    self._opened,
                    PanelFile(panel.contents, self._bound_names()),
                    Origin(self._path, self._digest, self._model_modified),
                    Origin(self._panel_path, self._panel_digest, panel.modified),
                )
            )
        except LabControlError as error:
            text = f"沒有寫入自動復原檔，程式異常結束時會遺失未儲存的改變：{error}"
            problem = (Notice(Severity.WARNING, visible(text)),)
        self._set_recovery_notices(self._recovered, problem)
        return not problem

    def choose_recovery(self) -> None:
        if not self.offer_recovery():
            self.statusBar().showMessage("沒有可以取回的內容", _MESSAGE_MS)

    def offer_recovery(self) -> bool:
        """由新到舊詢問如何處理異常結束時留下的內容；取回一份或稍後再決定時結束。

        回傳是否有這樣的內容。執行中不能取回。
        """
        if self._store is None or self._active:
            return False
        found = False
        buttons = QMessageBox.StandardButton
        with closing(self._store.leftovers()) as leftovers:
            for leftover in leftovers:
                found = True
                snapshot, problem = None, ""
                try:
                    snapshot = leftover.load(self._registry)
                except LabControlError as error:
                    problem = str(error)
                answer = self._ask_to_recover(leftover, snapshot, problem)
                try:
                    if answer == buttons.Discard:
                        leftover.discard()
                        continue
                    if answer == buttons.Yes and self._may_discard():
                        self._recover(leftover, snapshot)
                        # 先寫好自己的復原檔，才刪除原有的那一份。
                        if self._write_recovery():
                            leftover.discard()
                except LabControlError as error:
                    self._show_error("無法處理未儲存的內容", error)
                break
        return found

    def _recover(self, leftover: Leftover, snapshot: Snapshot) -> None:
        """換成取回的內容，並視為尚未存檔；面板不合規定時丟出錯誤，原有的內容不變。"""
        model, panel = snapshot.model_origin, snapshot.panel_origin
        self.panel.set_execution(None, None)  # 載入的元件不可連到先前的模型
        try:
            self.panel.panel.load(snapshot.panel.items)
        except LabControlError:
            if self._execution is not None:
                self.panel.set_execution(self._execution, self._opened.model)
            raise
        if panel.unsaved:
            self.panel.panel.mark_unsaved()
        self._panel_path, self._panel_digest = panel.path, panel.digest
        self._block_names = dict(snapshot.panel.blocks)
        self._file_notices = ()
        self._use(model.path, snapshot.model, model.digest)
        if model.unsaved:
            self._saved_text = ""  # 不等於任何內容，存檔前都是尚未儲存
            self._check_modified()
        text = f"已取回 {_when(leftover)} 自動保存的內容；取回時沒有改寫磁碟上的檔案，確認後請存檔"
        self._set_recovery_notices((Notice(Severity.HINT, text),), self._recovery_problem)
        self.views.setCurrentWidget(self.diagram)

    def _ask_to_recover(self, leftover: Leftover, snapshot: Snapshot | None, problem: str) -> int:
        buttons = QMessageBox.StandardButton
        labels = {buttons.Discard: "刪除", buttons.Cancel: "稍後再決定"}
        text = f"程式上次沒有正常結束，留下 {_when(leftover)} 自動保存的內容"
        if snapshot is None:
            text += f"，但無法讀取。\n\n{problem}\n\n檔案：{leftover.path}"
            labels = dict(reversed(labels.items()))
        else:
            origins = (("模型", snapshot.model_origin), ("操作面板", snapshot.panel_origin))
            what = "與".join(name for name, origin in origins if origin.modified)
            path = snapshot.model_origin.path
            text += (
                f"。\n\n模型：{_UNTITLED if path is None else path}\n未儲存的改變：{what}\n\n"
                "取回後仍須自行存檔。刪除後無法復原；稍後可由「檔案」選單取回。"
            )
            labels = {buttons.Yes: "取回"} | labels
        return self._ask("取回未儲存的內容", visible(text), labels)

    # --- 面板檔 ---

    def _bound_names(self) -> dict[str, str]:
        contents = self.panel.panel.contents
        return bound_names(contents, self._opened.model, self._block_names)

    def _renamed_notices(self, known: Mapping[str, str] | None = None) -> tuple[Notice, ...]:
        """面板綁定的模組和 ``known`` 的名稱不同時列出；省略時和存檔或載入時的名稱比較。"""
        known = self._block_names if known is None else known
        changes = renamed(self.panel.panel.contents, self._opened.model, known)
        return tuple(
            Notice(
                Severity.WARNING,
                visible(
                    f"面板綁定的模組「{old}」現在是「{new}」\n"
                    "修正方式：確認面板的元件仍對應正確的參數與訊號，不正確時修改綁定"
                ),
                (path,),
            )
            for path, old, new in changes
        )

    def _reset_panel(self) -> None:
        self._panel_path, self._panel_digest = None, None
        self._block_names, self._panel_notices = {}, ()
        self.panel.panel.clear()

    def _apply_panel(self, path: Path) -> None:
        """載入面板檔；失敗時丟出錯誤，原有的面板不變。"""
        digest = fingerprint(path)
        opened = load_panel(path)
        self.panel.panel.load(opened.items)
        self._panel_digest = digest
        self._panel_path, self._block_names = path, dict(opened.blocks)
        self._panel_notices = self._renamed_notices()
        self._show_files()

    def _load_panel_beside_model(self) -> None:
        """自動載入的面板有問題時只列在訊息中，模型仍可使用。"""
        path = panel_path(self._path)
        if not path.is_file():
            return
        try:
            self._apply_panel(path)
        except LabControlError as error:
            text = visible(f"沒有載入面板檔「{path.name}」：{error}")
            self._panel_notices = (Notice(Severity.WARNING, text),)

    def choose_panel(self) -> None:
        folder = str(self._suggested_panel.parent)
        path, _ = QFileDialog.getOpenFileName(self, "開啟面板檔", folder, _PANEL_FILTER)
        if path:
            self.open_panel(path)

    def open_panel(self, path: str | os.PathLike[str]) -> bool:
        """以面板檔取代目前的面板；需要先開啟模型。"""
        if self._opened is None:
            return False
        try:
            load_panel(path)  # 檔案有問題時，不必先問是否儲存目前的面板
            if self.panel.panel.modified:
                answer = self._ask_to_save("操作面板")
                if answer == QMessageBox.StandardButton.Save and not self.save_panel():
                    return False
                if answer == QMessageBox.StandardButton.Cancel:
                    return False
            self._apply_panel(Path(path))
        except LabControlError as error:
            self._show_error("無法開啟面板檔", error)
            return False
        self.tabs.setCurrentWidget(self.panel)
        self._show_messages()
        return True

    def save_panel(self) -> bool:
        if self._panel_path is None:
            return self.save_panel_as()
        return self._write_panel(self._panel_path)

    def save_panel_as(self) -> bool:
        if self._opened is None:
            return False
        path = self._choose_path("儲存面板", self._suggested_panel, _PANEL_FILTER, PANEL_SUFFIX)
        return path is not None and self._write_panel(path)

    @property
    def _suggested_panel(self) -> Path:
        return self._panel_path or panel_path(self._path or Path(_UNTITLED + SUFFIX))

    def _write_panel(self, path: Path) -> bool:
        names = self._bound_names()
        content = PanelFile(self.panel.panel.contents, names)
        try:
            if path.suffix.lower() == SUFFIX:
                raise PanelFileError(
                    f"「{path.name}」是模型檔的名稱，存檔會取代模型",
                    fix=f"改用副檔名 {PANEL_SUFFIX}",
                )
            if _same_file(self._panel_path, path) and not self._may_replace(
                path, self._panel_digest
            ):
                return False
            save_panel(path, content)
        except LabControlError as error:
            self._show_error("無法儲存面板", error)
            return False
        self._panel_path, self._block_names, self._panel_notices = path, names, ()
        self._panel_digest = fingerprint_of(dump_panel(content).encode())
        self.panel.panel.mark_saved()
        self.statusBar().showMessage(visible(f"已儲存面板：{path.name}"), _MESSAGE_MS)
        return True

    def _show_files(self) -> None:
        """更新標題、存檔的按鈕與面板的分頁名稱；星號表示有未儲存的改變。"""
        panel, opened = self.panel.panel, self._opened is not None
        title = f"LabControl {__version__}"
        if opened:
            title = f"{self._name}{' *' if self._model_modified else ''} - {title}"
            self._show_summary()
        self.setWindowTitle(title)
        self.save_action.setEnabled(
            opened and (self._path is None or self._model_modified or panel.modified)
        )
        self.save_as_action.setEnabled(opened)
        self.open_panel_action.setEnabled(opened)
        self.save_panel_action.setEnabled(opened and panel.modified)
        self.save_panel_as_action.setEnabled(
            opened and (bool(panel.items) or self._panel_path is not None)
        )
        index = self.tabs.indexOf(self.panel)
        self.tabs.setTabText(index, "操作面板 *" if panel.modified else "操作面板")
        name = "還沒有存檔" if self._panel_path is None else str(self._panel_path)
        self.tabs.setTabToolTip(index, visible(name).replace("&", "&amp;").replace("<", "&lt;"))
        self._keep_recovery()

    @property
    def _runnable(self) -> bool:
        return self._opened is not None and all(
            notice.severity is not Severity.ERROR for notice in self._notices
        )

    @property
    def _may_run(self) -> bool:
        """模型沒有錯誤；連接裝置時，還須確實能使用裝置，不可改用模擬值執行。"""
        idle = self.device_bar.idle and self.board_bar.idle
        return self._runnable and (idle or self._link is not None)

    @property
    def _link(self):
        """執行時要使用的裝置或控制板；沒有，或模型不能使用它時是 None。"""
        if self._device_problem:
            return None
        if self.board_bar.connected:
            return self.board_bar.link
        return self.device_bar.connection if self.device_bar.connected else None

    def _show_model(self) -> None:
        self._check_device()
        self._hold = self._stopping = False
        self._breakpoint_notices = self._hit_notices = self._outcome = ()
        self._unused_notices = ()
        self._hit_at = ()
        if self._opened is not None:
            self._decimals = _decimals(self._opened.settings.step)
            self.table.set_plan(None)
            self.diagram.set_plan(None)
            self.waveform.set_simulation(None)
            self.panel.set_execution(None, None)
            self.pages.setCurrentIndex(1)
        self._show_messages()
        self._show_files()
        self._refresh()

    @property
    def _name(self) -> str:
        return _UNTITLED if self._path is None else visible(self._path.name)

    def _show_summary(self) -> None:
        model, settings = self._opened.model, self._opened.settings
        self.summary.setText(
            visible(
                f"{self._name}：{count_text(model)}；"
                f"求解器 {settings.solver}，步長 {settings.step} 秒，到 {settings.stop_time} 秒"
            )
        )

    def _show_messages(self) -> None:
        found = [
            *self._hit_notices,
            *self.device_bar.notices(),
            *self.board_bar.notices(),
            *self._device_problem,
            *self._recovery_problem,
            *self._recovered,
            *self._file_notices,
            *self._notices,
            *self._update_notices,
            *self._library_notices,
            *self._panel_notices,
            *self._breakpoint_notices,
            *self._unused_notices,
            *self._outcome,
        ]
        if self._opened is not None and (codes := self._opened.model.pending_code):
            text = "含有自訂程式碼；執行前會先顯示全文，同意後才會執行"
            found.append(Notice(Severity.HINT, text, tuple(codes)))
        reason = "" if self._runnable else "模型有錯誤，修正後才能執行"
        if self._runnable and self._device_problem and not self.board_bar.idle:
            reason = "模型不能使用控制板，修正或改回由電腦計算後才能執行"
        elif self._runnable and self._device_problem:
            reason = "模型不能使用裝置，修正或中斷連線後才能執行"
        self.messages.show_notices(found, reason)

    def _reveal(self, blocks: tuple[str, ...]) -> None:
        """在方塊圖顯示訊息所指的模組。"""
        self.views.setCurrentWidget(self.diagram)
        self.diagram.canvas.reveal(blocks)

    # --- 裝置 ---

    def _set_up_device(self) -> None:
        """選擇通道與限制後連線。"""
        if self._active or not self._runnable:
            return
        plan = plan_to_check(self._opened.model)
        if plan is None:
            return
        dialog = DeviceDialog(needs(plan), self._device_setup, self)
        accepted = dialog.exec() == DeviceDialog.DialogCode.Accepted
        self._device_setup = dialog.setup
        dialog.deleteLater()
        if accepted:
            self.device_bar.use(dialog.connection)

    def _manage_devices(self) -> None:
        """不需要模型，也不影響目前的連線。"""
        dialog = DeviceManager(self)
        dialog.exec()
        dialog.deleteLater()

    def _device_changed(self) -> None:
        """連線改變時，重新檢查模型能否使用裝置，並固定倍速。"""
        self._fix_speed()
        if not self._active:
            self._check_device()
        self._show_messages()
        self._refresh()

    def _fix_speed(self) -> None:
        """依實際時間執行時，倍速固定為 1。"""
        board = self.board_bar
        idle = self.device_bar.idle and (board.idle or not board.choice.realtime)
        if idle and self._speed_before is not None:
            index, self._speed_before = self._speed_before, None
            self.speed_box.setCurrentIndex(index)
        elif not idle and self._speed_before is None:
            self._speed_before = self.speed_box.currentIndex()
            self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.setEnabled(idle)
        self.speed_box.setToolTip(
            "1 倍與實際時間相同；不影響計算結果"
            if idle
            else "依實際時間執行，固定為 1 倍；中斷連線後恢復原本的倍速"
        )

    def _set_up_board(self) -> None:
        """選擇由控制板計算的子系統後連接。"""
        if not self.board_action.isEnabled():
            return
        folder = None if self._path is None else self._path.parent
        dialog = BoardDialog(
            self._opened.model, self._opened.settings, self.board_bar.choice, self, folder=folder
        )
        accepted = dialog.exec() == BoardDialog.DialogCode.Accepted
        choice, link = dialog.choice, dialog.link
        dialog.deleteLater()
        if accepted:
            self.board_bar.use(link, choice)
        else:
            self.board_bar.choice = choice

    def _board_changed(self) -> None:
        """連上或結束時，模型改由控制板或電腦計算，因此重新準備模擬。

        執行中或執行後連線中斷時，保留結果與原因。
        """
        self._fix_speed()
        board = self.board_bar
        link = board.link if board.connected else None
        if link is not self._board_link and not self._active and (link is not None or board.idle):
            self._board_link = link
            self._keep_adjusted()
            self._execution = None
            self._show_model()
            self._prepare_early()
            return
        self._show_messages()
        self._refresh()

    def _check_device(self) -> None:
        """已連線時，在執行前就指出模型不能使用裝置的原因。"""
        self._device_problem = ()
        self.board_bar.mismatched = False
        model = None if self._opened is None else self._opened.model
        if model is None or not self._runnable:
            return
        if self.board_bar.connected:
            self._check_board(model)
            return
        if not self.device_bar.connected:
            return
        if model.pending_code:
            return  # 同意之後才能建立模擬，執行時再檢查
        try:
            simulation = prepare(model, self._opened.settings)
            self.device_bar.connection.realtime(simulation.plan).link(simulation)
        except LabControlError as error:
            found = describe_error(model, error)
            self._device_problem = (replace(found, text=f"不能使用裝置執行：{found.text}"),)

    def _check_board(self, model: Model) -> None:
        """控制板上的程式和目前的模型是否相符；不通訊，因此每次編輯後都檢查。"""
        board = self.board_bar
        try:
            code = examine_lockstep(
                model,
                self._opened.settings,
                board.choice.path,
                realtime=board.choice.realtime,
            ).code
            problem = program_problem(code, board.link.info)
        except LabControlError as error:
            problem = error
        if problem is not None:
            found = describe_error(model, problem)
            self._device_problem = (replace(found, text=f"不能使用控制板執行：{found.text}"),)
            board.mismatched = True

    # --- 執行控制 ---

    @property
    def _active(self) -> bool:
        return self._execution is not None and self._execution.status.state.active

    def run_model(self) -> None:
        """開始，或由暫停處繼續。"""
        if self._active:
            self._hold = False
            self._execution.resume()
        else:
            self._start(paused=False)
        self._refresh()

    def pause_model(self) -> None:
        if self._active:
            self._hold = True
            self._execution.pause()
        self._refresh()

    def step_model(self) -> None:
        """前進一步；還沒開始時，先算完時刻 0。"""
        if not self._active:
            self._start(paused=True)
        elif self._hold:
            self._execution.step()
        self._refresh()

    def stop_model(self) -> None:
        if self._active:
            self._stopping = True
            self._execution.stop(0)  # 不等待，結束由定時器得知，介面才不會停住
        self._refresh()

    def _start(self, *, paused: bool) -> None:
        if not self._may_run or not self._approved():
            return
        if self._linked is not self._link:  # 上次準備後，改成使用或不使用裝置
            self._keep_adjusted()
            self._execution = None
        if self._execution is None:
            self._prepare()
        if self._execution is None or not self._may_run or self._linked is not self._link:
            return  # 詢問期間連線中斷時，不可改用模擬值執行
        self._hold, self._stopping, self._hit_notices = paused, False, ()
        self._outcome = ()
        self._hit_at = ()
        self._execution.set_speed(self.speed_box.currentData())
        self._show_messages()
        self._execution.start(paused=paused)
        self._timer.start()

    def _prepare(self) -> None:
        """建立模擬並列出訊號；失敗時顯示原因。"""
        settings = self._opened.settings
        try:
            # 模型不能使用裝置時，仍準備模擬供檢視與調整參數；``_may_run`` 不允許執行。
            linked, board, realtime = self._link, self.board_bar, None
            board.lockstep = None
            if linked is not None and linked is board.link:
                choice = board.choice
                lockstep, simulation = prepare_lockstep(
                    self._opened.model, settings, choice.path, realtime=choice.realtime
                )
                lockstep.controller.device = linked.device
                realtime = lockstep.realtime() if choice.realtime else None
                board.lockstep = lockstep
            else:
                simulation = prepare(self._opened.model, settings)
                if linked is not None:
                    realtime = linked.realtime(simulation.plan)
            self._execution = Execution(simulation, self._stop_time, realtime=realtime)
            self._linked = linked
        except LabControlError as error:
            self._show_error("無法執行", error)
            return
        present = {path for path, _, _ in self._opened.model.walk()}
        plan, self._unused_notices = simulation.plan, ()
        for block_id in sorted(present & self._adjusted.keys()):
            if plan.is_external(block_id):  # 保留到改回由電腦計算時
                self._unused_notices += tuple(map(_unused, self._adjusted[block_id].values()))
                continue
            items = self._adjusted.pop(block_id).values()
            try:
                self._execution.tune(block_id, {item.spec.name: item.current for item in items})
            except LabControlError:  # 和修改後的其他參數互相衝突，例如調整的下限高於新的上限
                self._notices += tuple(map(_dropped, items))
                self._show_messages()
        if self._unused_notices:
            self._show_messages()
        self.table.set_plan(plan)
        self.diagram.set_plan(plan)
        self.waveform.set_simulation(simulation)
        self.panel.set_execution(self._execution, self._opened.model)
        self._apply_breakpoints()

    def _apply_breakpoints(self) -> None:
        """把方塊圖上的斷點交給模擬，並列出沒有作用的；執行中也可以。"""
        diagram = self.diagram.canvas.diagram
        self.clear_breakpoints_action.setEnabled(bool(diagram.breakpoints))
        if self._execution is None:
            return
        self._execution.set_breakpoints(diagram.active_breakpoints())
        found = tuple(
            Notice(Severity.WARNING, visible(text), (ref.block_id,))
            for ref, text in diagram.breakpoint_problems()
        )
        if found != self._breakpoint_notices:
            self._breakpoint_notices = found
            self._show_messages()

    def _show_hits(self, status: RunStatus) -> None:
        """標示並列出目前觸發的斷點。"""
        paused = status.state is RunState.PAUSED
        if paused and status.hits:
            self._hold = True  # 斷點也會停住，之後可以單步或繼續
        if status.state is RunState.RUNNING and self._hold:
            return  # 單步計算中，算完再更新，訊息才不會閃爍
        diagram = self.diagram.canvas.diagram
        hits = [] if status.state is RunState.RUNNING else status.hits
        if (at := (tuple(hits), status.time if hits else 0.0)) == self._hit_at:
            return  # 停住後調整參數會改變目前值，訊息仍是觸發當時的
        self._hit_at = at
        diagram.show_hits(hits)
        time = f"{status.time:.{self._decimals}f}"
        found = tuple(
            Notice(
                Severity.HINT,
                visible(f"斷點成立：{diagram.describe_hit(ref)}（時間 {time} 秒）"),
                (ref.block_id,),
            )
            for ref in hits
        )
        if found != self._hit_notices:
            self._hit_notices = found
            if status.state.active:  # 結束時由 _show_outcome 一併列出
                self._show_messages()

    def _approved(self, parent: QWidget | None = None) -> bool:
        """沒有自訂程式碼，或使用者看過全文後同意。``parent`` 是詢問時所在的視窗。"""
        model = self._opened.model
        codes = dict(model.pending_code)
        if not codes:
            return True
        if CodeDialog(model, parent or self).exec() != CodeDialog.DialogCode.Accepted:
            return False
        model.approve_code(codes)
        return True

    def _change_speed(self) -> None:
        if self._execution is not None and self._execution.status.timing is None:
            self._execution.set_speed(self.speed_box.currentData())

    @property
    def _stop_time(self) -> str | None:
        """結束時間（秒）；None 表示持續執行。"""
        return None if self.endless_box.isChecked() else self._opened.settings.stop_time

    def _change_stop_time(self) -> None:
        if self._execution is not None:
            self._execution.set_stop_time(self._stop_time)
            self._refresh()

    # --- 更新畫面 ---

    def _refresh(self) -> None:
        status = None if self._execution is None else self._execution.status
        active = status is not None and status.state.active
        if status is not None:
            self.diagram.show_values(self._execution.latest[1])
            self._show_hits(status)
        if self._workspace is not None:
            self._workspace.set_result_available(self._has_result)
        halted = self._hold and not self._stopping
        self.new_action.setEnabled(not active)
        self.open_action.setEnabled(not active)
        self.recover_action.setEnabled(not active and self._store is not None)
        self.settings_action.setEnabled(not active and self._opened is not None)
        self.diagram.set_editable(not active)
        self.clear_breakpoints_action.setEnabled(bool(self.diagram.canvas.diagram.breakpoints))
        self._show_library_actions()
        board = self.board_bar
        blocked = "" if board.idle else "控制器由控制板計算時不能使用裝置，先改回由電腦計算"
        self.device_bar.set_running(active, self._runnable, blocked)
        board.set_running(active)
        self.board_action.setEnabled(
            not active and self._runnable and board.idle and self.device_bar.idle
        )
        self.run_action.setEnabled(halted if active else self._may_run)
        self.run_action.setText("繼續" if active else "執行")
        self.pause_action.setEnabled(active and not self._hold and not self._stopping)
        self.step_action.setEnabled(halted if active else self._may_run)
        self.stop_action.setEnabled(active and not self._stopping)
        self._show_status(status)
        self.panel.show_hint(self._panel_hint(active))
        if status is None:
            return
        values = self._execution.latest[1]
        self.table.show_values(values)
        self.panel.refresh()
        self.waveform.refresh(force=not active)  # 結束後定時器會停止，最後一次不可略過
        if not active and self._timer.isActive():
            self._timer.stop()
            self._show_outcome(status)

    def _panel_hint(self, active: bool) -> str:
        if active or self._opened is None:
            return ""
        if self._execution is not None:
            return "沒有在執行，現在的調整會在下次執行時生效" if self.panel.panel.items else ""
        if self._runnable and self._opened.model.pending_code:
            return "執行並同意自訂程式碼之後，才能使用操作面板"
        return "模型無法執行，修正後才能使用操作面板"

    def _show_status(self, status: RunStatus | None) -> None:
        tip = ""
        if self._opened is None:
            texts = ("尚未開啟模型", "", "")
        elif status is None:
            texts = (RunState.IDLE.value if self._runnable else "模型有錯誤", "", "")
        else:
            state = "正在停止" if self._stopping and status.state.active else status.state.value
            if status.state is RunState.PAUSED and status.hits:
                state += "（斷點）"
            speed = "" if status.actual_speed is None else f"實際 {status.actual_speed:.3g} 倍"
            if status.timing is not None:
                speed, tip = _timing_text(status.timing, status.behind)
            elif status.behind:
                speed += "，計算追不上設定的倍速"
            time = f"時間 {status.time:.{self._decimals}f}"
            stop_time = self._stop_time
            time += " 秒，持續執行" if stop_time is None else f" / {stop_time} 秒"
            texts = (state, time, speed)
        labels = (self.state_label, self.time_label, self.speed_label)
        for label, text in zip(labels, texts, strict=True):
            label.setText(text)
        self.speed_label.setToolTip(tip)

    def _show_outcome(self, status: RunStatus) -> None:
        notices = [describe(p) for p in self._execution.simulation.result.problems]
        error = status.error
        if isinstance(error, LabControlError):
            notices.append(describe_error(self._opened.model, error))
        elif error is not None:  # 程式缺陷；完整的內容輸出到終端機，供回報問題使用
            traceback.print_exception(error)
            text = visible(
                f"發生未預期的錯誤：{type(error).__name__}：{error}\n"
                "修正方式：由終端機執行 labcontrol，重現後把完整訊息回報給開發者"
            )
            notices.append(Notice(Severity.ERROR, text))
        self._outcome = tuple(notices)
        self._show_messages()

    # --- 工作區 ---

    def show_workspace(self) -> None:
        """工作區是獨立的視窗，和模型無關：更換模型時變數不變。"""
        if self._workspace is None:
            self._workspace = WorkspaceWindow(
                self._finished_result,
                self.device_bar.emergency_stop,
                self._place_block,
                self._model_to_analyse,
                ExistingBlocks(self._blocks_to_update, self._update_block),
            )
        self._workspace.set_result_available(self._has_result)
        self._workspace.show()
        if self._workspace.isMinimized():
            self._workspace.showNormal()
        self._workspace.raise_()
        self._workspace.activateWindow()

    def _place_block(self, type_id: str, params: Mapping[str, Any], name: str | None = None) -> str:
        """由工作區把設計的結果加入目前的方塊圖。"""
        name = self.diagram.canvas.place_block(type_id, params, name)
        self.views.setCurrentWidget(self.diagram)
        return f"已在主視窗的方塊圖加入「{name}」，須自行連接"

    def _blocks_to_update(self, type_id: str) -> tuple[Target, ...]:
        return () if self._opened is None else targets(self._opened.model, type_id)

    def _update_block(self, path: str, type_id: str, design: Mapping[str, Any]) -> str:
        """把設計的結果填入方塊圖中已有的模組，回傳改變的內容與需要注意的事。"""
        node = self._opened.model.find(path)
        update = updated(node, design)
        (name,) = [t.name for t in targets(self._opened.model, type_id) if t.path == path]
        before = {n.text for n in self._notices if n.severity is Severity.ERROR}
        replaced = self._replace_params(path, update.params, update.designed)
        self.views.setCurrentWidget(self.diagram)
        lines = [f"已更新主視窗方塊圖中的「{visible(name)}」", *update.notes]
        if replaced:
            lines.append(f"不再使用操作面板對「{'、'.join(sorted(replaced))}」的調整")
        errors = [n for n in self._notices if n.severity is Severity.ERROR and n.text not in before]
        if errors:
            lines.append("更新後模型有錯誤，須在方塊圖修正：")
            lines += [n.text for n in errors]
        return "\n".join(lines)

    def _replace_params(
        self, path: str, params: Mapping[str, Any], designed: frozenset[str]
    ) -> set[str]:
        """換成全部的參數 ``params``，並放棄操作面板對 ``designed`` 的調整，回傳它們的名稱。"""
        replaced = {i.spec.label for i in self._adjustments(path) if i.spec.name in designed}
        text = self._model_text()
        self._designed = path, designed
        try:
            self.diagram.canvas.update_block(path, params)
            if replaced and text == self._model_text():  # 只有操作面板的調整須放棄
                self._model_edited()
        finally:
            self._designed = "", frozenset()
        return replaced

    def _show_parts(self) -> None:
        """查看元件規格庫，並套用到方塊圖中選取的模組。"""
        if self._parts is None:
            self._parts = PartLibrary(default_parts_folder(), self._registry)
        diagram = self.diagram.canvas.diagram
        chosen = [] if diagram.root is None else diagram.selection
        target, reason = None, "先在方塊圖選取一個模組，才能套用。"
        if len(chosen) == 1:
            path = diagram.levels.full_id(chosen[0])
            adjusted = {i.spec.name: i.current for i in self._adjustments(path)}
            target = PartTarget(diagram.root, path, adjusted)
            reason = "" if self.diagram.canvas.editable else "執行中不能修改模型，須先停止。"
        elif chosen:
            reason = "一次只能套用到一個模組，目前選取了多個。"

        def apply(part: Part) -> None:
            rows = compare(target.model, target.path, part)
            node = target.model.find(target.path)
            params = {**node.params, **new_values(rows)}
            self._replace_params(target.path, params, frozenset(part.values))
            missing = sum(row.item is None for row in rows)
            text = f"已把「{part.name}」的 {len(rows) - missing} 個參數套用到「{node.name}」"
            if missing:
                text += f"；{missing} 個沒有資料，保留原本的值"
            self.diagram.canvas.tell(visible(text))

        dialog = PartsDialog(self._parts, self._registry, target, apply, reason, self)
        dialog.exec()
        dialog.deleteLater()

    def _model_to_analyse[T: ModelCopy](self, parent: QWidget, kind: type[T]) -> T | None:
        """目前的模型的副本；不同意執行自訂程式碼時是 None。執行中也可以使用，不影響執行。"""
        if self._opened is None:
            raise SettingsError("還沒有模型", fix="先在主視窗開啟或建立模型")
        if not self._runnable:
            raise SettingsError("模型有錯誤", fix="依主視窗下方的訊息修正後，再分析模型")
        if not self._approved(parent):
            return None
        modified = self._path is None or self._model_text() != self._saved_text
        return kind(
            self._opened.model,
            self._opened.settings,
            self._name,
            self._path,
            modified,
            self._adjusted_count,
        )

    @property
    def _adjusted_count(self) -> int:
        """操作面板調整過、沒有寫入模型的參數個數。"""
        return len(self.panel.adjusted) + sum(map(len, self._adjusted.values()))

    def show_console(self) -> None:
        self.show_workspace()
        self._workspace.console_action.setChecked(True)

    @property
    def _has_result(self) -> bool:
        """執行過，而且已經結束；修改模型後，先前的結果不再對應這個模型。"""
        if self._execution is None:
            return False
        state = self._execution.status.state
        return state is not RunState.IDLE and not state.active

    def _finished_result(self) -> Result | None:
        return self._execution.simulation.result if self._has_result else None

    # --- 其他 ---

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "關於 LabControl",
            f"LabControl {__version__}\n科學運算、模型建立、控制設計與計算模擬",
        )

    def _warn_unsafe(self) -> None:
        text = (
            "無法確認裝置已收到安全值，實際的輸出不明。\n"
            "修正方式：先切斷設備的動力，再檢查接線與電源"
        )
        box = QMessageBox(QMessageBox.Icon.Critical, "輸出不明", text, parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.exec()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._may_discard():
            event.ignore()
            return
        if self._workspace is not None:
            if self._workspace.modified or self._workspace.console.busy:
                self.show_workspace()  # 讓使用者看到詢問的是哪些變數與程式
            if not self._workspace.may_close():
                event.ignore()
                return
            self._workspace.shut_down()
        self._recovery_timer.stop()
        if self._store is not None:
            with suppress(LabControlError):  # 刪不掉時，下次啟動會再詢問
                self._store.clear()
        self._timer.stop()
        if self._execution is not None:
            self._execution.stop(_CLOSE_TIMEOUT)
        if not self.device_bar.close_and_wait(_DEVICE_TIMEOUT):
            self._warn_unsafe()
        self.board_bar.close_and_wait(_CLOSE_TIMEOUT)
        super().closeEvent(event)


def _same_file(one: Path | None, other: str | os.PathLike[str]) -> bool:
    return one is not None and one.resolve() == Path(other).resolve()


def _when(leftover: Leftover) -> str:
    return f"{leftover.time:%Y-%m-%d %H:%M:%S}"


def _dropped(item: Adjustment) -> Notice:
    text = (
        f"「{item.block_name}」的參數已在模型中改變，不再使用操作面板對「{item.spec.label}」的調整"
        f"（{describe_param(item.spec, item.current)}）"
    )
    return Notice(Severity.HINT, visible(text), (item.block_id,))


def _unused(item: Adjustment) -> Notice:
    text = (
        f"「{item.block_name}」由控制板計算，使用模型中的「{item.spec.label}」，"
        f"不使用操作面板的調整（{describe_param(item.spec, item.current)}）\n"
        "修正方式：要使用調整後的值時，修改模型並重新產生與燒錄控制器程式"
    )
    return Notice(Severity.WARNING, visible(text), (item.block_id,))


def _timing_text(stats: CycleStats, behind: bool) -> tuple[str, str]:
    """即時執行的週期與逾時：狀態列的文字，以及詳細的提示。"""

    def ms(seconds: float | None) -> str:
        return "—" if seconds is None else f"{seconds * 1000:.3g} ms"

    text = f"週期 {ms(stats.mean_period)}（設定 {ms(stats.period)}），逾時 {stats.overruns} 次"
    if stats.skipped:
        text += f"，略過 {stats.skipped} 個週期"
    if behind:
        text += "，趕不上設定的週期"
    tip = (
        f"這次執行共 {stats.cycles} 個週期\n"
        f"週期：最短 {ms(stats.min_period)}，最長 {ms(stats.max_period)}，"
        f"抖動（標準差）{ms(stats.jitter)}\n"
        f"每個週期的通訊與計算：平均 {ms(stats.mean_work)}，最長 {ms(stats.max_work)}\n"
        f"略過的週期不會補算，模擬時間因此比實際時間慢 {stats.lag:.3g} 秒\n"
        "時刻由作業系統安排，不保證準時"
    )
    return text, tip


def _decimals(step: str) -> int:
    """時間要顯示的小數位數，足以看出每一步的變化。"""
    value, digits = Fraction(step), 2
    while digits < 9 and (value * 10**digits).denominator != 1:
        digits += 1
    return digits
