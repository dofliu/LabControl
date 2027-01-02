"""工作區視窗：變數清單、圖形與數值，以及工作區檔。和模型互相獨立。"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError, usable_name
from labcontrol.analysis.workspacefile import FORMAT, load_workspace, save_workspace
from labcontrol.apps.linear_tool import usable_matrix
from labcontrol.apps.results import result_variables
from labcontrol.apps.system_tool import block_of
from labcontrol.apps.workbench import ERROR_SUFFIX, fittable, timed, usable
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.files import fingerprint
from labcontrol.core.units import Temperature
from labcontrol.engine.recording import Result
from labcontrol.gui.analysis_dialog import AnalysisDialog
from labcontrol.gui.compose_dialog import ComposeDialog
from labcontrol.gui.console_panel import ConsolePanel
from labcontrol.gui.convert_dialog import ConvertDialog
from labcontrol.gui.device_bar import STOP_KEY, stop_button
from labcontrol.gui.entry_dialog import EntryDialog
from labcontrol.gui.file_prompts import FilePrompts
from labcontrol.gui.import_dialog import ImportDialog
from labcontrol.gui.linear_dialog import LinearDialog
from labcontrol.gui.placing_dialog import ExistingBlocks
from labcontrol.gui.spectrum_dialog import SpectrumDialog
from labcontrol.gui.system_dialog import SystemDialog
from labcontrol.gui.system_view import SystemView
from labcontrol.gui.table_dialog import TableDialog
from labcontrol.gui.time_dialog import TimeDialog
from labcontrol.gui.value_table import ValueTable
from labcontrol.gui.variable_dialog import VariableDialog
from labcontrol.gui.variable_plot import VariablePlot

Item = Variable | NamedSystem

if TYPE_CHECKING:
    from labcontrol.apps.modelsource import ModelCopy
    from labcontrol.gui.acquire_dialog import AcquireDialog, CaptureEntries
    from labcontrol.gui.linearize_dialog import LinearizeEntries
    from labcontrol.gui.ode_dialog import OdeEntries
    from labcontrol.gui.optimize_dialog import OptimizeEntries
    from labcontrol.gui.sweep_dialog import StudyEntries

_FILTER = f"LabControl 工作區檔 (*{FORMAT.suffix});;所有檔案 (*)"
_DATA_FILTER = "文字資料檔 (*.csv *.tsv *.txt *.dat);;所有檔案 (*)"
_VIDEO_FILTER = "影片 (*.mp4 *.mov *.m4v *.mkv *.webm *.avi *.ts);;所有檔案 (*)"
_LARGE = 20_000_000  # 位元組；匯入更大的檔案前先詢問
# 匯入需要的記憶體約為檔案大小的幾倍，以及每 100 MB 最長的停頓秒數；量測結果見 docs/ARCHITECTURE.md。
_MEMORY, _PAUSE = 14, 1.1
_UNTITLED = "未命名"
_TITLES = ("名稱", "內容", "單位", "說明")
_KINDS = {Temperature.ABSOLUTE: "（溫度）", Temperature.DIFFERENCE: "（溫差）"}
_NAME_WIDTHS = (110, 220)  # 名稱欄的最小與最大寬度
_HISTORY = 20  # 可以復原的次數；變數不可修改，因此只需記住清單
_MESSAGE_MS = 5000


class WorkspaceWindow(FilePrompts, QMainWindow):
    """關閉視窗只是隱藏，變數仍保留；程式結束前由主視窗呼叫 ``may_close`` 與 ``shut_down``。

    ``result`` 取得目前可以使用的模擬結果，沒有時回傳 None。這個視窗可能蓋住主視窗，且主視窗的
    快速鍵在這裡沒有作用，因此也有緊急停止，按下時呼叫 ``emergency_stop``。
    ``place`` 把模組（類型代號、參數與可省略的名稱）加入方塊圖並回傳說明，不能加入時丟出錯誤。
    ``model`` 取得主視窗目前的模型，使用者不同意執行其中的程式碼時回傳 None，沒有模型或模型有錯誤
    時丟出錯誤；引數是詢問時所在的視窗，以及副本的類別（``ModelCopy`` 的子類別）。
    ``existing`` 是方塊圖中已有、可以更新參數的模組。
    """

    def __init__(
        self,
        result: Callable[[], Result | None],
        emergency_stop: Callable[[], None],
        place: Callable[..., str] | None = None,
        model: Callable[[QWidget, type], ModelCopy | None] | None = None,
        existing: ExistingBlocks | None = None,
    ) -> None:
        super().__init__()
        self.resize(1300, 680)  # 工具列的按鈕都看得到
        self.workspace = Workspace()
        self._result = result
        self._place, self._existing = place, existing
        self._model = model
        self._path: Path | None = None
        self._digest: str | None = None  # 檔案在開啟或存檔時的指紋
        self._saved: tuple[Item, ...] = ()
        self._equations: OdeEntries | None = None  # 上次填寫的方程式與數值
        self._optimization: OptimizeEntries | None = None  # 上次填寫的目標與條件
        self._linearization: LinearizeEntries | None = None  # 上次選擇的訊號與工作點
        self._study: StudyEntries | None = None  # 上次填寫的參數與指標
        self._acquisition: CaptureEntries | None = None  # 上次擷取的設定
        self._data_folder = ""  # 上次匯入的資料夾
        self._video_folder = ""  # 上次開啟影片的資料夾
        self._past: list[tuple[Item, ...]] = []
        self._future: list[tuple[Item, ...]] = []
        self._build_actions()
        self._build_stop(emergency_stop)
        self._build_central()
        self.set_result_available(False)
        self._show()

    # --- 建立畫面 ---

    def _build_actions(self) -> None:
        def action(text: str, short: str, shortcut: str | None, slot, tip: str = "") -> QAction:
            item = QAction(text, self)
            item.setIconText(short)
            tip = tip or text.removesuffix("…")
            if shortcut:
                item.setShortcut(QKeySequence(shortcut))
                tip += f"（{shortcut}）"
            item.setToolTip(tip)
            item.triggered.connect(lambda: slot())
            return item

        self.new_action = action("新增工作區", "新增", "Ctrl+N", self.new)
        self.open_action = action("開啟工作區檔…", "開啟", "Ctrl+O", self.choose_file)
        self.save_action = action("儲存", "儲存", "Ctrl+S", self.save)
        self.save_as_action = action("另存工作區…", "另存", "Ctrl+Shift+S", self.save_as)
        self.close_action = action("關閉視窗", "關閉", "Ctrl+W", self.close)
        self.undo_action = action("復原", "復原", "Ctrl+Z", self.undo)
        self.redo_action = action("重做", "重做", "Ctrl+Y", self.redo)
        self.edit_action = action(
            "修改…", "修改", "F2", self.edit_item, "修改變數的名稱、單位與說明，或系統的內容"
        )
        self.remove_action = action("刪除", "刪除", "Del", self.remove_variables)
        self.result_action = action(
            "取得模擬結果",
            "取得模擬結果",
            "Ctrl+R",
            self.take_result,
            "把上次執行的紀錄加入工作區",
        )
        self.import_action = action(
            "匯入資料…",
            "匯入資料",
            "Ctrl+I",
            self.choose_data,
            "把 CSV 等文字檔的內容加入工作區",
        )
        self.acquire_action = action(
            "擷取資料…",
            "擷取資料",
            "Ctrl+Shift+A",
            self.acquire,
            "裝置以自己的時脈連續取樣，可以設定觸發，適合頻譜分析與變化快的訊號",
        )
        self.video_action = action(
            "影片量測…",
            "影片量測",
            "Ctrl+P",
            self.choose_video,
            "由影片中的顏色標記量測角度或位置，例如伺服馬達、單擺與滑車",
        )
        self.enter_action = action(
            "輸入數值…",
            "輸入數值",
            "Ctrl+D",
            self.enter_values,
            "直接輸入矩陣、向量或一個數字，也可以由試算表貼上",
        )
        self.time_action = action(
            "時間整理…",
            "時間整理",
            "Ctrl+E",
            self.arrange_time,
            "取出一段時間、換成固定的間隔，或使用其他變數的時刻",
        )
        self.spectrum_action = action(
            "頻譜分析…",
            "頻譜分析",
            "Ctrl+F",
            self.analyse_spectrum,
            "找出訊號中的頻率與振幅，或計算 RMS 與峰值",
        )
        self.filter_action = action(
            "濾波器設計…",
            "濾波器",
            "Ctrl+L",
            self.design_filter,
            "設計濾波器並用於選取的變數，移除不需要的頻率",
        )
        self.fit_action = action(
            "曲線擬合…",
            "曲線擬合",
            "Ctrl+T",
            self.fit_curve,
            "由資料估計多項式或自訂算式的係數，並列出信賴區間",
        )
        self.table_action = action(
            "查表換算…",
            "查表換算",
            "Ctrl+K",
            self.convert_readings,
            "以校正表把讀值換算成另一個量，例如電壓換算成流量",
        )
        self.linear_action = action(
            "線性代數…",
            "線性代數",
            "Ctrl+M",
            self.solve_linear,
            "解聯立方程式與最小平方，或計算特徵值與矩陣分解",
        )
        self.ode_action = action(
            "常微分方程式…",
            "微分方程式",
            "Ctrl+G",
            self.solve_equations,
            "由方程式與初始值計算各變數隨時間的變化，例如單擺、電路與水槽",
        )
        self.optimize_action = action(
            "最佳化…",
            "最佳化",
            "Ctrl+B",
            self.optimize,
            "在參數的範圍內找出使目標最小或最大的值，例如最輕的尺寸",
        )
        self.compare_action = action(
            "誤差比對…",
            "誤差比對",
            "Ctrl+H",
            self.compare,
            "對齊模擬與量測的時間，計算 RMSE、最大誤差與穩態誤差",
        )
        self.positioning_action = action(
            "速度、延遲與死區…",
            "速度與死區",
            "Ctrl+U",
            self.measure_positioning,
            "由量測的位置與命令估計伺服機、滑台等機構的速度上限、延遲與死區",
        )
        self.system_action = action(
            "建立系統…",
            "建立系統",
            "Ctrl+Shift+D",
            self.create_system,
            "輸入轉移函數、零點與極點或狀態空間，檢查極點、穩定性與穩態增益",
        )
        self.linearize_action = action(
            "模型線性化…",
            "模型線性化",
            "Ctrl+Shift+L",
            self.linearize_model,
            "由主視窗的方塊圖尋找平衡點，並求得附近的線性系統",
        )
        self.linearize_action.setEnabled(self._model is not None)
        self.compose_action = action(
            "組合系統…",
            "組合系統",
            "Ctrl+Shift+C",
            self.compose_systems,
            "把系統串聯、並聯或接成回授，乘上倍率，並可移除相消的部分",
        )
        self.frequency_action = action(
            "頻域分析…",
            "頻域分析",
            "Ctrl+Shift+F",
            self.analyse_frequency,
            "波德圖、奈奎斯特圖、增益裕度與相位裕度，或頻寬與共振",
        )
        self.response_action = action(
            "時域分析…",
            "時域分析",
            "Ctrl+Shift+T",
            self.analyse_response,
            "系統的步階與脈衝響應，或由模擬與量測的資料求上升時間、超越量與安定時間",
        )
        self.identify_action = action(
            "系統識別…",
            "系統識別",
            "Ctrl+Shift+I",
            self.identify_system,
            "由輸入與輸出的紀錄估計轉移函數或狀態空間，並以沒有參與識別的資料檢查",
        )
        self.locus_action = action(
            "根軌跡…",
            "根軌跡",
            "Ctrl+Shift+R",
            self.draw_root_locus,
            "增益改變時閉迴路極點的移動、穩定的增益範圍，並由極點的位置選擇增益",
        )
        self.tuning_action = action(
            "PID 整定…",
            "PID 整定",
            "Ctrl+Shift+P",
            self.tune_controller,
            "由受控體的系統或步階響應的紀錄求 PID 的增益，指定速度與相位裕度，並可加入方塊圖",
        )
        self.feedback_action = action(
            "狀態回授…",
            "狀態回授",
            "Ctrl+Shift+K",
            self.design_state_feedback,
            "以極點的位置或權重（LQR）求狀態回授的增益，可以加上積分控制，並可加入方塊圖",
        )
        self.estimation_action = action(
            "狀態估計…",
            "狀態估計",
            "Ctrl+Shift+O",
            self.design_estimator,
            "由部分的量測估計全部的狀態，以極點的位置或雜訊（卡爾曼濾波）求增益；"
            "可以和狀態回授組合並檢查裕度，並可加入方塊圖",
        )
        self.discretize_action = action(
            "離散化…",
            "離散化",
            "Ctrl+Shift+E",
            self.discretize_system,
            "把連續系統換成固定取樣週期的離散系統，並比較前後的頻率響應",
        )
        self.convert_action = action(
            "轉換寫法…",
            "轉換寫法",
            "Ctrl+Shift+X",
            self.convert_system,
            "在轉移函數、零點與極點及狀態空間之間互相轉換，並確認頻率響應相同",
        )
        self.place_action = action(
            "加入方塊圖",
            "加入方塊圖",
            "Ctrl+Shift+B",
            self.place_systems,
            "把選取的系統加入主視窗的方塊圖，須自行連接",
        )
        # 只在清單中有作用：在主控台按 Del 時不可刪除工作區的變數。
        self.remove_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.console_action = action(
            "Python 主控台", "主控台", "Ctrl+J", lambda: None, "顯示或隱藏 Python 主控台"
        )
        self.console_action.setCheckable(True)
        self.console_action.toggled.connect(self._show_console)
        files = self.menuBar().addMenu("檔案")
        files.addActions([self.new_action, self.open_action])
        files.addSeparator()
        files.addActions([self.save_action, self.save_as_action])
        files.addSeparator()
        files.addAction(self.close_action)
        edit = self.menuBar().addMenu("編輯")
        edit.addActions([self.undo_action, self.redo_action])
        edit.addSeparator()
        edit.addActions([self.edit_action, self.remove_action])
        self.menuBar().addMenu("資料").addActions(
            [
                self.result_action,
                self.import_action,
                self.acquire_action,
                self.video_action,
                self.enter_action,
            ]
        )
        self.sweep_action = action(
            "參數掃描與公差分析…",
            "參數掃描",
            "Ctrl+Shift+M",
            self.sweep_model,
            "以不同的參數重複模擬主視窗的模型，比較指標，或估計公差造成的範圍與合格的比例",
        )
        self.sweep_action.setEnabled(self._model is not None)
        analyses = [
            self.time_action,
            self.spectrum_action,
            self.filter_action,
            self.fit_action,
            self.table_action,
            self.linear_action,
            self.ode_action,
            self.optimize_action,
            self.compare_action,
            self.positioning_action,
        ]
        self.menuBar().addMenu("分析").addActions([self.sweep_action, *analyses])
        self._designs = [
            self.system_action,
            self.linearize_action,
            self.identify_action,
            self.compose_action,
            self.frequency_action,
            self.response_action,
            self.locus_action,
            self.tuning_action,
            self.feedback_action,
            self.estimation_action,
            self.discretize_action,
            self.convert_action,
            self.place_action,
        ]
        self.menuBar().addMenu("控制").addActions(self._designs)
        self.menuBar().addMenu("檢視").addAction(self.console_action)
        bar = self.addToolBar("工作區")
        bar.setMovable(False)
        bar.toggleViewAction().setEnabled(False)
        bar.addActions([self.new_action, self.open_action, self.save_action])
        bar.addSeparator()
        bar.addActions(
            [
                self.result_action,
                self.import_action,
                self.video_action,
                self.enter_action,
            ]
        )
        bar.addSeparator()
        bar.addActions(analyses)
        bar.addSeparator()
        bar.addActions([self.edit_action, self.remove_action])
        bar.addActions([self.undo_action, self.redo_action])
        bar.addSeparator()
        bar.addAction(self.console_action)

    def _build_stop(self, press: Callable[[], None]) -> None:
        # 和控制設計的按鈕同一列；下方固定它的寬度，視窗很窄時才不會被收進工具列的選單。
        control = self.addToolBar("控制")
        self.insertToolBarBreak(control)
        control.setMovable(False)
        control.toggleViewAction().setEnabled(False)
        control.addAction(self.acquire_action)  # 第一列放不下
        control.addAction(self.sweep_action)  # 和線性化一樣使用主視窗的模型
        control.addActions(self._designs)
        bar = self.addToolBar("緊急停止")
        bar.setMovable(False)
        bar.toggleViewAction().setEnabled(False)
        space = QWidget()
        space.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(space)
        self.stop_button = stop_button(press)
        bar.addWidget(self.stop_button)
        bar.setMinimumWidth(self.stop_button.sizeHint().width() + 30)
        self.stop_shortcut = QShortcut(QKeySequence(STOP_KEY), self)
        self.stop_shortcut.activated.connect(press)

    def _build_central(self) -> None:
        self.table = QTableWidget(0, len(_TITLES))
        self.table.setHorizontalHeaderLabels(_TITLES)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        for column, width in enumerate((_NAME_WIDTHS[0], 180, 70)):
            self.table.setColumnWidth(column, width)
        self.table.setItemDelegateForColumn(0, _NameDelegate(self.table))
        self._name_width = _NAME_WIDTHS[0]
        self.table.itemSelectionChanged.connect(self._show_selected)
        self.table.itemDoubleClicked.connect(lambda _: self.edit_item())
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self.table.addActions([self.edit_action, self.place_action, self.remove_action])
        self.empty = QLabel(
            "工作區還沒有變數。\n\n執行模型後按「取得模擬結果」，"
            "按「匯入資料」讀取 CSV 等文字檔，按「擷取資料」由裝置取樣，"
            "按「影片量測」由影片量測角度，"
            "按「輸入數值」直接輸入，按「微分方程式」由方程式計算，"
            "按「建立系統」輸入轉移函數，按「模型線性化」由方塊圖求得線性系統，"
            "或按「開啟」選擇工作區檔。"
        )
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.empty, 1)
        column.addWidget(self.table, 1)
        self.plot = VariablePlot()
        self.values = ValueTable()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.plot, "圖形")
        self.tabs.addTab(self.values, "數值")
        self.system_view = SystemView()
        self.tabs.addTab(self.system_view, "系統")
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.tabs)
        splitter.setSizes([480, 620])
        splitter.setChildrenCollapsible(False)
        self.console = ConsolePanel(self.selected)
        self.console.fetched.connect(self.add_variables)
        self.console.hide()
        parts = QSplitter(Qt.Orientation.Vertical)
        parts.addWidget(splitter)
        parts.addWidget(self.console)
        parts.setSizes([340, 300])
        parts.setChildrenCollapsible(False)
        self.setCentralWidget(parts)
        self.statusBar()

    def _show_console(self, shown: bool) -> None:
        """隱藏時程式繼續執行。"""
        self.console.setVisible(shown)
        if shown:
            self.console.tabs.setCurrentIndex(0)
            self.console.input.setFocus()

    # --- 變數 ---

    def selected(self) -> list[Item]:
        """依清單的順序。"""
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        every = tuple(self.workspace)
        return [every[row] for row in rows]

    def selected_variables(self) -> list[Variable]:
        """選取的變數，不含系統。"""
        return [v for v in self.selected() if isinstance(v, Variable)]

    def select(self, names: set[str]) -> None:
        # 不用 selectRow：它會依使用者是否按著 Ctrl 或 Shift 而有不同的結果。
        flag = QItemSelectionModel.SelectionFlag
        chosen = self.table.selectionModel()
        self.table.blockSignals(True)
        chosen.clear()
        for row, variable in enumerate(self.workspace):
            if variable.name in names:
                chosen.select(self.table.model().index(row, 0), flag.Select | flag.Rows)
        self.table.blockSignals(False)
        self._show_selected()

    def _change(self, edit: Callable[[Workspace], object], select: set[str] | None = None) -> None:
        """在副本上修改，成功後才換上；失敗時丟出錯誤，內容與復原紀錄都不變。"""
        edited = Workspace(self.workspace)
        edit(edited)
        self._past = [*self._past, tuple(self.workspace)][-_HISTORY:]
        self._future = []
        self._use(edited, select)

    def _use(self, workspace: Workspace, select: set[str] | None = None) -> None:
        kept = {v.name for v in self.selected()} if select is None else select
        self.workspace = workspace
        self._show(kept)

    def undo(self) -> None:
        if self._past:
            self._future.append(tuple(self.workspace))
            self._use(Workspace(self._past.pop()))

    def redo(self) -> None:
        if self._future:
            self._past.append(tuple(self.workspace))
            self._use(Workspace(self._future.pop()))

    def edit_item(self) -> None:
        chosen = self.selected()
        if len(chosen) != 1:
            return
        old = chosen[0]

        def apply(new: Item) -> None:
            def edit(workspace: Workspace) -> None:
                workspace.rename(old.name, new.name)
                workspace.add(new, replace=True)

            self._change(edit, {new.name})

        if isinstance(old, NamedSystem):
            self._edit_system(old, apply)
            return
        dialog = VariableDialog(old, apply, self)
        dialog.exec()
        dialog.deleteLater()

    def _edit_system(self, old: NamedSystem, apply: Callable[[Item], None]) -> None:
        dialog = SystemDialog(old=old, parent=self)
        while dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                apply(dialog.variables[0])
                break
            except LabControlError as error:  # 名稱重複時回到對話框，不必重新填寫
                self._show_error("無法修改系統", error)
        dialog.deleteLater()

    def remove_variables(self) -> None:
        chosen = self.selected()
        names, counted = [v.name for v in chosen], _counted(chosen)
        if names:
            self._change(lambda workspace: workspace.remove(*names), set())
            self._tell(f"已刪除 {counted}，可以復原")

    # --- 模擬結果 ---

    def set_result_available(self, available: bool) -> None:
        self.result_action.setEnabled(available)

    def take_result(self) -> bool:
        """加入上次執行的紀錄；名稱已存在時詢問。"""
        result = self._result()
        if result is None:
            return False
        try:
            found = result_variables(result)
            if not found:
                raise WorkspaceError(
                    "模型沒有記錄任何訊號", fix="加入「示波器資料」或「記錄到工作區」模組後再執行"
                )
            return self.add_variables(found)
        except LabControlError as error:
            self._show_error("無法取得模擬結果", error)
            return False

    # --- 匯入 ---

    def choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "匯入資料", self._data_folder, _DATA_FILTER)
        if path:
            self.import_file(path)

    def import_file(self, path: str | os.PathLike[str]) -> bool:
        """開啟匯入精靈；回傳是否加入了變數。"""
        path = Path(path)
        self._data_folder = str(path.parent)
        if not self._may_read(path):
            return False
        return self._add_from(ImportDialog(path, self))

    def acquire(self) -> bool:
        """開啟擷取精靈；回傳是否加入了變數。"""
        from labcontrol.gui.acquire_dialog import AcquireDialog  # 使用時才載入驅動

        dialog = AcquireDialog(self._acquisition, self)
        added = self._add_from(dialog)
        self._acquisition = dialog.entries  # 再次擷取時不必重新填寫
        return added

    def choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "影片量測", self._video_folder, _VIDEO_FILTER)
        if path:
            self.measure_video(path)

    def measure_video(self, path: str | os.PathLike[str]) -> bool:
        """開啟影片量測；回傳是否加入了變數。"""
        from labcontrol.gui.video_dialog import VideoDialog  # 會載入 scipy.ndimage

        path = Path(path)
        self._video_folder = str(path.parent)
        return self._add_from(VideoDialog(path, self))

    def enter_values(self) -> bool:
        """開啟輸入數值的對話框；回傳是否加入了變數。"""
        return self._add_from(EntryDialog(usable_name("A", self.workspace), self))

    def create_system(self) -> bool:
        """開啟建立系統的對話框；回傳是否加入了系統。"""
        return self._add_from(SystemDialog(usable_name("G", self.workspace), parent=self))

    def linearize_model(self) -> bool:
        """由主視窗的模型求線性系統，不需要先有變數；回傳是否加入了系統。"""
        from labcontrol.apps.linearize_tool import ModelSource  # 會載入 scipy.linalg
        from labcontrol.gui.linearize_dialog import LinearizeDialog

        source = self._model_copy("無法線性化模型", ModelSource)
        if source is None:
            return False
        name = usable_name("P", self.workspace)
        dialog = LinearizeDialog(source, name, self._linearization, self)
        added = self._add_from(dialog)
        self._linearization = dialog.entries  # 修改模型後再次開啟時，由上次的選擇開始
        return added

    def sweep_model(self) -> bool:
        """以不同的參數重複模擬主視窗的模型，不需要先有變數；回傳是否加入了結果。"""
        from labcontrol.apps.sweep_tool import StudySource  # 使用時才載入
        from labcontrol.gui.sweep_dialog import StudyDialog

        source = self._model_copy("無法掃描參數", StudySource)
        if source is None:
            return False
        dialog = StudyDialog(source, self._study, self)
        added = self._add_from(dialog)
        self._study = dialog.entries
        return added

    def _model_copy[T: ModelCopy](self, failure: str, kind: type[T]) -> T | None:
        """主視窗目前的模型；不能使用時說明原因，``failure`` 是標題。"""
        if self._model is None:
            return None
        try:
            return self._model(self, kind)
        except LabControlError as error:
            self._show_error(failure, error)
            return None

    def identify_system(self) -> bool:
        """開啟系統識別，由選取的輸出與輸入開始；回傳是否加入了結果。"""
        # 會載入 scipy.stats，因此使用時才載入。
        from labcontrol.apps.time_response_tool import looks_like_command
        from labcontrol.gui.identify_dialog import IdentifyDialog

        return self._analyse(
            "無法識別系統",
            "系統識別",
            partial(IdentifyDialog, together=self.selected_variables()),
            order=looks_like_command,  # 一起選取時，輸入不是輸出
        )

    def _add_from(
        self, dialog: EntryDialog | ImportDialog | AnalysisDialog | AcquireDialog
    ) -> bool:
        """名稱重複而取消時回到對話框，不必重新設定。"""
        added = False
        while not added and dialog.exec() == QDialog.DialogCode.Accepted:
            added = self.add_variables(dialog.variables)
        dialog.deleteLater()
        return added

    def _may_read(self, path: Path) -> bool:
        """檔案很大時先詢問：匯入和介面共用直譯器鎖，緊急停止會延後；記憶體用盡時程式會結束。"""
        try:
            size = path.stat().st_size
        except OSError:  # 由精靈說明原因
            return True
        if size <= _LARGE:
            return True
        buttons = QMessageBox.StandardButton
        text = (
            f"「{path.name}」有 {size / 1e6:.0f} MB，匯入時約需要 {size * _MEMORY / 1e9:.1f} GB 的"
            f"記憶體，畫面與緊急停止可能停頓約 {max(1, size * _PAUSE / 1e8):.0f} 秒。\n"
            "使用實機時先關閉輸出並中斷連線，未儲存的內容也先儲存，再繼續匯入。"
        )
        labels = {buttons.Cancel: "取消", buttons.Yes: "繼續"}
        return self._ask("檔案很大", visible(text), labels) == buttons.Yes

    def add_variables(self, variables: tuple[Item, ...]) -> bool:
        """加入並選取變數；名稱已存在時詢問要取代或另外命名。"""
        repeated = [v.name for v in variables if v.name in self.workspace]
        if repeated:
            answer = self._ask_to_overwrite(repeated)
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer == QMessageBox.StandardButton.No:
                used = {v.name for v in self.workspace}
                used |= {v.name for v in variables if v.name not in used}
                renamed = []
                for variable in variables:
                    if variable.name in self.workspace:
                        variable = replace(variable, name=usable_name(variable.name, used))
                        used.add(variable.name)
                    renamed.append(variable)
                variables = tuple(renamed)
        self._change(
            lambda workspace: workspace.add(*variables, replace=True), {v.name for v in variables}
        )
        self._tell(f"已加入 {_counted(variables)}")
        return True

    def _ask_to_overwrite(self, names: list[str]) -> int:
        buttons = QMessageBox.StandardButton
        shown = "、".join(names[:5]) + (f"等 {len(names)} 個" if len(names) > 5 else "")
        labels = {buttons.Yes: "取代", buttons.No: "保留兩者", buttons.Cancel: "取消"}
        text = f"工作區已經有變數「{shown}」。\n「保留兩者」會在新的名稱後面加上編號。"
        return self._ask("變數的名稱重複", visible(text), labels)

    # --- 分析 ---

    def arrange_time(self) -> bool:
        """開啟時間整理，選取的變數一起處理；回傳是否加入了結果。"""
        build = partial(TimeDialog, together=self.selected_variables())
        return self._analyse("無法整理時間", "時間整理", build, timed, "有時間的資料")

    def analyse_spectrum(self) -> bool:
        """開啟頻譜分析，由選取的變數開始；回傳是否加入了結果。"""
        return self._analyse("無法分析頻譜", "頻譜分析", SpectrumDialog)

    def design_filter(self) -> bool:
        """開啟濾波器設計，由選取的變數開始；回傳是否加入了結果。"""
        # 會載入 scipy.signal，約需 0.5 秒，因此使用時才載入。
        from labcontrol.gui.filter_dialog import FilterDialog

        return self._analyse("無法設計濾波器", "濾波", partial(FilterDialog, place=self._place))

    def fit_curve(self) -> bool:
        """開啟曲線擬合，以選取的變數為 y；回傳是否加入了結果。"""
        from labcontrol.gui.fit_dialog import FitDialog  # 會載入 scipy.stats，因此使用時才載入

        return self._analyse("無法擬合曲線", "擬合", FitDialog, fittable, "有時間或一維的實數資料")

    def convert_readings(self) -> bool:
        """開啟查表換算，以選取的變數為讀值；回傳是否加入了結果。"""
        return self._analyse(
            "無法換算讀值", "查表換算", TableDialog, fittable, "有時間或一維的實數資料"
        )

    def solve_linear(self) -> bool:
        """開啟線性代數，以選取的矩陣為 A；回傳是否加入了結果。"""
        return self._analyse(
            "無法計算線性代數",
            "線性代數",
            partial(
                LinearDialog, others=self.workspace.variables, together=self.selected_variables()
            ),
            usable_matrix,
            "矩陣，可以按「輸入數值」直接輸入",
            order=lambda variable: variable.time is not None,
        )

    def solve_equations(self) -> bool:
        """開啟常微分方程式，不需要先有變數；回傳是否加入了結果。"""
        from labcontrol.gui.ode_dialog import OdeDialog  # 會載入 scipy.integrate，因此使用時才載入

        dialog = OdeDialog(self.workspace.variables, self._equations, self)
        added = self._add_from(dialog)
        self._equations = dialog.entries  # 再次開啟時由上次的內容開始
        return added

    def optimize(self) -> bool:
        """開啟最佳化，不需要先有變數；回傳是否加入了結果。"""
        # 會載入 scipy.optimize，因此使用時才載入。
        from labcontrol.gui.optimize_dialog import OptimizeDialog

        dialog = OptimizeDialog(self.workspace.variables, self._optimization, self)
        added = self._add_from(dialog)
        self._optimization = dialog.entries
        return added

    def compare(self) -> bool:
        """開啟誤差比對，由選取的兩個變數開始；回傳是否加入了結果。"""
        from labcontrol.gui.compare_dialog import CompareDialog  # 會載入 scipy.optimize

        build = partial(CompareDialog, together=self.selected_variables())
        return self._analyse(
            "無法比對誤差",
            "誤差比對",
            build,
            # 影片量測的結果附有誤差範圍，因此它是量測，不論在清單中的順序。
            order=lambda variable: f"{variable.name}_誤差" not in self.workspace,
        )

    def measure_positioning(self) -> bool:
        """開啟速度、延遲與死區的估計，由選取的位置開始；回傳是否加入了結果。"""
        # 會載入 scipy.stats，因此使用時才載入。
        from labcontrol.apps.positioning_tool import looks_like_command
        from labcontrol.gui.positioning_dialog import PositioningDialog

        return self._analyse(
            "無法估計速度、延遲與死區",
            "估計",
            partial(
                PositioningDialog,
                others=self.workspace.variables,
                together=self.selected_variables(),
            ),
            fittable,
            "位置，須有時間或是一維的實數資料",
            # 一起選取時，誤差範圍與命令不是位置。
            order=lambda variable: (
                variable.name.endswith(ERROR_SUFFIX) or looks_like_command(variable)
            ),
        )

    def compose_systems(self) -> bool:
        """開啟組合系統，列出選取的系統；回傳是否加入了結果。"""
        together = [item for item in self.selected() if isinstance(item, NamedSystem)]
        name = usable_name("S", self.workspace)
        return self._analyse_system(
            "無法組合系統", partial(ComposeDialog, together=together, name=name)
        )

    def analyse_frequency(self) -> bool:
        """開啟頻域分析，由選取的系統開始；回傳是否加入了結果。"""
        from labcontrol.gui.frequency_dialog import FrequencyDialog  # 會載入 scipy.optimize

        return self._analyse_system("無法分析頻域", FrequencyDialog)

    def analyse_response(self) -> bool:
        """開啟時域分析，由選取的系統或時間序列開始；回傳是否加入了結果。"""
        # 會載入 scipy.optimize，因此使用時才載入。
        from labcontrol.gui.time_response_dialog import TimeResponseDialog

        return self._analyse_any("無法分析時域", TimeResponseDialog)

    def draw_root_locus(self) -> bool:
        """開啟根軌跡，由選取的系統開始；回傳是否加入了結果。"""
        from labcontrol.gui.root_locus_dialog import RootLocusDialog  # 會載入 scipy.optimize

        return self._analyse_system("無法計算根軌跡", RootLocusDialog)

    def tune_controller(self) -> bool:
        """開啟 PID 整定，由選取的系統或時間序列開始；回傳是否加入了結果。"""
        from labcontrol.gui.tuning_dialog import TuningDialog  # 會載入 scipy.optimize

        return self._analyse_any("無法整定 PID", self._design(TuningDialog))

    def design_state_feedback(self) -> bool:
        """開啟狀態回授的設計，由選取的系統開始；回傳是否加入了結果。"""
        # 會載入 scipy.optimize，因此使用時才載入。
        from labcontrol.gui.state_feedback_dialog import StateFeedbackDialog

        return self._analyse_system("無法設計狀態回授", self._design(StateFeedbackDialog))

    def design_estimator(self) -> bool:
        """開啟狀態估計的設計，由選取的系統開始；回傳是否加入了結果。"""
        from labcontrol.gui.estimation_dialog import EstimationDialog  # 會載入 scipy.optimize

        build = self._design(EstimationDialog, variables=self.workspace.variables)
        return self._analyse_system("無法設計狀態估計", build)

    def discretize_system(self) -> bool:
        """開啟離散化，由選取的系統開始；回傳是否加入了結果。"""
        from labcontrol.gui.discretize_dialog import DiscretizeDialog  # 會載入 scipy.optimize

        return self._analyse_system("無法離散化", DiscretizeDialog)

    def convert_system(self) -> bool:
        """開啟轉換寫法，由選取的系統開始；回傳是否加入了結果。"""
        return self._analyse_system("無法轉換寫法", ConvertDialog)

    def _design(self, dialog: Callable[..., AnalysisDialog], **given: Any) -> Callable[..., Any]:
        """可以加入方塊圖，也可以更新已有模組的設計對話框。"""
        return partial(dialog, place=self._place, existing=self._existing, **given)

    def place_systems(self) -> bool:
        """把選取的系統加入主視窗的方塊圖；有一個沒有對應的模組時全部不加入。"""
        if self._place is None:
            return False
        try:
            chosen = [item for item in self.selected() if isinstance(item, NamedSystem)]
            blocks = [(*block_of(item), item.name) for item in chosen]
            told = [self._place(*block) for block in blocks]
        except LabControlError as error:
            self._show_error("無法加入方塊圖", error)
            return False
        if len(told) > 1:
            told = [f"已在主視窗的方塊圖加入 {len(told)} 個模組，須自行連接"]
        self._tell("".join(told))
        return bool(told)

    def _analyse_any(self, failed: str, build: Callable[..., AnalysisDialog]) -> bool:
        """由選取的系統或時間序列開始；一起選取的變數可以當成命令。"""
        from labcontrol.apps.time_response_tool import looks_like_command  # 會載入 scipy.optimize

        variables = [v for v in self.workspace.variables if usable(v)]
        every = [*self.workspace.systems, *variables]
        if not every:
            error = WorkspaceError(
                "工作區沒有線性系統，也沒有可以分析的變數",
                fix="先按「建立系統」輸入轉移函數，或取得模擬結果、匯入有時間的實數資料",
            )
            self._show_error(failed, error)
            return False
        chosen = [v for v in self.selected() if any(v is one for one in every)] or every
        # 一起選取時，命令不是輸出。
        first = min(chosen, key=lambda v: isinstance(v, Variable) and looks_like_command(v))
        return self._add_from(build(every, first, self, together=self.selected_variables()))

    def _analyse_system(self, failed: str, build: Callable[..., AnalysisDialog]) -> bool:
        """由第一個選取的系統開始；沒有系統時說明如何建立。"""
        every = self.workspace.systems
        if not every:
            error = WorkspaceError(
                "工作區沒有線性系統",
                fix="先按「建立系統」輸入轉移函數，或按「模型線性化」由方塊圖取得",
            )
            self._show_error(failed, error)
            return False
        chosen = [item for item in self.selected() if isinstance(item, NamedSystem)] or every
        return self._add_from(build(every, chosen[0], self))

    def _analyse(
        self,
        failed: str,
        what: str,
        build: Callable[..., AnalysisDialog],
        usable: Callable[[Variable], bool] = usable,
        needed: str = "有時間的實數資料",
        order: Callable[[Variable], Any] = lambda variable: 0,
    ) -> bool:
        """由選取的變數開始；有多個可以使用時，選擇 ``order`` 最小的。"""
        every = [v for v in self.workspace.variables if usable(v)]
        if not every:
            error = WorkspaceError(
                "工作區沒有可以分析的變數",
                fix=f"先取得模擬結果或匯入資料；{what}使用{needed}",
            )
            self._show_error(failed, error)
            return False
        chosen = min([v for v in self.selected_variables() if usable(v)] or every, key=order)
        return self._add_from(build(every, chosen, self))

    # --- 檔案 ---

    @property
    def modified(self) -> bool:
        """變數不可修改，因此比較是否為同一個物件；復原到存檔時的樣子就不需要存檔。"""
        now = tuple(self.workspace)
        return len(now) != len(self._saved) or any(
            a is not b for a, b in zip(now, self._saved, strict=True)
        )

    def new(self) -> bool:
        if not self.may_discard():
            return False
        self._load(Workspace(), None, None)
        return True

    def choose_file(self) -> None:
        folder = "" if self._path is None else str(self._path.parent)
        path, _ = QFileDialog.getOpenFileName(self, "開啟工作區檔", folder, _FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str | os.PathLike[str]) -> bool:
        """失敗時顯示原因並保留目前的變數。檔案有問題時，不必先問是否儲存。"""
        try:
            digest = fingerprint(path)  # 在讀取之前：讀取途中被改過時，寧可多提醒一次
            opened = load_workspace(path)
            if self.modified:
                if not self.may_discard():
                    return False
                digest = fingerprint(path)
                opened = load_workspace(path)  # 剛才可能存成同一個檔案
        except LabControlError as error:
            self._show_error("無法開啟工作區檔", error)
            return False
        self._load(opened, Path(path), digest)
        return True

    def _load(self, workspace: Workspace, path: Path | None, digest: str | None) -> None:
        self._path, self._digest = path, digest
        self._past, self._future = [], []
        self._saved = tuple(workspace)
        self._use(workspace, set())

    def save(self) -> bool:
        return self.save_as() if self._path is None else self._write(self._path)

    def save_as(self) -> bool:
        suggested = self._path or Path(_UNTITLED + FORMAT.suffix)
        path = self._choose_path("儲存工作區", suggested, _FILTER, FORMAT.suffix)
        return path is not None and self._write(path)

    def _write(self, path: Path) -> bool:
        same = self._path is not None and self._path.resolve() == path.resolve()
        if same and not self._may_replace(path, self._digest):
            return False
        try:
            save_workspace(path, self.workspace)
        except LabControlError as error:
            self._show_error("無法儲存工作區檔", error)
            return False
        self._path, self._digest = path, fingerprint(path)
        self._saved = tuple(self.workspace)
        self._show_state()
        self._tell(f"已儲存：{path.name}")
        return True

    def may_discard(self) -> bool:
        """有未儲存的改變時先詢問；回傳是否可以繼續。"""
        if not self.modified:
            return True
        answer = self._ask_to_save("工作區")
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def may_close(self) -> bool:
        """結束本軟體之前，詢問未儲存的變數與執行中的程式。"""
        return self.may_discard() and self.console.may_close()

    def shut_down(self) -> None:
        self.console.shut_down()
        self.close()

    # --- 更新畫面 ---

    def _show(self, select: set[str] = frozenset()) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.workspace))
        for row, variable in enumerate(self.workspace):
            unit = ""
            if isinstance(variable, Variable):
                unit = (variable.unit or "") + _KINDS.get(variable.temperature, "")
            for column, text in enumerate(
                (variable.name, variable.describe(), unit, variable.note)
            ):
                item = QTableWidgetItem(visible(text))
                item.setToolTip(_plain(text))
                self.table.setItem(row, column, item)
        self._fit_names()
        self.table.blockSignals(False)
        self.table.setVisible(len(self.workspace) > 0)
        self.empty.setVisible(len(self.workspace) == 0)
        self.select(set(select))
        self._show_state()

    def _fit_names(self) -> None:
        """依名稱的長度調整欄寬；使用者自己拖曳過之後就不再改變。"""
        if self.table.columnWidth(0) != self._name_width:
            return
        least, most = _NAME_WIDTHS
        self._name_width = min(max(self.table.sizeHintForColumn(0), least), most)
        self.table.setColumnWidth(0, self._name_width)

    def _show_selected(self) -> None:
        chosen = self.selected()
        self.edit_action.setEnabled(len(chosen) == 1)
        self.remove_action.setEnabled(bool(chosen))
        any_system = any(isinstance(v, NamedSystem) for v in chosen)
        self.place_action.setEnabled(self._place is not None and any_system)
        self.console.set_selection(bool(chosen))
        variables = self.selected_variables()
        systems = [v for v in chosen if isinstance(v, NamedSystem)]
        self.plot.show_variables(self.workspace.variables, variables)
        self.values.show_variable(variables[0] if variables else None, max(0, len(variables) - 1))
        self.system_view.show_system(systems[0] if systems else None, max(0, len(systems) - 1))
        # 只列出和選取的內容有關的分頁；沒有選取時維持原本的兩頁。
        for page in (self.plot, self.values):
            self.tabs.setTabVisible(self.tabs.indexOf(page), bool(variables) or not systems)
        self.tabs.setTabVisible(self.tabs.indexOf(self.system_view), bool(systems))

    def _show_state(self) -> None:
        name = _UNTITLED if self._path is None else visible(self._path.name)
        self.setWindowTitle(f"{name}{' *' if self.modified else ''} - 工作區 - LabControl")
        self.save_action.setEnabled(
            self.modified or (self._path is None and len(self.workspace) > 0)
        )
        self.undo_action.setEnabled(bool(self._past))
        self.redo_action.setEnabled(bool(self._future))

    def _tell(self, text: str) -> None:
        self.statusBar().showMessage(visible(text), _MESSAGE_MS)


def _counted(items: Sequence[Item]) -> str:
    """例如「2 個變數、1 個系統」。"""
    systems = sum(isinstance(v, NamedSystem) for v in items)
    counts = ((len(items) - systems, "變數"), (systems, "系統"))
    return "、".join(f"{count} 個{what}" for count, what in counts if count) or "0 個變數"


class _NameDelegate(QStyledItemDelegate):
    """名稱太長時省略中間：分析結果的開頭相同，要看結尾才分得出是哪一個。"""

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().initStyleOption(option, index)
        option.textElideMode = Qt.TextElideMode.ElideMiddle


def _plain(text: str) -> str:
    """提示會被當成 HTML；內容可能來自別人的檔案。"""
    return visible(text).replace("&", "&amp;").replace("<", "&lt;")
