"""擷取精靈：選擇裝置、通道、取樣率與觸發，即時顯示後加入工作區或匯出。

只選用輸入通道，因此不會輸出。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.acquire_tool import Capture, acquirable, chart_of, practise
from labcontrol.apps.acquired import acquired_variables
from labcontrol.apps.background import Lookup
from labcontrol.apps.devicelibrary import DeviceLibrary
from labcontrol.apps.export import csv_names, write_samples
from labcontrol.apps.paramtext import normalized, parse_number
from labcontrol.apps.workbench import SettingsError, in_range
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import ChartView
from labcontrol.gui.device_dialog import Selection, Sources
from labcontrol.gui.file_prompts import FilePrompts
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.acquisition import Edge, Samples, Trigger, check_request
from labcontrol.io.calibration import CalibratedDevice
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, DeviceError
from labcontrol.io.drivers import DriverRegistry, load_drivers
from labcontrol.io.simulated import SimulatedDevice

_POLL_MS = 100
_REST = 4  # 重畫之後至少休息這麼多倍的時間，資料很多時介面仍有回應
_CSV = "文字資料檔 (*.csv)"
_ABOUT = (
    "裝置以自己的時脈取樣，適合頻譜分析與變化快的訊號。只讀取輸入通道，不會輸出；同一個裝置正在"
    "執行模型時不能使用。"
)
_TEXTS = {
    "rate": "1000",
    "count": "2000",
    "level": "0",
    "hysteresis": "0",
    "before": "0",
    "wait": "",
    "frequency": "50",
    "noise": "0",
}


@dataclass(frozen=True)
class CaptureEntries:
    """填寫的內容，再次開啟時填回。"""

    selection: Selection = field(default_factory=Selection)
    names: tuple[str, ...] = ()
    edge: Edge | None = None
    trigger_channel: str | None = None
    texts: Mapping[str, str] = field(default_factory=lambda: dict(_TEXTS))


class AcquireDialog(FilePrompts, QDialog):
    """按「加入工作區」後，結果在 ``variables``。"""

    def __init__(
        self,
        entries: CaptureEntries | None = None,
        parent: QWidget | None = None,
        *,
        drivers: DriverRegistry | None = None,
        library: DeviceLibrary | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("擷取資料")
        self.resize(1080, 720)
        entries = entries or CaptureEntries()
        self.variables: tuple[Variable, ...] = ()
        self._capture: Capture | None = None
        self._export: Lookup[None] | None = None
        self._export_path = Path()
        self._folder = Path()
        self._drawn: Samples | None = None
        self._kept = True  # 目前的資料已匯出或加入工作區，或還沒有資料
        self._closing = False
        self._device: Device | None = None  # 已套用校正
        self._shown: tuple[object, ...] | None = None  # 清單列出的是哪個裝置
        self._names = entries.names
        self._trigger_channel = entries.trigger_channel

        self.sources = Sources(
            load_drivers() if drivers is None else drivers,
            SimulatedDevice(),
            entries.selection,
            DeviceLibrary() if library is None else library,
        )
        self.channels = QListWidget()
        self.channels.setAccessibleName("要擷取的通道")
        self.channels.setMinimumHeight(110)
        self.boxes = {name: QLineEdit(entries.texts[name]) for name in _TEXTS}
        self.edge = QComboBox()
        self.edge.addItem("不使用，立即開始", None)
        for edge in Edge:
            self.edge.addItem(f"{edge.value}時", edge)
        self.edge.setCurrentIndex(self.edge.findData(entries.edge))
        self.trigger_channel = QComboBox()
        self.boxes["wait"].setPlaceholderText("留白時一直等到按「停止」")
        self.boxes["hysteresis"].setToolTip(
            "須先離開準位這麼多，再越過時才算；大於雜訊的上下範圍，才不會錯誤觸發"
        )
        self.boxes["before"].setToolTip("包含在總筆數中；取得這麼多筆之前的觸發不算")
        self.boxes["noise"].setToolTip("標準差，以通道範圍的百分比表示；只用於類比輸入")
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for title, box in (
            ("通道", self.channels),
            ("取樣率 (Hz)", self.boxes["rate"]),
            ("每個通道的筆數", self.boxes["count"]),
            ("觸發", self.edge),
            ("觸發的通道", self.trigger_channel),
            ("準位", self.boxes["level"]),
            ("遲滯", self.boxes["hysteresis"]),
            ("觸發之前的筆數", self.boxes["before"]),
            ("最多等待 (秒)", self.boxes["wait"]),
            ("模擬訊號的頻率 (Hz)", self.boxes["frequency"]),
            ("模擬的雜訊 (%)", self.boxes["noise"]),
        ):
            box.setAccessibleName(title)
            self.form.addRow(title, box)
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.start_button, self.stop_button = QPushButton("開始擷取"), QPushButton("停止")
        self.stop_button.setToolTip("停止並保留已取得的資料")
        for button in (self.start_button, self.stop_button):
            button.setAutoDefault(False)
        self._settings = QWidget()
        column = QVBoxLayout(self._settings)
        column.addLayout(self.form)
        column.addWidget(self.message)
        column.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(self._settings)
        actions = QHBoxLayout()
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        left = QWidget()
        left.setFixedWidth(360)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(area, 1)
        column.addLayout(actions)
        self.chart = ChartView()
        self.chart.logarithmic.hide()
        self.status = Hint()
        right = QVBoxLayout()
        right.addWidget(self.chart, 1)
        right.addWidget(self.status)
        body = QHBoxLayout()
        body.addWidget(left)
        body.addLayout(right, 1)
        buttons = QDialogButtonBox()
        self.export_button = buttons.addButton("匯出 CSV…", QDialogButtonBox.ButtonRole.ActionRole)
        self.export_button.setAutoDefault(False)
        self.add_button = buttons.addButton("加入工作區", QDialogButtonBox.ButtonRole.AcceptRole)
        self.add_button.setAutoDefault(False)
        self.close_button = buttons.addButton("關閉", QDialogButtonBox.ButtonRole.RejectRole)
        self.close_button.setAutoDefault(False)
        layout = QVBoxLayout(self)
        layout.addWidget(self.sources)
        layout.addWidget(plain_label(_ABOUT))
        layout.addLayout(body, 1)
        layout.addWidget(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self.sources.changed.connect(self._source_changed)
        self.channels.itemChanged.connect(self._channels_changed)
        self.edge.currentIndexChanged.connect(self._explain)
        self.trigger_channel.currentIndexChanged.connect(self._explain)
        for box in self.boxes.values():
            box.textChanged.connect(self._explain)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.export_button.clicked.connect(self.export)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._source_changed()

    # --- 設定 ---

    @property
    def entries(self) -> CaptureEntries:
        sources = self.sources
        kept = sources.simulated or sources.practising
        saved = sources.saved
        return CaptureEntries(
            Selection(
                driver=sources.key[0],
                address=sources.key[1],
                device=None if kept else sources.device,
                digest=None if saved is None else saved.digest,
            ),
            self._chosen_names(),
            self.edge.currentData(),
            self.trigger_channel.currentData(),
            {name: box.text() for name, box in self.boxes.items()},
        )

    def _source_changed(self) -> None:
        """裝置改變時重新列出通道；只是說明改變時保留勾選。"""
        found = self.sources.device
        shown = (found, self.sources.key)
        if self._shown is None or shown != self._shown:
            if self._shown is not None and self._shown[0] is not None:
                self._names = self._chosen_names()
            self._shown = shown
            self._device = found
            saved = self.sources.saved
            if found is not None and saved is not None and saved.config.calibrations:
                try:
                    self._device = CalibratedDevice(found, saved.config.calibrations)
                except LabControlError as error:
                    self._device = None
                    self._list_channels()
                    self.message.show_text(str(error), problem=True)
                    self.start_button.setEnabled(False)
                    return
            self._list_channels()
        self._explain()

    def _list_channels(self) -> None:
        """相同名稱的通道保持勾選；都沒有時勾選第一個。"""
        self.channels.blockSignals(True)
        self.channels.clear()
        offered = () if self._device is None else acquirable(self._device)
        wanted = [c.name for c in offered if c.name in self._names]
        wanted = wanted or [c.name for c in offered[:1]]
        for channel in offered:
            item = QListWidgetItem(visible(_describe(channel)))
            item.setData(Qt.ItemDataRole.UserRole, channel)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            chosen = channel.name in wanted
            item.setCheckState(Qt.CheckState.Checked if chosen else Qt.CheckState.Unchecked)
            self.channels.addItem(item)
        self.channels.blockSignals(False)
        self._list_trigger_channels()

    def _channels_changed(self) -> None:
        self._list_trigger_channels()
        self._explain()

    def _list_trigger_channels(self) -> None:
        """只能用正在擷取的通道觸發。"""
        before = self.trigger_channel.currentData() or self._trigger_channel
        self.trigger_channel.blockSignals(True)
        self.trigger_channel.clear()
        for channel in self._chosen():
            self.trigger_channel.addItem(channel.name, channel.name)
        self.trigger_channel.setCurrentIndex(max(0, self.trigger_channel.findData(before)))
        self.trigger_channel.blockSignals(False)

    def _chosen(self) -> tuple[ChannelSpec, ...]:
        items = (self.channels.item(row) for row in range(self.channels.count()))
        return tuple(
            item.data(Qt.ItemDataRole.UserRole)
            for item in items
            if item.checkState() is Qt.CheckState.Checked
        )

    def _chosen_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self._chosen())

    def _number(self, name: str) -> float:
        title = self.boxes[name].accessibleName()
        text = self.boxes[name].text()
        if not normalized(text):
            raise SettingsError(f"沒有填入{title}", fix="填入數值")
        return in_range(title, parse_number(text, title))

    def _whole(self, name: str) -> int:
        value = self._number(name)
        if not value.is_integer():
            title = self.boxes[name].accessibleName()
            raise SettingsError(f"{title}「{value:g}」不是整數", fix="填入整數")
        return int(value)

    def _request(self) -> tuple[float, int, tuple[ChannelSpec, ...], Trigger | None]:
        """依欄位的取樣率、筆數、通道與觸發；不合規定時丟出錯誤。"""
        device, channels = self._device, self._chosen()
        if device.acquisition is None:
            raise DeviceError(
                "不能以自己的時脈連續擷取",
                fix="改用支援連續擷取的裝置，或執行模型逐點讀取",
                device=device.name,
            )
        if not channels:
            raise SettingsError("還沒有選擇通道", fix="在清單中勾選要擷取的通道")
        rate, count, trigger = self._number("rate"), self._whole("count"), None
        edge = self.edge.currentData()
        if edge is not None:
            digital = self._digital_trigger
            wait = self._number("wait") if normalized(self.boxes["wait"].text()) else None
            trigger = Trigger(
                self.trigger_channel.currentData(),
                edge,
                0.0 if digital else self._number("level"),
                0.0 if digital else self._number("hysteresis"),
                self._whole("before"),
                wait,
            )
        check_request(device, rate, count, channels, trigger)
        return rate, count, channels, trigger

    def _practice(self) -> tuple[float, float]:
        """模擬訊號的頻率，與雜訊占範圍的比例。"""
        frequency, noise = self._number("frequency"), self._number("noise")
        if frequency < 0 or noise < 0:
            raise SettingsError("模擬訊號的頻率與雜訊不能是負值", fix="填入 0 以上的數值")
        return frequency, noise / 100

    @property
    def _digital_trigger(self) -> bool:
        name = self.trigger_channel.currentData()
        return any(c.name == name and c.kind is ChannelKind.DIGITAL for c in self._chosen())

    def _explain(self) -> None:
        """只顯示有作用的欄位，並說明目前的設定或問題。"""
        triggered = self.edge.currentData() is not None
        for name in ("before", "wait"):
            self.form.setRowVisible(self.boxes[name], triggered)
        self.form.setRowVisible(self.trigger_channel, triggered)
        for name in ("level", "hysteresis"):
            self.form.setRowVisible(self.boxes[name], triggered and not self._digital_trigger)
        for name in ("frequency", "noise"):
            self.form.setRowVisible(self.boxes[name], self.sources.simulated)
        running = self._capture is not None  # 先決定能否修改，說明的文字才有正確的顏色
        self._settings.setEnabled(not running)
        self.sources.setEnabled(not running)
        ready = False
        if self.sources.busy:
            self.message.show_text(self.sources.busy)
        elif self._device is None:
            issue = self.sources.issue
            text = "" if issue is None else f"{issue.reason}\n修正方式：{issue.fix}"
            self.message.show_text(text, problem=True)
        else:
            try:
                rate, count, channels, _ = self._request()
                if self.sources.simulated:
                    self._practice()
            except LabControlError as error:
                self.message.show_text(str(error), problem=True)
            else:
                ready = True
                self.message.show_text(_summary(rate, count, channels))
        self._show_buttons(ready)

    def _show_buttons(self, ready: bool) -> None:
        running, exporting = self._capture is not None, self._export is not None
        self.start_button.setEnabled(ready and not running and not exporting)
        self.start_button.setText("開始擷取" if self._drawn is None else "重新擷取")
        self.start_button.setToolTip("" if self._kept else "目前的資料還沒有保存，會先詢問")
        self.stop_button.setEnabled(running and not self._closing)
        has_data = self._drawn is not None and len(self._drawn) > 0
        self.export_button.setEnabled(has_data and not running and not exporting)
        self.add_button.setEnabled(has_data and not running and not exporting)
        self.close_button.setEnabled(not self._closing and not exporting)

    # --- 擷取 ---

    def start(self) -> None:
        try:
            rate, count, channels, trigger = self._request()
            names = tuple(channel.name for channel in channels)
            practice = self._practice() if self.sources.simulated else None
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        if not self._may_lose("重新擷取"):
            return
        if practice is not None:
            practise(self.sources.device, names, *practice)
        self._drawn, self._kept = None, True
        self.chart.show_chart(None)
        self.status.show_text("連線中…")
        self._capture = Capture(self._device, rate, count, names, trigger)
        self._timer.start(_POLL_MS)
        self._explain()

    def stop(self) -> None:
        if self._capture is not None:
            self._capture.stop()
            self.stop_button.setEnabled(False)

    def _poll(self) -> None:
        if self._export is not None:
            self._poll_export()
            return
        capture = self._capture
        if capture is None:
            self._timer.stop()
            return
        finished = capture.done  # 先查看，之後取得的資料才確定是最後的
        samples = capture.samples
        if samples is not None and len(samples):
            self._draw(samples)
        if not finished:
            self._show_progress(capture, samples)
            return
        self._timer.stop()
        self._capture = None
        if samples is not None:
            self._drawn, self._kept = samples, not len(samples)
        self._show_result(samples, capture.error)
        self._explain()
        if self._closing:
            self._closing = False
            self._explain()
            self.reject()

    def _draw(self, samples: Samples) -> None:
        if self._drawn is not None and len(self._drawn) == len(samples):
            return
        begin = perf_counter()
        self.chart.show_chart(chart_of(samples))
        self._drawn = samples
        spent = 1000 * (perf_counter() - begin)
        self._timer.setInterval(max(_POLL_MS, round(_REST * spent)))

    def _show_progress(self, capture: Capture, samples: Samples | None) -> None:
        if self._closing:
            self.status.show_text("正在停止並關閉連線…")
        elif samples is None:
            self.status.show_text("連線中…")
        elif samples.before is None:
            text = f"等待觸發，已檢查 {capture.examined} 筆"
            if capture.span is not None:
                low, high = capture.span
                text += f"；{samples.trigger.channel} 在 {low:.6g} 到 {high:.6g} 之間"
            self.status.show_text(text)
        else:
            self.status.show_text(f"擷取中：{len(samples)} / {samples.requested_count} 筆")

    def _show_result(self, samples: Samples | None, error: Exception | None) -> None:
        lines = []
        if samples is not None:
            lines.append(
                f"{_source(samples)}：取得 {len(samples)} 筆，取樣率 {samples.rate:.9g} Hz"
            )
            lines += samples.notes
        if error is not None:
            known = isinstance(error, LabControlError)
            lines.append(
                str(error) if known else f"發生未預期的錯誤：{type(error).__name__}：{error}"
            )
        self.status.show_text("\n".join(lines), problem=error is not None)

    # --- 匯出 ---

    def export(self) -> None:
        if self._drawn is None or not len(self._drawn) or self._export is not None:
            return
        name = csv_names("擷取", [self._drawn.device])[0]
        path = self._choose_path("匯出擷取的資料", self._folder / name, _CSV, ".csv")
        if path is None:
            return
        self._folder, self._export_path = path.parent, path
        variables = acquired_variables(self._drawn)
        self._export = Lookup(lambda: write_samples(path, variables))
        self.status.show_text("匯出中…")
        self._timer.start(_POLL_MS)
        self._explain()

    def _poll_export(self) -> None:
        if not self._export.done:
            return
        self._timer.stop()
        error, self._export = self._export.error, None
        if error is None:
            self._kept = True
            self.status.show_text(f"已匯出：{self._export_path.name}")
        else:
            self._show_result(self._drawn, error)
        self._explain()

    # --- 結束 ---

    def _may_lose(self, action: str) -> bool:
        """資料還沒有保存時先詢問；擷取到的資料不一定能重做。"""
        if self._kept:
            return True
        buttons = QMessageBox.StandardButton
        labels = {buttons.Cancel: "取消", buttons.Discard: "捨棄"}
        text = f"擷取的 {len(self._drawn)} 筆資料還沒有加入工作區，也沒有匯出。要捨棄並{action}嗎？"
        return self._ask("捨棄資料", text, labels) == buttons.Discard

    def accept(self) -> None:
        if not self.add_button.isEnabled():
            return
        self.variables = acquired_variables(self._drawn)
        super().accept()

    def reject(self) -> None:
        """擷取中先停止並等連線關閉，否則接著的連線會失敗。"""
        if self._export is not None:
            return
        if self._capture is not None:
            self._closing = True
            self._capture.stop()
            self._explain()
            return
        if self._may_lose("關閉"):
            super().reject()


def _source(samples: Samples) -> str:
    """裝置的名稱與驗證情形；兩者相同時不重複。"""
    same = samples.device == samples.verification
    return samples.device if same else f"{samples.device}（{samples.verification}）"


def _describe(channel: ChannelSpec) -> str:
    """例如「AI0（類比輸入，0 到 5 V）」。"""
    if channel.kind is not ChannelKind.ANALOG:
        return f"{channel.name}（{channel.label}）"
    unit = "" if channel.unit == "1" else f" {channel.unit}"
    return f"{channel.name}（{channel.label}，{channel.minimum:g} 到 {channel.maximum:g}{unit}）"


def _summary(rate: float, count: int, channels: tuple[ChannelSpec, ...]) -> str:
    return (
        f"{len(channels)} 個通道，約 {count / rate:.6g} 秒。高於 {rate / 2:g} Hz 的成分會混成錯誤的"
        "低頻，須在量測之前濾除。"
    )
