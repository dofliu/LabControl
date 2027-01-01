"""連接裝置之前的設定：模型的每個通道使用裝置的哪個通道，以及輸出的安全值與限制。"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.background import Lookup
from labcontrol.apps.calibration_tool import convertible, measurable
from labcontrol.apps.devicelibrary import DeviceLibrary, SavedDevice, check_config, driver_of
from labcontrol.apps.hardware import (
    Choice,
    Connection,
    Issue,
    Need,
    check,
    propose,
    simulated_channels,
    suggested_timeout,
)
from labcontrol.apps.paramtext import exact_number, normalized, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import same_unit
from labcontrol.gui.address_box import AddressBox
from labcontrol.gui.calibration_dialog import CalibrationDialog
from labcontrol.gui.labels import Hint, plain_label
from labcontrol.io.calibration import CalibratedDevice, Calibration
from labcontrol.io.device import ChannelKind, ChannelSpec, Device
from labcontrol.io.deviceconfig import DeviceConfig, create_device
from labcontrol.io.drivers import Driver, DriverRegistry, SimulatedDriver, Target, load_drivers
from labcontrol.io.safety import OutputLimit
from labcontrol.io.simulated import SimulatedDevice

UNLIMITED = "不限制"
_ABOUT = (
    "模擬裝置在這台電腦中執行，不會輸出到任何硬體，用來在接上實機之前確認設定與操作。\n"
    "連線後輸出保持關閉，按「啟用輸出」才會送出命令。軟體的緊急停止不能取代實體急停。"
)
_ABOUT_REAL = (
    "讀取通道與連線時，資料會送到所選的連接埠，並可能使控制板重新開機，因此只選擇確定是控制板的"
    "連接埠。開機時腳位是高阻抗，會動作的電路須以外接電阻決定電位。\n"
    "連線後控制板收到安全值，輸出保持關閉，按「啟用輸出」並確認後才會送出命令。"
    "軟體的緊急停止不能取代實體急停。"
)
_ABOUT_SAVED = (
    "這個裝置在這台電腦中模擬，不會輸出到任何硬體；通道與讀值來自「裝置管理」中的設定。\n"
    "連線後輸出保持關閉，按「啟用輸出」才會送出命令。軟體的緊急停止不能取代實體急停。"
)
_SIMULATED = ""
_SAVED = "裝置設定："  # 後面是設定檔的路徑
_DISABLED = "停用："
_POLL_MS = 50
_HEADERS = ("模型的通道", "裝置的通道", "校正", "安全值", "下限", "上限", "每秒最多改變")
_TIMEOUT = "命令時限"


@dataclass(frozen=True)
class Setup:
    """使用者填寫的內容（欄位的文字），下次開啟時填回。鍵是模型的通道名稱與欄位。"""

    channels: Mapping[str, str] = field(default_factory=dict)
    fields: Mapping[tuple[str, str], str] = field(default_factory=dict)
    timeout: str | None = None  # 使用者沒有改過時是 None，改用建議值
    driver: str = _SIMULATED  # 驅動的代號
    address: str = ""
    device: Device | None = None  # 讀取過通道的實機；重新連線時由驅動確認仍是同一塊
    calibrations: Mapping[str, Calibration] = field(default_factory=dict)  # 鍵是裝置的通道
    digest: str | None = None  # 裝置設定檔的內容；之後改過時，改用檔案中的校正


class _Row:
    """模型的一個通道。輸入沒有限制；使用模擬裝置時改為設定它的讀值。"""

    def __init__(self, need: Need, channels: tuple[ChannelSpec, ...], simulated: bool) -> None:
        self.need = need
        wanted = need.points[0].wanted
        self.digital = wanted.kind is ChannelKind.DIGITAL
        unit = "" if wanted.unit in (None, "1") else f"，{wanted.unit}"
        self.label = plain_label(f"{need.name}（{need.label}{unit}）")
        self.label.setWordWrap(False)
        names = "、".join(dict.fromkeys(point.name for point in need.points))
        self.label.setToolTip(visible(f"模組：{names}").replace("&", "&amp;").replace("<", "&lt;"))
        self.channel = QComboBox()
        self.channel.addItem("請選擇", None)
        # 種類相同但範圍不合的也列出，選擇後會說明原因。
        usable = [c for c in channels if need.usable_kind(c)]
        self.direct = bool(usable)  # 有種類相同的通道
        self.adjustable = wanted.kind is ChannelKind.ANALOG
        if self.adjustable and need.writes:  # PWM 校正後可以當作類比輸出
            usable += [c for c in channels if c.kind is ChannelKind.PWM]
        self.channels = {c.name: c for c in usable}
        for name, channel in self.channels.items():
            pwm = channel.kind is ChannelKind.PWM and self.adjustable
            self.channel.addItem(f"{name}（PWM，以校正換算）" if pwm else name, name)
        self.scaled: ChannelSpec | None = None  # 校正後的通道，沒有校正時是 None
        self.calibrate = QPushButton()
        self.calibrate.setAutoDefault(False)
        self.calibrate.setAccessibleName(f"{need.name} 的校正")
        self.raw_unit = QLabel()
        self.channel.setAccessibleName(f"{need.name} 的裝置通道")
        self.fields: dict[str, QWidget] = {}
        if not (need.writes or simulated):
            pass  # 讀值由控制板傳回
        elif self.digital:
            box = QComboBox()
            if need.writes:
                box.addItem("請選擇", "")
            box.addItem("假", "false")
            box.addItem("真", "true")
            self.fields["safe" if need.writes else "reading"] = box
        elif need.writes:
            for name in ("safe", "minimum", "maximum", "rate"):
                self.fields[name] = QLineEdit()
            self.fields["rate"].setPlaceholderText(f"數值或「{UNLIMITED}」")
            servo = wanted.kind is ChannelKind.SERVO
            self.fields["safe"].setPlaceholderText("必填，0 是停止脈波" if servo else "必填")
        else:
            self.fields["reading"] = QLineEdit("0")
        titles = {
            "safe": "安全值",
            "minimum": "下限",
            "maximum": "上限",
            "rate": "每秒最多改變",
            "reading": "模擬的讀值",
        }
        self.titles = titles
        for name, box in self.fields.items():
            box.setAccessibleName(f"{need.name} 的{titles[name]}")
        self.show_calibration(None)

    @property
    def chosen(self) -> ChannelSpec | None:
        return self.channels.get(self.channel.currentData())

    def show_calibration(self, calibration: Calibration | None) -> None:
        chosen = self.chosen
        self.calibrate.setEnabled(chosen is not None and measurable(chosen))
        self.calibrate.setText("校正…" if calibration is None else "已校正…")
        text = "以標準器量得的值，把通道的原始值換算成模型使用的物理量"
        if calibration is not None:
            text = "\n".join(calibration.describe())
        self.calibrate.setToolTip(visible(text).replace("&", "&amp;").replace("<", "&lt;"))
        unit = "" if chosen is None or chosen.unit in (None, "1") else f"{chosen.unit}，"
        self.raw_unit.setText("" if calibration is None else f"{unit}校正前的原始值")

    def advice(self) -> str:
        """改用校正就能解決時，加在修正方式後面的說明。"""
        wanted, chosen = self.need.points[0].wanted, self.chosen
        if not self.adjustable or self.scaled is not None:
            return ""
        if chosen is None:
            return "" if self.direct or not self.channels else "；也可以選擇 PWM 通道並加以校正"
        if self.need.usable_kind(chosen) and same_unit(chosen.unit, wanted.unit):
            return ""
        return "；或按「校正…」，以標準器量得的值換算" + (
            "" if wanted.unit == "1" else f"成 {wanted.unit}"
        )

    def text(self, name: str) -> str:
        box = self.fields[name]
        return box.currentData() if isinstance(box, QComboBox) else box.text()

    def fill(self, name: str, text: str) -> None:
        box = self.fields[name]
        if isinstance(box, QComboBox):
            box.setCurrentIndex(max(box.findData(text), 0))
        else:
            box.setText(text)

    def show_range(self) -> None:
        """上下限留白時使用通道的範圍，因此以淡色顯示它；校正後是物理量。"""
        channel = self.scaled or self.chosen
        for name in ("minimum", "maximum"):
            if name in self.fields:
                text = "" if channel is None else exact_number(float(getattr(channel, name)))
                self.fields[name].setPlaceholderText(text)

    def limit(self, problems: list[Issue]) -> OutputLimit:
        """輸出的限制；填寫有問題時加入 ``problems``，並以可通過檢查的值代替。"""

        def number(name: str) -> float | None:
            text = normalized(self.text(name))
            if name == "rate" and text == UNLIMITED:
                return math.inf
            if not text:
                if name in ("safe", "rate"):
                    fix = "填入數值" + (
                        f"；確定不需要時填「{UNLIMITED}」" if name == "rate" else ""
                    )
                    problems.append(Issue(f"沒有填入{self.titles[name]}", fix, self.need))
                return None
            try:
                return parse_number(text, self.titles[name])
            except LabControlError as error:
                problems.append(Issue(error.reason, error.fix, self.need))
                return None

        before = len(problems)
        if self.digital:
            text = self.text("safe")
            if not text:
                problems.append(Issue("沒有選擇安全值", "選擇真或假", self.need))
            return OutputLimit(safe=text == "true")
        limit = OutputLimit(*(number(name) for name in ("safe", "minimum", "maximum", "rate")))
        if len(problems) > before:
            channel = self.scaled or self.chosen
            return OutputLimit(0.0 if channel is None else channel.minimum, rate=math.inf)
        return limit

    def reading(self) -> float | bool:
        text = self.text("reading")
        return text == "true" if self.digital else parse_number(text, self.titles["reading"])


class Sources(QWidget):
    """選擇裝置：模擬裝置，或某個驅動的位置（例如連接埠）；實機須先讀取通道。

    列出位置與讀取通道都在背景進行。不會自動讀取：選錯連接埠時，資料會送到別的設備。

    ``simulated`` 是 None 時只選擇實機的位置，不讀取通道，由使用者的下一個動作連接。
    ``library`` 中的裝置設定也可以選擇；位址以設定為準，不能在這裡修改。
    """

    changed = Signal()  # ``device`` 或說明有改變
    _latest: ClassVar[Lookup | None] = None  # 最近一次讀取，可能屬於已關閉的對話框

    def __init__(
        self,
        drivers: DriverRegistry,
        simulated: Device | None,
        setup: Setup,
        library: DeviceLibrary | None = None,
    ) -> None:
        super().__init__()
        self._library = library
        self._drivers = drivers
        self._simulated = simulated
        self._device: Device | None = None  # 讀取過通道的實機
        self._read_from: tuple[str, str] | None = None
        self._listing: tuple[str, Lookup[tuple[Target, ...]]] | None = None
        self._reading: Lookup[Device] | None = None
        self._failure: Exception | None = None  # 最近一次讀取失敗的原因
        self._list_failure: Exception | None = None
        self._unusable: Exception | None = None  # 選擇的裝置設定有問題
        self.issue: Issue | None = None  # 還不能使用裝置的原因

        self.kind = QComboBox()
        self.kind.setAccessibleName("裝置的種類")
        if simulated is not None:
            self.kind.addItem("模擬裝置", _SIMULATED)
        for saved in library.devices if library is not None else ():
            self.kind.addItem(visible(library.title(saved)), f"{_SAVED}{saved.path}")
        for driver in drivers:
            label = driver.device.verification_label()
            self.kind.addItem(visible(f"{driver.name}（{label}）"), driver.type_id)
        self._disabled = {}
        for problem in drivers.problems:
            key = f"{_DISABLED}{problem.plugin}"
            self._disabled[key] = problem
            self.kind.addItem(visible(f"{problem.plugin}（驅動已停用）"), key)
        self.address = AddressBox("連接埠")
        self.list_button = QPushButton("重新列出")
        self.read_button = QPushButton("讀取通道")
        self.read_button.setToolTip("連接控制板並讀取它有哪些通道，不會輸出")
        for button in (self.list_button, self.read_button):
            button.setAutoDefault(False)
        self._place = QWidget()
        place = QHBoxLayout(self._place)
        place.setContentsMargins(0, 0, 0, 0)
        self._place_label = QLabel("連接埠")
        place.addWidget(self._place_label)
        place.addWidget(self.address, 1)
        place.addWidget(self.list_button)
        place.addWidget(self.read_button)
        self.read_button.setVisible(simulated is not None)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("裝置"))
        layout.addWidget(self.kind)
        layout.addWidget(self._place, 1)
        layout.addStretch(0)

        index = self.kind.findData(setup.driver)
        if index >= 0:
            self.kind.setCurrentIndex(index)
            self.address.setEditText(setup.address)
        # 裝置設定在這之後改過時，先前讀取的通道與校正都不再使用。
        same = self.saved is None or self.saved.digest == setup.digest
        self.restored = index >= 0 and same
        self._use_saved()
        if self.restored and setup.device is not None:
            self._device, self._read_from = setup.device, (setup.driver, setup.address)
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.address.editTextChanged.connect(self._update)
        self.list_button.clicked.connect(self._list)
        self.read_button.clicked.connect(self._read)
        self._update()
        self._list()

    @property
    def simulated(self) -> bool:
        return self.kind.currentData() == _SIMULATED

    @property
    def saved(self) -> SavedDevice | None:
        """選擇的裝置設定。"""
        kind = self.kind.currentData()
        if self._library is None or not isinstance(kind, str) or not kind.startswith(_SAVED):
            return None
        return self._library.find(Path(kind.removeprefix(_SAVED)))

    @property
    def practising(self) -> bool:
        """選擇的裝置設定是模擬裝置；不通訊，因此不必按「讀取通道」。"""
        return self.saved is not None and self.saved.config.driver == SimulatedDriver.type_id

    @property
    def busy(self) -> str:
        """正在讀取通道時的說明；其他時候是空的。"""
        if self._reading is None:
            return ""
        return f"正在讀取「{self._read_from[1]}」的通道，可能需要數秒，期間控制板可能重新開機…"

    @property
    def key(self) -> tuple[str, str]:
        """驅動（或裝置設定）與位置。"""
        if self.saved is not None:
            return self.kind.currentData(), self.saved.config.address
        return self.kind.currentData(), "" if self.simulated else self.address.place

    @property
    def device(self) -> Device | None:
        """可以設定的裝置；實機還沒有讀取通道，或之後改選別的位置時是 None。"""
        if self.simulated:
            return self._simulated
        same = self._reading is None and self.key == self._read_from
        return self._device if same else None

    @property
    def driver(self) -> Driver | None:
        """選擇的驅動；模擬裝置、裝置設定、已停用或沒有任何驅動時是 None。"""
        kind = self.kind.currentData()
        if self.simulated or self.saved or kind is None or kind in self._disabled:
            return None
        return self._drivers.get(kind)

    def _kind_changed(self) -> None:
        self.address.clear()
        self.address.setEditText("")
        self._use_saved()
        self._list()
        self._update()

    def _use_saved(self) -> None:
        """檢查選擇的裝置設定；模擬裝置不通訊，因此直接產生。"""
        saved, self._unusable = self.saved, None
        if saved is None:
            return
        self.address.setEditText(saved.config.address)
        try:
            check_config(saved.config, driver_of(saved.config, self._drivers))
        except LabControlError as error:
            self._unusable = error
            return
        if self.practising:
            self._device, self._read_from = self._create(saved.config), self.key

    def _create(self, config: DeviceConfig) -> Device:
        """不套用校正，由對話框處理，因此可以修改。"""
        return create_device(replace(config, calibrations={}), driver_of(config, self._drivers))

    def spare(self) -> Device:
        """用來讀取校正點的裝置。模擬的裝置會被改變讀值，因此另外產生一個。"""
        if self.practising:
            return self._create(self.saved.config)
        return self.device

    def adopt(self, saved: SavedDevice) -> None:
        """改為選擇剛存檔的裝置設定，不必重新讀取通道。"""
        device, key = self.device, f"{_SAVED}{saved.path}"
        with QSignalBlocker(self.kind), QSignalBlocker(self.address):
            if self.kind.findData(key) < 0:
                self.kind.addItem(visible(self._library.title(saved)), key)
            self.kind.setCurrentIndex(self.kind.findData(key))
            self.address.clear()
            self.address.setEditText(saved.config.address)
        self._device, self._read_from = device, self.key
        self._update()

    def _list(self) -> None:
        driver = self.driver
        if driver is not None:
            self._listing = driver.type_id, Lookup(driver.targets)
            self._timer.start()
            self._update()

    def _read(self) -> None:
        driver, saved, (_, address) = self.driver, self.saved, self.key
        self._read_from = self.key

        def read() -> Device:
            return driver.identify(address) if saved is None else self._create(saved.config)

        # 關閉對話框時還在進行的讀取也要等，否則連接埠仍被佔用。
        Sources._latest = self._reading = Lookup(read, self._latest)
        self._timer.start()
        self._update()

    def _poll(self) -> None:
        if self._listing is not None and self._listing[1].done:
            (type_id, lookup), self._listing = self._listing, None
            if type_id == self.kind.currentData():
                self._show_targets(lookup)
        if self._reading is not None and self._reading.done:
            lookup, self._reading = self._reading, None
            self._device = lookup.result
            self._failure = lookup.error
            self._update()
        if self._listing is None and self._reading is None:
            self._timer.stop()

    def _show_targets(self, lookup: Lookup[tuple[Target, ...]]) -> None:
        self._list_failure = lookup.error
        self.address.show_targets(lookup.result or ())
        self._update()

    def _update(self) -> None:
        reading, driver, saved = self._reading is not None, self.driver, self.saved
        self._place.setVisible(driver is not None or saved is not None and not self.practising)
        self._place_label.setText("連接埠" if saved is None else "位址")
        self.kind.setEnabled(not reading)
        self.address.setEnabled(not reading and saved is None)
        self.list_button.setVisible(saved is None)
        self.list_button.setEnabled(not reading and self._listing is None)
        self.read_button.setEnabled(
            not reading and bool(self.key[1]) and self._unusable is None
        )
        self.read_button.setText("讀取中…" if reading else "讀取通道")
        chosen = self._simulated is None and driver is not None and bool(self.key[1])
        self.issue = None if chosen or self.device is not None else self._reason()
        self.changed.emit()

    def _reason(self) -> Issue:
        disabled = self._disabled.get(self.kind.currentData())
        if disabled is not None:
            return Issue(disabled.error.reason, disabled.error.fix)
        if self._unusable is not None:
            found = _issue_of(self._unusable)
            return Issue(f"裝置設定有問題：{found.reason}", found.fix)
        if self._failure is not None and self.key == self._read_from:
            return _issue_of(self._failure)
        if self.saved is not None:
            return Issue("還沒有讀取裝置的通道", "確認位址正確後，按「讀取通道」")
        if self._list_failure is not None and not self.key[1]:
            return _issue_of(self._list_failure)
        if self._listing is None and not self.address.count() and not self.key[1]:
            return Issue("沒有找到連接埠", "接上控制板後按「重新列出」；已知名稱時可以直接輸入")
        if self._simulated is None:
            if self.driver is None:
                return Issue("沒有可以使用的驅動", "安裝提供驅動的套件後重新啟動")
            return Issue("還沒有選擇控制板的連接埠", "選擇或輸入連接埠")
        return Issue("還沒有讀取控制板的通道", "選擇控制板的連接埠，再按「讀取通道」")


def _issue_of(error: Exception) -> Issue:
    if isinstance(error, LabControlError):
        reason, _, fix = str(error).partition("\n修正方式：")
        return Issue(reason, fix)
    return Issue(f"發生未預期的錯誤：{type(error).__name__}：{error}", "把這段訊息回報給開發者")


class DeviceDialog(QDialog):
    """選擇裝置、通道與限制；按「連線」後由 ``connection`` 取得還沒連線的 ``Connection``。

    全部的問題都列出，沒有問題時才能連線。改用其他裝置時，填寫的限制保留，但通道須重新選擇，
    因為相同名稱的通道可能接到不同的電路。
    """

    def __init__(
        self,
        found: tuple[Need, ...],
        setup: Setup | None = None,
        parent: QWidget | None = None,
        *,
        drivers: DriverRegistry | None = None,
        library: DeviceLibrary | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("連接裝置")
        self.resize(860, 560)
        setup = setup or Setup()
        self._found = found
        self._simulated = SimulatedDevice(channels=simulated_channels(found))
        self._library = DeviceLibrary() if library is None else library
        self.sources = Sources(
            load_drivers() if drivers is None else drivers, self._simulated, setup, self._library
        )
        self.connection: Connection | None = None
        self._device: Device | None = None  # 表格目前使用的裝置
        self._current: _Identity | None = None  # 表格目前的裝置；選擇改變後才更新
        self._fields = dict(setup.fields)
        self._chosen: dict[_Identity, Mapping[str, str]] = {}  # 各個裝置選過的通道
        self._calibrations: dict[_Identity, dict[str, Calibration]] = {}  # 各個裝置的校正
        if self.sources.device is not None and self.sources.restored:
            identity = self._identity(self.sources.device)
            self._chosen[identity] = setup.channels
            self._calibrations[identity] = dict(setup.calibrations)
        self.rows: dict[str, _Row] = {}
        self._suggested = exact_number(suggested_timeout(found))
        self.timeout = QLineEdit(self._suggested if setup.timeout is None else setup.timeout)
        self.timeout.setMaximumWidth(120)
        self.timeout.setAccessibleName(_TIMEOUT)
        self.timeout.setToolTip("啟用輸出後，超過這個時間沒有新的命令，就送出安全值並關閉輸出")
        self.watchdog = plain_label()
        self.watchdog.setToolTip("電腦當機或斷線時，由裝置端自行送出安全值；沒有時只能讀取")
        self.about = plain_label()
        self.message = Hint()
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop)

        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(self._save)
        self.connect_button = buttons.addButton("連線", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        times = QFormLayout()
        times.addRow(f"{_TIMEOUT}（秒）", self.timeout)
        times.addRow("看門狗", self.watchdog)
        self._area = self._scrolled(QWidget())
        layout = QVBoxLayout(self)
        layout.addWidget(self.sources)
        layout.addWidget(self.about)
        layout.addWidget(self._area, 3)
        layout.addLayout(times)
        layout.addWidget(self._scrolled(self.message), 2)
        layout.addWidget(buttons)

        self.timeout.textEdited.connect(self._explain)
        self.sources.changed.connect(self._source_changed)
        self._build()
        self._explain()

    def _scrolled(self, content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(content)
        return area

    def _source_changed(self) -> None:
        if self.sources.device is not self._device or self._simulating != self.sources.simulated:
            self._keep()
            self._build()
        self._explain()

    def _keep(self) -> None:
        """記住表格的內容，改用其他裝置後再填回。"""
        self._fields = self._all_fields()
        if self._device is not None:
            self._chosen[self._current] = self._channels()

    def _build(self) -> None:
        """依目前的裝置建立表格。"""
        device = self._device = self.sources.device
        self._current = None if device is None else self._identity(device)
        self._simulating = self.sources.simulated
        channels = () if device is None else device.channels
        self.rows = {need.name: _Row(need, channels, self._simulating) for need in self._found}
        chosen = {} if device is None else self._chosen.get(self._current, {})
        proposed = propose(self._found, self._calibrated())
        for name, row in self.rows.items():
            channel = chosen.get(name, proposed[name].channel if name in proposed else None)
            row.channel.setCurrentIndex(max(row.channel.findData(channel), 0))
            for field_name in row.fields:
                if (name, field_name) in self._fields:
                    row.fill(field_name, self._fields[name, field_name])
            for box in (row.channel, *row.fields.values()):
                signal = box.activated if isinstance(box, QComboBox) else box.textEdited
                signal.connect(self._explain)
            row.calibrate.clicked.connect(lambda _=False, row=row: self._calibrate(row))
        table = self._table()
        table.setEnabled(device is not None)
        self._area.setWidget(table)
        about = _ABOUT_SAVED if self.sources.practising else _ABOUT_REAL
        self.about.setText(_ABOUT if self._simulating else about)

    def _table(self) -> QWidget:
        table = QWidget()
        grid = QGridLayout(table)
        for column, title in enumerate(_HEADERS):
            grid.addWidget(QLabel(title), 0, column)
        for number, row in enumerate(self.rows.values(), 1):
            grid.addWidget(row.label, number, 0)
            grid.addWidget(row.channel, number, 1)
            if row.adjustable:
                grid.addWidget(row.calibrate, number, 2)
            if not row.need.writes:
                line = QHBoxLayout()
                if "reading" in row.fields:
                    line.addWidget(QLabel("模擬裝置固定傳回"))
                    line.addWidget(row.fields["reading"])
                    line.addWidget(row.raw_unit)
                else:
                    line.addWidget(QLabel("由裝置讀取"))
                line.addStretch(1)
                grid.addLayout(line, number, 3, 1, len(_HEADERS) - 3)
            for column, name in enumerate(("safe", "minimum", "maximum", "rate"), 3):
                if name in row.fields:
                    grid.addWidget(row.fields[name], number, column)
        grid.setRowStretch(len(self.rows) + 1, 1)
        grid.setColumnStretch(len(_HEADERS) - 1, 1)
        return table

    def _channels(self) -> dict[str, str]:
        return {name: row.chosen.name for name, row in self.rows.items() if row.chosen is not None}

    def _all_fields(self) -> dict[tuple[str, str], str]:
        shown = {(name, f): row.text(f) for name, row in self.rows.items() for f in row.fields}
        return self._fields | shown

    @property
    def setup(self) -> Setup:
        timeout = self.timeout.text()
        driver, address = self.sources.key
        return Setup(
            self._channels(),
            self._all_fields(),
            None if timeout == self._suggested else timeout,
            driver,
            address,
            None if self._simulating or self.sources.practising else self._device,
            dict(self._applied),
            None if self.sources.saved is None else self.sources.saved.digest,
        )

    def _identity(self, device: Device) -> _Identity:
        """分辨裝置。不同的裝置設定分開，因為相同的控制板可能接不同的感測器。"""
        saved = self.sources.saved
        return "" if saved is None else str(saved.path), device.name, device.channels

    @property
    def _applied(self) -> dict[str, Calibration]:
        """目前裝置的校正，鍵是裝置的通道；沒有選用的通道也保留。"""
        if self._device is None:
            return {}
        return self._calibrations.setdefault(self._current, dict(self._stored))

    @property
    def _stored(self) -> Mapping[str, Calibration]:
        """裝置設定檔中的校正。"""
        saved = self.sources.saved
        return {} if saved is None else saved.config.calibrations

    def _show_save(self) -> None:
        saved = self.sources.saved
        self.save_button.setVisible(not self._simulating)
        self.save_button.setText("存成裝置設定…" if saved is None else "把校正存回裝置設定")
        self.save_button.setToolTip(
            "保存驅動、位址與校正，下次直接選用；不含安全值與限制"
            if saved is None
            else "取代裝置設定中的校正；沒有改變時不必儲存"
        )
        changed = saved is None or self._device is not None and self._applied != self._stored
        self.save_button.setEnabled(self._device is not None and changed)

    def _save(self) -> None:
        saved, applied = self.sources.saved, dict(self._applied)
        if saved is not None:
            found = self._attempt(
                lambda: self._library.update(saved, replace(saved.config, calibrations=applied))
            )
        else:
            found = self._store(applied)
        if found is None:
            return
        chosen = self._channels()
        self.sources.adopt(found)
        self._current = self._identity(self._device)
        self._calibrations[self._current], self._chosen[self._current] = applied, chosen
        self._explain()

    def _store(self, calibrations: Mapping[str, Calibration]) -> SavedDevice | None:
        """詢問名稱後存成新的裝置設定；名稱不能使用時再問一次，取消時是 None。"""
        type_id, address = self.sources.key
        name = self._device.name
        while True:
            dialog = QInputDialog(self)
            dialog.setWindowTitle("存成裝置設定")
            dialog.setLabelText("名稱")
            dialog.setTextValue(name)
            accepted, name = dialog.exec() == QDialog.DialogCode.Accepted, dialog.textValue()
            dialog.deleteLater()
            if not accepted:
                return None
            config = DeviceConfig(
                name.strip(), type_id, address, self._device.timeout, calibrations=calibrations
            )
            found = self._attempt(lambda config=config: self._library.add(config))
            if found is not None:
                return found

    def _attempt(self, action: Callable[[], SavedDevice]) -> SavedDevice | None:
        try:
            return action()
        except LabControlError as error:
            box = QMessageBox(
                QMessageBox.Icon.Warning, "無法儲存裝置設定", visible(str(error)), parent=self
            )
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.exec()
            box.deleteLater()
            return None

    def _calibrate(self, row: _Row) -> None:
        """設定所選通道的校正。這時還沒有連線，因此沒有任何輸出。"""
        channel, wanted = row.chosen, row.need.points[0].wanted
        dialog = CalibrationDialog(
            self.sources.spare(), channel, wanted.unit, self._applied.get(channel.name), self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if dialog.calibration is None:
                self._applied.pop(channel.name, None)
            else:
                self._applied[channel.name] = dialog.calibration
        dialog.deleteLater()
        self._explain()

    def _calibrated(self) -> tuple[ChannelSpec, ...]:
        """目前裝置校正後的通道，用來預先選擇；校正不適用時，選擇後才說明。"""
        if self._device is None:
            return ()
        try:
            return CalibratedDevice(self._device, self._applied).channels
        except LabControlError:
            return self._device.channels

    def _prepared(self, problems: list[Issue]) -> Device:
        """套用所選通道的校正；沒有校正時是原本的裝置。"""
        device, used = self._device, {}
        for row in self.rows.values():
            row.scaled = None
            name = None if row.chosen is None else row.chosen.name
            calibration = self._applied.get(name) if row.adjustable else None
            row.show_calibration(calibration)
            if calibration is None:
                continue
            try:
                found = CalibratedDevice(device, {name: calibration})
            except LabControlError as error:
                fix = "按「已校正…」修改或移除校正"
                problems.append(
                    Issue(f"不能套用校正：裝置的通道「{name}」{error.reason}", fix, row.need)
                )
                continue
            used[name] = calibration
            row.scaled = next(c for c in found.channels if c.name == name)
        return CalibratedDevice(device, used) if used else device

    def _examine(self) -> tuple[Device | None, dict[str, Choice], float, list[Issue]]:
        """套用校正的裝置、選擇、命令時限與全部的問題。"""
        if self._device is None:
            return None, {}, 0.0, [self.sources.issue]
        problems: list[Issue] = []
        device = self._prepared(problems)
        choices = {}
        for name, row in self.rows.items():
            limit = row.limit(problems) if row.need.writes else None
            if "reading" in row.fields:
                try:
                    if row.chosen is not None:
                        value = row.reading()
                        self._simulated.set_input(row.chosen.name, value)
                        reason = (
                            convertible(row.chosen, self._applied[row.chosen.name], value)
                            if row.scaled is not None
                            else ""
                        )
                        if reason:
                            fix = "改成校正範圍以內的原始值，或修改校正"
                            problems.append(Issue(f"模擬的讀值 {reason}", fix, row.need))
                except LabControlError as error:
                    problems.append(
                        Issue(f"模擬的讀值不合規定：{error.reason}", error.fix, row.need)
                    )
            if row.chosen is not None:
                choices[name] = Choice(row.chosen.name, limit)
        try:
            timeout = parse_number(self.timeout.text(), _TIMEOUT)
        except LabControlError as error:
            problems.append(Issue(error.reason, error.fix))
            timeout = suggested_timeout(self._found)
        advice = {name: row.advice() for name, row in self.rows.items()}
        checked = [
            replace(issue, fix=issue.fix + advice[issue.need.name])
            if issue.need is not None
            else issue
            for issue in check(self._found, device, choices, timeout)
        ]
        problems = [*checked, *problems]
        order = {name: number for number, name in enumerate(self.rows)}
        problems.sort(key=lambda issue: -1 if issue.need is None else order[issue.need.name])
        return device, choices, timeout, problems

    def _explain(self) -> None:
        problems = self._examine()[3]
        for row in self.rows.values():
            row.show_range()
        self._show_watchdog()
        self._show_save()
        self.connect_button.setEnabled(not problems)
        if self.sources.busy:
            self.message.show_text(self.sources.busy)
            return
        ready = "設定沒有問題，可以連線。"
        if self._device is not None and not self._simulating:
            ready = f"已讀取「{self._device.name}」的通道。{ready}"
            if self.sources.saved is not None and self._applied != self._stored:
                ready += "校正和裝置設定中的不同，還沒有存回。"
        if self._library.problems:
            count = len(self._library.problems)
            ready += f"\n\n另有 {count} 個裝置設定檔無法使用，見「裝置管理」。"
        self.message.show_text("\n\n".join(map(str, problems)) or ready, problem=bool(problems))

    def _show_watchdog(self) -> None:
        if self._device is None:
            self.watchdog.setText("讀取通道後顯示")
            return
        try:
            timeout = parse_number(self.timeout.text(), _TIMEOUT)
        except LabControlError:
            timeout = None
        if timeout is not None and not 0 < timeout <= self._device.max_command_timeout:
            timeout = None  # 不能使用的時限另外說明
        self.watchdog.setText(visible(self._device.describe_watchdog(timeout)))

    def accept(self) -> None:
        device, choices, timeout, problems = self._examine()
        if problems:  # 按 Enter 也不可略過
            self._explain()
            return
        self.connection = Connection(device, self._found, choices, command_timeout=timeout)
        super().accept()


type _Identity = tuple[str, str, tuple[ChannelSpec, ...]]
