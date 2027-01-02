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
    QMenu,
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
    "讀取通道與連線時，資料會送到所選的位置；使用序列埠時，控制板可能重新開機。只選擇確定是控制板的"
    "位置。開機時腳位是高阻抗，會動作的電路須以外接電阻決定電位。\n"
    "經由網路時內容沒有加密，只能用於受信任的網路。\n"
    "連線後控制板收到安全值，輸出保持關閉，按「啟用輸出」並確認後才會送出命令。"
    "軟體的緊急停止不能取代實體急停。"
)
_ABOUT_SAVED = (
    "裝置在這台電腦中模擬，不會輸出到任何硬體；裝置設定的通道與讀值來自「裝置管理」中的設定。\n"
    "連線後輸出保持關閉，按「啟用輸出」才會送出命令。軟體的緊急停止不能取代實體急停。"
)
_ABOUT_SEVERAL = (
    "每個通道選擇由哪個裝置提供。任何一個裝置失敗時，全部裝置都送出安全值並關閉輸出；"
    "各裝置依序讀寫，取樣的時刻不同。"
)
_SIMULATED = ""
_SAVED = "裝置設定："  # 後面是設定檔的路徑
_DISABLED = "停用："
_POLL_MS = 50
_HEADERS = ("模型的通道", "裝置", "裝置的通道", "校正", "安全值", "下限", "上限", "每秒最多改變")
_TIMEOUT = "命令時限"


@dataclass(frozen=True)
class Selection:
    """選擇的一個裝置，以及由它提供的通道（模型的通道 → 裝置的通道）。"""

    channels: Mapping[str, str] = field(default_factory=dict)
    driver: str = _SIMULATED  # 驅動的代號
    address: str = ""
    device: Device | None = None  # 讀取過通道的實機；重新連線時由驅動確認仍是同一塊
    calibrations: Mapping[str, Calibration] = field(default_factory=dict)  # 鍵是裝置的通道
    digest: str | None = None  # 裝置設定檔的內容；之後改過時，改用檔案中的校正


@dataclass(frozen=True)
class Setup:
    """使用者填寫的內容（欄位的文字），下次開啟時填回。``fields`` 的鍵是模型的通道名稱與欄位。

    ``owners`` 是提供模型各通道的裝置在 ``devices`` 中的位置；沒有列出的使用第一個。
    """

    devices: tuple[Selection, ...] = (Selection(),)
    owners: Mapping[str, int] = field(default_factory=dict)
    fields: Mapping[tuple[str, str], str] = field(default_factory=dict)
    timeout: str | None = None  # 使用者沒有改過時是 None，改用建議值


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
        self.device = QComboBox()  # 只有一個裝置時不顯示
        self.device.setAccessibleName(f"{need.name} 使用的裝置")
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

    列出位置與讀取通道都在背景進行。不會自動讀取：選錯位置時，資料會送到別的設備。

    ``simulated`` 是 None 時只選擇實機的位置，不讀取通道，由使用者的下一個動作連接。
    ``library`` 中的裝置設定也可以選擇；位址以設定為準，不能在這裡修改。

    驅動需要的密碼在這裡輸入，只交給驅動，不放入 ``Selection``，也不存檔。
    """

    changed = Signal()  # ``device`` 或說明有改變
    _latest: ClassVar[Lookup | None] = None  # 最近一次讀取，可能屬於已關閉的對話框

    def __init__(
        self,
        drivers: DriverRegistry,
        simulated: Device | None,
        setup: Selection,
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
            if driver.needs_config:  # 只有位址還不夠，由「裝置管理」建立設定後才列在上面
                continue
            label = driver.device.verification_label()
            self.kind.addItem(visible(f"{driver.name}（{label}）"), driver.type_id)
        self._disabled = {}
        for problem in drivers.problems:
            key = f"{_DISABLED}{problem.plugin}"
            self._disabled[key] = problem
            self.kind.addItem(visible(f"{problem.plugin}（驅動已停用）"), key)
        self.address = AddressBox(Driver.place)
        self.list_button = QPushButton("重新列出")
        self.read_button = QPushButton("讀取通道")
        self.read_button.setToolTip("連接控制板並讀取它有哪些通道，不會輸出")
        for button in (self.list_button, self.read_button):
            button.setAutoDefault(False)
        self._place = QWidget()
        place = QHBoxLayout(self._place)
        place.setContentsMargins(0, 0, 0, 0)
        self._place_label = QLabel()
        place.addWidget(self._place_label)
        place.addWidget(self.address, 1)
        place.addWidget(self.list_button)
        place.addWidget(self.read_button)
        self.read_button.setVisible(simulated is not None)
        self.secrets: dict[str, QLineEdit] = {}  # 驅動需要的密碼
        self._secret_area: QWidget | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        layout = QHBoxLayout()
        outer.addLayout(layout)
        self.title = QLabel("裝置")
        layout.addWidget(self.title)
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
        self._show_secrets()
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
        return f"正在讀取「{self._read_from[1]}」的通道，可能需要數秒，控制板可能重新開機…"

    @property
    def key(self) -> tuple[str, str]:
        """驅動（或裝置設定）與位置。"""
        if self.saved is not None:
            return self.kind.currentData(), self.saved.config.address
        return self.kind.currentData(), "" if self.simulated else self.address.place

    @property
    def place(self) -> tuple[str, ...]:
        """實際使用的裝置，用來發現同一個選了兩次；裝置設定和直接選擇連接埠視為相同。

        通道由使用者列出時，同一個位址可以有多個設定，例如不同的主題，因此只比較設定。
        """
        if self.saved is None or self._shared:
            return self.key
        config = self.saved.config
        try:
            names = driver_of(config, self._drivers).place_settings
        except LabControlError:  # 沒有安裝驅動
            names = ()
        return config.driver, config.address, *(str(config.settings.get(n, "")) for n in names)

    @property
    def _shared(self) -> bool:
        """選擇的裝置設定是否可以和其他設定使用相同的位址。"""
        try:
            return driver_of(self.saved.config, self._drivers).channel_settings is not None
        except LabControlError:  # 沒有安裝驅動
            return False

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
        self._show_secrets()
        self._list()
        self._update()

    def _show_secrets(self) -> None:
        """依選擇的驅動換成空白的欄位，因此密碼不會交給別的驅動。"""
        if self._secret_area is not None:
            self.layout().removeWidget(self._secret_area)
            self._secret_area.hide()
            self._secret_area.deleteLater()
        self._secret_area, self.secrets = None, {}
        driver = self.driver
        if self.saved is not None and self._unusable is None:
            driver = driver_of(self.saved.config, self._drivers)
        if driver is None or not driver.secrets:
            return
        self._secret_area = QWidget()
        rows = QFormLayout(self._secret_area)
        rows.setContentsMargins(0, 0, 0, 0)
        for secret in driver.secrets:
            box = self.secrets[secret.name] = QLineEdit()
            box.setEchoMode(QLineEdit.EchoMode.Password)
            box.setAccessibleName(visible(secret.label))
            box.setPlaceholderText(f"留白時使用環境變數 {secret.variable(driver.type_id)}")
            box.setToolTip("只用於這次連線，不會存檔")
            box.textEdited.connect(self._secret_edited)
            note = "" if secret.required else "（可不填）"
            rows.addRow(plain_label(f"{visible(secret.label)}{note}"), box)
        self.layout().addWidget(self._secret_area)
        self._secret_area.show()  # 視窗已經顯示時，不會立即出現

    def _secret_edited(self) -> None:
        """先前以別的密碼讀取的裝置不再使用。"""
        self._device = self._read_from = self._failure = None
        self._update()

    @property
    def given_secrets(self) -> dict[str, str]:
        """使用者輸入的密碼；留白的由環境變數取得。"""
        return {name: box.text() for name, box in self.secrets.items() if box.text()}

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

    def _create(self, config: DeviceConfig, secrets: Mapping[str, str] | None = None) -> Device:
        """不套用校正，由對話框處理，因此可以修改。"""
        driver = driver_of(config, self._drivers)
        return create_device(replace(config, calibrations={}), driver, secrets)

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
        device.name = saved.config.name
        self._device, self._read_from = device, self.key
        self._update()

    def _list(self) -> None:
        driver = self.driver
        if driver is not None and driver.searchable:
            self._listing = driver.type_id, Lookup(driver.targets)
            self._timer.start()
            self._update()

    def _read(self) -> None:
        driver, saved, (_, address) = self.driver, self.saved, self.key
        self._read_from = self.key
        secrets = self.given_secrets

        def read() -> Device:
            if saved is None:
                return driver.identify(address, secrets=secrets)
            return self._create(saved.config, secrets)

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
        shown = Driver if driver is None else driver  # 裝置設定的位址不能在這裡修改
        self._place_label.setText(shown.place)
        self.address.describe(shown.place, shown.example, listed=shown.searchable)
        self.kind.setEnabled(not reading)
        self.address.setEnabled(not reading and saved is None)
        if self._secret_area is not None:
            self._secret_area.setEnabled(not reading)
        self.list_button.setVisible(saved is None and shown.searchable)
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
        driver = self.driver
        if driver is None:
            return Issue("沒有可以使用的驅動", "安裝提供驅動的套件後重新啟動")
        place = driver.place
        if not driver.searchable and not self.key[1]:
            example = f"，例如 {driver.example}" if driver.example else ""
            return Issue(f"還沒有輸入控制板的{place}", f"輸入{place}{example}")
        if self._listing is None and not self.address.count() and not self.key[1]:
            return Issue(f"沒有找到{place}", "接上控制板後按「重新列出」；已知名稱時可以直接輸入")
        if self._simulated is None:
            return Issue(f"還沒有選擇控制板的{place}", f"選擇或輸入{place}")
        return Issue("還沒有讀取控制板的通道", f"確認控制板的{place}正確後，按「讀取通道」")


def _issue_of(error: Exception) -> Issue:
    if isinstance(error, LabControlError):
        reason, _, fix = str(error).partition("\n修正方式：")
        return Issue(reason, fix)
    return Issue(f"發生未預期的錯誤：{type(error).__name__}：{error}", "把這段訊息回報給開發者")


@dataclass(eq=False)
class Slot:
    """「連接裝置」中的一個裝置。"""

    sources: Sources
    simulated: SimulatedDevice  # 依模型產生通道的模擬裝置；沒有選擇它時不使用
    frame: QWidget
    remove: QPushButton
    device: Device | None = None  # 表格目前使用的裝置
    current: _Identity | None = None  # 選擇改變後，重建表格時才更新
    simulating: bool = False

    def refresh(self) -> None:
        self.device = self.sources.device
        self.current = None if self.device is None else self._identity(self.device)
        self.simulating = self.sources.simulated

    @property
    def outdated(self) -> bool:
        """選擇改變了，表格須重建。"""
        return (self.sources.device, self.sources.simulated) != (self.device, self.simulating)

    @property
    def stored(self) -> Mapping[str, Calibration]:
        """裝置設定檔中的校正。"""
        saved = self.sources.saved
        return {} if saved is None else saved.config.calibrations

    def _identity(self, device: Device) -> _Identity:
        """分辨裝置。不同的裝置設定分開，因為相同的控制板可能接不同的感測器。"""
        saved = self.sources.saved
        return "" if saved is None else str(saved.path), device.name, device.channels


class DeviceDialog(QDialog):
    """選擇裝置、通道與限制；按「連線」後由 ``connection`` 取得還沒連線的 ``Connection``。

    全部的問題都列出，沒有問題時才能連線。改用其他裝置時，填寫的限制保留，但通道須重新選擇，
    因為相同名稱的通道可能接到不同的電路。

    可以加入多個裝置，此時每個通道另外選擇由哪個裝置提供。只有一個裝置時不顯示這些欄位。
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
        self.resize(860, 620)
        setup = setup or Setup()
        self._found = found
        self._library = DeviceLibrary() if library is None else library
        self._drivers = load_drivers() if drivers is None else drivers
        self.connection: Connection | None = None
        self._fields = dict(setup.fields)
        # 各個裝置選過的通道與校正；改選其他裝置後再換回來時填回。
        self._chosen: dict[_Identity, dict[str, str | None]] = {}
        self._calibrations: dict[_Identity, dict[str, Calibration]] = {}
        self.slots: list[Slot] = []
        self._places = QVBoxLayout()
        for selection in setup.devices:
            self._add(selection)
        self._owners = {  # 模型的通道 → 提供它的裝置
            need.name: self.slots[setup.owners.get(need.name, 0)] for need in found
        }
        self.add_button = QPushButton("加入另一個裝置")
        self.add_button.setAutoDefault(False)
        self.add_button.clicked.connect(self._add_another)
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
        self.save_button.clicked.connect(self._save_only)
        self.save_menu = QMenu(self)  # 有多個裝置時，選擇要儲存哪一個
        self.connect_button = buttons.addButton("連線", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        times = QFormLayout()
        times.addRow(f"{_TIMEOUT}（秒）", self.timeout)
        times.addRow("看門狗", self.watchdog)
        self._area = self._scrolled(QWidget())
        layout = QVBoxLayout(self)
        layout.addLayout(self._places)
        layout.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.about)
        layout.addWidget(self._area, 3)
        layout.addLayout(times)
        layout.addWidget(self._scrolled(self.message), 2)
        layout.addWidget(buttons)

        self.timeout.textEdited.connect(self._explain)
        self._arrange()
        self._build()
        self._explain()

    def _scrolled(self, content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(content)
        return area

    # --- 裝置的增減 ---

    @property
    def sources(self) -> Sources:
        """第一個裝置的選擇。"""
        return self.slots[0].sources

    @property
    def _several(self) -> bool:
        return len(self.slots) > 1

    def _add(self, selection: Selection) -> Slot:
        taken = {slot.simulated.name for slot in self.slots}
        name, number = "模擬裝置", 2
        while name in taken:
            name, number = f"模擬裝置 {number}", number + 1
        simulated = SimulatedDevice(name=name, channels=simulated_channels(self._found))
        sources = Sources(self._drivers, simulated, selection, self._library)
        frame, remove = QWidget(), QPushButton("移除")
        remove.setAutoDefault(False)
        line = QHBoxLayout(frame)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(sources, 1)
        line.addWidget(remove)
        slot = Slot(sources, simulated, frame, remove)
        slot.refresh()
        if slot.device is not None and sources.restored:
            self._chosen.setdefault(slot.current, {}).update(selection.channels)
            self._calibrations[slot.current] = dict(selection.calibrations)
        self.slots.append(slot)
        self._places.addWidget(frame)
        remove.clicked.connect(lambda: self._remove(slot))
        sources.changed.connect(self._source_changed)
        return slot

    def _add_another(self) -> None:
        """通道仍由原本的裝置提供，由使用者逐一改選，不猜測。"""
        self._keep()
        self._add(Selection()).frame.show()
        self.resize(max(self.width(), 1040), self.height() + 40)
        self._arrange()
        self._build()
        self._explain()

    def _remove(self, slot: Slot) -> None:
        """它的通道改由第一個裝置提供。"""
        self._keep()
        self.slots.remove(slot)
        slot.sources.changed.disconnect(self._source_changed)
        self._places.removeWidget(slot.frame)
        slot.frame.hide()
        slot.frame.deleteLater()  # 正在處理它的按鈕，之後才能刪除
        for name, owner in self._owners.items():
            if owner is slot:
                self._owners[name] = self.slots[0]
        self._arrange()
        self._build()
        self._explain()

    def _arrange(self) -> None:
        for number, slot in enumerate(self.slots, 1):
            slot.sources.title.setText(f"裝置 {number}" if self._several else "裝置")
            slot.remove.setVisible(self._several)
            slot.remove.setAccessibleName(f"移除裝置 {number}")
        enough = len(self._found) > len(self.slots)
        self.add_button.setEnabled(enough)
        self.add_button.setToolTip(
            "例如由控制板輸出，另一個裝置獨立量測"
            if enough
            else "每個裝置至少要提供一個通道，模型沒有更多的通道"
        )

    def _move(self, row: _Row, number: int) -> None:
        """通道改由另一個裝置提供。"""
        name = row.need.name
        if self._owners[name] is self.slots[number]:
            return
        self._keep()
        self._owners[name] = self.slots[number]
        self._build()
        self._explain()
        self.rows[name].device.setFocus()

    # --- 表格 ---

    def _source_changed(self) -> None:
        if any(slot.outdated for slot in self.slots):
            self._keep()
            self._build()
        self._explain()

    def _keep(self) -> None:
        """記住表格的內容，改用其他裝置後再填回。"""
        self._fields = self._all_fields()
        for name, row in self.rows.items():
            slot = self._owners[name]
            if slot.device is None:
                continue
            # 沒有選擇也要記住，否則重建表格時又會預先選好相同名稱的通道。
            chosen = self._chosen.setdefault(slot.current, {})
            chosen[name] = None if row.chosen is None else row.chosen.name

    def _owned(self, slot: Slot) -> tuple[Need, ...]:
        """由這個裝置提供的通道。"""
        return tuple(need for need in self._found if self._owners[need.name] is slot)

    def _build(self) -> None:
        """依目前的裝置建立表格。"""
        for slot in self.slots:
            slot.refresh()
        rows = {}
        for slot in self.slots:
            channels = () if slot.device is None else slot.device.channels
            chosen = {} if slot.device is None else self._chosen.get(slot.current, {})
            owned = self._owned(slot)
            proposed = propose(owned, self._calibrated(slot))
            for need in owned:
                name = need.name
                row = rows[name] = _Row(need, channels, slot.simulating)
                channel = chosen.get(name, proposed[name].channel if name in proposed else None)
                row.channel.setCurrentIndex(max(row.channel.findData(channel), 0))
                for field_name in row.fields:
                    if (name, field_name) in self._fields:
                        row.fill(field_name, self._fields[name, field_name])
                for number, other in enumerate(self.slots, 1):
                    title = "還沒有讀取" if other.device is None else other.device.name
                    row.device.addItem(visible(f"{number}. {title}"))
                row.device.setCurrentIndex(self.slots.index(slot))
                row.device.activated.connect(lambda n, row=row: self._move(row, n))
                for box in (row.channel, *row.fields.values()):
                    box.setEnabled(slot.device is not None)
                    signal = box.activated if isinstance(box, QComboBox) else box.textEdited
                    signal.connect(self._explain)
                row.calibrate.clicked.connect(lambda _=False, row=row: self._calibrate(row))
        self.rows = {need.name: rows[need.name] for need in self._found}
        table = self._table()
        table.setEnabled(any(slot.device is not None for slot in self.slots))
        # 可能正在處理舊表格中的選單，因此不可由 setWidget 立即刪除。
        old = self._area.takeWidget()
        old.hide()
        old.deleteLater()
        self._area.setWidget(table)
        if all(slot.simulating for slot in self.slots):
            about = _ABOUT
        elif all(slot.simulating or slot.sources.practising for slot in self.slots):
            about = _ABOUT_SAVED
        else:
            about = _ABOUT_REAL
        self.about.setText(f"{about}\n{_ABOUT_SEVERAL}" if self._several else about)

    def _table(self) -> QWidget:
        table = QWidget()
        grid = QGridLayout(table)
        for column, title in enumerate(_HEADERS):
            if column != 1 or self._several:
                grid.addWidget(QLabel(title), 0, column)
        for number, row in enumerate(self.rows.values(), 1):
            grid.addWidget(row.label, number, 0)
            if self._several:
                grid.addWidget(row.device, number, 1)
            grid.addWidget(row.channel, number, 2)
            if row.adjustable:
                grid.addWidget(row.calibrate, number, 3)
            if not row.need.writes:
                line = QHBoxLayout()
                if "reading" in row.fields:
                    line.addWidget(QLabel("模擬裝置固定傳回"))
                    line.addWidget(row.fields["reading"])
                    line.addWidget(row.raw_unit)
                else:
                    line.addWidget(QLabel("由裝置讀取"))
                line.addStretch(1)
                grid.addLayout(line, number, 4, 1, len(_HEADERS) - 4)
            for column, name in enumerate(("safe", "minimum", "maximum", "rate"), 4):
                if name in row.fields:
                    grid.addWidget(row.fields[name], number, column)
        grid.setRowStretch(len(self.rows) + 1, 1)
        grid.setColumnStretch(len(_HEADERS) - 1, 1)
        return table

    def _channels(self, slot: Slot) -> dict[str, str]:
        """由這個裝置提供的通道中，已經選好的。"""
        rows = {need.name: self.rows[need.name] for need in self._owned(slot)}
        return {name: row.chosen.name for name, row in rows.items() if row.chosen is not None}

    def _all_fields(self) -> dict[tuple[str, str], str]:
        shown = {(name, f): row.text(f) for name, row in self.rows.items() for f in row.fields}
        return self._fields | shown

    @property
    def setup(self) -> Setup:
        timeout = self.timeout.text()
        return Setup(
            tuple(map(self._selection, self.slots)),
            {name: self.slots.index(slot) for name, slot in self._owners.items()},
            self._all_fields(),
            None if timeout == self._suggested else timeout,
        )

    def _selection(self, slot: Slot) -> Selection:
        sources = slot.sources
        return Selection(
            self._channels(slot),
            *sources.key,
            None if slot.simulating or sources.practising else slot.device,
            dict(self.applied(slot)),
            None if sources.saved is None else sources.saved.digest,
        )

    def applied(self, slot: Slot) -> dict[str, Calibration]:
        """裝置的校正，鍵是裝置的通道；沒有選用的通道也保留。"""
        if slot.device is None:
            return {}
        return self._calibrations.setdefault(slot.current, dict(slot.stored))

    # --- 存成裝置設定 ---

    def _may_save(self, slot: Slot) -> bool:
        changed = slot.sources.saved is None or self.applied(slot) != slot.stored
        return slot.device is not None and not slot.simulating and changed

    def _show_save(self) -> None:
        """只有一個裝置時直接儲存；有多個時由選單選擇。"""
        self.save_menu.clear()
        if self._several:
            self.save_button.setVisible(any(not slot.simulating for slot in self.slots))
            self.save_button.setText("儲存裝置設定")
            self.save_button.setToolTip("保存驅動、位址與校正；不含通道的選擇、安全值與限制")
            for slot in filter(self._may_save, self.slots):
                what = "存成裝置設定…" if slot.sources.saved is None else "把校正存回裝置設定"
                name = visible(slot.device.name).replace("&", "&&")
                action = self.save_menu.addAction(f"{name}：{what}")
                action.triggered.connect(lambda _=False, slot=slot: self._save(slot))
            self.save_button.setMenu(self.save_menu)
            self.save_button.setEnabled(not self.save_menu.isEmpty())
            return
        slot = self.slots[0]
        saved = slot.sources.saved
        self.save_button.setMenu(None)
        self.save_button.setVisible(not slot.simulating)
        self.save_button.setText("存成裝置設定…" if saved is None else "把校正存回裝置設定")
        self.save_button.setToolTip(
            "保存驅動、位址與校正，下次直接選用；不含安全值與限制"
            if saved is None
            else "取代裝置設定中的校正；沒有改變時不必儲存"
        )
        self.save_button.setEnabled(self._may_save(slot))

    def _save_only(self) -> None:
        if not self._several:
            self._save(self.slots[0])

    def _save(self, slot: Slot) -> None:
        saved, applied = slot.sources.saved, dict(self.applied(slot))
        if saved is not None:
            found = self._attempt(
                lambda: self._library.update(saved, replace(saved.config, calibrations=applied))
            )
        else:
            found = self._store(slot, applied)
        if found is None:
            return
        self._keep()
        chosen = dict(self._chosen.get(slot.current, {}))
        slot.sources.adopt(found)
        slot.refresh()
        self._calibrations[slot.current], self._chosen[slot.current] = applied, chosen
        self._build()  # 裝置的名稱改為設定的名稱
        self._explain()

    def _store(self, slot: Slot, calibrations: Mapping[str, Calibration]) -> SavedDevice | None:
        """詢問名稱後存成新的裝置設定；名稱不能使用時再問一次，取消時是 None。"""
        type_id, address = slot.sources.key
        name = slot.device.name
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
                name.strip(), type_id, address, slot.device.timeout, calibrations=calibrations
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

    # --- 校正與檢查 ---

    def _calibrate(self, row: _Row) -> None:
        """設定所選通道的校正。這時還沒有連線，因此沒有任何輸出。"""
        channel, wanted = row.chosen, row.need.points[0].wanted
        slot = self._owners[row.need.name]
        applied = self.applied(slot)
        dialog = CalibrationDialog(
            slot.sources.spare(), channel, wanted.unit, applied.get(channel.name), self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if dialog.calibration is None:
                applied.pop(channel.name, None)
            else:
                applied[channel.name] = dialog.calibration
        dialog.deleteLater()
        self._explain()

    def _calibrated(self, slot: Slot) -> tuple[ChannelSpec, ...]:
        """裝置校正後的通道，用來預先選擇；校正不適用時，選擇後才說明。"""
        if slot.device is None:
            return ()
        try:
            return CalibratedDevice(slot.device, self.applied(slot)).channels
        except LabControlError:
            return slot.device.channels

    def _prepared(self, slot: Slot, problems: list[Issue]) -> Device:
        """套用所選通道的校正；沒有校正時是原本的裝置。"""
        device, applied, used = slot.device, self.applied(slot), {}
        for need in self._owned(slot):
            row = self.rows[need.name]
            row.scaled = None
            name = None if row.chosen is None else row.chosen.name
            calibration = applied.get(name) if row.adjustable else None
            row.show_calibration(calibration)
            if calibration is None:
                continue
            try:
                found = CalibratedDevice(device, {name: calibration})
            except LabControlError as error:
                fix = "按「已校正…」修改或移除校正"
                problems.append(
                    Issue(f"不能套用校正：裝置的通道「{name}」{error.reason}", fix, need)
                )
                continue
            used[name] = calibration
            row.scaled = next(c for c in found.channels if c.name == name)
        return CalibratedDevice(device, used) if used else device

    def _unusable(self) -> list[Issue]:
        """裝置本身的問題；有問題時還不能檢查通道。"""
        issues = []
        places: dict[tuple[str, str], int] = {}
        for number, slot in enumerate(self.slots, 1):
            issue = slot.sources.issue
            if slot.device is None and issue is not None:
                where = f"裝置 {number}：" if self._several else ""
                issues.append(replace(issue, reason=where + issue.reason))
            if slot.simulating or not slot.sources.key[1]:
                continue
            first = places.setdefault(slot.sources.place, number)
            if first != number:
                fix = "改選不同的裝置，或移除其中一個"
                issues.append(Issue(f"裝置 {first} 和裝置 {number} 是同一個", fix))
        if issues:
            return issues
        names = [slot.device.name for slot in self.slots]
        for name in dict.fromkeys(names):
            if names.count(name) > 1:
                fix = "控制板先存成名稱不同的裝置設定；已經存好的，在「裝置管理」改名"
                issues.append(Issue(f"有 {names.count(name)} 個裝置的名稱都是「{name}」", fix))
        return issues

    def _examine(self) -> tuple[list[Device], dict[str, Choice], float, list[Issue]]:
        """套用校正的裝置、選擇、命令時限與全部的問題。"""
        unusable = self._unusable()
        if unusable:
            return [], {}, 0.0, unusable
        problems: list[Issue] = []
        devices = [self._prepared(slot, problems) for slot in self.slots]
        choices = {}
        for name, row in self.rows.items():
            slot = self._owners[name]
            limit = row.limit(problems) if row.need.writes else None
            if "reading" in row.fields:
                try:
                    if row.chosen is not None:
                        value = row.reading()
                        slot.simulated.set_input(row.chosen.name, value)
                        reason = (
                            convertible(row.chosen, self.applied(slot)[row.chosen.name], value)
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
                device = slot.device.name if self._several else ""
                choices[name] = Choice(row.chosen.name, limit, device)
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
            for issue in check(self._found, devices, choices, timeout)
        ]
        problems = [*checked, *problems]
        order = {name: number for number, name in enumerate(self.rows)}
        problems.sort(key=lambda issue: -1 if issue.need is None else order[issue.need.name])
        return devices, choices, timeout, problems

    def _explain(self) -> None:
        problems = self._examine()[3]
        for row in self.rows.values():
            row.show_range()
        self._show_watchdog()
        self._show_save()
        busy = [slot.sources.busy for slot in self.slots if slot.sources.busy]
        self.connect_button.setEnabled(not problems and not busy)
        if busy:
            self.message.show_text("\n".join(busy))
            return
        ready = "設定沒有問題，可以連線。"
        read = [slot for slot in self.slots if slot.device is not None and not slot.simulating]
        if read:
            ready = f"已讀取{'、'.join(f'「{slot.device.name}」' for slot in read)}的通道。{ready}"
        for slot in read:
            if slot.sources.saved is not None and self.applied(slot) != slot.stored:
                name = f"「{slot.device.name}」的" if self._several else ""
                ready += f"{name}校正和裝置設定中的不同，還沒有存回。"
        if self._library.problems:
            count = len(self._library.problems)
            ready += f"\n\n另有 {count} 個裝置設定檔無法使用，見「裝置管理」。"
        self.message.show_text("\n\n".join(map(str, problems)) or ready, problem=bool(problems))

    def _show_watchdog(self) -> None:
        if not self._several:
            self.watchdog.setText(visible(self._describe_watchdog(self.slots[0])))
            return
        lines = []
        for number, slot in enumerate(self.slots, 1):
            name = f"裝置 {number}" if slot.device is None else slot.device.name
            text = self._describe_watchdog(slot)
            if slot.device is not None and not any(need.writes for need in self._owned(slot)):
                text = "不輸出，因此不需要"
            lines.append(visible(f"{name}：{text}"))
        self.watchdog.setText("\n".join(lines))

    def _describe_watchdog(self, slot: Slot) -> str:
        if slot.device is None:
            return "讀取通道後顯示"
        try:
            timeout = parse_number(self.timeout.text(), _TIMEOUT)
        except LabControlError:
            timeout = None
        if timeout is not None and not 0 < timeout <= slot.device.max_command_timeout:
            timeout = None  # 不能使用的時限另外說明
        return slot.device.describe_watchdog(timeout)

    def accept(self) -> None:
        devices, choices, timeout, problems = self._examine()
        if problems:  # 按 Enter 也不可略過
            self._explain()
            return
        self.connection = Connection(devices, self._found, choices, command_timeout=timeout)
        super().accept()


type _Identity = tuple[str, str, tuple[ChannelSpec, ...]]
