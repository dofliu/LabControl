"""視窗上方的裝置列：模擬與實機的標示、連線、啟用輸出與緊急停止。

緊急停止必須隨時可以使用：不放在會收起按鈕的工具列；對話框擋住主視窗時，另外在旁邊顯示按鈕。
"""

from __future__ import annotations

from collections.abc import Callable

import shiboken6
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.checking import Notice
from labcontrol.apps.hardware import Connection, ConnectionStatus, DeviceStatus
from labcontrol.core.errors import visible
from labcontrol.core.model import Severity
from labcontrol.gui.panel_item import Text
from labcontrol.io.device import DeviceState
from labcontrol.io.safety import OutputState, UnsafeStateError

STOP_KEY = "F12"
_REFRESH_MS = 50
_PATIENCE = 10  # 剛送出的安全值還沒確認時，過了這麼多次更新才警告，避免每次停止都閃過警告
_UNSURE_FIX = "先切斷設備的動力，再檢查接線與電源"
_PER_ROW = 3  # 有多個裝置時，每一列顯示的個數
_NAME_WIDTH = 180  # 裝置名稱的寬度上限（點），超過時省略，全名在提示中
# 底色都夠深，可以使用白字；意義另外以文字表示，不只靠顏色。
_GRAY, BLUE, _ORANGE, _RED = "#616161", "#1565c0", "#b53d00", "#b71c1c"


class Badge(QLabel):
    """有底色的狀態文字。"""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def show_text(self, text: str, color: str) -> None:
        if (text, color) != (self.text(), self.property("color")):
            self.setText(text)
            self.setProperty("color", color)
            self.setStyleSheet(
                f"background: {color}; color: white; font-weight: bold;"
                "border-radius: 4px; padding: 4px 8px;"
            )


def _plain(text: str) -> str:
    """提示會自動判斷是否為 HTML，因此先跳脫。"""
    return visible(text).replace("&", "&amp;").replace("<", "&lt;")


def _quoted(names: tuple[str, ...]) -> str:
    """有多個裝置時才列出名稱。"""
    return "、".join(f"「{name}」" for name in names)


class _Members(QWidget):
    """同時使用多個裝置時，分別顯示每個裝置的情形；只有一個時不顯示。"""

    def __init__(self) -> None:
        super().__init__()
        self.badges: list[Badge] = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setColumnStretch(_PER_ROW, 1)
        self.hide()

    def show_devices(self, devices: tuple[DeviceStatus, ...], alarmed: bool) -> None:
        """``alarmed`` 是等待確認安全值的時間已經太久。"""
        if len(devices) < 2:
            devices = ()
        while len(self.badges) < len(devices):
            badge, number = Badge(), len(self.badges)
            self._grid.addWidget(badge, number // _PER_ROW, number % _PER_ROW)
            self.badges.append(badge)
        for number, badge in enumerate(self.badges):
            badge.setVisible(number < len(devices))
            if number < len(devices):
                self._show_one(badge, devices[number], alarmed)
        self.setVisible(bool(devices))

    def _show_one(self, badge: Badge, device: DeviceStatus, alarmed: bool) -> None:
        text, color = device.link.label, _GRAY
        if device.link is DeviceState.LOST:
            text, color = device.link.label, _RED
            if device.uncertain:
                text += "，輸出不明"
        elif device.uncertain:
            text, color = ("輸出不明", _RED) if alarmed else ("正在確認安全值", _GRAY)
        elif device.link is DeviceState.OPEN:
            if not device.writes:
                text = "已連線，只讀取"
            elif device.output is OutputState.ENABLED:
                text, color = f"● {device.output.label}", _ORANGE
            else:
                color = _RED if device.output is OutputState.STOPPED else _GRAY
                text = device.output.label
        elide = Qt.TextElideMode.ElideMiddle
        name = badge.fontMetrics().elidedText(visible(device.device), elide, _NAME_WIDTH)
        where = "模擬" if device.simulated else "實機"
        badge.show_text(f"{name}（{where}）：{text}", color)
        about = device.verification if not device.simulated else "不會輸出到任何硬體"
        lines = [f"{device.device}：{about}"]
        if device.reason and device.writes:
            lines.append(device.reason)
        badge.setToolTip(_plain("\n".join(lines)))


def stop_button(press: Callable[[], None]) -> QPushButton:
    button = QPushButton(f"緊急停止（{STOP_KEY}）")
    button.setToolTip("立即送出安全值並關閉輸出；不能取代實體急停")
    button.setStyleSheet(
        f"QPushButton {{ background: {_RED}; color: white; font-weight: bold;"
        "border: 2px solid #7f0000; border-radius: 4px; padding: 6px 16px; }"
        "QPushButton:pressed { background: #7f0000; }"
    )
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 不搶走編輯中的欄位
    button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    button.pressed.connect(press)  # 按下就動作，不等放開
    return button


class _FloatingStop(QWidget):
    """對話框擋住主視窗時使用的按鈕。是對話框的子視窗，因此不會一起被擋住。"""

    def __init__(self, dialog: QWidget, press: Callable[[], None]) -> None:
        flags = Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
        super().__init__(dialog, flags | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.button = stop_button(press)
        layout.addWidget(self.button)
        self.adjustSize()
        self.shortcut = QShortcut(QKeySequence(STOP_KEY), dialog)
        self.shortcut.activated.connect(press)
        self.follow()
        self.show()

    def follow(self) -> None:
        """放在對話框的上方；放不下時留在螢幕內。"""
        frame = self.parentWidget().frameGeometry()
        screen = self.parentWidget().screen().availableGeometry()
        x = min(frame.right() - self.width() + 1, screen.right() - self.width() + 1)
        y = frame.top() - self.height() - 4
        if y < screen.top():
            y = min(frame.bottom() + 4, screen.bottom() - self.height() + 1)
        place = QPoint(max(x, screen.left()), y)
        if place != self.pos():
            self.move(place)


class DeviceBar(QWidget):
    """目前的連線與它的按鈕。不認識模型；設定由主視窗開啟對話框後以 ``use`` 交給這裡。

    同一時間只有一個連線。緊急停止保留到操作者解除，換成新的連線也一樣。
    """

    changed = Signal()  # 連線、輸出或錯誤有改變
    setup_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.connection: Connection | None = None
        self._status: ConnectionStatus | None = None
        self._pressed = False  # 按過緊急停止，還沒有解除
        self._unsure = False  # 先前的連線結束時，輸出不明
        self._doubtful: tuple[str, ...] = ()  # 有多個裝置時，輸出不明的裝置
        self._waited = 0  # 等待裝置確認安全值時，已更新的次數
        self._error: Exception | None = None  # 最近一次動作失敗的原因，下一個動作開始時清除
        self._active = self._ready = False
        self._blocked = ""  # 不能連接裝置的原因
        self._floating: _FloatingStop | None = None

        self.mode, self.output = Badge(), Badge()
        self.detail = Text()
        self.detail.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.link_button, self.output_button = QPushButton(), QPushButton()
        self.reset_button = QPushButton("解除緊急停止")
        self.reset_button.setToolTip("排除危險後才解除；輸出仍然關閉，須另外啟用")
        self.stop_button = stop_button(self.emergency_stop)
        self.link_button.clicked.connect(self._toggle_link)
        self.output_button.clicked.connect(self._toggle_output)
        self.reset_button.clicked.connect(self.reset)
        self.members = _Members()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        layout = QHBoxLayout()
        outer.addLayout(layout)
        outer.addWidget(self.members)
        for widget in (self.mode, self.link_button, self.output, self.output_button):
            layout.addWidget(widget)
        layout.addWidget(self.reset_button)
        layout.addWidget(self.detail, 1)
        layout.addWidget(self.stop_button)
        self.shortcut = QShortcut(QKeySequence(STOP_KEY), self)
        self.shortcut.activated.connect(self.emergency_stop)
        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self._show()

    # --- 狀態 ---

    @property
    def connected(self) -> bool:
        """可以用來執行；連線中、關閉中與中斷都不算。"""
        status = self._status
        return status is not None and status.link is DeviceState.OPEN and not self._changing

    @property
    def idle(self) -> bool:
        """沒有使用裝置，因此以模擬值執行。"""
        return self._status is None

    @property
    def stopped(self) -> bool:
        status = self._status
        return self._pressed if status is None else status.output is OutputState.STOPPED

    @property
    def _changing(self) -> bool:
        """正在連線或關閉連線；啟用與關閉輸出不算。"""
        return self._status is not None and self._status.busy in ("連線中", "關閉連線中")

    @property
    def _may_enable(self) -> bool:
        return (
            self.connected
            and bool(self.connection.outputs.channels)
            and not self.stopped
            and not self._status.busy
        )

    @property
    def _alarmed(self) -> bool:
        """輸出不明，須提醒使用者切斷動力。"""
        return self._unsure or self._waited >= _PATIENCE

    def notices(self) -> tuple[Notice, ...]:
        """需要處理的問題；沒有連線成功時說明原因。"""
        status, found = self._status, []
        if self._alarmed:
            text = f"無法確認裝置{_quoted(self._doubtful)}已收到安全值，實際的輸出不明"
            found.append(Notice(Severity.ERROR, visible(f"{text}\n修正方式：{_UNSURE_FIX}")))
        if status is not None and status.link is DeviceState.LOST:
            lost = tuple(d.device for d in status.devices if d.link is DeviceState.LOST)
            where = visible(_quoted(lost)) if len(status.devices) > 1 else ""
            text = f"裝置{where}連線中斷\n修正方式：按「中斷連線」，檢查後重新連接"
            found.append(Notice(Severity.ERROR, text))
        if self._error is not None and not (
            self._alarmed and isinstance(self._error, UnsafeStateError)
        ):
            found.append(Notice(Severity.ERROR, visible(str(self._error))))
        return tuple(found)

    # --- 操作 ---

    def use(self, connection: Connection) -> None:
        """開始使用新的連線；先前的必須已經關閉。"""
        if not self.idle:
            raise RuntimeError("先前的連線還沒有關閉")
        if self._pressed:
            connection.emergency_stop()
        self._error = None
        self.connection = connection
        connection.connect()
        # 對話框有原生的版本時，會擋住定時器與緊急停止的按鈕。
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
        self._timer.start()
        self.refresh()

    def release(self) -> None:
        """送出安全值並關閉連線，不等待。"""
        if self.connection is not None:
            self.connection.close()
            self.refresh()

    def close_and_wait(self, timeout: float) -> bool:
        """程式結束前使用；回傳裝置是否已確認收到安全值，沒有連線時是 True。"""
        connection = self.connection
        if connection is None:
            return True
        connection.close()
        done = connection.wait(timeout)
        self.refresh()
        return done and not connection.status.uncertain

    def emergency_stop(self) -> None:
        self._pressed = True
        if self.connection is not None:
            self.connection.emergency_stop()
        self.refresh()

    def reset(self) -> None:
        self._pressed = False
        if self.connection is not None:
            self.connection.reset()
        self.refresh()

    def disable(self, reason: str) -> None:
        """輸出啟用中，或正要啟用時，改為關閉。"""
        status = self._status
        if status is not None and (status.output is OutputState.ENABLED or status.busy):
            self.connection.disable(reason)
            self.refresh()

    def _toggle_link(self) -> None:
        if self.idle:
            self.setup_requested.emit()
        else:
            self.release()

    def _toggle_output(self) -> None:
        if self._status.output is OutputState.ENABLED:
            self.connection.disable()
        elif not self._real_outputs() or self._confirmed():
            self.connection.enable()
        self.refresh()

    def _real_outputs(self) -> tuple[DeviceStatus, ...]:
        """會輸出的實機；只讀取的不必在啟用前核對。"""
        return tuple(d for d in self._status.devices if d.writes and not d.simulated)

    def _confirmed(self) -> bool:
        """實機啟用輸出前，請操作者核對；詢問期間情形改變時，視為沒有同意。"""
        connection = self.connection
        names = "、".join(f"「{d.device}」（{d.verification}）" for d in self._real_outputs())
        watchdog = connection.describe_watchdog()
        if len(connection.devices) > 1:
            watchdog = "\n" + "\n".join(f"・{line}" for line in watchdog.split("\n"))
        outputs = "\n".join(f"・{line}" for line in connection.describe_outputs())
        text = (
            f"啟用後，命令會送到實際的硬體{names}。\n\n"
            f"{outputs}\n\n"
            f"看門狗：{watchdog}。\n\n"
            "確認以下各項後才啟用：\n"
            "・接線、電源與上列的限制都已由人員檢查\n"
            "・設備的動作範圍內沒有人\n"
            "・可以立即切斷動力；軟體的緊急停止不能取代實體急停"
        )
        box = QMessageBox(
            QMessageBox.Icon.Warning, "啟用實機的輸出", visible(text), parent=self.window()
        )
        box.setTextFormat(Qt.TextFormat.PlainText)
        accept = box.addButton("啟用輸出", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        agreed = box.clickedButton() is accept
        box.deleteLater()
        self.refresh()
        return agreed and self.connection is connection and self._may_enable

    # --- 更新畫面 ---

    def set_running(self, active: bool, ready: bool, blocked: str = "") -> None:
        """``active`` 是正在執行；``ready`` 是模型沒有錯誤，可以設定裝置。

        ``blocked`` 是另有原因不能連接裝置時的說明。
        """
        if (active, ready, blocked) != (self._active, self._ready, self._blocked):
            self._active, self._ready, self._blocked = active, ready, blocked
            self._show()

    def refresh(self) -> None:
        status = None if self.connection is None else self.connection.status
        alarmed = self._alarmed
        waiting = status is not None and status.uncertain and not status.busy
        if not waiting:
            self._waited = 0
        elif status.link is DeviceState.LOST:
            self._waited = _PATIENCE
        else:
            self._waited += 1
        if status is not None:
            doubtful = tuple(d.device for d in status.devices if d.uncertain)
            if doubtful or not self._unsure:
                self._doubtful = doubtful if len(status.devices) > 1 else ()
            if status.error is not None:
                self._error = status.error
            elif status.busy:
                self._error = None
            if status.link is DeviceState.OPEN and not status.uncertain:
                self._unsure = False
            if status.link is DeviceState.CLOSED and not status.busy:  # 沒有連上，或已經關閉
                self._unsure = self._unsure or status.uncertain
                self._pressed = status.output is OutputState.STOPPED
                self.connection = status = None
                self._timer.stop()
                QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, False)
        self._float()
        if status != self._status or alarmed != self._alarmed or self.connection is None:
            self._status = status
            self._show()
            self.changed.emit()

    def _float(self) -> None:
        """有連線且對話框擋住主視窗時，在它旁邊顯示緊急停止。"""
        dialog = None if self.connection is None else QApplication.activeModalWidget()
        floating = self._floating
        if floating is not None and not shiboken6.isValid(floating):
            floating = None  # 已和對話框一起刪除
        if floating is not None and floating.parentWidget() is not dialog:
            floating.shortcut.deleteLater()
            floating.hide()
            floating.deleteLater()
            floating = None
        if dialog is not None:
            if floating is None:
                floating = _FloatingStop(dialog, self.emergency_stop)
            floating.follow()
        self._floating = floating

    def _show(self) -> None:
        status, stopped = self._status, self.stopped
        if status is None:
            self.mode.show_text("模擬值", _GRAY)
            self.mode.setToolTip("硬體 I/O 模組使用模型中的模擬值，不使用裝置")
        else:
            real = dict.fromkeys(d.verification for d in status.devices if not d.simulated)
            text = f"實機（{'；'.join(real)}）" if real else "模擬裝置"
            self.mode.show_text(text, BLUE if status.simulated else _ORANGE)
            tip = "只讀取實際的硬體，不會輸出" if real else "不會輸出到任何硬體"
            if self._real_outputs():
                tip = "會輸出到實際的硬體"
            self.mode.setToolTip(f"{_plain(status.device)}：{tip}")
        enabled = status is not None and status.output is OutputState.ENABLED
        self.output.setVisible(status is not None or stopped or self._alarmed)
        if self._alarmed:  # 命令已擋下，但不可標示成「輸出關閉」
            self.output.show_text("緊急停止，輸出不明" if stopped else "輸出不明", _RED)
        elif stopped:
            self.output.show_text("緊急停止", _RED)
        elif status is not None:
            self.output.show_text(
                f"● {status.output.label}" if enabled else status.output.label,
                _ORANGE if enabled else _GRAY,
            )
        self.link_button.setText("連接裝置…" if status is None else "中斷連線")
        self.link_button.setEnabled(
            not self._active and (
                self._ready and not self._blocked if status is None else not self._changing
            )
        )
        self.link_button.setToolTip(self._link_hint(status))
        self.output_button.setVisible(status is not None)
        self.output_button.setText("關閉輸出" if enabled else "啟用輸出")
        writes = status is not None and bool(self.connection.outputs.channels)
        self.output_button.setEnabled(enabled or self._may_enable)
        self.output_button.setToolTip(
            "" if writes or status is None else "模型沒有輸出模組，不會輸出"
        )
        self.reset_button.setVisible(stopped)
        self.reset_button.setEnabled(status is None or not status.busy)
        self.members.show_devices(() if status is None else status.devices, self._alarmed)
        self._show_detail(status)

    def _link_hint(self, status: ConnectionStatus | None) -> str:
        if self._active:
            return "先停止執行"
        if status is not None:
            return "送出安全值後關閉連線，之後以模擬值執行"
        if self._blocked:
            return self._blocked
        return "選擇通道與輸出的限制" if self._ready else "先開啟模型，並修正模型的錯誤"

    def _show_detail(self, status: ConnectionStatus | None) -> None:
        if self._alarmed:
            self.detail.show_message(_UNSURE_FIX, problem=True)
        elif status is None:
            self.detail.show_message("")
        elif status.busy:
            self.detail.show_message(f"{status.busy}…")
        elif status.link is DeviceState.LOST:
            self.detail.show_message("連線中斷", problem=True)
        elif status.uncertain:
            self.detail.show_message("正在確認安全值…")
        else:
            self.detail.show_message(status.reason)
