"""由控制板計算控制器時，視窗上方的狀態列：控制板、進度與結束。沒有使用時不顯示。"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from labcontrol.apps.board import BoardChoice, BoardLink
from labcontrol.apps.checking import Notice
from labcontrol.apps.lockstep import Lockstep
from labcontrol.core.errors import visible
from labcontrol.core.model import Severity
from labcontrol.gui.device_bar import BLUE, Badge
from labcontrol.gui.panel_item import Text

_REFRESH_MS = 50


class BoardBar(QWidget):
    """目前的控制板與進度。不認識模型；``choice`` 與 ``lockstep`` 由主視窗更新。"""

    changed = Signal()  # 連線的情形有改變

    def __init__(self) -> None:
        super().__init__()
        self.link: BoardLink | None = None
        self.choice = BoardChoice()  # 上次的選擇，結束後保留供下次使用
        self.lockstep: Lockstep | None = None  # 目前準備好的模擬
        self.mismatched = False  # 模型目前不能使用這塊控制板
        self._error: Exception | None = None  # 沒有連上的原因，下次連接時清除
        self._active = False
        self._ready = False
        self._seen: tuple[bool, ...] = ()

        self.mode, self.detail = Badge(), Text()
        self.detail.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.end_button = QPushButton("改回由電腦計算")
        self.end_button.clicked.connect(self.release)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 4)
        layout.addWidget(self.mode)
        layout.addWidget(self.detail, 1)
        layout.addWidget(self.end_button)
        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self.hide()

    @property
    def idle(self) -> bool:
        """沒有使用控制板，全部由電腦計算。"""
        return self.link is None

    @property
    def connected(self) -> bool:
        """可以用來執行。以上次發出 ``changed`` 時為準，主視窗這時已經檢查過模型是否相符。"""
        return self._ready

    def notices(self) -> tuple[Notice, ...]:
        if self._error is not None:
            return (Notice(Severity.ERROR, visible(str(self._error))),)
        if self.link is not None and self.link.lost:
            text = "控制板連線中斷\n修正方式：按「改回由電腦計算」，檢查接線與電源後重新連接"
            return (Notice(Severity.ERROR, text),)
        return ()

    def use(self, link: BoardLink, choice: BoardChoice) -> None:
        """開始使用控制板；先前的必須已經關閉。"""
        if not self.idle:
            raise RuntimeError("先前的連線還沒有關閉")
        self.link, self.choice, self._error = link, choice, None
        self._timer.start()
        self.refresh()

    def release(self) -> None:
        """關閉連線，不等待。"""
        if self.link is not None:
            self.link.close()
            self.refresh()

    def close_and_wait(self, timeout: float) -> bool:
        """程式結束前使用；回傳是否已經關閉。"""
        link = self.link
        if link is None:
            return True
        link.close()
        done = link.wait(timeout)
        self.refresh()
        return done

    def set_running(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self.refresh()

    def refresh(self) -> None:
        link = self.link
        if link is not None and link.closed:
            self._error = link.error
            self.link = self.lockstep = None
            self._timer.stop()
        self.setVisible(self.link is not None)
        if self.link is not None:
            self._show(self.link)
        link = self.link
        seen = () if link is None else (link.connecting, link.closing, link.ready, link.lost)
        if seen != self._seen:
            self._seen, self._ready = seen, bool(seen) and seen[2]
            self.changed.emit()

    def _show(self, link: BoardLink) -> None:
        self.mode.show_text(f"控制器在環：{'即時' if self.choice.realtime else '鎖步'}", BLUE)
        self.mode.setToolTip("控制板只計算控制器，不驅動任何腳位；受控體由電腦模擬")
        self.end_button.setEnabled(not self._active and not link.closing)
        self.end_button.setToolTip("先停止執行" if self._active else "關閉和控制板的連線")
        if link.closing:
            self.detail.show_message("關閉連線中…")
        elif link.connecting:
            self.detail.show_message(
                visible(f"正在連接「{link.address}」，可能需要數秒，控制板可能重新開機…")
            )
        elif link.lost:
            self.detail.show_message("連線中斷", problem=True)
        elif self.mismatched:
            self.detail.show_message("模型不能使用這塊控制板，原因見下方的訊息", problem=True)
        elif link.device is not None:
            name = f"{link.device.name}（{link.verification}）"
            if self.lockstep is not None:
                name = f"「{self.lockstep.code.name}」由{name}計算"
            self.detail.show_message(visible("，".join((name, *self._progress()))))

    def _progress(self) -> list[str]:
        """執行的進度；還沒有計算時是空的。"""
        lockstep = self.lockstep
        if lockstep is None or (response := lockstep.response) is None:
            return []
        mean, high = (f"{1000 * seconds:.3g}" for seconds in response)
        return [
            f"已計算 {lockstep.steps} 步",
            f"重送 {lockstep.retries} 次",
            f"回應平均 {mean} 毫秒、最長 {high} 毫秒",
        ]
