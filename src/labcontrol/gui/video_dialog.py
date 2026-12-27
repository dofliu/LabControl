"""影片量測的對話框：在影像中選取標記與轉軸，逐格追蹤後換算成角度或位置。"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.tracking import Marker, Region, Track, marker_at
from labcontrol.analysis.video import Frame, Video, open_video
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.background import Lookup
from labcontrol.apps.video_tool import (
    Clock,
    Follow,
    Origin,
    Quantity,
    Stopped,
    VideoSettings,
    analyse,
    follow,
    numbers_in,
    program,
    region_in,
)
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options, whole
from labcontrol.gui.frame_view import FrameView, Mark, Pick
from labcontrol.gui.labels import plain_label

_POLL_MS = 30
_MARKER, _PIVOT, _ZERO = "#ffd400", "#00e5ff", "#7dff7a"
_REGION, _LIGHT, _RULER, _PATH = "#ffffff", "#ff9d3b", "#ff8ad8", "#ffd400"


class _Worker(QObject):
    """在背景一次執行一件工作；進行中又有新的要求時，只留最後一次，先前的結果丟棄。"""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._job: tuple[Lookup, Callable, Callable] | None = None
        self._next: tuple[Callable, Callable, Callable] | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)

    @property
    def busy(self) -> bool:
        return self._job is not None

    def start(
        self,
        action: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[Exception], None],
    ) -> None:
        if self._job is None:
            self._job = Lookup(action), done, failed
            self._timer.start()
        else:
            self._next = action, done, failed

    def _poll(self) -> None:
        if self._job is None or not self._job[0].done:
            return
        (lookup, done, failed), self._job = self._job, None
        if self._next is not None:
            following, self._next = self._next, None
            self.start(*following)
            return
        self._timer.stop()
        if lookup.error is None:
            done(lookup.result)
        else:
            failed(lookup.error)


class _PickField(QWidget):
    """可以輸入數字，也可以在影像中選取的位置。"""

    def __init__(self, pick: Pick, help: str, placeholder: str = "") -> None:
        super().__init__()
        self.pick, self.help = pick, help
        self.line = QLineEdit()
        self.line.setPlaceholderText(placeholder)
        self.button = QPushButton("選取")
        self.button.setCheckable(True)
        self.button.setAutoDefault(False)
        self.button.setToolTip(help)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.line, 1)
        row.addWidget(self.button)

    def numbers(self, what: str) -> tuple[float, ...] | None:
        return numbers_in(what, self.line.text(), 2 if self.pick is Pick.POINT else 4)


class VideoDialog(AnalysisDialog):
    """``path`` 在開啟後於背景讀取。追蹤需要較長的時間，因此由使用者開始，也可以停止。"""

    settings_width = 400
    _progress = Signal(int)

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        self._path = path
        self._video: Video | None = None
        self._broken: Exception | None = None  # 影片不能開啟的原因
        self._frame: Frame | None = None
        self._marker: tuple[tuple[int, tuple[float, ...]], Marker] | None = None
        self._tracked: tuple[Follow, Track] | None = None
        self._failure: tuple[Follow, Exception] | None = None  # 上次追蹤失敗的設定與原因
        self._cancel: threading.Event | None = None
        self._following: Follow | None = None
        self._chosen: Follow | None = None  # 目前的設定；填錯時是 None
        super().__init__("影片量測", (), None, parent)
        self.setWindowTitle(f"影片量測 - {visible(path.name)}")
        self.resize(1240, 800)
        self._progress.connect(self.progress.setValue)
        self._reader.start(partial(open_video, path), self._opened, self._not_opened)

    # --- 建立畫面 ---

    def _build_settings(self, form: QFormLayout) -> None:
        self._reader, self._checker, self._tracker = (_Worker(self) for _ in range(3))
        self.clock = QComboBox()
        self.clock.addItem("請選擇", None)
        for member in Clock:
            self.clock.addItem(member.value, member)
        self.clock.setToolTip("慢動作影片的檔案時間通常不是實際時間，因此必須由你確認")
        self.rate = QLineEdit()
        self.rate.setPlaceholderText("每秒幾格，例如 240")
        self.marker = _PickField(Pick.POINT, "在標記的中央按一下")
        self.marker_frame = whole(0, 0, 0)
        self.marker_frame.setToolTip("選取標記時顯示的影格；選擇標記完整、清楚而且沒有移動的一格")
        self.region = _PickField(
            Pick.BOX, "拖曳框出標記會經過的範圍，用來排除相同顏色的東西", "整個畫面"
        )
        self.light = _PickField(Pick.BOX, "拖曳框出指示燈，只包含燈的部分", "沒有")
        self.first, self.last = whole(0, 0, 0), whole(0, 0, 0)
        self.frames = QWidget()
        row = QHBoxLayout(self.frames)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.first, QLabel("到"), self.last):
            row.addWidget(widget)
        row.addStretch(1)
        self.track_button = QPushButton("開始追蹤")
        self.track_button.setAutoDefault(False)
        self.track_button.clicked.connect(self._track_clicked)
        self.progress = QProgressBar()
        self.progress.setFormat("%v／%m 格")
        self.quantity = options(Quantity, Quantity.ANGLE)
        self.pivot = _PickField(Pick.POINT, "在轉軸的中心按一下")
        self.zero = _PickField(Pick.POINT, "在角度為 0 的方向上按一下，離轉軸愈遠愈準確", "向右")
        self.sense = QComboBox()
        self.sense.addItem("逆時針", False)
        self.sense.addItem("順時針", True)
        self.sense.setToolTip("以畫面上看到的方向為準")
        self.pivot_error = QLineEdit("1")
        self.pivot_error.setToolTip("選取的轉軸位置可能相差幾個像素，會計入角度的誤差範圍")
        self.origin = _PickField(Pick.POINT, "在位置為 0 的地方按一下", "0, 0（左上角）")
        self.ruler = _PickField(
            Pick.LINE, "由已知長度的一端拖曳到另一端，例如尺的兩端", "沒有，以像素表示"
        )
        self.ruler.setToolTip("須和標記在同一個平面")
        self.length = QLineEdit()
        self.length.setPlaceholderText("兩點的實際距離")
        self.start_from = options(Origin, Origin.FIRST_FRAME)
        self.name = QLineEdit(Quantity.ANGLE.value)
        self.name.setToolTip("加入工作區的變數名稱，誤差範圍的名稱另加「_誤差」")
        form.addRow("影片的時間", self.clock)
        form.addRow("拍攝影格率", self.rate)
        form.addRow("標記", self.marker)
        form.addRow("標記的影格", self.marker_frame)
        form.addRow("尋找範圍", self.region)
        form.addRow("指示燈", self.light)
        form.addRow("追蹤的影格", self.frames)
        form.addRow("", self.track_button)
        form.addRow("", self.progress)
        form.addRow("量測", self.quantity)
        form.addRow("轉軸", self.pivot)
        form.addRow("角度為 0", self.zero)
        form.addRow("正的方向", self.sense)
        form.addRow("轉軸誤差 (像素)", self.pivot_error)
        form.addRow("原點", self.origin)
        form.addRow("已知長度", self.ruler)
        form.addRow("長度 (mm)", self.length)
        form.addRow("時間的起點", self.start_from)
        form.addRow("名稱", self.name)
        self._picks = (
            self.marker, self.region, self.light, self.pivot, self.zero, self.origin, self.ruler
        )  # fmt: skip
        for field in self._picks:
            field.button.clicked.connect(partial(self._choose_pick, field))
        self._used_by = {
            self.pivot: Quantity.ANGLE,
            self.zero: Quantity.ANGLE,
            self.sense: Quantity.ANGLE,
            self.pivot_error: Quantity.ANGLE,
            self.origin: Quantity.POSITION,
            self.ruler: Quantity.POSITION,
            self.length: Quantity.POSITION,
        }
        self.quantity.currentIndexChanged.connect(self._rename)
        self._watch(
            self.clock, self.marker_frame, self.first, self.last, self.quantity, self.sense,
            self.start_from, self.rate, self.pivot_error, self.length, self.name,
            *(field.line for field in self._picks),
        )  # fmt: skip

    def _build(self, every) -> None:
        super()._build(every)
        self.view = FrameView()
        self.view.picked.connect(self._picked)
        self.about = plain_label("正在讀取影片…")
        self.hint = plain_label()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setPageStep(10)
        self.shown = whole(0, 0, 0)
        self.slider.valueChanged.connect(self.shown.setValue)
        self.shown.valueChanged.connect(self._show_frame)
        self.all_button = QPushButton("顯示全部")
        self.all_button.setToolTip("顯示整個影像；以滾輪放大，沒有選取時拖曳可以移動")
        self.all_button.setAutoDefault(False)
        self.all_button.clicked.connect(self.view.show_all)
        self.state = plain_label()
        below = QHBoxLayout()
        below.addWidget(QLabel("影格"))
        below.addWidget(self.shown)
        below.addWidget(self.slider, 1)
        below.addWidget(self.all_button)
        self.picture = QWidget()
        rows = QVBoxLayout(self.picture)
        rows.addWidget(self.about)
        rows.addWidget(self.hint)
        rows.addWidget(self.view, 1)
        rows.addLayout(below)
        rows.addWidget(self.state)
        self.tabs.insertTab(0, self.picture, "影像")
        self.tabs.setCurrentIndex(0)
        self.hint.hide()
        self.form.setRowVisible(self.progress, False)
        for widget in (self.track_button, self.picture):
            widget.setEnabled(False)

    def _show_fields(self) -> None:
        quantity = self.quantity.currentData()
        for field, wanted in self._used_by.items():
            self.form.setRowVisible(field, quantity is wanted)
        self.form.setRowVisible(self.rate, self.clock.currentData() is Clock.RATE)
        for field in self._picks:
            if field.button.isChecked() and self._used_by.get(field, quantity) is not quantity:
                self._choose_pick(None)

    def _rename(self) -> None:
        """名稱還是預設時，隨量測的種類改變。"""
        if self.name.text() in [q.value for q in Quantity]:
            self.name.setText(self.quantity.currentData().value)
            self._texts = [line.text() for line in self._lines]

    # --- 影片與影格 ---

    def _opened(self, video: Video) -> None:
        self._video = video
        self.about.setText(visible("\n".join([video.describe(), *video.notes])))
        last = len(video) - 1
        for box in (self.marker_frame, self.first, self.last, self.shown, self.slider):
            with QSignalBlocker(box):
                box.setRange(0, last)
        with QSignalBlocker(self.last):
            self.last.setValue(last)
        self.picture.setEnabled(True)
        self._show_frame(0)
        self.refresh()

    def _not_opened(self, error: Exception) -> None:
        self._broken = error
        self.about.setText("影片不能開啟")
        self.refresh()

    def _show_frame(self, index: int) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(index)
        if self._video is not None:
            self._reader.start(partial(self._video.frame, index), self._show_image, self._no_image)

    def _show_image(self, frame: Frame) -> None:
        self._frame = frame
        self.view.show_image(frame.image)
        self._show_marks()

    def _no_image(self, error: Exception) -> None:
        self._frame = None
        self.view.show_image(np.zeros((self._video.height, self._video.width, 3), np.uint8))
        self.view.show_marks(())
        self.state.setText(visible(str(error)))

    # --- 在影像中選取 ---

    def _choose_pick(self, field: _PickField | None, on: bool = True) -> None:
        """同時只有一個欄位在選取；再按一次結束。"""
        chosen = field if on else None
        for one in self._picks:
            one.button.setChecked(one is chosen)
        self.view.set_pick(Pick.NONE if chosen is None else chosen.pick)
        self.hint.setVisible(chosen is not None)
        if chosen is not None:
            self.hint.setText(f"{chosen.help}。可以先用滾輪放大；再按一次「選取」結束。")
            self.tabs.setCurrentWidget(self.picture)

    def _picked(self, place: tuple[float, ...]) -> None:
        field = next((one for one in self._picks if one.button.isChecked()), None)
        if field is None or self._frame is None:
            return
        if field.pick is Pick.BOX:
            x1, y1, x2, y2 = place
            size = self._video.width, self._video.height
            low = [math.floor(min(a, b) + 0.5) for a, b in ((x1, x2), (y1, y2))]
            high = [math.floor(max(a, b) + 0.5) + 1 for a, b in ((x1, x2), (y1, y2))]
            high = [min(value, most) for value, most in zip(high, size, strict=True)]
            text = ", ".join(map(str, (*low, *high)))
        else:
            text = ", ".join(f"{value:.1f}" for value in place)
        if field is self.marker:
            with QSignalBlocker(self.marker_frame):  # 位置與影格一起改變
                self.marker_frame.setValue(self._frame.index)
        field.line.setText(text)
        self._texts = [line.text() for line in self._lines]
        self.refresh()

    def _check_marker(self) -> None:
        """選取後立即確認標記能不能使用，不必等到追蹤。"""
        try:
            place = self.marker.numbers("標記")
        except SettingsError:
            place = None
        if place is None or self._video is None:
            self._marker = None
            return
        key = (self.marker_frame.value(), place)
        if self._marker is not None and self._marker[0] == key:
            return
        self._marker = None
        video, frame = self._video, self._frame

        def check() -> tuple:
            index = key[0]
            same = frame is not None and frame.index == index
            image = frame.image if same else video.frame(index).image
            try:
                return key, marker_at(image, place)
            except LabControlError as error:
                return key, error

        self._checker.start(check, self._marker_checked, self._fail)

    def _marker_checked(self, found: tuple) -> None:
        self._marker = found
        self.refresh()

    # --- 追蹤 ---

    @property
    def busy(self) -> bool:
        workers = (self._reader, self._checker, self._tracker)
        return super().busy or any(worker.busy for worker in workers)

    def _follow(self) -> Follow | None:
        """追蹤的設定；還沒有選擇標記時是 None。"""
        marker = self.marker.numbers("標記")
        if marker is None:
            return None
        first, last = self.first.value(), self.last.value()
        if first > last:
            raise SettingsError(f"追蹤的影格由 {first} 到 {last}，順序不對", fix="開始不可大於結束")
        return Follow(
            self.marker_frame.value(),
            marker,
            first,
            last + 1,
            self._region("尋找範圍", self.region),
            self._region("指示燈", self.light),
        )

    def _region(self, what: str, field: _PickField) -> Region | None:
        region = region_in(what, field.line.text())
        width, height = self._video.width, self._video.height
        if region and not (min(region) >= 0 and region[2] <= width and region[3] <= height):
            raise SettingsError(
                f"{what}「{field.line.text()}」超出影像", fix=f"影像的寬是 {width}、高是 {height}"
            )
        return region

    def _track_clicked(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
            self.track_button.setEnabled(False)
            return
        try:
            chosen = self._follow()
        except LabControlError:  # 訊息已經說明原因
            return
        if chosen is None or self._video is None:
            return
        cancel = self._cancel = threading.Event()
        self._following = chosen
        self._tracked = self._failure = None
        self._choose_pick(None)
        self.progress.setRange(0, chosen.stop - chosen.start)
        self.progress.setValue(0)
        self.form.setRowVisible(self.progress, True)
        self.track_button.setText("停止")

        def advance(done: int) -> bool:
            if done % 5 == 0 and not cancel.is_set():
                self._progress.emit(done)
            return not cancel.is_set()

        self._tracker.start(
            partial(follow, self._video, chosen, advance), self._followed, self._not_followed
        )
        self.refresh()

    def _followed(self, tracked: Track) -> None:
        self._tracked = self._following, tracked
        self._finish_tracking()

    def _not_followed(self, error: Exception) -> None:
        if not isinstance(error, Stopped):
            self._failure = self._following, error
        self._finish_tracking()

    def _finish_tracking(self) -> None:
        self._cancel = self._following = None
        self.track_button.setText("開始追蹤")
        self.form.setRowVisible(self.progress, False)
        self.refresh()

    # --- 計算 ---

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    def _show(self, outcome: Outcome) -> None:
        first = self.table.rowCount() == 0
        super()._show(outcome)
        if first and self.tabs.currentWidget() is self.picture and not self._picking():
            self.tabs.setCurrentIndex(1)

    def _picking(self) -> bool:
        return any(field.button.isChecked() for field in self._picks)

    def refresh(self) -> None:
        if self._video is None:
            self._wait("正在讀取影片…")
            if self._broken is not None:
                self._fail(self._broken)
            return
        self._check_marker()
        self._chosen = None
        try:
            chosen = self._chosen = self._follow()
            settings, todo = self._settings(chosen)
        except LabControlError as error:
            self.track_button.setEnabled(self._cancel is not None)
            self._wait("")
            self._fail(error)
            self._show_marks()
            return
        bad = self._marker is not None and isinstance(self._marker[1], Exception)
        if self._cancel is None:
            self.track_button.setEnabled(chosen is not None and not bad)
        self._show_marks()
        if self._cancel is not None:
            self._wait("追蹤中，可以同時填寫其他設定。")
        elif bad:
            self._wait("")
            self._fail(self._marker[1])
        elif self._failure is not None and self._failure[0] == chosen:
            self._wait("")
            self._fail(self._failure[1])
        elif todo:
            self._wait("\n".join(["還需要：", *(f"• {one}" for one in todo)]))
        else:
            self._ready = settings
            super().refresh()

    def _wait(self, text: str) -> None:
        """還不能計算：清除先前的結果，並丟棄進行中的計算。"""
        self._pause.stop()
        self._outcome = None
        self._next, self._stale = None, True
        self.add_button.setEnabled(False)
        self.copied.clear()
        self._fail(SettingsError("設定還沒有完成", fix="依說明填寫"))
        self.message.show_text(text)

    def _settings(self, chosen: Follow | None) -> tuple[VideoSettings | None, list[str]]:
        """目前的設定，以及還沒有完成的步驟；填錯時丟出錯誤。"""
        todo = []
        clock, rate = self.clock.currentData(), None
        if clock is None:
            todo.append("選擇影片的時間：慢動作影片要指定拍攝時的影格率")
        elif clock is Clock.RATE:
            rate = number("拍攝影格率", self.rate.text(), "每秒幾格")
            if rate is None:
                todo.append("填入拍攝時每秒的格數")
        if chosen is None:
            todo.append("選取標記：按「標記」旁的「選取」，再按影像中的標記")
        elif self._tracked is None:
            todo.append("按「開始追蹤」")
        elif self._tracked[0] != chosen:
            todo.append("標記、範圍或影格已經改變，按「開始追蹤」重新追蹤")
        quantity = self.quantity.currentData()
        given: dict[str, Any] = {}
        if quantity is Quantity.ANGLE:
            pivot = self.pivot.numbers("轉軸")
            if pivot is None:
                todo.append("選取轉軸：按「轉軸」旁的「選取」，再按影像中轉軸的中心")
            error = number("轉軸誤差", self.pivot_error.text(), "像素")
            given = {
                "pivot": pivot,
                "zero": self.zero.numbers("角度為 0 的位置"),
                "clockwise": self.sense.currentData(),
                "pivot_error": 1.0 if error is None else error,
            }
        else:
            ruler = self.ruler.numbers("已知長度")
            length = number("長度", self.length.text(), "mm")
            if ruler is not None and length is None:
                todo.append("填入已知長度的實際距離 (mm)")
            elif ruler is None and length is not None:
                todo.append("選取已知長度的兩端；要以像素表示時，清除長度")
            elif ruler is not None:
                given["ruler"] = (ruler[:2], ruler[2:], length / 1000)
            given["origin"] = self.origin.numbers("原點") or (0.0, 0.0)
        start = self.start_from.currentData()
        if start is Origin.LIGHT and not self.light.line.text().strip():
            todo.append("框選指示燈，或把時間的起點改回影片的第一格")
        if todo:
            return None, todo
        name = self.name.text().strip() or quantity.value
        return VideoSettings(chosen, rate, quantity, time_origin=start, name=name, **given), todo

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        settings, video = self._ready, self._video
        code = program(video, settings)
        return partial(analyse, video, self._tracked[1], settings), code

    # --- 影像上的標示 ---

    def _show_marks(self) -> None:
        if self._frame is None:
            return
        index, marks = self._frame.index, []

        def known(field: _PickField) -> tuple[float, ...] | None:
            """填錯時不畫，原因已經顯示在左側。"""
            if (
                self._used_by.get(field, self.quantity.currentData())
                is not self.quantity.currentData()
            ):
                return None
            try:
                return field.numbers("")
            except SettingsError:
                return None

        for field, color, label in (
            (self.region, _REGION, "尋找範圍"),
            (self.light, _LIGHT, "指示燈"),
        ):
            if box := known(field):
                left, top, right, bottom = (value - 0.5 for value in box)
                corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
                marks.append(Mark(color, corners, label=label, at=(left, bottom)))
        track = None
        if self._tracked is not None and self._tracked[0] == self._chosen:  # 設定改變後不再適用
            track = self._tracked[1]
            marks.append(Mark(_PATH, list(zip(track.x, track.y, strict=True))))
        pivot, zero = known(self.pivot), known(self.zero)
        if pivot and zero:
            marks.append(Mark(_ZERO, [pivot, zero], label="0°", at=zero))
        if pivot:
            marks.append(Mark(_PIVOT, cross=pivot, label="轉軸", at=pivot))
        if origin := known(self.origin):
            marks.append(Mark(_PIVOT, cross=origin, label="原點", at=origin))
        if ruler := known(self.ruler):
            marks.append(Mark(_RULER, [ruler[:2], ruler[2:]], label="已知長度", at=ruler[2:]))
        text = f"第 {index} 格"
        row = None if track is None else index - int(track.index[0])
        if row is not None and 0 <= row < len(track):
            x, y = float(track.x[row]), float(track.y[row])
            if track.reasons[row]:
                text += f"：{track.reasons[row]}"
            else:
                text += f"：標記在（{x:.2f}, {y:.2f}）"
                if pivot:
                    marks.append(Mark(_PIVOT, [pivot, (x, y)]))
                marks.append(Mark(_MARKER, cross=(x, y)))
        elif (place := known(self.marker)) and index == self.marker_frame.value():
            marks.append(Mark(_MARKER, cross=place, label="標記", at=place))
            if self._marker is not None and isinstance(self._marker[1], Marker):
                size = 2 * math.sqrt(self._marker[1].area / math.pi)
                text += f"：標記的直徑約 {size:.0f} 個像素"
                if size < 16:
                    text += "，太小時部分影格會沒有結果"
        self.view.show_marks(marks)
        self.state.setText(text)

    # --- 結束 ---

    def done(self, result: int) -> None:
        if self._cancel is not None:
            self._cancel.set()
        super().done(result)
