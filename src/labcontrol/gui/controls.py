"""操作面板的輸入元件：旋鈕、滑桿、按鈕、開關、數值輸入、下拉選單。

元件不認識模型。使用者操作時發出 ``changed``；由程式呼叫 ``set_value`` 時不發出，
因此可以隨時把模型的目前值顯示在元件上，不會形成迴圈。
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from labcontrol.core.errors import visible
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec

# 沒有指定間隔時，滑桿與旋鈕最多分成這麼多格；方向鍵一次移動 _KEY_CELLS 格。
_CELLS = 1000
_KEY_CELLS = 10
_MAX_CELLS = 1_000_000
# 每一格至少要是最大數值的這個比例，畫面上的 10 位有效數字才分得出來。
_RESOLUTION = 1e-8
_FILL = 1000  # 旋鈕與垂直滑桿的延展比例，遠大於上下的留白
_KNOB_TRAVEL = 200.0  # 旋鈕由最小轉到最大要拖曳的距離（點）


def format_number(value: float) -> str:
    return format(value, ".10g")


class Scale:
    """數值與滑桿位置（0 到 ``cells`` 的整數）的對應。

    兩端固定是上下限；範圍不是間隔的整數倍時，最後一格較短。``step`` 為 0 表示自動決定。
    """

    def __init__(
        self, minimum: float, maximum: float, step: float = 0.0, logarithmic: bool = False
    ) -> None:
        if minimum >= maximum:
            raise ParameterError("最小值必須小於最大值", fix="調整最小值或最大值")
        if logarithmic and minimum <= 0:
            raise ParameterError("對數刻度的最小值必須大於 0", fix="提高最小值，或改用線性刻度")
        if logarithmic and step:
            raise ParameterError("對數刻度不能指定間隔", fix="把間隔設為 0，或改用線性刻度")
        span, largest = maximum - minimum, max(abs(minimum), abs(maximum))
        if not math.isfinite(span):
            raise ParameterError("範圍超出可計算的大小", fix="縮小最小值與最大值的範圍")
        self.minimum, self.maximum, self.logarithmic = minimum, maximum, logarithmic
        self.key_cells = 1 if step else _KEY_CELLS
        self.increment = step or _round_up(span / _CELLS)
        if min(self.increment, span / _CELLS if logarithmic else math.inf) < _RESOLUTION * largest:
            raise ParameterError("相對於數值的大小，每一格太小而無法分辨", fix="加大範圍或間隔")
        if logarithmic:
            self.cells = _CELLS
            self._log_span = math.log(maximum) - math.log(minimum)
            self._digits = 2 + math.ceil(-math.log10(math.expm1(self._log_span / _CELLS)))
            self._digits = max(self._digits, 3)
        else:
            cells = span / self.increment
            # 0.3 / 0.1 之類的捨入誤差不可多出一格。
            nearest = round(cells)
            self.cells = nearest if math.isclose(cells, nearest, rel_tol=1e-9) else math.ceil(cells)
            self.cells = max(self.cells, 1)
            self._places = 11 - math.floor(math.log10(largest))
        if self.cells > _MAX_CELLS:
            raise ParameterError("間隔太小，格數過多", fix=f"加大間隔，讓格數不超過 {_MAX_CELLS}")

    def value(self, position: int) -> float:
        if position <= 0:
            return self.minimum
        if position >= self.cells:
            return self.maximum
        if self.logarithmic:
            raw = math.exp(math.log(self.minimum) + self._log_span * position / self.cells)
            return float(f"{raw:.{self._digits}g}")
        return self._clean(self.minimum + position * self.increment)

    def position(self, value: float) -> int:
        """最接近 ``value`` 的位置；超出範圍時是端點。"""
        value = self.clamp(value)
        if self.logarithmic:
            guess = (math.log(value) - math.log(self.minimum)) / self._log_span * self.cells
        else:
            guess = (value - self.minimum) / self.increment
        near = range(max(math.floor(guess) - 1, 0), min(math.ceil(guess) + 1, self.cells) + 1)
        return min(near, key=lambda p: abs(self.value(p) - value))

    def move(self, value: float, count: int) -> float:
        """以方向鍵移動 ``count`` 次後的值；保留使用者輸入的零頭。"""
        cells = count * self.key_cells
        if self.logarithmic:
            return self.value(self.position(value) + cells)
        return self.clamp(self._clean(self.clamp(value) + cells * self.increment))

    def clamp(self, value: float) -> float:
        return min(max(value, self.minimum), self.maximum)

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum

    def _clean(self, value: float) -> float:
        return round(value, self._places)  # 去除 0.30000000000000004 這類尾差


def _round_up(value: float) -> float:
    """不小於 ``value`` 的 1、2、5 乘以 10 的次方。"""
    exponent = math.floor(math.log10(value))
    for digit in (1, 2, 5):
        rounded = float(f"{digit}e{exponent}")
        if rounded >= value * (1 - 1e-9):
            return rounded
    return float(f"1e{exponent + 1}")


# --- 組成元件的零件 ---


class _FocusWheel:
    """取得焦點後才接受滾輪，捲動面板時才不會改到數值。"""

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _Text(QLabel):
    """單行純文字；放不下時以刪節號表示，全文在提示中。"""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.full = ""
        self.show_text(text)

    def show_text(self, text: str) -> None:
        self.full = visible(text).replace("\n", " ")
        self._fit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        mode = Qt.TextElideMode.ElideRight
        text = self.fontMetrics().elidedText(self.full, mode, self.width())
        if text != self.text():
            self.setText(text)
        tip = self.full if text != self.full else ""
        # 提示會自動判斷是否為 HTML，因此先跳脫。
        self.setToolTip(tip.replace("&", "&amp;").replace("<", "&lt;"))


class _Slider(_FocusWheel, QSlider):
    pass


class _Knob(_FocusWheel, QAbstractSlider):
    """旋鈕。向上或向右拖曳增加；按下時不跳到滑鼠的角度，數值才不會突然改變。"""

    def __init__(self) -> None:
        super().__init__()
        self.origin = 0.0  # 弧線由這個比例畫到目前位置
        self._last = QPointF()
        self._fraction = 0.0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(96, 96)

    def minimumSizeHint(self) -> QSize:
        return QSize(56, 56)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is not Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self._last = event.position()
        self._fraction = self.sliderPosition() / self.maximum()
        self.setSliderDown(True)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self.isSliderDown():
            event.ignore()
            return
        delta, self._last = event.position() - self._last, event.position()
        fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self._fraction += (delta.x() - delta.y()) / _KNOB_TRAVEL * (0.1 if fine else 1.0)
        self._fraction = min(max(self._fraction, 0.0), 1.0)
        self.setSliderPosition(round(self._fraction * self.maximum()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() is Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
        else:
            event.ignore()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        size = min(self.width(), self.height())
        width = max(size * 0.07, 4.0)
        center = QRectF(self.rect()).center()
        radius = size / 2 - width / 2 - 1

        def angle(fraction: float) -> float:  # 270 度的弧，缺口在下方；角度以逆時針為正
            return 225.0 - 270.0 * fraction

        def arc(start: float, stop: float, color: QColor) -> None:
            pen = QPen(color, width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            box = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
            painter.drawArc(
                box, round(angle(start) * 16), round((angle(stop) - angle(start)) * 16)
            )

        fraction = self.sliderPosition() / self.maximum()
        arc(0.0, 1.0, palette.color(QPalette.ColorRole.Mid))
        arc(self.origin, fraction, palette.color(QPalette.ColorRole.Highlight))

        body = radius - width
        focused = self.hasFocus()
        edge = QPalette.ColorRole.Highlight if focused else QPalette.ColorRole.Mid
        painter.setPen(QPen(palette.color(edge), 2 if focused else 1))
        painter.setBrush(palette.color(QPalette.ColorRole.Button))
        painter.drawEllipse(center, body, body)
        turn = math.radians(angle(fraction))
        direction = QPointF(math.cos(turn), -math.sin(turn))
        pen = QPen(palette.color(QPalette.ColorRole.ButtonText), max(width * 0.6, 2.0))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(center + direction * (body * 0.45), center + direction * (body * 0.85))


class _Toggle(QAbstractButton):
    """左右滑動外觀的開關。狀態同時以位置、顏色與文字表示。"""

    def __init__(self, on: str, off: str) -> None:
        super().__init__()
        self._texts = (off, on)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        height = max(metrics.height() + 8, 24)
        text = max(metrics.horizontalAdvance(t) for t in self._texts)
        return QSize(2 * height + 12 + text, height)

    def minimumSizeHint(self) -> QSize:
        return QSize(2 * self.sizeHint().height() + 32, self.sizeHint().height())

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette, on = self.palette(), self.isChecked()
        height = float(self.sizeHint().height()) - 4
        length = 1.9 * height
        gap = 8.0
        text = visible(self._texts[on])
        room = self.width() - length - gap - 4
        text = self.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(room))
        left = max((room - self.fontMetrics().horizontalAdvance(text)) / 2, 0.0) + 2
        track = QRectF(left, (self.height() - height) / 2, length, height)
        role = QPalette.ColorRole
        painter.setPen(QPen(palette.color(role.Text if self.hasFocus() else role.Mid), 1.5))
        painter.setBrush(palette.color(role.Highlight if on else role.Mid))
        painter.drawRoundedRect(track, height / 2, height / 2)
        x = track.right() - height / 2 if on else track.left() + height / 2
        painter.setPen(QPen(palette.color(role.Dark), 1))
        painter.setBrush(palette.color(role.Base))
        painter.drawEllipse(QPointF(x, track.center().y()), height / 2 - 3, height / 2 - 3)
        painter.setPen(palette.color(role.WindowText))
        rest = QRectF(track.right() + gap, 0, self.width() - track.right() - gap, self.height())
        painter.drawText(rest, Qt.AlignmentFlag.AlignVCenter, text)


class _Field(_FocusWheel, QAbstractSpinBox):
    """數值欄位。按 Enter 或離開欄位時才送出；沒有修改過就不送出，顯示的捨入不會改變數值。"""

    entered = Signal(float)
    rejected = Signal(str)
    edited = Signal()

    def __init__(self, scale: Scale) -> None:
        super().__init__()
        self._scale = scale
        self._value = scale.minimum
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        # 不用 QLineEdit.isModified：按 Enter 時 Qt 會先清除它，再發出 editingFinished。
        self.editing = False
        self.lineEdit().textEdited.connect(self._edit)
        self.editingFinished.connect(self._submit)

    def _edit(self) -> None:
        self.editing = True
        self.edited.emit()

    def show_value(self, value: float, *, force: bool = False) -> None:
        """更新顯示；使用者正在輸入時保留輸入中的文字。"""
        self._value = value
        if not self.editing or force:
            self._write(value)

    def preview(self, value: float) -> None:
        self._write(value)

    def _write(self, value: float) -> None:
        text = format_number(value)
        if text != self.lineEdit().text():
            self.lineEdit().setText(text)
        self.editing = False
        self.update()  # 上下按鈕是否可用

    def _parse(self) -> float | None:
        # 中文輸入法常輸入全形數字；NFKC 換成半形。
        text = unicodedata.normalize("NFKC", self.lineEdit().text()).strip().replace("−", "-")
        try:
            value = float(text) if "_" not in text else math.nan
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            self.rejected.emit("請輸入數值：")
            return None
        if not self._scale.contains(value):
            self.rejected.emit("超出範圍：")
            return None
        return value

    def _submit(self) -> None:
        if not self.editing:
            return
        value = self._parse()
        if value is not None:
            self.editing = False
            self.entered.emit(value)
        elif not self.hasFocus():
            self._write(self._value)  # 離開後不可留下沒有生效的數值

    def stepBy(self, steps: int) -> None:
        value = self._parse() if self.editing else self._value
        if value is not None:
            self.editing = False
            self.entered.emit(self._scale.move(value, steps))

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        flags = QAbstractSpinBox.StepEnabledFlag.StepNone
        if self.editing or self._value < self._scale.maximum:
            flags |= QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
        if self.editing or self._value > self._scale.minimum:
            flags |= QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self.editing:
            self._write(self._value)
            self.edited.emit()
        else:
            super().keyPressEvent(event)

    def sizeHint(self) -> QSize:
        width = self.fontMetrics().horizontalAdvance("-0.000000000") + 32
        return QSize(width, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(64, super().minimumSizeHint().height())


class _Combo(_FocusWheel, QComboBox):
    pass


# --- 元件 ---


class Control(QWidget):
    """輸入元件的共同介面。

    ``specs`` 列出可設定的屬性，和模組參數使用相同的規格，供屬性編輯與存檔使用。
    """

    changed = Signal(object)  # 使用者改變後的值

    type_id: ClassVar[str]
    label: ClassVar[str]
    specs: ClassVar[tuple[ParamSpec, ...]] = (
        ParamSpec("title", "標題", "", kind=ParamKind.TEXT),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        given = dict(properties or {})
        values = {}
        for spec in self.specs:
            values[spec.name] = spec.check(given.pop(spec.name, spec.default))
        if given:
            raise ParameterError(
                f"{self.label}沒有屬性「{'、'.join(map(str, given))}」",
                fix=f"可用的屬性：{'、'.join(values)}",
            )
        self.properties: Mapping[str, Any] = MappingProxyType(values)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(4)
        self._layout.addStretch(1)  # 空間較大時集中在中央，標題與說明才不會分散
        self.title_label = _Text(values["title"])
        self.title_label.setVisible(bool(values["title"]))
        self._layout.addWidget(self.title_label)

    def _name(self, *widgets: QWidget) -> None:
        for widget in widgets:
            widget.setAccessibleName(visible(self.properties["title"]) or self.label)

    @property
    def value(self) -> Any:
        """目前的值。"""
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        """由程式更新顯示，不發出 ``changed``。"""
        raise NotImplementedError


class _NumberControl(Control):
    """有範圍的數值：數值欄位、單位與範圍說明。

    ``set_value`` 收到範圍外的值時照實顯示並註明，不會改成範圍內的值。
    """

    specs = (
        *Control.specs,
        ParamSpec("unit", "單位", "", kind=ParamKind.TEXT, description="只用於顯示"),
        ParamSpec("minimum", "最小值", 0.0),
        ParamSpec("maximum", "最大值", 10.0),
        ParamSpec("step", "間隔", 0.0, minimum=0.0, description="0 表示自動"),
        ParamSpec(
            "scale", "刻度", "linear", ParamKind.CHOICE, choices={"linear": "線性", "log": "對數"}
        ),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        p = self.properties
        self.scale = Scale(p["minimum"], p["maximum"], p["step"], p["scale"] == "log")
        self._value = self.scale.clamp(0.0)
        self._problem = ""  # 最近一次輸入的問題，直到使用者再次操作
        self._build_body()

        self.field = _Field(self.scale)
        self.field.entered.connect(self._commit)
        self.field.rejected.connect(self._report)
        self.field.edited.connect(lambda: self._report(""))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.field, 4)
        if p["unit"]:
            unit = QLabel(visible(p["unit"]))
            unit.setTextFormat(Qt.TextFormat.PlainText)
            row.addWidget(unit)
        row.addStretch(1)
        self._layout.addLayout(row)
        self.message = _Text()
        self._layout.addWidget(self.message)
        self._layout.addStretch(1)
        self._name(self.field)
        self._show()

    def _build_body(self) -> None:
        """在數值欄位上方加入其他零件。"""

    @property
    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ParameterError(f"{self.label}不能顯示「{value}」", fix="改用有限的數值")
        self._value = value
        self._show()

    def _commit(self, value: float) -> None:
        different = value != self._value
        self._value, self._problem = value, ""
        self._show(force=True)
        if different:
            self.changed.emit(value)

    def _show(self, *, force: bool = False) -> None:
        self.field.show_value(self._value, force=force)
        self._show_message()

    def _report(self, problem: str) -> None:
        self._problem = problem
        self._show_message()

    def _show_message(self) -> None:
        problem = self._problem
        unit = f" {self.properties['unit']}" if self.properties["unit"] else ""
        low, high = format_number(self.scale.minimum), format_number(self.scale.maximum)
        limits = f"{low} 至 {high}{unit}"
        if not problem and not self.scale.contains(self._value):
            problem = "目前值超出 "
        if problem:
            text = problem + limits
        else:
            text = limits + ("（對數）" if self.scale.logarithmic else "")
        palette = QPalette()
        if problem:
            dark = palette.color(QPalette.ColorRole.Window).lightness() < 128
            color = QColor("#ff8a80" if dark else "#b3261e")
            palette.setColor(QPalette.ColorRole.WindowText, color)
        self.message.setPalette(palette)
        self.message.show_text(text)


class NumberInput(_NumberControl):
    type_id = "number"
    label = "數值輸入"


class _SlidingControl(_NumberControl):
    """可以拖曳的數值元件。"""

    specs = (
        *_NumberControl.specs,
        ParamSpec(
            "live",
            "拖曳時立即套用",
            True,
            kind=ParamKind.BOOLEAN,
            description="關閉時，放開滑鼠才套用",
        ),
    )
    slider: QAbstractSlider

    def _build_body(self) -> None:
        self.slider = self._make_slider()
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.setRange(0, self.scale.cells)
        self.slider.setSingleStep(self.scale.key_cells)
        self.slider.setPageStep(max(self.scale.cells // 10, self.scale.key_cells))
        self.slider.sliderPressed.connect(self._press)
        self.slider.sliderMoved.connect(self._drag)
        self.slider.sliderReleased.connect(self._release)
        self.slider.valueChanged.connect(self._slide)
        self._dragged = False
        self._name(self.slider)

    def _make_slider(self) -> QAbstractSlider:
        raise NotImplementedError

    def _press(self) -> None:
        self._dragged = False

    def _drag(self, position: int) -> None:
        self._dragged = True
        value = self.scale.value(position)
        if self.properties["live"]:
            self._commit(value)
        else:
            self.field.preview(value)
            self.message.show_text("放開後套用")

    def _release(self) -> None:
        # 拖曳途中被停用時 Qt 也會放開；這時不套用。
        if self._dragged and not self.properties["live"] and self.slider.isEnabled():
            self._commit(self.scale.value(self.slider.sliderPosition()))
        self._dragged = False
        self._show()

    def _slide(self, position: int) -> None:
        """方向鍵、滾輪或點選滑軌；拖曳由 ``_drag`` 處理。"""
        if not self.slider.isSliderDown():
            self._commit(self.scale.value(position))

    def _show(self, *, force: bool = False) -> None:
        if self.slider.isSliderDown():
            # 拖曳中不移動把手，也不蓋掉預覽；放開後再對齊目前值。
            if not self.properties["live"]:
                return
        else:
            with QSignalBlocker(self.slider):
                self.slider.setValue(self.scale.position(self._value))
            self.slider.update()
        super()._show(force=force)


class Slider(_SlidingControl):
    type_id = "slider"
    label = "滑桿"
    specs = (
        *_SlidingControl.specs,
        ParamSpec(
            "orientation",
            "方向",
            "horizontal",
            ParamKind.CHOICE,
            choices={"horizontal": "水平", "vertical": "垂直"},
        ),
    )

    def _make_slider(self) -> QAbstractSlider:
        vertical = self.properties["orientation"] == "vertical"
        slider = _Slider(Qt.Orientation.Vertical if vertical else Qt.Orientation.Horizontal)
        slider.setMinimumSize(*((24, 80) if vertical else (80, 24)))
        center = Qt.AlignmentFlag.AlignHCenter if vertical else Qt.AlignmentFlag(0)
        self._layout.addWidget(slider, _FILL if vertical else 0, center)
        return slider


class Knob(_SlidingControl):
    type_id = "knob"
    label = "旋鈕"

    def _make_slider(self) -> QAbstractSlider:
        knob = _Knob()
        knob.setToolTip("向上或向右拖曳增加；按住 Shift 可微調")
        if not self.scale.logarithmic:  # 範圍含正負時，弧線由 0 開始
            knob.origin = self.scale.position(0.0) / self.scale.cells
        self._layout.addWidget(knob, _FILL)
        return knob


class Button(Control):
    """按住時為真，放開後為假。停用、隱藏或失去焦點時也視為放開，不會停在按下的狀態。"""

    type_id = "button"
    label = "按鈕"
    specs = (*Control.specs, ParamSpec("text", "按鈕文字", "按住", kind=ParamKind.TEXT))

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        # 「&」在按鈕文字中表示快速鍵，寫兩次才會顯示。
        self.button = QPushButton(visible(self.properties["text"]).replace("&", "&&"))
        self.button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.button.pressed.connect(lambda: self._change(True))
        self.button.released.connect(lambda: self._change(False))
        self._layout.addWidget(self.button)
        self._layout.addStretch(1)
        self._value = False
        if self.properties["title"]:
            self._name(self.button)

    @property
    def value(self) -> bool:
        return self._value

    def set_value(self, value: bool) -> None:
        """沒有作用：按鈕的值只由使用者是否按住決定。"""

    def _change(self, value: bool) -> None:
        if value != self._value:
            self._value = value
            self.changed.emit(value)

    def hideEvent(self, event: QHideEvent) -> None:
        self.button.setDown(False)
        self._change(False)
        super().hideEvent(event)


class Switch(Control):
    """開或關，保持到下次切換。"""

    type_id = "switch"
    label = "開關"
    specs = (
        *Control.specs,
        ParamSpec("on_text", "開的文字", "開", kind=ParamKind.TEXT),
        ParamSpec("off_text", "關的文字", "關", kind=ParamKind.TEXT),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        self.button = _Toggle(self.properties["on_text"], self.properties["off_text"])
        # 只有使用者操作才發出 clicked。
        self.button.clicked.connect(lambda: self.changed.emit(self.value))
        self._layout.addWidget(self.button)
        self._layout.addStretch(1)
        self._name(self.button)

    @property
    def value(self) -> bool:
        return self.button.isChecked()

    def set_value(self, value: bool) -> None:
        self.button.setChecked(bool(value))


class Dropdown(Control):
    """由固定的選項中選一個；值是選項的值，不是顯示的文字。"""

    type_id = "dropdown"
    label = "下拉選單"
    specs = (
        *Control.specs,
        ParamSpec(
            "options",
            "選項",
            "1 = 選項一\n2 = 選項二",
            kind=ParamKind.TEXT,
            description="每行一個，寫成「值 = 顯示文字」；省略顯示文字時顯示值",
        ),
        ParamSpec(
            "value_type",
            "值的型別",
            "number",
            ParamKind.CHOICE,
            choices={"number": "數值", "text": "文字"},
        ),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        self._options = _parse_options(
            self.properties["options"], self.properties["value_type"] == "number"
        )
        self.box = _Combo()
        self.box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # 名稱很長時不撐大面板；展開後仍可看到全文。
        self.box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.box.setMinimumContentsLength(6)
        self.box.addItems([visible(text) for _, text in self._options])
        self.box.activated.connect(self._select)
        self._layout.addWidget(self.box)
        self._layout.addStretch(1)
        self._name(self.box)
        self._value = self._options[0][0]

    @property
    def value(self) -> float | str:
        return self._value

    def set_value(self, value: float | str) -> None:
        """顯示對應的選項；沒有對應的選項時不選取，並顯示目前值。"""
        self._value = value
        index = next((i for i, (v, _) in enumerate(self._options) if _same(v, value)), -1)
        shown = value if isinstance(value, str) else format_number(value)
        self.box.setPlaceholderText(visible(f"（目前值 {shown}）") if index < 0 else "")
        self.box.setCurrentIndex(index)

    def _select(self, index: int) -> None:
        value = self._options[index][0]
        if not _same(value, self._value):
            self._value = value
            self.changed.emit(value)


def _same(a: float | str, b: float | str) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return math.isclose(a, b, rel_tol=1e-9)  # 單位換算後可能有捨入誤差


def _parse_options(text: str, numeric: bool) -> list[tuple[float | str, str]]:
    options: list[tuple[float | str, str]] = []
    for line in filter(None, map(str.strip, text.splitlines())):
        key, _, shown = (part.strip() for part in line.partition("="))
        value: float | str = key
        if numeric:
            try:
                value = float(key)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                raise ParameterError(
                    f"選項「{line}」的值不是有效的數值",
                    fix="寫成「1.5 = 低速」，或把值的型別改為文字",
                )
        if any(_same(value, v) for v, _ in options) or any(
            (shown or key) == other for _, other in options
        ):
            raise ParameterError(f"選項「{line}」重複", fix="每個選項使用不同的值與顯示文字")
        options.append((value, shown or key))
    if not options:
        raise ParameterError("沒有任何選項", fix="至少填入一行，例如「1 = 低速」")
    return options


CONTROLS: Mapping[str, type[Control]] = MappingProxyType(
    {c.type_id: c for c in (Knob, Slider, Button, Switch, NumberInput, Dropdown)}
)
