"""加入或修改面板元件：選擇元件、要綁定的參數或訊號，以及屬性。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.binding import (
    Binding,
    ParamBinding,
    ParamLink,
    SignalBinding,
    SignalsBinding,
    ValueKind,
    link_param,
    param_quantity,
)
from labcontrol.apps.paramtext import exact_number, parse_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.hierarchy import is_structure
from labcontrol.core.model import Model
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Temperature
from labcontrol.engine.execution import Execution
from labcontrol.gui.controls import CONTROLS, Button, Control, Dropdown, Slider, Switch
from labcontrol.gui.displays import DISPLAYS, Indicator, NumberDisplay
from labcontrol.gui.panel import BoundItem
from labcontrol.gui.panel_item import is_dark, round_up
from labcontrol.gui.property_form import PropertyForm
from labcontrol.gui.signal_rows import SignalRows

type Target = tuple[str, str | None]  # 模組的路徑與輸出；輸出為 None 時由元件種類決定

_NUMERIC = (ParamKind.REAL, ParamKind.INTEGER, ParamKind.ARRAY)
_TEXTUAL = (ParamKind.CHOICE, ParamKind.TEXT)
_RANGE = ("minimum", "maximum", "step", "options", "value_type")  # 換了物理量就沒有意義的屬性


def suggest_range(link: ParamLink) -> dict[str, float]:
    """依參數目前的值與上下限，建議元件的範圍與間隔。"""
    value, (low, high) = link.read(), link.limits
    size = round_up(2 * abs(value)) if value else 10.0
    if value < 0 or (high is not None and high <= 0):
        start, stop = -size, 0.0
    else:
        start, stop = 0.0, size
    start = start if low is None else max(start, low)
    stop = stop if high is None else min(stop, high)
    # 不包含端點的參數（例如必須大於 0），由範圍的千分之一開始。
    margin = (stop - start) / 1000
    if link.spec.exclusive_minimum and start == low:
        start += margin
    if link.spec.exclusive_maximum and stop == high:
        stop -= margin
    step = 1.0 if link.spec.kind is ParamKind.INTEGER else 0.0
    return {"minimum": start, "maximum": stop, "step": step}


class _ValueField(QWidget):
    """開或關對應的參數值：數值、文字，或參數的選項之一。"""

    def __init__(self, label: str) -> None:
        super().__init__()
        self._label = label
        self._spec: ParamSpec | None = None
        self.edit, self.box = QLineEdit(), QComboBox()
        for field in (self.edit, self.box):
            field.setAccessibleName(label)
        self._stack = QStackedLayout(self)
        self._stack.addWidget(self.edit)
        self._stack.addWidget(self.box)

    def set_param(self, spec: ParamSpec, position: int) -> None:
        """``position`` 是預設的值：0 為關，1 為開。"""
        self._spec = spec
        self.box.clear()
        for value, label in (spec.choices or {}).items():
            self.box.addItem(label, value)
        self.box.setCurrentIndex(min(position, self.box.count() - 1))
        self._stack.setCurrentIndex(1 if spec.choices else 0)
        self.edit.setText(str(position) if spec.kind in _NUMERIC else "")

    def load(self, value: float | str | None) -> None:
        """填入先前的值；不是參數的選項時留白，由使用者重新選擇。"""
        if self._spec.choices:
            self.box.setCurrentIndex(self.box.findData(value))
        elif value is not None:
            self.edit.setText(value if isinstance(value, str) else exact_number(value))

    def value(self) -> float | str | None:
        if self._spec.choices:
            return self.box.currentData()
        if self._spec.kind in _NUMERIC:
            return parse_number(self.edit.text(), self._label)
        return self.edit.text()


class ItemDialog(QDialog):
    """按「加入」或「套用」時檢查全部設定，有問題就說明並留在對話框中。

    指定 ``item`` 時由它目前的設定開始修改，元件本身不變。指定 ``target`` 時先選好這個模組與適合
    的元件。完成後 ``chosen`` 是 ``Panel.add``
    或 ``Panel.replace`` 所需的設定。
    """

    def __init__(
        self,
        execution: Execution,
        model: Model,
        parent: QWidget | None = None,
        item: BoundItem | None = None,
        target: Target | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("加入元件" if item is None else "修改元件")
        self.resize(460, 560)
        self._execution, self._model = execution, model
        self.chosen: tuple[str, dict[str, Any], Binding] | None = None

        self.type_box = QComboBox()
        for title, classes in (("輸入", CONTROLS), ("顯示", DISPLAYS)):
            for type_id, cls in classes.items():
                self.type_box.addItem(f"{title}：{cls.label}", type_id)
        self.block_box, self.target_box = QComboBox(), QComboBox()
        for box in (self.block_box, self.target_box):
            # 名稱很長時不撐大視窗。
            box.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            box.setMinimumContentsLength(16)
        self.indexes = (QSpinBox(), QSpinBox())
        for spin, name in zip(self.indexes, ("第 1 維的編號", "第 2 維的編號"), strict=True):
            spin.setMinimum(1)
            spin.setAccessibleName(name)
        element = QWidget()
        row = QHBoxLayout(element)
        row.setContentsMargins(0, 0, 0, 0)
        for spin in self.indexes:
            row.addWidget(spin)
        self.shape_label = QLabel()
        row.addWidget(self.shape_label, 1)
        self.unit_edit = QLineEdit()
        self.on_field, self.off_field = _ValueField("開的值"), _ValueField("關的值")

        self._target_label = QLabel()
        self._element = element
        self._rows = QFormLayout()
        self._rows.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._rows.addRow("元件", self.type_box)
        self._rows.addRow("模組", self.block_box)
        self._rows.addRow(self._target_label, self.target_box)
        self._rows.addRow("元素", element)
        self._rows.addRow("換算單位", self.unit_edit)
        self._rows.addRow("開的值", self.on_field)
        self._rows.addRow("關的值", self.off_field)
        self.signals = SignalRows(execution.simulation.plan, model)
        self._rows.addRow("訊號", self.signals)

        self._target: tuple[bool, str | None, str | None] | None = None  # 目前顯示的對象
        self._quantity: tuple[str | None, Temperature | None] | None = None  # None 表示不能換算
        self._shape: tuple[int, ...] = ()
        self._pair = False

        self.form = PropertyForm(())
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._scroll.setWidget(self.form)
        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        palette = self.message.palette()
        color = QColor("#ff8a80" if is_dark(palette) else "#b3261e")
        palette.setColor(QPalette.ColorRole.WindowText, color)
        self.message.setPalette(palette)
        buttons = QDialogButtonBox()
        self.add_button = buttons.addButton(
            "加入" if item is None else "套用", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(self._rows)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(self.message)
        layout.addWidget(buttons)

        self.type_box.currentIndexChanged.connect(self._change_type)
        self.block_box.currentIndexChanged.connect(self._change_block)
        self.target_box.currentIndexChanged.connect(self._change_target)
        self.unit_edit.textEdited.connect(self._suggest)
        for spin in self.indexes:
            spin.valueChanged.connect(self._suggest)
        # 使用者要的模組。換成另一種元件而暫時沒有它時選其他模組，換回來仍會選擇它。
        self._wanted = None if target is None else target[0]
        self.block_box.activated.connect(self._remember_block)
        if target is not None:
            self.type_box.setCurrentIndex(self.type_box.findData(self._suitable_type(*target)))
        self._change_type()
        if target is not None and target[1] is not None:
            self.target_box.setCurrentIndex(self.target_box.findData(target[1]))
        if item is not None:
            self._load(item)

    def _remember_block(self) -> None:
        self._wanted = self.block_box.currentData()

    def _suitable_type(self, block_id: str, port: str | None) -> str:
        """指定輸出時用來顯示它；否則先看模組有沒有可以調整的參數，沒有時顯示第一個輸出。"""
        block = self._model.find(block_id).block
        if port is None:
            for spec in block.spec.params:
                if spec.tunable:
                    if spec.kind is ParamKind.BOOLEAN:
                        return Switch.type_id
                    return (Slider if spec.kind in _NUMERIC else Dropdown).type_id
        port = port or block.output_ports[0].name
        kind = next(p.kind for p in block.output_ports if p.name == port)
        return (Indicator if kind is SignalKind.BOOLEAN else NumberDisplay).type_id

    def _load(self, item: BoundItem) -> None:
        """填入元件目前的設定；模型中已經沒有的對象留白，不代為改選其他對象。"""
        binding = item.binding
        if isinstance(binding, SignalsBinding):
            for name, one in binding.signals:
                self.signals.add(name, one)
            self.type_box.setCurrentIndex(self.type_box.findData(item.type_id))
            self._load_form(item)
            return
        target = binding.param if isinstance(binding, ParamBinding) else binding.port
        self.type_box.setCurrentIndex(self.type_box.findData(item.type_id))
        self.block_box.setCurrentIndex(self.block_box.findData(binding.block_id))
        self.target_box.setCurrentIndex(self.target_box.findData(target))
        if len(binding.element) == len(self._shape):
            for spin, value in zip(self.indexes, binding.element, strict=False):
                spin.setValue(value)
        if self._quantity is not None:
            self.unit_edit.setText(binding.unit or "")
        if self._pair:
            self.on_field.load(binding.on)
            self.off_field.load(binding.off)
        self._suggest()
        self._load_form(item)

    def _load_form(self, item: BoundItem) -> None:
        self.form.load(item.given)
        if not item.linked:
            self.message.setText(item.note.full)

    # --- 選擇 ---

    @property
    def _class(self) -> type:
        type_id = self.type_box.currentData()
        return CONTROLS.get(type_id) or DISPLAYS[type_id]

    @property
    def _is_control(self) -> bool:
        return issubclass(self._class, Control)

    @property
    def _is_boolean(self) -> bool:
        return issubclass(self._class, (Button, Switch))

    @property
    def _is_group(self) -> bool:
        """元件使用一組訊號，而不是單一的參數或輸出。"""
        return not self._is_control and self._class.binding_type is SignalsBinding

    def _targets(self) -> dict[str, tuple[str, list[tuple[str, str]]]]:
        """目前的元件可以使用的「模組識別碼 → 模組名稱與各參數或輸出的顯示文字、名稱」。"""
        targets: dict[str, tuple[str, list[tuple[str, str]]]] = {}
        # 依加入模型的順序；計畫的順序是計算順序，不好找。
        for path, name, node in self._model.walk():
            if is_structure(node.block):  # 展開後不存在，沒有參數與訊號可用
                continue
            plan = self._execution.simulation.plan
            if self._is_control:
                if plan.is_external(path):  # 參數在控制板上，不能調整
                    continue
                block = self._execution.simulation.block(path)
                found = [(p.label, p.name) for p in block.spec.params if self._accepts(p)]
            else:
                present = {signal.ref for signal in plan.signals}
                found = [
                    (port.label, port.name)
                    for port in node.block.output_ports
                    if (path, port.name) in present
                    and (port.kind is not SignalKind.ENUM or self._class.accepts_text)
                ]
            if found:
                targets[path] = (name, found)
        return targets

    def _accepts(self, spec: ParamSpec) -> bool:
        if not spec.tunable:
            return False
        if self._is_boolean:
            return True
        return spec.kind in _NUMERIC or (self._class is Dropdown and spec.kind in _TEXTUAL)

    def _change_type(self) -> None:
        old = self.form
        self.form = PropertyForm(self._class.specs)
        self.form.adopt(old)
        self._scroll.setWidget(self.form)  # 同時刪除舊的表單
        self._target_label.setText("參數" if self._is_control else "輸出")
        self._align_labels()
        for field in (self.block_box, self.target_box):
            self._rows.setRowVisible(field, not self._is_group)
        self._rows.setRowVisible(self.signals, self._is_group)
        if self._is_group:
            self._start_group()
            return
        self._available = self._targets()
        names = [(visible(name), block_id) for block_id, (name, _) in self._available.items()]
        self._refill(self.block_box, names, self._wanted)
        self.add_button.setEnabled(bool(self._available))
        self._change_block()

    def _start_group(self) -> None:
        """改為選擇一組訊號；單一對象的欄位保留內容，換回其他元件時仍可使用。"""
        for field in (self._element, self.unit_edit, self.on_field, self.off_field):
            self._rows.setRowVisible(field, False)
        self._target = None  # 換回其他元件時重新顯示欄位
        if not self.signals.rows and self.signals.options:
            self.signals.add()
        self.add_button.setEnabled(True)
        self.message.setText("")
        self.form.fill({"title": ""})

    def _align_labels(self) -> None:
        """上下兩組欄位對齊。"""
        labels = [
            rows.itemAt(i, QFormLayout.ItemRole.LabelRole).widget()
            for rows in (self._rows, self.form.layout_rows)
            for i in range(rows.rowCount())
        ]
        width = max(label.sizeHint().width() for label in labels)
        for label in labels:
            label.setMinimumWidth(width)

    @staticmethod
    def _refill(box: QComboBox, options: list[tuple[str, str]], wanted: str | None = None) -> None:
        """更換選項；依序選擇 ``wanted``、原本的選擇或第一個，原本留白時仍留白。"""
        blank, kept = box.count() > 0 and box.currentIndex() < 0, box.currentData()
        with QSignalBlocker(box):
            box.clear()
            for label, data in options:
                box.addItem(label, data)
            index = box.findData(wanted)
            index = box.findData(kept) if index < 0 else index
            box.setCurrentIndex(-1 if blank else max(index, 0))

    def _change_block(self) -> None:
        _, found = self._available.get(self.block_box.currentData(), ("", []))
        self._refill(self.target_box, [(visible(label), name) for label, name in found])
        self._change_target()

    def _change_target(self) -> None:
        """依參數或輸出，顯示需要填寫的欄位。"""
        self.message.setText("")
        if not self._available:
            what = "可調整的參數" if self._is_control else "輸出"
            self.message.setText(f"模型中沒有這種元件可以使用的{what}")
        block_id, name = self.block_box.currentData(), self.target_box.currentData()
        spec = None
        shape: tuple[int, ...] = ()
        unit, quantity = None, None
        if name is not None and self._is_control:
            block = self._execution.simulation.block(block_id)
            spec = next(p for p in block.spec.params if p.name == name)
            shape = np.shape(self._execution.params(block_id)[name])
            steps = self._execution.simulation.plan.steps
            step = next(step for step in steps if step.block_id == block_id)
            unit, temperature = param_quantity(step, spec)
            if spec.kind in (ParamKind.REAL, ParamKind.ARRAY):
                quantity = (unit, temperature)
        elif name is not None:
            signals = self._execution.simulation.plan.signals
            signal = next(s for s in signals if s.ref == (block_id, name))
            shape = signal.shape
            unit = signal.port.unit
            if signal.port.kind is SignalKind.NUMBER:
                quantity = (unit, signal.port.temperature)
        # 只換元件種類時全部保留；換成相同物理量的對象時，保留單位與範圍。
        target = (self._is_control, block_id, name)
        same = target == self._target and shape == self._shape
        if not same and (quantity is None or quantity != self._quantity):
            self.unit_edit.clear()
            self.form.release(_RANGE)
        self._target, self._quantity = target, quantity
        if not same:
            self._show_element(shape)
        self._rows.setRowVisible(self.unit_edit, quantity is not None)
        shown = f"（{unit}）" if unit not in (None, "1") else "（沒有指定單位）"
        self.unit_edit.setPlaceholderText(f"與模型相同{shown}")
        pair = self._is_boolean and spec is not None and spec.kind is not ParamKind.BOOLEAN
        for position, field in enumerate((self.off_field, self.on_field)):
            self._rows.setRowVisible(field, pair)
            if pair and not (same and self._pair):
                field.set_param(spec, position)
        self._pair = pair
        self._suggest()

    def _show_element(self, shape: tuple[int, ...]) -> None:
        self._shape = shape
        self._rows.setRowVisible(self._element, bool(shape))
        for spin, size in zip(self.indexes, (*shape, 0, 0), strict=False):
            spin.setVisible(size > 0)
            with QSignalBlocker(spin):
                spin.setMaximum(max(size, 1))
                spin.setValue(1)
        text = "第幾列、第幾欄" if len(shape) == 2 else "第幾個"
        self.shape_label.setText(f"{text}（共 {' × '.join(map(str, shape))}）")

    # --- 建議值 ---

    def _suggest(self) -> None:
        """填入標題與範圍的建議值；使用者改過的欄位不變。"""
        block, target = self.block_box.currentText(), self.target_box.currentText()
        element = f"({','.join(map(str, self._chosen_element()))})" if self._shape else ""
        values: dict[str, Any] = {"title": f"{block} {target}{element}" if target else ""}
        if self._is_control and target and not self._is_boolean:
            block_id = self.block_box.currentData()
            block_spec = self._execution.simulation.block(block_id).spec
            spec = next(p for p in block_spec.params if p.name == self.target_box.currentData())
            if spec.kind in _TEXTUAL:
                choices = (spec.choices or {}).items()
                current = self._execution.params(block_id)[spec.name]
                options = "\n".join(f"{key} = {label}" for key, label in choices)
                values |= {"value_type": "text", "options": options or current}
            else:
                default = {s.name: s.default for s in Dropdown.specs}
                values |= {"value_type": "number", "options": default["options"]}
                try:
                    values |= suggest_range(
                        link_param(self._execution, self._binding(), ValueKind.NUMBER)
                    )
                except LabControlError:
                    pass  # 單位還沒有寫對；按「加入」時會說明
        self.form.fill(values)

    # --- 完成 ---

    def _chosen_element(self) -> tuple[int, ...]:
        return tuple(spin.value() for spin in self.indexes[: len(self._shape)])

    def _binding(self) -> Binding:
        if self._is_group:
            return self.signals.binding()
        kind = ParamBinding if self._is_control else SignalBinding
        binding = kind(
            self.block_box.currentData(),
            self.target_box.currentData(),
            self.unit_edit.text().strip() or None,
            self._chosen_element(),
        )
        if self._pair:
            binding = replace(binding, on=self.on_field.value(), off=self.off_field.value())
        return binding

    def accept(self) -> None:
        if not self._is_group and self.target_box.currentData() is None:
            missing = "模組" if self.block_box.currentData() is None else self._target_label.text()
            self.message.setText(f"還沒有選擇{missing}")
            return
        try:
            chosen = (self.type_box.currentData(), self.form.values(), self._binding())
            trial = BoundItem(*chosen)
        except LabControlError as error:
            self.message.setText(visible(str(error)))
            return
        # 用真正的元件試著連結，檢查才會和加入之後相同；連結不會改變參數。
        trial.attach(self._execution)
        linked, note = trial.linked, trial.note.full
        trial.detach()
        trial.deleteLater()
        if not linked:
            self.message.setText(note)
            return
        self.chosen = chosen
        super().accept()
