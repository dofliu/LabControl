"""修改模組的名稱與參數：對話框、方塊圖與主視窗。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QPlainTextEdit
from test_diagram_undo import redo, undo
from test_wiring import (  # noqa: F401  view 與 window 是 fixture
    CLOCK,
    CTRL,
    EXAMPLES,
    GAIN,
    INTEGRATOR,
    LIBRARY,
    SCOPE,
    SUM,
    assert_in_step,
    build,
    click,
    finish,
    middle,
    move,
    press,
    release,
    send,
    view,
    window,
)

from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, ModelError, same_value
from labcontrol.core.modelfile import (
    SimulationSettings,
    dump_model,
    load_model,
    parse_model,
    save_model,
)
from labcontrol.core.units import Quantity
from labcontrol.gui.block_dialog import BlockDialog

CONSTANT, PID = "labcontrol.sources.constant", "labcontrol.control.pid"
FUNCTION = "labcontrol.custom.python_function"


@pytest.fixture
def answer(monkeypatch):
    """不顯示對話框，改為依序執行放入的動作。"""
    actions = []
    monkeypatch.setattr(BlockDialog, "exec", lambda dialog: actions.pop(0)(dialog))
    return actions


def fill(dialog, name, text, unit=None):
    """和使用者輸入相同，會發出 textEdited。"""
    for field, value in ((dialog.form.fields[name], text), (dialog.form.units.get(name), unit)):
        if value is not None:
            field.clear()
            field.insert(value)
    assert dialog.form.fields[name].text() == text


def change(name, text, unit=None):
    def act(dialog):
        fill(dialog, name, text, unit)
        dialog.accept()
        assert dialog.result() == BlockDialog.DialogCode.Accepted, dialog.message.text()

    return act


def opened(qtbot, model, block_id, adjusted=None, *, editable=True):
    """直接修改模型的對話框。"""

    def apply(name, params):
        model.configure(block_id, name, params)

    dialog = BlockDialog(model, block_id, apply if editable else None, adjusted)
    qtbot.addWidget(dialog)
    return dialog


# --- 模型 ---


def test_configure_changes_everything_or_nothing():
    model, a, b = build(GAIN, CLOCK)
    model.set_params(a, {"gain": Quantity(1, "ohm")})
    node, text = model.node(a), dump_model(model)
    assert not model.configure(a, node.name, {"gain": Quantity(1.0, "ohm")})
    assert model.node(a) is node
    for name, params in (
        (model.node(b).name, {"gain": 2}),  # 名稱重複
        ("新名稱", {"gain": "x"}),
        ("新名稱", {"other": 1}),
    ):
        with pytest.raises(LabControlError):
            model.configure(a, name, params)
        assert dump_model(model) == text
    assert model.configure(a, "新名稱", node.params)
    assert model.node(a) is node and node.name == "新名稱"
    assert model.configure(a, "新名稱", {"gain": Quantity(1, "V")})
    assert model.configure(a, "再改", {})  # 沒有列出的參數改用預設值
    assert dict(model.node(a).params) == {} and model.node(a).name == "再改"


@pytest.mark.parametrize("pair", [(True, 1), ([1], 1), ([1, 2], [1]), ("1", 1), ([True], [1])])
def test_values_of_different_kinds_are_changes(pair):
    assert not same_value(*pair) and same_value(pair[0], pair[0])
    assert same_value(np.array([1.0, 2.0]), [1, 2])


def test_a_crashing_plugin_is_reported(monkeypatch):
    model, a = build(GAIN)
    cls = type(model.node(a).block)
    monkeypatch.setattr(cls, "prepare", lambda self: 1 / 0)
    with pytest.raises(ModelError, match="ZeroDivisionError"):
        model.configure(a, "甲", {"gain": 2})
    assert dict(model.node(a).params) == {}


# --- 表單 ---


@pytest.mark.parametrize("cls", list(LIBRARY), ids=lambda cls: cls.spec.type_id)
def test_every_block_opens_and_applies_without_changing_the_model(cls, qtbot):
    model = Model(LIBRARY)
    block_id = model.add(cls.spec.type_id)
    node, text = model.node(block_id), dump_model(model)
    dialog = opened(qtbot, model, block_id)
    assert list(dialog.form.fields) == [spec.name for spec in cls.spec.params]
    dialog.accept()
    assert dialog.result() == BlockDialog.DialogCode.Accepted
    assert model.node(block_id) is node and dump_model(model) == text
    # 重新輸入畫面上的文字，寫入的值和預設值完全相同。
    for spec in cls.spec.params:
        dialog.form._start[spec.name] = None
    params = dialog.form.params()
    assert params.keys() == {spec.name for spec in cls.spec.params}
    rebuilt = cls("乙", params)
    for name, value in node.block.params.items():
        assert np.array_equal(rebuilt.params[name], value)


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.lcmodel")), ids=lambda p: p.stem)
def test_examples_keep_their_text(path, qtbot):
    model = load_model(path, LIBRARY).model
    text = dump_model(model)
    for node in model.nodes:
        opened(qtbot, model, node.id).accept()
        assert model.node(node.id) is node
    assert dump_model(model) == text


def test_units_ranges_and_errors_are_explained(qtbot):
    model = Model(LIBRARY)
    block_id = model.add("labcontrol.sources.pulse")
    dialog = opened(qtbot, model, block_id)
    hint = dialog.form.hints["period"]
    fill(dialog, "period", "100", "ms")
    assert hint.text().startswith("等於 0.1 s；大於")
    for text, unit, reason in (("-1", "ms", "超出範圍"), ("x", "", "不是數值"), ("1", "V", "單位")):
        fill(dialog, "period", text, unit)
        assert reason in hint.text() and "修正方式" in hint.text()
        color = hint.palette().windowText().color()
        assert color.red() > 2 * color.green()
        dialog.accept()
        assert dialog.result() != BlockDialog.DialogCode.Accepted
        assert reason in dialog.message.text()
        assert dict(model.node(block_id).params) == {}
    fill(dialog, "period", "２５０", "ms")
    assert hint.palette().windowText().color().red() < 100
    dialog.accept()
    # 只有改過的參數寫入模型，單位保留；計算用的值是 SI。
    assert dict(model.node(block_id).params) == {"period": Quantity(250, "ms")}
    assert model.node(block_id).block.params["period"] == 0.25
    again = opened(qtbot, model, block_id)
    assert (again.form.fields["period"].text(), again.form.units["period"].text()) == ("250", "ms")
    parsed = parse_model(dump_model(model), LIBRARY).model
    assert parsed.node(block_id).params == model.node(block_id).params


def test_value_without_a_specified_unit_is_converted_to_si(qtbot):
    model = Model(LIBRARY)
    block_id = model.add(CONSTANT)
    dialog = opened(qtbot, model, block_id)
    fill(dialog, "value", "[60, 120]", "rpm")
    assert "[6.28319, 12.5664]（SI 單位）" in dialog.form.hints["value"].text()
    dialog.accept()
    exact = 2 * np.pi * np.array([1, 2])
    assert np.allclose(model.node(block_id).block.params["value"], exact, rtol=1e-14)


def test_choices_booleans_and_code(qtbot):
    kinds = set()
    for cls in LIBRARY:
        model = Model(LIBRARY)
        block_id = model.add(cls.spec.type_id)
        dialog = opened(qtbot, model, block_id)
        for name, field in dialog.form.fields.items():
            if isinstance(field, QCheckBox):
                wanted = not field.isChecked()
                field.click()
            elif isinstance(field, QComboBox):
                field.setCurrentIndex(field.count() - 1)
                wanted = field.currentData()
            else:
                continue
            kinds.add(type(field))
            assert dialog.form._value(name) == wanted
    assert QComboBox in kinds
    model = Model(LIBRARY)
    block_id = model.add(FUNCTION)
    dialog = opened(qtbot, model, block_id)
    code = "def outputs(t, u, p):\n    return 2 * u[0]\n"
    assert isinstance(dialog.form.fields["code"], QPlainTextEdit)
    dialog.form.fields["code"].setPlainText(code)
    dialog.accept()
    assert dict(model.node(block_id).params) == {"code": code}
    assert model.pending_code == {block_id: code}  # 修改後的程式碼仍須看過才能執行


def test_parameters_that_limit_each_other_are_checked_together(qtbot):
    model, a = build(INTEGRATOR)
    dialog = opened(qtbot, model, a)
    box = dialog.form.fields["limit"]
    box.setCurrentIndex(box.findData("both"))
    fill(dialog, "lower", "5")
    dialog.accept()
    assert "下限" in dialog.message.text() and dict(model.node(a).params) == {}
    fill(dialog, "upper", "6")  # 對話框保持開啟，補上另一個就能套用
    dialog.accept()
    assert dict(model.node(a).params) == {"limit": "both", "lower": 5, "upper": 6}


def test_name_can_be_changed_and_must_be_unique(qtbot):
    model, a, b = build(GAIN, CLOCK)
    dialog = opened(qtbot, model, a)
    dialog.name_edit.setText(model.node(b).name)
    dialog.accept()
    assert "已經使用" in dialog.message.text()
    dialog.name_edit.setText("  <b>增益&</b> ")
    dialog.accept()
    assert model.node(a).name == "<b>增益&</b>"


def test_broken_blocks_can_be_repaired_or_at_least_renamed(qtbot):
    model, a = build(GAIN)
    model.set_params(a, {"gain": 12345})
    text = dump_model(model)
    bad = parse_model(text.replace("12345", '"abc"'), LIBRARY).model
    dialog = opened(qtbot, bad, a)
    assert dialog.form.fields["gain"].text() == "abc"
    assert "型別不符" in dialog.form.hints["gain"].text()
    dialog.accept()
    assert bad.node(a).problem is not None
    fill(dialog, "gain", "3")
    dialog.accept()
    assert bad.node(a).problem is None and bad.node(a).block.params["gain"] == 3.0

    extra = parse_model(text.replace('"gain": 12345', '"gain": 2, "old": 1'), LIBRARY).model
    dialog = opened(qtbot, extra, a)
    assert "old" in dialog.message.text() and "移除" in dialog.message.text()
    dialog.accept()
    assert extra.node(a).problem is None and dict(extra.node(a).params) == {"gain": 2}

    missing = parse_model(text.replace(GAIN, "other.gain"), LIBRARY).model
    dialog = opened(qtbot, missing, a)
    assert not dialog.form.fields and "不能修改參數" in dialog.message.text()
    dialog.name_edit.setText("改名")
    dialog.accept()
    node = missing.node(a)
    assert node.name == "改名" and dict(node.params) == {"gain": 12345} and node.problem


def test_file_values_the_field_cannot_show(qtbot):
    model, a = build(INTEGRATOR)
    model.set_params(a, {"limit": "both"})
    bad = parse_model(dump_model(model).replace('"both"', '"other"'), LIBRARY).model
    dialog = opened(qtbot, bad, a)
    assert "還沒有選擇" in dialog.form.hints["limit"].text()
    box = dialog.form.fields["limit"]
    box.setCurrentIndex(box.findData("upper"))
    dialog.accept()
    assert dict(bad.node(a).params) == {"limit": "upper"}


def fits(hint):
    return not hint.isVisible() or hint.height() >= hint.heightForWidth(hint.width())


def test_text_of_hints_is_never_cut_off(qtbot):
    model, a = build(PID)
    model.set_params(a, {"kp": 0.2, "limit": "both"})
    dialog = opened(qtbot, model, a, {"kp": 3.0})
    dialog.show()
    assert "操作面板目前調整為 3" in dialog.form.hints["kp"].text()
    for width in (520, 320):
        dialog.resize(width, 560)
        for text in ("abc", "1", "x"):
            fill(dialog, "kp", text)
            # 版面在負載高時較晚才更新，因此等到正確為止；一直不正確時仍會失敗。
            qtbot.waitUntil(lambda: all(map(fits, dialog.form.hints.values())), timeout=2000)


# --- 方塊圖 ---


def double_click(view, at):
    click(view, at)
    send(view, QEvent.Type.MouseButtonDblClick, at)
    release(view, at)


def test_mouse_keyboard_and_button_ask_to_edit_one_block(view, qtbot):
    model, a, b = build(CLOCK, GAIN)
    view.set_model(model)
    asked = []
    view.edit_requested.connect(asked.append)
    assert not view.modify_button.isEnabled()
    double_click(view, middle(view, b))
    assert asked == [b] and view.canvas.diagram.selection == [b]
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.mouseClick(view.modify_button, Qt.MouseButton.LeftButton)
    assert asked == [b] * 3
    view.canvas.diagram.select_all()
    assert not view.modify_button.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    double_click(view, view.canvas.mapFromScene(-60, -60))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    assert asked == [b] * 3
    view.set_model(None)
    double_click(view, middle_of(view))


def middle_of(view):
    return view.canvas.viewport().rect().center()


def test_editing_updates_ports_links_and_can_be_undone(view, qtbot, answer):
    model, a, b = build(CLOCK, SCOPE)
    model.set_params(b, {"inputs": 3})
    for i in (1, 2, 3):
        model.connect((a, "y"), (b, f"u{i}"))
    view.set_model(model)
    changed, original = [], dump_model(model)
    view.edited.connect(lambda: changed.append(1))
    height = view.canvas.diagram.blocks[b].body.height()
    answer += [change("inputs", "1"), lambda dialog: dialog.accept()]
    view.edit_block(b, {})
    after = dump_model(model)
    assert_in_step(view, model)
    assert [item.broken for item in view.canvas.diagram.links] == [False, True, True]
    assert view.canvas.diagram.blocks[b].body.height() < height
    assert view.canvas.diagram.selection == [b]
    assert f"修改「{model.node(b).name}」" in view.undo_button.toolTip()
    view.edit_block(b, {})  # 沒有改變就套用，不算一步
    assert len(changed) == 1
    view.canvas.diagram.clearSelection()
    undo(view, qtbot)
    assert dump_model(model) == original and view.canvas.diagram.selection[0] == b
    assert [item.broken for item in view.canvas.diagram.links] == [False] * 3
    assert not view.undo_button.isEnabled()
    redo(view, qtbot)
    assert dump_model(model) == after


def test_renaming_is_a_step(view, qtbot, answer):
    model, a = build(CLOCK)
    view.set_model(model)
    old = model.node(a).name

    def rename(dialog):
        dialog.name_edit.setText("計時")
        dialog.accept()

    answer.append(rename)
    view.edit_block(a, {})
    assert view.canvas.diagram.blocks[a]._name == "計時"
    assert f"改名「{old}」為「計時」" in view.undo_button.toolTip()
    undo(view, qtbot)
    assert view.canvas.diagram.blocks[a]._name == model.node(a).name == old
    assert view.canvas.diagram.selection == [a]


def test_running_model_can_only_be_viewed(view, qtbot, answer):
    model, a = build(GAIN)
    view.set_model(model)
    view.set_editable(False)

    def look(dialog):
        assert dialog.apply_button is None and not dialog.form.isEnabled()
        assert dialog.name_edit.isReadOnly() and "停止" in dialog.message.text()
        dialog.name_edit.setText("別的")
        dialog.accept()
        assert dialog.result() != BlockDialog.DialogCode.Accepted

    answer.append(look)
    text = dump_model(model)
    view.edit_block(a, {})
    assert not answer and dump_model(model) == text


def test_double_click_during_a_drag_does_not_edit(view, qtbot):
    model, a = build(GAIN)
    view.set_model(model)
    asked = []
    view.edit_requested.connect(asked.append)
    at = middle(view, a)
    press(view, at)
    move(view, at + QPoint(60, 60))
    assert view.canvas.diagram.moving
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    assert not asked
    release(view, at)


# --- 主視窗 ---


def loop(tmp_path, gain=2):
    """常數 → 增益 → 積分 → 示波器，輸出是 K·c·t。"""
    model, a, b, c, d = build(CONSTANT, GAIN, INTEGRATOR, SCOPE)
    model.set_params(b, {"gain": gain})
    model.connect((a, "y"), (b, "u"))
    model.connect((b, "y"), (c, "u"))
    model.connect((c, "y"), (d, "u1"))
    path = tmp_path / "loop.lcmodel"
    save_model(path, model, SimulationSettings(step="0.01", stop_time="1"))
    return path, a, b, c


def last(window):
    (record,) = window._execution.simulation.result.records
    return float(np.ravel(record.values)[-1])


def test_edited_parameters_are_used_by_the_simulation(window, qtbot, tmp_path, answer):
    path, a, b, _ = loop(tmp_path)
    assert window.open_file(path)
    finish(window, qtbot)
    assert last(window) == pytest.approx(2)
    answer += [change("value", "300", "ms"), change("gain", "-5")]
    double_click(window.diagram, middle(window.diagram, a))
    double_click(window.diagram, middle(window.diagram, b))
    finish(window, qtbot)
    assert last(window) == pytest.approx(-1.5)  # -5 × 0.3 × 1 s
    undo(window.diagram, qtbot)
    finish(window, qtbot)
    assert last(window) == pytest.approx(0.6)


def test_model_value_replaces_the_panel_adjustment(window, qtbot, tmp_path, answer):
    path, a, b, _ = loop(tmp_path)
    assert window.open_file(path)
    window._execution.tune(a, {"value": 4.0})
    window._execution.tune(b, {"gain": 3.0})
    window.panel._show_adjusted()

    def act(dialog):
        assert "操作面板目前調整為 3，" in dialog.form.hints["gain"].text()
        change("gain", "7")(dialog)

    answer.append(act)
    double_click(window.diagram, middle(window.diagram, b))
    assert [(i.block_id, i.current) for i in window.panel.adjusted] == [(a, 4.0)]
    assert "不再使用操作面板對「增益」的調整（3）" in window.messages.text
    assert [n.blocks for n in window.messages.notices if "不再使用" in n.text] == [(b,)]
    finish(window, qtbot)
    assert last(window) == pytest.approx(28)
    undo(window.diagram, qtbot)  # 回到模型的 2，不是先前調整的 3
    assert "不再使用" not in window.messages.text
    finish(window, qtbot)
    assert last(window) == pytest.approx(8)
    # 復原時，修改之後的調整也不再適用。
    redo(window.diagram, qtbot)
    window._execution.tune(b, {"gain": 9.0})
    window.panel._show_adjusted()
    undo(window.diagram, qtbot)
    finish(window, qtbot)
    assert last(window) == pytest.approx(8)


def test_adjustment_that_conflicts_with_the_new_value_is_dropped(window, qtbot, tmp_path, answer):
    path, a, b, c = loop(tmp_path)
    model = load_model(path, LIBRARY)
    model.model.set_params(c, {"limit": "both", "lower": -10, "upper": 10})
    save_model(path, model.model, model.settings)
    assert window.open_file(path)
    window._execution.tune(c, {"lower": 1.0})
    window.panel._show_adjusted()
    answer.append(change("upper", "0.5"))  # 模型中的下限 -10 仍小於 0.5，但調整後的 1 不是
    window._edit_block(c)
    assert not window.panel.adjusted and window.run_action.isEnabled()
    assert "對「下限」的調整（1）" in window.messages.text
    finish(window, qtbot)
    assert last(window) == pytest.approx(0.5)


def test_adjustment_waits_while_the_model_cannot_run(window, qtbot, tmp_path, answer):
    path, a, b, _ = loop(tmp_path)
    assert window.open_file(path)
    window._execution.tune(b, {"gain": 3.0})
    window.panel._show_adjusted()
    window.diagram.canvas.add_block(SUM)  # 輸入沒有連接，不能執行
    seen = []

    def look(dialog):
        seen.append(dialog.form.hints["gain"].text())

    answer.append(look)
    window._edit_block(b)
    assert "調整為 3" in seen[0]
    undo(window.diagram, qtbot)
    finish(window, qtbot)
    assert last(window) == pytest.approx(3)


def test_window_opens_a_real_dialog(window, qtbot, tmp_path):
    path, a, *_ = loop(tmp_path)
    assert window.open_file(path)

    focused = []

    def answer_dialog():
        dialog = QApplication.activeModalWidget()
        qtbot.waitUntil(dialog.isActiveWindow)  # 負載高時，定時器可能比視窗取得焦點更早觸發
        field = dialog.form.fields["value"]
        focused.append(field.hasFocus())
        qtbot.keyClick(field, Qt.Key.Key_A, CTRL)
        qtbot.keyClicks(field, "6")
        qtbot.keyClick(field, Qt.Key.Key_Return)
        dialog.reject()  # 沒有如預期關閉時，測試才不會一直等待

    QTimer.singleShot(50, answer_dialog)
    double_click(window.diagram, middle(window.diagram, a))
    assert window._opened.model.node(a).params["value"] == 6
    assert focused == [True]
