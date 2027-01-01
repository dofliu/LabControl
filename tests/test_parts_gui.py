"""元件規格庫的介面：以滑鼠與鍵盤搜尋、查看來源、套用與復原，和手算及存檔的文字比對。"""

import json
import math
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from test_panel_view import add
from test_subsystem_view import put
from test_update_block_gui import window  # noqa: F401
from test_wiring import click, middle

from labcontrol.apps.levels import group
from labcontrol.apps.partlibrary import (
    Basis,
    PartLibrary,
    PartValue,
    Source,
    Tolerance,
    default_folder,
    new_part,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.units import Quantity
from labcontrol.gui.parts_dialog import PartsDialog

ROOT = Path(__file__).parents[1]
REGISTRY = load_library()
SERVO, RESISTOR = "labcontrol.actuators.position_servo", "labcontrol.electrical.resistor"
SLOW, FAST = "SG90 舵機（4.8 V）", "500 deg/s"
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def dialogs(monkeypatch):
    """依序處理開啟的對話框；結束時必須全部用完。"""
    actions = []

    def run(dialog):
        dialog.show()
        actions.pop(0)(dialog)

    monkeypatch.setattr(PartsDialog, "exec", run)
    yield actions
    assert actions == []


@pytest.fixture
def servo(window):  # noqa: F811
    """開啟 SG90 的範例，並以滑鼠選取舵機。"""
    assert window.open_file(ROOT / "examples" / "sg90_steps.lcmodel")
    window.show()
    window.views.setCurrentWidget(window.diagram)
    return select(window)


def select(window, type_id=SERVO):  # noqa: F811
    diagram = window.diagram.canvas.diagram
    block = next(n.id for n in diagram.model.nodes if n.type_id == type_id)
    click(window.diagram, middle(window.diagram, block))
    assert diagram.selection == [block]
    return diagram.levels.full_id(block)


def names(dialog):
    return [dialog.list.topLevelItem(i).text(0) for i in range(dialog.list.topLevelItemCount())]


def table(dialog):
    """參數名稱 → 其餘各欄的文字。"""
    rows = [dialog.values.topLevelItem(i) for i in range(dialog.values.topLevelItemCount())]
    return {row.text(0): [row.text(c) for c in range(1, 6)] for row in rows}


def choose(dialog, name):
    (item,) = dialog.list.findItems(name, Qt.MatchFlag.MatchExactly)
    dialog.list.setCurrentItem(item)


def mine(type_id, name, values, sources=None, **extra):
    """在使用者的資料夾加入元件。"""
    library = PartLibrary(default_folder(), REGISTRY)
    return library.add(new_part(REGISTRY, name, type_id, values, sources or {}, **extra))


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("LABCONTROL_PARTS", str(tmp_path / "元件"))
    return tmp_path / "元件"


def test_search_apply_and_undo_with_mouse_and_keyboard(
    window,  # noqa: F811
    servo,
    dialogs,
    qtbot,
    monkeypatch,
):
    model = window._opened.model
    before, old, links = window._model_text(), dict(model.find(servo).params), model.connections
    add(window.panel, monkeypatch, "slider", servo, "max_speed", lower=1, upper=20)
    panel = window.panel.panel.contents

    def act(dialog):
        assert dialog.fitting_box.isChecked() and len(names(dialog)) == 2
        qtbot.keyClicks(dialog.search_box, "sg90 zzz")
        assert names(dialog) == [] and "沒有符合" in dialog.about.text()
        assert table(dialog) == {} and dialog.evidence.toPlainText() == ""
        assert not dialog.apply_button.isEnabled()
        dialog.search_box.clear()
        (name,) = [n for n in names(dialog) if n != SLOW]
        dialog.search_box.insert("ＡＫＩＺＵＫＩ")  # 全形也可以
        assert names(dialog) == [name]
        reads = []
        dialog.reload_button.clicked.connect(lambda: reads.append(1))
        qtbot.keyClick(dialog.search_box, Qt.Key.Key_Return)
        assert reads == []
        assert dialog.isVisible() and window._model_text() == before  # Enter 不會直接套用
        rows = table(dialog)
        assert rows["速度上限"] == ["600 deg/s", FAST, "沒有資料", "典型值", "改變"]
        assert rows["更新週期"][1:] == ["沒有資料", "", "", "不變"]
        item = dialog.values.findItems("速度上限", Qt.MatchFlag.MatchExactly)[0]
        dialog.values.scrollToItem(item)
        rect = dialog.values.visualItemRect(item)
        qtbot.mouseClick(dialog.values.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        text = dialog.evidence.toPlainText()
        assert "原文：" in text and "0.12 s/60 degree" in text
        assert "備註：60° / 0.12 s = 500°/s" in text
        assert "https://akizukidenshi.com/" in text and "2027-01-01 查閱" in text
        assert "4 個沒有資料" in dialog.message.text()
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        assert dialog.result() == dialog.DialogCode.Accepted

    dialogs.append(act)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    qtbot.keyClick(window.diagram.canvas, Qt.Key.Key_K, CTRL)
    assert dialogs == []
    model = window._opened.model
    after = dict(model.find(servo).params)
    assert after["max_speed"] == Quantity(500, "deg/s") and after["dead_band"].value == 1
    assert after["stall_torque"] == Quantity(1.8, "kgf*cm")
    changed = {k for k in after if after[k] != old.get(k)}
    assert changed == {"max_speed", "dead_band", "stall_torque"}
    assert model.connections == links
    assert window.panel.panel.contents == panel
    assert window._execution.params(servo)["max_speed"] == pytest.approx(math.radians(500))
    notice = window.diagram.canvas.notice.text()
    assert "個參數套用到「" in notice and "4 個沒有資料" in notice
    applied = window._model_text()
    qtbot.keyClick(window.diagram.canvas, Qt.Key.Key_Z, CTRL)  # 合成一步
    assert window._model_text() == before
    qtbot.keyClick(window.diagram.canvas, Qt.Key.Key_Y, CTRL)
    assert window._model_text() == applied


def test_applying_the_same_part_again_changes_nothing(window, servo, dialogs):  # noqa: F811
    def first(dialog):
        choose(dialog, SLOW)
        assert table(dialog)["速度上限"][4] == "相同"
        dialog.apply_button.click()

    def second(dialog):
        choose(dialog, SLOW)
        assert {row[4] for row in table(dialog).values()} == {"相同", "不變"}
        assert "都和模型相同" in dialog.message.text()
        assert not dialog.apply_button.isEnabled()
        dialog.reject()

    dialogs += [first, second]
    window.parts_action.trigger()
    window.parts_action.trigger()


def test_values_in_other_units_are_converted_for_comparison(window, servo, dialogs):  # noqa: F811
    canvas = window.diagram.canvas
    params = dict(window._opened.model.find(servo).params)
    canvas.update_block(servo, {**params, "max_speed": 10.0, "period": 0.02})
    text = window._model_text()

    def act(dialog):
        choose(dialog, SLOW)
        rows = table(dialog)
        # 10 rad/s = 572.958 deg/s；0.02 s 和 20 ms 相同，不改寫
        assert rows["速度上限"][0] == "572.958 deg/s（10 rad/s）" and rows["速度上限"][4] == "改變"
        assert rows["更新週期"][0] == "20 ms（0.02 s）" and rows["更新週期"][4] == "相同"
        dialog.apply_button.click()

    dialogs.append(act)
    window.parts_action.trigger()
    params = window._opened.model.find(servo).params
    assert params["period"] == 0.02 and params["max_speed"] == Quantity(600, "deg/s")
    assert window._model_text() != text


def test_panel_adjustment_gives_way_to_the_part(window, servo, dialogs):  # noqa: F811
    """模型的值和元件相同、只有面板調整過時，也須改用元件的值；沒有資料的參數保留調整。"""
    part = mine(SERVO, "量測的舵機", {"max_speed": PartValue(Quantity(600, "deg/s"))})
    window._execution.tune(servo, {"max_speed": 3.0, "dead_band": 5e-6})
    window.panel._show_adjusted()
    before = window._model_text()

    def act(dialog):
        choose(dialog, part.name)
        row = table(dialog)["速度上限"]
        assert row[0] == "600 deg/s，面板調整為 3 rad/s" and row[4] == "改變"
        assert row[3] == "典型值，沒有來源"
        assert "面板調整為 5e-06 s" in table(dialog)["死區"][0]
        assert table(dialog)["死區"][4] == "不變"
        assert "操作面板對「速度上限」的調整" in dialog.message.text()
        assert "改變 1 個參數" in dialog.message.text()
        dialog.apply_button.click()

    dialogs.append(act)
    window.parts_action.trigger()
    assert window._model_text() == before
    used = window._execution.params(servo)
    assert used["max_speed"] == pytest.approx(math.radians(600))
    assert used["dead_band"] == 5e-6
    assert [i.spec.name for i in window.panel.adjusted] == ["dead_band"]
    assert window._designed == ("", frozenset())


def test_values_equal_to_the_defaults_are_written(window, dialogs):  # noqa: F811
    """新加入的模組沒有寫出參數；套用後寫入，才不會隨預設值改變。名稱中的 & 照樣顯示。"""
    part = mine(SERVO, "半圈", {"lower": PartValue(Quantity(-90, "deg"))})
    window.new_action.trigger()
    window.show()
    window.views.setCurrentWidget(window.diagram)
    block = put(window.diagram, SERVO)
    window.diagram.canvas.diagram.configure(block, "A&B", {})
    assert select(window) == block

    def act(dialog):
        choose(dialog, part.name)
        assert dialog.apply_button.text() == "套用到「A&&B」"
        assert table(dialog)["角度下限"][4] == "相同" and "寫入模型" in dialog.message.text()
        dialog.apply_button.click()

    dialogs.append(act)
    window.parts_action.trigger()
    assert window._opened.model.node(block).params == {"lower": Quantity(-90, "deg")}


def test_not_opened_while_dragging(window, servo, dialogs, qtbot):  # noqa: F811
    view = window.diagram
    start = middle(view, servo)
    viewport, left = view.canvas.viewport(), Qt.MouseButton.LeftButton
    qtbot.mousePress(viewport, left, pos=start)
    qtbot.mouseMove(viewport, start + QPoint(60, 40))
    assert view.canvas.diagram.moving
    window.parts_action.trigger()  # 沒有開啟對話框，否則 dialogs 是空的而失敗
    qtbot.mouseRelease(viewport, left, pos=start + QPoint(60, 40))


def test_rejected_part_keeps_the_dialog_open(window, servo, dialogs):  # noqa: F811
    part = mine(SERVO, "不合的舵機", {"pulse_low": PartValue(Quantity(50, "ms"))})
    before = window._model_text()

    def act(dialog):
        choose(dialog, part.name)
        dialog.apply_button.click()
        assert dialog.isVisible() and "修正方式" in dialog.message.text()
        assert window._model_text() == before
        dialog.reject()

    dialogs.append(act)
    window.parts_action.trigger()
    assert window._model_text() == before


def test_block_inside_a_subsystem(window, servo, dialogs, tmp_path):  # noqa: F811
    model = load_model(ROOT / "examples" / "sg90_steps.lcmodel", REGISTRY).model
    outer = group(model, [servo])
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SimulationSettings("rk4", "0.001", "1"))
    assert window.open_file(path)
    window.views.setCurrentWidget(window.diagram)
    before = window._model_text()
    window.diagram.canvas.diagram.open_level((outer,))
    inner = select(window)
    assert inner.startswith(f"{outer}/")

    def act(dialog):
        dialog.list.setCurrentItem(dialog.list.topLevelItem(1))
        assert names(dialog)[1] != SLOW
        dialog.apply_button.click()

    dialogs.append(act)
    window.parts_action.trigger()
    assert window._opened.model.find(inner).params["max_speed"] == Quantity(500, "deg/s")
    assert window.diagram.canvas.diagram.path == (outer,)
    window.diagram.canvas.undo()
    assert window._model_text() == before


def test_reasons_when_nothing_can_be_applied(window, dialogs, qtbot):  # noqa: F811
    def browse(dialog):
        assert dialog.fitting_box.isHidden() and len(names(dialog)) == 2
        assert {row[0] for row in table(dialog).values()} == {"—"}
        assert "選取一個模組" in dialog.message.text() and not dialog.apply_button.isEnabled()
        dialog.accept()  # 不能套用時不作用
        assert dialog.isVisible()
        dialog.reject()

    dialogs.append(browse)
    window.parts_action.trigger()  # 還沒有開啟模型
    window.new_action.trigger()
    window.show()
    window.views.setCurrentWidget(window.diagram)
    put(window.diagram, SERVO)
    put(window.diagram, RESISTOR)

    def several(dialog):
        assert "一次只能套用到一個" in dialog.message.text()
        dialog.reject()

    window.diagram.canvas.diagram.select_all()
    dialogs.append(several)
    window.parts_action.trigger()

    def other(dialog):
        assert names(dialog) == [] and "不一定有「電阻」" in dialog.about.text()
        dialog.fitting_box.click()
        assert len(names(dialog)) == 2
        assert "不能套用" in dialog.message.text() and not dialog.apply_button.isEnabled()
        dialog.reject()

    select(window, RESISTOR)
    dialogs.append(other)
    menu = window.diagram.canvas.context_menu()
    (entry,) = [a for a in menu.actions() if a.text() == "元件規格…"]
    assert entry.isEnabled()
    entry.trigger()


def test_running_model_can_only_be_viewed(window, servo, dialogs):  # noqa: F811
    def act(dialog):
        assert len(names(dialog)) == 2 and table(dialog)["速度上限"][0] == "600 deg/s"
        assert "須先停止" in dialog.message.text() and not dialog.apply_button.isEnabled()
        dialog.reject()

    dialogs.append(act)
    window.diagram.set_editable(False)
    window.parts_action.trigger()
    window.diagram.set_editable(True)


def test_reload_and_files_from_other_people(window, servo, dialogs, folder):  # noqa: F811
    sheet = {"表": Source("<b>量測</b>", "", date(2027, 1, 1))}
    limit = PartValue(
        Quantity(100, "deg/s"), Basis.NOMINAL, "表", Tolerance(10, 20), "5 V", "<i>x</i>"
    )

    def act(dialog):
        assert len(names(dialog)) == 2 and dialog.problems.isHidden()
        choose(dialog, SLOW)
        mine(SERVO, "<b>A&B</b>", {"max_speed": limit}, sheet, description="第一行")
        (folder / "x.lcpart").write_text("{", encoding="utf-8")
        dialog.reload_button.click()
        assert dialog.part.name == SLOW  # 重新讀取後保留選取
        assert "x.lcpart" in dialog.problems.text()
        choose(dialog, "<b>A&B</b>")
        assert dialog.list.currentItem().text(1) == "自己"
        assert "&lt;b&gt;" in dialog.list.currentItem().toolTip(0)
        assert table(dialog)["速度上限"][1:4] == ["100 deg/s", "−10／+20%", "標稱值"]
        item = dialog.values.findItems("速度上限", Qt.MatchFlag.MatchExactly)[0]
        dialog.values.setCurrentItem(item)
        text = dialog.evidence.toPlainText()
        # 90 與 120 deg/s
        assert "即 1.5708 rad/s 到 2.0944 rad/s" in text and "條件：5 V" in text
        assert "原文：<i>x</i>" in text and "網址" not in text
        dialog.reject()

    dialogs.append(act)
    window.parts_action.trigger()
    assert json.loads(next(folder.glob("[!x]*.lcpart")).read_text("utf-8"))["name"] == "<b>A&B</b>"
