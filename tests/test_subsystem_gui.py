"""主視窗開啟含有子系統的模型：顯示、檢查、執行，並在操作面板調整內層的參數。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_panel_view import add
from test_subsystem import LIBRARY, cascade, with_code

from labcontrol.core.model import PortRef
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.engine.compiler import compile_model
from labcontrol.gui.item_dialog import ItemDialog
from labcontrol.gui.main_window import MainWindow
from labcontrol.gui.signal_rows import SignalRows


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "a.lcmodel"
    save_model(path, cascade(), SimulationSettings("rk4", "0.01", "4"))
    return path


def test_inner_parameter_on_the_panel_changes_the_result(window, path, qtbot, monkeypatch):
    window.open_file(path)
    assert "4 個模組、3 條連線（含子系統內共 14 個模組）" in window.summary.text()
    assert "沒有發現問題" in window.messages.toPlainText()
    window.tabs.setCurrentWidget(window.panel)
    number = add(window.panel, monkeypatch, "number", "b3/b3", "gain").item
    assert number.value == 2.0
    number.field.selectAll()
    qtbot.keyClicks(number.field, "5")
    qtbot.keyClick(number.field, Qt.Key.Key_Return)
    assert number.value == 5.0
    window.run_action.trigger()
    qtbot.waitUntil(lambda: window._execution.status.time >= 4, timeout=20000)
    (record,) = window._execution.simulation.result.records
    t = record.time
    # 極點 −2 與 −5 串接：y = 3·(1 − (5e^(−2t) − 2e^(−5t))/3)
    exact = 3 * (1 - (5 * np.exp(-2 * t) - 2 * np.exp(-5 * t)) / 3)
    assert np.abs(record.series[0].values - exact).max() < 1e-7


def test_dialog_lists_inner_blocks_by_path(window, path, monkeypatch):
    window.open_file(path)
    window.tabs.setCurrentWidget(window.panel)
    seen = []

    def look(dialog):
        seen.append([dialog.block_box.itemText(i) for i in range(dialog.block_box.count())])
        return 0

    monkeypatch.setattr(ItemDialog, "exec", look)
    window.panel.add_button.click()
    assert "甲 › 增益" in seen[0] and "乙 › 增益" in seen[0]
    assert not {"甲", "乙"} & set(seen[0])


def test_diagram_shows_ports_and_keeps_the_inner_model_when_edited(window, path, qtbot):
    window.open_file(path)
    diagram = window.diagram.canvas.diagram
    diagram.configure("b2", "控制器", {})
    assert diagram.model.port_text(PortRef("b2", "b5")) == "實際"
    assert "沒有發現問題" in window.messages.toPlainText()
    assert window.save()
    model = load_model(path, LIBRARY).model
    assert model.node("b2").name == "控制器" and model.find("b2/b3").params["gain"] == 2.0


def test_problems_and_code_inside_are_shown(window, tmp_path):
    model, *_ = with_code()
    save_model(tmp_path / "b.lcmodel", model)
    window.open_file(tmp_path / "b.lcmodel")
    assert window._opened.model.pending_code

    broken = cascade()
    inner = broken.inner("b2")
    inner.disconnect(("b3", "u"))
    broken.set_inner("b2", inner)
    save_model(tmp_path / "c.lcmodel", broken)
    window.open_file(tmp_path / "c.lcmodel")
    assert "模組「甲 › 增益」的埠「u」：輸入沒有連接" in window.messages.toPlainText()


def test_adjustment_survives_other_edits_until_the_model_value_changes(
    window, path, qtbot, monkeypatch
):
    window.open_file(path)
    window.tabs.setCurrentWidget(window.panel)
    number = add(window.panel, monkeypatch, "number", "b3/b3", "gain").item
    number.field.selectAll()
    qtbot.keyClicks(number.field, "5")
    qtbot.keyClick(number.field, Qt.Key.Key_Return)
    diagram = window.diagram.canvas.diagram
    diagram.configure("b1", "設定", {"value": 4.0})
    assert window._execution.params("b3/b3")["gain"] == 5.0

    inner = diagram.model.inner("b3")
    inner.set_params("b3", {"gain": 7.0})
    diagram.model.set_inner("b3", inner)
    diagram.configure("b1", "設定", {"value": 6.0})  # 觸發重新檢查
    assert window._execution.params("b3/b3")["gain"] == 7.0


def test_animation_signals_are_listed_by_path(path, qtbot):
    model = load_model(path, LIBRARY).model
    rows = SignalRows(compile_model(model), model)
    qtbot.addWidget(rows)
    texts = [text for text, _ in rows.options]
    assert texts[:2] == ["設定 輸出", "甲 › 誤差 輸出"] and len(texts) == 7
