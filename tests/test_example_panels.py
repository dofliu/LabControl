"""examples/ 的面板：自動載入，拖動滑桿後波形與儀表改變，並和精確解比對（M2 驗收）。"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from test_examples import motor, second_order
from test_main_window import WAIT, unlimited, wait_for

from labcontrol.apps.binding import SignalBinding
from labcontrol.apps.panelfile import dump_panel, load_panel
from labcontrol.engine.execution import RunState
from labcontrol.gui.controls import Control
from labcontrol.gui.main_window import MainWindow

FOLDER = Path(__file__).parents[1] / "examples"
PANELS = sorted(FOLDER.glob("*.lcpanel"))
LEFT = Qt.MouseButton.LeftButton


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.tabs.setCurrentWidget(window.panel)
    unlimited(window)
    yield window
    window.close()


def find(window, title):
    return next(
        x.item for x in window.panel.panel.items if x.item.properties["title"].startswith(title)
    )


def drag(qtbot, slider, share):
    """以滑鼠把滑桿拖到滑軌的 ``share`` 處，途中經過其他值。"""
    bar = slider.slider
    y, margin = bar.height() // 2, 8  # 把手寬度的一半
    start = margin + (bar.width() - 2 * margin) * bar.value() / bar.maximum()
    end = share * bar.width()
    qtbot.mousePress(bar, LEFT, pos=QPoint(round(start), y))
    assert bar.isSliderDown()
    for part in (0.5, 1):
        qtbot.mouseMove(bar, QPoint(round(start + part * (end - start)), y))
    qtbot.mouseRelease(bar, LEFT, pos=QPoint(round(end), y))


def run_past(qtbot, window, time):
    """執行到超過 ``time`` 後暫停，回傳停下的時刻。"""
    window.run_action.trigger()
    qtbot.waitUntil(lambda: window._execution.status.time > time, timeout=WAIT)
    window.pause_action.trigger()
    wait_for(qtbot, window, RunState.PAUSED)
    return window._execution.status.time


def curves(qtbot, window):
    """波形圖上所有曲線的資料（名稱 → 數值），以及時間。"""
    plotted, end = window.waveform, window._execution.status.time
    qtbot.waitUntil(lambda: plotted._history.time[-1] == end, timeout=WAIT)
    names = [plotted.legend.item(row, 0).text() for row in range(plotted.legend.rowCount())]
    values = {name: plotted._history.column(i).copy() for i, name in enumerate(names)}
    return plotted._history.time.copy(), values


def test_two_fields_have_a_panel():
    assert {path.stem for path in PANELS} == {"dc_motor_speed", "mass_spring_damper"}


@pytest.mark.parametrize("path", PANELS, ids=lambda p: p.stem)
def test_panel_loads_with_the_model_without_problems(window, path):
    window.open_file(path.with_suffix(".lcmodel"))
    items = window.panel.panel.items
    assert items and all(item.linked for item in items)
    assert "沒有發現問題" in window.messages.text
    # 元件下方的說明只有範圍，沒有單位或超出範圍等問題。
    assert {item.note.full for item in items} == {""}
    for item in items:
        if isinstance(item.item, Control):
            low, high = item.item.offered()
            assert low <= item.item.value <= high
    assert not window.panel.adjusted
    assert not window.panel.panel.modified
    places = [item.place for item in window.panel.panel.contents]
    assert not any(a.overlaps(b) for i, a in enumerate(places) for b in places[:i])
    # 標準排版，且名稱和模型相同。
    saved = load_panel(path)
    names = {node.id: node.name for node in window._opened.model.nodes}
    assert all(names[block] == name for block, name in saved.blocks.items())
    text = path.read_text(encoding="utf-8").splitlines()
    fresh = dump_panel(saved).splitlines()
    assert [x for x in text if "app_version" not in x] == [
        x for x in fresh if "app_version" not in x
    ]


def assert_displays_match(window, signals, blocks):
    """顯示元件和波形的最後一筆相同。``blocks`` 是「（模組識別碼，埠）→ 曲線名稱」。"""
    seen = 0
    for item in window.panel.panel.items:
        if isinstance(item.binding, SignalBinding):
            assert item.item.value == signals[blocks[item.binding.block_id, item.binding.port]][-1]
            seen += 1
    assert seen >= 2


def test_dragging_the_force_moves_the_mass_as_the_exact_solution(window, qtbot):
    window.open_file(FOLDER / "mass_spring_damper.lcmodel")
    window.endless_box.click()
    changed = run_past(qtbot, window, 1.0)  # 已過第一個峰值
    force = find(window, "步階力")
    assert force.value == 10
    drag(qtbot, force, 0.2)
    assert -20 < force.value < 0
    run_past(qtbot, window, max(changed + 1, 5.5))  # 也超過檔案設定的 5 秒

    t, y = curves(qtbot, window)
    # 兩次步階的疊加：0.5 秒時 10 N，拖動時再加上差值。
    wn, zeta = 10, 0.1
    first, first_speed = second_order(t - 0.5, wn, zeta)
    second, second_speed = second_order(t - changed, wn, zeta)
    more = force.value - 10
    np.testing.assert_allclose(
        y["滑車：位置"], (10 * first + more * second) / 100, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        y["滑車：速度"], (10 * first_speed + more * second_speed) / 100, rtol=0, atol=1e-6
    )
    assert y["滑車：位置"].max() > 0.15 and y["滑車：位置"].min() < -0.05  # 曲線確實改變方向
    qtbot.waitUntil(lambda: find(window, "位移").value == y["滑車：位置"][-1], timeout=WAIT)
    assert_displays_match(window, y, {("b12", "v"): "滑車：速度", ("b12", "x"): "滑車：位置"})
    # 動畫的滑車位置與箭頭也是同一時刻的值。
    assert find(window, "滑車")._value == {"x": y["滑車：位置"][-1], "f": force.value}


def test_dragging_the_target_changes_the_motor_speed_as_the_exact_solution(window, qtbot):
    window.open_file(FOLDER / "dc_motor_speed.lcmodel")
    window.endless_box.click()
    run_past(qtbot, window, 0.1)
    # 停在兩次取樣之間，新的目標由下一個取樣時刻起作用，精確解才沒有歧義。
    while round(window._execution.status.time * 1e4) % 10 != 5:
        before = window._execution.status.time
        window.step_action.trigger()
        qtbot.waitUntil(lambda b=before: window._execution.status.time > b, timeout=WAIT)
        wait_for(qtbot, window, RunState.PAUSED)
    changed = window._execution.status.time
    target = find(window, "目標轉速")
    assert target.value == pytest.approx(200)
    drag(qtbot, target, 0.25)
    assert 0 < target.value < 100
    run_past(qtbot, window, max(changed + 0.2, 0.65))  # 也超過檔案設定的 0.6 秒

    t, y = curves(qtbot, window)
    samples = {name: values[::10] for name, values in y.items()}
    np.testing.assert_allclose(t[::10], np.arange(len(t[::10])) * 1e-3, atol=1e-9)
    volts, current, speed = motor(
        "clamping",
        count=len(t[::10]),
        target=lambda k: target.value if k * 1e-3 > changed else 200,
    )
    np.testing.assert_allclose(samples["轉速"], speed, rtol=0, atol=200 * 1e-5)
    np.testing.assert_allclose(samples["電流"], current, rtol=0, atol=12 * 1e-5)
    np.testing.assert_allclose(samples["速度控制器"], volts, rtol=0, atol=24 * 1e-5)
    assert speed.max() > 180 and speed[-1] < 130
    qtbot.waitUntil(lambda: find(window, "轉速").value == y["轉速"][-1], timeout=WAIT)
    assert_displays_match(
        window, y, {("b3", "y"): "速度控制器", ("b9", "y"): "電流", ("b15", "y"): "轉速"}
    )
