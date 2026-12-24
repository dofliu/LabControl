"""波形圖：顯示的資料、時間視窗、暫停檢視、游標、單位與圖例。"""

import math
import time as clock

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, Qt

from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block
from labcontrol.core.model import Model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, PortSpec
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation
from labcontrol.gui import waveform
from labcontrol.gui.waveform import MAX_CURVES, WINDOWS, History, Waveform, outline

SCOPE = "labcontrol.output.scope"
NO_GAPS = np.array([], dtype=int)


class Volts(Block):
    """有單位的訊號，用來檢查軸與圖例。"""

    spec = BlockSpec(
        "test.volts",
        "電壓源",
        "測試",
        "說明",
        outputs=(PortSpec("a", "甲", unit="V"), PortSpec("b", "乙", unit="A")),
    )

    def outputs(self, t, u, xc, xd):
        return (2.0 * t, 5.0)


class Mode(Block):
    spec = BlockSpec(
        "test.mode",
        "模式源",
        "測試",
        "說明",
        outputs=(
            PortSpec(
                "m", "模式", kind=SignalKind.ENUM, enum=EnumSpec("模式", {0: "手動", 1: "自動"})
            ),
        ),
    )

    def outputs(self, t, u, xc, xd):
        return (int(t >= 0.5),)


def simulate(sources, step="0.01", **scope):
    """``sources`` 的每一項是（類型代號, 參數, 要接的輸出）。"""
    registry = load_library()
    registry.register([Volts, Mode], "測試")
    model = Model(registry)
    ports = []
    for i, (type_id, params, outputs) in enumerate(sources):
        node = model.add(type_id, f"源{i + 1}", params)
        ports += [(node, port) for port in outputs]
    target = model.add(SCOPE, "示波器", {"inputs": len(ports), **scope})
    for i, port in enumerate(ports, 1):
        model.connect(port, (target, f"u{i}"))
    return Simulation(compile_model(model), step, "rk4")


CLOCK = ("labcontrol.sources.clock", {}, ["y"])
SINE = ("labcontrol.sources.sine", {}, ["y"])


@pytest.fixture
def view(qtbot):
    widget = Waveform()
    qtbot.addWidget(widget)
    widget.resize(800, 600)
    widget.show()
    return widget


def drawn(view, index=0):
    return view._curves[index].getData()


def x_range(view):
    return view.plot.getPlotItem().getViewBox().viewRange()[0]


def text(view, row, column):
    return view.legend.item(row, column).text()


def left_label(view):
    return view.plot.getPlotItem().getAxis("left").labelText


# --- 要畫的點 ---


def test_few_points_are_drawn_as_recorded():
    time = np.arange(10.0)
    x, y = outline(time, time**2, NO_GAPS, 0, 9, 100, False)
    np.testing.assert_array_equal(x, time)
    np.testing.assert_array_equal(y, time**2)


def test_visible_part_keeps_one_neighbour_on_each_side():
    time = np.arange(10.0)
    assert outline(time, time, NO_GAPS, 3.5, 5.5, 100, False)[0].tolist() == [3, 4, 5, 6]
    # 視窗落在兩筆之間時，仍要看得到連線。
    assert outline(time, time, NO_GAPS, 3.2, 3.4, 100, False)[0].tolist() == [3, 4]


def test_held_values_are_drawn_as_steps():
    x, y = outline(np.array([0.0, 1, 2]), np.array([5.0, 7, 6]), NO_GAPS, 0, 2, 100, True)
    assert list(zip(x, y, strict=True)) == [(0, 5), (1, 5), (1, 7), (2, 7), (2, 6)]


def test_infinite_values_and_gaps_break_the_line():
    values = np.array([1.0, np.inf, 3, 4, np.nan])
    x, y = outline(np.arange(5.0), values, np.array([3]), 0, 4, 100, False)
    np.testing.assert_array_equal(x, [0, 1, 2, 2, 3, 4])
    np.testing.assert_array_equal(y, [1, np.nan, 3, np.nan, 4, np.nan])


def test_reduction_matches_a_direct_search_in_every_interval():
    # 疏密不一的時間，和逐段以迴圈計算的結果比對。
    rng = np.random.default_rng(1)
    time = np.sort(np.concatenate([rng.uniform(0, 1, 5000), rng.uniform(1, 10, 300)]))
    values = rng.normal(size=len(time))
    low, high, buckets = 0.5, 6.0, 50
    x, y = outline(time, values, NO_GAPS, low, high, buckets, False)
    assert len(x) <= 4 * (buckets + 3)
    assert np.all(np.diff(x) >= 0)
    edges = np.linspace(low, high, buckets + 1)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        inside = values[(time >= a) & (time < b)]
        mine = y[(x >= a) & (x < b)]
        assert len(mine) == (4 if len(inside) else 0)
        if len(inside):
            assert mine.tolist() == [inside[0], inside.min(), inside.max(), inside[-1]]


def test_reduction_keeps_spikes_and_gaps():
    time = np.arange(100_000) * 1e-3
    values = np.zeros(len(time))
    values[54_321] = 9.0
    x, y = outline(time, values, np.array([70_123]), 0, 100, 200, False)
    assert np.nanmax(y) == 9.0
    assert abs(x[np.nanargmax(y)] - 54.321) <= 0.5
    (broken,) = np.flatnonzero(np.isnan(y))
    assert (x[broken], x[broken + 1]) == (time[70_122], time[70_123])


def test_history_matches_a_plain_list():
    rng = np.random.default_rng(2)
    history, rows, gaps, total = History(1, 3000), [], set(), 0
    for _ in range(300):
        count = int(rng.integers(0, 200)) if rng.random() < 0.97 else 5000
        time = np.arange(total, total + count, dtype=float)
        gap = bool(rng.random() < 0.1)
        if gap and count and rows and count < 3000:
            gaps.add(total)
        history.append(time, [time * 2], gap=gap)
        total += count
        rows = (rows + time.tolist())[-3000:]
        assert history.time.tolist() == rows
        assert history.column(0).tolist() == [2 * t for t in rows]
        expected = [g for g in sorted(gaps) if rows and g > rows[0]]
        assert [rows[g] for g in history.gaps] == expected
    assert history.trimmed


# --- 顯示模擬的資料 ---


def test_curve_follows_the_simulation(view):
    simulation = simulate([SINE, CLOCK])
    view.set_simulation(simulation)
    assert len(drawn(view)[0]) == 0
    with simulation:
        for stop in (0.5, 1.0):
            while simulation.time < stop - 1e-9:
                simulation.advance() if simulation.running else simulation.start()
            view.refresh(force=True)
            x, y = drawn(view)
            np.testing.assert_allclose(x, np.arange(round(stop * 100) + 1) / 100, atol=1e-12)
            np.testing.assert_allclose(y, [math.sin(2 * math.pi * t) for t in x], atol=1e-12)
            np.testing.assert_array_equal(drawn(view, 1)[1], x)
            assert x_range(view) == pytest.approx([0, stop])
    low, high = view.plot.getPlotItem().getViewBox().viewRange()[1]
    assert low <= 0 and high >= 1  # 縱軸包含所有數值


def test_restart_replaces_the_curves(view):
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    simulation.run(1)
    view.refresh(force=True)
    view.freeze_button.setChecked(True)
    simulation.start()
    simulation.run("0.2")
    view.refresh(force=True)
    assert len(drawn(view)[0]) == 21
    assert not view.freeze_button.isChecked()
    assert x_range(view) == pytest.approx([0, 0.2])


def test_discrete_signals_are_steps_and_continuous_ones_are_not(view):
    hold = {"period": 0.1}
    registry = load_library()
    model = Model(registry)
    source = model.add("labcontrol.sources.clock", "時鐘")
    held = model.add("labcontrol.discrete.zero_order_hold", "保持", hold)
    scope = model.add(SCOPE, "示波器", {"inputs": 2, "every": 5})
    model.connect((source, "y"), (held, "u"))
    model.connect((source, "y"), (scope, "u1"))
    model.connect((held, "y"), (scope, "u2"))
    simulation = Simulation(compile_model(model), "0.01", "rk4")
    view.set_simulation(simulation)
    simulation.run("0.2")
    view.refresh(force=True)
    assert len(drawn(view, 0)[0]) == 5
    x, y = drawn(view, 1)
    assert np.all((np.diff(x) == 0) | (np.diff(y) == 0))
    np.testing.assert_allclose(y, [0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1, 0.2], atol=1e-12)


def test_lost_data_is_shown_as_a_gap(view):
    simulation = simulate([CLOCK], limit=100)
    view.set_simulation(simulation)
    with simulation:
        simulation.start()
        for _ in range(20):
            simulation.advance()
        view.refresh(force=True)
        assert view.note.isHidden()
        with pytest.warns(match="上限"):
            for _ in range(150):
                simulation.advance()
        view.refresh(force=True)
        assert "有 50 筆來不及讀取" in view.note.text()
        # 畫面最多保留和記錄相同的筆數；這時舊資料剛好都被取代。
        assert len(view._history.time) == 100
        for _ in range(130):
            simulation.advance()
        view.refresh(force=True)
        assert "有 80 筆來不及讀取" in view.note.text()  # 累計


def test_gap_between_old_and_new_data_is_not_connected(view):
    simulation = simulate([CLOCK], limit=100)
    view.set_simulation(simulation)
    view._history = History(1, 1000)
    with simulation, pytest.warns(match="上限"):
        simulation.start()
        view.refresh(force=True)
        for _ in range(150):
            simulation.advance()
        view.refresh(force=True)
    x, y = drawn(view)
    assert np.isnan(y).tolist() == [False, True] + [False] * 100
    np.testing.assert_allclose(x[[0, 2]], [0, 0.51])


def test_keeping_the_earliest_data_has_no_gap(view):
    simulation = simulate([CLOCK], limit=50, keep="first")
    view.set_simulation(simulation)
    simulation.run("0.2")
    view.refresh(force=True)
    with pytest.warns(match="上限"):
        simulation.run(1)
    view.refresh(force=True)
    _, y = drawn(view)
    assert len(y) == 50 and not np.isnan(y).any()
    assert view.note.isHidden()


def test_vectors_have_one_curve_per_element(view):
    simulation = simulate([("labcontrol.sources.constant", {"value": [1.0, 2.0, 3.0]}, ["y"])])
    view.set_simulation(simulation)
    simulation.run("0.1")
    view.refresh(force=True)
    assert [text(view, r, 0) for r in range(3)] == ["源1(1)", "源1(2)", "源1(3)"]
    assert [drawn(view, i)[1][0] for i in range(3)] == [1, 2, 3]


def test_too_many_curves_are_announced(view):
    values = list(map(float, range(MAX_CURVES + 3)))
    view.set_simulation(simulate([("labcontrol.sources.constant", {"value": values}, ["y"])]))
    assert view.legend.rowCount() == MAX_CURVES
    assert "另有 3 條沒有列出" in view.note.text()
    looks = {(c.opts["pen"].color().name(), c.opts["pen"].style()) for c in view._curves}
    assert len(looks) == MAX_CURVES
    assert [c.isVisible() for c in view._curves] == [i < 8 for i in range(MAX_CURVES)]


def test_switching_between_records(view):
    model = Model(load_library())
    source = model.add("labcontrol.sources.clock", "時鐘")
    gain = model.add("labcontrol.math.gain", "增益", {"gain": 3.0})
    model.connect((source, "y"), (gain, "u"))
    for i, node in enumerate((source, gain), 1):
        scope = model.add(SCOPE, f"示波器{i}")
        model.connect((node, "y"), (scope, "u1"))
    simulation = Simulation(compile_model(model), "0.01", "rk4")
    view.set_simulation(simulation)
    simulation.run(1)
    view.refresh(force=True)
    assert text(view, 0, 0) == "時鐘"
    view.record_box.setCurrentIndex(1)  # 切換後立即顯示先前的資料
    assert text(view, 0, 0) == "增益"
    np.testing.assert_allclose(drawn(view)[1], 3 * np.arange(101) / 100)
    items = len(view.plot.getPlotItem().items)
    view.record_box.setCurrentIndex(0)
    assert len(view.plot.getPlotItem().items) == items
    view.set_simulation(None)
    assert view.legend.rowCount() == 0 and not view._curves


# --- 單位與圖例 ---


def test_axis_shows_the_unit_only_when_it_is_common(view):
    view.set_simulation(simulate([("test.volts", {}, ["a", "b"]), CLOCK]))
    assert [text(view, r, 4) for r in range(3)] == ["V", "A", "s"]
    assert left_label(view) == "單位不同，見下表"
    for row in (1, 2):
        view.legend.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
    assert left_label(view) == "數值 (V)"
    assert [c.isVisible() for c in view._curves] == [True, False, False]


def test_missing_unit_is_not_guessed(view):
    view.set_simulation(simulate([SINE]))
    assert text(view, 0, 4) == ""
    assert left_label(view) == "數值"


def test_hidden_curve_is_current_when_shown_again(view):
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    view.legend.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    simulation.run(1)
    view.refresh(force=True)
    view.legend.item(0, 0).setCheckState(Qt.CheckState.Checked)
    assert len(drawn(view)[0]) == 101


# --- 時間視窗與暫停檢視 ---


def choose_window(view, seconds):
    view.window_box.setCurrentIndex(
        next(i for i, w in enumerate(WINDOWS) if w == pytest.approx(seconds))
    )


def test_window_shows_the_latest_part(view):
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    choose_window(view, 0.2)
    simulation.run("0.1")
    view.refresh(force=True)
    assert x_range(view) == pytest.approx([0, 0.2])  # 還沒填滿時由左邊開始
    simulation.run(1)
    view.refresh(force=True)
    assert x_range(view) == pytest.approx([0.8, 1.0])
    assert drawn(view)[0][0] == pytest.approx(0.79, abs=0.011)
    view.window_box.setCurrentIndex(0)
    assert x_range(view) == pytest.approx([0, 1])


def test_frozen_view_stays_while_data_continues(view):
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    with simulation:
        simulation.start()
        for _ in range(50):
            simulation.advance()
        view.refresh(force=True)
        view.freeze_button.setChecked(True)
        box = view.plot.getPlotItem().getViewBox()
        assert box.autoRangeEnabled() == [False, False]  # 縱軸也不可自己改變
        before = box.viewRange()
        for _ in range(50):
            simulation.advance()
        view.refresh(force=True)
        assert box.viewRange() == before
        view.freeze_button.setChecked(False)
        assert box.autoRangeEnabled() == [False, True]
        assert x_range(view) == pytest.approx([0, 1])  # 期間的資料沒有遺失
        assert len(drawn(view)[0]) == 101


def test_wheel_zoom_freezes_and_shows_full_detail(view, qtbot):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    simulation = simulate([SINE], step="0.0001")
    view.set_simulation(simulation)
    simulation.run(5)
    view.refresh(force=True)
    coarse = drawn(view)[0]
    viewport = view.plot.viewport()
    center = QPointF(viewport.rect().center())
    for _ in range(12):
        event = QWheelEvent(
            center,
            QPointF(viewport.mapToGlobal(center.toPoint())),
            QPoint(),
            QPoint(0, 240),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(viewport, event)
    assert view.freeze_button.isChecked()
    low, high = x_range(view)
    assert high - low < 0.2
    x, _ = drawn(view)
    assert np.median(np.diff(x)) == pytest.approx(1e-4)  # 放大後看得到每一筆
    assert np.median(np.diff(coarse[::4])) > 5e-4


# --- 游標 ---


def test_cursors_read_recorded_values(view):
    simulation = simulate([CLOCK, SINE, ("test.mode", {}, ["m"])])
    view.set_simulation(simulation)
    simulation.run(1)
    view.refresh(force=True)
    assert view.legend.isColumnHidden(1)
    view.cursor_button.setChecked(True)
    assert not view.legend.isColumnHidden(1)
    view.cursors[0].setValue(0.2049)
    view.cursors[1].setValue(0.8051)
    assert [c.value() for c in view.cursors] == pytest.approx([0.2, 0.81])
    row = [text(view, 1, c) for c in (1, 2, 3)]
    a, b = math.sin(2 * math.pi * 0.2), math.sin(2 * math.pi * 0.81)
    expected = [a, b, b - a]
    assert row == [f"{v:.6g}" for v in expected]
    assert [text(view, 2, c) for c in (1, 2, 3)] == ["手動", "自動", ""]
    header = [view.legend.horizontalHeaderItem(c).text() for c in (1, 2, 3)]
    assert header == ["A\n0.2 s", "B\n0.81 s", "B − A\n0.61 s"]


def test_cursor_outside_the_data_is_blank(view):
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    simulation.run(1)
    view.refresh(force=True)
    view.cursor_button.setChecked(True)
    view.cursors[0].setValue(-1)
    assert [text(view, 0, c) for c in (1, 3)] == ["", ""]
    assert text(view, 0, 2) != ""
    simulation.start()
    simulation.run("0.1")  # 重新開始後，舊的讀值不可留下
    view.refresh(force=True)
    assert text(view, 0, 2) == ""


def test_cursors_start_apart_inside_the_view(view):
    view.cursor_button.setChecked(True)  # 沒有資料時也能使用
    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    simulation.run(4)
    view.refresh(force=True)
    view.cursor_button.setChecked(False)
    choose_window(view, 1)
    view.cursor_button.setChecked(True)
    a, b = (c.value() for c in view.cursors)
    assert 3 < a < b < 4


# --- 效能與穩定 ---


def test_long_history_is_drawn_with_few_points(view):
    view.set_simulation(simulate([SINE]))
    time = np.arange(1_000_000) * 1e-3
    view._history.append(time, [np.sin(time)], gap=False)
    begin = clock.perf_counter()
    view._draw()
    assert clock.perf_counter() - begin < 1  # 界限很寬，只用來發現沒有減少點數
    assert len(drawn(view)[0]) < 10_000


def test_refresh_is_skipped_when_drawing_is_slow(view, monkeypatch):
    now = [100.0]

    def draw():
        now[0] += 0.1

    simulation = simulate([CLOCK])
    view.set_simulation(simulation)
    monkeypatch.setattr(waveform, "perf_counter", lambda: now[0])
    monkeypatch.setattr(view, "_draw", draw)
    simulation.run(1)
    view.refresh()
    assert len(view._history.time) == 101
    simulation.run(2)
    now[0] += 0.29
    view.refresh()
    assert len(view._history.time) == 101
    now[0] += 0.02
    view.refresh()
    assert len(view._history.time) == 201


def test_many_widgets_can_be_created_and_closed(qtbot):
    # M1-11 曾記錄最新版套件建立多張圖時不定期出錯。
    simulation = simulate([SINE, CLOCK])
    simulation.run(1)
    for _ in range(40):
        view = Waveform()
        view.set_simulation(simulation)
        view.show()
        view.cursor_button.setChecked(True)
        view.grab()
        view.close()
        view.deleteLater()
        qtbot.wait(1)
