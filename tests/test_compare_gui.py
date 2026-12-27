"""誤差比對的對話框：以滑鼠與鍵盤操作後和已知的延遲與偏移比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication, QToolBar
from test_comparison import MODEL, T, U, rise, taken
from test_fit_gui import same_values, write
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401

from labcontrol.analysis.comparison import compare
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.compare_tool import (
    Alignment,
    CompareSettings,
    analyse,
    program,
    usual_reach,
)
from labcontrol.apps.workbench import Pick, SettingsError
from labcontrol.gui.compare_dialog import CompareDialog

ANGLE = replace(taken(0.0317, 0.05, 0.002).to("deg"), name="角度")
LIMIT = Variable("角度_誤差", np.full(480, 0.5), "deg", U)
BOTH = Variable("兩軸", np.stack([T, MODEL.values], axis=1), "rad", T)
PAIR = Variable("量測組", np.stack([U, ANGLE.values], axis=1), "deg", U)


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None, together=()):
        dialog = CompareDialog(variables, chosen, None, together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def during(qtbot, space, act):  # noqa: F811
    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            settled(qtbot, dialog)
            act(dialog)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    QTimer.singleShot(0, start)
    space.compare_action.trigger()
    if failures:
        raise failures[0]


def value(dialog, title):
    (row,) = [row for row in rows(dialog) if row[0].split("（")[0] == title]
    return float(row[1])


def test_known_delay_and_offset_with_the_mouse(qtbot, space):  # noqa: F811
    space.add_variables((BOTH, MODEL, ANGLE, LIMIT))  # 模擬在前面，仍以有誤差範圍的為量測
    space.select({"模擬", "角度"})
    kept = []

    def act(dialog):
        assert dialog.source.currentText() == "角度" and dialog.simulated.currentText() == "模擬"
        assert dialog.uncertainty.currentText() == "角度_誤差"
        assert value(dialog, "延遲") == 0 and value(dialog, "RMSE") > 3
        choose(qtbot, dialog.alignment, Alignment.SEARCH.value)
        settled(qtbot, dialog)
        assert (dialog.low.placeholderText(), dialog.high.placeholderText()) == ("-0.2", "0.2")
        assert (dialog.settings().low, dialog.settings().high) == (-0.2, 0.2)
        write(qtbot, dialog, dialog.low, "0")
        write(qtbot, dialog, dialog.high, "0.1")
        assert value(dialog, "延遲") == pytest.approx(0.0317, abs=2e-4)
        assert value(dialog, "平均誤差") == pytest.approx(-np.degrees(0.05), abs=0.05)
        assert value(dialog, "穩態誤差") == pytest.approx(-np.degrees(0.05), abs=0.05)
        assert value(dialog, "在量測誤差範圍內的比例") == 0  # 偏移約 2.9 度，範圍是 0.5 度
        dialog.tabs.setCurrentIndex(1)
        kept.append(dialog.code.toPlainText())
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    names = "對齊模擬 比對誤差 延遲 RMSE 最大誤差 平均誤差 誤差標準差 穩態誤差".split()
    assert [v.name for v in space.selected()] == [f"角度_{n}" for n in names]
    direct = compare(MODEL, ANGLE, delay=(0.0, 0.1), uncertainty=LIMIT)
    assert space.workspace["角度_RMSE"].values == direct.rmse.values
    assert space.workspace["角度_延遲"].note == "「模擬」減「角度」，在 0 到 0.1 秒尋找延遲"
    given = {v.name: v for v in (MODEL, ANGLE, LIMIT)}
    exec(kept[0], given)
    for variable in space.selected():
        same_values(given[variable.name], variable)
    space.undo_action.trigger()
    assert len(space.workspace) == 4 and space.shown == []


def test_angle_from_a_video_is_compared_with_the_model(qtbot, space, tmp_path):  # noqa: F811
    """R3 的流程：合成影片量測的角度，和相同運動的模擬比對。影片不是實際拍攝。"""
    pytest.importorskip("av")
    from test_tracking import servo_video
    from test_video_gui import FOLLOW, PIVOT

    from labcontrol.analysis.video import open_video
    from labcontrol.apps.video_tool import Origin, VideoSettings, follow
    from labcontrol.apps.video_tool import analyse as measure

    path = tmp_path / "舵臂.mp4"
    servo_video(path)
    video = open_video(path)
    settings = VideoSettings(FOLLOW, rate=240.0, pivot=PIVOT, time_origin=Origin.LIGHT)
    measured = measure(video, follow(video, FOLLOW, lambda done: True), settings).variables
    # 命令在 0 秒，立即以 10 rad/s 轉到 1.2 rad；影片中晚 0.03 秒開始。
    model = Variable("模型", np.clip(10 * T[:400], 0, 1.2), "rad", T[:400])
    space.add_variables((model, *measured))
    space.select({"模型", "角度"})

    def act(dialog):
        assert dialog.source.currentText() == "角度"
        box = dialog.at_rest
        qtbot.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))
        choose(qtbot, dialog.alignment, Alignment.SEARCH.value)
        settled(qtbot, dialog)
        write(qtbot, dialog, dialog.high, "0.08")
        assert value(dialog, "延遲") == pytest.approx(0.03, abs=1 / 240)  # 指示燈最多差一格
        assert abs(value(dialog, "穩態誤差")) < 1
        assert value(dialog, "RMSE") < 1
        assert "缺值" in dialog.message.text()  # 被遮住的影格
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    assert "角度_RMSE" in space.workspace


@pytest.mark.parametrize(
    "source, chosen",
    [
        (ANGLE, CompareSettings(Pick(MODEL))),
        (
            ANGLE,
            CompareSettings(
                Pick(MODEL), (), Pick(LIMIT), Alignment.SEARCH, low=-0.1, high=0.1, at_rest=True
            ),
        ),
        (PAIR, CompareSettings(Pick(BOTH, (1,)), (1,), alignment=Alignment.GIVEN, delay=0.03)),
        (ANGLE, CompareSettings(Pick(MODEL), start=0.1, stop=1.5, steady=1.2)),
        (replace(ANGLE, name="compare"), CompareSettings(Pick(replace(MODEL, name="result")))),
        (PAIR, CompareSettings(Pick(PAIR, (1,)), (0,))),  # 同一個變數的兩個元素
    ],
)
def test_program_gives_the_same_variables(source, chosen, capsys):
    expected = analyse(source, chosen)
    used = [source, chosen.simulated.variable]
    used += [] if chosen.uncertainty is None else [chosen.uncertainty.variable]
    names = {v.name: v for v in used}
    code = program(source, chosen)
    assert all(name in code.splitlines()[0] for name in names)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        for variable in expected.variables:
            same_values(names[variable.name], variable)
    printed = capsys.readouterr().out
    assert all(note in printed for note in expected.notes)


def test_start_and_share_of_the_measurement():
    late = replace(MODEL, values=MODEL.values[500:], time=T[500:])
    plain = analyse(ANGLE, CompareSettings(Pick(late), (), Pick(LIMIT)))
    held = analyse(ANGLE, CompareSettings(Pick(late), (), Pick(LIMIT), at_rest=True))
    counts = [
        int(next(row[1] for row in done.rows if row[0] == "比對的筆數")) for done in (plain, held)
    ]
    assert counts == [np.count_nonzero(U >= 0.5), 480]
    near = replace(ANGLE, values=np.degrees(rise(U)) + np.where(U < 1, 0.0, 2.0))
    done = analyse(near, CompareSettings(Pick(MODEL), (), Pick(LIMIT)))
    (share,) = [float(row[1]) for row in done.rows if row[0] == "在量測誤差範圍內的比例"]
    assert share == pytest.approx(100 * np.mean(U < 1), abs=1e-3)


def test_charts_and_rows():
    chosen = CompareSettings(Pick(MODEL), (), Pick(LIMIT), Alignment.GIVEN, delay=0.0317)
    overlay, difference = analyse(ANGLE, chosen).charts
    data, model, before = overlay.traces
    assert (overlay.y_label, difference.y_label) == ("角度 (deg)", "誤差 (deg)")
    assert data.marks and not model.marks
    assert model.y == pytest.approx(np.degrees(rise(model.x - 0.0317)), abs=0.01)
    assert before.y == pytest.approx(np.degrees(rise(before.x)), abs=1e-9)
    short = replace(ANGLE, values=ANGLE.values[:120], time=U[:120])
    drawn = analyse(short, replace(chosen, uncertainty=None)).charts[0].traces[2]
    assert drawn.x[-1] <= U[119] + 0.0317  # 模擬到 2 秒，只畫出比對的附近
    error, low, high = difference.traces
    assert error.y == pytest.approx(model.y - data.y) and high.joined
    assert set(low.y) == {-0.5} and set(high.y) == {0.5}
    plain = analyse(ANGLE, CompareSettings(Pick(MODEL)))
    assert [t.name for t in plain.charts[0].traces] == ["量測", "模擬"]
    assert len(plain.charts[1].traces) == 1
    assert not any("量測誤差" in row[0] or "求延遲" in row[0] for row in plain.rows)
    assert usual_reach(ANGLE, replace(MODEL, values=MODEL.values[:501], time=T[:501])) == 0.05
    with pytest.raises(SettingsError, match="沒有另一個變數"):
        analyse(ANGLE, CompareSettings())


def test_fields_follow_the_choices(qtbot, opened):
    dialog = opened(ANGLE, MODEL, LIMIT, BOTH, chosen=ANGLE, together=(ANGLE, BOTH))
    assert dialog.simulated.currentText() == "兩軸_1"
    assert not dialog.delay.isVisible() and not dialog.low.isVisible()
    write(qtbot, dialog, dialog.start, "x")
    assert "開始「x」不是數字" in dialog.message.text() and not dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.start, "")
    choose(qtbot, dialog.simulated, "模擬")
    choose(qtbot, dialog.alignment, Alignment.GIVEN.value)
    settled(qtbot, dialog)
    assert dialog.delay.isVisible() and not dialog.low.isVisible()
    write(qtbot, dialog, dialog.delay, "0.0317")
    assert value(dialog, "誤差標準差") < 0.2
    write(qtbot, dialog, dialog.steady, "1")
    assert any("1 秒以後" in row[0] for row in rows(dialog))
    write(qtbot, dialog, dialog.delay, "x")
    choose(qtbot, dialog.alignment, Alignment.NONE.value)  # 沒有顯示的欄位填錯不影響
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()

    choose(qtbot, dialog.uncertainty, "沒有")
    choose(qtbot, dialog.source, "模擬")  # 量測和模擬不可相同，因此改選其他的
    settled(qtbot, dialog)
    assert dialog.simulated.currentText() == "角度"
    choose(qtbot, dialog.simulated, "模擬")
    settled(qtbot, dialog)
    assert "量測與模擬都是「模擬」" in dialog.message.text()


def test_other_units_and_single_variable_explain(qtbot, opened):
    dialog = opened(ANGLE, Variable("電壓", rise(T), "V", T))
    assert "不能比對" in dialog.message.text() and "deg" in dialog.message.text()
    alone = opened(ANGLE)
    assert "沒有另一個變數可以比對" in alone.message.text() and not alone.add_button.isEnabled()


def test_toolbar_shows_every_action(space):  # noqa: F811
    bar = next(b for b in space.findChildren(QToolBar) if b.windowTitle() == "工作區")
    assert bar.widgetForAction(space.compare_action).isVisible()
    assert bar.widgetForAction(space.console_action).isVisible()
