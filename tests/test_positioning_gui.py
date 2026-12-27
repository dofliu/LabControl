"""速度、延遲與死區的對話框：以滑鼠與鍵盤操作後和已知的參數比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QToolBar
from test_fit_gui import same_values, write
from test_main_window import errors  # noqa: F401
from test_positioning import AT, FRAMES, seen, servo, staircase, travel
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401

from labcontrol.analysis.positioning import Change, measure_dead_band, measure_motion
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.positioning_tool import (
    Kind,
    PositioningSettings,
    analyse,
    commands_for,
    looks_like_command,
    program,
    usual_command,
)
from labcontrol.apps.workbench import Pick, SettingsError, picks
from labcontrol.gui.positioning_dialog import PositioningDialog

NOISE = np.random.default_rng(11).normal(size=len(FRAMES))
ANGLE = replace(seen(travel(FRAMES, 10.0, [0.015] * 4) + 0.002 * NOISE).to("deg"), name="角度")
LIMIT = Variable("角度_誤差", np.full(len(FRAMES), 0.3), "deg", FRAMES)
LEVEL = np.searchsorted(AT, FRAMES, side="right")
LAMP = Variable("角度_指示燈", LEVEL % 2 == 1, None, FRAMES)
PULSE = Variable("脈寬", np.where(LEVEL % 2 == 1, 1.9, 1.1), "ms", FRAMES)
# 每次命令閃一下，持續 50 ms。
FLASH = Variable("閃燈", np.any([(FRAMES >= t) & (FRAMES < t + 0.05) for t in AT], 0), None, FRAMES)
BOTH = Variable("兩軸", np.stack([NOISE, ANGLE.values], axis=1), "deg", FRAMES)
STEPS, PLACES = staircase(10e-6, 4e-6, 1500.0, 0.0)
GIVEN = Variable("脈寬表", STEPS, "s")
READ = Variable("角度表", PLACES + 0.0005 * np.random.default_rng(3).normal(size=61), "rad")


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None, others=(), together=()):
        dialog = PositioningDialog(variables, chosen, None, others, together)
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
    space.positioning_action.trigger()
    if failures:
        raise failures[0]


def row(dialog, title):
    """項目的數值與不確定度。"""
    (found,) = [r for r in rows(dialog) if r[0].split("（")[0] == title]
    return float(found[1]), float(found[3])


def close_to(found, true, most):
    value, error = found
    return abs(value - true) <= error < most


# --- 驗收：不寫程式，由量測得到已知的參數 ---


def test_speed_and_delay_from_a_video(qtbot, space, tmp_path):  # noqa: F811
    """R3 的流程：由合成影片量測的角度與指示燈估計。影片不是實際拍攝。"""
    pytest.importorskip("av")
    from test_tracking import servo_video
    from test_video_gui import FOLLOW, PIVOT

    from labcontrol.analysis.video import open_video
    from labcontrol.apps.video_tool import Origin, VideoSettings, follow
    from labcontrol.apps.video_tool import analyse as measure

    path = tmp_path / "舵臂.mp4"
    servo_video(path)  # 10 rad/s，晚 0.03 秒
    video = open_video(path)
    settings = VideoSettings(FOLLOW, rate=240.0, pivot=PIVOT, time_origin=Origin.LIGHT)
    space.add_variables(
        measure(video, follow(video, FOLLOW, lambda done: True), settings).variables
    )
    kept = []

    def act(dialog):
        chosen = [box.currentText() for box in (dialog.source, dialog.command, dialog.uncertainty)]
        assert chosen == ["角度", "角度_指示燈", "角度_誤差"]
        # 影片有一格完全被遮住，指示燈因此多了一次熄滅與亮起；由使用者移除第二次亮起。
        assert "連續改變" in dialog.message.text()
        choose(qtbot, dialog.change, Change.RISE.value)
        settled(qtbot, dialog)
        assert "移除這次命令" in dialog.message.text()
        choose(qtbot, dialog.command, "直接填入時刻")
        settled(qtbot, dialog)
        first, _ = dialog.times.text().split(", ")
        write(qtbot, dialog, dialog.times, first)
        assert close_to(row(dialog, "速度"), np.degrees(10), 80)
        assert close_to(row(dialog, "延遲"), 0.03, 0.015)
        assert "只有一次移動" in dialog.message.text()
        kept.append(dialog.code.toPlainText())
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    names = ["角度_速度", "角度_速度_誤差", "角度_延遲", "角度_延遲_誤差"]
    assert [v.name for v in space.selected()] == names
    assert space.workspace["角度_速度"].unit == "deg/s"
    assert "命令的時刻由使用者填入；不確定度 ±" in space.workspace["角度_速度"].note
    given = {v.name: v for v in space.workspace if v.name not in names}
    exec(kept[0], given)
    for variable in space.selected():
        same_values(given[variable.name], variable)
    space.undo_action.trigger()
    assert "角度_速度" not in space.workspace and space.shown == []


def test_dead_band_from_a_simulated_staircase(qtbot, space):  # noqa: F811
    steps = 1.5e-3 + np.r_[np.arange(13), np.arange(11, -1, -1)] * 4e-6
    params = {"dead_band": 10e-6, "pulse_low": 1e-3, "pulse_high": 2e-3, "max_speed": 10.0}
    angle = servo(steps.tolist(), 0.1, 2.5, **params)
    held = np.minimum(np.floor(angle.time / 0.1 + 1e-9).astype(int), len(steps) - 1)
    space.add_variables((Variable("脈寬", steps[held], "s", angle.time).to("us"), angle))

    def act(dialog):
        assert dialog.source.currentText() == "角度" and dialog.command.currentText() == "脈寬"
        choose(qtbot, dialog.kind, Kind.DEAD_BAND.value)
        settled(qtbot, dialog)
        assert dialog.command.currentText() == "脈寬"
        assert close_to(row(dialog, "死區"), 10, 3)
        assert row(dialog, "每單位命令的位置改變")[0] == pytest.approx(np.pi / 2 / 1000, rel=0.01)
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    names = ["角度_死區", "角度_死區_誤差", "角度_斜率", "角度_斜率_誤差"]
    assert [v.name for v in space.selected()] == names
    assert space.workspace["角度_死區"].unit == "us"


def test_dead_band_from_typed_readings(qtbot, opened):
    """靜態量測時每個命令只讀一個角度，沒有時間。"""
    dialog = opened(READ, GIVEN, ANGLE, others=(READ, GIVEN, ANGLE, LAMP))
    assert dialog.kind.currentData() is Kind.DEAD_BAND
    assert dialog.command.currentText() == "脈寬表" and dialog.command.count() == 1
    assert "沒有填入讀值的誤差" in dialog.message.text() and not dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.noise, "0.001")
    assert close_to(row(dialog, "死區"), 10e-6, 4e-6)
    assert row(dialog, "死區")[0] == pytest.approx(measure_dead_band(GIVEN, READ, 0.001).band.value)
    choose(qtbot, dialog.kind, Kind.MOTION.value)
    settled(qtbot, dialog)
    assert (
        "不是每筆一個數值的時間序列" in dialog.message.text() or "還沒有" in dialog.message.text()
    )


# --- 欄位 ---


def test_flashing_lamp_uses_one_edge(qtbot, opened):
    dialog = opened(ANGLE, others=(ANGLE, FLASH))
    assert dialog.command.currentText() == "閃燈" and not dialog.add_button.isEnabled()
    choose(qtbot, dialog.change, Change.RISE.value)
    settled(qtbot, dialog)
    assert close_to(row(dialog, "速度"), np.degrees(10), 60)
    assert close_to(row(dialog, "延遲"), 0.015, 0.006)
    assert "沒有選擇位置的誤差範圍" in dialog.message.text()


def test_typed_times_start_from_the_command(qtbot, opened):
    dialog = opened(ANGLE, others=(ANGLE, LAMP, LIMIT))
    before = rows(dialog)
    assert not dialog.times.isVisible() and dialog.change.isVisible()
    choose(qtbot, dialog.command, "直接填入時刻")
    settled(qtbot, dialog)
    assert dialog.times.isVisible() and dialog.late.isVisible() and not dialog.change.isVisible()
    assert rows(dialog) == before  # 由指示燈的時刻開始，結果相同
    typed = dialog.times.text().split(", ")
    assert len(typed) == 4
    write(qtbot, dialog, dialog.times, " ".join(typed[2:]))  # 移除前兩次後，命令之前仍在移動
    assert "之前還在移動" in dialog.message.text() or "分不出來" in dialog.message.text()
    for text, reason in (("", "還沒有命令的時刻"), ("0.3 x", "「x」不是數字"), ("1j", "不是實數"),
                         ("0.9, 0.3", "不合規定")):  # fmt: skip
        write(qtbot, dialog, dialog.times, text)
        assert reason in dialog.message.text() and not dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.times, ", ".join(typed))
    write(qtbot, dialog, dialog.late, "x")
    assert "時刻的誤差「x」不是數字" in dialog.message.text()
    choose(qtbot, dialog.command, "角度_指示燈")  # 沒有顯示的欄位填錯不影響
    settled(qtbot, dialog)
    assert rows(dialog) == before


def test_missing_commands_explain(qtbot, opened):
    dialog = opened(ANGLE, others=(ANGLE, LIMIT))
    assert dialog.command.currentText() == "直接填入時刻" and dialog.times.text() == ""
    assert "還沒有命令的時刻" in dialog.message.text()
    choose(qtbot, dialog.kind, Kind.DEAD_BAND.value)
    settled(qtbot, dialog)
    assert dialog.noise.isVisible() and not dialog.uncertainty.isVisible()
    choose(qtbot, dialog.command, "角度_誤差")
    settled(qtbot, dialog)
    assert "沒有改變" in dialog.message.text()
    lamp = opened(ANGLE, others=(LAMP,))
    choose(qtbot, lamp.kind, Kind.DEAD_BAND.value)
    settled(qtbot, lamp)
    assert "指示燈只有亮暗" in lamp.message.text()


def test_position_and_command_must_differ(qtbot, opened):
    pair = Variable("組", np.stack([ANGLE.values, PULSE.values], axis=1), None, FRAMES)
    dialog = opened(pair)
    assert dialog.command.currentText() == "組_2"
    assert dialog.add_button.isEnabled()
    choose(qtbot, dialog.command, "組_1")
    settled(qtbot, dialog)
    assert "位置與命令都是「組_1」" in dialog.message.text()


# --- 自動選擇 ---


def test_usual_choices():
    assert [looks_like_command(v) for v in (LAMP, PULSE, FLASH, ANGLE, LIMIT, GIVEN)] == [
        True, True, True, False, False, False,
    ]  # fmt: skip
    every = picks((ANGLE, LIMIT, PULSE, LAMP, READ, GIVEN, BOTH))

    def listed(position, kind):
        return [p.value.name for p in commands_for(position, kind, every)]

    assert listed(ANGLE, Kind.MOTION) == ["角度_誤差", "脈寬", "角度_指示燈", "兩軸_1", "兩軸_2"]
    assert "角度_指示燈" not in listed(ANGLE, Kind.DEAD_BAND)
    assert listed(READ, Kind.DEAD_BAND) == ["脈寬表"]
    found = commands_for(ANGLE, Kind.MOTION, every)
    assert found[usual_command(ANGLE, found)].variable is LAMP
    assert found[usual_command(replace(ANGLE, name="角度_x"), found)].variable is LAMP
    assert found[usual_command(replace(ANGLE, name="其他"), found)].variable is PULSE
    assert found[usual_command(ANGLE, found, (ANGLE, PULSE))].variable is PULSE
    assert usual_command(ANGLE, picks((ANGLE, LIMIT))) is None


def test_position_is_chosen_among_the_selected(qtbot, space):  # noqa: F811
    space.add_variables((LIMIT, LAMP, PULSE, ANGLE))
    space.select({"角度_誤差", "角度", "脈寬"})

    def act(dialog):
        assert dialog.source.currentText() == "角度" and dialog.command.currentText() == "脈寬"
        dialog.reject()

    during(qtbot, space, act)
    assert len(space.workspace) == 4


# --- 程式、圖與表格 ---


@pytest.mark.parametrize(
    "source, chosen",
    [
        (ANGLE, PositioningSettings(command=Pick(LAMP), uncertainty=Pick(LIMIT))),
        (ANGLE, PositioningSettings(command=Pick(FLASH), change=Change.RISE)),
        (ANGLE, PositioningSettings(times=tuple(AT), late=0.002)),
        (BOTH, PositioningSettings(element=(1,), command=Pick(PULSE))),
        (
            replace(ANGLE, name="measure_motion"),
            PositioningSettings(command=Pick(replace(LAMP, name="times"))),
        ),
        (READ, PositioningSettings(Kind.DEAD_BAND, command=Pick(GIVEN), noise=0.001)),
        (
            replace(READ, name="result"),
            PositioningSettings(
                Kind.DEAD_BAND, command=Pick(replace(GIVEN, name="Change")), noise=0.001
            ),
        ),
    ],
)
def test_program_gives_the_same_variables(source, chosen, capsys):
    expected = analyse(source, chosen)
    used = [source, *(p.variable for p in (chosen.command, chosen.uncertainty) if p is not None)]
    names = {v.name: v for v in used}
    code = program(source, chosen)
    assert all(name in code.splitlines()[0] for name in names)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        for variable in expected.variables:
            same_values(names[variable.name], variable)
    printed = capsys.readouterr().out
    assert all(n in printed for n in expected.notes if "沒有選擇位置的誤差範圍" not in n)


@pytest.mark.parametrize("noise", [None, 0.002])
def test_program_for_a_time_series_dead_band(noise):
    time = np.arange(len(STEPS) * 20) / 200
    at = np.minimum((time * 10 + 1e-9).astype(int), len(STEPS) - 1)
    wave = 0.0005 * np.random.default_rng(8).normal(size=len(time))
    angle = Variable("角度", PLACES[at] + wave, "rad", time)
    pulse = Variable("脈寬", STEPS[at], "s", time)
    chosen = PositioningSettings(Kind.DEAD_BAND, command=Pick(pulse), noise=noise)
    expected = analyse(angle, chosen)
    names = {"角度": angle, "脈寬": pulse}
    exec(program(angle, chosen), names)
    for variable in expected.variables:
        same_values(names[variable.name], variable)
    assert abs(expected.variables[0].values - 10e-6) <= expected.variables[1].values
    used = float(next(r for r in expected.rows if r[0] == "位置讀值的誤差")[1])
    assert used == pytest.approx(0.001 if noise is None else noise, rel=0.1)


def test_scatter_between_stops_without_a_typed_error(qtbot, opened, capsys):
    """留白時由沒有移動的命令得到誤差並說明；填入後使用填入的值，不再說明。"""
    time = np.arange(len(STEPS) * 20) / 200
    at = np.arange(len(time)) // 20
    shifts = 0.0005 * np.random.default_rng(4).normal(size=len(STEPS))
    angle = Variable("角度", (PLACES + shifts)[at], "rad", time)
    dialog = opened(angle, Variable("脈寬", STEPS[at], "s", time).to("us"))
    choose(qtbot, dialog.kind, Kind.DEAD_BAND.value)
    settled(qtbot, dialog)
    assert dialog.noise.text() == "" and "沒有移動時的偏差" in dialog.noise.placeholderText()
    assert close_to(row(dialog, "死區"), 10, 4)
    (used,) = [r for r in rows(dialog) if r[0] == "位置讀值的誤差"]
    assert float(used[1]) == pytest.approx(0.001, rel=0.35)
    assert "沒有移動時，各次停止的位置" in dialog.message.text()
    exec(dialog.code.toPlainText(), {"角度": angle, "脈寬": dialog.command.currentData().variable})
    assert "沒有移動時，各次停止的位置" in capsys.readouterr().out
    write(qtbot, dialog, dialog.noise, "0.002")
    assert "沒有移動時，各次停止的位置" not in dialog.message.text()


def test_motion_chart_and_rows():
    done = analyse(ANGLE, PositioningSettings(command=Pick(LAMP), uncertainty=Pick(LIMIT)))
    measured, line, commands = done.charts[0].traces
    assert measured.marks and not line.marks and len(line.x) == 10
    middle = np.interp(measured.x, line.x, line.y)
    assert np.abs(middle - measured.y).max() < 1  # 估計的直線和量測重合
    assert commands.x == pytest.approx(AT, abs=1 / 240)
    assert commands.y == pytest.approx(np.degrees([-0.6, 0.6, -0.6, 0.6]), abs=0.1)
    direct = measure_motion(ANGLE, commands.x, command_error=1 / 480, uncertainty=LIMIT)
    assert float(done.rows[0][1]) == pytest.approx(direct.speed.value, rel=1e-5)
    assert float(done.rows[0][3]) == pytest.approx(direct.speed.error, rel=0.05)
    assert float(done.rows[0][4]) == pytest.approx(direct.speed.random, rel=0.05)
    assert [r[0] for r in done.rows[4:6]] == [
        "第 1 次速度（0.3104 秒）",
        "第 1 次延遲（0.3104 秒）",
    ]
    assert len(done.rows) == 4 + 2 * 4
    assert float(done.rows[6][1]) < 0  # 往回的速度是負值


def test_dead_band_charts_match_the_commands():
    done = analyse(READ, PositioningSettings(Kind.DEAD_BAND, command=Pick(GIVEN), noise=0.001))
    moved, still, low, high = done.charts[0].traces
    assert sorted([*moved.x, *still.x]) == list(range(2, 62))
    assert moved.y.min() == pytest.approx(12e-6, abs=1e-6)
    assert still.y.max() == pytest.approx(8e-6, abs=1e-6)
    band = done.variables[0].values, done.variables[1].values
    assert (low.y[0], high.y[0]) == pytest.approx((band[0] - band[1], band[0] + band[1]))
    ups, downs = done.charts[1].traces
    assert (np.diff(ups.x) >= 0).all() and (np.diff(downs.x) >= 0).all()
    assert (len(ups.x), len(downs.x)) == (30, 30)
    # 停止的位置會到達目標，因此以相同的命令比較時，增加時的位置較低。
    assert ups.y[1:-1].mean() < downs.y[1:-1].mean()


def test_many_notes_are_shortened():
    """每次都逐漸減速，沒有固定的速度，因此各有一項提醒。"""
    at = 0.3 + 0.5 * np.arange(20)
    late = np.array([0.0, 0.02] * 10)
    time = np.arange(int(10.5 * 240)) / 240
    slow = np.zeros(len(time))
    for i, begin in enumerate(at + late):
        slow += (-1) ** i * np.where(time > begin, 1 - np.exp(-(time - begin) / 0.04), 0)
    done = analyse(seen(slow, time), PositioningSettings(times=tuple(at)))
    assert len(done.notes) == 7  # 省略的說明、最後 5 項，以及沒有誤差範圍
    assert "沒有列出" in done.notes[0]
    assert any("各次的延遲" in note for note in done.notes)


def test_settings_errors():
    with pytest.raises(SettingsError, match="沒有可以使用的命令"):
        analyse(READ, PositioningSettings(Kind.DEAD_BAND))
    with pytest.raises(SettingsError, match="沒有填入讀值的誤差"):
        program(READ, PositioningSettings(Kind.DEAD_BAND, command=Pick(GIVEN)))


def test_toolbar_shows_every_action(space):  # noqa: F811
    bar = next(b for b in space.findChildren(QToolBar) if b.windowTitle() == "工作區")
    for action in (space.positioning_action, space.undo_action, space.console_action):
        assert bar.widgetForAction(action).isVisible()
