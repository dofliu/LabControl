"""影片量測的對話框：以滑鼠在影像中選取後追蹤，和合成影片的已知角度比對。影片都是合成的，不是實際拍攝。"""

import math
import sys

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("av")

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QFileDialog
from test_fit_gui import write
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401
from test_tracking import ARM, GRAY, PIVOT, draw, on_arm, pixels, servo_video
from test_video import even, record

from labcontrol.analysis.tracking import TrackError
from labcontrol.analysis.video import open_video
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
from labcontrol.apps.workbench import SettingsError
from labcontrol.gui.frame_view import FrameView, Mark, Pick
from labcontrol.gui.video_dialog import VideoDialog

Left = Qt.MouseButton.LeftButton
LAMP = (20, 150, 32, 162)
FOLLOW = Follow(0, (190.0, 100.0), 0, 90, light=LAMP)


@pytest.fixture(scope="module")
def servo(tmp_path_factory):
    """燈在 0.05 秒亮起，再過 0.03 秒以 10 rad/s 轉到 1.2 rad；第 40 格被遮住。"""
    path = tmp_path_factory.mktemp("影片") / "舵臂.mp4"
    return path, servo_video(path)


@pytest.fixture(scope="module")
def film(servo):
    video = open_video(servo[0])
    return video, follow(video, FOLLOW, lambda done: True)


@pytest.fixture
def opened(qtbot):
    def make(path):
        dialog = VideoDialog(path)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def same_values(a, b):
    """缺值也要在相同的位置。"""
    assert (a.name, a.unit) == (b.name, b.unit)
    assert np.array_equal(a.values, b.values, equal_nan=a.values.dtype.kind == "f")
    assert np.array_equal(a.time, b.time)


def pick(qtbot, dialog, field, *places):
    """按「選取」後，在影像中按一下，或由第一點拖曳到第二點。"""
    if not field.button.isChecked():
        click(qtbot, field.button)
    view = dialog.view
    at = [view.mapFromScene(QPointF(*place)) for place in places]
    qtbot.mousePress(view.viewport(), Left, pos=at[0])
    if len(at) > 1:
        qtbot.mouseMove(view.viewport(), at[1])
    qtbot.mouseRelease(view.viewport(), Left, pos=at[-1])
    settled(qtbot, dialog)


def measure(qtbot, dialog):
    """由滑鼠與鍵盤走完角度的量測。"""
    pick(qtbot, dialog, dialog.marker, on_arm(0))
    pick(qtbot, dialog, dialog.pivot, PIVOT)
    choose(qtbot, dialog.clock, Clock.RATE.value)
    write(qtbot, dialog, dialog.rate, "240")
    click(qtbot, dialog.track_button)
    settled(qtbot, dialog)


def during(space, monkeypatch, path, act):  # noqa: F811
    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            act(dialog)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    QTimer.singleShot(0, start)
    space.video_action.trigger()
    if failures:
        raise failures[0]


# --- 完整的流程 ---


def test_angle_is_measured_without_writing_a_program(qtbot, space, servo, monkeypatch):  # noqa: F811
    path, angle = servo

    def act(dialog):
        settled(qtbot, dialog)
        pick(qtbot, dialog, dialog.light, (20, 150), (31, 161))
        assert dialog.light.line.text() == "20, 150, 32, 162"
        measure(qtbot, dialog)
        assert dialog.tabs.currentIndex() == 1  # 完成後顯示結果
        assert dialog.message.text() == "第 40 格沒有結果：沒有找到標記的顏色。"
        assert rows(dialog)[0] == ["角度：有結果的影格", "89／90", "格", ""]
        click(qtbot, dialog.add_button)

    during(space, monkeypatch, path, act)
    value, error, lit = space.selected()
    assert [v.name for v in (value, error, lit)] == ["角度", "角度_誤差", "角度_指示燈"]
    assert (value.unit, error.unit, lit.unit) == ("deg", "deg", None)
    assert value.time == pytest.approx(np.arange(90) / 240, abs=1e-12)
    found = np.isfinite(value.values)
    assert np.flatnonzero(~found).tolist() == [40]
    actual = np.degrees([angle(t) for t in value.time])
    difference = np.abs(value.values - actual)[found]
    assert np.mean(difference <= error.values[found]) >= 0.95 and difference.max() < 1
    assert np.flatnonzero(np.diff(lit.values))[0] + 1 == 12  # 0.05 秒
    assert value.note == "由影片「舵臂.mp4」量測角度，拍攝時每秒 240 格"
    space.undo_action.trigger()
    assert len(space.workspace) == 0 and space.shown == []


def test_program_gives_the_same_result_in_the_console(qtbot, space, servo, opened):  # noqa: F811
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    dialog.tabs.setCurrentIndex(2)
    click(qtbot, dialog.copy_button)
    assert "先把變數" not in dialog.copied.text()  # 不需要工作區的變數
    expected = {v.name: v for v in dialog._outcome.variables}
    console = space.console
    space.console_action.setChecked(True)
    console.input.paste()
    enter = Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier
    qtbot.keyClick(console.input, *enter)
    qtbot.waitUntil(lambda: "第 40 格沒有結果：" in console.output.toPlainText(), timeout=30_000)
    names = {}
    exec(compile(dialog.code.toPlainText(), "程式", "exec"), names)
    assert set(expected) == {"角度", "角度_誤差"}
    for name, variable in expected.items():
        same_values(names[name], variable)


@pytest.mark.parametrize(
    "options",
    [
        {"zero": (120.0, 20.0), "clockwise": True, "pivot_error": 0.5, "pivot": PIVOT},
        {"pivot": PIVOT, "time_origin": Origin.LIGHT, "rate": None, "name": "video"},
        {"quantity": Quantity.POSITION, "origin": PIVOT, "name": "track"},
        {
            "quantity": Quantity.POSITION,
            "origin": PIVOT,
            "ruler": ((20.0, 20.0), (220.0, 20.0), 0.1),
            "name": "臂",
        },
    ],
)
def test_program_agrees_for_every_setting(film, options, capsys):
    video, _ = film
    chosen = Follow(3, (190.0, 100.0), 2, 85, region=(40, 5, 230, 190), light=LAMP)
    settings = VideoSettings(chosen, **{"rate": 240.0, **options})
    outcome = analyse(video, follow(video, chosen, lambda done: True), settings)
    names = {}
    exec(compile(program(video, settings), "程式", "exec"), names)
    for variable in outcome.variables:
        same_values(names[variable.name], variable)
    assert "第 40 格沒有結果" in capsys.readouterr().out


# --- 換算 ---


def value(outcome, name):
    return next(v for v in outcome.variables if v.name == name)


def test_direction_of_the_angle(film):
    up = (PIVOT[0], PIVOT[1] - 80)
    for clockwise, sign in ((False, 1), (True, -1)):
        settings = VideoSettings(FOLLOW, 240.0, pivot=PIVOT, zero=up, clockwise=clockwise)
        last = value(analyse(*film, settings), "角度").values[-1]
        assert last == pytest.approx(sign * (math.degrees(1.2) - 90), abs=0.5)


def test_position_uses_the_known_length(film):
    ruler = ((20.0, 20.0), (220.0, 20.0), 0.1)  # 每個像素 0.5 mm
    settings = VideoSettings(
        FOLLOW, 240.0, Quantity.POSITION, origin=PIVOT, ruler=ruler, name="位置"
    )
    outcome = analyse(*film, settings)
    x, y = value(outcome, "位置_x"), value(outcome, "位置_y")
    assert (x.unit, y.unit) == ("mm", "mm")
    assert x.values[-1] == pytest.approx(ARM / 2 * math.cos(1.2), abs=0.1)
    assert y.values[-1] == pytest.approx(ARM / 2 * math.sin(1.2), abs=0.1)
    assert "已知長度的誤差" in outcome.notes[-1]
    plain = analyse(*film, VideoSettings(FOLLOW, 240.0, Quantity.POSITION, origin=PIVOT))
    assert value(plain, "角度_x").unit is None
    assert value(plain, "角度_x").values[-1] == pytest.approx(ARM * math.cos(1.2), abs=0.2)
    assert plain.rows[1][2] == "像素" and "已知長度" not in plain.notes[-1]


def test_time_starts_when_the_light_turns_on(film):
    settings = VideoSettings(FOLLOW, 240.0, pivot=PIVOT, time_origin=Origin.LIGHT)
    outcome = analyse(*film, settings)
    angle = value(outcome, "角度")
    assert angle.time[0] == pytest.approx(-11.5 / 240)
    # 延遲 0.03 秒：這之前沒有轉動
    assert np.abs(angle.values[angle.time < 0.026]).max() < 1
    assert np.nanmin(angle.values[angle.time > 0.04]) > 3
    light = next(row for row in outcome.rows if "亮起" in row[0])
    assert light == ("指示燈亮起（第 12 格）", "0", "s", "0.0021")


def test_light_that_never_changes_does_not_block_the_angle(film):
    video, _ = film
    chosen = Follow(0, (190.0, 100.0), 14, 38, light=LAMP)  # 燈一直亮著
    tracked = follow(video, chosen, lambda done: True)
    outcome = analyse(video, tracked, VideoSettings(chosen, 240.0, pivot=PIVOT))
    assert [v.name for v in outcome.variables] == ["角度", "角度_誤差"]
    assert "沒有加入指示燈的時刻" in outcome.notes[-1]
    settings = VideoSettings(chosen, 240.0, pivot=PIVOT, time_origin=Origin.LIGHT)
    with pytest.raises(SettingsError, match="不能由指示燈亮起起算"):
        analyse(video, tracked, settings)


def test_light_that_only_turns_off_cannot_be_the_origin(film):
    video, _ = film
    chosen = Follow(0, (190.0, 100.0), 20, 41, light=LAMP)  # 最後一格是灰色
    tracked = follow(video, chosen, lambda done: True)
    settings = VideoSettings(chosen, 240.0, pivot=PIVOT, time_origin=Origin.LIGHT)
    with pytest.raises(SettingsError, match="沒有指示燈亮起的時刻|分不出"):
        analyse(video, tracked, settings)


def test_many_gaps_do_not_hide_other_notes(tmp_path):
    images = [pixels(draw(on_arm(0)) if i % 2 else draw()) for i in range(1, 21)]
    video = open_video(record(tmp_path / "a.mp4", even(20), images=images))
    chosen = Follow(0, on_arm(0), 0, 20)
    tracked = follow(video, chosen, lambda done: True)
    outcome = analyse(video, tracked, VideoSettings(chosen, None, Quantity.POSITION))
    assert len(outcome.notes) == 6 and outcome.notes[4] == "另有 6 段影格沒有結果。"
    assert outcome.notes[5].startswith("誤差範圍不包含原點")


def test_marker_never_found(film):
    video, _ = film
    chosen = Follow(0, (190.0, 100.0), 40, 41)
    tracked = follow(video, chosen, lambda done: True)
    for quantity in Quantity:
        with pytest.raises(TrackError, match="沒有任何一格"):
            analyse(video, tracked, VideoSettings(chosen, 240.0, quantity, pivot=PIVOT))


def test_tracking_stops_when_asked(film):
    seen = []

    def advance(done):
        seen.append(done)
        return done < 5

    with pytest.raises(Stopped):
        follow(film[0], FOLLOW, advance)
    assert seen == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("text", ["1", "1, 2, 3", "a, b", "nan, 1", "1, inf"])
def test_bad_places(text):
    with pytest.raises(SettingsError, match="不是 2 個數字"):
        numbers_in("轉軸", text, 2)


def test_places_can_be_written_in_several_ways():
    for text in ("1.5, -2", "1.5 -2", "1.5，-2 ", "1.5,-2"):
        assert numbers_in("轉軸", text, 2) == (1.5, -2.0)
    assert numbers_in("轉軸", "  ", 2) is None
    assert region_in("範圍", "1, 2, 3, 4") == (1, 2, 3, 4)
    with pytest.raises(SettingsError, match="不是整數"):
        region_in("範圍", "1, 2, 3.5, 4")
    for text in ("3, 2, 3, 4", "1, 4, 3, 4"):
        with pytest.raises(SettingsError, match="順序"):
            region_in("範圍", text)


# --- 對話框 ---


def test_time_must_be_chosen_by_the_user(qtbot, opened, servo):
    dialog = opened(servo[0])
    pick(qtbot, dialog, dialog.marker, on_arm(0))
    pick(qtbot, dialog, dialog.pivot, PIVOT)
    click(qtbot, dialog.track_button)
    settled(qtbot, dialog)
    assert dialog.message.text().startswith("還需要：\n• 選擇影片的時間")
    assert not dialog.add_button.isEnabled() and rows(dialog) == []
    choose(qtbot, dialog.clock, Clock.RATE.value)
    settled(qtbot, dialog)
    assert "填入拍攝時每秒的格數" in dialog.message.text() and not dialog.add_button.isEnabled()
    choose(qtbot, dialog.clock, Clock.FILE.value)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    assert dialog._outcome.variables[0].time[-1] == pytest.approx(89 / 30)


def test_sense_is_chosen_in_the_dialog(qtbot, opened, servo):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    before = dialog._outcome.variables[0].values
    choose(qtbot, dialog.sense, "順時針")
    settled(qtbot, dialog)
    after = dialog._outcome.variables[0].values
    assert np.array_equal(after, -before, equal_nan=True) and before[-1] > 60


def test_changed_marker_needs_a_new_track(qtbot, opened, servo):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    assert dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.pivot_error, "3")  # 只需重新換算
    assert dialog.add_button.isEnabled()
    dialog.tabs.setCurrentIndex(0)
    dialog.shown.setValue(20)
    settled(qtbot, dialog)
    assert dialog.state.text().startswith("第 20 格：標記在")
    pick(qtbot, dialog, dialog.marker, on_arm(0.05))
    assert dialog.marker_frame.value() == 20  # 位置與影格一起改變
    assert "重新追蹤" in dialog.message.text() and not dialog.add_button.isEnabled()
    assert dialog.state.text() == "第 20 格：標記的直徑約 18 個像素"
    click(qtbot, dialog.track_button)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled()


def test_missing_frame_shows_its_reason(qtbot, opened, servo):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    dialog.slider.setValue(40)
    settled(qtbot, dialog)
    assert dialog.shown.value() == 40
    assert dialog.state.text() == "第 40 格：沒有找到標記的顏色"


def test_bad_marker_is_reported_at_once(qtbot, opened, servo):
    dialog = opened(servo[0])
    pick(qtbot, dialog, dialog.marker, (60, 60))
    assert "不夠鮮明" in dialog.message.text()
    assert not dialog.track_button.isEnabled()
    pick(qtbot, dialog, dialog.marker, on_arm(0))
    assert "不夠鮮明" not in dialog.message.text() and dialog.track_button.isEnabled()


@pytest.mark.parametrize(
    ("field", "text", "reason"),
    [
        ("pivot", "abc", "轉軸「abc」不是 2 個數字"),
        ("region", "0, 0, 300, 100", "超出影像"),
        ("light", "-1, 0, 30, 100", "超出影像"),
        ("marker", "1", "標記「1」不是 2 個數字"),
    ],
)
def test_wrong_text_removes_the_old_result(qtbot, opened, servo, field, text, reason):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    write(qtbot, dialog, getattr(dialog, field).line, text)
    assert reason in dialog.message.text()
    assert not dialog.add_button.isEnabled() and rows(dialog) == []


def test_position_fields_and_names(qtbot, opened, servo):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    choose(qtbot, dialog.quantity, Quantity.POSITION.value)
    settled(qtbot, dialog)
    assert dialog.name.text() == "位置" and not dialog.pivot.isVisible()
    assert [v.name for v in dialog._outcome.variables][::2] == ["位置_x", "位置_y"]
    pick(qtbot, dialog, dialog.ruler, (20, 20), (220, 20))
    assert "填入已知長度的實際距離" in dialog.message.text()
    write(qtbot, dialog, dialog.length, "100")
    across = dialog._outcome.variables[0]
    assert across.unit == "mm"  # 每個像素 0.5 mm，原點是左上角
    assert across.values[-1] == pytest.approx((PIVOT[0] + ARM * math.cos(1.2)) / 2, abs=0.4)
    write(qtbot, dialog, dialog.ruler.line, "")
    assert "選取已知長度的兩端" in dialog.message.text()
    write(qtbot, dialog, dialog.length, "")
    dialog.name.setText("滑車")  # QTest 不能以按鍵輸入中文
    qtbot.keyClick(dialog.name, Qt.Key.Key_Return)
    choose(qtbot, dialog.quantity, Quantity.ANGLE.value)
    settled(qtbot, dialog)
    assert dialog._outcome.variables[0].name == "滑車"  # 自行取的名稱不變


def test_light_origin_needs_a_light(qtbot, opened, servo):
    dialog = opened(servo[0])
    measure(qtbot, dialog)
    choose(qtbot, dialog.start_from, Origin.LIGHT.value)
    settled(qtbot, dialog)
    assert "框選指示燈" in dialog.message.text() and not dialog.add_button.isEnabled()


def test_stop_and_close_while_tracking(qtbot, opened, servo, monkeypatch):
    import threading

    import labcontrol.gui.video_dialog as module

    entered, ended = threading.Event(), threading.Event()

    def endless(video, settings, advance):
        entered.set()
        try:
            while advance(0):
                ended.wait(0.005)
            raise Stopped("已停止追蹤", fix="重新開始")
        finally:
            ended.set()

    dialog = opened(servo[0])
    pick(qtbot, dialog, dialog.marker, on_arm(0))
    monkeypatch.setattr(module, "follow", endless)
    click(qtbot, dialog.track_button)
    qtbot.waitUntil(entered.is_set)
    assert dialog.track_button.text() == "停止" and dialog.progress.isVisible()
    assert "追蹤中" in dialog.message.text()
    click(qtbot, dialog.track_button)
    settled(qtbot, dialog)
    assert ended.is_set() and dialog.track_button.text() == "開始追蹤"
    assert not dialog.progress.isVisible() and "按「開始追蹤」" in dialog.message.text()
    entered.clear(), ended.clear()
    click(qtbot, dialog.track_button)
    qtbot.waitUntil(entered.is_set)
    dialog.reject()
    assert ended.wait(5)  # 關閉後不會在背景繼續


def test_damaged_part_can_be_left_out(qtbot, opened, tmp_path, servo):
    path = tmp_path / "a.mp4"
    images = [pixels(draw(on_arm(i / 40))) for i in range(40)]
    record(path, even(40), images=images)
    dialog = opened(path)
    record(path, [i * 3000 + 1500 * (i > 25) for i in range(40)], images=images)  # 開啟後被修改
    measure(qtbot, dialog)
    assert "第 26 格不能讀取" in dialog.message.text() and not dialog.add_button.isEnabled()
    dialog.last.setValue(25)
    settled(qtbot, dialog)
    assert "重新追蹤" in dialog.message.text() or "按「開始追蹤」" in dialog.message.text()
    click(qtbot, dialog.track_button)
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled() and len(dialog._outcome.variables[0].time) == 26
    dialog.first.setValue(30)
    settled(qtbot, dialog)
    assert "順序不對" in dialog.message.text() and not dialog.track_button.isEnabled()


def test_file_that_cannot_be_opened(opened, tmp_path, monkeypatch, servo):
    path = tmp_path / "文字.mp4"
    path.write_text("這不是影片", encoding="utf-8")
    dialog = opened(path)
    assert "不能當成影片讀取" in dialog.message.text()
    assert not dialog.track_button.isEnabled() and not dialog.add_button.isEnabled()
    monkeypatch.setitem(sys.modules, "av", None)
    assert "pip install av" in opened(servo[0]).message.text()


def test_slow_motion_hint_is_shown(opened, tmp_path):
    path = record(tmp_path / "a.mp4", even(5), metadata={"com.android.capture.fps": "240.0"})
    dialog = opened(path)
    assert "可能是慢動作影片" in dialog.about.text()
    assert dialog.clock.currentData() is None and dialog.rate.text() == ""  # 不自動採用


# --- 影像 ---


@pytest.fixture
def view(qtbot):
    view = FrameView()
    qtbot.addWidget(view)
    view.resize(500, 420)
    view.show()
    image = np.zeros((40, 60, 3), np.uint8)
    image[:] = GRAY
    image[30, 50] = (255, 0, 0)  # 只有一個像素
    view.show_image(image)
    view.places = []
    view.picked.connect(view.places.append)
    return view


def test_coordinates_are_the_centers_of_pixels(qtbot, view):
    shown = view.viewport().grab().toImage()
    at = view.mapFromScene(QPointF(50, 30))
    assert shown.pixelColor(at).getRgb()[:3] == (255, 0, 0)
    for dx in (-0.4, 0.4):  # 同一個像素的兩側
        inside = view.mapFromScene(QPointF(50 + dx, 30 + dx))
        assert shown.pixelColor(inside).getRgb()[:3] == (255, 0, 0)
    assert shown.pixelColor(view.mapFromScene(QPointF(50.8, 30))).getRgb()[:3] == GRAY
    view.set_pick(Pick.POINT)
    qtbot.mouseClick(view.viewport(), Left, pos=at)
    assert view.places[0] == pytest.approx((50, 30), abs=0.1)


def test_places_after_zooming(qtbot, view):
    middle = QPointF(view.viewport().rect().center())
    before = view.mapToScene(middle.toPoint())

    def wheel(units):
        event = QWheelEvent(
            middle, view.viewport().mapToGlobal(middle), QPoint(), QPoint(0, units),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase,
            False,
        )  # fmt: skip
        QApplication.sendEvent(view.viewport(), event)

    small = view.transform().m11()
    wheel(600)
    assert view.transform().m11() > 2 * small
    after = view.mapToScene(middle.toPoint())
    assert (after.x(), after.y()) == pytest.approx((before.x(), before.y()), abs=0.3)
    view.set_pick(Pick.POINT)
    qtbot.mouseClick(view.viewport(), Left, pos=view.mapFromScene(QPointF(31, 21)))
    assert view.places[0] == pytest.approx((31, 21), abs=0.05)
    wheel(100_000)
    assert view.transform().m11() == pytest.approx(40)
    wheel(-100_000)
    assert view.transform().m11() == pytest.approx(small)


def test_drags_stay_inside_and_small_ones_are_ignored(qtbot, view):
    area = view.viewport()

    def drag(start, end):
        qtbot.mousePress(area, Left, pos=start)
        qtbot.mouseMove(area, end)
        qtbot.mouseRelease(area, Left, pos=end)

    def at(x, y):
        return view.mapFromScene(QPointF(x, y))

    view.set_pick(Pick.BOX)
    drag(at(20, 20), at(21, 20))
    assert view.places == []
    drag(at(20, 20), QPoint(area.width() - 1, area.height() - 1))
    assert view.places[0] == pytest.approx((20, 20, 59.5, 39.5), abs=0.2)
    drag(QPoint(area.width() // 2, 1), at(30, 30))  # 由影像以外開始
    assert len(view.places) == 1
    view.set_pick(Pick.NONE)
    drag(at(10, 10), at(30, 30))
    assert len(view.places) == 1
    view.resize(900, 260)  # 左右有空白
    view.set_pick(Pick.BOX)
    drag(at(20, 20), QPoint(area.width() - 1, at(0, 30).y()))
    assert view.places[1][2] == 59.5
    drag(at(20, 20), QPoint(1, at(0, 30).y()))
    assert view.places[2][2] == -0.5


def test_marks_are_replaced_and_gaps_are_not_joined(view):
    nan = math.nan
    view.show_marks([Mark("#ffffff", [(5, 5), (15, 5), (nan, nan), (35, 5), (45, 5)])])
    shown = view.viewport().grab().toImage()

    def bright(x):
        return min(shown.pixelColor(view.mapFromScene(QPointF(x, 5))).getRgb()[:3]) > 200

    assert bright(10) and bright(40) and not bright(25)
    view.show_marks(())
    shown = view.viewport().grab().toImage()
    assert not bright(10)
