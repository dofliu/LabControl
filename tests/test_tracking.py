"""影片量測：以已知位置的合成影像確認角度、位置、命令的時刻與誤差範圍。影像都是合成的，不是實際拍攝。"""

import math
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from labcontrol.analysis.tracking import (
    Marker,
    Spot,
    TrackError,
    find_marker,
    light_level,
    marker_at,
    pixel_size,
    track,
)
from labcontrol.analysis.video import Frame, open_video

WIDTH, HEIGHT = 240, 200
PIVOT = (120.3, 100.6)
ARM = 70.0
RED, GRAY = (210, 40, 40), (120, 125, 130)


def draw(*spots, radius=9.0, color=RED, back=GRAY, size=(WIDTH, HEIGHT)):
    """以每個像素 8×8 個取樣點計算圓形所佔的比例，位置因此精確到遠小於一個像素。"""
    width, height = size
    image = np.empty((height, width, 3))
    image[:] = back
    offsets = (np.arange(8) - 3.5) / 8
    rows, columns = np.mgrid[0:height, 0:width]
    for x, y in spots:
        share = np.zeros((height, width))
        for dx in offsets:
            for dy in offsets:
                share += np.hypot(columns + dx - x, rows + dy - y) <= radius
        share = share[..., None] / 64
        image = image * (1 - share) + np.array(color) * share
    return image


def pixels(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def on_arm(angle, arm=ARM, pivot=PIVOT):
    return pivot[0] + arm * math.cos(angle), pivot[1] - arm * math.sin(angle)


def frames(images):
    return [Frame(i, pixels(image)) for i, image in enumerate(images)]


def swing(angles, **options):
    return [draw(on_arm(a), **options) for a in angles]


@pytest.fixture(scope="module")
def marker():
    return marker_at(pixels(draw((100, 100))), (100, 100))


# --- 位置 ---


def test_marker_color_and_area(marker):
    assert marker.color == pytest.approx(RED, abs=1)
    assert marker.area == pytest.approx(math.pi * 81, rel=0.03)
    # 選擇標記上的其他位置，結果相同
    assert marker_at(pixels(draw((100, 100))), (105, 96)) == marker


@pytest.mark.parametrize("at", [(100.0, 80.0), (100.5, 80.25), (60.37, 121.81)])
def test_center_is_much_finer_than_a_pixel(marker, at):
    spot = find_marker(pixels(draw(at)), marker)
    assert (spot.x, spot.y) == pytest.approx(at, abs=0.02)


def test_noise_estimate_matches_the_scatter(marker):
    rng = np.random.default_rng(1)
    clean = draw((100.3, 80.7))
    # 影片以 2×2 個像素共用顏色，因此雜訊也以 2×2 為單位
    coarse = rng.normal(0, 8, (200, HEIGHT // 2, WIDTH // 2, 3))
    spots = [find_marker(pixels(clean + n.repeat(2, 0).repeat(2, 1)), marker) for n in coarse]
    scatter = np.std([(s.x, s.y) for s in spots], axis=0).mean()
    claimed = np.mean([s.noise for s in spots])
    assert scatter == pytest.approx(claimed, rel=0.35)
    assert np.mean([(s.x, s.y) for s in spots], axis=0) == pytest.approx((100.3, 80.7), abs=0.03)


@pytest.mark.parametrize("gain", [0.6, 0.8, 1.2])
def test_brightness_does_not_move_the_center(marker, gain):
    spot = find_marker(pixels(draw((100.3, 80.7)) * gain), marker)
    assert (spot.x, spot.y) == pytest.approx((100.3, 80.7), abs=0.03)


def test_blur_does_not_move_the_center(marker):
    soft = ndimage.gaussian_filter(draw((100.3, 80.7)), (2.5, 2.5, 0))
    moving = np.mean([draw((100.3 + d, 80.7)) for d in np.linspace(-7, 7, 29)], axis=0)
    for image in (soft, moving):
        spot = find_marker(pixels(image), marker)
        assert (spot.x, spot.y) == pytest.approx((100.3, 80.7), abs=0.12)


@pytest.mark.parametrize("x", range(100, 142, 2))
def test_boundary_between_two_backgrounds(marker, x):
    back = np.empty((HEIGHT, WIDTH, 3))
    back[:] = GRAY
    back[:, WIDTH // 2 :] = (150, 110, 75)  # 木頭的顏色和紅色有些接近
    spot = find_marker(pixels(draw((x + 0.3, 100.0), back=back)), marker)
    actual = math.hypot(spot.x - x - 0.3, spot.y - 100)
    assert actual <= spot.bias + 2 * math.hypot(spot.noise, 0.15)
    assert actual < 0.8


# --- 不猜測 ---


@pytest.mark.parametrize("cover", [GRAY, (20, 20, 20), (240, 240, 240)])
@pytest.mark.parametrize("width", range(1, 20, 2))
def test_partly_hidden_marker_is_missing_or_within_the_error(marker, cover, width):
    image = draw((100, 80))
    image[:, 110 - width : 118] = cover
    spot = find_marker(pixels(image), marker)
    if isinstance(spot, str):
        assert width > 4
    else:
        assert width < 7
        assert math.hypot(spot.x - 100, spot.y - 80) <= spot.bias + 0.3


@pytest.mark.parametrize(
    ("image", "reason"),
    [
        (draw(), "沒有找到"),
        (draw((60, 60), (150, 120)), "2 個相似"),
        (draw((100, 80), radius=5), "太小"),
        (draw((100, 80), radius=17), "大很多"),
        (draw((100, 80), radius=40), "大很多"),
        (draw((100, 80), color=(40, 160, 60)), "沒有找到"),
        (draw((100, 80), color=(210, 150, 20)), "沒有找到"),
        (draw((100, 80)) * 0.3, "沒有找到"),
        (draw((5, 80)), "邊緣"),
        (draw((100, 194)), "邊緣"),
        (draw((0, 80), radius=11), "太小|邊緣"),
    ],
)
def test_doubtful_images_are_missing(marker, image, reason):
    result = find_marker(pixels(image), marker)
    assert isinstance(result, str)
    assert re.search(reason, result)


def test_small_spots_of_the_same_color_are_ignored(marker):
    image = draw((100, 80))
    image[150:155, 200:205] = RED
    assert find_marker(pixels(image), marker).x == pytest.approx(100, abs=0.02)


def test_region_limits_the_search(marker):
    image = pixels(draw((60.4, 60.2), (150, 120)))
    spot = find_marker(image, marker, (30, 30, 100, 100))
    assert (spot.x, spot.y) == pytest.approx((60.4, 60.2), abs=0.02)
    assert "邊緣" in find_marker(image, marker, (30, 30, 66, 100))


def test_close_neighbor_does_not_pull_the_center(marker):
    image = draw((100, 80))
    image[74:87, 111:114] = RED  # 比標記小很多，但只相隔一個像素
    assert find_marker(pixels(image), marker).x == pytest.approx(100, abs=0.1)


def test_large_image_uses_every_pixel_for_the_center():
    image = pixels(draw((900.3, 500.6), radius=20, size=(1920, 1080)))
    spot = find_marker(image, marker_at(image, (900, 500)))
    assert (spot.x, spot.y) == pytest.approx((900.3, 500.6), abs=0.02)


@pytest.mark.parametrize(
    ("image", "at", "reason"),
    [
        (draw((100, 80), color=(90, 90, 90)), (100, 80), "不夠鮮明"),
        (draw(back=RED), (100, 80), "可能選到背景"),
        (draw((100, 80), radius=3), (100, 80), "不可靠"),
        (draw((5, 80)), (5, 80), "邊緣"),
        (draw((100, 80)), (240, 80), "不在影像中"),
        (draw((100, 80)), (-1, 80), "不在影像中"),
        (draw((100, 80)), (math.nan, 80), "不是一個位置"),
        (draw((100, 80)), 5, "不是一個位置"),
    ],
)
def test_unusable_marker(image, at, reason):
    with pytest.raises(TrackError, match=reason):
        marker_at(pixels(image), at)


@pytest.mark.parametrize("region", [(0, 0, 241, 10), (-1, 0, 5, 5), (5, 5, 5, 9), (0, 9, 5, 3), (1, 2), "a"])
def test_bad_region(marker, region):
    image = pixels(draw((100, 80)))
    with pytest.raises(TrackError, match="不在影像中"):
        find_marker(image, marker, region)
    with pytest.raises(TrackError, match="不在影像中"):
        light_level(image, region)


def test_not_an_rgb_image(marker):
    for image in (np.zeros((9, 9)), np.zeros((9, 9, 3)), np.zeros((9, 9), np.uint8), [1]):
        with pytest.raises(TrackError, match="不是 RGB"):
            find_marker(image, marker)


# --- 角度與位置 ---


def test_angle_direction_zero_and_unit(marker):
    angles = np.linspace(-1.0, 2.0, 7)
    times = np.arange(7) / 240
    result = track(frames(swing(angles)), marker)
    plain = result.angle(times, PIVOT)
    assert plain.value.values == pytest.approx(angles, abs=1e-3)
    assert plain.value.unit == "rad" and plain.notes == ()
    assert plain.value.time == pytest.approx(times)
    down = result.angle(times, PIVOT, zero=(PIVOT[0], PIVOT[1] + 50), clockwise=True)
    assert down.value.values == pytest.approx(-(angles + math.pi / 2), abs=1e-3)
    assert plain.value.to("deg").values[0] == pytest.approx(math.degrees(-1), abs=0.05)


@pytest.mark.parametrize("way", [1, -1])
def test_more_than_one_turn(marker, way):
    angles = way * np.linspace(0, 15, 40)
    result = track(frames(swing(angles)), marker).angle(np.arange(40), PIVOT)
    assert result.value.values == pytest.approx(angles, abs=2e-3)
    assert result.notes == ()


def test_unknown_number_of_turns_is_reported(marker):
    fast = track(frames(swing(np.arange(6) * 2.0)), marker).angle(np.arange(6), PIVOT)
    assert "第 0 格到第 1 格" in fast.notes[0] and "共有 5 處" in fast.notes[0]
    # 每格 0.6 rad，中間 7 格找不到標記，可能多轉了一圈
    images = swing(np.arange(16) * 0.6)
    images[4:11] = [draw()] * 7
    gap = track(frames(images), marker).angle(np.arange(16), PIVOT)
    assert any("第 3 格到第 11 格" in note for note in gap.notes)
    # 慢速時相同的空檔沒有疑問
    images = swing(np.arange(16) * 0.05)
    images[4:11] = [draw()] * 7
    slow = track(frames(images), marker).angle(np.arange(16), PIVOT)
    assert slow.notes == ("第 4 到 10 格沒有結果：沒有找到標記的顏色。",)


def test_missing_frames_are_nan_and_do_not_affect_others(marker):
    angles = np.linspace(0, 1, 12)
    images = swing(angles)
    images[3] = images[4] = images[8] = draw()
    images[6] = draw(on_arm(angles[6]), (30, 30))
    result = track(frames(images), marker)
    angle = result.angle(np.arange(12), PIVOT)
    lost = np.isin(np.arange(12), [3, 4, 6, 8])
    assert (np.isnan(angle.value.values) == lost).all()
    assert (np.isnan(angle.error.values) == lost).all()
    assert angle.value.values[~lost] == pytest.approx(angles[~lost], abs=1e-3)
    assert [note.split("沒有")[0] for note in angle.notes] == ["第 3 到 4 格", "第 6 格", "第 8 格"]
    assert "2 個相似" in angle.notes[1]


def test_wrong_object_away_from_the_circle_is_refused(marker):
    angles = np.linspace(0, 1, 9)
    images = swing(angles)
    images[5] = draw((60, 40))  # 標記消失，而且出現相同的顏色
    result = track(frames(images), marker)
    assert result.reasons[5] == ""
    angle = result.angle(np.arange(9), PIVOT)
    assert np.flatnonzero(np.isnan(angle.value.values)).tolist() == [5]
    assert "第 5 格沒有結果：和轉軸的距離不合理" in angle.notes[0]


def test_wrong_pivot_is_within_the_error_or_pointed_out(marker):
    angles = np.linspace(-1.5, 1.5, 40)
    result = track(frames(swing(angles)), marker)
    near = result.angle(np.arange(40), (PIVOT[0] + 0.7, PIVOT[1] - 0.7), pivot_error=1)
    assert near.notes == ()
    assert (np.abs(near.value.values - angles) <= near.error.values).all()
    wrong = result.angle(np.arange(40), (PIVOT[0] + 4, PIVOT[1]), pivot_error=1)
    assert "轉軸的位置可能不準" in wrong.notes[0]


def test_part_of_a_video_uses_the_times_of_the_whole(marker):
    images = frames(swing(np.linspace(0, 1, 10)))[4:7]
    times = np.arange(10) / 240
    result = track(images, marker)
    assert result.angle(times, PIVOT).value.time == pytest.approx(times[4:7])
    with pytest.raises(TrackError, match="第 6 格"):
        result.angle(times[:6], PIVOT)


def test_position_in_meters(marker):
    places = [(50.2, 60.4), (100.7, 80.1)]
    result = track(frames([draw(p) for p in places]), marker)
    scale = pixel_size((10, 20), (40, 60), 0.1)  # 相距 50 個像素
    assert scale == pytest.approx(0.002)
    x, y = result.position([0, 1], origin=(50, 60), scale=scale, names=("水平", "垂直"))
    assert x.value.values == pytest.approx([0.0004, 0.1014], abs=5e-5)
    assert y.value.values == pytest.approx([-0.0008, -0.0402], abs=5e-5)
    assert (x.value.name, y.value.name, x.value.unit, x.error.unit) == ("水平", "垂直", "m", "m")
    raw, _ = result.position([0, 1])
    assert raw.value.unit is None and raw.value.values == pytest.approx([50.2, 100.7], abs=0.02)
    assert x.error.values == pytest.approx(raw.error.values * scale)


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        (lambda t: t.angle([0, 1], (100, 82)), "只相距"),
        (lambda t: t.angle([0, 1], PIVOT, zero=PIVOT), "太靠近轉軸"),
        (lambda t: t.angle([0, 1], None), "不是一個位置"),
        (lambda t: t.angle([0, 1], PIVOT, pivot_error=-1), "0 以上"),
        (lambda t: t.position([0, 1], scale=0), "大於 0"),
        (lambda t: t.light_changes([0, 1]), "沒有指定指示燈"),
        (lambda t: pixel_size((0, 0), (3, 3), 1), "太近"),
        (lambda t: pixel_size((0, 0), (30, 3), math.inf), "大於 0"),
    ],
)
def test_bad_settings(marker, call, reason):
    result = track(frames([draw((100, 80)), draw((101, 80))]), marker)
    with pytest.raises(TrackError, match=reason):
        call(result)


def test_result_is_the_same_in_another_thread(marker):
    # 介面在背景執行緒追蹤，顯示的程式則在主執行緒執行
    rng = np.random.default_rng(5)
    clean = swing(np.linspace(0, 1, 12))
    images = frames([image + rng.normal(0, 4, image.shape) for image in clean])
    here, there = track(images, marker), []
    worker = threading.Thread(target=lambda: there.append(track(images, marker)))
    worker.start()
    worker.join()
    for name in ("x", "y", "noise", "bias"):
        assert np.array_equal(getattr(here, name), getattr(there[0], name))


def test_nothing_to_measure(marker):
    with pytest.raises(TrackError, match="沒有任何影格"):
        track([], marker)
    empty = track(frames([draw()] * 3), marker)
    assert empty.notes == ("第 0 到 2 格沒有結果：沒有找到標記的顏色。",)
    with pytest.raises(TrackError, match="沒有任何一格"):
        empty.angle([0, 1, 2], PIVOT)
    with pytest.raises(ValueError):
        empty.x[0] = 1


# --- 指示燈 ---

LAMP = (20, 150, 32, 162)


def lit_frames(shares, *, noise=0.0, ambient=None):
    """``shares`` 是每一格曝光期間燈亮的比例；光的強度相加後再換成像素值。"""
    rng = np.random.default_rng(2)
    base = (draw((100, 80)) / 255) ** 2.2
    result = []
    for i, share in enumerate(shares):
        light = base.copy()
        light[152:160, 22:30] += share * np.array([0.1, 0.7, 0.1])
        light *= 1 if ambient is None else ambient[i]
        image = 255 * np.clip(light, 0, 1) ** (1 / 2.2)
        result.append(image + (rng.normal(0, noise, image.shape) if noise else 0))
    return frames(result)


@pytest.mark.parametrize("noise", [0, 6])
@pytest.mark.parametrize("on", [5.02, 5.3, 5.49, 5.51, 5.8, 5.98])
def test_light_time_contains_the_actual_time(marker, on, noise):
    # 第 k 格由 k 曝光到 k+1，時刻以曝光的中央表示
    shares = [min(max(k + 1 - on, 0), 1) for k in range(14)]
    result = track(lit_frames(shares, noise=noise), marker, light=LAMP)
    (change,) = result.light_changes((np.arange(14) + 0.5) / 240)
    assert change.on
    assert change.earliest - 1e-4 <= on / 240 <= change.latest + 1e-4
    assert change.error == pytest.approx(0.5 / 240)
    assert abs(change.time - on / 240) <= change.error + 1e-4


def test_every_change_of_the_light(marker):
    shares = [0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0]
    changes = track(lit_frames(shares), marker, light=LAMP).light_changes(np.arange(11.0))
    assert [(c.on, c.index) for c in changes] == [(True, 2), (False, 5), (True, 7), (False, 8)]
    assert (changes[1].earliest, changes[1].latest) == (4, 5)


@pytest.mark.parametrize("shares", [[0, 0, 1, 1, 0, 1], [1, 1, 1, 0, 0, 1, 0, 0]])
def test_light_state_of_every_frame(marker, shares):
    images = lit_frames([0, *shares])[1:]  # 追蹤的影格不是由 0 開始
    lit = track(images, marker, light=LAMP).light_on(np.arange(9.0), "燈")
    assert lit.values.tolist() == [bool(share) for share in shares]
    assert (lit.name, lit.values.dtype) == ("燈", bool)
    assert lit.time.tolist() == list(range(1, len(shares) + 1))


@pytest.mark.parametrize("shares", [[0] * 20, [1] * 20, list(np.linspace(0, 1, 20))])
def test_no_clear_change_is_refused(marker, shares):
    result = track(lit_frames(shares, noise=5), marker, light=LAMP)
    with pytest.raises(TrackError, match="分不出亮與暗"):
        result.light_changes(np.arange(20.0))


def test_room_light_is_not_the_indicator(marker):
    ambient = [0.6] * 6 + [1.0] * 6
    result = track(lit_frames([0.3] * 12, ambient=ambient), marker, light=LAMP)
    with pytest.raises(TrackError, match="分不出亮與暗"):
        result.light_changes(np.arange(12.0))


def test_light_level_is_linear():
    image = np.zeros((64, 64, 3), np.uint8)
    image[16:32, 16:32] = 186  # 186/255 的 2.2 次方約是一半的光
    inside, around = light_level(image, (16, 16, 32, 32))
    assert inside == pytest.approx(0.5, abs=0.002) and around == 0
    image[:16, 16:32] = 255  # 在範圍的正上方，屬於其他部分
    assert light_level(image, (16, 16, 32, 32))[1] == pytest.approx(4 / 60)


# --- 由影片檔走完 ---


def servo_video(path, count=90, rate=240, on=0.05, delay=0.03, speed=10.0):
    """燈亮後經過延遲，以固定的速度轉到 1.2 rad；曝光的期間內取 8 個時刻平均。"""
    from test_video import even, record

    def angle(t):
        return float(np.clip((t - on - delay) * speed, 0, 1.2))

    rng = np.random.default_rng(4)
    images = []
    for k in range(count):
        moments = (k + (np.arange(8) - 3.5) / 8 * 0.5) / rate  # 曝光是一格的一半
        still = angle(moments[0]) == angle(moments[-1])
        used = moments[:1] if still else moments
        image = np.mean([draw(on_arm(angle(t))) for t in used], axis=0)
        image[150:162, 20:32] = 30 + 200 * np.mean(moments >= on) ** (1 / 2.2)
        image = ndimage.gaussian_filter(image, (0.8, 0.8, 0)) * (1 + 0.1 * math.sin(k / 9))
        images.append(pixels(image + rng.normal(0, 4, image.shape)))
    images[40][:] = GRAY  # 這一格被遮住
    record(path, even(count), images=images)
    return angle


def test_from_a_slow_motion_file(tmp_path):
    pytest.importorskip("av")
    angle = servo_video(tmp_path / "a.mp4")
    video = open_video(tmp_path / "a.mp4")
    times = video.times_at(240)
    marker = marker_at(video.frame(0).image, on_arm(0))
    result = track(video.frames(), marker, light=(20, 150, 32, 162))
    measured = result.angle(times, PIVOT, pivot_error=0)
    found = np.isfinite(measured.value.values)
    assert np.flatnonzero(~found).tolist() == [40]
    actual = np.array([angle(t) for t in times])
    difference = np.abs(measured.value.values - actual)[found]
    assert np.mean(difference <= measured.error.values[found]) >= 0.95
    assert difference.max() < 0.01  # 約 0.6 度
    change = result.light_changes(times)[0]
    assert change.earliest <= 0.05 <= change.latest


def test_example_in_the_guide(tmp_path, monkeypatch, capsys):
    pytest.importorskip("av")
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 影片量測\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    servo_video(tmp_path / "舵臂.mp4")
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == section.split("```text\n")[1].split("```")[0]


def test_types_are_plain(marker):
    assert isinstance(marker, Marker)
    assert isinstance(find_marker(pixels(draw((100, 80))), marker), Spot)
