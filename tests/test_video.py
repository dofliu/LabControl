"""讀取影片：以程式產生的影片確認每一格的內容、時刻與方向。影片都是合成的，不是實際拍攝。"""

import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from labcontrol.analysis.video import VideoError, _examined, _spacing, open_video
from labcontrol.core.errors import MissingDependencyError

av = pytest.importorskip("av")

WIDTH, HEIGHT, CELL = 160, 96, 32
BITS = 10
BASE = Fraction(1, 90000)


def picture(number):
    """以 10 個黑白方格寫出二進位的編號，因此可以由影像獨立得知是哪一格。"""
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[64:] = (200, 50, 20)
    for bit in range(BITS):
        row, column = divmod(bit, 5)
        if number >> bit & 1:
            image[row * CELL : (row + 1) * CELL, column * CELL : (column + 1) * CELL] = 255
    return image


def number_in(image):
    centers = [divmod(bit, 5) for bit in range(BITS)]
    return sum(
        int(image[r * CELL + CELL // 2, c * CELL + CELL // 2].mean() > 128) << bit
        for bit, (r, c) in enumerate(centers)
    )


def record(path, ticks, *, base=BASE, codec="libx264", aspect=None, images=None, metadata=None, options=None):
    """``ticks`` 是每一格的時刻，單位是 ``base``。"""
    moved = {"movflags": "use_metadata_tags"} if metadata else {}
    images = images or [picture(i) for i in range(len(ticks))]
    with av.open(str(path), "w", options=moved) as container:
        container.metadata.update(metadata or {})
        stream = container.add_stream(codec, rate=30, options=options or {})
        context = stream.codec_context
        context.height, context.width = images[0].shape[:2]
        context.pix_fmt = "yuvj420p" if codec == "mjpeg" else "yuv420p"
        stream.time_base = context.time_base = base
        if aspect:
            context.sample_aspect_ratio = aspect
        for tick, image in zip(ticks, images, strict=True):
            frame = av.VideoFrame.from_ndarray(image, "rgb24").reformat(format=context.pix_fmt)
            frame.pts, frame.time_base = tick, base
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path


def even(count, rate=30):
    return [i * 90000 // rate for i in range(count)]


def patched(path, target, change):
    data = bytearray(path.read_bytes())
    change(data)
    target.write_bytes(data)
    return target


# --- 內容與時刻 ---


@pytest.mark.parametrize("name", ["a.mp4", "a.mov", "a.mkv", "a.avi", "a.ts"])
def test_every_frame_has_its_own_picture_and_time(tmp_path, name):
    count = 100
    codec, base = ("mjpeg", Fraction(1, 30)) if name == "a.avi" else ("libx264", BASE)
    ticks = list(range(count)) if name == "a.avi" else even(count)
    video = open_video(record(tmp_path / name, ticks, codec=codec, base=base))
    assert (len(video), video.width, video.height) == (count, WIDTH, HEIGHT)
    frames = list(video.frames())
    assert [f.index for f in frames] == list(range(count))
    assert [number_in(f.image) for f in frames] == list(range(count))
    rounding = 5.1e-4 if name == "a.mkv" else 1e-12  # MKV 的時刻只精確到 1 ms
    assert video.recorded_times() == pytest.approx(np.arange(count) / 30, abs=rounding)
    assert video.file_rate == pytest.approx(30, rel=2e-4)
    assert video.missing == 0 and video.notes == ()


def test_uneven_times_are_kept_exactly(tmp_path):
    rng = np.random.default_rng(3)
    ticks = [int(t) for t in np.cumsum(rng.integers(900, 9000, 60))]
    video = open_video(record(tmp_path / "a.mp4", ticks))
    expected = [(t - ticks[0]) / 90000 for t in ticks]
    assert video.recorded_times() == pytest.approx(expected, abs=1e-12)
    assert [number_in(f.image) for f in video.frames()] == list(range(60))
    assert video.interval is None and video.missing == 0
    assert video.file_rate == pytest.approx(59 / expected[-1])
    assert "不固定" in video.notes[0] and "平均每秒" in video.describe()
    with pytest.raises(VideoError, match="間隔不固定"):
        video.times_at(240)


@pytest.mark.parametrize("name", ["a.mp4", "a.mkv", "a.ts"])
def test_any_frame_can_be_read_directly(tmp_path, name):
    options = {"g": "24", "bf": "3"}
    video = open_video(record(tmp_path / name, even(100), options=options))
    for index in (0, 99, 1, 23, 24, 25, 50, np.int64(73)):
        frame = video.frame(index)
        assert (frame.index, number_in(frame.image)) == (index, index)
    part = list(video.frames(37, 61))
    assert [number_in(f.image) for f in part] == [f.index for f in part] == list(range(37, 61))
    assert [f.index for f in video.frames(97)] == [97, 98, 99]


def test_colors_and_read_only_results(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(3), options={"crf": "1"}))
    frame = video.frame(0)
    assert frame.image.dtype == np.uint8
    assert np.abs(frame.image[70:90, 10:150].astype(int) - (200, 50, 20)).max() <= 6
    with pytest.raises(ValueError):
        frame.image[0, 0] = 0
    for times in (video.file_times, video.times_at(240)):
        with pytest.raises(ValueError):
            times[0] = 1


def test_two_readers_do_not_disturb_each_other(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(20)))
    first, second = video.frames(), video.frames(10)
    for i in range(10):
        assert number_in(next(first).image) == i
        assert number_in(next(second).image) == 10 + i


def test_frames_cut_by_an_editor_are_not_counted(tmp_path):
    # 手機剪去開頭時，檔案仍保留那些影格，只以 elst（ISO 14496-12）指出由哪裡開始播放
    source = record(tmp_path / "a.mp4", even(60))

    def change(data):
        entry = data.index(b"elst") + 12
        length, start = struct.unpack_from(">Ii", data, entry)
        media = data.index(b"mdhd") + 16
        movie = data.index(b"mvhd") + 16
        scale, movie_scale = (struct.unpack_from(">I", data, at)[0] for at in (media, movie))
        struct.pack_into(
            ">Ii", data, entry, length - 25 * movie_scale // 30, start + 25 * scale // 30
        )

    video = open_video(patched(source, tmp_path / "b.mp4", change))
    assert [number_in(f.image) for f in video.frames()] == list(range(25, 60))
    assert video.recorded_times() == pytest.approx(np.arange(35) / 30, abs=1e-12)
    assert number_in(video.frame(7).image) == 32 and video.notes == ()


# --- 拍攝影格率 ---


def test_slow_motion_needs_the_rate_from_the_user(tmp_path):
    # 以 240 fps 拍攝、存成 30 fps：檔案的時間是實際的 8 倍
    video = open_video(record(tmp_path / "a.mp4", even(49)))
    assert video.recorded_times()[-1] == pytest.approx(1.6)
    assert video.times_at(240) == pytest.approx(np.arange(49) / 240, abs=1e-12)
    assert video.times_at(30) == pytest.approx(video.recorded_times(), abs=1e-12)
    assert not hasattr(video, "times")


def test_missing_frames_leave_a_gap(tmp_path):
    kept = [i for i in range(60) if i not in (20, 40, 41)]
    video = open_video(record(tmp_path / "a.mp4", [3000 * i for i in kept]))
    assert video.missing == 3 and "缺少 3 格" in video.notes[0]
    assert video.file_rate == pytest.approx(30)
    assert video.times_at(120) == pytest.approx(np.array(kept) / 120, abs=1e-12)


def test_times_rounded_to_milliseconds_do_not_bias_the_rate(tmp_path):
    # 33、33、34 ms：以中位數計算會有 1% 的誤差
    video = open_video(record(tmp_path / "a.mkv", even(301)))
    assert video.times_at(240)[-1] == pytest.approx(300 / 240, rel=1e-4)


@pytest.mark.parametrize(
    ("gaps", "expected"),
    [
        ([1, 1, 1], (1, 0)),
        ([1, 3, 1, 2], (1, 3)),
        ([1.1, 0.9, 1.0, 2.0], (1, 1)),  # 手機的時刻有少量抖動
        ([1, 1.5, 1, 1], (None, 0)),
        ([1, 1, 5], (1, 4)),
        ([2, 2, 2, 3], (None, 0)),
        ([], (None, 0)),
        ([2, 2, 2, 0.2], (None, 0)),
    ],
)
def test_spacing(gaps, expected):
    interval, missing = _spacing(np.cumsum([0, *gaps]) * 0.01)
    assert missing == expected[1]
    assert interval == (None if expected[0] is None else pytest.approx(0.01 * expected[0]))


def test_long_gap_among_times_rounded_to_milliseconds():
    kept = np.array([*range(60), *range(90, 150)])  # 以 33 ms 計算時，30 格的空檔會變成 30.3 格
    interval, missing = _spacing(np.round(kept / 30, 3))
    assert missing == 30 and interval == pytest.approx(1 / 30, rel=2e-4)


def test_file_with_another_rate(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(50, rate=25)))
    assert video.file_rate == pytest.approx(25)
    assert video.times_at(120) == pytest.approx(np.arange(50) / 120, abs=1e-12)


@pytest.mark.parametrize("rate", [0, -30, float("nan"), float("inf"), "快", None, True])
def test_bad_capture_rate(tmp_path, rate):
    video = open_video(record(tmp_path / "a.mp4", even(3)))
    with pytest.raises(VideoError, match="拍攝影格率"):
        video.times_at(rate)


@pytest.mark.parametrize(("stated", "warned"), [("240.000000", True), ("30.0", False)])
def test_rate_stated_by_the_phone_is_only_a_hint(tmp_path, stated, warned):
    metadata = {"com.android.capture.fps": stated}
    video = open_video(record(tmp_path / "a.mp4", even(10), metadata=metadata))
    assert video.stated_rate == float(stated)
    assert any("慢動作" in note for note in video.notes) is warned
    assert video.file_times[-1] == pytest.approx(0.3)  # 不自動換算


def test_missing_frames_are_not_slow_motion(tmp_path):
    ticks = [3000 * i for i in range(20) if i not in (5, 9)]
    video = open_video(
        record(tmp_path / "a.mp4", ticks, metadata={"com.android.capture.fps": "30"})
    )
    assert video.missing == 2 and len(video.notes) == 1


@pytest.mark.parametrize("stated", ["abc", "0", "nan", "-1"])
def test_meaningless_stated_rate_is_ignored(tmp_path, stated):
    metadata = {"com.android.capture.fps": stated}
    video = open_video(record(tmp_path / "a.mp4", even(10), metadata=metadata))
    assert video.stated_rate is None and video.notes == ()


def test_single_frame(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", [0]))
    assert len(video) == 1 and video.file_rate is None
    assert video.times_at(240).tolist() == video.recorded_times().tolist() == [0]
    assert video.describe() == "160×96，1 格"


def test_describe(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(31)))
    assert video.describe() == "160×96，31 格，檔案每秒 30 格，長 1 秒"


# --- 方向 ---

CORNERS = {"紅": (255, 0, 0), "綠": (0, 255, 0), "藍": (0, 0, 255), "白": (255, 255, 255)}


def corner_names(image):
    """左上、右上、左下、右下的顏色。"""
    found = []
    for y, x in ((8, 8), (8, -8), (-8, 8), (-8, -8)):
        distance = {n: np.abs(image[y, x].astype(int) - c).sum() for n, c in CORNERS.items()}
        found.append(min(distance, key=distance.get))
    return "".join(found)


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        ((1, 0, 0, 1), "紅綠藍白"),
        ((0, 1, -1, 0), "藍紅白綠"),  # 順時針 90 度
        ((-1, 0, 0, -1), "白藍綠紅"),
        ((0, -1, 1, 0), "綠白紅藍"),  # 逆時針 90 度
        ((-1, 0, 0, 1), "綠紅白藍"),  # 左右相反
        ((0, 1, 1, 0), "紅藍綠白"),
    ],
)
def test_orientation(tmp_path, matrix, expected):
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    half = (slice(0, 48), slice(48, None)), (slice(0, 80), slice(80, None))
    for color, (row, column) in zip(
        CORNERS.values(), ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True
    ):
        image[half[0][row], half[1][column]] = color
    source = record(tmp_path / "a.mp4", even(3), images=[image] * 3)
    video = open_video(with_matrix(source, tmp_path / "b.mp4", matrix))
    sideways = matrix[0] == 0
    assert (video.width, video.height) == ((HEIGHT, WIDTH) if sideways else (WIDTH, HEIGHT))
    shown = video.frame(1).image
    assert shown.shape == (video.height, video.width, 3)
    assert corner_names(shown) == expected


def with_matrix(source, target, matrix):
    """依 ISO 14496-12 修改 tkhd 的矩陣（a b u c d v x y w，16.16 定點數）。"""

    def change(data):
        a, b, c, d = (round(v * 65536) for v in matrix)
        struct.pack_into(">5i", data, data.index(b"tkhd") + 44, a, b, 0, c, d)

    return patched(source, target, change)


@pytest.mark.parametrize("matrix", [(0.8, 0.6, -0.6, 0.8), (0.97, 0.24, -0.24, 0.97), (1, 1, -1, 1), (2, 0, 0, 1)])
def test_other_rotations_are_refused(tmp_path, matrix):
    source = record(tmp_path / "a.mp4", even(3))
    with pytest.raises(VideoError, match="90 度|正方形"):
        open_video(with_matrix(source, tmp_path / "b.mp4", matrix))


def test_pixels_that_are_not_square_are_refused(tmp_path):
    path = record(tmp_path / "a.mp4", even(3), aspect=Fraction(4, 3))
    with pytest.raises(VideoError, match=r"1\.333 倍"):
        open_video(path)


# --- 損壞與不支援 ---


def test_damaged_file_is_not_taken_as_the_end(tmp_path):
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8) for _ in range(60)]
    source = record(tmp_path / "a.mp4", even(60), images=images)

    def change(data):
        middle = len(data) // 2
        data[middle : middle + 6000] = rng.integers(0, 256, 6000, np.uint8).tobytes()

    video = open_video(patched(source, tmp_path / "b.mp4", change))
    seen = []
    with pytest.raises(VideoError, match="檔案可能損壞") as caught:
        seen.extend(f.index for f in video.frames())
    assert seen == list(range(len(seen))) and 0 < len(seen) < 60
    assert f"第 {len(seen)} 格" in str(caught.value)


def index_first(source, target):
    """把索引移到檔案的開頭，截斷後才能開啟；傳回每一格的（位置、大小、時刻），依存放的順序。"""
    with av.open(str(source)) as old, av.open(
        str(target), "w", options={"movflags": "faststart"}
    ) as new:
        stream = new.add_stream_from_template(old.streams.video[0])
        for packet in old.demux(video=0):
            if packet.dts is not None:
                packet.stream = stream
                new.mux(packet)
    return stored(target)


def stored(path):
    with av.open(str(path)) as container:
        return [(p.pos, p.size, p.pts) for p in container.demux(video=0) if p.size]


def cut(source, target, length):
    target.write_bytes(source.read_bytes()[:length])
    return open_video(target)


# 截斷的位置由每一格的位置決定，不使用檔案長度的比例：
# 負載高時編碼的結果可能不同，固定的比例偶爾會剛好切在兩格之間。


def test_file_cut_inside_a_frame_is_refused(tmp_path):
    packets = index_first(record(tmp_path / "a.mp4", even(200)), tmp_path / "f.mp4")
    for kept in (105, 106, 107, 108):  # 涵蓋被其他影格參考與沒有被參考的影格
        position, size, _ = packets[kept]
        for part in {1, size // 2, size - 1}:
            video = cut(tmp_path / "f.mp4", tmp_path / "b.mp4", position + part)
            assert len(video) == kept + 1
            assert f"檔案記載 200 格，只找到 {kept + 1} 格" in video.notes[0]
            assert "1 格的資料不完整" in video.notes[1]
            with pytest.raises(VideoError, match="不完整"):
                list(video.frames())


def test_file_cut_between_frames_keeps_the_complete_frames(tmp_path):
    packets = index_first(record(tmp_path / "a.mp4", even(200)), tmp_path / "f.mp4")
    whole = open_video(tmp_path / "f.mp4")
    expected = {round(t * 30): f.image for t, f in zip(whole.file_times, whole.frames(), strict=True)}
    first = packets[0][2]
    for kept in (105, 106, 107, 108):
        video = cut(tmp_path / "f.mp4", tmp_path / "b.mp4", packets[kept][0])
        assert f"檔案記載 200 格，只找到 {kept} 格" in video.notes[0]
        assert not any("資料不完整" in note for note in video.notes)
        numbers = [round((stamp - first) / 3000) for stamp in sorted(p[2] for p in packets[:kept])]
        frames = list(video.frames())
        assert [number_in(f.image) for f in frames] == numbers
        assert all(np.array_equal(f.image, expected[n]) for f, n in zip(frames, numbers, strict=True))


@pytest.mark.parametrize(
    ("name", "codec"),
    [("a.mp4", "mjpeg"), ("a.mp4", "libvpx-vp9"), ("a.avi", "mjpeg"), ("a.avi", "libx264")],
)
def test_partial_picture_is_not_returned(tmp_path, name, codec):
    """這些編碼解開不完整的資料時不一定回報錯誤，只有畫面的一部分是正確的。"""
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8) for _ in range(12)]
    source = record(
        tmp_path / name, list(range(12)), codec=codec, base=Fraction(1, 30), images=images,
        options={"bf": "0"} if codec == "libx264" else None,
    )  # fmt: skip
    packets = stored(source)
    if name == "a.mp4":
        source = tmp_path / "f.mp4"
        packets = index_first(tmp_path / name, source)
    expected = [f.image for f in open_video(source).frames()]
    position, size, _ = packets[8]
    for part in (size // 4, size // 2, size - 200):
        video = cut(source, tmp_path / f"b{name}", position + part)
        assert len(video) == 9
        assert any("1 格的資料不完整" in note for note in video.notes)
        seen = []
        with pytest.raises(VideoError, match="不能讀取"):
            seen.extend(f.image for f in video.frames())
        assert 0 < len(seen) <= 8
        assert all(np.array_equal(a, b) for a, b in zip(seen, expected, strict=False))
        with pytest.raises(VideoError, match="第 8 格不能讀取"):
            video.frame(8)


def test_frame_marked_as_damaged_is_refused(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(3)))
    with pytest.raises(VideoError, match="第 2 格不能讀取"):
        video._image(SimpleNamespace(is_corrupt=True), 2)


def test_joined_files_are_not_taken_as_cut(tmp_path):
    """接在一起的 TS，交界的影格帶有不完整的標記，但資料是完整的。"""
    parts = record(tmp_path / "a.ts", even(10)), record(tmp_path / "b.ts", even(60)[50:])
    (tmp_path / "c.ts").write_bytes(b"".join(p.read_bytes() for p in parts))
    with av.open(str(tmp_path / "c.ts")) as container:
        assert any(p.is_corrupt for p in container.demux(video=0) if p.size)
    video = open_video(tmp_path / "c.ts")
    assert [number_in(f.image) for f in video.frames()] == [*range(10), *range(10)]
    assert not any("不完整" in note for note in video.notes)


def test_size_must_not_change(tmp_path):
    big = [np.repeat(np.repeat(picture(i), 2, axis=0), 2, axis=1) for i in range(10)]
    parts = record(tmp_path / "a.ts", even(10)), record(tmp_path / "b.ts", even(60)[50:], images=big)
    (tmp_path / "c.ts").write_bytes(b"".join(p.read_bytes() for p in parts))
    with pytest.raises(VideoError, match="大小和前面不同"):
        list(open_video(tmp_path / "c.ts").frames())


def test_interlaced_video_is_pointed_out(tmp_path):
    path = record(tmp_path / "a.mp4", even(5), options={"flags": "+ildct+ilme"})
    assert any("交錯" in note for note in open_video(path).notes)


def test_avi_counts_are_not_trusted(tmp_path):
    # AVI 以 1/60 秒為單位時，檔頭的格數會是實際的兩倍
    ticks = list(range(0, 80, 2))
    path = record(tmp_path / "a.avi", ticks, base=Fraction(1, 60), codec="mjpeg")
    video = open_video(path)
    assert len(video) == 40 and video.notes == ()
    assert [number_in(f.image) for f in video.frames()] == list(range(40))


@pytest.mark.parametrize(
    ("stamps", "reason"), [([0, None, 2], "沒有記錄"), ([0, 1, 1], "時刻相同"), ([], "沒有任何影格")]
)
def test_unusable_times(stamps, reason):
    packets = [
        SimpleNamespace(size=1, is_discard=False, is_corrupt=False, pts=p)
        for p in stamps
    ]
    stream = SimpleNamespace(metadata={}, frames=0, time_base=BASE)
    container = SimpleNamespace(
        metadata={}, format=SimpleNamespace(name="avi"), demux=lambda stream: packets
    )
    with pytest.raises(VideoError, match=reason):
        _examined(av, Path("a.avi"), container, stream)


def test_file_changed_after_opening(tmp_path):
    video = open_video(record(tmp_path / "a.mp4", even(20)))
    record(tmp_path / "a.mp4", [i * 3000 + 1500 * (i > 5) for i in range(20)])
    with pytest.raises(VideoError, match="第 6 格不能讀取"):
        list(video.frames())
    (tmp_path / "a.mp4").unlink()
    with pytest.raises(VideoError, match="第 0 格"):
        video.frame(0)


def test_not_a_video(tmp_path):
    with pytest.raises(VideoError, match="不存在"):
        open_video(tmp_path / "沒有.mp4")
    with pytest.raises(VideoError, match="不存在"):
        open_video(tmp_path)
    text = tmp_path / "文字.mp4"
    text.write_text("這不是影片" * 100, encoding="utf-8")
    with pytest.raises(VideoError, match="不能當成影片讀取"):
        open_video(text)


def test_playlists_do_not_open_other_files(tmp_path):
    record(tmp_path / "a.ts", even(30))
    playlist = tmp_path / "b.m3u8"
    playlist.write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\na.ts\n#EXT-X-ENDLIST\n", encoding="ascii"
    )
    with av.open(str(playlist)) as container:  # 不加限制時真的會開啟
        assert next(container.decode(video=0))
    with pytest.raises(VideoError, match="不能當成影片讀取"):
        open_video(playlist)


def test_sound_only_and_no_times(tmp_path):
    with av.open(str(tmp_path / "s.mp4"), "w") as container:
        stream = container.add_stream("aac", rate=48000)
        sound = av.AudioFrame.from_ndarray(np.zeros((1, 4096), np.float32), "fltp", "mono")
        sound.sample_rate = 48000
        container.mux(stream.encode(sound))
        container.mux(stream.encode(None))
    with pytest.raises(VideoError, match="沒有影像"):
        open_video(tmp_path / "s.mp4")


@pytest.mark.parametrize(
    "span", [(-1, None), (20, None), (5, 5), (5, 21), (1.0, None), (True, None), (0, 2.5)]
)
def test_bad_ranges_are_refused_at_once(tmp_path, span):
    video = open_video(record(tmp_path / "a.mp4", even(20)))
    with pytest.raises(VideoError):
        video.frames(*span)  # 還沒有開始讀取就拒絕
    with pytest.raises(VideoError, match="使用 0 到 19"):
        video.frame(20)


def test_name_with_chinese_and_relative_path(tmp_path, monkeypatch):
    record(tmp_path / "擺動 測試.mp4", even(5))
    monkeypatch.chdir(tmp_path)
    video = open_video("擺動 測試.mp4")
    monkeypatch.chdir("/")
    assert number_in(video.frame(4).image) == 4


# --- 選用套件 ---


def test_without_pyav(tmp_path, monkeypatch):
    path = record(tmp_path / "a.mp4", even(3))
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(MissingDependencyError, match="PyAV") as caught:
        open_video(path)
    assert "pip install av" in str(caught.value)


def test_importing_the_module_does_not_load_pyav():
    code = "import sys, labcontrol.analysis.video; assert 'av' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_example_in_the_guide(tmp_path, monkeypatch, capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 讀取影片\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    record(tmp_path / "擺動.mp4", even(49), metadata={"com.android.capture.fps": "240.000000"})
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == section.split("```text\n")[1].split("```")[0]
