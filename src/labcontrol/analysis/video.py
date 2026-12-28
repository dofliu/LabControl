"""讀取影片：逐格取得影像與時刻，並由使用者指定實際的拍攝影格率。

慢動作影片的檔案時間可能和拍攝時不同，檔案本身無法證明是哪一種，因此沒有預設的時間：
使用者確認後，以 ``Video.recorded_times`` 或 ``Video.times_at`` 取得時刻。

需要選用套件 PyAV。只有開啟影片時才載入它，沒有安裝時其他功能不受影響。
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from labcontrol.core.errors import LabControlError, MissingDependencyError

_FORMATS = "mov,mp4,matroska,webm,avi,mpegts"
"""只接受影片檔。播放清單會讓程式庫再開啟內容所指的其他檔案或網址。"""

_CAPTURE_RATE_KEY = "com.android.capture.fps"
_UNEVEN = 0.25  # 各格的間隔和整數倍相差的上限，單位是一格
_SAME_RATE = 0.02  # 兩個影格率相差不到這個比例時視為相同
_FIXED = "以其他軟體重新輸出成 MP4（H.264），影格率保持不變"


class VideoError(LabControlError):
    """影片不能讀取，或不能確定每一格的時刻。"""


@dataclass(frozen=True, eq=False)
class Frame:
    """一格影像。``image`` 是唯讀的 RGB，維度為（高、寬、3），已依檔案的記載轉正。"""

    index: int
    image: np.ndarray


@dataclass(frozen=True, eq=False)
class Video:
    """影片的內容，由 ``open_video`` 建立。編號由 0 開始，依播放的順序。

    ``file_times`` 是檔案所寫的時刻（秒），由第一格起算；慢動作影片不一定是實際的時間。
    ``interval`` 是檔案中相鄰兩格的間隔（秒），影格率不固定或只有一格時是 None。
    ``missing`` 是依間隔推算缺少的格數。``stated_rate`` 是檔案記載的拍攝影格率，
    大多數的檔案沒有；它只供參考，仍須由使用者確認。
    """

    path: Path
    width: int
    height: int
    file_times: np.ndarray
    interval: float | None
    missing: int
    stated_rate: float | None
    notes: tuple[str, ...]
    _stamps: tuple[int, ...]
    _turn: np.ndarray
    _broken: frozenset[int]  # 資料不完整的影格，解碼後的影像可能只有一部分正確

    def __len__(self) -> int:
        return len(self._stamps)

    @property
    def file_rate(self) -> float | None:
        """檔案的影格率；影格率不固定時是平均值，只有一格時是 None。"""
        if self.interval is not None:
            return 1 / self.interval
        return (len(self) - 1) / float(self.file_times[-1]) if len(self) > 1 else None

    def describe(self) -> str:
        """大小、格數與檔案的影格率，例如「1920×1080，480 格，檔案每秒 30 格，長 15.967 秒」。"""
        text = f"{self.width}×{self.height}，{len(self)} 格"
        if self.file_rate is None:
            return text
        kind = "" if self.interval is not None else "平均"
        length = float(self.file_times[-1])
        return f"{text}，檔案{kind}每秒 {self.file_rate:.6g} 格，長 {length:.6g} 秒"

    def recorded_times(self) -> np.ndarray:
        """使用者確認檔案的時間就是實際的時間時使用；傳回每一格的時刻（秒）。"""
        return self.file_times

    def times_at(self, capture_rate: float) -> np.ndarray:
        """由使用者確認的拍攝影格率（每秒幾格）換算每一格的時刻（秒），由第一格起算。

        依檔案的間隔縮放，因此缺少影格的位置仍保留空檔。整段影片須以相同的影格率拍攝。
        """
        try:
            rate = float(capture_rate)
        except (TypeError, ValueError):
            rate = math.nan
        if isinstance(capture_rate, bool) or not (math.isfinite(rate) and rate > 0):
            raise self._error(
                f"的拍攝影格率 {capture_rate!r} 不是大於 0 的數值", "填入每秒拍攝的格數，例如 240"
            )
        if self.interval is None:
            if len(self) == 1:
                return self.file_times
            raise self._error(
                "各格的間隔不固定，無法以一個影格率換算時間",
                "檔案的時間就是實際時間時，改用檔案的時間；否則改用手機直接輸出、沒有剪輯過的檔案",
            )
        return _frozen(self.file_times / (self.interval * rate))

    def frame(self, index: int) -> Frame:
        """取得一格。連續取得多格時改用 ``frames``，速度快很多。"""
        self._check_index(index)
        return next(self.frames(index, index + 1))

    def frames(self, start: int = 0, stop: int | None = None) -> Iterator[Frame]:
        """依序取得第 ``start`` 格到 ``stop`` 的前一格；影片損壞時丟出錯誤，不會略過。"""
        stop = len(self) if stop is None else stop
        self._check_index(start)
        if isinstance(stop, bool) or not isinstance(stop, int | np.integer):
            raise self._error(f"的結束位置 {stop!r} 不是整數", "填入整數的編號")
        if not start < stop <= len(self):
            raise self._error(
                f"沒有第 {start} 到 {stop - 1} 格的範圍", f"結束位置使用 {start + 1} 到 {len(self)}"
            )
        return self._decode(int(start), int(stop))

    def _decode(self, start: int, stop: int) -> Iterator[Frame]:
        av = _library()
        index = start
        try:
            with closing(_container(av, self.path)) as container:
                for frame in self._decoded_from(av, container, start):
                    if frame.pts != self._stamps[index] or index in self._broken:
                        break
                    yield Frame(index, self._image(frame, index))
                    index += 1
                    if index == stop:
                        return
        except (av.FFmpegError, OSError) as error:
            raise self._damaged(index) from error
        raise self._damaged(index)

    def _decoded_from(self, av: ModuleType, container: Any, start: int) -> Iterator[Any]:
        """由第 ``start`` 格開始解碼。須由更前面、可以單獨解開的影格開始，再略過不要的。"""
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stamp = self._stamps[start]
        if start:
            container.seek(stamp, stream=stream)
            frames = _from_stamp(container.decode(stream), stamp)
            first = next(frames, None)
            if first is not None and first.pts == stamp:
                yield first
                yield from frames
                return
            # 有些格式沒有索引，跳過了要找的位置，因此由開頭重新讀取
            with closing(_container(av, self.path)) as again:
                yield from _from_stamp(again.decode(again.streams.video[0]), stamp)
            return
        yield from _from_stamp(container.decode(stream), stamp)

    def _image(self, frame: Any, index: int) -> np.ndarray:
        if frame.is_corrupt:
            raise self._damaged(index)
        image = _turned(frame.to_ndarray(format="rgb24"), self._turn)
        if image.shape[:2] != (self.height, self.width):
            raise self._error(f"第 {index} 格的大小和前面不同", _FIXED)
        return _frozen(image, np.uint8)

    def _check_index(self, index: int) -> None:
        whole = isinstance(index, int | np.integer) and not isinstance(index, bool)
        if not whole or not 0 <= index < len(self):
            raise self._error(f"沒有第 {index!r} 格", f"使用 0 到 {len(self) - 1} 的整數")

    def _damaged(self, index: int) -> VideoError:
        return self._error(
            f"第 {index} 格不能讀取，檔案可能損壞、不完整，或開啟後被修改",
            "重新複製檔案後再開啟；仍然不行時，只使用這一格以前的部分",
        )

    def _error(self, reason: str, fix: str) -> VideoError:
        return _error(self.path, reason, fix)


def open_video(path: str | PathLike[str]) -> Video:
    """開啟影片並找出每一格的時刻。只解開第一格，因此長的影片也很快。"""
    file = Path(path).absolute()  # 之後改變工作資料夾時仍找得到
    if not file.is_file():
        raise _error(file, "不存在，或不是檔案", "確認檔案的位置與名稱")
    av = _library()
    try:
        with closing(_container(av, file)) as container:
            if not container.streams.video:
                raise _error(file, "沒有影像", "選擇影片檔")
            return _examined(av, file, container, container.streams.video[0])
    except (av.FFmpegError, OSError) as error:
        raise _error(
            file,
            f"不能當成影片讀取（{getattr(error, 'strerror', None) or error}）",
            f"確認檔案完整；格式不支援時，{_FIXED}",
        ) from error


def _examined(av: ModuleType, file: Path, container: Any, stream: Any) -> Video:
    stated = _stated_rate(container.metadata, stream.metadata)
    expected = stream.frames if "mp4" in container.format.name else 0  # 其他格式的格數不可靠
    base = stream.time_base
    # 剪輯過的影片可能保留不播放的部分，它們標示為 discard
    packets = [p for p in container.demux(stream) if p.size]
    stamps = [p.pts for p in packets if not p.is_discard]
    # 檔案在這一格中間結束。有些編碼解開時不會回報錯誤，但只有部分的畫面正確，因此不能由解碼的結果判斷。
    # MPEG-TS 的標記是傳輸的編號不連續，接在一起的檔案中完整的影格也會有，因此不採用。
    reliable = "mpegts" not in container.format.name
    partial = {p.pts for p in packets if reliable and p.is_corrupt}
    if not stamps:
        raise _error(file, "沒有任何影格", "選擇其他影片")
    if None in stamps or base is None:
        raise _error(file, "沒有記錄每一格的時刻", _FIXED)
    stamps.sort()  # 檔案依解碼的順序存放
    if len(set(stamps)) != len(stamps):
        raise _error(file, "有兩格的時刻相同", _FIXED)

    first = _first(av, file, stamps[0])
    aspect = float(stream.sample_aspect_ratio or 1)  # 沒有記載時視為正方形
    if aspect != 1:
        raise _error(
            file, f"的像素不是正方形（寬是高的 {aspect:.4g} 倍），量到的角度會錯誤", _FIXED
        )
    turn = _orientation(file, first)
    height, width = _turned(np.empty((first.height, first.width)), turn).shape

    times = _frozen([float((s - stamps[0]) * base) for s in stamps])
    interval, missing = _spacing(times)
    notes = []
    if expected > len(packets):
        notes.append(f"檔案記載 {expected} 格，只找到 {len(packets)} 格，檔案可能不完整。")
    broken = frozenset(i for i, stamp in enumerate(stamps) if stamp in partial)
    if broken:
        notes.append(f"{len(broken)} 格的資料不完整，不能讀取；檔案可能被截斷或損壞。")
    if len(times) > 1 and interval is None:
        notes.append("各格的間隔不固定，只能使用檔案的時間。")
    if missing:
        notes.append(f"間隔比其他位置長，推算缺少 {missing} 格；時刻會保留空檔。")
    if first.interlaced_frame:
        notes.append("影像是交錯掃描，一格包含兩個時刻，快速移動的物體會有兩個位置。")
    rate = len(times) > 1 and (len(times) - 1 + missing) / times[-1]
    if stated and rate and abs(stated / rate - 1) > _SAME_RATE:
        notes.append(
            f"檔案記載拍攝時每秒 {stated:.6g} 格，檔案是每秒 {rate:.6g} 格，"
            "可能是慢動作影片；請確認拍攝時的設定。"
        )
    return Video(
        file,
        width,
        height,
        times,
        interval,
        missing,
        stated,
        tuple(notes),
        tuple(stamps),
        turn,
        broken,
    )


def _from_stamp(frames: Iterator[Any], stamp: int) -> Iterator[Any]:
    return (f for f in frames if f.pts is None or f.pts >= stamp)


def _first(av: ModuleType, file: Path, stamp: int) -> Any:
    """第一格。讀完全部的位置後不能可靠地回到開頭，因此重新開啟。"""
    with closing(_container(av, file)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.pts == stamp:
                return frame
    raise _error(file, "的第一格不能讀取", f"確認檔案完整；或{_FIXED}")


def _spacing(times: np.ndarray) -> tuple[float | None, int]:
    """相鄰兩格的間隔與缺少的格數；間隔不是同一個值的整數倍時傳回 ``(None, 0)``。

    有些格式的時刻只精確到 1 ms，因此以全長計算平均間隔，不使用單一的間隔。
    """
    if len(times) < 2:
        return None, 0
    gaps = np.diff(times)
    typical = np.sort(gaps)[(len(gaps) - 1) // 2]  # 中位數；筆數為偶數時取較小的，不取平均
    near = gaps[np.abs(gaps / typical - 1) < 0.5]
    steps = gaps / near.mean()
    whole = np.rint(steps)
    if whole.min() < 1 or np.abs(steps - whole).max() > _UNEVEN:
        return None, 0
    total = int(whole.sum())
    return float(times[-1]) / total, total - len(gaps)


def _stated_rate(*sources: Any) -> float | None:
    for metadata in sources:
        try:
            rate = float(metadata.get(_CAPTURE_RATE_KEY, "nan"))
        except ValueError:
            continue
        if math.isfinite(rate) and rate > 0:
            return rate
    return None


def _orientation(file: Path, frame: Any) -> np.ndarray:
    """檔案記載的方向：2×2 的矩陣，元素是 0 與 ±1；原始的位置乘上它就是顯示的位置。"""
    data = frame.side_data.get("DISPLAYMATRIX")
    if data is None:
        return np.eye(2, dtype=int)
    matrix = np.frombuffer(bytes(data), dtype=np.int32).reshape(3, 3)[:2, :2] / 65536
    turn = np.rint(matrix).astype(int)
    if np.abs(matrix - turn).max() > 1e-3 or not np.array_equal(turn @ turn.T, np.eye(2, dtype=int)):
        raise _error(file, "的旋轉角度不是 90 度的倍數，或經過縮放", _FIXED)
    return turn


def _turned(image: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """依 ``_orientation`` 轉正，包含左右相反的影像。"""
    (right_x, right_y), (down_x, down_y) = turn
    if right_x == 0:
        image = image.swapaxes(0, 1)
    return image[:: down_y or right_y, :: right_x or down_x]


def _library() -> ModuleType:
    try:
        import av
    except ImportError as error:
        raise MissingDependencyError(
            f"讀取影片需要的套件 PyAV 無法使用（{error}）", fix="執行 pip install av"
        ) from error
    return av


def _container(av: ModuleType, file: Path) -> Any:
    return av.open(str(file), options={"format_whitelist": _FORMATS})


def _frozen(values: Any, dtype: Any = np.float64) -> np.ndarray:
    result = np.array(values, dtype=dtype, order="C")
    result.flags.writeable = False
    return result


def _error(file: Path, reason: str, fix: str) -> VideoError:
    return VideoError(f"影片「{file.name}」{reason}", fix=fix)
