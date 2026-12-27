"""運算工作台的影片量測：由追蹤的結果換算角度或位置，整理成圖、表格與對應的程式。不依賴 Qt。

分成兩步：``follow`` 逐格尋找標記，需要較長的時間；``analyse`` 由結果換算，改變轉軸等設定時很快。
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from labcontrol.analysis.tracking import (
    LightChange,
    Measurement,
    Point,
    Region,
    Track,
    TrackError,
    marker_at,
    pixel_size,
    track,
)
from labcontrol.analysis.video import Frame, Video, open_video
from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.apps.workbench import (
    MOST_MARKS,
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    labelled,
    named,
    number,
)
from labcontrol.core.errors import LabControlError

_MOST_NOTES = 4  # 沒有結果的影格最多列出幾段
_MOST_CHANGES = 20  # 指示燈的改變最多列出幾次


class Clock(enum.Enum):
    RATE = "指定拍攝時的影格率"
    FILE = "檔案的時間就是實際時間"


class Quantity(enum.Enum):
    ANGLE = "角度"
    POSITION = "位置"


class Origin(enum.Enum):
    FIRST_FRAME = "影片的第一格"
    LIGHT = "指示燈第一次亮起"


class Stopped(LabControlError):
    """使用者停止了追蹤。"""


@dataclass(frozen=True)
class Follow:
    """追蹤的設定；和這裡相同時，可以沿用先前追蹤的結果。

    ``marker`` 是第 ``marker_frame`` 格中標記上的一點。``stop`` 是最後一格的下一格。
    """

    marker_frame: int
    marker: Point
    start: int
    stop: int
    region: Region | None = None
    light: Region | None = None


@dataclass(frozen=True)
class VideoSettings:
    """``rate`` 是拍攝時每秒的格數，None 表示檔案的時間就是實際時間，沒有預設。

    角度使用 ``pivot`` 到 ``pivot_error``；位置使用 ``origin`` 與 ``ruler``。
    ``ruler`` 是影像中兩點與它們的實際距離（m），沒有時位置的單位是像素。
    """

    follow: Follow
    rate: float | None
    quantity: Quantity = Quantity.ANGLE
    pivot: Point = (0.0, 0.0)
    zero: Point | None = None
    clockwise: bool = False
    pivot_error: float = 1.0
    origin: Point = (0.0, 0.0)
    ruler: tuple[Point, Point, float] | None = None
    time_origin: Origin = Origin.FIRST_FRAME
    name: str = field(default="角度")


def follow(video: Video, settings: Follow, advance: Callable[[int], bool]) -> Track:
    """逐格追蹤。每一格之前呼叫 ``advance``（已完成的格數），傳回 False 時丟出 ``Stopped``。"""
    marker = marker_at(video.frame(settings.marker_frame).image, settings.marker)

    def watched() -> Iterator[Frame]:
        for done, frame in enumerate(video.frames(settings.start, settings.stop)):
            if not advance(done):
                raise Stopped("已停止追蹤", fix="按「開始追蹤」重新開始")
            yield frame

    return track(watched(), marker, region=settings.region, light=settings.light)


def analyse(video: Video, tracked: Track, settings: VideoSettings) -> Outcome:
    name = checked_name(settings.name)
    times = video.recorded_times() if settings.rate is None else video.times_at(settings.rate)
    changes: tuple[LightChange, ...] = ()
    dark = ""  # 分不出指示燈的亮暗時的原因
    if settings.follow.light is not None:
        try:
            changes = tracked.light_changes(times)
        except TrackError as error:
            dark = error.reason
    if settings.time_origin is Origin.LIGHT:
        shift = next((c.time for c in changes if c.on), None)
        if shift is None:
            raise SettingsError(
                f"不能由指示燈亮起起算：{dark or '影片中沒有指示燈亮起的時刻'}",
                fix="框選指示燈，並讓影片包含亮起之前與之後的部分；或改由影片的第一格起算",
            )
        times = times - shift
        changes = tracked.light_changes(times)

    measured = _measured(tracked, times, settings, name)
    note = _note(video, settings)
    variables, charts, rows = [], [], []
    for one in measured:
        value, error = _shown(one, settings)
        variables += [named(value, value.name, note), named(error, error.name, note + "；誤差範圍")]
        charts.append(_chart(value, error))
        rows += _rows(value, error)
    if changes:
        lit = tracked.light_on(times, f"{name}_指示燈")
        variables.append(named(lit, lit.name, note))
        charts.append(_light_chart(lit, tracked))
        rows += [
            (
                f"指示燈{'亮起' if c.on else '熄滅'}（第 {c.index} 格）",
                number(round(c.time, 9)),
                "s",
                f"{c.error:.2g}",
            )
            for c in changes[:_MOST_CHANGES]
        ]
    notes = _brief(measured[0].notes)
    if len(changes) > _MOST_CHANGES:
        notes.append(f"指示燈改變了 {len(changes)} 次，只列出前 {_MOST_CHANGES} 次。")
    if dark:
        notes.append(f"沒有加入指示燈的時刻：{dark}。")
    if settings.quantity is Quantity.POSITION:
        source = "原點" if settings.ruler is None else "原點與已知長度"
        notes.append(f"誤差範圍不包含{source}的誤差。")
    return Outcome(
        tuple(variables),
        tuple(charts),
        ("項目", "數值", "單位", "誤差範圍 ±"),
        tuple(rows),
        tuple(notes),
    )


def _measured(
    tracked: Track, times: np.ndarray, settings: VideoSettings, name: str
) -> tuple[Measurement, ...]:
    if settings.quantity is Quantity.ANGLE:
        return (tracked.angle(times, settings.pivot, name=name, **_angle_options(settings)),)
    if not np.isfinite(tracked.x).any():
        raise TrackError("沒有任何一格找到標記", fix="重新選擇標記，或指定尋找的範圍")
    scale = None if settings.ruler is None else pixel_size(*settings.ruler)
    return tracked.position(
        times, origin=settings.origin, scale=scale, names=(f"{name}_x", f"{name}_y")
    )


def _angle_options(settings: VideoSettings) -> dict[str, Any]:
    options: dict[str, Any] = {"pivot_error": settings.pivot_error}
    if settings.zero is not None:
        options["zero"] = settings.zero
    if settings.clockwise:
        options["clockwise"] = True
    return options


def _unit(settings: VideoSettings) -> str | None:
    """顯示與存回的單位；沒有已知長度的位置以像素計算，不標示單位。"""
    if settings.quantity is Quantity.ANGLE:
        return "deg"
    return None if settings.ruler is None else "mm"


def _shown(measured: Measurement, settings: VideoSettings) -> tuple[Variable, Variable]:
    unit = _unit(settings)
    if unit is None:
        return measured.value, measured.error
    return measured.value.to(unit), measured.error.to(unit)


def _rows(value: Variable, error: Variable) -> list[tuple[str, str, str, str]]:
    found = np.flatnonzero(np.isfinite(value.values))
    unit = value.unit or "像素"
    places = {
        "開始": found[0],
        "結束": found[-1],
        "最小": found[np.argmin(value.values[found])],
        "最大": found[np.argmax(value.values[found])],
    }
    return [
        (f"{value.name}：有結果的影格", f"{len(found)}／{len(value.values)}", "格", ""),
        *(
            (f"{value.name}：{title}", number(value.values[i]), unit, f"{error.values[i]:.2g}")
            for title, i in places.items()
        ),
    ]


def _brief(notes: tuple[str, ...]) -> list[str]:
    """遮住很多次時，只列出前幾段沒有結果的影格，其他的提醒才看得到。"""
    missing = [n for n in notes if "沒有結果：" in n]
    others = [n for n in notes if "沒有結果：" not in n]
    if len(missing) > _MOST_NOTES:
        more = len(missing) - _MOST_NOTES
        missing = [*missing[:_MOST_NOTES], f"另有 {more} 段影格沒有結果。"]
    return missing + others


def _note(video: Video, settings: VideoSettings) -> str:
    clock = "檔案的時間" if settings.rate is None else f"拍攝時每秒 {settings.rate:.6g} 格"
    parts = [f"由影片「{video.path.name}」量測{settings.quantity.value}", clock]
    if settings.time_origin is Origin.LIGHT:
        parts.append(f"由{Origin.LIGHT.value}起算")
    return "，".join(parts)


# --- 圖 ---


def _chart(value: Variable, error: Variable) -> Chart:
    x, y = value.time, value.values
    few = len(y) <= MOST_MARKS
    traces = (
        Trace("誤差範圍", x, y - error.values),
        Trace("", x, y + error.values, joined=True),
        Trace(value.name, x, y, marks=few, layer=1),
    )
    return Chart(traces, "時間 (s)", labelled(value.name, value.unit or "像素"), title=value.name)


def _light_chart(lit: Variable, tracked: Track) -> Chart:
    """指示燈的亮度與判斷的結果；亮度換到 0 到 1，才能一起比較。"""
    assert lit.time is not None
    level = tracked.steady_light()
    low, high = float(level.min()), float(level.max())  # 有改變時才會畫出，因此不相等
    share = (level - low) / (high - low)
    # 判斷的結果保持到下一格，不是逐漸改變。
    x, y = np.repeat(lit.time, 2)[1:], np.repeat(lit.values.astype(float), 2)[:-1]
    traces = (Trace("亮起", x, y), Trace("亮度", lit.time, share, marks=len(share) <= MOST_MARKS))
    return Chart(traces, "時間 (s)", "指示燈（最暗 0，最亮 1）", title="指示燈")


# --- 對應的 Python 程式 ---


def program(video: Video, settings: VideoSettings) -> str:
    """和 ``follow``、``analyse`` 得到相同變數的程式。"""
    name, chosen = checked_name(settings.name), settings.follow
    names = [name] if settings.quantity is Quantity.ANGLE else [f"{name}_x", f"{name}_y"]
    lamp = f"{name}_指示燈"
    script = Script(None, [*names, *(f"{n}_誤差" for n in names), lamp])
    film, times, marker, result = map(script.temporary, ("video", "times", "marker", "result"))
    script.add(f"{film} = {script.call(open_video, repr(str(video.path)))}")
    if settings.rate is None:
        script.add(f"{times} = {film}.recorded_times()")
    else:
        script.add(f"{times} = {film}.times_at({settings.rate!r})")
    picture = f"{film}.frame({chosen.marker_frame}).image"
    script.add(f"{marker} = {script.call(marker_at, picture, repr(chosen.marker))}")
    parts = {"region": chosen.region, "light": chosen.light}
    options = {key: value for key, value in parts.items() if value is not None}
    frames = f"{film}.frames({chosen.start}, {chosen.stop})"
    script.add(f"{result} = {script.call(track, frames, marker, **options)}")
    if settings.time_origin is Origin.LIGHT:
        change = script.temporary("c")
        found = (
            f"next({change}.time for {change} in {result}.light_changes({times}) if {change}.on)"
        )
        script.add(f"{times} = {times} - {found}")
    unit = _unit(settings)
    convert = "" if unit is None else f".to({unit!r})"
    if settings.quantity is Quantity.ANGLE:
        measured = [script.temporary("measured")]
        given = [f"{key}={value!r}" for key, value in _angle_options(settings).items()]
        arguments = ", ".join([times, repr(settings.pivot), *given, f"name={name!r}"])
        script.add(f"{measured[0]} = {result}.angle({arguments})")
    else:
        measured = [script.temporary("across"), script.temporary("up")]
        given = [f"origin={settings.origin!r}"]
        if settings.ruler is not None:
            given.append(f"scale={script.call(pixel_size, *map(repr, settings.ruler))}")
        arguments = ", ".join([times, *given, f"names={tuple(names)!r}"])
        script.add(f"{', '.join(measured)} = {result}.position({arguments})")
    for one, source in zip(names, measured, strict=True):
        script.add(f"{one}, {one}_誤差 = {source}.value{convert}, {source}.error{convert}")
    script.add(f'print(*{measured[0]}.notes, sep="\\n")')
    if chosen.light is not None:  # 放在最後：分不出亮與暗時，前面的結果仍然可以使用
        script.add(f"{lamp} = {result}.light_on({times}, {lamp!r})")
    return script.text()


# --- 畫面上填寫的位置 ---


def numbers_in(what: str, text: str, count: int) -> tuple[float, ...] | None:
    """以逗號或空白分開的數字，例如「120.3, 100.6」；空白時是 None。"""
    parts = text.replace("，", ",").replace(",", " ").split()
    if not parts:
        return None
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        values = ()
    if len(values) != count or not all(map(math.isfinite, values)):
        raise SettingsError(
            f"{what}「{text}」不是 {count} 個數字", fix="以逗號分開，或在影像中選取"
        )
    return values


def region_in(what: str, text: str) -> Region | None:
    """左、上、右、下；必須是整數，因為範圍是完整的像素。"""
    values = numbers_in(what, text, 4)
    if values is None:
        return None
    left, top, right, bottom = map(round, values)
    if (left, top, right, bottom) != values:
        raise SettingsError(f"{what}「{text}」不是整數", fix="填入整數，依序是左、上、右、下")
    if left >= right or top >= bottom:
        raise SettingsError(f"{what}「{text}」的順序不對", fix="依序填入左、上、右、下")
    return left, top, right, bottom
