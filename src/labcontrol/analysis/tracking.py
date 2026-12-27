"""影片量測：追蹤顏色標記，換算角度或位置，並由指示燈找出命令的時刻。

座標的單位是像素，原點是左上角像素的中心，x 向右、y 向下；換算後的 y 向上。
找不到標記、標記被遮住，或有兩個以上相似的標記時，該格是缺值並說明原因，不以前後的影格推測。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from labcontrol.analysis.video import Frame
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError

type Point = tuple[float, float]
type Region = tuple[int, int, int, int]  # 左、上、右、下，不包含右與下

_LEVEL = 0.45  # 鮮豔程度達到標記的這個比例，才視為標記的一部分
_HUE = math.tan(math.radians(25))  # 色相可以相差的角度
_MIN_VIVID = 40  # 標記和相同亮度的灰色至少相差多少（0 到 255）
_MIN_AREA = 40
_MAX_SHARE = 0.2  # 標記佔影像的上限，超過時多半是選到背景
_VISIBLE = 0.8  # 面積小於原本的這個比例時視為被遮住
_LARGEST = 3.0  # 快速移動時會拉長，因此上限較寬
_COARSE = 600_000  # 先以大約這麼多個像素尋找，再於附近使用全部的像素
_CORRELATED = 4  # 影片以 2×2 個像素共用顏色，因此雜訊不是互相獨立
_FLOOR = 0.15  # 壓縮與取樣造成的位置誤差（標準差，像素），由合成影片量得
_RADIUS = 0.15  # 和轉軸的距離可以改變的比例
_LIT = 8.0  # 燈亮與燈暗的差，至少是各自起伏的幾倍
_LIT_LEAST = 0.01  # 燈亮與燈暗至少相差多少（最亮是 1）
_DARK = 1e-3  # 其他部分比這更暗時，不用來修正亮度
_LINEAR = (np.arange(256) / 255) ** 2.2  # 像素值換成光的強度


class TrackError(LabControlError):
    """標記、範圍或轉軸不能使用，或量測的結果不足以判斷。"""


@dataclass(frozen=True)
class Marker:
    """要追蹤的標記，由 ``marker_at`` 取得：顏色（RGB）與面積（像素）。"""

    color: tuple[float, float, float]
    area: float


@dataclass(frozen=True)
class Spot:
    """一格中的標記。``noise`` 是雜訊造成的標準差，``bias`` 是部分被遮住或背景不均勻可能造成的偏移。"""

    x: float
    y: float
    area: float
    noise: float
    bias: float


@dataclass(frozen=True, eq=False)
class Measurement:
    """量測的結果。``error`` 是估計的誤差範圍（約 95%），單位和 ``value`` 相同，缺值是 NaN。"""

    value: Variable
    error: Variable
    notes: tuple[str, ...]


@dataclass(frozen=True)
class LightChange:
    """指示燈改變的時刻，在 ``earliest`` 與 ``latest`` 之間（秒）。

    ``index`` 是第一個改變後的影格。
    """

    on: bool
    index: int
    earliest: float
    latest: float

    @property
    def time(self) -> float:
        return (self.earliest + self.latest) / 2

    @property
    def error(self) -> float:
        """最大的誤差：兩格間隔的一半。"""
        return (self.latest - self.earliest) / 2


@dataclass(frozen=True, eq=False)
class Track:
    """追蹤的結果，由 ``track`` 取得，每一格一筆。

    ``x``、``y`` 是標記的中心（像素），找不到時是 NaN，原因在 ``reasons``，找到時是空字串。
    ``light`` 是指示燈範圍的亮度（0 到 1），``surroundings`` 是其他部分的亮度，沒有指定範圍時是 None。
    """

    index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    noise: np.ndarray
    bias: np.ndarray
    reasons: tuple[str, ...]
    light: np.ndarray | None
    surroundings: np.ndarray | None

    def __len__(self) -> int:
        return len(self.index)

    @property
    def notes(self) -> tuple[str, ...]:
        """沒有結果的影格與原因，連續的影格合併成一項。"""
        return _missing_notes(self.index, self.reasons)

    def angle(
        self,
        times: np.ndarray,
        pivot: Point,
        *,
        zero: Point | None = None,
        clockwise: bool = False,
        pivot_error: float = 1.0,
        name: str = "角度",
    ) -> Measurement:
        """標記相對於轉軸的角度（rad），連續而不限於一圈。

        ``times`` 是整段影片每一格的時刻，由 ``Video`` 取得。``zero`` 是角度為 0 的方向上的一點，
        沒有指定時是向右。正的方向預設是畫面上的逆時針。``pivot_error`` 是轉軸位置的誤差（像素）。
        """
        time = self._time(times)
        px, py = _point(pivot, "轉軸")
        slack = _positive(pivot_error, "轉軸位置的誤差", zero=True)
        dx, dy = self.x - px, py - self.y
        radius = np.hypot(dx, dy)
        found = np.isfinite(radius)
        if not found.any():
            raise TrackError("沒有任何一格找到標記", fix="重新選擇標記，或指定尋找的範圍")
        usual = float(np.median(radius[found]))
        if usual < max(5.0, 3 * slack):
            raise TrackError(
                f"標記和轉軸只相距 {usual:.3g} 個像素，角度的誤差太大",
                fix="把標記貼在離轉軸較遠的位置，或拍攝得更近",
            )
        start = 0.0
        if zero is not None:
            zx, zy = _point(zero, "角度為 0 的位置")
            if math.hypot(zx - px, zy - py) < max(5.0, 3 * slack):
                raise TrackError("角度為 0 的位置太靠近轉軸", fix="選擇離轉軸較遠的一點")
            start = math.atan2(py - zy, zx - px)

        far = found & (np.abs(radius - usual) > _RADIUS * usual)
        reasons = [
            "和轉軸的距離不合理，可能找到別的東西" if bad else reason
            for bad, reason in zip(far, self.reasons, strict=True)
        ]
        good = np.flatnonzero(found & ~far)
        notes = list(_missing_notes(self.index, reasons))
        angle = np.full(len(self), np.nan)
        turned = np.arctan2(dy[good], dx[good]) - start
        turned = np.unwrap((turned + math.pi) % (2 * math.pi) - math.pi)
        angle[good] = -turned if clockwise else turned
        notes += _turn_notes(time[good], self.index[good], turned)

        spread = float(np.ptp(np.percentile(radius[good], [2.5, 97.5]))) / 2
        random = 2 * float(np.median(np.hypot(self.noise[good], _FLOOR)))
        if spread > slack + random + float(np.median(self.bias[good])):
            notes.append(
                f"標記和轉軸的距離改變了 ±{spread:.2g} 個像素，轉軸的位置可能不準，"
                "或鏡頭沒有正對轉動的平面；角度的誤差可能比估計的大。"
            )
        error = np.full(len(self), np.nan)
        error[good] = (self._position_error()[good] + slack) / radius[good]
        return self._measurement(name, angle, error, "rad", time, notes)

    def position(
        self,
        times: np.ndarray,
        *,
        origin: Point = (0.0, 0.0),
        scale: float | None = None,
        names: tuple[str, str] = ("x", "y"),
    ) -> tuple[Measurement, Measurement]:
        """標記的水平與垂直位置，向右與向上為正。

        ``scale`` 是每個像素的長度（m），由 ``pixel_size`` 取得；沒有指定時單位是像素，變數不標示單位。
        誤差範圍不包含 ``scale`` 與 ``origin`` 的誤差。
        """
        time = self._time(times)
        ox, oy = _point(origin, "原點")
        size = 1.0 if scale is None else _positive(scale, "每個像素的長度")
        unit = None if scale is None else "m"
        error = self._position_error() * size
        return (
            self._measurement(names[0], (self.x - ox) * size, error, unit, time, self.notes),
            self._measurement(names[1], (oy - self.y) * size, error, unit, time, self.notes),
        )

    def steady_light(self) -> np.ndarray:
        """指示燈的亮度，已依畫面其他部分修正：自動曝光與室內的燈光會使整個畫面一起改變。"""
        if self.light is None or self.surroundings is None:
            raise TrackError("沒有指定指示燈的範圍", fix="追蹤時以 light 指定指示燈的範圍")
        around = np.maximum(self.surroundings, _DARK)
        return self.light / around * float(np.median(around))

    def light_changes(self, times: np.ndarray) -> tuple[LightChange, ...]:
        """指示燈每次亮起與熄滅的時刻；分不出亮與暗，或整個畫面一起變亮時丟出錯誤。"""
        time = self._time(times)
        level = self.steady_light()
        limit = (float(level.min()) + float(level.max())) / 2
        for _ in range(3):  # 由最大與最小開始，再改用兩群各自的中位數
            lit = level > limit
            if not lit.any():
                break
            dark, bright = float(np.median(level[~lit])), float(np.median(level[lit]))
            limit = (dark + bright) / 2
        else:
            wobble = max(_spread(level[lit]), _spread(level[~lit]))
            if bright - dark > max(_LIT * wobble, _LIT_LEAST):
                changed = np.flatnonzero(np.diff(lit)) + 1
                return tuple(
                    LightChange(bool(lit[i]), int(self.index[i]), float(time[i - 1]), float(time[i]))
                    for i in changed
                )
        raise TrackError(
            "指示燈的範圍中，分不出亮與暗",
            fix="讓範圍只包含指示燈，並確認影片中有燈亮與燈暗的部分；太亮時降低曝光",
        )

    def light_on(self, times: np.ndarray, name: str = "指示燈") -> Variable:
        """每一格的指示燈是否亮著，布林的時間序列；分不出亮與暗時丟出錯誤。"""
        changes = self.light_changes(times)
        lit = np.full(len(self), not changes[0].on)
        for change in changes:
            lit[self.index >= change.index] = change.on
        return Variable(name, lit, None, self._time(times), note="由影片量測")

    def _position_error(self) -> np.ndarray:
        return 2 * np.hypot(self.noise, _FLOOR) + self.bias

    def _time(self, times: np.ndarray) -> np.ndarray:
        time = np.asarray(times, dtype=float)
        if time.ndim != 1 or len(time) <= self.index[-1]:
            raise TrackError(
                f"時刻有 {time.size} 筆，但追蹤到第 {self.index[-1]} 格",
                fix="使用整段影片的時刻，由 recorded_times 或 times_at 取得",
            )
        return time[self.index]

    def _measurement(
        self,
        name: str,
        value: np.ndarray,
        error: np.ndarray,
        unit: str | None,
        time: np.ndarray,
        notes: Sequence[str],
    ) -> Measurement:
        return Measurement(
            Variable(name, value, unit, time, note="由影片量測"),
            Variable(f"{name}_誤差", error, unit, time, note="影片量測估計的誤差範圍，約 95%"),
            tuple(notes),
        )


def marker_at(image: np.ndarray, point: Point) -> Marker:
    """由影像中標記上的一點取得顏色與面積。選擇標記完整、清楚而且沒有移動的一格。"""
    image = _image(image)
    x, y = (round(v) for v in _point(point, "標記"))
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise TrackError(f"標記的位置（{x}, {y}）不在影像中", fix="在影像中的標記上選擇一點")
    near = image[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
    color = np.median(near.reshape(-1, 3), axis=0)
    for _ in range(2):  # 第二次使用整個標記的顏色，不受單一位置的雜訊影響
        labels, _ = ndimage.label(_matching(image, color), np.ones((3, 3)))
        if not labels[y, x]:
            raise TrackError("選擇的位置顏色不均勻", fix="選擇標記的中央，或使用單一顏色的標記")
        whole = labels == labels[y, x]
        color = np.median(image[whole], axis=0)
    area = np.count_nonzero(whole)
    if area > _MAX_SHARE * height * width:
        raise TrackError(
            "相同顏色的範圍太大，可能選到背景", fix="在標記上選擇，並使用和背景不同的顏色"
        )
    spot = _refined(image, color, np.argwhere(whole), (0, 0))
    if isinstance(spot, str):
        raise TrackError(f"標記不能使用：{spot}", fix="選擇標記完整、周圍沒有相同顏色的一格")
    if spot.area < _MIN_AREA:
        raise TrackError(
            f"標記只有 {spot.area:.0f} 個像素，位置不可靠", fix="使用較大的標記，或拍攝得更近"
        )
    return Marker((float(color[0]), float(color[1]), float(color[2])), spot.area)


def find_marker(image: np.ndarray, marker: Marker, region: Region | None = None) -> Spot | str:
    """在一格中尋找標記；不能確定時傳回原因。``region`` 限制尋找的範圍。"""
    image = _image(image)
    left, top, right, bottom = _region(region, image) if region else (0, 0, *image.shape[1::-1])
    part = image[top:bottom, left:right]
    color = np.array(marker.color)
    step = max(1, math.ceil(math.sqrt(part.shape[0] * part.shape[1] / _COARSE)))
    step = min(step, max(1, int(math.sqrt(marker.area) / 4)))
    labels, count = ndimage.label(_matching(part[::step, ::step], color), np.ones((3, 3)))
    if not count:
        return "沒有找到標記的顏色"
    sizes = np.bincount(labels.ravel())[1:] * step**2
    spots, reasons = [], []
    for label in np.argsort(-sizes, kind="stable")[:10]:
        if sizes[label] < 0.3 * marker.area:
            break
        if sizes[label] > 2 * _LARGEST * marker.area:
            reasons.append("相同顏色的範圍比標記大很多")
            continue
        spot = _refined(part, color, np.argwhere(labels == label + 1) * step, (left, top))
        if isinstance(spot, str):
            reasons.append(spot)
        elif spot.area < _VISIBLE * marker.area:
            reasons.append("標記太小，可能被遮住一部分")
        elif spot.area > _LARGEST * marker.area:
            reasons.append("相同顏色的範圍比標記大很多")
        else:
            lost = max(0.0, 1 - spot.area / marker.area)
            # 遮住邊緣的一塊時，其餘部分的中心最多移動這麼多
            hidden = lost / (1 - lost) * math.sqrt(marker.area / math.pi)
            spots.append(replace(spot, bias=spot.bias + hidden))
    if len(spots) == 1:
        return spots[0]
    if spots:
        return f"有 {len(spots)} 個相似的標記"
    return reasons[0] if reasons else "標記太小，可能被遮住一部分"


def light_level(image: np.ndarray, region: Region) -> tuple[float, float]:
    """範圍內與整個畫面其他部分的平均亮度，已由像素值換成光的強度，最亮是 1。"""
    image = _image(image)
    left, top, right, bottom = _region(region, image)
    inside = _LINEAR[image[top:bottom, left:right]]
    coarse = _LINEAR[image[::8, ::8]]
    outside = np.ones(coarse.shape[:2], bool)
    outside[-(-top // 8) : -(-bottom // 8), -(-left // 8) : -(-right // 8)] = False
    around = float(coarse[outside].mean()) if outside.any() else 0.0
    return float(inside.mean()), around


def track(
    frames: Iterable[Frame],
    marker: Marker,
    *,
    region: Region | None = None,
    light: Region | None = None,
) -> Track:
    """逐格追蹤標記；``light`` 是指示燈的範圍，指定時同時記錄它的亮度。

    每一格各自尋找，不使用前一格的位置，因此一格找錯時不會影響之後的影格。
    """
    index, rows, reasons, levels = [], [], [], []
    for frame in frames:
        spot = find_marker(frame.image, marker, region)
        index.append(frame.index)
        if isinstance(spot, str):
            rows.append((math.nan,) * 4)
            reasons.append(spot)
        else:
            rows.append((spot.x, spot.y, spot.noise, spot.bias))
            reasons.append("")
        if light is not None:
            levels.append(light_level(frame.image, light))
    if not index:
        raise TrackError("沒有任何影格", fix="提供影片的影格，例如 video.frames()")
    lights = [_frozen(column) for column in zip(*levels, strict=True)] or [None, None]
    return Track(
        _frozen(index, np.int64),
        *(_frozen(column) for column in zip(*rows, strict=True)),
        tuple(reasons),
        *lights,
    )


def pixel_size(first: Point, second: Point, length: float) -> float:
    """由影像中兩點的實際距離（m）計算每個像素的長度；兩點須和標記在同一個平面。"""
    (ax, ay), (bx, by) = _point(first, "第一點"), _point(second, "第二點")
    distance = math.hypot(bx - ax, by - ay)
    if distance < 10:
        raise TrackError("兩點太近，長度的誤差太大", fix="選擇相距較遠的兩點，例如尺的兩端")
    return _positive(length, "兩點的實際距離") / distance


def _axes(color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """標記的顏色減去灰色後的方向，以及和它垂直的方向；兩者都不受亮度的平移影響。"""
    chroma = color - color.mean()
    size = float(np.linalg.norm(chroma))
    if size < _MIN_VIVID:
        raise TrackError(
            "標記的顏色不夠鮮明，不能和黑、白、灰色分辨", fix="使用鮮豔的顏色，例如紅、綠或藍色"
        )
    along = chroma / size
    return along.astype(np.float32), np.cross(np.ones(3) / math.sqrt(3), along).astype(np.float32)


def _matching(image: np.ndarray, color: np.ndarray) -> np.ndarray:
    along, across = _axes(color)
    pixels = image.astype(np.float32)
    vivid = pixels @ along
    return (vivid > _LEVEL * float(color @ along)) & (np.abs(pixels @ across) < _HUE * vivid)


def _refined(
    image: np.ndarray, color: np.ndarray, pixels: np.ndarray, corner: tuple[int, int]
) -> Spot | str:
    """以全部的像素計算一個範圍的中心與面積。``pixels`` 是屬於它的（列、行）。

    以標記在每個像素中所佔的比例為權重，因此中心可以比一個像素更精細，模糊也不會使它偏移。
    比例由附近的背景計算，因此標記經過兩種背景的交界時也不會偏向其中一邊。
    """
    along, _ = _axes(color)
    margin = 3 + round(math.sqrt(len(pixels)) / 6)
    pad = margin + 4
    (top, left), (bottom, right) = pixels.min(axis=0), pixels.max(axis=0)
    top, left = max(top - pad, 0), max(left - pad, 0)
    window = image[top : bottom + pad + 1, left : right + pad + 1]
    vivid = window.astype(np.float32) @ along
    matching = _matching(window, color)
    around = ~ndimage.binary_dilation(matching, np.ones((3, 3)), iterations=margin)
    if np.count_nonzero(around) < 20:
        return "標記的周圍都是相近的顏色"
    own = tuple((pixels - (top, left)).T)
    # NumPy 2.1 對 float32 的結果在主執行緒與其他執行緒不同，因此使用 float64
    full = float(np.percentile(vivid[own].astype(np.float64), 75))
    background = _background(vivid, around, margin / 2)
    contrast = full - background
    if np.median(contrast[own]) < _LEVEL * full:
        return "標記和周圍的顏色太接近"
    share = (vivid - background) / np.maximum(contrast, _LEVEL * full)
    noise = float(np.std(share[around]))

    labels, _ = ndimage.label(share > 0.5, np.ones((3, 3)))
    counts = np.bincount(labels[own])
    counts[0] = 0
    if not counts.any():
        return "標記和周圍的顏色太接近"
    body = labels == counts.argmax()
    rows, columns = np.nonzero(body)
    height, width = image.shape[:2]
    if (
        rows.min() + top == 0
        or columns.min() + left == 0
        or rows.max() + top == height - 1
        or columns.max() + left == width - 1
    ):
        return "標記碰到畫面或尋找範圍的邊緣"
    # 附近若有另一個相同顏色的範圍，不計入它
    other = ndimage.binary_dilation(matching & ~body & (labels > 0), iterations=2) & ~body
    close = ndimage.binary_dilation(body, np.ones((3, 3)), iterations=2) & ~other
    rows, columns = np.nonzero(close)
    weight = np.clip(share[close], 0, 1).astype(float)
    total = float(weight.sum())
    x, y = float(columns @ weight) / total, float(rows @ weight) / total
    lever = max(float(((columns - x) ** 2).sum()), float(((rows - y) ** 2).sum()))
    deviation = noise * math.sqrt(_CORRELATED * lever) / total

    # 背景不均勻時的影響，取兩種估計的和：邊緣的背景估計錯誤，以及加入更外圍的像素後中心的改變
    edge = np.nonzero(close & ~body)
    reach = max(float(np.abs(edge[1] - x).sum()), float(np.abs(edge[0] - y).sum())) / 2
    uneven = float(np.std(background[around])) / float(np.median(contrast[own]))
    wide = ndimage.binary_dilation(body, np.ones((3, 3)), iterations=margin) & ~other
    rows, columns = np.nonzero(wide)
    weight = share[wide].astype(float)
    outer = float(weight.sum())
    shift = math.hypot(float(columns @ weight) / outer - x, float(rows @ weight) / outer - y)
    return Spot(
        float(x + left + corner[0]),
        float(y + top + corner[1]),
        float(np.count_nonzero(body)),
        deviation,
        2 * uneven * reach / total + max(0.0, shift - 3 * deviation),
    )


def _background(vivid: np.ndarray, around: np.ndarray, width: float) -> np.ndarray:
    """由周圍的像素推算標記後方的背景；離周圍太遠的位置使用全部的中位數。"""
    near = ndimage.gaussian_filter(around.astype(np.float64), width)
    total = ndimage.gaussian_filter(np.where(around, vivid, 0).astype(np.float64), width)
    enough = near > 1e-4
    result = np.full(vivid.shape, float(np.median(vivid[around])))
    result[enough] = total[enough] / near[enough]
    return result


def _missing_notes(index: np.ndarray, reasons: Sequence[str]) -> tuple[str, ...]:
    notes: list[str] = []
    start = 0
    for i in range(1, len(reasons) + 1):
        if i < len(reasons) and reasons[i] == reasons[start]:
            continue
        if reasons[start]:
            first, last = int(index[start]), int(index[i - 1])
            where = f"第 {first} 格" if first == last else f"第 {first} 到 {last} 格"
            notes.append(f"{where}沒有結果：{reasons[start]}。")
        start = i
    return tuple(notes)


def _turn_notes(time: np.ndarray, index: np.ndarray, angle: np.ndarray) -> list[str]:
    """兩格之間可能轉了半圈以上時，無法得知轉了幾圈。"""
    if len(angle) < 2:
        return []
    gaps, steps = np.diff(time), np.abs(np.diff(angle))
    usual = gaps <= 1.5 * np.median(gaps)
    fastest = float((steps[usual] / gaps[usual]).max())
    doubtful = (steps > math.pi / 2) | (~usual & (fastest * gaps > math.pi))
    if not doubtful.any():
        return []
    i = int(np.flatnonzero(doubtful)[0])
    more = f"，共有 {np.count_nonzero(doubtful)} 處" if np.count_nonzero(doubtful) > 1 else ""
    return [
        f"第 {index[i]} 格到第 {index[i + 1]} 格之間可能轉了半圈以上，之後的角度可能相差整數圈{more}。"
    ]


def _spread(values: np.ndarray) -> float:
    """不受少數特別值影響的標準差。"""
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def _image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape[2:] != (3,):
        raise TrackError("影像不是 RGB 影像", fix="使用 Frame 的 image")
    return image


def _region(region: Region, image: np.ndarray) -> Region:
    height, width = image.shape[:2]
    try:
        left, top, right, bottom = (int(v) for v in region)
    except (TypeError, ValueError, OverflowError):
        left = top = right = bottom = 0
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise TrackError(
            f"範圍 {region!r} 不在影像中",
            fix=f"依序填入左、上、右、下，影像的寬是 {width}、高是 {height}",
        )
    return left, top, right, bottom


def _point(point: Point, what: str) -> Point:
    try:
        x, y = (float(v) for v in point)
    except (TypeError, ValueError):
        x = y = math.nan
    if not (math.isfinite(x) and math.isfinite(y)):
        raise TrackError(f"{what} {point!r} 不是一個位置", fix="填入（x, y）兩個數字")
    return x, y


def _positive(value: float, what: str, *, zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number < 0 or (number == 0 and not zero):
        least = "0 以上" if zero else "大於 0"
        raise TrackError(f"{what} {value!r} 不是{least}的數值", fix=f"填入{least}的數值")
    return number


def _frozen(values: Iterable[float], dtype: type = np.float64) -> np.ndarray:
    result = np.array(values, dtype=dtype)
    result.flags.writeable = False
    return result
