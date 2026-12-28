"""運算工作台的根軌跡：軌跡圖、穩定的增益範圍、由位置選擇增益，以及對應的 Python 程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
import unicodedata
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.interconnection import feedback, series
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.rootlocus import RootLocus, root_locus
from labcontrol.analysis.systems import LinearSystem, LinearSystemError, Mode, Stability
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import CLOSED, base_name
from labcontrol.apps.system_tool import pair_text
from labcontrol.apps.workbench import Chart, Outcome, Script, SettingsError, Trace, number

TITLES = ("項目", "增益", "位置", "自然頻率 (rad/s)", "阻尼比", "說明")
_GAIN = "增益"  # 加入工作區時接在系統名稱後面的文字
_ROOM = 0.6  # 圖的四周留下的空間，和零點、極點範圍的比例
_WIDE = 2.0  # 圖的寬度至少是高度的幾倍
_LONG = 100.0  # 虛軸與漸近線畫到範圍的幾倍，縮小後仍看得到
_FAR = 0.1  # 希望的位置和軌跡的距離超過這個比例時提醒
_GAP = complex(math.nan, math.nan)


class Choice(enum.Enum):
    GAIN = "填入增益"
    POINT = "填入極點的位置"


@dataclass(frozen=True)
class RootLocusSettings:
    """``point`` 是 None 時使用 ``gain``，否則使用軌跡上最接近 ``point`` 的位置的增益。

    ``place`` 是輸出與輸入的編號，由 0 開始。
    """

    gain: float = 1.0
    point: complex | None = None
    place: tuple[int, int] = (0, 0)


# --- 欄位的文字 ---


def read_gain(text: str) -> float:
    fix = "填入 0 以上的數字，例如 1"
    if not text.strip():
        raise SettingsError("還沒有填寫增益", fix=fix)
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise SettingsError(f"增益「{text.strip()}」不是有限的數字", fix=fix)
    if value < 0:
        raise SettingsError(
            f"增益 {value:g} 是負值", fix="填入 0 以上的數字；需要負的增益時，先把系統乘上 -1"
        )
    return value


def read_point(text: str) -> complex:
    """接受 ``-1+2j``、``-1 + 2i`` 與表格中的 ``-1 ± 2j``。"""
    fix = "填入實數或複數，例如 -1 或 -1+2j；或在圖上點選"
    if not text.strip():
        raise SettingsError("還沒有填寫位置", fix=fix)
    plain = "".join(unicodedata.normalize("NFKC", text).split()).lower()
    plain = plain.replace("\N{MINUS SIGN}", "-").replace("±", "+").replace("i", "j")
    try:
        value = complex(plain)
    except ValueError:
        value = complex(math.nan)
    if not np.isfinite(value):
        raise SettingsError(f"位置「{text.strip()}」不是有限的數字", fix=fix)
    return value


def point_text(x: float, y: float, pixel: float) -> str:
    """圖上點選的位置，寫到畫面分辨得出的位數；離實軸很近時當成在實軸上。"""
    places = max(0, 1 - math.floor(math.log10(pixel)))
    real, imaginary = round(x, places) + 0.0, round(abs(y), places)
    if abs(y) <= 5 * pixel:
        return f"{real!r}"
    return f"{real!r}+{imaginary!r}j"


# --- 計算 ---


def analyse(item: NamedSystem, settings: RootLocusSettings) -> Outcome:
    system = item.system.channel(*settings.place)
    locus = root_locus(system)
    gain, notes = settings.gain, list(locus.notes)
    wanted: list[tuple[str, ...]] = []
    if settings.point is not None:
        gain, pole = locus.nearest(settings.point)
        away = abs(pole - settings.point)
        text = "在軌跡上" if away == 0 else f"和軌跡相距 {number(away)}"
        wanted = [("希望的位置", "", pair_text(settings.point), "", "", text)]
        origin = 0.0 if system.continuous else 1.0
        if away > _FAR * abs(settings.point - origin):
            notes.append(
                "希望的位置離軌跡很遠，只調整增益無法到達，須加入補償器；目前使用軌跡上最接近的位置"
            )
    poles = locus.poles_at(gain)
    chart = _chart(system, locus, poles)
    try:
        closed = feedback(series(system, gain))
    except LinearSystemError as error:  # 仍可查看軌跡，選擇其他的增益
        return Outcome((), (chart,), TITLES, (), problem=str(error))
    left, right, _, top = chart.focus
    if ((poles.real < left) | (poles.real > right) | (np.abs(poles.imag) > top)).any():
        notes.append("選擇的增益有極點可能在圖的範圍外，以滾輪縮小可以看到")
    base = base_name(item, settings.place)
    results = (
        Variable(f"{base}_{_GAIN}", gain, "1", note=f"由「{base}」的根軌跡選擇的增益"),
        NamedSystem(f"{base}_{CLOSED}", closed, f"「{base}」乘上 {gain:.6g} 並以負回授接回"),
    )
    rows = [*_stable_rows(locus), *wanted, *_chosen_rows(gain, closed), *_special_rows(locus)]
    return Outcome(results, (chart,), TITLES, tuple(rows), tuple(notes))


def _stable_rows(locus: RootLocus) -> list[tuple[str, ...]]:
    name = "閉迴路穩定的增益"
    if not locus.stable_gains:
        return [(name, "沒有", "", "", "", "只調整增益不能使閉迴路穩定")]
    rows = []
    for low, high in locus.stable_gains:
        text = f"大於 {number(low)}" if high == math.inf else f"{number(low)} 到 {number(high)}"
        rows.append((name, text, "", "", "", "不包含界線本身"))
    return rows


def _chosen_rows(gain: float, closed: LinearSystem) -> list[tuple[str, ...]]:
    shown = number(gain)
    rows = [("選擇的增益", shown, "", "", "", f"閉迴路{closed.stability.value}")]
    for mode in closed.modes:
        if mode.pole.imag >= 0:
            name = "閉迴路極點" if mode.count == 1 else f"閉迴路極點（重複 {mode.count} 次）"
            place = pair_text(mode.pole)
            rows.append(
                (name, shown, place, number(mode.frequency), number(mode.damping), _pace(mode))
            )
    return rows


def _pace(mode: Mode) -> str:
    if mode.stability is not Stability.STABLE:
        return mode.stability.value
    return f"時間常數 {number(mode.time_constant)} s"


def _special_rows(locus: RootLocus) -> list[tuple[str, ...]]:
    rows = []
    for each in locus.breakpoints:
        text = f"{each.count} 個極點相遇後分開"
        rows.append(("分離點", number(each.gain), pair_text(each.point), "", "", text))
    for each in locus.crossings:
        if math.isinf(each.frequency):
            place, pace, text = "無限遠", "", "極點由無限遠處換到另一側"
        else:
            place, pace = pair_text(each.point), number(each.frequency)
            text = f"以 {pace} rad/s 持續振盪" if each.frequency else "極點剛好沒有衰減"
        rows.append(("到達穩定的界線", number(each.gain), place, pace, "", text))
    if locus.asymptotes:
        angles = "、".join(number(a) for a in locus.asymptotes)
        text = f"增益很大時的方向是 {angles} 度"
        rows.append(("漸近線的交點", "", number(locus.center), "", "", text))
    return rows


# --- 圖 ---


def _chart(system: LinearSystem, locus: RootLocus, poles: np.ndarray) -> Chart:
    breaks = _both([b.point for b in locus.breakpoints])
    crossings = _both([c.point for c in locus.crossings if np.isfinite(c.point)])
    # 選擇的極點不影響範圍，改變增益時圖才不會移動。
    origin = [0] if system.continuous else [1, -1, 1j, -1j]
    points = np.concatenate([system.poles, system.zeros, breaks, crossings, origin])
    left, right, tall = points.real.min(), points.real.max(), np.abs(points.imag).max()
    size = float(max((right - left) / 2, tall)) or 1.0
    room = _ROOM * size
    # 圖比較寬，兩軸的比例相同時左右本來就看得到更多。
    middle, high = (left + right) / 2, tall + room
    wide = max((right - left) / 2 + room, _WIDE * high)
    focus = (float(middle - wide), float(middle + wide), float(-high), float(high))

    ends = np.full((1, locus.poles.shape[1]), _GAP)  # 各條軌跡之間斷開
    traces = [_path("軌跡", np.concatenate([locus.poles, ends]).T.ravel())]
    far = _LONG * size
    if system.continuous:
        traces.append(_path("虛軸", np.array([-far, far]) * 1j))
    else:
        traces.append(_path("單位圓", np.exp(1j * np.linspace(0, 2 * math.pi, 361))))
    # 一定會出現的排在前面，換了系統後顏色仍相同。
    marks = (
        ("開迴路極點", system.poles, 1, True),
        ("選擇的增益", poles[np.isfinite(poles)], 3, False),
        ("零點", system.zeros, 1, False),
        ("分離點", breaks, 2, False),
        ("界線上", crossings, 2, False),
    )
    for name, given, layer, cross in marks:
        if len(given):
            at = np.sort_complex(given)
            traces.append(Trace(name, at.real, at.imag, marks=True, layer=layer, cross=cross))
    # 沿著實軸的漸近線和軌跡重疊，不畫。
    slanted = np.array([a for a in locus.asymptotes if a not in (0, 180)])
    if len(slanted):
        away = locus.center + far * np.exp(1j * np.radians(slanted))
        start = np.full(len(away), complex(locus.center))
        lines = np.stack([start, away, np.full(len(away), _GAP)], axis=1).ravel()
        traces.append(_path("漸近線", lines, layer=-1))
    unit = " (rad/s)" if system.continuous else ""
    return Chart(tuple(traces), f"實部{unit}", f"虛部{unit}", title="根軌跡", focus=focus)


def _both(points: list[complex]) -> np.ndarray:
    """只列出虛部為正的一個時，補上共軛的另一個。"""
    given = np.array(points, complex)
    return np.concatenate([given, given[given.imag != 0].conj()])


def _path(name: str, values: np.ndarray, layer: int = 0) -> Trace:
    values = np.where(np.isfinite(values), values, _GAP)  # 經過無限遠時斷開
    return Trace(name, values.real, values.imag, path=True, layer=layer)


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: RootLocusSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。"""
    base = base_name(item, settings.place)
    kept, closed = f"{base}_{_GAIN}", f"{base}_{CLOSED}"
    script = Script(None, (kept, closed), (item,))
    system = item.name
    if item.system.d.size > 1:
        system = script.temporary("part")
        script.add(f"{system} = {item.name}.channel{settings.place!r}  # 輸出與輸入的編號")
    locus, gain = script.temporary("locus"), script.temporary("gain")
    script.add(f"{locus} = {script.call(root_locus, system)}")
    script.add(f'print("閉迴路穩定的增益", {locus}.stable_gains)')
    point = script.temporary("point")
    script.add(f"for {point} in {locus}.breakpoints:")
    script.add(f'    print("分離點", {point}.point, "增益", {point}.gain)')
    script.add(f"for {point} in {locus}.crossings:")
    script.add(f'    print("到達穩定的界線", {point}.point, "增益", {point}.gain)')
    script.add(f'print(*{locus}.notes, sep="\\n")')
    if settings.point is None:
        script.add(f"{gain} = {settings.gain!r}")
    else:
        pole = script.temporary("pole")
        script.add(f"{gain}, {pole} = {locus}.nearest({settings.point!r})")
        script.add(f'print("軌跡上最接近的位置", {pole})')
    script.add(f'print("增益", {gain}, "極點", {locus}.poles_at({gain}))')
    script.add(f"{kept} = {script.use(Variable)}({kept!r}, {gain}, '1')")
    script.add(
        f"{closed} = {script.call(feedback, script.call(series, system, gain))}"
        "  # 乘上增益後以負回授接回"
    )
    script.add(f'print("閉迴路", {closed}.stability.value)')
    return script.text()
