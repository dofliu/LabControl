"""以文字描述的 2D 圖形：每行一個基本圖形，座標可以是使用訊號的算式。

例如「矩形 x, 0.25, 0.6, 0.3, 顏色=藍」。這裡只解讀文字與計算座標，不依賴 Qt。座標向右與向上為正。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

from labcontrol.core.errors import visible
from labcontrol.core.expression import Expression, ExpressionError, normalize
from labcontrol.core.spec import ParameterError

type Point = tuple[float, float]

INK = "ink"  # 和文字相同的顏色，隨淺色與深色背景改變
COLORS: Mapping[str, str] = MappingProxyType(
    {"黑": INK, "灰": "gray", "藍": "blue", "綠": "green", "黃": "yellow", "紅": "red"}
)
_MOST = 200  # 圖形個數的上限；更多時每次更新會太慢
_COILS = 6
_FULL_WIDTH = str.maketrans("，（）＝＂“”", ',()="""')


# --- 計算後的圖形 ---


@dataclass(frozen=True)
class Lines:
    """相連的線段；``closed`` 時頭尾相接，``filled`` 時塗滿。"""

    points: tuple[Point, ...]
    color: str
    width: float  # 線的粗細（點）
    closed: bool = False
    filled: bool = False


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    color: str
    width: float
    filled: bool


@dataclass(frozen=True)
class Arrow:
    start: Point
    end: Point
    color: str
    width: float


@dataclass(frozen=True)
class Label:
    """以 ``center`` 為中心的文字；``size`` 是字的高度。"""

    center: Point
    text: str
    size: float
    color: str


type Figure = Lines | Circle | Arrow | Label


def bounds(figure: Figure) -> tuple[float, float, float, float]:
    """左、下、右、上；文字只算中心點。"""
    match figure:
        case Lines(points=points):
            xs, ys = zip(*points, strict=True)
        case Circle(center=(x, y), radius=r):
            xs, ys = (x - r, x + r), (y - r, y + r)
        case Arrow(start=a, end=b):
            xs, ys = zip(a, b, strict=True)
        case Label(center=(x, y)):
            xs, ys = (x,), (y,)
    return min(xs), min(ys), max(xs), max(ys)


def rounded(figure: Figure, digits: int) -> Figure:
    """座標取到小數 ``digits`` 位；看不出來的變化因此視為相同的圖形。"""

    def near(point: Point) -> Point:
        return round(point[0], digits), round(point[1], digits)

    match figure:
        case Lines():
            return replace(figure, points=tuple(map(near, figure.points)))
        case Circle():
            return replace(figure, center=near(figure.center), radius=round(figure.radius, digits))
        case Arrow():
            return replace(figure, start=near(figure.start), end=near(figure.end))
    return replace(figure, center=near(figure.center), size=round(figure.size, digits))


# --- 圖形的種類 ---


@dataclass(frozen=True)
class _Style:
    """一行中等號後面的設定；沒有寫時使用預設值。"""

    color: str
    width: float
    filled: bool
    coils: int


def _rectangle(v: Sequence[float], style: _Style) -> Figure:
    x, y, width, height, angle = v
    c, s = math.cos(angle), math.sin(angle)
    corners = [(a * width / 2, b * height / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    points = tuple((x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in corners)
    return Lines(points, style.color, style.width, True, style.filled)


def _pairs(v: Sequence[float]) -> tuple[Point, ...]:
    return tuple(zip(v[::2], v[1::2], strict=True))


def _spring(v: Sequence[float], style: _Style) -> Figure:
    """兩端各留八分之一的直線，中間是鋸齒；長度改變時圈數不變。"""
    x1, y1, x2, y2, width = v
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = ((x2 - x1) / length, (y2 - y1) / length) if length else (1.0, 0.0)
    turns = 2 * style.coils
    along = [0.0, 0.125, *(0.125 + 0.75 * (k + 0.5) / turns for k in range(turns)), 0.875, 1.0]
    side = [0.0, 0.0, *((-1) ** k * width / 2 for k in range(turns)), 0.0, 0.0]
    points = tuple(
        (x1 + ux * length * a - uy * b, y1 + uy * length * a + ux * b)
        for a, b in zip(along, side, strict=True)
    )
    return Lines(points, style.color, style.width)


@dataclass(frozen=True)
class _Kind:
    """``usage`` 是必填的數值。``sizes`` 是不可為負的數值在其中的位置與名稱。"""

    usage: str
    build: Callable[[Sequence[float], _Style], Figure]
    options: tuple[str, ...]
    count: int
    more: bool = False  # 後面還可以再加上一對對的座標
    sizes: Mapping[int, str] = MappingProxyType({})


KINDS: Mapping[str, _Kind] = MappingProxyType(
    {
        "線": _Kind(
            "x1, y1, x2, y2",
            lambda v, s: Lines(_pairs(v), s.color, s.width),
            ("顏色", "粗細"),
            4,
            more=True,
        ),
        "多邊形": _Kind(
            "x1, y1, x2, y2, x3, y3",
            lambda v, s: Lines(_pairs(v), s.color, s.width, True, s.filled),
            ("顏色", "粗細", "空心"),
            6,
            more=True,
        ),
        "矩形": _Kind(
            "中心 x, 中心 y, 寬, 高",
            _rectangle,
            ("角度", "顏色", "粗細", "空心"),
            4,
            sizes={2: "寬", 3: "高"},
        ),
        "圓": _Kind(
            "中心 x, 中心 y, 半徑",
            lambda v, s: Circle((v[0], v[1]), v[2], s.color, s.width, s.filled),
            ("顏色", "粗細", "空心"),
            3,
            sizes={2: "半徑"},
        ),
        "彈簧": _Kind(
            "x1, y1, x2, y2, 寬",
            _spring,
            ("圈數", "顏色", "粗細"),
            5,
            sizes={4: "寬"},
        ),
        "箭頭": _Kind(
            "x1, y1, x2, y2",
            lambda v, s: Arrow((v[0], v[1]), (v[2], v[3]), s.color, s.width),
            ("顏色", "粗細"),
            4,
        ),
        "文字": _Kind(
            '中心 x, 中心 y, 字高, "內容"',
            lambda v, s: Label((v[0], v[1]), "", v[2], s.color),
            ("顏色",),
            3,
            sizes={2: "字高"},
        ),
    }
)


# --- 解讀 ---


@dataclass(frozen=True)
class Shape:
    """一行文字描述的圖形。"""

    line: int
    kind: str
    terms: tuple[Expression, ...]
    style: _Style
    text: str = ""

    @property
    def names(self) -> frozenset[str]:
        return frozenset().union(*(term.names for term in self.terms))

    def figure(self, values: Mapping[str, float]) -> Figure | str:
        """計算目前的圖形；無法畫出時傳回原因。"""
        numbers = [term(values) for term in self.terms]
        if not all(map(math.isfinite, numbers)):
            return f"第 {self.line} 行的{self.kind}算不出位置"
        kind = KINDS[self.kind]
        for index, name in kind.sizes.items():
            if numbers[index] < 0:
                # 例如液位在 0 附近的捨入誤差，不算負數。
                if numbers[index] < -1e-9:
                    return f"第 {self.line} 行的{self.kind}，{name}是負數"
                numbers[index] = 0.0
        try:
            figure = kind.build(numbers, self.style)
        except OverflowError:
            return f"第 {self.line} 行的{self.kind}算不出位置"
        if not all(map(math.isfinite, bounds(figure))):
            return f"第 {self.line} 行的{self.kind}算不出位置"
        if isinstance(figure, Label):
            return replace(figure, text=self.text)
        return figure


def parse_drawing(text: str) -> tuple[Shape, ...]:
    """每行一個圖形，後面的在上方；空白行與 # 開頭的行略過。"""
    shapes = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line[0] in "#＃":
            continue
        try:
            shapes.append(_parse_line(number, line))
        except ExpressionError as error:
            raise ParameterError(
                f"圖形第 {number} 行：{visible(error.reason)}", fix=visible(error.fix)
            ) from None
    if not shapes:
        raise ParameterError("還沒有圖形", fix="每行寫一個圖形，例如「圓 0, 0, 0.5」")
    if len(shapes) > _MOST:
        raise ParameterError(f"圖形超過 {_MOST} 個", fix="減少圖形")
    return tuple(shapes)


def _split(line: str) -> list[str]:
    """以逗號分開；括號與雙引號中的逗號不分開。"""
    parts, depth, quoted = [""], 0, False
    for original, char in zip(line, line.translate(_FULL_WIDTH), strict=True):
        if char == '"':
            quoted = not quoted
        elif not quoted:
            depth += (char == "(") - (char == ")")
            if char == "," and depth == 0:
                parts.append("")
                continue
        parts[-1] += original if quoted and char != '"' else char
    if quoted:
        raise ExpressionError("雙引號沒有成對", fix='文字前後各加一個雙引號，例如 "水槽"')
    return [part.strip() for part in parts]


def _parse_line(number: int, line: str) -> Shape:
    name = next((name for name in KINDS if line.startswith(name)), None)
    if name is None:
        raise ExpressionError(
            f"「{line}」不是以圖形名稱開頭", fix=f"可用的圖形：{'、'.join(KINDS)}"
        )
    kind = KINDS[name]
    parts = _split(line[len(name) :].lstrip(" \t\u3000:："))
    usage = f"寫成「{name} {kind.usage}」"
    if kind.options:
        usage += f"，之後可加上{'、'.join(kind.options)}"

    content = None
    options: dict[str, str] = {}
    terms: list[str] = []
    for part in parts:
        key, equals, value = part.partition("=")
        key = key.strip()
        if len(part) >= 2 and part[0] == part[-1] == '"' and name == "文字" and content is None:
            content = part[1:-1]
        elif part == "空心" and "空心" in kind.options:
            options["空心"] = ""
        elif equals and '"' not in key:
            if key not in kind.options or key == "空心":
                raise ExpressionError(f"{name}沒有「{key}」這項設定", fix=usage)
            if key in options:
                raise ExpressionError(f"「{key}」重複", fix="只保留其中一個")
            options[key] = value.strip()
        elif options or content is not None:
            raise ExpressionError(f"「{part}」的位置不對", fix=usage)
        else:
            terms.append(part)
    extra = len(terms) - kind.count
    if extra < 0 or (extra > 0 and (not kind.more or extra % 2)):
        need = f"至少 {kind.count} 個、成對的" if kind.more else f" {kind.count} 個"
        given = 0 if terms == [""] else len(terms)
        raise ExpressionError(f"{name}需要{need}數值，收到 {given} 個", fix=usage)
    if name == "文字" and not content:
        raise ExpressionError("文字沒有內容", fix=usage)
    if name == "矩形":
        terms.append(options.get("角度", "0"))
    return Shape(number, name, tuple(map(Expression, terms)), _style(options), content or "")


def _style(options: Mapping[str, str]) -> _Style:
    color = options.get("顏色", "黑").removesuffix("色")
    if color not in COLORS:
        raise ExpressionError(f"沒有顏色「{color}」", fix=f"可用的顏色：{'、'.join(COLORS)}")
    width = _constant(options, "粗細", 2.0, 0.5, 50.0)
    coils = _constant(options, "圈數", _COILS, 1, 50)
    if not float(coils).is_integer():
        raise ExpressionError("圈數不是整數", fix="改用整數")
    return _Style(COLORS[color], width, "空心" not in options, int(coils))


def _constant(options: Mapping[str, str], name: str, default: float, low: float, high: float):
    if name not in options:
        return default
    try:
        value = float(normalize(options[name]))
    except ValueError:
        value = math.nan
    if not low <= value <= high:
        raise ExpressionError(
            f"{name}「{options[name]}」不合規定",
            fix=f"填入 {low:g} 至 {high:g} 的數字，不可使用算式",
        )
    return value
