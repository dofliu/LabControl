"""顯示元件：刻度與區段、數值文字、超出範圍與沒有資料，以及由畫面像素量得的指針與液面。"""

import math
import random
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPalette

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.animation import Animation
from labcontrol.gui.controls import CONTROLS
from labcontrol.gui.displays import (
    DISPLAYS,
    Dial,
    Gauge,
    Indicator,
    Level,
    NumberDisplay,
    _fit_font,
    parse_zones,
)

# 顯示單一數值的元件；機構動畫另見 test_animation.py。
SINGLE = [cls for cls in DISPLAYS.values() if cls is not Animation]

RANGED = (Gauge, Level)
RED, GREEN = QColor("#c62828"), QColor("#2e7d32")
ZONES = "0 至 2 = 黃 過低\n2 至 8 = 綠\n8 至 10 = 紅 過高"


@pytest.fixture
def make(qtbot):
    def build(cls, size=(240, 280), **properties):
        display = cls(properties)
        palette = QPalette(QColor("#eeeeee"))  # 不受執行環境的配色影響
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#0000ff"))
        display.setPalette(palette)
        qtbot.addWidget(display)
        display.resize(*size)
        display.show()
        return display

    return build


def pixels(widget):
    """畫面的 RGB 陣列（高、寬、3）。"""
    window = widget.window()  # 由視窗擷取才有背景
    area = QRect(widget.mapTo(window, QPoint()), widget.size())
    image = window.grab(area).toImage().convertToFormat(QImage.Format.Format_RGB888)
    # 複製一份；影像釋放後，原本的記憶體就不能再讀。
    data = np.frombuffer(image.constBits(), np.uint8, image.sizeInBytes()).copy()
    rows = data.reshape(image.height(), image.bytesPerLine())[:, : 3 * image.width()]
    return rows.reshape(image.height(), image.width(), 3)


def near(image, color, tolerance=12):
    rgb = np.array(QColor(color).getRgb()[:3])
    return np.abs(image.astype(int) - rgb).max(axis=2) <= tolerance


# --- 刻度與區段 ---


def test_ticks_match_exact_fractions():
    """刻度是範圍內所有「間隔的整數倍」，間隔是 1、2、5 乘以 10 的次方中，最密而不超過段數的。"""
    rng = random.Random(1)
    for _ in range(300):
        unit = Fraction(10) ** rng.randint(-6, 6)
        low = rng.randint(-60, 60) * unit
        high = low + rng.randint(1, 99) * unit
        count = rng.choice([1, 2, 3, 5, 10])
        steps = [Fraction(10) ** e * d for e in range(-9, 11) for d in (1, 2, 5)]
        step = min(s for s in steps if s * count >= high - low)
        expected = [float(step * k) for k in range(math.ceil(low / step), high // step + 1)]
        assert Dial(float(low), float(high)).ticks(count) == expected


def test_fraction_is_clamped_only_for_drawing():
    dial = Dial(-5, 15)
    values = (-math.inf, -6, -5, 0, 5, 15, 16, math.inf)
    assert [dial.fraction(v) for v in values] == [0, 0, 0, 0.25, 0.5, 1, 1, 1]
    assert [dial.contains(v) for v in values] == [False, False, *[True] * 4, False, False]


def test_zone_boundaries_and_values_beyond_the_range():
    dial = Dial(0, 10, ZONES)
    colors = {-1: "yellow", 0: "yellow", 1.99: "yellow", 2: "green", 7.99: "green"}
    colors |= {8: "red", 10: "red", 10.1: "red", math.inf: "red", -math.inf: "yellow"}
    assert {v: dial.zone(v).color for v in colors} == colors
    # 沒有接到端點的區段不延伸；不相接的區段包含自己的兩端。
    dial = Dial(0, 10, "6 至 9 = 紅\n1 至 3 = 藍")
    found = [dial.zone(v) and dial.zone(v).color for v in (-1, 0.5, 1, 3, 3.1, 6, 9, 9.1, 11)]
    assert found == [None, None, "blue", "blue", None, "red", "red", None, None]


def test_zone_text_accepts_chinese_input_and_keeps_the_description():
    zones = parse_zones("８～１０＝紅色　過高 m² = 危險\n\n -5 ~ −1e0 = 藍", -5, 10)
    assert [(z.low, z.high, z.color, z.text) for z in zones] == [
        (-5, -1, "blue", ""),
        (8, 10, "red", "過高 m² = 危險"),
    ]


@pytest.mark.parametrize(
    ("properties", "words"),
    [
        ({"zones": "8 = 紅"}, "寫法不正確"),
        ({"zones": "1 至 2 至 3 = 紅"}, "寫法不正確"),
        ({"zones": "1 至 2 = 紫"}, "寫法不正確"),
        ({"zones": "1 至 2"}, "寫法不正確"),
        ({"zones": "nan 至 2 = 紅"}, "寫法不正確"),
        ({"zones": "1 至 inf = 紅"}, "寫法不正確"),
        ({"zones": "2 至 1 = 紅"}, "起點不小於終點"),
        ({"zones": "2 至 2 = 紅"}, "起點不小於終點"),
        ({"zones": "8 至 11 = 紅"}, "不在範圍內"),
        ({"zones": "-1 至 1 = 紅"}, "不在範圍內"),
        ({"zones": "5 至 8 = 紅\n1 至 6 = 綠"}, "重疊"),
        ({"minimum": 10}, "最小值必須小於最大值"),
        ({"minimum": 1e9, "maximum": 1e9 + 1}, "無法分辨"),
        ({"minimum": -1e308, "maximum": 1e308}, "超出可計算"),
        ({"text": "x"}, "沒有屬性「text」"),
    ],
)
@pytest.mark.parametrize("cls", RANGED)
def test_bad_properties_are_explained(qtbot, cls, properties, words):
    with pytest.raises(ParameterError, match=words):
        cls(properties)


# --- 數值文字 ---


@pytest.mark.parametrize(
    ("low", "high", "value", "text"),
    [
        (0, 10, 1 / 3, "0.33"),
        (0, 10, -0.001, "0.00"),
        (0, 300, 123.44, "123.4"),
        (0, 3000, 1234.5678, "1235"),
        (0, 0.3, 0.1, "0.1000"),
        (0, 3e-6, 1.23456e-6, "1.235e-06"),
        (1e8, 1.01e8, 100123456, "1.00123e+08"),
        (0, 1e9, 123456789, "1.235e+08"),
        (0, 10, 1e300, "1e+300"),
        (0, 10, -math.inf, "-inf"),
    ],
)
def test_reading_resolves_a_thousandth_of_the_range(make, low, high, value, text):
    for cls in RANGED:
        display = make(cls, minimum=low, maximum=high)
        display.set_value(value)
        assert float(display.canvas.shown[1]) == float(text)
        assert display.canvas.shown[1] == text


@pytest.mark.parametrize(
    ("style", "digits", "value", "text"),
    [
        ("significant", 5, math.pi, "3.1416"),
        ("significant", 5, 0.0, "0"),
        ("significant", 1, 1234, "1e+03"),
        ("significant", 15, 0.1, "0.1"),
        ("fixed", 2, 2, "2.00"),
        ("fixed", 0, 2.6, "3"),
        ("fixed", 2, -0.001, "0.00"),
        ("fixed", 2, 1e300, "1.00e+300"),
        ("scientific", 3, -1.6e-19, "-1.600e-19"),
        ("fixed", 2, math.nan, "nan"),
        ("significant", 5, math.inf, "inf"),
        ("fixed", 2, True, "真"),
        ("fixed", 2, np.False_, "假"),
        ("fixed", 2, np.float64(1.5), "1.50"),
        ("fixed", 2, "等待\n啟動\x00", "等待 啟動\\x00"),
        ("fixed", 2, None, "—"),
    ],
)
def test_number_display_formats(make, style, digits, value, text):
    display = make(NumberDisplay, format=style, digits=digits)
    display.set_value(value)
    assert display.canvas.text == text


def test_significant_digits_must_be_positive(qtbot):
    with pytest.raises(ParameterError, match="至少為 1"):
        NumberDisplay({"digits": 0})
    NumberDisplay({"digits": 0, "format": "fixed"})


def test_numbers_are_never_cut(qtbot):
    for text in ("8", "-1.23456789012345e-300"):
        for width in (60, 90, 400):
            font = _fit_font(QFont(), [text], width, 40)
            metrics = QFontMetricsF(font)
            assert metrics.horizontalAdvance(text) <= width and metrics.height() <= 41
            larger = QFont(font)  # 再大一些就放不下，因此沒有不必要地縮小
            larger.setPixelSize(font.pixelSize() + 3)
            metrics = QFontMetricsF(larger)
            assert metrics.horizontalAdvance(text) > width or metrics.height() > 40


# --- 狀態 ---


@pytest.mark.parametrize("cls", RANGED)
def test_out_of_range_and_missing_values_are_reported(make, cls):
    display = make(cls, zones=ZONES)

    def shown(value):
        display.set_value(value)
        fraction, _, color = display.canvas.shown
        return fraction, color, display.message.full

    assert display.message.full == "沒有資料"
    assert shown(5) == (0.5, "green", "")
    assert shown(9) == (0.9, "red", "過高")
    assert shown(12) == (1, "red", "過高，超出 0 至 10")
    assert shown(-math.inf) == (0, "yellow", "過低，超出 0 至 10")
    assert shown(math.nan) == (None, "", "不是有效的數值")
    assert shown(None) == (None, "", "沒有資料")
    assert display.value is None
    assert shown(np.float32(2.5)) == (0.25, "green", "")
    plain = make(cls)
    plain.set_value(10.5)
    assert plain.canvas.shown == (1, "10.50", "") and plain.message.full == "超出 0 至 10"


def test_problems_use_the_warning_colour(make):
    display = make(Gauge, zones=ZONES)
    colors = []
    for value in (5, 1, 9, 5, 11, math.nan, None):
        display.set_value(value)
        colors.append(display.message.palette().color(QPalette.ColorRole.WindowText).name())
    normal, problem = colors[0], colors[2]
    assert normal != problem
    same = make(Gauge, zones="0 至 5 = 綠 注意\n5 至 10 = 紅 注意")  # 文字相同時仍要換色
    for value, color in ((1, normal), (9, problem)):
        same.set_value(value)
        assert same.message.palette().color(QPalette.ColorRole.WindowText).name() == color
    assert colors == [normal, normal, problem, normal, problem, problem, normal]


@pytest.mark.parametrize("cls", SINGLE)
@pytest.mark.parametrize("value", [[1.0, 2.0], np.zeros((1, 1)), 1j, object()])
def test_only_single_values_are_accepted(make, cls, value):
    display = make(cls)
    display.set_value(1)
    with pytest.raises(ParameterError, match="單一數值"):
        display.set_value(value)
    assert display.value == 1


@pytest.mark.parametrize("cls", [Indicator, Gauge, Level])
def test_text_is_only_for_the_number_display(make, cls):
    with pytest.raises(ParameterError, match="單一數值"):
        make(cls).set_value("3")


def test_indicator_states(make):
    display = make(Indicator, on_text="過高", off_text="正常")

    def shown(value):
        display.set_value(value)
        return display.lamp.state, display.message.full

    assert display.message.full == "沒有資料" and display.lamp.state is None
    assert [shown(v) for v in (True, False, 0.5, 0, np.True_, -math.inf)] == [
        (True, "過高"),
        (False, "正常"),
        (True, "過高"),
        (False, "正常"),
        (True, "過高"),
        (True, "過高"),
    ]
    assert shown(math.nan) == (None, "不是有效的數值")
    assert shown(None) == (None, "沒有資料")


def test_type_ids_are_unique_across_the_panel():
    assert len(DISPLAYS) == 5 and not DISPLAYS.keys() & CONTROLS.keys()


# --- 畫面 ---


@pytest.mark.parametrize("size", [(240, 280), (120, 400), (400, 160)])
def test_needle_points_to_the_value(make, size):
    """由指針像素的重心求角度，和 270 度刻度的公式比對。"""
    display = make(Gauge, size, minimum=-5, maximum=15)
    canvas = display.canvas
    center, radius = canvas.geometry_of()
    y, x = np.mgrid[0 : canvas.height(), 0 : canvas.width()] + 0.5
    dx, dy = x - center.x(), center.y() - y
    distance = np.hypot(dx, dy)
    ring = (distance > 0.15 * radius) & (distance < 0.41 * radius)  # 圓心與刻度數字之間
    for value in (-9, -5, -1.7, 0, 5, 9.3, 15, 99):
        display.set_value(value)
        weight = (255.0 - pixels(canvas).mean(axis=2)) * ring
        weight -= np.median(weight[ring]) * ring
        weight = weight.clip(0)
        angle = math.degrees(math.atan2((weight * dy).sum(), (weight * dx).sum()))
        expected = 225 - 270 * (min(max(value, -5), 15) + 5) / 20
        assert abs((angle - expected + 180) % 360 - 180) < 1.5


def test_gauge_arc_starts_at_zero(make):
    display = make(Gauge, minimum=-10, maximum=10)
    canvas = display.canvas
    center, radius = canvas.geometry_of()

    def filled(value):
        display.set_value(value)
        blue = near(pixels(canvas), "#0000ff")
        found = []
        for k in range(1, 40):
            point = center + canvas.direction(k / 40) * (0.87 * radius)
            if blue[int(point.y()), int(point.x())]:
                found.append(k)
        return found

    # 正中央（20）剛好在弧線的端點，兩種結果都可以。
    assert set(filled(4.9)) - {20} == set(range(21, 30))
    assert set(filled(-4.9)) - {20} == set(range(11, 20))


@pytest.mark.parametrize("size", [(200, 300), (100, 160), (400, 200)])
def test_level_height_is_proportional(make, size):
    display = make(Level, size, minimum=2, maximum=6, zones="5 至 6 = 紅")
    canvas = display.canvas
    body = canvas.body()
    column = int(body.center().x())
    for value, color in ((2, None), (3, "#0000ff"), (4.5, "#0000ff"), (5.5, RED), (7, RED)):
        display.set_value(value)
        image = pixels(canvas)
        height = near(image, color)[:, column].sum() if color else 0
        if color is None:
            assert not near(image, "#0000ff").any()
        # 邊線蓋住底部一個像素，上緣的反鋸齒也可能少算一個。
        expected = (min(value, 6) - 2) / 4 * body.height()
        assert expected - 3 <= height <= expected + 1


@pytest.mark.parametrize("cls", RANGED)
@pytest.mark.parametrize("ratio", [1, 2])
def test_labels_do_not_overlap(make, cls, ratio):
    rng = random.Random(2)
    written = 0
    for _ in range(40):
        size = (rng.randint(105, 400), rng.randint(140, 400))
        low = rng.choice([0, -50, 1e6, -3e-5, 0.1])
        high = low + abs(low or 1) * rng.choice([0.001, 0.3, 2, 7, 1e4])
        display = make(cls, size, minimum=low, maximum=high)
        canvas = display.canvas
        canvas.grab()
        boxes = canvas.label_boxes
        written += len(boxes)
        assert not any(a.intersects(b) for a, b in combinations(boxes, 2))
        assert all(canvas.rect().toRectF().contains(box) for box in boxes)
        if cls is Gauge:
            center, radius = canvas.geometry_of()
            for box in boxes:
                corners = (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight())
                assert max(math.hypot(*(c - center).toTuple()) for c in corners) < 0.86 * radius
                assert not box.contains(center) and box.bottom() <= center.y() + 0.62 * radius
    assert written > 100


def test_normal_range_has_all_labels(make):
    for cls in RANGED:
        display = make(cls)
        display.canvas.grab()
        assert len(display.canvas.label_boxes) == 11


def test_lamp_states_differ_without_colour(make):
    """轉成灰階後仍分得出三種狀態。"""
    display = make(Indicator, color="red")
    images = []
    for value in (True, False, None):
        display.set_value(value)
        images.append(pixels(display.lamp).mean(axis=2))
    middle = tuple(n // 2 + 6 for n in images[0].shape)
    assert images[1][middle] - images[0][middle] > 60
    assert np.abs(images[1] - images[2]).max() > 60
    display.set_value(True)
    assert near(pixels(display.lamp), RED).sum() > 200

    # 沿著圓周取樣：不亮時是完整的圓，沒有資料時是斷開的圓。
    height, width = images[0].shape
    radius = min(height, width, 120) / 2 - 2
    angles = np.linspace(0, 2 * math.pi, 360)
    y = (height / 2 + 0.94 * radius * np.sin(angles)).astype(int)
    x = (width / 2 + 0.94 * radius * np.cos(angles)).astype(int)
    off, missing = (np.ptp(image[y, x]) for image in images[1:])
    assert off < 60 < missing


@pytest.mark.parametrize("cls", SINGLE)
def test_repaints_only_when_the_picture_changes(qtbot, make, cls):
    display = make(cls)
    canvas = display.lamp if cls is Indicator else display.canvas
    count = 0
    original = canvas.draw_value

    def draw_value(*args):
        nonlocal count
        count += 1
        original(*args)

    canvas.draw_value = draw_value
    display.set_value(1.0)
    qtbot.waitUntil(lambda: count > 0)
    qtbot.wait(20)
    count = 0
    for _ in range(3):
        display.set_value(1.0 + 1e-9)
        qtbot.wait(5)
    assert count == 0
    display.set_value(0.0)
    qtbot.waitUntil(lambda: count > 0)


def test_face_follows_size_and_colours(make):
    display = make(Gauge)
    canvas = display.canvas

    def tick():  # 中央的刻度線屬於底圖
        center, radius = canvas.geometry_of()
        x = int(center.x())
        return pixels(canvas)[int(center.y() - 0.79 * radius), x - 1 : x + 2].mean(axis=1)

    normal = tick().min()
    assert normal < 150
    display.setEnabled(False)
    assert tick().min() > normal + 40
    display.setEnabled(True)
    assert tick().min() == normal
    display.resize(150, 170)
    assert tick().min() < 150  # 線可能跨在兩個像素上；底圖沒有更新時這裡是背景
    display.setPalette(QPalette(QColor("#202020")))
    assert tick().max() > 100


@pytest.mark.parametrize("cls", SINGLE)
def test_text_from_a_file_is_shown_as_plain_text(make, cls):
    given = {"title": "<b>甲</b>\u202e"}
    if cls is not Indicator:
        given["unit"] = "\u202em"
    display = make(cls, **given)
    assert display.title_label.full == "<b>甲</b>\\u202e"
    assert display.title_label.textFormat() is Qt.TextFormat.PlainText
    if cls is not Indicator:
        assert display.canvas.unit == "\\u202em"


# --- 與模擬一起使用 ---


def test_displays_follow_a_running_model(make):
    """斜坡 0.5t 接到各元件；每個時刻的顯示和手算相同。"""
    model = Model(load_library())
    ramp = model.add("labcontrol.sources.ramp", "斜坡", {"slope": 0.5})
    end = model.add("labcontrol.output.terminator", "終端")
    model.connect((ramp, "y"), (end, "u"))
    simulation = Simulation(compile_model(model), "0.1", "rk4")
    gauge, level = (make(cls, maximum=1, zones="0.8 至 1 = 紅 過高") for cls in RANGED)
    number = make(NumberDisplay, format="fixed", digits=2)
    with Execution(simulation, speed=None) as execution:
        execution.start(paused=True)
        for step in range(1, 25):
            execution.step()
            assert execution.wait(10)
            value = execution.latest[1][0]
            for display in (gauge, level, number):
                display.set_value(value)
            expected = Fraction(step, 20)
            for display in (gauge, level):
                fraction, _, color = display.canvas.shown
                assert fraction == pytest.approx(min(float(expected), 1), abs=1e-4)
                if expected != Fraction(4, 5):  # 邊界上的值受浮點誤差影響
                    assert color == ("red" if expected > Fraction(4, 5) else "")
            assert float(number.canvas.text) == pytest.approx(float(expected), abs=0.0051)
