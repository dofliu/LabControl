"""機構動畫：由畫面的像素量出位置與大小，和座標比對；同一元件組出滑車與水槽。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPalette
from test_displays import make, near, pixels  # noqa: F401

from labcontrol.apps.binding import ParamBinding, SignalBinding, SignalsBinding
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.animation import Animation
from labcontrol.gui.panel import Panel

BLUE, RED, GREEN = "#1565c0", "#c62828", "#2e7d32"
VIEW = {"left": -2.0, "right": 2.0, "bottom": -1.0, "top": 2.0}

CART = """\
線 -2, 0, 2, 0, 顏色=灰, 粗細=3
矩形 x, 0.4, 0.8, 0.4, 顏色=藍
圓 x - 0.2, 0.1, 0.1, 顏色=紅
圓 x + 0.2, 0.1, 0.1, 顏色=紅"""
TANK = """\
矩形 0, h / 2, 1, h, 顏色=藍
線 -0.52, 1.5, -0.52, 0, 0.52, 0, 0.52, 1.5, 粗細=2"""


def box(display, color):
    """某個顏色在畫面上的範圍，換算成座標：左、下、右、上。"""
    canvas = display.canvas
    rows, columns = np.nonzero(near(pixels(canvas), color))
    scale, origin = canvas.scale, canvas.at((0.0, 0.0))
    return (
        (columns.min() - origin.x()) / scale,
        (origin.y() - rows.max() - 1) / scale,
        (columns.max() + 1 - origin.x()) / scale,
        (origin.y() - rows.min()) / scale,
    )


@pytest.mark.parametrize("size", [(500, 460), (300, 460), (700, 260)])
def test_shapes_are_where_the_coordinates_say(make, size):  # noqa: F811
    """視窗的長寬比改變時，兩個方向的比例仍相同。"""
    display = make(Animation, size, drawing=CART, **VIEW)
    pixel = 1.5 / display.canvas.scale
    for x in (-1.2, 0.0, 0.75):
        display.set_value({"x": x})
        assert box(display, BLUE) == pytest.approx((x - 0.4, 0.2, x + 0.4, 0.6), abs=pixel)
        assert box(display, RED) == pytest.approx((x - 0.3, 0.0, x + 0.3, 0.2), abs=pixel)
    frame = display.canvas.frame()
    assert frame.width() / frame.height() == pytest.approx(4 / 3)


def test_the_same_item_draws_a_tank(make):  # noqa: F811
    display = make(Animation, (500, 460), drawing=TANK, **VIEW)
    pixel = 1.5 / display.canvas.scale
    for h in (0.3, 1.25):
        display.set_value({"h": h})
        assert box(display, BLUE) == pytest.approx((-0.5, 0.0, 0.5, h), abs=2 * pixel)
    display.set_value({"h": 0.0})
    assert not near(pixels(display.canvas), BLUE).any()


def test_rotation_and_arrows(make):  # noqa: F811
    display = make(
        Animation,
        (500, 460),
        drawing="矩形 0, 0.5, 2, 0.1, 角度=a, 顏色=藍\n箭頭 -1, 0, -1 + a, 0, 顏色=紅, 粗細=3",
        **VIEW,
    )
    canvas, angle = display.canvas, math.radians(30)
    display.set_value({"a": angle})
    image = pixels(canvas)
    for side in (-1, 1):  # 逆時針轉 30 度後，右端較高
        at = canvas.at((0.9 * side * math.cos(angle), 0.5 + 0.9 * side * math.sin(angle)))
        assert near(image, BLUE)[int(at.y()), int(at.x())]
    left, _, right, _ = box(display, RED)
    assert right == pytest.approx(-1 + angle, abs=0.03) and left == pytest.approx(-1, abs=0.03)
    columns = np.nonzero(near(image, RED))[1]
    heights = np.bincount(columns)
    assert heights[-3:].max() < heights.max()  # 尖端在終點
    assert np.argmax(heights) > (columns.min() + columns.max()) / 2
    display.set_value({"a": 0.0})  # 長度是 0 的箭頭沒有方向，不畫
    assert not near(pixels(canvas), RED).any()


def test_line_width_does_not_enlarge_filled_shapes(make):  # noqa: F811
    drawing = "矩形 0, 0.5, 1, 0.4, 顏色=藍, 粗細=20\n圓 1.5, 1, 0.2, 顏色=紅, 粗細=20"
    display = make(Animation, (500, 460), drawing=drawing, **VIEW)
    assert box(display, BLUE) == pytest.approx((-0.5, 0.3, 0.5, 0.7), abs=0.015)
    assert box(display, RED) == pytest.approx((1.3, 0.8, 1.7, 1.2), abs=0.015)


def test_later_shapes_are_on_top(make):  # noqa: F811
    """和訊號無關的圖形畫在底圖上，仍要維持前後順序。"""
    still, moving = "矩形 0, 0.5, 1, 1, 顏色=綠", "矩形 x, 0.5, 1, 1, 顏色=藍"
    for drawing, top in ((f"{still}\n{moving}", BLUE), (f"{moving}\n{still}", GREEN)):
        display = make(Animation, (400, 360), drawing=drawing, **VIEW)
        display.set_value({"x": 0.0})
        at = display.canvas.at((0.0, 0.5))
        assert near(pixels(display.canvas), top)[int(at.y()), int(at.x())]


def test_text_is_centred(make):  # noqa: F811
    drawing = '文字 0.5, 0.5, 0.4, "<b>口</b>", 顏色=紅'
    display = make(Animation, (500, 460), drawing=drawing, **VIEW)
    left, bottom, right, top = box(display, RED)
    assert (left + right) / 2 == pytest.approx(0.5, abs=0.05)
    assert (bottom + top) / 2 == pytest.approx(0.5, abs=0.12)
    assert right - left > 1.0  # 標籤照原樣顯示，不當成格式


def test_missing_and_impossible_values_are_noted(make):  # noqa: F811
    display = make(Animation, (500, 460), drawing=CART + "\n圓 0, 1, 1/k, 顏色=綠", **VIEW)
    assert display.message.full == "沒有資料"
    assert not near(pixels(display.canvas), BLUE).any()

    def shown(**values):
        display.set_value(values)
        image = pixels(display.canvas)
        return display.message.full, *(bool(near(image, c).any()) for c in (BLUE, GREEN))

    assert shown(x=0, k=5) == ("", True, True)
    assert shown(x=0, k=0) == ("第 5 行的圓算不出位置", True, False)
    assert shown(x=math.nan, k=5) == ("第 2 行的矩形算不出位置（共 3 個圖形）", False, True)
    assert shown(x=0, k=-1) == ("第 5 行的圓，半徑是負數", True, False)
    assert shown(x=1.85, k=5)[0] == ""  # 部分在畫面內
    assert shown(x=-2.35, k=5)[0] == "有圖形在畫面以外"
    assert shown(x=1e6, k=5) == ("有圖形在畫面以外", False, True)
    for far in (1e12, -1e300):
        note = "第 2 行的矩形離畫面太遠，無法畫出（共 3 個圖形）"
        assert shown(x=far, k=5) == (note, False, True)
    display.set_value(None)
    assert display.message.full == "沒有資料" and display.value is None
    assert not near(pixels(display.canvas), BLUE).any()


def test_shapes_without_signals_are_always_drawn(make):  # noqa: F811
    drawing = "圓 x, y, 0.2, 顏色=藍\n圓 0, 1, 0.2, 顏色=綠"
    display = make(Animation, (500, 460), drawing=drawing, **VIEW)
    assert near(pixels(display.canvas), GREEN).any()
    assert not near(pixels(display.canvas), BLUE).any()
    for x, y in ((-2.3, 0), (2.3, 0), (0, -1.3), (0, 2.3)):
        display.set_value({"x": x, "y": y})
        assert display.message.full == "有圖形在畫面以外", (x, y)
        assert near(pixels(display.canvas), GREEN).any()
    display.set_value({"x": -2.1, "y": -1.1})
    assert display.message.full == ""


@pytest.mark.parametrize(
    "shape",
    [
        "線 -1, -0.5, k, k/2",
        "多邊形 0, 0.4, k, k/2, k, -k",
        "箭頭 0, 0, k, k/2",
    ],
)
def test_large_shapes_keep_their_direction(make, shape):  # noqa: F811
    """端點遠在畫面外時，畫面內的部分仍在正確的位置；兩個方向的斜率不同。"""
    display = make(Animation, (500, 460), drawing=f"{shape}, 顏色=紅, 粗細=3", **VIEW)
    for far in (100.0, 1e5, 3e6):
        display.set_value({"k": far})
        at, image = display.canvas.at((1.0, 0.5)), near(pixels(display.canvas), RED)
        assert image[int(at.y()), int(at.x())], far
        away = display.canvas.at((-1.0, 0.5))
        assert not image[int(away.y()), int(away.x())], far


def test_large_circles_are_exact_or_refused(make):  # noqa: F811
    """圓弧通過畫面時，邊緣和公式相差在 3 點以內；太大時註明，不畫出錯誤的圓弧。"""
    display = make(Animation, (500, 460), drawing="圓 r, 0, r, 顏色=紅", **VIEW)
    canvas = display.canvas
    for r in (3.0, 39.0):
        display.set_value({"r": r})
        image = near(pixels(canvas), RED)
        for y in (-0.5, 0.0, 1.5):
            edge = canvas.at((r - math.sqrt(r * r - y * y), y))
            assert abs(np.argmax(image[int(edge.y())]) - edge.x()) < 3, (r, y)
    display.set_value({"r": 41.0})
    assert display.message.full == "第 1 行的圓太大，無法畫出"
    assert not near(pixels(canvas), RED).any()


def test_nothing_is_drawn_outside_the_frame(make):  # noqa: F811
    display = make(Animation, (700, 260), drawing="圓 0, 0, r, 顏色=紅", **VIEW)
    display.set_value({"r": 30.0})
    frame, image = display.canvas.frame(), near(pixels(display.canvas), RED)
    columns = np.nonzero(image)[1]
    assert abs(columns.min() - frame.left()) <= 2 and abs(columns.max() - frame.right()) <= 2


def test_repaints_only_when_the_picture_changes(qtbot, make):  # noqa: F811
    display = make(Animation, drawing=CART, **VIEW)
    count, original = 0, display.canvas.draw_value

    def draw_value(*args):
        nonlocal count
        count += 1
        original(*args)

    display.canvas.draw_value = draw_value
    display.set_value({"x": 0.5})
    qtbot.waitUntil(lambda: count > 0)
    qtbot.wait(20)
    count = 0
    display.set_value({"x": 0.5 + 1e-9})
    qtbot.wait(20)
    assert count == 0
    display.set_value({"x": 0.51})
    qtbot.waitUntil(lambda: count > 0)


def test_gray_and_ink_are_visible_on_both_backgrounds(make):  # noqa: F811
    for background in ("#eeeeee", "#202020"):
        display = make(Animation, drawing="圓 -1,0,0.5, 顏色=灰\n圓 1,0,0.5", **VIEW)
        display.setPalette(QPalette(QColor(background)))
        for enabled, least in ((True, 90), (False, 35)):
            display.setEnabled(enabled)
            image = pixels(display.canvas).astype(int)

            def at(x, y, image=image, canvas=display.canvas):
                point: QPointF = canvas.at((x, y))
                return image[int(point.y()), int(point.x())].mean()

            assert abs(at(-1, 0) - at(0, 1)) > least and abs(at(1, 0) - at(0, 1)) > least


@pytest.mark.parametrize(
    ("properties", "message"),
    [
        ({"left": 2.0}, "左邊界必須小於右邊界"),
        ({"bottom": 5.0}, "下邊界必須小於上邊界"),
        ({"left": 1e9, "right": 1e9 + 1}, "左邊界至右邊界的範圍"),
        ({"left": -1.7e308, "right": 1.7e308}, "範圍太大或太小"),
        ({"drawing": "圓 0"}, "第 1 行"),
        ({"drawing": "圓 0, 0, x\n圓 0, 0, 1/0"}, "第 2 行的圓算不出位置"),
        ({"drawing": "圓 1e12, 0, 1"}, "第 1 行的圓離畫面太遠"),
        ({"unit": "m"}, "沒有屬性「unit」"),
    ],
)
def test_wrong_properties_are_refused(qtbot, properties, message):
    with pytest.raises(ParameterError, match=message):
        Animation(properties)


# --- 與模型一起使用 ---


@pytest.fixture
def panel(qtbot):
    """位移是 0.5t 公尺，方波是布林。"""
    model = Model(load_library())
    ramp = model.add("labcontrol.sources.ramp", "斜坡", {"slope": 0.5})
    end = model.add("labcontrol.output.terminator", "終端")
    model.connect((ramp, "y"), (end, "u"))
    panel = Panel()
    qtbot.addWidget(panel)
    panel.resize(700, 700)
    panel.show()
    with Execution(Simulation(compile_model(model), "0.1", "rk4"), speed=None) as execution:
        panel.set_execution(execution)
        yield panel, execution, ramp


def group(block_id, *names, unit=None):
    return SignalsBinding(tuple((name, SignalBinding(block_id, "y", unit)) for name in names))


def test_a_cart_and_a_tank_follow_a_running_model(panel):
    """兩個畫面由同一個元件組成，每個時刻的位置和手算相同。"""
    panel, execution, ramp = panel
    cart = panel.add("animation", {"drawing": CART, **VIEW}, group(ramp, "x"))
    tank = panel.add("animation", {"drawing": TANK, **VIEW}, group(ramp, "h", unit="cm"))
    assert cart.item.message.full == "沒有資料" and cart.place.width >= 320
    execution.start(paused=True)
    for step in range(1, 11):
        execution.step()
        assert execution.wait(10)
        panel.refresh()
        x = 0.05 * step
        assert cart.item.value == pytest.approx({"x": x})
        assert tank.item.value == pytest.approx({"h": 100 * x})
    assert box(cart.item, BLUE) == pytest.approx((0.1, 0.2, 0.9, 0.6), abs=0.03)
    panel.set_editing(True)
    assert not cart.item.isEnabled()
    panel.set_execution(None)
    assert cart.item.value is None


def test_a_control_is_not_disturbed_by_an_animation(panel):
    """輸入元件改變參數後會更新相關的元件；沒有訊號的動畫也不可出錯。"""
    panel, execution, ramp = panel
    still = {"drawing": "圓 0, 0, 1"}
    panel.add("animation", still, SignalsBinding())
    panel.add("animation", {"drawing": CART}, group(ramp, "x"))
    slider = panel.add("slider", None, ParamBinding(ramp, "slope"))
    twin = panel.add("number", None, ParamBinding(ramp, "slope"))
    slider.item.changed.emit(2.0)
    assert execution.params(ramp)["slope"] == twin.item.value == 2.0


def test_a_missing_signal_disables_only_that_item(panel):
    panel, _, ramp = panel
    missing = panel.add("animation", None, SignalsBinding())
    gone = panel.add("animation", None, group("b9", "x"))
    good = panel.add("animation", None, group(ramp, "x", "多餘"))
    still = panel.add("animation", {"drawing": "圓 0, 0, 1"}, SignalsBinding())
    assert [i.linked for i in (missing, gone, good, still)] == [False, False, True, True]
    assert "沒有這個名稱的訊號" in missing.note.full and "訊號 x" in gone.note.full
    assert still.item.message.full == ""
    panel.refresh()  # 還沒有資料時不可出錯
    assert good.item.message.full == "沒有資料"
    panel.undo()
    panel.redo()
    assert panel.items[-1].binding == SignalsBinding()
