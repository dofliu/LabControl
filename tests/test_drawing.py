"""文字描述的圖形：座標和手算比對，錯誤指出是第幾行。"""

import math

import pytest

from labcontrol.apps.drawing import (
    COLORS,
    INK,
    KINDS,
    Arrow,
    Circle,
    Label,
    Lines,
    bounds,
    parse_drawing,
    rounded,
)
from labcontrol.core.spec import ParameterError


def one(text, **values):
    (shape,) = parse_drawing(text)
    return shape.figure(values)


def close(points, expected):
    return [pytest.approx(p, abs=1e-12) for p in expected] == list(points)


def test_basic_shapes():
    assert one("線 0, x, 2*x, 3", x=1.5) == Lines(((0, 1.5), (3, 3)), INK, 2.0)
    assert one("線 0,0, 1,1, 2,0, 顏色=紅, 粗細=4") == Lines(((0, 0), (1, 1), (2, 0)), "red", 4.0)
    assert one("多邊形 0,0, 1,0, 0,1") == Lines(((0, 0), (1, 0), (0, 1)), INK, 2.0, True, True)
    assert one("圓 x, 1, 0.5, 空心, 顏色=藍色", x=2) == Circle((2, 1), 0.5, "blue", 2.0, False)
    assert one("箭頭 0,0,1,2, 顏色=綠") == Arrow((0, 0), (1, 2), "green", 2.0)
    assert one('文字 0, 1, 0.2, "甲, (乙=1) m²"') == Label((0, 1), "甲, (乙=1) m²", 0.2, INK)


def test_rectangles_are_centred_and_rotate_counterclockwise():
    figure = one("矩形 x, 1, 4, 2", x=3)
    assert close(figure.points, [(1, 0), (5, 0), (5, 2), (1, 2)])
    assert figure.filled and figure.closed
    turned = one("矩形 0, 0, 4, 2, 角度=a, 空心", a=math.pi / 2)
    assert close(turned.points, [(1, -2), (1, 2), (-1, 2), (-1, -2)])
    assert not turned.filled
    slanted = one("矩形 1, 2, 2, 0, 角度=radians(30)")
    c, s = math.sqrt(3) / 2, 0.5
    assert close(slanted.points[:2], [(1 - c, 2 - s), (1 + c, 2 + s)])


def test_springs_keep_the_ends_and_the_number_of_coils():
    for x2, y2 in ((4, 0), (0, 3), (-1, -1), (0.1, 0)):
        figure = one("彈簧 1, 1, a, b, 0.5, 圈數=5", a=1 + x2, b=1 + y2)
        points, length = figure.points, math.hypot(x2, y2)
        assert points[0] == (1, 1) and close(points[-1:], [(1 + x2, 1 + y2)])
        # 各點到兩端連線的距離，正負號交替 10 次就是 5 圈。
        side = [((y - 1) * x2 - (x - 1) * y2) / length for x, y in points]
        teeth = side[2:-2]
        assert teeth == pytest.approx([0.25 * (-1) ** k for k in range(10)])
        along = [((x - 1) * x2 + (y - 1) * y2) / length for x, y in points]
        assert along == sorted(along)
    still = one("彈簧 1, 1, 1, 1, 0.5")
    assert {x for x, _ in still.points} == {1.0}


def test_order_comments_and_full_width_symbols():
    shapes = parse_drawing(
        "# 說明\n\n圓　０，１，（ｘ＋１），顏色＝紅\n  ＃ 說明\n線：0, 0, max(x, 1), 1"
    )
    assert [(shape.line, shape.kind) for shape in shapes] == [(3, "圓"), (5, "線")]
    assert shapes[0].figure({"x": 1}) == Circle((0, 1), 2, "red", 2.0, True)
    assert shapes[0].names == shapes[1].names == {"x"}
    assert one("文字 0, 0, 1, “左，右”").text == "左，右"


@pytest.mark.parametrize("name", KINDS)
def test_every_kind_accepts_its_options(name):
    values = ", ".join(["1"] * KINDS[name].count)
    text = ', "甲"' if name == "文字" else ""
    given = {
        "顏色": "顏色=灰",
        "粗細": "粗細=3",
        "空心": "空心",
        "圈數": "圈數=2",
        "角度": "角度=1",
    }
    options = "".join(f", {given[x]}" for x in KINDS[name].options)
    figure = one(f"{name} {values}{text}{options}")
    assert figure.color == "gray"


def test_every_colour_is_usable():
    assert [one(f"圓 0,0,1,顏色={name}").color for name in COLORS] == list(COLORS.values())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "還沒有圖形"),
        ("# 圓 0, 0, 1", "還沒有圖形"),
        ("圓 0,0,1\n三角 0,0", "第 2 行：「三角 0,0」不是以圖形名稱開頭"),
        ("圓", "3 個數值，收到 0 個"),
        ("圓 0, 0", "收到 2 個"),
        ("圓 0, 0, 1, 2", "收到 4 個"),
        ("線 0, 0, 1, 1, 2", "成對"),
        ("線 0, 0", "成對"),
        ("圓 0, 0, 1,", "收到 4 個"),
        ("圓 0, , 1", "空白"),
        ("圓 0, 0, (1", "寫法不正確"),
        ("圓 0, 0, open(1)", "沒有函數 open"),
        ("圓 0, 0, 1, 顏色=紫", "沒有顏色「紫」"),
        ("圓 0, 0, 1, 角度=1", "沒有「角度」"),
        ("圓 0, 0, 1, 空心=1", "沒有「空心」"),
        ("線 0, 0, 1, 1, 空心", "收到 5 個|成對"),
        ("圓 0, 0, 1, 顏色=紅, 顏色=藍", "重複"),
        ("圓 0, 0, 顏色=紅, 1", "「1」的位置不對"),
        ("圓 0, 0, 1, 粗細=0", "粗細「0」不合規定"),
        ("圓 0, 0, 1, 粗細=x", "粗細「x」不合規定"),
        ("圓 0, 0, 1, 粗細=nan", "不合規定"),
        ("彈簧 0,0,1,1,1, 圈數=2.5", "整數"),
        ("彈簧 0,0,1,1,1, 圈數=51", "不合規定"),
        ("文字 0, 0, 1", "沒有內容"),
        ('文字 0, 0, 1, ""', "沒有內容"),
        ('文字 0, 0, 1, "甲', "成對"),
        ("圓 0,0,1\n" * 201, "超過 200"),
    ],
)
def test_mistakes_are_explained(text, message):
    with pytest.raises(ParameterError, match=message) as caught:
        parse_drawing(text)
    assert caught.value.fix


def test_shapes_that_cannot_be_drawn_are_explained():
    assert one("圓 1/x, 0, 1", x=0) == "第 1 行的圓算不出位置"
    assert one("線 0, x, 1, 1", x=math.inf) == "第 1 行的線算不出位置"
    assert one("矩形 x, 0, 1.7e308, 1", x=1.7e308) == "第 1 行的矩形算不出位置"
    assert one("矩形 0, 0, 1, h", h=-0.1) == "第 1 行的矩形，高是負數"
    assert one("圓 0, 0, h", h=-1) == "第 1 行的圓，半徑是負數"
    assert one("圓 0, 0, h", h=-1e-15).radius == 0  # 捨入誤差不算


def test_bounds_and_rounding():
    assert bounds(one("線 3,1, -1,2, 0,-4")) == (-1, -4, 3, 2)
    assert bounds(one("圓 1, 2, 3")) == (-2, -1, 4, 5)
    assert bounds(one("箭頭 1, 2, 0, 5")) == (0, 2, 1, 5)
    assert bounds(one('文字 1, 2, 9, "甲"')) == (1, 2, 1, 2)
    for text in ("線 x,x,1,1", "圓 x,x,x", "箭頭 x,x,x,1", '文字 x, x, x, "甲"', "矩形 x,x,x,x"):
        near, same, other = (rounded(one(text, x=v), 3) for v in (0.5, 0.500001, 0.51))
        assert near == same != other
