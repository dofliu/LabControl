"""把變數換成曲線：橫軸的選擇、向量與矩陣的拆法、不能對應的資料，以及沒有畫出的說明。"""

import numpy as np
import pytest

from labcontrol.analysis.curves import figure, usable_as_axis
from labcontrol.analysis.workspace import Variable, WorkspaceError
from labcontrol.core.signals import EnumSpec

T = np.array([0.0, 0.1, 0.4])


def test_time_series_use_time_and_arrays_use_numbers_from_one():
    w = Variable("w", [1, 2, 4], "rad/s", T)
    found = figure([w])
    (curve,) = found.curves
    assert (curve.name, curve.unit, curve.discrete) == ("w", "rad/s", False)
    assert curve.x.tolist() == T.tolist() and curve.y.tolist() == [1, 2, 4]
    assert (found.label, found.ordered, found.notes) == ("時間 (s)", True, ())
    found = figure([Variable("v", [5, 6])])
    assert found.curves[0].x.tolist() == [1, 2]
    assert found.label == "編號"


def test_every_element_gets_the_name_and_values_of_its_own_position():
    values = np.arange(18.0).reshape(3, 2, 3)
    curves = figure([Variable("M", values, time=T)]).curves
    assert [c.name for c in curves] == [f"M({i},{j})" for i in (1, 2) for j in (1, 2, 3)]
    for curve in curves:
        i, j = (int(x) - 1 for x in curve.name[2:-1].split(","))
        assert curve.y.tolist() == values[:, i, j].tolist()
    columns = figure([Variable("A", [[1, 2], [3, 4], [5, 6]])]).curves
    assert [(c.name, c.y.tolist()) for c in columns] == [
        ("A(:,1)", [1, 3, 5]),
        ("A(:,2)", [2, 4, 6]),
    ]


def test_booleans_and_enums_are_discrete():
    state = Variable("s", [0, 1, 0], time=T, enum=EnumSpec("狀態", {0: "關", 1: "開"}))
    flag = Variable("b", [True, False, True], time=T)
    assert [c.discrete for c in figure([state, flag]).curves] == [True, True]


def test_what_is_not_drawn_is_explained():
    found = figure(
        [Variable("K", 3), Variable("Z", [1j, 2]), Variable("空", []), Variable("v", [1])]
    )
    assert [c.name for c in found.curves] == ["v"]
    assert found.notes == ("「K」只有一個值，沒有畫出", "「Z」是複數，沒有畫出", "「空」沒有資料")


def test_limit_counts_every_curve_that_is_left_out():
    wide = Variable("寬", np.zeros((2, 30)))
    found = figure([wide, Variable("a", [1, 2]), wide.with_unit("V")], limit=32)
    assert len(found.curves) == 32
    assert found.curves[30].name == "a"
    assert found.notes == ("只畫出前 32 條曲線，另有 29 條沒有畫出",)


def test_another_variable_as_axis():
    x, y = Variable("x", [3, 1, 2], "mm", T), Variable("y", [9, 1, 4], time=T)
    found = figure([y], x)
    assert found.curves[0].x.tolist() == [3, 1, 2]
    assert (found.label, found.ordered) == ("x (mm)", False)


@pytest.mark.parametrize(
    ("variable", "axis", "reason"),
    [
        (Variable("y", [1, 2]), Variable("x", [1, 2, 3]), "有 2 筆"),
        (Variable("y", [1, 2, 3], time=T), Variable("x", [1, 2, 3]), "只有一個是時間序列"),
        (Variable("y", [1, 2, 3], time=T), Variable("x", [1, 2, 3], time=T + 1), "時間不同"),
        (Variable("y", [1]), Variable("x", 1), "不能當成橫軸"),
        (Variable("y", [1]), Variable("x", [1j]), "不能當成橫軸"),
        (Variable("y", [1]), Variable("x", [True]), "不能當成橫軸"),
        (Variable("y", [1, 2, 3], time=T), None, "不能畫在同一張圖"),
    ],
)
def test_data_that_does_not_correspond_is_refused(variable, axis, reason):
    chosen = [variable] if axis is not None else [variable, Variable("v", [1, 2, 3])]
    with pytest.raises(WorkspaceError, match=reason):
        figure(chosen, axis)


def test_only_one_real_number_per_row_can_be_an_axis():
    assert usable_as_axis(Variable("x", [1, 2]))
    assert not usable_as_axis(Variable("x", [[1, 2]]))
    assert not usable_as_axis(Variable("x", [0], enum=EnumSpec("e", {0: "a"})))
