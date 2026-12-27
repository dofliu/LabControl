"""最佳化：和公開的最佳值、解析解及 SciPy 的其他方法比對，並另外確認限制條件。"""

import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq, differential_evolution, linprog, lsq_linear

from labcontrol.analysis import optimization
from labcontrol.analysis.optimization import OptimizationError, Range, optimize
from labcontrol.analysis.workspace import Variable, WorkspaceError
from labcontrol.core.units import Quantity as Q
from labcontrol.core.units import Temperature, UnitError


def refused(*args, **options):
    with pytest.raises(OptimizationError) as caught:
        optimize(*args, **options)
    assert caught.value.fix
    return caught.value.reason


def box(names, low, high):
    return {name: (low, high) for name in names}


def computed(text, result):
    """以 Python 計算算式，不使用本軟體的算式解讀。"""
    names = {name: getattr(math, name) for name in ("sin", "cos", "exp", "log", "sqrt", "pi")}
    names |= {v.name: float(v.values) for v in result.variables}
    return eval(text, {"abs": abs, "max": max, **names})


# --- 公開的最佳值 ---

HARTMANN = "+".join(
    f"-{c}*exp(-({a}*(x-{p})**2+10*(y-{q})**2+{b}*(z-{r})**2))"
    for c, a, b, p, q, r in (
        (1.0, 3, 30, 0.3689, 0.1170, 0.2673),
        (1.2, 0.1, 35, 0.4699, 0.4387, 0.7470),
        (3.0, 3, 30, 0.1091, 0.8732, 0.5547),
        (3.2, 0.1, 35, 0.03815, 0.5743, 0.8828),
    )
)
# 前半沒有限制條件，後半是 Hock-Schittkowski 與 CEC 2006 的題目。
KNOWN = {
    "Branin": (
        "(y-5.1/(4*pi**2)*x**2+5/pi*x-6)**2+10*(1-1/(8*pi))*cos(x)+10",
        {"x": (-5, 10), "y": (0, 15)},
        [],
        10 / (8 * math.pi),
    ),
    "六峰駱駝": (
        "(4-2.1*x**2+x**4/3)*x**2+x*y+(-4+4*y**2)*y**2",
        {"x": (-3, 3), "y": (-2, 2)},
        [],
        -1.031628453489877,
    ),
    "Goldstein-Price": (
        "(1+(x+y+1)**2*(19-14*x+3*x**2-14*y+6*x*y+3*y**2))"
        "*(30+(2*x-3*y)**2*(18-32*x+12*x**2+48*y-36*x*y+27*y**2))",
        box("xy", -2, 2),
        [],
        3,
    ),
    "Hartmann": (HARTMANN, box("xyz", 0, 1), [], -3.862782147820756),
    "彎曲的谷": (
        "+".join(f"100*({b}-{a}**2)**2+(1-{a})**2" for a, b in ("ab", "bc", "cd", "de")),
        box("abcde", -5, 10),
        [],
        0,
    ),
    "平坦的低點": (
        "(a+10*b)**2+5*(c-d)**2+(b-2*c)**4+10*(a-d)**4",
        box("abcd", -4, 5),
        [],
        0,
    ),
    "HS71": (
        "a*d*(a+b+c)+c",
        box("abcd", 1, 5),
        ["a*b*c*d >= 25", "a**2+b**2+c**2+d**2 = 40"],
        17.0140172891520,
    ),
    "Rosen-Suzuki": (
        "a**2+b**2+2*c**2+d**2-5*a-5*b-21*c+7*d",
        box("abcd", -5, 5),
        [
            "a**2+b**2+c**2+d**2+a-b+c-d <= 8",
            "a**2+2*b**2+c**2+2*d**2-a-d <= 10",
            "2*a**2+b**2+c**2+2*a-b-d <= 5",
        ],
        -44,
    ),
    "g06 極窄的區域": (
        "(a-10)**3+(b-20)**3",
        {"a": (13, 100), "b": (0, 100)},
        ["(a-5)**2+(b-5)**2 >= 100", "(a-6)**2+(b-5)**2 <= 82.81"],
        -6961.81387558,
    ),
    "g08": (
        "-sin(2*pi*a)**3*sin(2*pi*b)/(a**3*(a+b))",
        box("ab", 0, 10),
        ["a**2-b+1 <= 0", "1-a+(b-4)**2 <= 0"],
        -0.095825041418,
    ),
    "g09": (
        "(a-10)**2+5*(b-12)**2+c**4+3*(d-11)**2+10*e**6+7*f**2+g**4-4*f*g-10*f-8*g",
        box("abcdefg", -10, 10),
        [
            "2*a**2+3*b**4+c+4*d**2+5*e <= 127",
            "7*a+3*b+10*c**2+d-e <= 282",
            "23*a+b**2+6*f**2-8*g <= 196",
            "4*a**2+b**2-3*a*b+2*c**2+5*f-11*g <= 0",
        ],
        680.630057374402,
    ),
    "g11 等式": ("a**2+(b-1)**2", box("ab", -1, 1), ["b = a**2"], 0.75),
    "彈簧": (
        "(N+2)*D*d**2",
        {"d": (0.05, 2), "D": (0.25, 1.3), "N": (2, 15)},
        [
            "1-D**3*N/(71785*d**4) <= 0",
            "(4*D**2-d*D)/(12566*(D*d**3-d**4))+1/(5108*d**2)-1 <= 0",
            "1-140.45*d/(D**2*N) <= 0",
            "(D+d)/1.5 <= 1",
        ],
        0.012665232788,
    ),
    # 三個函數中最大的那一個；最佳的位置在轉折上，那裡沒有導數。
    "轉折": (
        "max(x**2+y**4,(2-x)**2+(2-y)**2,2*exp(y-x))",
        box("xy", -5, 5),
        [],
        1.9522244939,
    ),
    "彎曲的轉折": (
        "max(x**2+(y-1)**2+y-1,-x**2-(y-1)**2+y+1)",
        box("xy", -5, 5),
        [],
        0,
    ),
    "尖點": (
        "-20*exp(-0.2*sqrt((x**2+y**2)/2))-exp((cos(2*pi*x)+cos(2*pi*y))/2)+20+exp(1)",
        box("xy", -30, 25),
        [],
        0,
    ),
}


@pytest.mark.parametrize("case", KNOWN)
def test_published_optimum(case):
    goal, ranges, constraints, best = KNOWN[case]
    result = optimize(goal, ranges, constraints=constraints)
    assert float(result.value.values) == pytest.approx(best, rel=1e-9, abs=1e-9)
    assert computed(goal, result) == pytest.approx(best, rel=1e-9, abs=1e-9)
    for variable in result.variables:
        low, high = ranges[variable.name]
        assert low <= variable.values <= high
    for text in constraints:
        left, sign, right = re.split("(<=|>=|=)", text)
        over = computed(left, result) - computed(right, result)
        over = {"<=": over, ">=": -over, "=": abs(over)}[sign]
        # 容許誤差是移動範圍的 1e-12 倍所造成的變化；彈簧的條件對尺寸很敏感。
        assert over <= 1e-9 * max(1, abs(computed(right, result)))
        assert (text.replace(" ", "") in [t.replace(" ", "") for t in result.active]) == (
            abs(over) < 1e-5
        )


def test_many_low_points_are_reported():
    """100 個低點中只有一個最好。"""
    wave = "20+x**2+y**2-10*cos(2*pi*x)-10*cos(2*pi*y)"
    result = optimize(wave, box("xy", -5.12, 4.3))
    assert float(result.value.values) == pytest.approx(0, abs=1e-9)
    (note,) = result.notes
    assert f"只有 {result.agreed} 組" in note and result.agreed < 3 and result.starts == 24


def test_against_other_methods():
    """範圍限制的最小平方和 lsq_linear 比對；含轉折的函數和差分進化比對。"""
    rng = np.random.default_rng(5)
    for _ in range(12):
        n = int(rng.integers(2, 6))
        a, b = rng.normal(size=(n + 2, n)).round(3), rng.normal(size=n + 2).round(3)
        names = [f"x{i}" for i in range(n)]
        goal = "+".join(
            "(" + "+".join(f"({v})*{m}" for v, m in zip(row, names, strict=True)) + f"-({c}))**2"
            for row, c in zip(a, b, strict=True)
        )
        result = optimize(goal, box(names, -0.3, 0.4))
        other = lsq_linear(a, b, (-0.3, 0.4), tol=1e-14)
        assert float(result.value.values) == pytest.approx(2 * other.cost, rel=1e-9)
        assert [v.values for v in result.variables] == pytest.approx(other.x, abs=1e-6)

    goal = "max(abs(x-1)+y**2,(x+1)**2+(y-2)**2,x+3*y)"
    other = differential_evolution(
        lambda p: max(
            abs(p[0] - 1) + p[1] ** 2, (p[0] + 1) ** 2 + (p[1] - 2) ** 2, p[0] + 3 * p[1]
        ),
        [(-5, 5), (-5, 5)],
        tol=1e-12,
        rng=1,
        polish=False,
        maxiter=3000,
    )
    result = optimize(goal, box("xy", -5, 5))
    assert float(result.value.values) == pytest.approx(other.fun, rel=1e-9)


@pytest.mark.parametrize("kind", ["max", "abs"])
@pytest.mark.parametrize("seed", range(3))
def test_many_kinks_at_the_same_place(kind, seed):
    """最佳的位置同時在許多轉折上；改寫成線性規劃後有精確的解，不可以誤判為沒有收斂。"""
    rng = np.random.default_rng(seed)
    m, q = 4, 8
    a, c = rng.normal(size=(q, m)).round(1), rng.normal(size=q).round(1)
    parts = [
        "+".join(f"({v})*x{j}" for j, v in enumerate(row)) + f"-({k})"
        for row, k in zip(a.tolist(), c.tolist(), strict=True)
    ]
    if kind == "max":
        goal = f"max({','.join(parts)})"
        cost, table, limit = [0] * m + [1], np.c_[a, -np.ones(q)], c
    else:
        goal = "+".join(f"abs({part})" for part in parts)
        cost = [0] * m + [1] * q
        table, limit = np.block([[a, -np.eye(q)], [-a, -np.eye(q)]]), np.r_[c, -c]
    ends = [(-2, 2)] * m + [(None, None)] * (len(cost) - m)
    best = linprog(cost, table, limit, bounds=ends).fun
    result = optimize(goal, {f"x{j}": (-2, 2) for j in range(m)})
    assert float(result.value.values) == pytest.approx(best, abs=1e-9)
    # 轉折改放在限制條件中，答案相同。
    ranges = {f"x{j}": (-2, 2) for j in range(m)} | {"u": (-40, 40)}
    result = optimize("u", ranges, constraints=[f"{goal} <= u"])
    assert float(result.value.values) == pytest.approx(best, abs=1e-9)


# --- 解析解與單位 ---


def test_cylinder_with_units():
    result = optimize(
        "2 * pi * r**2 + 2 * pi * r * h",
        {"r": Range(1, 50, "cm"), "h": Range(10, 500, "mm")},
        constraints=["pi * r**2 * h = V"],
        parameters={"V": Q(1, "L")},
        unit="cm**2",
    )
    radius = (1000 / (2 * math.pi)) ** (1 / 3)
    assert result["r"].unit == "cm" and result["h"].unit == "mm"
    assert result["r"].values == pytest.approx(radius, rel=1e-6)
    assert result["h"].values == pytest.approx(20 * radius, rel=1e-6)
    assert result.value.unit == "cm**2"
    assert result.value.values == pytest.approx(6 * math.pi * radius**2, rel=1e-10)
    assert result.active == ("pi * r**2 * h = V",) and result.notes == ()


def test_maximum_power_over_a_wide_range():
    """負載等於內阻時功率最大；範圍跨越六個數量級，以對數取樣。"""
    result = optimize(
        "(U / (Rs + R))**2 * R",
        {"R": Range(1, 1e6, "ohm")},
        parameters={"U": Q(5, "V"), "Rs": Q(50, "ohm")},
        maximize=True,
        unit="mW",
    )
    assert result["R"].values == pytest.approx(50, rel=1e-6)
    assert result.value.values == pytest.approx(125, rel=1e-10)
    assert result.notes == () and result.agreed == result.starts


def test_result_does_not_depend_on_the_units():
    def solved(low, high, unit, force):
        return optimize(
            "F * L**3 / (3 * E * b * h**3 / 12)",
            {"b": Range(low, high, unit), "h": Range(low, high, unit)},
            constraints=["b * h <= A"],
            parameters={"F": force, "L": Q(0.5, "m"), "E": Q(70, "GPa"), "A": Q(4, "cm**2")},
        )

    one, other = solved(5, 40, "mm", Q(100, "N")), solved(0.005, 0.04, "m", Q(0.1, "kN"))
    assert one["h"].values == 40 and other["h"].values == 0.04  # 剛好是界限，沒有捨入誤差
    assert one["b"].values == pytest.approx(10, rel=1e-9)
    assert other["b"].to("mm").values == pytest.approx(one["b"].values, rel=1e-9)
    assert one.value.unit is None
    assert one.value.values == pytest.approx(other.value.values, rel=1e-9)
    assert one.notes == ("「h」停在範圍的界限；放寬範圍可能得到更好的結果",)


def test_absolute_temperature_is_converted_to_kelvin():
    absolute = Temperature.ABSOLUTE
    result = optimize(
        "(T - T0)**2",
        {"T": Range(0, 100, "degC", absolute)},
        parameters={"T0": Variable("T0", 300.0, "K", temperature=absolute)},
    )
    assert result["T"].values == pytest.approx(26.85, abs=1e-6)
    assert result["T"].temperature is absolute


@pytest.mark.parametrize(
    ("goal", "constraint", "unit", "wrong"),
    [
        ("a + F", "a <= b", None, ["a + F"]),
        ("a * F", "a <= b", "J", []),
        ("a * F", "a <= b", "W", ["a * F"]),
        ("a * F", "a <= F", None, ["a <= F"]),
        ("a * F", "a <= 0.002 + 0 * b", None, ["a <= 0.002 + 0 * b"]),
        ("a * F", "a - b <= 0", None, []),
        ("a * F * b", "sin(a) >= -1", None, ["sin(a) >= -1"]),
    ],
)
def test_units_of_the_expressions(goal, constraint, unit, wrong):
    result = optimize(
        goal,
        {"a": Range(1, 3, "mm"), "F": Range(1, 2, "N")},
        constraints=[constraint],
        parameters={"b": Q(5, "mm")} if "b" in goal + constraint else None,
        unit=unit,
    )
    notes = [note for note in result.notes if "單位" in note]
    assert len(notes) == bool(wrong)
    assert all(f"「{text}」" in notes[0] for text in wrong)


def test_missing_units_are_reported():
    result = optimize("x * k", {"x": Range(1, 2, "m")}, parameters={"k": 3})
    assert any("「k」沒有指定單位" in note for note in result.notes)
    assert not any("單位" in note for note in optimize("x", {"x": (1, 2)}).notes)
    named = optimize("x", {"x": (1, 2)}, unit="m")
    assert any("「x」沒有指定單位" in note for note in named.notes)


def test_limits_keep_the_numbers_the_user_wrote():
    for low, high in ((15.7, 31.4), (0.3, 77.7)):
        for maximize in (False, True):
            result = optimize("x", {"x": Range(low, high, "mm")}, maximize=maximize)
            assert result["x"].values == (high if maximize else low)


# --- 說明與拒絕 ---


def test_more_than_one_answer():
    result = optimize(
        "abs(1 / (2 * pi * R * C) - f)",
        {"R": Range(1, 1000, "kohm"), "C": Range(1, 1000, "nF")},
        parameters={"f": Q(100, "Hz")},
    )
    (note,) = result.notes
    r, c = (float(n) for n in re.findall(r"= ([\d.e+-]+) (?:kohm|nF)", note))
    assert "不只一組" in note
    assert 1 / (2 * math.pi * r * c * 1e-6) == pytest.approx(100, rel=1e-3)
    assert abs(math.log(r / result["R"].values)) > 0.05
    assert "不只一組" not in "".join(optimize("(x-0.3)**4", {"x": (0, 1)}).notes)


def test_edges_where_the_slope_is_infinite():
    result = optimize("sqrt(x) + y**2", {"x": (0, 1), "y": (-1, 1)})
    assert result["x"].values == 0
    # 低點附近是 y 的平方，因此 y 的誤差約是目標誤差的平方根。
    assert result.value.values == pytest.approx(0, abs=1e-10)
    assert result["y"].values == pytest.approx(0, abs=1e-5)


def test_infinite_slope_does_not_hide_a_broken_constraint():
    result = optimize("x", {"x": (0, 1)}, constraints=["sqrt(x) >= 0.5"])
    assert result["x"].values == pytest.approx(0.25, rel=1e-9)
    points = optimization._Problem(
        optimization.Expression("x"),
        (optimization._Constraint.parse("sqrt(x) >= 0.5"),),
        ("x",),
        np.array([0.0]),
        np.array([1.0]),
        {},
        1.0,
        np.ones(1),
    ).points(np.array([[0.0], [0.5]]))
    assert points.met.tolist() == [False, True]


def test_flat_parts():
    """常數的目標，以及在一部分範圍內沒有斜率的條件。"""
    assert "不只一組" in optimize("0*x + 3", {"x": (0, 1)}).notes[0]
    result = optimize("x", {"x": (0, 1)}, constraints=["max(x, 0.5) >= 0.7", "2 <= 3"])
    assert result["x"].values == pytest.approx(0.7, rel=1e-9)
    assert result.active == ("max(x, 0.5) >= 0.7",)


def test_large_constant_does_not_look_like_a_jump():
    result = optimize("(x-0.3)**2 + 1e12", {"x": (0, 1)})
    assert result["x"].values == pytest.approx(0.3, abs=0.02)


def test_rounding_at_the_edge_becomes_the_edge():
    problem = optimization._Problem(
        optimization.Expression("-R"),
        (),
        ("R",),
        np.array([0.3]),
        np.array([77.7]),
        {},
        1.0,
        np.ones(0),
    )
    near = problem.point(np.array([1 - 1e-13]))
    assert optimization._snapped(problem, near).at == 1
    far = problem.point(np.array([1 - 1e-5]))
    assert optimization._snapped(problem, far).at == far.at
    assert problem.raw(np.array([[1.0], [0.0]])).tolist() == [[77.7], [0.3]]


@pytest.mark.parametrize("goal", ["x", "-abs(x-0.4)", "(x-0.41)**2"])
def test_a_point_that_can_be_improved_is_not_accepted(goal):
    """不採用求解器自己回報的狀態：求解器停在不是最佳的位置時，必須發現。"""
    problem = optimization._Problem(
        optimization.Expression(goal),
        (),
        ("x",),
        np.array([0.0]),
        np.array([1.0]),
        {},
        1.0,
        np.ones(0),
    )
    one = problem.point(np.array([0.4]))
    better = optimization._better(problem, one, optimization._variation(problem, one, 1e-2))
    assert better.goal < one.goal


def test_improvement_along_a_curved_equality_is_found():
    """沿著圓周移動時須修正回圓上，否則每一點都不符合條件，看似沒有更好的位置。"""
    problem = optimization._Problem(
        optimization.Expression("x"),
        (optimization._Constraint.parse("x**2 + y**2 = 1"),),
        ("x", "y"),
        np.array([-2.0, -2.0]),
        np.array([2.0, 2.0]),
        {},
        1.0,
        np.ones(1),
    )
    for angle, is_best in ((0.3, False), (math.pi, True)):
        one = problem.point((np.array([math.cos(angle), math.sin(angle)]) + 2) / 4)
        assert one.met
        better = optimization._better(problem, one, optimization._variation(problem, one, 1e-2))
        assert better.met and (better is one) == is_best
        assert is_best or better.goal < one.goal


def test_wide_ranges_are_sampled_logarithmically():
    problem = optimization._Problem(
        optimization.Expression("R + x"),
        (),
        ("R", "x"),
        np.array([1.0, 0.0]),
        np.array([1e6, 1e6]),
        {},
        1.0,
        np.ones(0),
    )
    assert problem.raw(np.array([[0.5, 0.5]]))[0] == pytest.approx([1e3, 5e5])


def test_constraint_that_is_flat_almost_everywhere():
    """只有約 0.1% 的範圍符合條件，其他地方幾乎沒有斜率可以依循。"""
    result = optimize(
        "x + y",
        box("xy", 0, 1),
        constraints=["exp(-((x-0.52)**2+(y-0.61)**2)/0.002) >= 0.9"],
    )
    radius = math.sqrt(-0.002 * math.log(0.9))
    assert result.value.values == pytest.approx(1.13 - radius * math.sqrt(2), rel=1e-9)


def test_nearest_point_is_searched_when_the_solver_gives_up():
    problem = optimization._Problem(
        optimization.Expression("x + y"),
        (optimization._Constraint.parse("exp(-((x-0.52)**2+(y-0.61)**2)/0.002) >= 0.9"),),
        ("x", "y"),
        np.zeros(2),
        np.ones(2),
        {},
        1.0,
        np.ones(1),
    )
    starts = [np.array([x, y]) for x in (0.4, 0.5, 0.6) for y in (0.5, 0.6, 0.7)]
    alone = sum(optimization._descended(problem, start).met for start in starts)
    assert sum(optimization._improved(problem, start).met for start in starts) > alone


def test_starts_are_spread_out(monkeypatch):
    seen = []
    improved = optimization._improved
    monkeypatch.setattr(
        optimization, "_improved", lambda p, start: (seen.append(start), improved(p, start))[1]
    )
    optimize("(x-0.5)**2 + (y-0.5)**2", box("xy", 0, 1))
    gaps = [np.abs(a - b).max() for i, a in enumerate(seen) for b in seen[:i]]
    assert len(seen) == 24 and min(gaps) > 0.01


def test_a_narrow_feasible_interval_is_found():
    """只有第 31 個波峰附近符合條件；最小的 x 是該處的邊緣。"""
    result = optimize("x", {"x": (0, 1)}, constraints=["cos(200*x) + x >= 1.96"])
    edge = brentq(lambda x: math.cos(200 * x) + x - 1.96, 0.97, 31 * math.pi / 100)
    assert result["x"].values == pytest.approx(edge, rel=1e-9)


def test_infinite_or_jumping_goals_do_not_converge():
    for goal in ("1/x", "-1/x**2", "log(abs(x))"):
        assert "沒有收斂，停在 x =" in refused(goal, {"x": (-1, 1.1)})
    assert "沒有收斂" in refused("x + abs(x-0.3)/(x-0.3) * -2", {"x": (0, 1)})


def test_parts_that_cannot_be_computed_are_avoided():
    result = optimize("(sqrt(x) - 0.1)**2 + log(y)**2", {"x": (-5, 5), "y": (-3, 7)})
    assert result["x"].values == pytest.approx(0.01, rel=1e-5)
    assert result["y"].values == pytest.approx(1, rel=1e-5)
    assert "都不能計算" in refused("sqrt(x)", {"x": (-2, -1)})


def test_contradicting_constraints_say_which_one_is_broken():
    reason = refused("x + y", box("xy", 0, 1), constraints=["x + y >= 3", "x <= 2"])
    assert "x = 1、y = 1" in reason and reason.endswith("仍違反「x + y >= 3」")
    # 違反的程度有許多低點，須列出其中最接近的一個。
    reason = refused("x", {"x": (0, 1)}, constraints=["cos(6*pi*x) + x >= 3"])
    assert "x = 1（" in reason


def test_a_tiny_feasible_region_is_found():
    """面積只有範圍的一千萬分之一，取樣不會碰到。"""
    result = optimize("x", box("xy", -10, 10), constraints=["(x-3)**2+(y-2)**2 <= 1e-5"])
    assert result["x"].values == pytest.approx(3 - math.sqrt(1e-5), rel=1e-9)


def test_constraint_signs_and_names():
    ranges = {"寬": (0, 9), "高": (0, 9)}
    for text, best in (("寬+高 ≤ 3", 3), ("3 >= 寬+高", 3), ("寬+高 == 3", 3), ("寬＋高＝3", 3)):
        result = optimize("寬 + 高 - 寬**2/100", ranges, constraints=[text], maximize=True)
        assert result.value.values == pytest.approx(best, rel=1e-10)
        assert result["寬"].values == pytest.approx(0, abs=1e-6)
        assert len(result.active) == 1
    for sign in ("=", "=="):  # 沒有條件時，最好的是 1 與 0，因此等式不能當成不等式
        for total in (3, 0.5):
            result = optimize("(寬-1)**2+高**2", ranges, constraints=[f"寬+高 {sign} {total}"])
            assert result["寬"].values + result["高"].values == pytest.approx(total, rel=1e-10)


def test_same_input_gives_the_same_result():
    goal, ranges, constraints, _ = KNOWN["HS71"]
    one, other = (optimize(goal, ranges, constraints=constraints) for _ in range(2))
    assert [v.values for v in one.variables] == [v.values for v in other.variables]


@pytest.mark.parametrize(
    ("goal", "ranges", "options", "message"),
    [
        ("x", {}, {}, "沒有要調整的參數"),
        ("x+y", {"x": (0, 1)}, {}, "「y」沒有定義"),
        ("x", {"x": (0, 1), "y": (0, 1)}, {}, "沒有用到「y」"),
        ("x", {"x": (0, 1)}, {"parameters": {"k": 1}}, "沒有用到「k」"),
        ("x", {"x": (0, 1)}, {"parameters": {"x": 1}}, "名稱「x」重複"),
        ("x", {"x": (0, 1), "ｘ": (0, 1)}, {}, "重複"),
        ("k", {"x": (0, 1)}, {"parameters": {"k": 1}, "constraints": ["x<=1"]}, "沒有用到任何"),
        ("x", {"sin": (0, 1)}, {}, "函數或常數"),
        ("x <= 1", {"x": (0, 1)}, {}, "含有比較符號"),
        (3, {"x": (0, 1)}, {}, "不是算式"),
        *(
            ("x", {"x": (0, 1)}, {"constraints": [bad]}, "寫法不正確")
            for bad in ("x < 1", "x > 0", "0 <= x <= 1", "x", "", 3)
        ),
        *(
            ("x", {"x": bad}, {}, "範圍")
            for bad in (3, (1,), [0, 1], (1, 1), (2, 1), (-1e308, 1e308))
        ),
        *(("x", {"x": bad}, {}, "無限大") for bad in ((0, math.inf), (math.nan, 1))),
        ("x", {"x": (True, 2)}, {}, "不是一個實數"),
        ("x*k", {"x": (0, 1)}, {"parameters": {"k": Variable("k", [1.0], time=[0])}}, "時間序列"),
        (
            "+".join(f"x{i}" for i in range(21)),
            {f"x{i}": (0, 1) for i in range(21)},
            {},
            "超過上限",
        ),
    ],
)
def test_refused_input(goal, ranges, options, message):
    assert message in refused(goal, ranges, **options)


def test_other_refusals(monkeypatch):
    with pytest.raises((WorkspaceError, UnitError), match="溫度"):
        optimize("x", {"x": Range(0, 1, "degC")})
    monkeypatch.setattr(optimization, "_solved", None)  # 單位錯誤時，不可以先計算
    with pytest.raises(UnitError):
        optimize("x", {"x": (0, 1)}, unit="沒有這個單位")
    monkeypatch.undo()
    with pytest.raises(OptimizationError, match="沒有參數「y」"):
        optimize("x", {"x": (0, 1)})["y"]


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 最佳化\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
