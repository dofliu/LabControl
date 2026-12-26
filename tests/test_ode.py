"""常微分方程式：和解析解、守恆量及公開的參考值比對，並確認實際誤差符合要求。"""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from labcontrol.analysis import ode
from labcontrol.analysis.ode import OdeError, solve_ode
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.core.units import Quantity as Q
from labcontrol.core.units import Temperature, UnitError, rescaled


def worst(variable, exact):
    """實際的最大誤差，相對於最大絕對值。"""
    return float(np.abs(variable.values - exact).max() / np.abs(exact).max())


def refused(*args, **options):
    with pytest.raises(OdeError) as caught:
        solve_ode(*args, **options)
    assert caught.value.fix
    return caught.value.reason


# --- 準確度 ---

W, Z = 3.0, 0.1
WD = W * math.sqrt(1 - Z * Z)


def damped(t):
    e = np.exp(-Z * W * t)
    x = e * (np.cos(WD * t) + Z * W / WD * np.sin(WD * t))
    return x, -e * W * W / WD * np.sin(WD * t)


def stiff(t):
    a = 1e5
    return ((a * a * np.cos(t) + a * np.sin(t) - a * a * np.exp(-a * t)) / (a * a + 1),)


KNOWN = {
    "衰減": ({"x": "-x"}, {"x": 1}, 10, lambda t: (np.exp(-t),)),
    "振盪一百圈": (
        {"x": "v", "v": "-x"},
        {"x": 1, "v": 0},
        200 * math.pi,
        lambda t: (np.cos(t), -np.sin(t)),
    ),
    "阻尼振盪": ({"x": "v", "v": "-9*x-0.6*v"}, {"x": 1, "v": 0}, 20, damped),
    "僵硬": ({"x": "-1e5*(x-cos(t))"}, {"x": 0}, 10, stiff),
    "邏輯成長": ({"x": "x*(1-x)"}, {"x": 0.01}, 15, lambda t: (1 / (1 + 99 * np.exp(-t)),)),
    "隨時間變化": ({"x": "2*t*x"}, {"x": 1}, 3, lambda t: (np.exp(t * t),)),
    "極小且極快": (
        {"x": "v", "v": "-1e12*x"},
        {"x": 1e-9, "v": 0},
        1e-4,
        lambda t: (1e-9 * np.cos(1e6 * t), -1e-3 * np.sin(1e6 * t)),
    ),
    "由靜止落下": (
        {"x": "v", "v": "9.81"},
        {"x": 0, "v": 0},
        10,
        lambda t: (4.905 * t * t, 9.81 * t),
    ),
    # 事件之前一直是 0，步長會愈來愈大，不可以跳過。
    "短暫的脈衝": (
        {"x": "exp(-((t-50)/0.5)**2)"},
        {"x": 0},
        100,
        lambda t: (np.array([math.sqrt(math.pi) / 4 * (1 + math.erf(2 * a - 100)) for a in t]),),
    ),
}


@pytest.mark.parametrize("accuracy", [1e-2, 1e-4, 1e-6, 1e-9])
@pytest.mark.parametrize("case", KNOWN)
def test_actual_error_is_within_the_requested_accuracy(case, accuracy):
    equations, start, end, exact = KNOWN[case]
    result = solve_ode(equations, start, end, accuracy=accuracy)
    assert result.notes == ()
    for variable, values in zip(result.variables, exact(result.variables[0].time), strict=True):
        assert worst(variable, values) <= accuracy
        size = np.abs(values).max()
        assert result.errors[variable.name] <= accuracy * size * 1.01
        # 估計的誤差不可以比實際的小；兩者都接近捨入誤差時不比較。
        actual = np.abs(variable.values - values).max()
        assert actual <= result.errors[variable.name] * 1.5 + 1e-11 * size


def test_robertson_matches_the_published_reference():
    """化學反應的僵硬問題；參考值來自 LSODE 說明文件中的例題（Hindmarsh）。"""
    result = solve_ode(
        {"a": "-0.04*a+1e4*b*c", "b": "0.04*a-1e4*b*c-3e7*b**2", "c": "3e7*b**2"},
        {"a": 1, "b": 0, "c": 0},
        40,
        accuracy=1e-8,
    )
    final = [v.values[-1] for v in result.variables]
    assert final == pytest.approx([7.158270688e-01, 9.185534765e-06, 2.841637458e-01], rel=2e-8)
    assert sum(v.values for v in result.variables) == pytest.approx(1, abs=1e-12)


def test_stiff_equations_do_not_need_many_steps(monkeypatch):
    """只用 DOP853 時，穩定性限制的步數約是 1e5 × 40 / 6，超過上限。"""
    monkeypatch.setattr(ode, "MAX_STEPS", 5000)
    assert solve_ode({"x": "-1e5*(x-cos(t))"}, {"x": 0}, 40).notes == ()
    monkeypatch.setattr(ode, "_STIFF", math.inf)
    assert "只到" in refused({"x": "-1e5*(x-cos(t))"}, {"x": 0}, 40)


def test_stiffness_comes_from_the_fastest_variable(monkeypatch):
    monkeypatch.setattr(ode, "MAX_STEPS", 5000)
    result = solve_ode({"y": "-0.1*y", "x": "-1e5*(x-y)"}, {"y": 1, "x": 0}, 40)
    y = np.exp(-0.1 * result["y"].time)
    assert worst(result["y"], y) < 1e-6
    exact = 1e5 / (1e5 - 0.1) * (y - np.exp(-1e5 * result["y"].time))
    assert worst(result["x"], exact) < 1e-6


def test_pendulum_period_and_energy():
    """大角度單擺的週期是完全橢圓積分，另以數值積分計算。"""
    angle = math.radians(120)
    k = math.sin(angle / 2)
    quarter = quad(lambda u: 1 / math.sqrt(1 - (k * math.sin(u)) ** 2), 0, math.pi / 2)[0]
    period = 4 * math.sqrt(0.5 / 9.81) * quarter
    result = solve_ode(
        {"θ": "ω", "ω": "-g / L * sin(θ)"},
        {"θ": Q(120, "deg"), "ω": Q(0, "rpm")},
        10 * period,
        parameters={"g": Q(9.81, "m/s**2"), "L": Q(50, "cm")},
        accuracy=1e-8,
    )
    assert result.notes == ()
    assert result["θ"].values[-1] == pytest.approx(120, rel=1e-6)
    θ, ω = result["θ"].to("rad").values, result["ω"].to("rad/s").values
    energy = 0.5 * 0.25 * ω**2 - 9.81 * 0.5 * np.cos(θ)
    assert energy == pytest.approx(energy[0], abs=1e-6)


def test_nonlinear_tank_matches_scipy_and_random_linear_systems():
    result = solve_ode(
        {"h1": "(q-c*sqrt(h1))/A", "h2": "(c*sqrt(h1)-c*sqrt(h2))/A"},
        {"h1": 0.1, "h2": 0.4},
        300,
        parameters={"q": 2e-4, "c": 4e-4, "A": 0.01},
        step=1.5,
    )
    time = result["h1"].time

    def rate(t, h):
        first, second = 4e-4 * np.sqrt(h)
        return [(2e-4 - first) / 0.01, (first - second) / 0.01]

    other = solve_ivp(rate, (0, 300), [0.1, 0.4], "LSODA", time, rtol=1e-11, atol=1e-13)
    for variable, values in zip(result.variables, other.y, strict=True):
        assert worst(variable, values) < 1e-6

    rng = np.random.default_rng(7)
    for _ in range(10):
        a = rng.normal(size=(3, 3)) - 1.5 * np.eye(3)
        begin = rng.normal(size=3)
        names = "abc"
        equations = {
            n: "+".join(f"({v!r})*{m}" for v, m in zip(row.tolist(), names, strict=True))
            for n, row in zip(names, a, strict=True)
        }
        result = solve_ode(equations, dict(zip(names, begin.tolist(), strict=True)), 5, step=0.5)
        values, vectors = np.linalg.eig(a)
        parts = np.linalg.solve(vectors, begin.astype(complex))
        exact = (vectors @ (parts[:, None] * np.exp(np.outer(values, np.arange(11) * 0.5)))).real
        for variable, one in zip(result.variables, exact, strict=True):
            assert worst(variable, one) < 1e-6


@pytest.mark.parametrize("damping", ["", " - 0.5 * v"])
@pytest.mark.parametrize("k", [1.7, 1.9, 2.9, 3.3])
def test_equilibrium_stays_still(k, damping, monkeypatch):
    """重力與彈力抵銷後只剩捨入誤差，不可以追逐它而停不下來。"""
    monkeypatch.setattr(ode, "MAX_STEPS", 2000)
    m, g = 0.1, 9.81
    x = m * g / k
    assert g - k / m * x != 0  # 確認這組數值有捨入誤差
    result = solve_ode(
        {"x": "v", "v": "g - k / m * x" + damping},
        {"x": x, "v": 0},
        100,
        parameters={"m": m, "k": k, "g": g},
    )
    assert result.notes == ("「v」和算式中互相抵銷的各項相比極小，大多是捨入誤差，視為接近 0",)
    assert result["x"].values == pytest.approx(x, rel=1e-10)
    assert np.abs(result["v"].values).max() < 1e-10


@pytest.mark.parametrize("size", [1e-5, 1e-7])
def test_small_motion_around_an_equilibrium_is_not_ignored(size):
    result = solve_ode({"x": "v", "v": "9.81-17*x"}, {"x": 9.81 / 17 + size, "v": 0}, 20)
    assert result.notes == ()
    w = math.sqrt(17)
    v = result["v"]
    assert worst(v, -size * w * np.sin(w * v.time)) < 1e-6 + 1e-13 / size


def test_variables_that_stay_zero():
    still = solve_ode({"x": "v", "v": "-x", "c": "0"}, {"x": 0, "v": 0, "c": 3}, 5)
    assert not still["x"].values.any() and (still["c"].values == 3).all()
    assert still.errors == {"x": 0, "v": 0, "c": 0}


def test_chaotic_result_says_when_it_stops_being_reliable():
    equations = {"x": "10*(y-x)", "y": "x*(28-z)-y", "z": "x*y-8/3*z"}
    start = {"x": 1, "y": 1, "z": 1}
    assert solve_ode(equations, start, 10).notes == ()
    result = solve_ode(equations, start, 50)
    (note,) = result.notes
    assert "快速放大" in note
    when = float(note.split()[1])
    assert 15 < when < 40
    assert result.errors["x"] > 1

    def rate(t, s):
        return [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]

    time = result["x"].time
    other = solve_ivp(rate, (0, 50), [1, 1, 1], "DOP853", time, rtol=1e-13, atol=1e-13).y[0]
    apart = np.abs(result["x"].values - other)
    assert apart[time < when].max() < 1e-4
    assert apart.max() > 1


def test_only_the_tightest_run_succeeding_is_still_compared(monkeypatch):
    """不可以拿同一次計算和自己比較，得到誤差是 0 的結論。"""
    original, used = ode._run, []

    def run(problem, first, times, tolerance, *more):
        used.append(tolerance)
        if tolerance > 5e-13:
            raise ode._Stopped(OdeError("失敗", fix="無"), final=False)
        return original(problem, first, times, tolerance, *more)

    monkeypatch.setattr(ode, "_run", run)
    result = solve_ode({"x": "v", "v": "-x"}, {"x": 1, "v": 0}, 50)
    assert used[-2:] == [1e-13, 5e-13]
    assert result.notes == () and 0 < result.errors["x"] < 1e-9


def test_accuracy_near_the_limit_of_rounding_is_reported():
    result = solve_ode({"x": "-1e5*(x-cos(t))"}, {"x": 0}, 1, accuracy=1e-10, step=0.01)
    if result.notes:  # 是否剛好達到，和 SciPy 的版本有關
        assert "已接近計算的極限" in result.notes[0]
    assert worst(result["x"], stiff(result["x"].time)[0]) < 1e-9


# --- 不能計算到結束時刻 ---


def test_solution_that_becomes_infinite_is_refused():
    reason = refused({"x": "x**2"}, {"x": 2}, 1)
    assert "只能計算到約 0.5 秒" in reason and "變化愈來愈快" in reason
    reason = refused({"x": "exp(x)", "y": "0"}, {"x": 0, "y": 0}, 2)
    assert "只能計算到約 1 秒" in reason and "變化愈來愈快" in reason
    assert solve_ode({"x": "x**2"}, {"x": 2}, 0.499)["x"].values[-1] == pytest.approx(
        1000, rel=1e-5
    )
    assert "只能計算到約 7" in refused({"x": "x"}, {"x": 1}, 1000)  # e 的 709 次方是上限


def test_leaving_the_domain_names_the_expression():
    equations = {"h": "-0.1*sqrt(h)", "y": "1"}
    reason = refused(equations, {"h": 1, "y": 0}, 60)
    assert "約 20 秒" in reason and "算式「-0.1*sqrt(h)」超出定義域" in reason
    drained = solve_ode({"h": "-0.1*sqrt(max(h,0))"}, {"h": 1}, 60)["h"]
    assert worst(drained, np.maximum(1 - 0.05 * drained.time, 0) ** 2) < 1e-6


def test_endless_switching_stops_at_the_step_limit(monkeypatch):
    monkeypatch.setattr(ode, "MAX_STEPS", 2000)
    original, runs = ode._run, []
    monkeypatch.setattr(ode, "_run", lambda *args: runs.append(1) or original(*args))
    reason = refused({"v": "-v/abs(v)+0.5*sin(t)"}, {"v": 1}, 20)
    assert "計算了 2,000 步，只到" in reason
    assert len(runs) == 1  # 提高準確度只會更慢，不必再試


# --- 時刻 ---


def test_output_times():
    def times(time, **options):
        return solve_ode({"x": "1"}, {"x": 0}, time, **options)["x"].time

    assert (times(2) == np.linspace(0, 2, 1001)).all()
    assert times((1, 2), step=0.25).tolist() == [1, 1.25, 1.5, 1.75, 2]
    assert times((1, 2), step=0.3) == pytest.approx([1, 1.3, 1.6, 1.9])
    assert len(times(0.3, step=0.1)) == 4
    measured = Variable("量測", [1.0, 2, 3], time=[-1, 0.5, 7])
    result = solve_ode({"x": "2*t"}, {"x": 1}, measured)["x"]
    assert result.time.tolist() == [-1, 0.5, 7]
    assert result.values == pytest.approx([1, 0.25, 49])


def test_values_do_not_depend_on_the_interval():
    coarse, fine = (
        solve_ode({"x": "v", "v": "-x"}, {"x": 1, "v": 0}, 10, step=step)["x"].values
        for step in (5, 0.01)
    )
    assert coarse == pytest.approx(fine[::500], abs=2e-6)


# --- 單位 ---


def test_mixed_units_are_converted():
    result = solve_ode(
        {"u": "(E - u) / (R * C)"},
        {"u": Q(0, "mV")},
        5e-3,
        parameters={"E": Q(5, "V"), "R": Q(10, "kohm"), "C": Q(100, "nF")},
    )
    assert result.notes == ()
    u = result["u"]
    assert u.unit == "mV"
    assert worst(u, 5000 * (1 - np.exp(-u.time / 1e-3))) < 1e-6
    volts = solve_ode({"u": "1000*(5-u)"}, {"u": 0}, 5e-3)
    assert result.errors["u"] == pytest.approx(1000 * volts.errors["u"], rel=1e-3)
    assert Workspace(result.variables)["u"] is u


def test_absolute_temperature():
    """牛頓冷卻：以 °C 輸入，室溫以 K 輸入。"""
    hot = Variable("T", 90.1, "degC", temperature=Temperature.ABSOLUTE)
    room = Variable("室溫", 293.15, "K", temperature=Temperature.ABSOLUTE)
    result = solve_ode(
        {"T": "-r * (T - Tr)"}, {"T": hot}, 3600, parameters={"r": Q(0.05, "1/min"), "Tr": room}
    )
    cooled = result["T"]
    assert result.notes == ()
    assert (cooled.unit, cooled.temperature) == ("degC", Temperature.ABSOLUTE)
    assert cooled.values[0] == 90.1  # 換算成 K 再換回來不完全相同，須使用原本的值
    assert cooled.values == pytest.approx(20 + 70.1 * np.exp(-0.05 * cooled.time / 60), abs=4e-4)
    assert result.errors["T"] <= 363.15e-6 * 1.01


def test_inconsistent_units_are_noted():
    spring = {"x": Q(1, "mm"), "v": Q(0, "m/s")}
    values = {"k": Q(200, "N/m"), "m": Q(500, "g")}

    def notes(equation, start=spring, **more):
        return solve_ode({"x": "v", "v": equation}, start, 1, parameters={**values, **more}).notes

    assert notes("-k / m * x") == ()
    assert notes("-k / m * x + a * sin(w * t)", a=Q(1, "m/s**2"), w=Q(2, "rad/s")) == ()
    (note,) = notes("-k * x + 0 * m")
    assert note.startswith("「v」的方程式兩邊單位不一致")
    (note,) = notes("-k / m * x + t")
    assert "「v」" in note
    # 平衡點上各項互相抵銷，仍要能檢查。
    still = {"x": Q(9.81 * 0.5 / 200, "m"), "v": Q(0, "m/s")}
    assert notes("g - k / m * x", still, g=Q(9.81, "m/s**2")) == ()
    (note,) = notes("g - k / m * x + v", still, g=Q(9.81, "m/s**2"))
    assert "「v」" in note
    (note,) = notes("-k / m * x", {"x": 1e-3, "v": Q(0, "m/s")})
    assert "「x」沒有指定單位" in note


def test_rescaled_units():
    n, kg, m, s, one = rescaled(["N", "kg", "m", "s", "rad"])
    assert n == pytest.approx(kg * m / s**2)
    assert one == 1 and len({kg, m, s, 1.0}) == 4


# --- 不合規定的輸入 ---


@pytest.mark.parametrize(
    ("equations", "start", "time", "options", "message"),
    [
        ({}, {}, 1, {}, "沒有方程式"),
        ({"x": "y"}, {"x": 1}, 1, {}, "「y」沒有定義"),
        ({"x": "1"}, {}, 1, {}, "「x」沒有初始值"),
        ({"x": "1"}, {"x": 1, "y": 2}, 1, {}, "「y」有初始值但沒有方程式"),
        ({"x": "1"}, {"x": 1}, 1, {"parameters": {"k": 1}}, "沒有用到參數「k」"),
        ({"x": "x"}, {"x": 1}, 1, {"parameters": {"x": 1}}, "名稱「x」重複"),
        ({"x": "1", "ｘ": "2"}, {"x": 1}, 1, {}, "重複"),
        ({"t": "1"}, {"t": 1}, 1, {}, "「t」代表時間"),
        ({"sin": "1"}, {"sin": 1}, 1, {}, "函數或常數"),
        ({"x": "1/x"}, {"x": 0}, 1, {}, "開始時不能計算「x」的算式「1/x」"),
        ({"x": "1"}, {"x": math.nan}, 1, {}, "NaN 或無限大"),
        ({"x": "1"}, {"x": [1, 2]}, 1, {}, "不是一個實數"),
        ({"x": "1"}, {"x": True}, 1, {}, "不是一個實數"),
        ({"x": "1"}, {"x": 1j}, 1, {}, "不是一個實數"),
        ({"x": "u"}, {"x": 0}, 1, {"parameters": {"u": Variable("u", [1], time=[0])}}, "時間序列"),
        *(({"x": "1"}, {"x": 0}, bad, {}, "時段") for bad in (0, -1, math.inf, (1, 1), "1", True)),
        ({"x": "1"}, {"x": 0}, (1, 2, 3), {}, "時段"),
        ({"x": "1"}, {"x": 0}, (1e16, 1e16 + 4), {}, "無法表示"),
        *(({"x": "1"}, {"x": 0}, 1, {"step": bad}, "不合規定") for bad in (0, -1, math.nan)),
        ({"x": "1"}, {"x": 0}, 1, {"step": 2}, "比整個時段長"),
        ({"x": "1"}, {"x": 0}, Variable("y", [1.0]), {}, "不是至少兩筆的時間序列"),
        ({"x": "1"}, {"x": 0}, Variable("y", [1.0], time=[0]), {}, "不是至少兩筆的時間序列"),
        ({"x": "1"}, {"x": 0}, Variable("y", [1.0, 2], time=[0, 1]), {"step": 1}, "不能再指定間隔"),
        *(
            ({"x": "1"}, {"x": 0}, 1, {"accuracy": bad}, "準確度")
            for bad in (0, 1e-11, 0.1, math.nan, True)
        ),
        ({"x": "1e200"}, {"x": Q(1, "pm")}, 1e100, {}, "超出浮點數的範圍"),
    ],
)
def test_refused_input(equations, start, time, options, message):
    assert message in refused(equations, start, time, **options)


def test_other_refusals():
    with pytest.raises((WorkspaceError, UnitError), match="溫度"):
        solve_ode({"x": "1"}, {"x": Q(1, "degC")}, 1)
    result = solve_ode({"x": "1"}, {"x": 0}, 1)
    with pytest.raises(OdeError, match="沒有「y」的方程式"):
        result["y"]


def test_example_in_the_guide_prints_what_it_says(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 常微分方程式\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    output = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output
