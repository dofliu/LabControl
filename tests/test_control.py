"""PID 模組。預期值來自 python-control、SciPy、分段解析解，或以有理數另外寫成的差分方程。"""

import math
import random
from fractions import Fraction

import control
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from labcontrol.blocks.library import BUILTIN_BLOCKS
from labcontrol.core.block import Block
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
BOTH = {"limit": "both", "lower": -2, "upper": 2}


class Playback(Block):
    """每 0.1 秒依序輸出一個數值。"""

    spec = BlockSpec(
        "test.playback",
        "播放",
        "測試",
        "測試用",
        outputs=(PortSpec("y", "輸出"),),
        params=(ParamSpec("values", "數列", [0.0], ParamKind.ARRAY),),
        sample_time=SampleTime.discrete("0.1"),
    )

    def outputs(self, t, u, xc, xd):
        return (self.params["values"][round(t * 10)],)


REGISTRY = BlockRegistry()
REGISTRY.register(BUILTIN_BLOCKS)
REGISTRY.register([Playback], "測試")


class Loop:
    """建立模型並記錄每個模組的輸出。"""

    def __init__(self, params, **sources):
        """``sources``：PID 的埠 → (類型, 參數)；``auto`` 的來源大於 0 時是自動。"""
        self.model = Model(REGISTRY)
        self.ids = {"pid": self.add("control.pid", params)}
        for port, (kind, options) in sources.items():
            self.ids[port] = source = self.add(kind, options)
            if port == "auto":
                compare, zero = (
                    self.add("logic.compare", {}),
                    self.add("sources.constant", {"value": 0}),
                )
                self.model.connect((source, "y"), (compare, "u1"))
                self.model.connect((zero, "y"), (compare, "u2"))
                source = compare
            self.model.connect((source, "y"), (self.ids["pid"], port))

    def add(self, kind, params):
        return self.model.add(
            kind if kind.startswith("test.") else f"labcontrol.{kind}", None, params
        )

    def plant(self, numerator, denominator):
        self.ids["plant"] = plant = self.add(
            "continuous.transfer_function", {"numerator": numerator, "denominator": denominator}
        )
        self.model.connect((self.ids["pid"], "y"), (plant, "u"))
        self.model.connect((plant, "y"), (self.ids["pid"], "measurement"))
        return self

    def simulation(self, step, solver="rk4", **options):
        plan = compile_model(self.model)
        where = {s.ref.block_id: i for i, s in enumerate(plan.signals)}
        self.where = {name: where[i] for name, i in self.ids.items()}
        return Simulation(plan, step, solver, **options)

    def run(self, step, stop, solver="rk4", **options):
        """回傳時刻與「名稱 → 紀錄」。"""
        rows = []
        with self.simulation(step, solver, **options) as sim:
            sim.run(stop, lambda s: rows.append((s.time, *s.signals)))
        table = np.array(rows, dtype=float)
        return table[:, 0], {name: table[:, i + 1] for name, i in self.where.items()}


def constant(value):
    return "sources.constant", {"value": value}


def step(time, before, after):
    return "sources.step", {"step_time": time, "initial_value": before, "final_value": after}


def play(values):
    return "test.playback", {"values": values}


# --- 線性範圍 ---

GAINS = {"kp": 3.0, "ki": 2.0, "kd": 0.8, "filter_time": 0.05}


def closed_loop(pi, d, plant, on_error):
    """設定值到量測值的轉移函數；微分只作用在量測值時，不出現在前向路徑。"""
    forward = (pi + d if on_error else pi) * plant
    return control.minreal(forward / (1 + (pi + d) * plant), 1e-7, verbose=False)


@pytest.mark.parametrize("target", ["error", "measurement"])
@pytest.mark.parametrize(("solver", "options"), [("rk4", {}), ("rk45", TIGHT), ("radau", TIGHT)])
def test_continuous_loop_matches_python_control(target, solver, options):
    """步階由時刻 0 開始，forced_response 對這種輸入是精確解；容許誤差來自求解器。"""
    loop = Loop({**GAINS, "derivative_on": target}, setpoint=constant(1)).plant([2], [1, 1.2, 4])
    t, y = loop.run("0.01", 6, solver, **options)
    pi = control.tf([3, 2], [1, 0])
    system = closed_loop(
        pi, control.tf([0.8, 0], [0.05, 1]), control.tf([2], [1, 1.2, 4]), target == "error"
    )
    expected = control.forced_response(system, t, np.ones_like(t)).outputs
    assert y["plant"] == pytest.approx(expected, abs=2e-5 if solver == "rk4" else 1e-7)
    assert abs(expected[-1] - 1) < 0.1 and np.ptp(expected) > 0.9


@pytest.mark.parametrize("target", ["error", "measurement"])
@pytest.mark.parametrize("filter_time", [0, 0.05])
def test_discrete_loop_matches_python_control(target, filter_time):
    h = 0.1
    params = {**GAINS, "filter_time": filter_time, "kd": 0.2, "timing": "discrete", "period": h}
    loop = Loop({**params, "derivative_on": target}, setpoint=constant(1)).plant([2], [1, 1.2, 4])
    t, y = loop.run("0.01", 6)
    pi = control.tf([3, 2 * h - 3], [1, -1], h)
    d = control.tf([0.2, -0.2], [filter_time + h, -filter_time], h)
    plant = control.sample_system(control.tf([2], [1, 1.2, 4]), h, "zoh")
    system = closed_loop(pi, d, plant, target == "error")
    expected = control.forced_response(system, t[::10], np.ones(61)).outputs
    assert y["plant"][::10] == pytest.approx(expected, abs=1e-7)
    assert np.all(y["pid"][:-1].reshape(-1, 10) == y["pid"][:-1:10, None])  # 兩次取樣之間不變


def test_each_term_has_the_documented_value():
    """誤差固定為 0.5：P 固定、I 直線上升、D 由 kd × 誤差 / 濾波時間 指數衰減。"""
    params = {"kp": -2, "ki": 3, "kd": 0.4, "filter_time": 0.2, "initial_integral": 0.7}
    t, y = Loop(params, setpoint=constant(2), measurement=constant(1.5)).run("0.01", 1)
    assert y["pid"] == pytest.approx(-1 + 0.7 + 1.5 * t + np.exp(-t / 0.2), abs=1e-6)


@pytest.mark.parametrize("timing", ["continuous", "discrete"])
def test_derivative_of_measurement_does_not_kick(timing):
    """開始時量測值不為 0、設定值改變時，微分都沒有反應；作用在誤差時會有突波。"""
    peaks = {}
    for target in ("error", "measurement"):
        params = {"kp": 0, "kd": 1, "derivative_on": target, "timing": timing}
        _, y = Loop(params, setpoint=step(0.5, 300, 310), measurement=constant(298)).run("0.01", 1)
        peaks[target] = np.abs(y["pid"]).max()
    assert peaks["measurement"] == 0
    assert peaks["error"] > 100


# --- 有理數的參考計算 ---


def reference(p, r, y, auto, manual):
    """直接照文件逐週期計算；切換後的值由前一種方式的輸出接續。"""
    kp, ki, kd, tf, tt = (
        Fraction(p[k]) for k in ("kp", "ki", "kd", "filter_time", "tracking_time")
    )
    h, lower, upper = Fraction(1, 10), p["lower"], p["upper"]
    integral, was, bias, out = Fraction(p["initial_integral"]), None, Fraction(0), []
    smooth = None
    for k in range(len(r)):
        e = Fraction(r[k]) - Fraction(y[k])
        w = e if p["derivative_on"] == "error" else -Fraction(y[k])
        if smooth is None:
            smooth = Fraction(0) if p["derivative_on"] == "error" else w
        smooth_new = (tf * smooth + h * w) / (tf + h)
        pd = kp * e + kd * (w - smooth) / (tf + h)
        smooth = smooth_new
        mode = auto[k] if was is None else was
        raw = pd + integral if mode else Fraction(manual[k]) + bias
        value = min(max(raw, lower), upper)
        out.append(float(value))
        if auto[k] and not mode:
            integral, raw = value - pd, value
        if mode and not auto[k]:
            bias = value - Fraction(manual[k]) if p["manual_start"] == "hold" else Fraction(0)
        if auto[k]:
            change = ki * e
            if p["anti_windup"] == "clamping":
                if (raw >= upper and change > 0) or (raw <= lower and change < 0):
                    change = 0
            elif p["anti_windup"] == "back_calculation":
                change += (value - raw) / max(tt, h)
            integral += h * change
        was = auto[k]
    return out


@pytest.mark.parametrize("seed", range(60))
def test_discrete_sequence_matches_rational_reference(seed):
    """隨機的設定值、量測值、手動輸入與切換時刻，涵蓋所有選項。"""
    rng = random.Random(seed)
    n = 80

    def held(low, high):
        values = []
        while len(values) < n:
            values += [rng.uniform(low, high)] * rng.randint(1, 12)
        return values[:n]

    params = {
        "kp": rng.uniform(-1, 2),
        "ki": rng.uniform(-1, 4),
        "kd": rng.choice([0, rng.uniform(0, 0.3)]),
        "filter_time": rng.choice([0, rng.uniform(0, 0.4)]),
        "tracking_time": rng.choice([0.01, 0.5]),
        "initial_integral": rng.uniform(-1, 1),
        "lower": -1.5,
        "upper": 1.25,
        "derivative_on": rng.choice(["error", "measurement"]),
        "anti_windup": ["clamping", "back_calculation", "none"][seed % 3],
        "manual_start": rng.choice(["hold", "direct"]),
    }
    r, y, auto, manual = held(-1, 1), held(-1, 1), held(-1, 2), held(-2, 2)
    auto[:3], manual[:3] = [-1] * 3, [2] * 3  # 一定會碰到上限
    expected = reference(params, r, y, [a > 0 for a in auto], manual)
    loop = Loop(
        {**params, "limit": "both", "timing": "discrete", "period": 0.1},
        setpoint=play(r),
        measurement=play(y),
        auto=play(auto),
        manual=play(manual),
    )
    _, actual = loop.run("0.1", Fraction(n - 1, 10))
    assert actual["pid"] == pytest.approx(expected, abs=1e-11)
    assert max(expected) == 1.25


# --- 限制與抗積分飽和 ---


def test_clamping_matches_piecewise_exact_solution():
    """受控體 1/(s+1)，kp=4、ki=2、上限 2，設定值 1。

    開始時輸出停在上限，積分暫停；y = 2(1 - e^-t) 到 0.5 時（t = ln(4/3)）離開，此時積分項是 0。
    之後是線性系統，以矩陣指數計算。定步長與變步長都最多晚一個主要時間步恢復積分，
    因此誤差與步長成正比。
    """
    leave = math.log(4 / 3)
    a = np.array([[-5.0, 1, 4], [-2, 0, 2], [0, 0, 0]])  # 狀態 [y, 積分項, 1]

    def exact(t):
        return 2 * (1 - math.exp(-t)) if t < leave else (expm(a * (t - leave)) @ [0.5, 0, 1])[0]

    for solver in ("rk4", "rk45"):
        errors = []
        for h in ("0.02", "0.005"):
            loop = Loop({"kp": 4, "ki": 2, **BOTH}, setpoint=constant(1)).plant([1], [1, 1])
            t, y = loop.run(h, 4, solver)
            errors.append(np.abs(y["plant"] - [exact(x) for x in t]).max())
            assert errors[-1] < 0.6 * float(h)
        assert errors[1] < errors[0] / 2


def independent(kind, kp, ki, tt, limit, target, times):
    """受控體 1/(s+1)²，直接以 SciPy 積分；設定值在 10 秒時由 target 降到 0。"""

    def slope(t, x, r):
        raw = kp * (r - x[0]) + x[2]
        u = min(max(raw, -limit), limit)
        rate = ki * (r - x[0]) + ((u - raw) / tt if kind == "back_calculation" else 0)
        return [x[1], u - 2 * x[1] - x[0], rate]

    x, parts = [0, 0, 0], []
    for start, stop, r in ((0, 10, target), (10, 25, 0)):
        inside = times[(times >= start) & (times < stop) | (times == stop) & (stop == 25)]
        found = solve_ivp(slope, (start, stop), x, "DOP853", dense_output=True, args=(r,),
                          rtol=1e-11, atol=1e-13, max_step=0.05)  # fmt: skip
        x = found.y[:, -1]
        parts.append(found.sol(inside)[0])
    return np.concatenate(parts)


def test_recovery_from_saturation():
    """設定值 3 達不到（上限 2），10 秒後改為 0。沒有抗飽和時，累積的積分項使輸出遲遲不離開上限。"""
    leaves, areas = {}, {}
    for kind in ("none", "back_calculation", "clamping"):
        params = {"kp": 2, "ki": 1.5, "anti_windup": kind, "tracking_time": 0.4, **BOTH}
        loop = Loop(params, setpoint=step(10, 3, 0)).plant([1], [1, 2, 1])
        t, y = loop.run("0.01", 25, "rk45", **TIGHT)
        if kind != "clamping":  # 暫停積分另以分段精確解比對
            expected = independent(kind, 2, 1.5, 0.4, 2, 3, t)
            assert y["plant"] == pytest.approx(expected, abs=1e-6)
        assert y["pid"].max() == 2
        leaves[kind] = t[y["pid"] == 2][-1] - 10
        after = t >= 10
        areas[kind] = np.trapezoid(np.abs(y["plant"][after]), t[after])
    assert leaves["none"] > 2
    for kind in ("back_calculation", "clamping"):
        assert leaves[kind] < 0.1
        assert areas[kind] < 0.6 * areas["none"]


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_clamping_slides_along_the_limit_without_stalling(solver):
    """誤差緩慢變小、積分增益大：輸出應貼著上限，且變步長求解不會停個不停。"""
    loop = Loop({"kp": 1, "ki": 20, **BOTH}, setpoint=constant(1.9)).plant([1], [1, 1])
    t, y = loop.run("0.01", 2, solver)
    assert y["pid"][t > 0.05].min() > 2 - 0.03  # 開始時的輸出是 1.9
    assert y["plant"] == pytest.approx(2 * (1 - np.exp(-t)), abs=0.01)
    assert len(t) < 3 * 201


@pytest.mark.parametrize("anti_windup", ["none", "clamping", "back_calculation"])
@pytest.mark.parametrize("sign", [1, -1])
def test_variable_step_stops_where_the_limit_is_reached(anti_windup, sign):
    """誤差 1、ki=3：t = 2/3 時到達上限或下限。"""
    params = {"kp": 0, "ki": 3, "anti_windup": anti_windup, **BOTH}
    loop = Loop(params, setpoint=constant(sign), measurement=constant(0))
    t, y = loop.run("0.1", 1, "rk45", **TIGHT)
    assert np.abs(t - 2 / 3).min() < 1e-8
    assert y["pid"] == pytest.approx(sign * np.minimum(3 * t, 2), abs=1e-8)


@pytest.mark.parametrize(
    ("limit", "low", "high"), [("upper", -30, 2), ("lower", -2, 30), ("none", -30, 30)]
)
def test_one_sided_limits(limit, low, high):
    params = {"kp": 10, **BOTH, "limit": limit}
    _, y = Loop(params, setpoint=step(0.5, -3, 3), measurement=constant(0)).run("0.1", 1)
    assert (y["pid"].min(), y["pid"].max()) == (low, high)


def test_reverse_acting_gains_are_clamped_too():
    """增益為負（例如冷卻）：誤差為正時往下限累積，反向後立即離開。"""
    params = {"kp": 0, "ki": -4, **BOTH, "timing": "discrete", "period": 0.1}
    _, y = Loop(params, setpoint=step(2, 1, -1), measurement=constant(0)).run("0.1", 3)
    assert y["pid"][10:21] == pytest.approx(-2)
    assert y["pid"][21] == pytest.approx(-1.6)


# --- 手動與自動 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_switching_is_continuous_and_exact(solver):
    """誤差 0.5、kp=2、ki=1。0 到 1 秒手動，1 到 2 秒自動，之後手動，手動輸入持續以每秒 0.3 上升。"""
    loop = Loop(
        {"kp": 2, "ki": 1, "kd": 0.1, "filter_time": 0.02},
        setpoint=constant(0.5),
        measurement=constant(0),
        auto=("sources.pulse", {"low": -1, "high": 1, "start_time": 1, "period": 9, "duty": 1 / 9}),
        manual=("sources.ramp", {"slope": 0.3, "initial_value": 4}),
    )
    t, y = loop.run("0.01", 3, solver)
    expected = np.where(
        t <= 1, 4 + 0.3 * t, np.where(t <= 2, 4.3 + 0.5 * (t - 1), 4.8 + 0.3 * (t - 2))
    )
    assert y["pid"] == pytest.approx(expected, abs=1e-9)


def test_direct_manual_uses_the_input_itself():
    params = {"kp": 2, "manual_start": "direct", "limit": "upper", "upper": 5}
    _, y = Loop(params, setpoint=constant(1), measurement=constant(0), auto=step(0.5, 1, -1),
                manual=step(0.8, 4, 7)).run("0.1", 1)  # fmt: skip
    assert y["pid"].tolist() == [2] * 6 + [4] * 2 + [5] * 3  # 手動也受輸出限制


@pytest.mark.parametrize("timing", ["continuous", "discrete"])
def test_bumpless_transfer_in_a_running_loop(timing):
    """受控體運轉中來回切換，每一步輸出的變化都很小；直接使用手動輸入時會跳變。"""
    jumps = {}
    for start in ("hold", "direct"):
        loop = Loop(
            {"kp": 3, "ki": 2, "kd": 0.2, "filter_time": 0.1, "derivative_on": "measurement",
             "manual_start": start, "timing": timing, "period": 0.01},
            setpoint=constant(1),
            auto=("sources.square", {"period": 4, "start_time": 0}),
            manual=constant(0.2),
        ).plant([1], [1, 2, 1])  # fmt: skip
        _, y = loop.run("0.01", 12)
        jumps[start] = np.abs(np.diff(y["pid"])).max()
    assert jumps["hold"] < 0.08
    assert jumps["direct"] > 0.5


def test_unconnected_inputs_mean_automatic():
    _, y = Loop({"kp": 2}, setpoint=constant(3), measurement=constant(1)).run("0.1", 1)
    assert set(y["pid"]) == {4.0}


# --- 參數與錯誤 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize("filter_time", [0, 1e-9])
def test_filter_is_not_simulated_without_derivative_gain(filter_time, solver):
    """步長遠大於濾波時間時，若仍計算濾波器，RK4 會發散，變步長求解會走太多步而停止。"""
    params = {"kp": 2, "filter_time": filter_time}
    loop = Loop(params, setpoint=("sources.sine", {}), measurement=constant(0))
    _, y = loop.run("0.1", 5, solver)
    assert y["pid"] == pytest.approx(2 * y["setpoint"], abs=1e-12)


def test_variable_step_stops_when_manual_output_leaves_the_limit():
    """手動輸入 3 - t，上限 2：1 秒後離開；誤差為正，但手動時不受暫停積分影響。"""
    loop = Loop(
        {"ki": 1, **BOTH},
        setpoint=constant(1),
        measurement=constant(0),
        auto=constant(-1),
        manual=("sources.ramp", {"slope": -1, "initial_value": 3}),
    )
    t, y = loop.run("0.3", 3, "rk45")
    assert np.abs(t - 1).min() < 1e-12
    assert y["pid"] == pytest.approx(np.minimum(3 - t, 2), abs=1e-12)


def test_nan_is_not_hidden_by_the_limits():
    """量測值是 NaN 時，輸出不可變成看似正常的上下限。"""
    loop = Loop(BOTH, setpoint=constant(1), measurement=("math.function", {"function": "log"}))
    source = loop.add("sources.constant", {"value": -1})
    loop.model.connect((source, "y"), (loop.ids["measurement"], "u"))
    with loop.simulation("0.1") as sim:
        sim.start()
        assert math.isnan(sim.signals[loop.where["pid"]])


def test_tuning_while_running():
    loop = Loop({"kp": 1, "ki": 2}, setpoint=constant(1), measurement=constant(0))
    with loop.simulation("0.1") as sim:
        pid = loop.ids["pid"]
        value = lambda: float(sim.signals[loop.where["pid"]])
        sim.run(1)
        assert value() == pytest.approx(3)
        sim.tune(pid, {"ki": 5})  # 已累積的部分不變
        assert value() == pytest.approx(3)
        sim.run(2)
        assert value() == pytest.approx(8)
        sim.tune(pid, {"kd": 0.5, "filter_time": 0.3})  # 誤差不變，因此沒有突波
        assert value() == pytest.approx(8)
        for name, value_ in {"period": 0.2, "timing": "discrete", "limit": "both"}.items():
            with pytest.raises(ParameterError, match="不能在執行中調整"):
                sim.tune(pid, {name: value_})
        with pytest.raises(ParameterError, match="微分濾波時間"):
            sim.tune(pid, {"filter_time": 0})
        sim.run(3)
        assert value() == pytest.approx(13)


def test_lowering_the_limit_while_running():
    loop = Loop({"kp": 0, "ki": 1, **BOTH}, setpoint=constant(1), measurement=constant(0))
    with loop.simulation("0.1") as sim:
        sim.run(1)
        sim.tune(loop.ids["pid"], {"upper": 0.4})
        assert sim.signals[loop.where["pid"]] == 0.4


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"kd": 1, "filter_time": 0}, "微分濾波時間"),
        ({"limit": "both", "lower": 2, "upper": 2}, "沒有小於"),
        ({"filter_time": -1}, "微分濾波時間"),
        ({"tracking_time": 0}, "追蹤時間"),
        ({"period": 0}, "取樣週期"),
        ({"kp": math.nan}, "比例增益"),
        ({"anti_windup": "其他"}, "抗積分飽和"),
    ],
)
def test_bad_parameters(params, message):
    with pytest.raises(ParameterError, match=message) as caught:
        Model(REGISTRY).add("labcontrol.control.pid", "控制器", params)
    assert "控制器" in str(caught.value) and caught.value.fix


def test_unused_limits_are_not_checked():
    Model(REGISTRY).add("labcontrol.control.pid", None, {"limit": "upper", "lower": 5, "upper": 1})
    Model(REGISTRY).add(
        "labcontrol.control.pid", None, {"kd": 1, "filter_time": 0, "timing": "discrete"}
    )


def test_bad_signals_are_reported():
    with pytest.raises(SignalError, match="setpoint"):
        Loop({}, setpoint=constant([1, 2]), measurement=constant(0)).run("0.1", 1)
    broken = Loop(
        {"ki": 1, **BOTH}, setpoint=constant(1), measurement=("math.function", {"function": "log"})
    )
    source = broken.add("sources.constant", {"value": -1})
    broken.model.connect((source, "y"), (broken.ids["measurement"], "u"))
    with pytest.raises(DivergenceError, match="PID"):
        broken.run("0.1", 1)
