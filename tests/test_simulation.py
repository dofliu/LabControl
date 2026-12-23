"""定步長求解器與模擬主迴圈。模組只供測試。"""

import dataclasses
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from labcontrol.core.block import Block, BlockState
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
    SpecError,
)
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation, SimulationError

U = PortSpec("u", "輸入", shape=None)
STATE_U = dataclasses.replace(U, feedthrough=False)
Y = PortSpec("y", "輸出", shape=None)
CONTINUOUS, INHERITED = SampleTime.continuous(), SampleTime.inherited()


def make(type_id, inputs, outputs, params=(), sample_time=INHERITED, /, **methods):
    spec = BlockSpec(
        f"test.{type_id}", type_id, "測試", "測試用", inputs, outputs, params, sample_time
    )
    return type(type_id, (Block,), {"spec": spec, **methods})


def array(name, default, **kw):
    return ParamSpec(name, name, default, ParamKind.ARRAY, ndim=(0, 1, 2), **kw)


Const = make(
    "const",
    (),
    (Y,),
    (array("value", 1.0, tunable=True),),
    SampleTime.constant(),
    output_shapes=lambda self, shapes: (self.params["value"].shape,),
    outputs=lambda self, t, u, xc, xd: (self.params["value"],),
)
Time = make(
    "time",
    (),
    (PortSpec("y", "輸出"),),
    (),
    CONTINUOUS,
    outputs=lambda self, t, u, xc, xd: (t,),
)
Gain = make(
    "gain",
    (U,),
    (Y,),
    (ParamSpec("k", "倍率", 1.0, tunable=True),),
    outputs=lambda self, t, u, xc, xd: (self.params["k"] * u[0],),
)
Add = make(
    "add",
    (PortSpec("a", "甲", shape=None), PortSpec("b", "乙", shape=None, required=False, default=0.0)),
    (Y,),
    outputs=lambda self, t, u, xc, xd: (u[0] + u[1],),
)
Multiply = make(
    "multiply",
    (PortSpec("a", "甲"), PortSpec("b", "乙")),
    (PortSpec("y", "輸出"),),
    outputs=lambda self, t, u, xc, xd: (u[0] * u[1],),
)
Sine = make(
    "sine",
    (PortSpec("u", "輸入"),),
    (PortSpec("y", "輸出"),),
    outputs=lambda self, t, u, xc, xd: (math.sin(u[0]),),
)
Matrix = make(
    "matrix",
    (U,),
    (Y,),
    (array("a", [[0.0]]),),
    outputs=lambda self, t, u, xc, xd: (self.params["a"] @ u[0],),
)
Integrator = make(
    "integrator",
    (STATE_U,),
    (Y,),
    (array("initial", 0.0),),
    CONTINUOUS,
    output_shapes=lambda self, shapes: (self.params["initial"].shape,),
    initialize=lambda self, context: BlockState(self.params["initial"].reshape(-1)),
    outputs=lambda self, t, u, xc, xd: (xc.reshape(self.params["initial"].shape),),
    derivatives=lambda self, t, u, xc, xd: np.reshape(u[0], -1),
)
# 連續模組的離散狀態：輸出前一個主要時間步的輸入。
Memory = make(
    "memory",
    (STATE_U,),
    (Y,),
    (ParamSpec("initial", "初始值", 0.0),),
    CONTINUOUS,
    initialize=lambda self, context: BlockState(discrete=[self.params["initial"]]),
    outputs=lambda self, t, u, xc, xd: (xd[0],),
    update=lambda self, t, u, xc, xd: np.array([u[0]]),
)
# 積分到 1 就歸零；同時以離散狀態計數。
Sawtooth = make(
    "sawtooth",
    (STATE_U,),
    (PortSpec("y", "輸出"), PortSpec("n", "次數")),
    (),
    CONTINUOUS,
    initialize=lambda self, context: BlockState([0.0], [0.0]),
    outputs=lambda self, t, u, xc, xd: (xc[0], xd[0]),
    derivatives=lambda self, t, u, xc, xd: np.array([u[0]]),
    reset=lambda self, t, u, xc, xd: np.zeros(1) if xc[0] >= 1 - 1e-9 else xc,
    update=lambda self, t, u, xc, xd: xd + (xc[0] >= 1 - 1e-9),
)
Discrete = make("discrete", (), (Y,), (), SampleTime.discrete("0.1"))
BLOCKS = [
    Const, Time, Gain, Add, Multiply, Sine, Matrix, Integrator, Memory, Sawtooth, Discrete,
]  # fmt: skip


def build(nodes, links, extra=()):
    """``nodes`` 是「名稱 → (類型, 參數)」；``links`` 每項是（來源, 目標, 輸入埠）。"""
    registry = BlockRegistry()
    registry.register([*BLOCKS, *extra], "測試")
    model = Model(registry)
    ids = {name: model.add(f"test.{t}", name, params) for name, (t, params) in nodes.items()}
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return compile_model(model), ids


def simulate(plan, step, stop, solver="rk4", port="y", *names):
    """回傳時刻與指定模組的輸出。"""
    wanted = [
        next(
            i
            for i, s in enumerate(plan.signals)
            if s.ref.port == port
            and next(x.block.name for x in plan.steps if x.block_id == s.ref.block_id) == name
        )
        for name in names
    ]
    times, rows = [], []

    def record(sim):
        times.append(sim.time)
        rows.append([sim.signals[i] for i in wanted])

    with Simulation(plan, step, solver) as sim:
        sim.run(stop, record)
    return np.array(times), [np.array(column) for column in zip(*rows, strict=True)]


def decay(rate=-1.0, initial=1.0):
    return build(
        {"x": ("integrator", {"initial": initial}), "k": ("gain", {"k": rate})},
        [("x", "k", "u"), ("k", "x", "u")],
    )


# --- 準確度 ---


@pytest.mark.parametrize(("solver", "order"), [("euler", 1), ("rk4", 4)])
def test_convergence_order_on_decay(solver, order):
    errors = []
    for step in ("1/10", "1/20", "1/40", "1/80"):
        t, (x,) = simulate(decay()[0], Fraction(step), 1, solver, "y", "x")
        errors.append(np.max(np.abs(x - np.exp(-t))))
    ratios = np.array(errors[:-1]) / errors[1:]
    # 截斷誤差的下一階項與步長成正比，步長 0.1 起約 5% 以內，保守取 10%。
    np.testing.assert_allclose(ratios, 2.0**order, rtol=0.1)


@pytest.mark.parametrize(("solver", "order"), [("euler", 1), ("rk4", 4)])
def test_convergence_order_with_time_dependent_input(solver, order):
    """x' = -t x，解為 exp(-t²/2)；步長中間的時刻給錯時階數會下降。"""
    plan, _ = build(
        {
            "x": ("integrator", {"initial": 1.0}),
            "t": ("time", {}),
            "p": ("multiply", {}),
            "k": ("gain", {"k": -1.0}),
        },
        [("t", "p", "a"), ("x", "p", "b"), ("p", "k", "u"), ("k", "x", "u")],
    )
    errors = []
    for step in ("1/20", "1/40", "1/80"):
        t, (x,) = simulate(plan, Fraction(step), 2, solver, "y", "x")
        errors.append(abs(x[-1] - math.exp(-(t[-1] ** 2) / 2)))
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 2.0**order, rtol=0.15)


@pytest.mark.parametrize(("solver", "terms"), [("euler", 1), ("rk4", 4)])
@pytest.mark.parametrize("seed", range(20))
def test_linear_systems_match_stability_polynomial(solver, terms, seed):
    """線性系統每步恰好乘上 exp(hA) 的泰勒多項式，可逐點比對，不受截斷誤差影響。

    A 拆成兩個互相回授的積分模組，因此也檢查各模組是否使用同一組試算狀態。
    """
    rng = np.random.default_rng(seed)
    n = 3
    a = rng.normal(size=(2 * n, 2 * n))
    x0 = rng.normal(size=2 * n)
    nodes, links = {}, []
    for i in range(2):
        rows = slice(i * n, (i + 1) * n)
        nodes[f"x{i}"] = ("integrator", {"initial": x0[rows]})
        nodes[f"s{i}"] = ("add", {})
        for j, port in enumerate("ab"):
            nodes[f"a{i}{j}"] = ("matrix", {"a": a[rows, j * n : (j + 1) * n]})
            links += [(f"x{j}", f"a{i}{j}", "u"), (f"a{i}{j}", f"s{i}", port)]
        links.append((f"s{i}", f"x{i}", "u"))
    names = list(nodes)
    rng.shuffle(names)  # 結果不應受加入順序影響
    plan, _ = build({name: nodes[name] for name in names}, links)
    _, columns = simulate(plan, "0.05", 1, solver, "y", "x0", "x1")

    growth = sum(np.linalg.matrix_power(0.05 * a, k) / math.factorial(k) for k in range(terms + 1))
    expected = [np.linalg.matrix_power(growth, k) @ x0 for k in range(21)]
    np.testing.assert_allclose(np.hstack(columns), expected, rtol=1e-11, atol=1e-11)


def test_nonlinear_pendulum_matches_scipy():
    plan, _ = build(
        {
            "角速度": ("integrator", {"initial": 0.0}),
            "角度": ("integrator", {"initial": 2.0}),
            "sin": ("sine", {}),
            "重力": ("gain", {"k": -9.81}),
        },
        [
            ("角速度", "角度", "u"),
            ("角度", "sin", "u"),
            ("sin", "重力", "u"),
            ("重力", "角速度", "u"),
        ],
    )
    t, (angle, speed) = simulate(plan, "0.001", 5, "rk4", "y", "角度", "角速度")
    reference = solve_ivp(
        lambda t, x: [x[1], -9.81 * math.sin(x[0])],
        (0, 5),
        [2.0, 0.0],
        method="DOP853",
        t_eval=t,
        rtol=1e-12,
        atol=1e-12,
    )
    # RK4 在此步長的誤差量級約 1e-10，參考解約 1e-11，保守取 1e-8。
    np.testing.assert_allclose([angle, speed], reference.y, atol=1e-8)
    energy = speed**2 / 2 - 9.81 * np.cos(angle)
    np.testing.assert_allclose(energy, energy[0], atol=1e-8)


def test_matrix_state():
    initial = np.array([[1.0, 2.0], [3.0, 4.0]])
    t, (x,) = simulate(decay(-2.0, initial)[0], "0.01", 1, "rk4", "y", "x")
    np.testing.assert_allclose(x, np.exp(-2 * t)[:, None, None] * initial, atol=1e-8)


# --- 主迴圈的順序 ---


def test_times_are_exact_multiples_of_step():
    t, _ = simulate(decay()[0], 0.1, 100, "euler", "y", "x")
    assert t.tolist() == [float(Fraction(k, 10)) for k in range(1001)]


def test_discrete_state_updates_once_per_major_step():
    """記憶模組延後一個主要時間步；RK4 的中間試算不可觸發更新。"""
    plan, _ = build({"t": ("time", {}), "m": ("memory", {"initial": -1.0})}, [("t", "m", "u")])
    t, (y,) = simulate(plan, "0.1", 1, "rk4", "y", "m")
    assert y.tolist() == [-1.0, *t[:-1]]


def test_updates_are_simultaneous():
    """兩個記憶模組互接時每步交換數值；先寫入其中一個就會變成相同。"""
    plan, _ = build(
        {"a": ("memory", {"initial": 1.0}), "b": ("memory", {"initial": 2.0})},
        [("a", "b", "u"), ("b", "a", "u")],
    )
    _, (a, b) = simulate(plan, 1, 3, "rk4", "y", "a", "b")
    assert (a.tolist(), b.tolist()) == ([1, 2, 1, 2], [2, 1, 2, 1])


def test_update_and_reset_both_see_the_previous_state():
    """連續與離散狀態每步互換；其中一個先寫入時，另一個就會讀到新值。"""
    swap = make(
        "swap",
        (),
        (PortSpec("y", "連續"), PortSpec("n", "離散")),
        (),
        CONTINUOUS,
        initialize=lambda self, context: BlockState([1.0], [2.0]),
        outputs=lambda self, t, u, xc, xd: (xc[0], xd[0]),
        derivatives=lambda self, t, u, xc, xd: np.zeros(1),
        update=lambda self, t, u, xc, xd: xc,
        reset=lambda self, t, u, xc, xd: xd,
    )
    plan, _ = build({"s": ("swap", {})}, [], [swap])
    _, (y,) = simulate(plan, 1, 3, "rk4", "y", "s")
    _, (n,) = simulate(plan, 1, 3, "rk4", "n", "s")
    assert (y.tolist(), n.tolist()) == ([1, 2, 1, 2], [2, 1, 2, 1])


@pytest.mark.parametrize("solver", ["euler", "rk4"])
def test_reset_applies_after_recording(solver):
    """跳變前的值先被記錄，之後由跳變後的狀態積分；下游的積分也使用跳變後的值。"""
    plan, _ = build(
        {
            "c": ("const", {"value": 1.0}),
            "s": ("sawtooth", {}),
            "k": ("gain", {"k": -1.0}),
            "x": ("integrator", {}),
        },
        [("c", "s", "u"), ("s", "k", "u"), ("k", "x", "u")],
    )
    _, (y, x) = simulate(plan, "0.25", 2, solver, "y", "s", "x")
    np.testing.assert_allclose(y, [0, 0.25, 0.5, 0.75, 1, 0.25, 0.5, 0.75, 1], atol=1e-12)
    slope = {"euler": [0, 0.25, 0.5, 0.75], "rk4": [0.125, 0.375, 0.625, 0.875]}[solver]
    np.testing.assert_allclose(x, -np.cumsum([0, *np.multiply(slope * 2, 0.25)]), atol=1e-12)
    _, (n,) = simulate(plan, "0.25", 2, solver, "n", "s")
    assert n.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1]


def test_constant_is_evaluated_only_at_start_and_tuning():
    calls = []

    def outputs(self, t, u, xc, xd):
        calls.append(t)
        return (self.params["value"],)

    counted = make(
        "counted", (), (Y,), Const.spec.params, SampleTime.constant(), outputs=outputs,
        output_shapes=Const.output_shapes,
    )  # fmt: skip
    plan, ids = build({"c": ("counted", {}), "x": ("integrator", {})}, [("c", "x", "u")], [counted])
    with Simulation(plan, "0.1") as sim:
        sim.run(1)
        assert calls == [0.0]
        sim.tune(ids["c"], {"value": 2.0})
        assert calls == [0.0, 1.0]
        sim.run(2)
        assert len(calls) == 2
        assert float(sim.signals[1]) == pytest.approx(3.0, abs=1e-12)


def test_unconnected_input_uses_default():
    plan, _ = build({"c": ("const", {"value": 3.0}), "s": ("add", {})}, [("c", "s", "a")])
    _, (y,) = simulate(plan, 1, 1, "rk4", "y", "s")
    assert y.tolist() == [3.0, 3.0]


def test_signals_are_snapshots():
    """積分模組直接回傳狀態；先前取得的陣列不可隨模擬改變，也不可被修改。"""
    plan, _ = decay(-1.0, [1.0, 2.0])
    with Simulation(plan, "0.1") as sim:
        sim.start()
        before = sim.signals[0]
        sim.advance()
        assert before.tolist() == [1.0, 2.0]
        with pytest.raises(ValueError, match="read-only"):
            before[0] = 5


# --- 執行控制 ---


def test_run_can_continue_and_restart():
    plan, _ = decay()
    times = []
    whole, (expected,) = simulate(plan, "0.1", 1, "rk4", "y", "x")
    with Simulation(plan, "0.1") as sim:
        sim.run("0.5", lambda s: times.append(s.time))
        sim.run(1, lambda s: times.append(s.time))
        assert times == whole.tolist()
        assert sim.signals[0] == expected[-1]
        sim.start()
        assert (sim.time, sim.signals[0]) == (0.0, 1.0)
        sim.run(1)
        assert sim.signals[0] == expected[-1]
    with pytest.raises(SimulationError, match="尚未開始"):
        sim.advance()


def test_tuning_takes_effect_from_current_time():
    """0 到 1 秒速率 -1，之後 -3；解析解為 e^-1 · e^-3。"""
    plan, ids = decay()
    with Simulation(plan, "0.01") as sim:

        def change(s):
            if s.time == 1:
                s.tune(ids["k"], {"k": -3.0})
                assert s.signals[1] == -3 * s.signals[0]

        sim.run(2, change)
        assert sim.signals[0] == pytest.approx(math.exp(-4), abs=1e-8)


def test_rejected_tuning_keeps_running():
    plan, ids = decay()
    with Simulation(plan, "0.1") as sim:
        sim.start()
        with pytest.raises(ParameterError):
            sim.tune(ids["x"], {"initial": 2.0})
        with pytest.raises(SimulationError, match="b99"):
            sim.tune("b99", {})
        sim.advance()
        assert sim.time == 0.1


def test_stopping_from_callback():
    plan, _ = decay()
    sim = Simulation(plan, "0.1")
    sim.run(1, lambda s: s.close() if s.time == 0.5 else None)
    assert (sim.running, sim.time) == (False, 0.5)


@pytest.mark.parametrize("step", [0, -0.1, "abc", float("nan"), float("inf"), "1e-400"])
def test_bad_step(step):
    with pytest.raises(SimulationError, match="步長"):
        Simulation(decay()[0], step)


def test_bad_settings():
    plan, _ = decay()
    with pytest.raises(SimulationError, match="可用的求解器：euler、rk4"):
        Simulation(plan, 0.1, "ode45")
    sim = Simulation(plan, "0.3")
    with pytest.raises(SimulationError, match="整數倍"):
        sim.run(1)
    with pytest.raises(SimulationError, match="早於"):
        sim.run("-0.3")
    assert not sim.running
    sim.run("0.6")
    with pytest.raises(SimulationError, match="早於"):
        sim.run("0.3")
    assert sim.running


def test_discrete_blocks_are_refused_for_now():
    plan, _ = build({"取樣": ("discrete", {})}, [])
    with pytest.raises(SimulationError, match="離散") as caught:
        Simulation(plan, 0.1)
    assert caught.value.block == "取樣"


# --- 錯誤與資源釋放 ---


def test_divergence_names_block_and_time():
    """x' = x²，x(0) = 1，在 t = 1 發散。"""
    plan, _ = build(
        {"水位": ("integrator", {"initial": 1.0}), "平方": ("multiply", {})},
        [("水位", "平方", "a"), ("水位", "平方", "b"), ("平方", "水位", "u")],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = Simulation(plan, "0.01")
        with pytest.raises(DivergenceError, match="縮小步長") as caught:
            sim.run(2)
    assert caught.value.block == "水位"
    assert 1 <= sim.time < 1.1
    assert not sim.running


def tracked(log, fail_in=None, close_fails=False):
    """記錄初始化與結束；在 ``fail_in`` 指定的方法丟出例外。"""

    def initialize(self, context):
        log.append(("開始", self.name))
        if fail_in == "initialize" and self.name == "乙":
            raise RuntimeError("壞掉")
        return BlockState()

    def outputs(self, t, u, xc, xd):
        if fail_in == "outputs" and self.name == "乙" and t > 0.15:
            raise RuntimeError("壞掉")
        return (0.0,)

    def terminate(self):
        log.append(("結束", self.name))
        if close_fails:
            raise OSError("關不掉")

    block = make(
        "tracked", (), (PortSpec("y", "輸出"),), (), CONTINUOUS,
        initialize=initialize, outputs=outputs, terminate=terminate,
    )  # fmt: skip
    return build({n: ("tracked", {}) for n in "甲乙丙"}, [], [block])[0]


@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize(("fail_in", "opened"), [("initialize", "甲乙"), ("outputs", "甲乙丙")])
def test_failure_releases_every_opened_block(fail_in, opened, close_fails):
    log = []
    sim = Simulation(tracked(log, fail_in, close_fails), "0.1")
    with pytest.raises(RuntimeError, match="壞掉") as caught:
        sim.run(1)
    assert "發生在模組「乙」" in caught.value.__notes__
    assert any("關不掉" in n for n in caught.value.__notes__) is close_fails
    assert [n for what, n in log if what == "結束"] == list(reversed(opened))
    sim.close()
    assert len(log) == 2 * len(opened)


def test_close_reports_every_failure():
    log = []
    sim = Simulation(tracked(log, close_fails=True), "0.1")
    sim.start()
    with pytest.raises(ExceptionGroup) as caught:
        sim.close()
    assert len(caught.value.exceptions) == 3
    assert not sim.running


def test_callback_failure_releases_blocks_without_blaming_one():
    log = []
    sim = Simulation(tracked(log), "0.1")
    with pytest.raises(ZeroDivisionError) as caught:
        sim.run(1, lambda s: 1 / 0)
    assert not hasattr(caught.value, "__notes__")
    assert len(log) == 6


OUT = (PortSpec("y", "輸出"),)


@pytest.mark.parametrize(
    ("sample_time", "methods", "error", "text"),
    [
        (CONTINUOUS, {"outputs": lambda *a: (1.0, 2.0)}, SpecError, "回傳 2 個值"),
        (CONTINUOUS, {"outputs": lambda *a: (np.zeros(3),)}, SignalError, "需要純量"),
        (CONTINUOUS, {"outputs": lambda *a: (True,)}, SignalError, "型別不符"),
        (
            CONTINUOUS,
            {
                "initialize": lambda *a: BlockState([0.0, 0.0]),
                "outputs": lambda *a: (0.0,),
                "derivatives": lambda *a: 1.0,
            },
            SpecError,
            "derivatives 回傳的維度",
        ),
        (
            CONTINUOUS,
            {
                "initialize": lambda *a: BlockState(discrete=[0.0]),
                "outputs": lambda *a: (0.0,),
                "update": lambda *a: [1.0, 2.0],
            },
            SpecError,
            "update 回傳的維度",
        ),
        (
            CONTINUOUS,
            {
                "initialize": lambda *a: BlockState(discrete=[0.0]),
                "outputs": lambda *a: (0.0,),
                "update": lambda *a: [math.nan],
            },
            DivergenceError,
            "NaN",
        ),
        (
            SampleTime.constant(),
            {"initialize": lambda *a: BlockState([0.0]), "outputs": lambda *a: (0.0,)},
            SpecError,
            "常值，但有狀態",
        ),
    ],
)
def test_blocks_breaking_the_interface_are_named(sample_time, methods, error, text):
    bad = make("bad", (), OUT, (), sample_time, **methods)
    plan, _ = build({"壞": ("bad", {})}, [], [bad])
    with pytest.raises(error, match=text) as caught:
        Simulation(plan, 1).run(1)
    assert caught.value.block == "壞"


def test_scalar_signals_are_numpy_scalars():
    """模組回傳 Python 浮點數時也轉成 NumPy 純量，除以零才會得到無限大而不是例外。"""
    plan, _ = build({"t": ("time", {})}, [])
    with Simulation(plan, 1) as sim:
        sim.start()
        assert type(sim.signals[0]) is np.float64
