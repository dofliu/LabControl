"""變步長求解器與零交越。模組只供測試，預期值都由解析解求得。"""

import math

import numpy as np
import pytest
from scipy.linalg import expm

from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime, SpecError
from labcontrol.engine import simulation
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation, SimulationError

VARIABLE = ["rk45", "dop853", "radau"]
U = PortSpec("u", "輸入", shape=None)
STATE_U = PortSpec("u", "輸入", shape=None, feedthrough=False)
Y = PortSpec("y", "輸出", shape=None)
CONTINUOUS = SampleTime.continuous()


def make(type_id, inputs, params=(), sample_time=CONTINUOUS, outputs=(Y,), /, **methods):
    spec = BlockSpec(
        f"test.{type_id}", type_id, "測試", "測試用", inputs, outputs, params, sample_time
    )
    return type(type_id, (Block,), {"spec": spec, **methods})


def array(name, default):
    return ParamSpec(name, name, default, ParamKind.ARRAY, ndim=(0, 1, 2))


def number(name, default, **kw):
    return ParamSpec(name, name, default, **kw)


Time = make("time", (), outputs=lambda self, t, u, xc, xd: (t,))
Matrix = make(
    "matrix",
    (U,),
    (array("a", [[0.0]]),),
    SampleTime.inherited(),
    outputs=lambda self, t, u, xc, xd: (self.params["a"] @ u[0],),
)
Gain = make(
    "gain",
    (U,),
    (number("k", 1.0, tunable=True),),
    SampleTime.inherited(),
    outputs=lambda self, t, u, xc, xd: (self.params["k"] * u[0],),
)
Integrator = make(
    "integrator",
    (STATE_U,),
    (array("initial", 0.0),),
    output_shapes=lambda self, shapes: (self.params["initial"].shape,),
    initialize=lambda self, context: BlockState(self.params["initial"].reshape(-1)),
    outputs=lambda self, t, u, xc, xd: (xc.reshape(self.params["initial"].shape),),
    derivatives=lambda self, t, u, xc, xd: np.reshape(u[0], -1),
)
# 在指定時刻由 0 變成 1。
Step = make(
    "step",
    (),
    (number("at", 1.0),),
    outputs=lambda self, t, u, xc, xd: (float(t >= self.params["at"]),),
    zero_crossings=lambda self, t, u, xc, xd: np.array([t - self.params["at"]]),
)
# 與 Step 相同，但直接提供跳變時刻。
KnownStep = make(
    "known_step",
    (),
    (number("at", 1.0),),
    outputs=Step.outputs,
    next_jump=lambda self, t: self.params["at"] if t < self.params["at"] else math.inf,
)
# 遲滯開關：輸入低於下限時輸出 high，高於上限時輸出 low；n 是切換次數。
Relay = make(
    "relay",
    (STATE_U,),
    (number("lower", 0.0), number("upper", 1.0), number("low", 0.0), number("high", 1.0)),
    CONTINUOUS,
    (PortSpec("y", "輸出"), PortSpec("n", "次數")),
    initialize=lambda self, context: BlockState(discrete=[1.0, 0.0]),
    outputs=lambda self, t, u, xc, xd: (self.params["high" if xd[0] else "low"], xd[1]),
    update=lambda self, t, u, xc, xd: relay(self.params, u[0], xd),
    zero_crossings=lambda self, t, u, xc, xd: np.array(
        [u[0] - self.params["lower"], u[0] - self.params["upper"]]
    ),
)


def relay(params, u, xd):
    if xd[0] and u >= params["upper"]:
        return np.array([0.0, xd[1] + 1])
    if not xd[0] and u <= params["lower"]:
        return np.array([1.0, xd[1] + 1])
    return xd


def bounce(self, t, u, xc, xd):
    height, speed = xc
    return np.array([height, -self.params["e"] * speed]) if height <= 0 and speed < 0 else xc


Ball = make(
    "ball",
    (),
    (number("height", 1.0), number("speed", 0.0), number("e", 0.8), number("g", 10.0)),
    CONTINUOUS,
    (PortSpec("y", "高度"), PortSpec("v", "速度")),
    initialize=lambda self, c: BlockState([self.params["height"], self.params["speed"]]),
    outputs=lambda self, t, u, xc, xd: (xc[0], xc[1]),
    derivatives=lambda self, t, u, xc, xd: np.array([xc[1], -self.params["g"]]),
    reset=bounce,
    zero_crossings=lambda self, t, u, xc, xd: xc[:1],
)
# 一階系統 x' = -x + u。
Lag = make(
    "lag",
    (STATE_U,),
    initialize=lambda self, context: BlockState([0.0]),
    outputs=lambda self, t, u, xc, xd: (xc[0],),
    derivatives=lambda self, t, u, xc, xd: u[0] - xc,
)
RATE = (number("period", 0.1), number("offset", 0.0))
Hold = make(
    "hold",
    (U,),
    RATE,
    define_sample_time=lambda self: SampleTime.discrete(
        self.params["period"], self.params["offset"]
    ),
    outputs=lambda self, t, u, xc, xd: (u[0],),
)
BLOCKS = [Time, Matrix, Gain, Integrator, Step, Relay, Ball, Lag, Hold]


def build(nodes, links=(), extra=()):
    """``nodes`` 是「名稱 → (類型, 參數)」；``links`` 每項是（來源, 目標），都接到 u。"""
    registry = BlockRegistry()
    registry.register([*BLOCKS, *extra], "測試")
    model = Model(registry)
    ids = {name: model.add(f"test.{t}", name, params) for name, (t, params) in nodes.items()}
    for source, target in links:
        model.connect((ids[source], "y"), (ids[target], "u"))
    return compile_model(model), ids


def simulate(built, step, stop, *wanted, solver="rk45", **options):
    """``wanted`` 是「模組」或「模組.埠」；回傳時刻與各訊號。"""
    plan, ids = built
    keys = [(ids[w.partition(".")[0]], w.partition(".")[2] or "y") for w in wanted]
    index = [[tuple(s.ref) for s in plan.signals].index(key) for key in keys]
    times, rows = [], []

    def record(sim):
        times.append(sim.time)
        rows.append([sim.signals[i] for i in index])

    with Simulation(plan, step, solver, **options) as sim:
        sim.run(stop, record)
    assert (np.diff(times) > 0).all()
    return np.array(times), [np.array(column) for column in zip(*rows, strict=True)]


def grid(step, stop):
    return [k * step for k in range(round(stop / step) + 1)]


# --- 準確度 ---


@pytest.mark.parametrize("solver", VARIABLE)
def test_tolerance_controls_the_error_on_decay(solver):
    built = build(
        {"x": ("integrator", {"initial": 1.0}), "k": ("gain", {"k": -1.0})},
        [("x", "k"), ("k", "x")],
    )
    errors = []
    for rtol in (1e-3, 1e-6, 1e-9):
        t, (x,) = simulate(built, 5, 5, "x", solver=solver, rtol=rtol, atol=rtol * 1e-3)
        assert t.tolist() == [0, 5]
        errors.append(abs(x[-1] - math.exp(-5)) / math.exp(-5))
    # 容許誤差限制的是單步誤差，全域誤差會累積；此範圍的步數不到數百，取 100 倍。
    assert all(e < 100 * r for e, r in zip(errors, (1e-3, 1e-6, 1e-9), strict=True)), errors
    assert errors[2] < errors[0] / 1e3


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("seed", range(5))
def test_linear_systems_match_matrix_exponential(solver, seed):
    rng = np.random.default_rng(seed)
    a, x0 = rng.normal(size=(4, 4)), rng.normal(size=4)
    built = build(
        {"x": ("integrator", {"initial": x0}), "a": ("matrix", {"a": a})}, [("x", "a"), ("a", "x")]
    )
    t, (x,) = simulate(built, "0.5", 2, "x", solver=solver, rtol=1e-9, atol=1e-12)
    expected = [expm(a * s) @ x0 for s in t]
    np.testing.assert_allclose(x, expected, atol=1e-6 * np.abs(expected).max())


def test_stiff_system():
    """時間常數相差十萬倍；隱式求解器可以跨大步，顯式求解器的步數受最快的模態限制。"""
    a = np.array([[-1.0, 0.0], [0.0, -1e5]])
    built = build(
        {"x": ("integrator", {"initial": [1.0, 1.0]}), "a": ("matrix", {"a": a})},
        [("x", "a"), ("a", "x")],
    )
    _, (x,) = simulate(built, "0.5", 1, "x", solver="radau")
    np.testing.assert_allclose(x[-1], [math.exp(-1), 0], atol=1e-5)


def test_substep_limit_suggests_implicit_solver(monkeypatch):
    monkeypatch.setattr(simulation, "MAX_SUBSTEPS", 500)
    built = build(
        {"x": ("integrator", {"initial": 1.0}), "k": ("gain", {"k": -1e5})},
        [("x", "k"), ("k", "x")],
    )
    with pytest.raises(SimulationError, match="已走了 500 步") as caught:
        simulate(built, 1, 1, "x")
    assert "radau" in caught.value.fix
    simulate(built, 1, 1, "x", solver="radau")


# --- 事件時刻 ---


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("step", [0.5, 0.1, 0.01])
def test_bouncing_ball(solver, step):
    """由高度 1 落下，g = 10、恢復係數 0.8。最後幾次彈跳短於 0.5 秒的主要時間步。"""
    t, (y, v) = simulate(build({"b": ("ball", {})}), step, 3, "b", "b.v", solver=solver)
    first = math.sqrt(2 / 10)
    speed = 10 * first
    impacts = first + np.cumsum([0, *(2 * speed * 0.8**k / 10 for k in range(1, 8))])
    impacts = impacts[impacts < 3]
    assert len(impacts) == 6
    # 紀錄保留跳變前的值，因此撞擊時刻的速度向下。
    down = np.array([s for s, h, w in zip(t, y, v, strict=True) if abs(h) < 1e-9 and w < 0])
    np.testing.assert_allclose(down, impacts, atol=1e-7)
    hits = [np.argmin(np.abs(t - s)) for s in impacts]
    np.testing.assert_allclose(v[hits], [-speed * 0.8**k for k in range(6)], atol=1e-6)
    # 每個時刻的高度都與解析解相同，且不會穿過地面。
    start = np.concatenate([[-first], impacts])  # 視為由地面以速度 speed 彈起
    k = np.searchsorted(impacts, t, side="left")
    tau = t - start[k]
    np.testing.assert_allclose(y, speed * 0.8**k * tau - 5 * tau**2, atol=1e-6)
    assert y.min() > -1e-9


@pytest.mark.parametrize("flight", [2e-3, 2e-5])
def test_short_flight_right_after_start(flight):
    """由地面彈起後很快就落地，遠短於主要時間步；漏掉時會穿過地面。"""
    t, (y,) = simulate(build({"b": ("ball", {"height": 0.0, "speed": 5 * flight})}), 1, 1, "b")
    assert t[1] == pytest.approx(flight, rel=1e-6)
    assert abs(y[1]) < 1e-12


def test_short_pulses_right_after_start_and_events():
    """沒有連續狀態時求解器不會自行縮小步長；起點與事件之後的短脈衝仍須找到。"""

    def pulse(t, start, stop):
        return min(t - start, stop - t)

    probe = make(
        "probe",
        (),
        outputs=lambda self, t, u, xc, xd: (0.0,),
        zero_crossings=lambda self, t, u, xc, xd: np.array(
            [pulse(t, 0.001, 0.003), t - 0.3, pulse(t, 0.301, 0.303)]
        ),
    )
    t, _ = simulate(build({"p": ("probe", {})}, extra=[probe]), 1, 1, "p")
    np.testing.assert_allclose(t, [0, 0.001, 0.003, 0.3, 0.301, 0.303, 1], atol=1e-14)


def test_staying_at_zero_is_one_event():
    """值在 0.3 秒降到 0，之後停在 0，0.7 秒起才變成負值；停留期間不算事件。"""

    def value(t):
        return max(0.3 - t, 0.0) + min(0.7 - t, 0.0)

    probe = make(
        "probe",
        (),
        outputs=lambda self, t, u, xc, xd: (value(t),),
        zero_crossings=lambda self, t, u, xc, xd: np.array([value(t)]),
    )
    t, _ = simulate(build({"p": ("probe", {})}, extra=[probe]), 0.25, 1, "p")
    assert t.tolist() == [0, 0.25, pytest.approx(0.3, abs=1e-15), 0.5, 0.75, 1]


def test_event_limit_counts_each_major_step_separately(monkeypatch):
    monkeypatch.setattr(simulation, "MAX_EVENTS", 1)
    built = build({f"s{k}": ("step", {"at": k + 0.5}) for k in range(4)})
    t, _ = simulate(built, 1, 4, "s0")
    assert t.tolist() == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]


@pytest.mark.parametrize("solver", VARIABLE)
def test_known_jump_that_flips_a_crossing(solver):
    """跳變同時使下游的零交越函數變號時，只停一次；之後狀態引起的零交越仍須找到。"""
    flip = make(
        "flip",
        (U,),
        (number("level", 0.5),),
        outputs=lambda self, t, u, xc, xd: (0.0,),
        zero_crossings=lambda self, t, u, xc, xd: np.array([u[0] - self.params["level"]]),
    )
    built = build(
        {
            "s": ("known_step", {"at": 0.3}),
            "x": ("integrator", {}),
            "f": ("flip", {}),
            "g": ("flip", {"level": 0.25}),
        },
        [("s", "x"), ("s", "f"), ("x", "g")],
        extra=[flip, KnownStep],
    )
    t, (x,) = simulate(built, 1, 1, "x", solver=solver)
    assert t.tolist() == [0, 0.3, pytest.approx(0.55, abs=1e-14), 1]
    assert x == pytest.approx([0, 0, 0.25, 0.7], abs=1e-14)


def test_crossing_just_before_a_known_jump():
    """零交越在跳變之前時，先停在零交越，再停在跳變。"""
    at = 0.3 - 1e-13
    built = build({"a": ("step", {"at": at}), "b": ("known_step", {"at": 0.3})}, extra=[KnownStep])
    t, _ = simulate(built, 1, 1, "a")
    assert t.tolist() == [0, pytest.approx(at, abs=1e-15), 0.3, 1]
    assert t[1] >= at


def test_too_many_known_jumps_are_stopped(monkeypatch):
    monkeypatch.setattr(simulation, "MAX_EVENTS", 50)
    fast = make(
        "fast",
        (),
        outputs=lambda self, t, u, xc, xd: (0.0,),
        next_jump=lambda self, t: t + 1e-3,
    )
    with pytest.raises(SimulationError, match="切換超過 50 次") as caught:
        simulate(build({"快": ("fast", {})}, extra=[fast]), 1, 1)
    assert caught.value.block == "快" and "週期" in caught.value.fix


@pytest.mark.parametrize("wrong", [0.0, math.nan])
def test_jump_that_is_not_later_is_named(wrong):
    bad = make(
        "bad",
        (),
        outputs=lambda self, t, u, xc, xd: (0.0,),
        next_jump=lambda self, t: t + wrong,
    )
    with pytest.raises(SpecError, match="沒有晚於目前時刻") as caught:
        simulate(build({"壞": ("bad", {})}, extra=[bad]), 1, 1)
    assert caught.value.block == "壞"


@pytest.mark.parametrize("solver", ["rk4", *VARIABLE])
def test_blocks_that_do_not_affect_the_state_run_once_per_major_step(solver):
    """試算只計算影響微分的模組；其餘模組在主要時間步的輸出仍須是最新的。"""
    calls = []

    def outputs(self, t, u, xc, xd):
        calls.append(t)
        return (2 * u[0],)

    count = make("count", (U,), outputs=outputs)
    built = build(
        {"c": ("count", {}), "x": ("lag", {}), "one": ("known_step", {"at": 0.0})},
        [("one", "x"), ("x", "c")],
        extra=[count, KnownStep],
    )
    t, (y,) = simulate(built, 0.1, 1, "c", solver=solver)
    assert calls == t.tolist() and len(t) == 11
    assert y == pytest.approx(-2 * np.expm1(-t), abs=1e-6)


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("step", [1, 0.1])
def test_thermostat_switching_times(solver, step):
    """x' = -x + u，在 0.3 與 0.7 之間切換；升溫與降溫都需 ln(7/3) 秒，第一次由 0 升到 0.7。"""
    built = build(
        {"x": ("lag", {}), "r": ("relay", {"lower": 0.3, "upper": 0.7})}, [("x", "r"), ("r", "x")]
    )
    t, (x, n) = simulate(built, step, 5, "x", "r.n", solver=solver, rtol=1e-9, atol=1e-12)
    switches = np.arange(math.log(1 / 0.3), 5, math.log(7 / 3))
    assert len(switches) == 5
    for k, moment in enumerate(switches):
        nearest = np.argmin(np.abs(t - moment))
        assert t[nearest] == pytest.approx(moment, abs=1e-7)
        assert x[nearest] == pytest.approx(0.3 if k % 2 else 0.7, abs=1e-8)
    # 切換次數在該時刻的紀錄之後才增加。
    away = np.abs(t[:, None] - switches).min(axis=1) > 1e-6
    np.testing.assert_array_equal(n[away], [np.sum(switches < s) for s in t[away]])


@pytest.mark.parametrize("solver", VARIABLE)
def test_step_between_major_steps(solver):
    """步階在 0.37 秒，不在主要時間步上；積分結果是 max(0, t - 0.37)。"""
    built = build({"s": ("step", {"at": 0.37}), "x": ("integrator", {})}, [("s", "x")])
    t, (s, x) = simulate(built, 0.25, 1, "s", "x", solver=solver)
    assert t.tolist() == [0, 0.25, pytest.approx(0.37, abs=1e-15), 0.5, 0.75, 1]
    assert s.tolist() == [0, 0, 1, 1, 1, 1]
    np.testing.assert_allclose(x, np.maximum(0, t - 0.37), atol=1e-7)


def test_event_on_a_major_step_is_not_repeated():
    built = build({"s": ("step", {"at": 0.5}), "x": ("integrator", {})}, [("s", "x")])
    t, (s,) = simulate(built, 0.25, 1, "s")
    assert t.tolist() == grid(0.25, 1)
    assert s.tolist() == [0, 0, 1, 1, 1]


def test_events_without_continuous_state():
    """沒有連續狀態時也要尋找事件；兩個事件落在同一個主要時間步，依時間先後停下。"""
    built = build({"late": ("step", {"at": 0.62}), "early": ("step", {"at": 0.61})})
    t, (late, early) = simulate(built, 1, 1, "late", "early")
    assert t.tolist() == [0, pytest.approx(0.61), pytest.approx(0.62), 1]
    assert early.tolist() == [0, 1, 1, 1]
    assert late.tolist() == [0, 0, 1, 1]


def test_event_stops_on_or_after_the_crossing():
    """update 與 reset 看到的零交越值必須已經變號或為 0；三角函數涵蓋各種捨入情形。"""
    seen = []

    def update(self, t, u, xc, xd):
        value = math.sin(7 * t + 0.3)
        seen.append((t, value))
        return xd

    probe = make(
        "probe",
        (),
        outputs=lambda self, t, u, xc, xd: (0.0,),
        update=update,
        zero_crossings=lambda self, t, u, xc, xd: np.array([math.sin(7 * t + 0.3)]),
    )
    simulate(build({"p": ("probe", {})}, extra=[probe]), 1, 20)
    roots = [(k * math.pi - 0.3) / 7 for k in range(1, 45)]
    events = [(t, v) for t, v in seen if t % 1]
    np.testing.assert_allclose([t for t, _ in events], roots, atol=1e-13)
    for k, (_, value) in enumerate(events):
        assert value * (-1) ** k <= 0


def test_fixed_step_does_not_locate_events():
    t, _ = simulate(build({"b": ("ball", {})}), 0.1, 1, "b", solver="rk4")
    assert t.tolist() == pytest.approx(grid(0.1, 1))


# --- 與離散模組並存 ---


@pytest.mark.parametrize("solver", VARIABLE)
def test_sampling_instants_are_never_skipped(solver):
    """步階與彈跳的時刻都不在取樣時刻上；離散模組仍只在 0.1 與 0.25 秒的整數倍計算。"""
    log = {"a": [], "b": []}

    def outputs(self, t, u, xc, xd):
        log[self.name].append((t, float(u[0])))
        return (u[0],)

    logged = make("logged", (U,), RATE, outputs=outputs, define_sample_time=Hold.define_sample_time)
    built = build(
        {
            "ball": ("ball", {}),
            "a": ("logged", {"period": 0.1}),
            "b": ("logged", {"period": 0.25}),
        },
        [("ball", "a"), ("ball", "b")],
        [logged],
    )
    t, (a,) = simulate(built, 0.05, 2, "a", solver=solver)
    assert [s for s, _ in log["a"]] == [k / 10 for k in range(21)]
    assert [s for s, _ in log["b"]] == [k / 4 for k in range(9)]
    assert len(t) > 41
    assert set(t) >= {k / 20 for k in range(41)}
    # 事件時刻的離散輸出保持前一次取樣的值。
    held = np.searchsorted([k / 10 for k in range(21)], t, side="right") - 1
    assert a.tolist() == [log["a"][k][1] for k in held]


def test_discrete_blocks_do_not_update_or_retune_at_events():
    """計數器每 0.5 秒加 1；0.6 與 0.7 秒的事件，以及在事件時刻調整參數，都不影響它。"""
    counter = make(
        "counter",
        (),
        (number("k", 1.0, tunable=True),),
        SampleTime.discrete(0.5),
        initialize=lambda self, context: BlockState(discrete=[0.0]),
        outputs=lambda self, t, u, xc, xd: (self.params["k"] * xd[0],),
        update=lambda self, t, u, xc, xd: xd + 1,
    )
    plan, ids = build(
        {"c": ("counter", {}), "s": ("step", {"at": 0.6}), "r": ("step", {"at": 0.7})},
        extra=[counter],
    )
    rows = []

    def record(sim):
        rows.append((round(sim.time, 9), float(sim.signals[0])))
        if sim.time == pytest.approx(0.6):
            sim.tune(ids["c"], {"k": 10.0})
            assert sim.signals[0] == 1

    with Simulation(plan, 0.5, "rk45") as sim:
        sim.run(1.5, record)
    assert rows == [(0, 0), (0.5, 1), (0.6, 1), (0.7, 1), (1, 20), (1.5, 30)]


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("seed", range(3))
def test_sampled_feedback_matches_exact_discretization(seed, solver):
    """x' = A x + K hold(x)，每 0.1 秒取樣；取樣之間的精確解由擴增矩陣的指數求得。"""
    rng = np.random.default_rng(seed)
    a, k, x0 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3)), rng.normal(size=3)
    add = make(
        "add",
        (PortSpec("u", "甲", shape=None), PortSpec("b", "乙", shape=None)),
        (),
        SampleTime.inherited(),
        outputs=lambda self, t, u, xc, xd: (u[0] + u[1],),
    )
    registry = BlockRegistry()
    registry.register([*BLOCKS, add], "測試")
    model = Model(registry)
    x = model.add("test.integrator", "x", {"initial": x0})
    hold = model.add("test.hold", "h")
    free, held = model.add("test.matrix", "a", {"a": a}), model.add("test.matrix", "k", {"a": k})
    total = model.add("test.add", "s")
    model.connect((x, "y"), (free, "u"))
    model.connect((x, "y"), (hold, "u"))
    model.connect((hold, "y"), (held, "u"))
    model.connect((free, "y"), (total, "u"))
    model.connect((held, "y"), (total, "b"))
    model.connect((total, "y"), (x, "u"))
    built = compile_model(model), {"x": x}
    t, (values,) = simulate(built, 0.1, 2, "x", solver=solver, rtol=1e-9, atol=1e-12)
    m = expm(0.1 * np.block([[a, k], [np.zeros((3, 6))]]))
    exact = np.array([np.linalg.matrix_power(m[:3, :3] + m[:3, 3:], i) @ x0 for i in range(len(t))])
    np.testing.assert_allclose(values, exact, atol=1e-6 * np.abs(exact).max())


# --- 執行控制 ---


def test_advance_time_and_tuning_at_an_event():
    plan, ids = build(
        {"s": ("step", {"at": 0.37}), "k": ("gain", {}), "x": ("integrator", {})},
        [("s", "k"), ("k", "x")],
    )
    with Simulation(plan, 1, "rk45") as sim:
        sim.start()
        sim.advance()
        assert sim.time == pytest.approx(0.37)
        sim.tune(ids["k"], {"k": 3.0})
        assert (sim.time, sim.signals[1]) == (pytest.approx(0.37), 3.0)
        sim.advance()
        assert sim.time == 1
        assert sim.signals[2] == pytest.approx(3 * 0.63, abs=1e-6)
        sim.start()  # 重新開始時清除事件的紀錄
        assert sim.time == 0
        sim.advance()
        assert sim.time == pytest.approx(0.37)


@pytest.mark.parametrize("solver", VARIABLE)
def test_running_in_parts_gives_the_same_result(solver):
    built = build({"b": ("ball", {})})
    t, (y,) = simulate(built, 0.1, 2, "b", solver=solver)
    times, heights = [], []

    def record(sim):
        times.append(sim.time)
        heights.append(sim.signals[0])

    with Simulation(built[0], 0.1, solver) as sim:
        for stop in (0.5, 0.6, 2):
            sim.run(stop, record)
    assert (times, heights) == (t.tolist(), y.tolist())


# --- 錯誤 ---


@pytest.mark.parametrize(
    "options",
    [{"rtol": 0}, {"rtol": 1}, {"rtol": math.nan}, {"atol": 0}, {"atol": -1}, {"atol": math.inf}],
)
def test_bad_tolerances(options):
    with pytest.raises(SimulationError, match="容許誤差"):
        Simulation(build({"t": ("time", {})})[0], 1, "rk45", **options)


Square = make(
    "square",
    (U,),
    (),
    SampleTime.inherited(),
    outputs=lambda self, t, u, xc, xd: (u[0] * u[0],),
)


@pytest.mark.parametrize("solver", VARIABLE)
def test_finite_escape_time_is_reported(solver):
    """x' = x²，x(0) = 1，在 t = 1 趨近無限大。"""
    built = build(
        {"水位": ("integrator", {"initial": 1.0}), "平方": ("square", {})},
        [("水位", "平方"), ("平方", "水位")],
        [Square],
    )
    with pytest.raises(DivergenceError, match=r"計算到 (1|0\.99\d*|1\.0\d*) 秒") as caught:
        simulate(built, 2, 2, solver=solver)
    assert caught.value.block == "水位"


@pytest.mark.parametrize("solver", VARIABLE)
@pytest.mark.parametrize("start", [0, 0.5])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_undefined_derivative_is_reported(solver, start, value):
    broken = make("broken", (), outputs=lambda self, t, u, xc, xd: (value if t >= start else 1.0,))
    built = build({"壞": ("broken", {}), "x": ("integrator", {})}, [("壞", "x")], [broken])
    text = "計算到 0 秒時，狀態的微分" if start == 0 else "計算到 0.5"
    with pytest.raises(DivergenceError, match=text) as caught:
        simulate(built, 1, 1, solver=solver)
    assert caught.value.block == "x"


@pytest.mark.parametrize("solver", VARIABLE)
def test_block_exception_is_not_mistaken_for_divergence(solver):
    def outputs(self, t, u, xc, xd):
        if t > 0.5:
            raise ValueError("壞掉")
        return (1.0,)

    broken = make("broken", (), outputs=outputs)
    built = build({"壞": ("broken", {}), "x": ("integrator", {})}, [("壞", "x")], [broken])
    with pytest.raises(ValueError, match="壞掉") as caught:
        simulate(built, 1, 1, solver=solver)
    assert "發生在模組「壞」" in caught.value.__notes__


def test_chattering_is_stopped(monkeypatch):
    """上下限相同的開關沒有遲滯，會在 0.5 附近無止盡地切換。"""
    monkeypatch.setattr(simulation, "MAX_EVENTS", 50)
    built = build(
        {"x": ("lag", {}), "開關": ("relay", {"lower": 0.5, "upper": 0.5})},
        [("x", "開關"), ("開關", "x")],
    )
    with pytest.raises(SimulationError, match="切換超過 50 次") as caught:
        simulate(built, 1, 2)
    assert caught.value.block == "開關"
    assert "遲滯" in caught.value.fix


@pytest.mark.parametrize(
    ("crossings", "text"),
    [
        (lambda self, t, u, xc, xd: 1.0, "應為一維"),
        (lambda self, t, u, xc, xd: np.ones(2 if t > 0.5 else 1), "個數在執行中由 1 變成 2"),
    ],
)
def test_bad_zero_crossings_are_named(crossings, text):
    bad = make("bad", (), outputs=lambda self, t, u, xc, xd: (0.0,), zero_crossings=crossings)
    with pytest.raises(SpecError, match=text) as caught:
        simulate(build({"壞": ("bad", {})}, extra=[bad]), 1, 1)
    assert caught.value.block == "壞"
