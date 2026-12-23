"""離散模組與多取樣率的執行。模組只供測試；參考值由有理數時刻或獨立的矩陣運算求得。"""

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm

from labcontrol.core.block import Block, BlockState
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation, SimulationError

U = PortSpec("u", "輸入", shape=None)
STATE_U = PortSpec("u", "輸入", shape=None, feedthrough=False)
Y = PortSpec("y", "輸出", shape=None)
RATE = (
    ParamSpec("period", "週期", "0.1", ParamKind.TEXT),
    ParamSpec("offset", "偏移", "0", ParamKind.TEXT),
)


def array(name, default):
    return ParamSpec(name, name, default, ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True)


def make(type_id, inputs, params=(), sample_time=None, outputs=(Y,), /, **methods):
    """``sample_time`` 為 None 時由參數 ``period`` 與 ``offset`` 決定。"""
    if sample_time is None:
        params = (*RATE, *params)
        methods["define_sample_time"] = lambda self: SampleTime.discrete(
            self.params["period"], self.params["offset"]
        )
    spec = BlockSpec(
        f"test.{type_id}", type_id, "測試", "測試用", inputs, outputs, params,
        sample_time or SampleTime.inherited(),
    )  # fmt: skip
    return type(type_id, (Block,), {"spec": spec, **methods})


Time = make(
    "time", (), (), SampleTime.continuous(), outputs=lambda self, t, u, xc, xd: (np.float64(t),)
)
Const = make(
    "const", (), (array("value", 1.0),), SampleTime.constant(),
    output_shapes=lambda self, shapes: (self.params["value"].shape,),
    outputs=lambda self, t, u, xc, xd: (self.params["value"],),
)  # fmt: skip
Gain = make(
    "gain", (U,), (array("k", 1.0),), SampleTime.inherited(),
    outputs=lambda self, t, u, xc, xd: (self.params["k"] @ u[0] if u[0].ndim else
                                        self.params["k"] * u[0],),
)  # fmt: skip
Add = make(
    "add", (PortSpec("a", "甲", shape=None), PortSpec("b", "乙", shape=None)), (),
    SampleTime.inherited(), outputs=lambda self, t, u, xc, xd: (u[0] + u[1],),
)  # fmt: skip
Integrator = make(
    "integrator", (STATE_U,), (array("initial", 0.0),), SampleTime.continuous(),
    output_shapes=lambda self, shapes: (self.params["initial"].shape,),
    initialize=lambda self, context: BlockState(self.params["initial"].reshape(-1)),
    outputs=lambda self, t, u, xc, xd: (xc.reshape(self.params["initial"].shape),),
    derivatives=lambda self, t, u, xc, xd: np.reshape(u[0], -1),
)  # fmt: skip
Hold = make("hold", (U,), outputs=lambda self, t, u, xc, xd: (u[0],))
Delay = make(
    "delay", (STATE_U,), (array("initial", 0.0),),
    output_shapes=lambda self, shapes: (self.params["initial"].shape,),
    initialize=lambda self, context: BlockState(discrete=self.params["initial"].reshape(-1)),
    outputs=lambda self, t, u, xc, xd: (xd.reshape(self.params["initial"].shape),),
    update=lambda self, t, u, xc, xd: np.reshape(u[0], -1),
)  # fmt: skip
Counter = make(
    "counter", (),
    initialize=lambda self, context: BlockState(discrete=[0.0]),
    outputs=lambda self, t, u, xc, xd: (xd[0],),
    update=lambda self, t, u, xc, xd: xd + 1,
)  # fmt: skip
BLOCKS = [Time, Const, Gain, Add, Integrator, Hold, Delay, Counter]


def build(nodes, links, extra=()):
    registry = BlockRegistry()
    registry.register([*BLOCKS, *extra], "測試")
    model = Model(registry)
    ids = {name: model.add(f"test.{t}", name, params) for name, (t, params) in nodes.items()}
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return compile_model(model), ids


def simulate(plan, ids, step, stop, *names, solver="rk4"):
    """回傳每個主要時間步的時刻與指定模組的輸出。"""
    position = {s.ref.block_id: i for i, s in enumerate(plan.signals)}
    times, rows = [], []

    def record(sim):
        times.append(sim.time)
        rows.append([sim.signals[position[ids[n]]] for n in names])

    with Simulation(plan, step, solver) as sim:
        sim.run(stop, record)
    return np.array(times), [np.array(c) for c in zip(*rows, strict=True)]


def instants(period, offset, stop):
    """不經過引擎，直接以有理數列出取樣時刻。"""
    period, offset, stop = Fraction(period), Fraction(offset), Fraction(stop)
    return [offset + k * period for k in range(math.floor((stop - offset) / period) + 1)]


def logger(log):
    """記錄 outputs 與 update 被呼叫的時刻。"""

    def outputs(self, t, u, xc, xd):
        log.append((self.name, "輸出", t))
        return (0.0,)

    def update(self, t, u, xc, xd):
        log.append((self.name, "更新", t))
        return xd

    return make("logger", (), outputs=outputs, update=update)


# --- 觸發時刻 ---


@pytest.mark.parametrize("solver", ["euler", "rk4"])
def test_two_rates_fire_at_exact_times(solver):
    """0.1 s 與 0.25 s 並存；另有連續狀態，確認求解器的中間試算不會觸發離散模組。"""
    log = []
    plan, _ = build(
        {
            "快": ("logger", {"period": "0.1"}),
            "慢": ("logger", {"period": "0.25"}),
            "積分": ("integrator", {}),
        },
        [("快", "積分", "u")],
        [logger(log)],
    )
    with Simulation(plan, "0.05", solver) as sim:
        sim.run(100)
    for name, period in (("快", "0.1"), ("慢", "0.25")):
        expected = [float(t) for t in instants(period, 0, 100)]
        assert [t for n, what, t in log if (n, what) == (name, "輸出")] == expected
        # 最後一個時刻只計算輸出，接續執行時才更新。
        assert [t for n, what, t in log if (n, what) == (name, "更新")] == expected[:-1]


@pytest.mark.parametrize("seed", range(20))
def test_random_rates_and_offsets(seed):
    rng = np.random.default_rng(seed)
    step = Fraction(int(rng.integers(1, 8)), int(rng.choice([7, 100, 1000])))
    log, nodes, expected = [], {}, {}
    for i in range(4):
        period = step * int(rng.integers(1, 13))
        offset = step * int(rng.integers(0, period / step))
        nodes[f"m{i}"] = ("logger", {"period": str(period), "offset": str(offset)})
        expected[f"m{i}"] = [float(t) for t in instants(period, offset, step * 60)]
    plan, _ = build(nodes, [], [logger(log)])
    with Simulation(plan, step) as sim:
        # 分段執行不可漏掉或重複取樣時刻。
        for count in (13, 13, 40, 60):
            sim.run(step * count)
    for name, (_, params) in nodes.items():
        fired = [t for n, what, t in log if (n, what) == (name, "輸出")]
        if params["offset"] != "0":
            assert fired.pop(0) == 0.0  # 第一個取樣時刻之前的輸出
        assert fired == expected[name]
        updates = [t for n, what, t in log if (n, what) == (name, "更新")]
        assert updates == [t for t in expected[name] if t < float(step * 60)]


def test_long_run_does_not_drift():
    """三萬步的時刻都是最接近的浮點數；逐步累加 0.1 會偏離約 1.6e-9 秒。"""
    plan, ids = build(
        {
            "快": ("counter", {"period": "0.1"}),
            "慢": ("counter", {"period": "0.3", "offset": "0.2"}),
            "t": ("time", {}),
            "取樣": ("hold", {"period": "0.3", "offset": "0.2"}),
        },
        [("t", "取樣", "u")],
    )
    n = 30_000
    t, (fast, slow, held) = simulate(plan, ids, "0.1", n // 10, "快", "慢", "取樣")
    k = np.arange(n + 1)
    assert t.tolist() == [float(Fraction(int(i), 10)) for i in k]
    assert fast.tolist() == k.tolist()
    index = (k - 2) // 3  # 最近一次慢速取樣的序號，-1 表示尚未取樣
    assert slow.tolist() == np.maximum(index, 0).tolist()
    assert held.tolist() == [float(Fraction(3 * int(i) + 2, 10)) if i >= 0 else 0.0 for i in index]


# --- 更新順序與保持 ---


@pytest.mark.parametrize("names", ["ab", "ba"])
def test_connected_discrete_blocks_update_together(names):
    """兩個延遲互接時每個週期交換數值，與加入順序無關。"""
    initial = {"a": 1.0, "b": 2.0}
    plan, ids = build(
        {n: ("delay", {"period": "0.2", "initial": initial[n]}) for n in names},
        [("a", "b", "u"), ("b", "a", "u")],
    )
    _, (a, b) = simulate(plan, ids, "0.1", "0.7", "a", "b")
    assert a.tolist() == [1, 1, 2, 2, 1, 1, 2, 2]
    assert b.tolist() == [2, 2, 1, 1, 2, 2, 1, 1]


def test_delay_chain_shifts_by_whole_periods():
    plan, ids = build(
        {
            "t": ("time", {}),
            "d1": ("delay", {"period": "0.2", "initial": -1.0}),
            "d2": ("delay", {"period": "0.2", "initial": -2.0}),
        },
        [("t", "d1", "u"), ("d1", "d2", "u")],
    )
    _, (d1, d2) = simulate(plan, ids, "0.1", "0.9", "d1", "d2")
    assert d1.tolist() == [-1, -1, 0, 0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6]
    assert d2.tolist() == [-2, -2, -1, -1, 0, 0, 0.2, 0.2, 0.4, 0.4]


def test_rate_transitions():
    """慢速取樣快速計數、再由快速取樣慢速；同一時刻使用當時剛算好的值。"""
    plan, ids = build(
        {
            "快取慢": ("hold", {"period": "0.1"}),
            "慢": ("hold", {"period": "0.25"}),
            "快": ("counter", {"period": "0.1"}),
        },
        [("快", "慢", "u"), ("慢", "快取慢", "u")],
    )
    _, (slow, back) = simulate(plan, ids, "0.05", "0.6", "慢", "快取慢")
    # 慢速在 0、0.25、0.5 取到 0、2、5；快速在 0.3、0.5 看到。
    assert slow.tolist() == [0] * 5 + [2] * 5 + [5] * 3
    assert back.tolist() == [0] * 6 + [2] * 4 + [5] * 3


def test_inherited_block_runs_at_the_merged_rate():
    log = []
    watch = make(
        "watch", (PortSpec("a", "甲"), PortSpec("b", "乙")), (), SampleTime.inherited(),
        outputs=lambda self, t, u, xc, xd: log.append(t) or (u[0] + u[1],),
    )  # fmt: skip
    plan, ids = build(
        {
            "a": ("counter", {"period": "0.2"}),
            "b": ("counter", {"period": "0.4"}),
            "s": ("watch", {}),
        },
        [("a", "s", "a"), ("b", "s", "b")],
        [watch],
    )
    _, (y,) = simulate(plan, ids, "0.1", 1, "s")
    assert log == [0, 0.2, 0.4, 0.6, 0.8, 1]
    assert y.tolist() == [0, 0, 1, 1, 3, 3, 4, 4, 6, 6, 7]


def test_sampling_sees_the_value_before_a_state_jump():
    """連續狀態在取樣時刻跳變時，離散模組取到的是該時刻被記錄的值（跳變前）。"""
    ramp = make(
        "ramp", (), (), SampleTime.continuous(),
        initialize=lambda self, context: BlockState([0.0]),
        outputs=lambda self, t, u, xc, xd: (xc[0],),
        derivatives=lambda self, t, u, xc, xd: np.ones(1),
        reset=lambda self, t, u, xc, xd: np.zeros(1) if xc[0] >= 1 else xc,
    )  # fmt: skip
    plan, ids = build(
        {"r": ("ramp", {}), "h": ("hold", {"period": "1"})},
        [("r", "h", "u")],
        [ramp],
    )
    _, (r, h) = simulate(plan, ids, "0.5", 3, "r", "h")
    assert r.tolist() == [0, 0.5, 1, 0.5, 1, 0.5, 1]
    assert h.tolist() == [0, 0, 1, 1, 1, 1, 1]


# --- 與連續受控體並存 ---


@pytest.mark.parametrize("seed", range(5))
def test_sampled_state_feedback_matches_exact_discretization(seed):
    """連續受控體 x' = Ax + w，w 由離散模組每 0.1 s 取樣後保持。

    取樣點的精確解為 x[k+1] = (Φ + ΓK) x[k]，Φ、Γ 由矩陣指數求得。
    """
    rng = np.random.default_rng(seed)
    a, k = rng.normal(size=(2, 3, 3))
    x0 = rng.normal(size=3)
    plan, ids = build(
        {
            "x": ("integrator", {"initial": x0}),
            "A": ("gain", {"k": a}),
            "取樣": ("hold", {"period": "0.1"}),
            "K": ("gain", {"k": k}),
            "和": ("add", {}),
        },
        [("x", "A", "u"), ("x", "取樣", "u"), ("取樣", "K", "u"),
         ("A", "和", "a"), ("K", "和", "b"), ("和", "x", "u")],
    )  # fmt: skip
    assert {s.block.name: s.sample_time.mode for s in plan.steps}["K"] == "discrete"
    _, (x,) = simulate(plan, ids, "0.005", 2, "x")
    block = expm(0.1 * np.block([[a, np.eye(3)], [np.zeros((3, 6))]]))
    transition = block[:3, :3] + block[:3, 3:] @ k
    expected = [np.linalg.matrix_power(transition, n) @ x0 for n in range(21)]
    # RK4 的相對誤差量級為 (|A|h)^4·t/120，約 1e-9；保守取 1e-7。
    np.testing.assert_allclose(x[::20], expected, rtol=1e-7, atol=1e-7 * np.abs(expected).max())


def test_held_input_keeps_full_solver_order():
    """離散輸出在步長終點才改變；若求解器提前用到新值，積分結果會有一階誤差。"""
    plan, ids = build(
        {"n": ("counter", {"period": "0.1"}), "x": ("integrator", {})}, [("n", "x", "u")]
    )
    _, (x,) = simulate(plan, ids, "0.1", 1, "x")
    np.testing.assert_allclose(x, [0.1 * n * (n - 1) / 2 for n in range(11)], atol=1e-14)


# --- 第一個取樣時刻之前 ---


def test_output_before_first_sample():
    """開始時計算一次輸出：有初始狀態的用初始狀態，直接饋通的用時刻 0 的輸入；狀態不更新。"""
    plan, ids = build(
        {
            "c": ("const", {"value": 5.0}),
            "延遲": ("delay", {"period": "0.3", "offset": "0.2", "initial": 7.0}),
            "保持": ("hold", {"period": "0.3", "offset": "0.2"}),
        },
        [("c", "延遲", "u"), ("c", "保持", "u")],
    )
    _, (delay, hold) = simulate(plan, ids, "0.1", "0.6", "延遲", "保持")
    assert delay.tolist() == [7, 7, 7, 7, 7, 5, 5]
    assert hold.tolist() == [5] * 7


def test_enum_output_is_valid_before_first_sample():
    """列舉不一定有 0，因此不能以 0 代替尚未取樣的輸出。"""
    mode = EnumSpec("模式", {1: "手動", 2: "自動"})
    source = make(
        "mode", (), (), None, (PortSpec("y", "模式", SignalKind.ENUM, enum=mode),),
        outputs=lambda self, t, u, xc, xd: (1,),
    )  # fmt: skip
    plan, ids = build({"m": ("mode", {"offset": "0.05"})}, [], [source])
    _, (y,) = simulate(plan, ids, "0.05", "0.1", "m")
    assert y.tolist() == [1, 1, 1]


# --- 調整參數 ---


def test_tuning_waits_for_the_next_sample():
    plan, ids = build(
        {
            "c": ("const", {"value": 1.0}),
            "取樣": ("hold", {"period": "0.2"}),
            "k": ("gain", {"k": 1.0}),
        },
        [("c", "取樣", "u"), ("取樣", "k", "u")],
    )
    position = {s.ref.block_id: i for i, s in enumerate(plan.signals)}

    def value(name):
        return float(sim.signals[position[ids[name]]])

    with Simulation(plan, "0.1") as sim:
        sim.run("0.1")
        sim.tune(ids["c"], {"value": 3.0})
        sim.tune(ids["k"], {"k": 10.0})
        assert (value("c"), value("取樣"), value("k")) == (3, 1, 1)
        sim.advance()
        assert (value("取樣"), value("k")) == (3, 30)
        # 正好在取樣時刻調整則立即生效。
        sim.tune(ids["c"], {"value": 4.0})
        assert (value("取樣"), value("k")) == (4, 40)


def test_tuning_does_not_update_discrete_state():
    plan, ids = build(
        {"n": ("counter", {"period": "0.1"}), "k": ("gain", {"k": 1.0})}, [("n", "k", "u")]
    )
    with Simulation(plan, "0.1") as sim:
        for n in range(5):
            sim.run(Fraction(n, 10))
            for k in (2.0, 3.0):
                sim.tune(ids["k"], {"k": k})
            assert [float(x) for x in sim.signals] == [n, 3 * n]


# --- 步長與取樣時間 ---


@pytest.mark.parametrize(
    ("rates", "step", "text", "suggested"),
    [
        ([("0.1", "0"), ("0.25", "0")], "0.1", "取樣週期 0.25 秒不是步長 0.1 秒", "0.05"),
        ([("0.1", "0.03")], "0.02", "取樣偏移 0.03 秒", "0.01"),
        ([("0.1", "0.03")], "0.04", "取樣週期 0.1 秒與取樣偏移 0.03 秒", "0.01"),
        ([("0.01", "0")], "0.1", "取樣週期 0.01 秒", "0.01"),
        ([("1/3", "0")], "0.1", "取樣週期 1/3 秒", "1/12"),
    ],
)
def test_step_must_divide_sample_times(rates, step, text, suggested):
    plan, _ = build(
        {f"m{i}": ("counter", {"period": p, "offset": o}) for i, (p, o) in enumerate(rates)}, []
    )
    with pytest.raises(SimulationError, match=text) as caught:
        Simulation(plan, step)
    assert caught.value.block == f"m{len(rates) - 1}"
    assert f"步長改為 {suggested} 秒" in caught.value.fix
    assert Fraction(suggested) <= Fraction(step)
    Simulation(plan, suggested).run(Fraction(suggested) * 3)  # 建議值確實可用
