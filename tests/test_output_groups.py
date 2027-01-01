"""依個別的輸出判斷直接饋通（``Block.define_dependencies``）。模組只供測試。

一個模組同時往前傳轉速、往回傳力矩時，結果須和拆成兩個模組相同，並和解析解或 SciPy 比對。
"""

import random

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from test_controller_code import PID_BASE, needs_compiler
from test_lockstep import compare

from labcontrol.apps.controller_code import ControllerCodeError, generate_controller
from labcontrol.apps.lockstep import Lockstep
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamSpec,
    PortSpec,
    SampleTime,
    SpecError,
)
from labcontrol.engine.compiler import CompileError, compile_model, structure_problems
from labcontrol.engine.linearization import LinearizationError, equilibrium, linearize
from labcontrol.engine.simulation import DivergenceError, Simulation

CONTINUOUS, INHERITED = SampleTime.continuous(), SampleTime.inherited()
SOLVERS = ("euler", "rk4", "rk45", "dop853", "radau")


def real(name, value, tunable=True):
    return ParamSpec(name, name, value, tunable=tunable)


def make(type_id, inputs, outputs, params=(), sample_time=INHERITED, /, **methods):
    spec = BlockSpec(
        f"test.{type_id}", type_id, "測試", "測試用", inputs, outputs, params, sample_time
    )
    return type(type_id, (Block,), {"spec": spec, **methods})


def port(name, **options):
    return PortSpec(name, name, **options)


def none_or(value, function):
    return None if value is None else function(value)


def limited(torque, limit):
    return min(max(torque, -limit), limit)


FORWARD = {"w2": ("w1",), "t1": ("t2",)}
RATIO, LIMIT = real("n", 4.0), real("limit", 1e9)

Gear = make(
    "gear",
    (port("w1"), port("t2")),
    (port("w2"), port("t1")),
    (RATIO, LIMIT),
    define_dependencies=lambda self: FORWARD,
    outputs=lambda self, t, u, xc, xd: (
        none_or(u[0], lambda w: w / self.params["n"]),
        none_or(u[1], lambda x: limited(x, self.params["limit"]) / self.params["n"]),
    ),
    zero_crossings=lambda self, t, u, xc, xd: np.array([abs(u[1]) - self.params["limit"]]),
)
# 相同的計算拆成兩個模組，不使用新的功能，用來比對。
Speed = make(
    "speed",
    (port("w1"),),
    (port("w2"),),
    (RATIO,),
    outputs=lambda self, t, u, xc, xd: (u[0] / self.params["n"],),
)
Torque = make(
    "torque",
    (port("t2"),),
    (port("t1"),),
    (RATIO, LIMIT),
    outputs=lambda self, t, u, xc, xd: (limited(u[0], self.params["limit"]) / self.params["n"],),
    zero_crossings=lambda self, t, u, xc, xd: np.array([abs(u[0]) - self.params["limit"]]),
)
# 慣量：轉速只由狀態決定，加速度在同一時刻受力矩影響。
Inertia = make(
    "inertia",
    (port("drive"), port("load")),
    (port("w"), port("a")),
    (real("j", 0.5), real("w0", 0.0, False)),
    CONTINUOUS,
    define_dependencies=lambda self: {"w": (), "a": ("drive", "load")},
    initialize=lambda self, context: BlockState([self.params["w0"]]),
    outputs=lambda self, t, u, xc, xd: (
        xc[0],
        None if u[0] is None else (u[0] - u[1]) / self.params["j"],
    ),
    derivatives=lambda self, t, u, xc, xd: np.array([(u[0] - u[1]) / self.params["j"]]),
)


class Counting(Block):
    """兩個方向各記住前一次的值，用來確認狀態每次取樣只更新一次。"""

    spec = BlockSpec(
        "test.counting",
        "計次",
        "測試",
        "測試用",
        (port("a"), port("b")),
        (port("x"), port("y")),
        (real("period", 0.1, False),),
    )

    def define_sample_time(self):
        return SampleTime.discrete(self.params["period"])

    def define_dependencies(self):
        return {"x": ("a",), "y": ("b",)}

    def initialize(self, context):
        return BlockState(discrete=[0.0])

    def outputs(self, t, u, xc, xd):
        return none_or(u[0], lambda a: a + xd[0]), none_or(u[1], lambda b: b + xd[0])

    def update(self, t, u, xc, xd):
        return xd + 1


ALL = [Gear, Speed, Torque, Inertia, Counting]


@pytest.fixture(scope="module")
def library():
    registry = load_library()
    registry.register(ALL, "測試")
    return registry


def add(model, type_id, name, **params):
    prefix = "labcontrol." if "." in type_id else "test."
    return model.add(prefix + type_id, name, params or None)


def drive_train(library, split, **options):
    """固定的力矩經齒輪帶動阻尼：J·w' = T − b·w/n²。"""
    model = Model(library)
    limit = options.get("limit", 1e9)
    source = add(model, "sources.constant", "驅動", value=3.0)
    motor = add(model, "inertia", "馬達", j=0.5, w0=options.get("w0", 0.0))
    if split:
        speed, torque = add(model, "speed", "轉速"), add(model, "torque", "力矩", limit=limit)
    else:
        speed = torque = add(model, "gear", "齒輪", limit=limit)
    damper = add(model, "math.gain", "阻尼", gain=8.0)
    model.connect((source, "y"), (motor, "drive"))
    model.connect((motor, "w"), (speed, "w1"))
    model.connect((speed, "w2"), (damper, "u"))
    model.connect((damper, "y"), (torque, "t2"))
    model.connect((torque, "t1"), (motor, "load"))
    return model, {"motor": motor, "speed": speed, "torque": torque, "damper": damper}


def trace(model, wanted, stop=2.0, step=0.01, solver="rk4", act=None):
    """每個主要時間步的時刻與 ``wanted`` 的訊號。``act`` 在每一步之後呼叫。"""
    plan = compile_model(model)
    place = {s.ref: i for i, s in enumerate(plan.signals)}
    rows = []

    def note(simulation):
        rows.append([simulation.time, *(simulation.signals[place[ref]] for ref in wanted)])
        if act is not None:
            act(simulation)

    with Simulation(plan, step, solver) as simulation:
        simulation.run(stop, note)
    return np.array(rows)


def signals_of(ids):
    return [
        (ids["motor"], "w"),
        (ids["motor"], "a"),
        (ids["speed"], "w2"),
        (ids["damper"], "y"),
        (ids["torque"], "t1"),
    ]


# --- 宣告 ---


@pytest.mark.parametrize(
    "declared, reason",
    [
        ({"w2": ("w1", "t2")}, "和輸出埠「w2、t1」不同"),
        ({**FORWARD, "z": ()}, "和輸出埠「w2、t1」不同"),
        ({"w2": ("w1",), "t1": ("tt",)}, "列出「tt」"),
        ({"w2": ("w1",), "t1": ("still",)}, "列出「still」"),
        ({"w2": ("w1",), "t1": ()}, "沒有任何輸出使用輸入「t2」"),
        ({"w2": "w1", "t1": ("t2",)}, "是文字"),
    ],
)
def test_wrong_declarations_are_explained(declared, reason):
    kind = make(
        "wrong",
        (port("w1"), port("t2"), port("still", feedthrough=False)),
        (port("w2"), port("t1")),
        define_dependencies=lambda self: declared,
    )
    with pytest.raises(SpecError) as caught:
        kind("甲")
    assert reason in str(caught.value) and caught.value.block == "甲" and caught.value.fix


def test_groups_follow_the_ports(library):
    assert [(g.outputs, g.inputs) for g in Gear("甲").output_groups] == [((0,), (0,)), ((1,), (1,))]
    assert [(g.outputs, g.inputs) for g in Inertia("甲").output_groups] == [
        ((0,), ()),
        ((1,), (0, 1)),
    ]
    same = make(
        "same",
        (port("a"), port("b")),
        (port("x"), port("y")),
        define_dependencies=lambda self: {"x": ("b", "a"), "y": ("a", "b")},
    )
    assert [(g.outputs, g.inputs) for g in same("甲").output_groups] == [((0, 1), (0, 1))]
    # 以預設參數建立時，只有傳動元件、滑塊曲柄、H 橋、水槽與 IMU 分組；它們不能轉成控制器程式。
    grouped = {k.spec.type_id for k in load_library() if len(k(k.spec.label).output_groups) > 1}
    names = ("gear", "belt", "rack", "screw", "slider_crank")
    others = {
        "labcontrol.electrical.h_bridge",
        "labcontrol.fluid.tank",
        "labcontrol.sensors.imu",
    }
    assert grouped == {*others, *(f"labcontrol.mechanical.{x}" for x in names)}


# --- 編譯 ---


def test_order_calculates_each_direction_when_its_input_is_ready(library):
    model, ids = drive_train(library, False)
    plan = compile_model(model)
    order = [(plan.steps[i].block.name, k) for i, k in plan.order]
    assert order == [
        ("驅動", 0),
        ("馬達", 0),
        ("齒輪", 0),
        ("阻尼", 0),
        ("齒輪", 1),
        ("馬達", 1),
    ]
    assert [s.block.name for s in plan.steps] == ["驅動", "馬達", "齒輪", "阻尼"]


def test_real_loop_through_both_directions_lists_the_whole_path(library):
    """轉速 → 阻尼 → 力矩 → 倍率 → 轉速，中間沒有狀態，經過齒輪兩次。"""
    model = Model(library)
    gear = add(model, "gear", "齒輪")
    damper = add(model, "math.gain", "阻尼")
    back = add(model, "math.gain", "倍率")
    model.connect((gear, "w2"), (damper, "u"))
    model.connect((damper, "y"), (gear, "t2"))
    model.connect((gear, "t1"), (back, "u"))
    model.connect((back, "y"), (gear, "w1"))
    with pytest.raises(CompileError) as caught:
        compile_model(model)
    (problem,) = caught.value.problems
    links = [((a.block_id, a.port), (b.block_id, b.port)) for a, b in problem.error.path]
    assert links == [
        ((gear, "w2"), (damper, "u")),
        ((damper, "y"), (gear, "t2")),
        ((gear, "t1"), (back, "u")),
        ((back, "y"), (gear, "w1")),
    ]
    assert "還有其他代數迴路" not in str(problem.error)


def test_loop_in_one_direction_names_only_that_direction(library):
    model = Model(library)
    gear, gain = add(model, "gear", "齒輪"), add(model, "math.gain", "倍率")
    zero = add(model, "sources.constant", "零", value=0.0)
    model.connect((gear, "w2"), (gain, "u"))
    model.connect((gain, "y"), (gear, "w1"))
    model.connect((zero, "y"), (gear, "t2"))
    with pytest.raises(CompileError) as caught:
        compile_model(model)
    (problem,) = caught.value.problems
    assert [(a.port, b.port) for a, b in problem.error.path] == [("w2", "u"), ("y", "w1")]


def test_output_connected_to_the_other_direction_is_not_a_loop(library):
    model = Model(library)
    gear = add(model, "gear", "齒輪", n=2.0)
    source = add(model, "sources.constant", "來源", value=8.0)
    model.connect((source, "y"), (gear, "w1"))
    model.connect((gear, "w2"), (gear, "t2"))
    assert trace(model, [(gear, "w2"), (gear, "t1")], stop=0.01)[-1, 1:].tolist() == [4.0, 2.0]


def random_kind(rng, number):
    """隨機的埠與宣告；約一半的模組不宣告。"""
    inputs = tuple(port(f"u{i}", feedthrough=rng.random() < 0.7) for i in range(rng.randint(0, 3)))
    outputs = tuple(port(f"y{i}") for i in range(rng.randint(1, 3)))
    direct = [p.name for p in inputs if p.feedthrough]
    declared = None
    if rng.random() < 0.5:
        declared = {p.name: [x for x in direct if rng.random() < 0.4] for p in outputs}
        for name in direct:  # 每個直接饋通的輸入至少影響一個輸出
            if not any(name in used for used in declared.values()):
                declared[rng.choice(outputs).name].append(name)
    return make(f"random{number}", inputs, outputs, define_dependencies=lambda self: declared)


def test_random_models_match_a_direct_search():
    """每個輸出需要哪些輸出，直接由宣告列出；重複選出編號最小、來源都已算好的一組。"""
    rng = random.Random(1)
    loops = 0
    for case in range(300):
        registry = BlockRegistry()
        kinds = [random_kind(rng, i) for i in range(rng.randint(1, 7))]
        registry.register(kinds, "測試")
        model = Model(registry)
        ids = [model.add(kind.spec.type_id) for kind in kinds]
        outputs = [(x, p.name) for x in ids for p in model.node(x).block.output_ports]
        links = {}
        for x in ids:
            for p in model.node(x).block.input_ports:
                links[x, p.name] = rng.choice(outputs)
                model.connect(links[x, p.name], (x, p.name))

        # 獨立的作法：（模組、使用的輸入）相同的輸出是一組。
        groups = []
        for x in ids:
            block = model.node(x).block
            direct = [p.name for p in block.input_ports if p.feedthrough]
            declared = block.define_dependencies()
            found = {}
            for p in block.output_ports:
                used = direct if declared is None else declared[p.name]
                found.setdefault(frozenset(used), []).append((x, p.name))
            groups += [(x, used, made) for used, made in found.items()]
        needs = {ref: {links[x, u] for u in used} for x, used, made in groups for ref in made}
        ready, expected = set(), []
        while True:
            chosen = next(
                (
                    k
                    for k, (x, used, _) in enumerate(groups)
                    if k not in expected and all(links[x, u] in ready for u in used)
                ),
                None,
            )
            if chosen is None:
                break
            expected.append(chosen)
            ready.update(groups[chosen][2])

        if len(expected) == len(groups):
            plan = compile_model(model)
            order = [
                (plan.steps[i].block_id, plan.steps[i].block.output_groups[k].outputs)
                for i, k in plan.order
            ]
            names = {x: [p.name for p in model.node(x).block.output_ports] for x in ids}
            made = [[(x, names[x][n]) for n in outs] for x, outs in order]
            assert made == [groups[k][2] for k in expected], case
            continue
        loops += 1
        with pytest.raises(CompileError) as caught:
            compile_model(model)
        for problem in caught.value.problems:
            path = problem.error.path
            for (source, target), (after, _) in zip(path, path[1:] + path[:1], strict=True):
                assert links[tuple(target)] == tuple(source)
                assert tuple(source) in needs[tuple(after)]  # 這一段真的在同一時刻有影響
                assert target.block_id == after.block_id
    assert 50 < loops < 250


def test_blocks_without_outputs_are_still_scheduled(library):
    sink = make("sink", (port("u"),), (), define_dependencies=lambda self: {})
    assert [(g.outputs, g.inputs) for g in sink("甲").output_groups] == [((), (0,))]


def test_missing_ports_do_not_stop_the_check():
    """參數改變後消失的輸出埠仍有連線：回報問題，而不是無法檢查。"""
    kind = make(
        "shrinking",
        (port("u"),),
        (port("y1"), port("y2")),
        (real("count", 2.0),),
        define_outputs=lambda self: (port("y1"), port("y2"))[: int(self.params["count"])],
        define_dependencies=lambda self: {p.name: ("u",) for p in self.define_outputs()},
    )
    registry = load_library()
    registry.register([kind], "測試")
    model = Model(registry)
    block, gain = add(model, "shrinking", "縮減"), add(model, "math.gain", "倍率")
    model.connect((block, "y2"), (gain, "u"))
    model.connect((gain, "y"), (block, "u"))
    model.set_params(block, {"count": 1.0})
    assert not model.check().ok
    (problem,) = structure_problems(model)
    assert "代數迴路" in str(problem.error)


# --- 模擬 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_gear_matches_two_blocks_and_the_formula(library, solver):
    one, two = (drive_train(library, split) for split in (False, True))
    found, expected = (trace(m, signals_of(ids), solver=solver) for m, ids in (one, two))
    assert np.array_equal(found, expected)
    t = found[:, 0]
    rate = 8 / 4**2 / 0.5  # b/(n²·J)
    speed = 3.0 / 0.5 / rate * (1 - np.exp(-rate * t))
    tolerance = 0.05 if solver == "euler" else 2e-5
    assert np.abs(found[:, 1] - speed).max() < tolerance
    assert np.allclose(found[:, 2], (3.0 - 0.5 * found[:, 1]) / 0.5, atol=1e-12)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_limit_in_one_direction_matches_two_blocks_and_scipy(library, solver):
    """往回傳的力矩有上限；零交越的函數使用另一個方向的輸入。"""
    one, two = (drive_train(library, split, limit=6.0) for split in (False, True))
    found, expected = (trace(m, signals_of(ids), solver=solver) for m, ids in (one, two))
    assert np.array_equal(found, expected)

    def slope(t, w):
        return (3.0 - min(8.0 * w / 4, 6.0) / 4) / 0.5

    # 到達上限的時刻另外求出，分段積分才準確。
    def reached(t, w):
        return 2 * w[0] - 6.0

    reached.terminal = True
    first = solve_ivp(slope, (0, 2), [0.0], events=reached, rtol=1e-11, atol=1e-12)
    crossing = first.t[-1]
    assert 0.5 < crossing < 1.0
    after = found[:, 0] > crossing
    exact = 3.0 + (3.0 - 1.5) / 0.5 * (found[after, 0] - crossing)
    assert np.abs(found[after, 1] - exact).max() < (1e-3 if solver == "rk4" else 1e-5)
    if solver == "rk45":  # 變步長停在到達上限的時刻
        assert np.abs(found[:, 0] - crossing).min() < 1e-5


def test_inside_a_subsystem(library):
    model, ids = drive_train(library, False)
    expected = trace(model, signals_of(ids))
    # 齒輪與阻尼收進子系統，馬達留在外面。
    inner = Model(library)
    gear, damper = add(inner, "gear", "齒輪"), add(inner, "math.gain", "阻尼", gain=8.0)
    enter = inner.add("labcontrol.subsystem.input", "轉速")
    leave = inner.add("labcontrol.subsystem.output", "力矩")
    inner.connect((enter, "y"), (gear, "w1"))
    inner.connect((gear, "w2"), (damper, "u"))
    inner.connect((damper, "y"), (gear, "t2"))
    inner.connect((gear, "t1"), (leave, "u"))
    outer = Model(library)
    source = add(outer, "sources.constant", "驅動", value=3.0)
    motor = add(outer, "inertia", "馬達")
    system = outer.add_subsystem(inner, "傳動")
    outer.connect((source, "y"), (motor, "drive"))
    outer.connect((motor, "w"), (system, enter))
    outer.connect((system, leave), (motor, "load"))
    found = trace(outer, [(motor, "w"), (motor, "a")])
    assert np.array_equal(found, expected[:, :3])


def test_sampled_block_updates_once_and_keeps_both_outputs(library):
    model = Model(library)
    clock = add(model, "sources.clock", "時鐘")
    block = add(model, "counting", "計次")
    model.connect((clock, "y"), (block, "a"))
    model.connect((block, "x"), (block, "b"))
    rows = trace(model, [(block, "x"), (block, "y")], stop=0.5, step=0.05)
    # 第 k 次取樣：x = 0.1k + k，y = x + k；兩次取樣之間不變。
    k = np.repeat(np.arange(6), 2)[: len(rows)]
    assert np.allclose(rows[:, 1], 1.1 * k, atol=1e-12)
    assert np.allclose(rows[:, 2], 2.1 * k, atol=1e-12)


def test_tuning_matches_two_blocks(library):
    results = []
    for split in (False, True):
        model, ids = drive_train(library, split)

        def act(simulation, ids=ids):
            if simulation.step_count == 50:
                for x in {ids["speed"], ids["torque"]}:
                    simulation.tune(x, {"n": 2.0})

        results.append(trace(model, signals_of(ids), act=act))
    assert np.array_equal(*results)
    t = results[0][-1, 0] - 0.5
    start, final, rate = results[0][50, 1], 3.0 * 2**2 / 8, 8 / 2**2 / 0.5
    assert results[0][-1, 1] == pytest.approx(final + (start - final) * np.exp(-rate * t), abs=1e-6)


def test_tuning_cannot_change_the_dependencies():
    kind = make(
        "either",
        (port("a"), port("b")),
        (port("x"), port("y")),
        (real("mixed", 0.0),),
        define_dependencies=lambda self: (
            {"x": ("a", "b"), "y": ("b",)} if self.params["mixed"] else {"x": ("a",), "y": ("b",)}
        ),
    )
    block = kind("甲")
    before = block.output_groups
    with pytest.raises(ParameterError, match="直接饋通"):
        block.tune({"mixed": 1.0})
    assert block.params["mixed"] == 0.0 and block.output_groups == before


@pytest.mark.parametrize("name, expected", [("w1", [5.0, 10.0]), ("t2", [0.0, 5.0])])
def test_supplied_input_replaces_the_connection(library, name, expected):
    """轉速 20 經齒輪與阻尼傳回：20/4 = 5、5·8/4 = 10；力矩 20 只影響往回的方向。"""
    model, ids = drive_train(library, False)
    plan = compile_model(model)
    place = {s.ref: i for i, s in enumerate(plan.signals)}
    with Simulation(plan, 0.01) as simulation:
        supply = simulation.supply(ids["speed"], name)
        supply(20.0)
        simulation.start()
        values = simulation.signals
    assert [values[place[ids["speed"], x]] for x in ("w2", "t1")] == expected


def test_using_an_undeclared_input_fails_at_once(library):
    """宣告漏列輸入時，不可悄悄使用上一步的值。"""
    kind = make(
        "liar",
        (port("a"), port("b")),
        (port("x"), port("y")),
        define_dependencies=lambda self: {"x": ("a",), "y": ("b",)},
        outputs=lambda self, t, u, xc, xd: (u[0] + u[1], u[1]),
    )
    registry = load_library()
    registry.register([kind], "測試")
    model = Model(registry)
    source, block = add(model, "sources.clock", "時鐘"), add(model, "liar", "漏列")
    model.connect((source, "y"), (block, "a"))
    model.connect((source, "y"), (block, "b"))
    with Simulation(compile_model(model), 0.1) as simulation, pytest.raises(TypeError) as caught:
        simulation.start()
    assert "漏列" in caught.value.__notes__[0]


@pytest.mark.parametrize(
    "result, reason", [((1.0,), "回傳 1 個值"), ((None, None), "收到的值型別不符")]
)
def test_missing_outputs_are_explained(result, reason):
    kind = make(
        "missing",
        (port("a"), port("b")),
        (port("x"), port("y")),
        define_dependencies=lambda self: {"x": ("a",), "y": ("b",)},
        outputs=lambda self, t, u, xc, xd: result,
    )
    registry = load_library()
    registry.register([kind], "測試")
    model = Model(registry)
    source, block = add(model, "sources.clock", "時鐘"), add(model, "missing", "缺少")
    model.connect((source, "y"), (block, "a"))
    model.connect((source, "y"), (block, "b"))
    with Simulation(compile_model(model), 0.1) as simulation, pytest.raises(LabControlError) as e:
        simulation.start()
    assert reason in str(e.value) and e.value.block == "缺少"


def test_origin_of_a_divergence_follows_the_right_direction(library):
    """轉速在齒輪中變成無限大，經阻尼傳回後才進入狀態；往上游找時會經過齒輪兩次。"""
    model, ids = drive_train(library, False, w0=1e200, limit=1e300)
    model.set_params(ids["speed"], {"n": 1e-200})
    with Simulation(compile_model(model), 0.01) as simulation:
        with pytest.raises(DivergenceError) as caught:
            simulation.run(1.0)
    assert "模組「齒輪」的輸出「w2」" in str(caught.value)


# --- 線性化與平衡點 ---


def matrices(found):
    system = found.system
    return [np.asarray(x) for x in (system.a, system.b, system.c, system.d)]


def test_linearization_matches_two_blocks_and_the_formula(library):
    results = []
    for split in (False, True):
        model, ids = drive_train(library, split)
        point = equilibrium(model)
        assert point.value((ids["motor"], "w")) == pytest.approx(3.0 * 16 / 8)
        outputs = [(ids["motor"], "w"), (ids["motor"], "a"), (ids["torque"], "t1")]
        results.append(matrices(linearize(model, "驅動", outputs, point)))
    for one, two in zip(*results, strict=True):
        assert np.array_equal(one, two)
    a, b, c, d = results[0]
    assert np.allclose(a, [[-1.0]]) and np.allclose(b, [[2.0]])
    assert np.allclose(c, [[1.0], [-1.0], [0.5]]) and np.allclose(d, [[0.0], [2.0], [0.0]])


def two_directions(library, **gear):
    """轉速的方向經過取樣的模組，力矩的方向經過連續的動態，兩者互不相關。"""
    model = Model(library)
    speed = add(model, "sources.constant", "轉速命令", value=1.0)
    torque = add(model, "sources.constant", "力矩命令", value=2.0)
    held = add(model, "discrete.unit_delay", "延遲", period=0.1)
    lag = add(
        model, "continuous.transfer_function", "落後", numerator=[1.0], denominator=[1.0, 1.0]
    )
    block = add(model, "gear", "齒輪", **gear)
    model.connect((speed, "y"), (held, "u"))
    model.connect((held, "y"), (block, "w1"))
    model.connect((torque, "y"), (lag, "u"))
    model.connect((lag, "y"), (block, "t2"))
    return model, block


def test_linearization_ignores_the_unrelated_direction(library):
    model, gear = two_directions(library)
    point = equilibrium(model)
    slow = linearize(model, "力矩命令", (gear, "t1"), point)
    assert slow.states == ("落後",) and slow.system.sample_time is None
    assert np.allclose(np.concatenate([x.ravel() for x in matrices(slow)]), [-1, 1, 0.25, 0])
    sampled = linearize(model, "轉速命令", (gear, "w2"), point)
    assert sampled.states == ("延遲",) and sampled.system.sample_time == pytest.approx(0.1)
    assert np.allclose(np.concatenate([x.ravel() for x in matrices(sampled)]), [0, 1, 0.25, 0])
    for found in (slow, sampled):
        assert any("不影響選擇的輸出" in note for note in found.notes)
    # 輸入只影響另一個方向。
    other = linearize(model, "轉速命令", (gear, "t1"), point)
    assert not np.any(matrices(other)[1]) and not np.any(matrices(other)[3])


def test_output_from_the_state_keeps_everything_that_moves_the_state(library):
    """轉速和輸入沒有直接的關係，但力矩會經由狀態影響它，因此回授的部分都要列入。"""
    model, ids = drive_train(library, False)
    found = linearize(model, "驅動", (ids["motor"], "w"), equilibrium(model))
    assert np.allclose(np.concatenate([x.ravel() for x in matrices(found)]), [-1, 2, 1, 0])


def test_fixed_signal_in_the_unrelated_direction_is_not_mentioned(library):
    model, gear = two_directions(library)
    point = equilibrium(model, inputs={"延遲": 7.0})
    notes = {
        name: linearize(model, command, (gear, name), point).notes
        for command, name in (("力矩命令", "t1"), ("轉速命令", "w2"))
    }
    assert not any("另外指定了數值" in note for note in notes["t1"])
    assert any("另外指定了數值" in note for note in notes["w2"])


def test_turning_point_matters_only_in_its_own_direction(library):
    model, gear = two_directions(library, limit=2.0)  # 力矩剛好在上限
    point = equilibrium(model)
    assert linearize(model, "轉速命令", (gear, "w2"), point).states == ("延遲",)
    with pytest.raises(LinearizationError) as caught:
        linearize(model, "力矩命令", (gear, "t1"), point)
    assert caught.value.block == "齒輪"


def test_saturated_direction_is_mentioned(library):
    model, gear = two_directions(library, limit=1.0)
    point = equilibrium(model)
    found = linearize(model, ["力矩命令"], (gear, "t1"), point)
    assert any("「齒輪」的輸出在工作點附近不隨輸入改變" in note for note in found.notes)


def test_equilibrium_for_one_direction(library):
    model, gear = two_directions(library)
    point = equilibrium(model, free={"力矩命令": 0.0}, outputs={(gear, "t1"): 5.0})
    assert point.value("力矩命令") == pytest.approx(20.0)


# --- 控制板 ---


def test_controller_code_rejects_the_block(library):
    inner = Model(library)
    enter = inner.add("labcontrol.subsystem.input", "輸入")
    hold = add(inner, "discrete.zero_order_hold", "取樣", period=0.1)
    gear = add(inner, "gear", "齒輪")
    leave = inner.add("labcontrol.subsystem.output", "輸出")
    inner.connect((enter, "y"), (hold, "u"))
    inner.connect((hold, "y"), (gear, "w1"))
    inner.connect((gear, "w2"), (gear, "t2"))
    inner.connect((gear, "t1"), (leave, "u"))
    model = Model(library)
    source = add(model, "sources.clock", "時鐘")
    system = model.add_subsystem(inner, "控制器")
    model.connect((source, "y"), (system, enter))
    with pytest.raises(ControllerCodeError) as caught:
        generate_controller(model, system)
    assert "「gear」不能在控制板上執行" in str(caught.value)


def board_loop(library, direct):
    """控制器的力矩經齒輪往回傳到受控體，受控體的轉速再經同一個齒輪回到控制器。"""
    inner = Model(library)
    target = inner.add("labcontrol.subsystem.input", "目標")
    actual = inner.add("labcontrol.subsystem.input", "轉速")
    pid = add(inner, "control.pid", "控制", **PID_BASE)
    leave = inner.add("labcontrol.subsystem.output", "命令")
    for source, name in ((target, "r"), (actual, "y")):
        hold = add(inner, "discrete.zero_order_hold", f"取樣 {name}", period=0.1)
        inner.connect((source, "y"), (hold, "u"))
        ports = inner.node(pid).block.input_ports
        inner.connect((hold, "y"), (pid, ports[0 if name == "r" else 1].name))
    inner.connect((pid, inner.node(pid).block.output_ports[0].name), (leave, "u"))
    model = Model(library)
    source = add(model, "sources.sine", "命令", amplitude=1.0, frequency=0.3)
    system = model.add_subsystem(inner, "控制器")
    gear = add(model, "gear", "齒輪", n=2.0)
    model.connect((source, "y"), (system, target))
    model.connect((system, leave), (gear, "t2"))
    model.connect((gear, "w2"), (system, actual))
    if direct:
        body = add(model, "math.gain", "倍率", gain=0.5)
    else:
        body = add(
            model, "continuous.transfer_function", "受控體", numerator=[4.0], denominator=[0.5, 1.0]
        )
    model.connect((gear, "t1"), (body, "u"))
    model.connect((body, "y"), (gear, "w1"))
    return model, system


@needs_compiler
def test_lockstep_uses_each_direction_at_the_right_moment(library, tmp_path):
    lockstep, _ = compare(*board_loop(library, False), tmp_path, 200, "0.05", 1e-5)
    order = [(lockstep.plan.steps[i].block.name, k) for i, k in lockstep.plan.order]
    assert order.index(("齒輪", 0)) < order.index(("控制器", 0)) < order.index(("齒輪", 1))


def test_lockstep_still_finds_the_real_loop(library):
    with pytest.raises(LabControlError) as caught:
        Lockstep(*board_loop(library, True))
    assert "代數迴路" in str(caught.value) or "同一時刻需要控制器的輸出" in str(caught.value)
