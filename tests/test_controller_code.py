"""控制器程式的產生：C++ 在電腦上編譯執行，和模擬引擎逐點比對。沒有使用任何實際的控制板。"""

import ctypes
import math
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from labcontrol import cli
from labcontrol.apps.controller_code import _EMITTERS, ControllerCodeError, generate_controller
from labcontrol.blocks.library import BUILTIN_BLOCKS, load_library
from labcontrol.blocks.math_ops import _FUNCTIONS
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import expand, trace
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
FIRMWARE = Path(__file__).parents[1] / "firmware" / "labcontrol"
IN, OUT = "labcontrol.subsystem.input", "labcontrol.subsystem.output"
CONSTANT, SUM, GAIN = "labcontrol.sources.constant", "labcontrol.math.sum", "labcontrol.math.gain"
FUNCTION, PRODUCT = "labcontrol.math.function", "labcontrol.math.product"
HOLD, DELAY = "labcontrol.discrete.zero_order_hold", "labcontrol.discrete.unit_delay"
DTF, PID = "labcontrol.discrete.transfer_function", "labcontrol.control.pid"
COMPARE, LOGIC = "labcontrol.logic.compare", "labcontrol.logic.logic"
SWITCH, MERGE = "labcontrol.logic.switch", "labcontrol.logic.merge"
SPLIT, MINMAX = "labcontrol.logic.split", "labcontrol.math.minmax"
SCOPE, TERMINATOR = "labcontrol.output.scope", "labcontrol.output.terminator"
ABS, TF = "labcontrol.math.abs", "labcontrol.continuous.transfer_function"
SATURATION, DEAD_ZONE, HYSTERESIS = (
    f"labcontrol.nonlinear.{name}" for name in ("saturation", "dead_zone", "hysteresis")
)
PERIOD = 0.1

compiler = shutil.which("g++") or shutil.which("clang++")
needs_compiler = pytest.mark.skipif(
    compiler is None or sys.platform == "win32", reason="沒有 C++ 編譯器"
)

WRAPPER = """
#include "controller.h"
extern "C" {
unsigned lc_id() { return labcontrol::controller::kId; }
int lc_inputs() { return labcontrol::controller::kInputs; }
int lc_outputs() { return labcontrol::controller::kOutputs; }
void lc_reset() { labcontrol::controller::reset(); }
void lc_step(const LC_REAL *u, LC_REAL *y) { labcontrol::controller::step(u, y); }
}
"""


class Compiled:
    """編譯後的控制器。警告視為錯誤，並開啟未定義行為的檢查。"""

    def __init__(self, code, folder, real="double"):
        self.code, self.real = code, real
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "controller.cpp").write_text(code.source, encoding="utf-8")
        (folder / "wrapper.cpp").write_text(WRAPPER, encoding="utf-8")
        output = folder / f"{real}.so"
        flags = ["-std=c++11", "-O1", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
        flags += ["-fsanitize=undefined", "-fno-sanitize=float-divide-by-zero"]
        flags += ["-fsanitize-undefined-trap-on-error", f"-DLC_REAL={real}", f"-I{FIRMWARE}"]
        files = [str(folder / "controller.cpp"), str(folder / "wrapper.cpp")]
        result = subprocess.run(
            [compiler, *flags, "-o", str(output), *files], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr + code.source
        self._library = ctypes.CDLL(str(output))
        assert self._library.lc_id() & 0xFFFFFFFF == code.id
        self.inputs, self.outputs = self._library.lc_inputs(), self._library.lc_outputs()
        self.reset = self._library.lc_reset
        self.reset()

    def step(self, values):
        kind = ctypes.c_double if self.real == "double" else ctypes.c_float
        assert len(values) == self.inputs
        y = (kind * self.outputs)()
        self._library.lc_step((kind * max(1, len(values)))(*values), y)
        return list(y)


def flat(values):
    return [float(x) for value in values for x in np.ravel(value)]


def simulate(model, path, steps, step=PERIOD, drive=None, every=1, **options):
    """以模擬引擎執行，回傳每個取樣時刻子系統的輸入與輸出。"""
    plan, tree = compile_model(model), expand(model)
    position = {signal.ref: i for i, signal in enumerate(plan.signals)}
    block = tree.nodes[path].block
    where_u = [position[trace(tree, PortRef(path, p.name))] for p in block.input_ports]
    where_y = [position[trace(tree, PortRef(f"{path}/{p.name}", "u"))] for p in block.output_ports]
    rows = []
    with Simulation(plan, step, **options) as simulation:
        simulation.start()
        for k in range(steps * every):
            if k % every == 0:
                for block_id, value in (drive(k // every) if drive else {}).items():
                    simulation.tune(block_id, {"value": value})
                signals = simulation.signals
                rows.append((flat(signals[i] for i in where_u), flat(signals[i] for i in where_y)))
            simulation.advance()
    return rows


def replay(compiled, rows, rtol, atol):
    compiled.reset()
    for k, (u, expected) in enumerate(rows):
        actual = compiled.step(u)
        np.testing.assert_allclose(actual, expected, rtol, atol, err_msg=f"第 {k} 步")


class Harness:
    """外側以常數驅動子系統；布林輸入由外側的比較產生。內層的每個輸入先經過零階保持。"""

    def __init__(self):
        self.inner = Model(LIBRARY)
        self.ports = []  # （識別碼，型別，維度）
        self.count = 0

    def add(self, type_id, params=None, *sources):
        self.count += 1
        node = self.inner.add(type_id, f"模組{self.count}", params or {})
        block = self.inner.node(node).block
        for source, port in zip(sources, block.input_ports, strict=False):
            if source is not None:
                self.inner.connect(source, (node, port.name))
        return (node, block.output_ports[0].name) if block.output_ports else (node, "")

    def input(self, shape=(), kind="number", hold=True):
        source = self.add(IN, {"kind": kind})
        self.ports.append((source[0], kind, shape))
        return self.add(HOLD, {"kind": kind, "period": PERIOD}, source) if hold else source

    def output(self, source, kind="number"):
        self.add(OUT, {"kind": kind}, source)

    def build(self):
        model = Model(LIBRARY)
        system = model.add_subsystem(self.inner, "控制器")
        self.sources = []
        for port, kind, shape in self.ports:
            source = model.add(CONSTANT, None, {"value": np.zeros(shape).tolist()})
            self.sources.append((source, kind, shape))
            if kind == "boolean":
                zero = model.add(CONSTANT, None, {"value": 0.0})
                test = model.add(COMPARE, None, {"operator": ">"})
                model.connect((source, "y"), (test, "u1"))
                model.connect((zero, "y"), (test, "u2"))
                source = test
            model.connect((source, "y"), (system, port))
        return model, system

    def drive(self, rng, scale=3.0):
        def values(k):
            return {
                source: rng.normal(0, scale, shape).tolist()
                if shape
                else float(rng.normal(0, scale))
                for source, _, shape in self.sources
            }

        return values


def check(harness, folder, seed=0, steps=60, rtol=1e-12, atol=1e-12):
    model, path = harness.build()
    rows = simulate(model, path, steps, drive=harness.drive(np.random.default_rng(seed)))
    code = generate_controller(model, path)
    replay(Compiled(code, folder), rows, rtol, atol)
    return code, rows


# --- 各種模組 ---


def one(type_id, params=None, shapes=((),), kinds=None):
    harness = Harness()
    kinds = kinds or ["number"] * len(shapes)
    inputs = [harness.input(s, k) for s, k in zip(shapes, kinds, strict=True)]
    node, _ = harness.add(type_id, params, *inputs)
    for port in harness.inner.node(node).block.output_ports:
        harness.output((node, port.name), port.kind.value)
    return harness


V, M = (3,), (2, 2)
TIMED = {"period": PERIOD}
PID_BASE = {"timing": "discrete", "period": PERIOD, "kp": 1.3, "ki": 0.7}
CASES = {
    "加減": one(SUM, {"signs": "-+-"}, ((), V, V)),
    "乘除": one(PRODUCT, {"operations": "/*/"}, (V, (), V)),
    "增益矩陣": one(GAIN, {"gain": [[1, 0.1], [-2, 1e-7]]}, (M,)),
    "增益向量": one(GAIN, {"gain": [1, 2.5, -3]}),
    "增益純量": one(GAIN, {"gain": -0.3}, (V,)),
    "絕對值": one(ABS, None, (V,)),
    "最大": one(MINMAX, {"inputs": 3}, ((), V, V)),
    "最小": one(MINMAX, {"function": "min"}, ((), ())),
    **{
        f"比較 {o}": one(COMPARE, {"operator": o}, ((), V))
        for o in (">", ">=", "<", "<=", "==", "!=")
    },
    **{
        f"邏輯 {o}": one(LOGIC, {"operator": o, "inputs": 3}, ((), V, ()), ["boolean"] * 3)
        for o in ("and", "or", "nand", "nor", "xor", "xnor")
    },
    "反相": one(LOGIC, {"operator": "not"}, (V,), ["boolean"]),
    "切換": one(SWITCH, None, ((), V, ()), ["boolean", "number", "number"]),
    "切換布林": one(SWITCH, {"kind": "boolean"}, (V, V, ()), ["boolean"] * 3),
    "合併": one(MERGE, {"inputs": 3}, ((), V, ())),
    "合併布林": one(MERGE, {"kind": "boolean"}, ((), V), ["boolean"] * 2),
    "分解": one(SPLIT, {"sizes": [1, 2, 1]}, ((4,),)),
    "延遲": one(DELAY, {**TIMED, "initial_value": 2.5}, (M,)),
    "延遲向量初值": one(DELAY, {**TIMED, "initial_value": [1, 2, 3]}),
    "延遲布林": one(DELAY, {**TIMED, "kind": "boolean", "initial_value": 1}, (V,), ["boolean"]),
    "轉移函數": one(DTF, {**TIMED, "numerator": [0.2, 0.1], "denominator": [2, -1.6, 0.5, 0.1]}),
    "轉移函數直接饋通": one(DTF, {**TIMED, "numerator": [1, 0.1], "denominator": [1, -0.8]}),
    "轉移函數零階": one(DTF, {**TIMED, "numerator": [3], "denominator": [2]}),
    "飽和": one(SATURATION, {"lower": -1, "upper": 2}, (V,)),
    "飽和上限": one(SATURATION, {"limit": "upper"}),
    "飽和下限": one(SATURATION, {"limit": "lower"}),
    "死區": one(DEAD_ZONE, {"lower": -1, "upper": 2}, (V,)),
    "遲滯": one(HYSTERESIS, {"lower": -2, "upper": 2, "low_output": -5}, (V,)),
    "遲滯高位": one(HYSTERESIS, {"lower": -4, "upper": 4, "initial": "high"}),
    **{
        f"PID {name}": one(PID, {**PID_BASE, **params}, ((), (), (), ()), kinds)
        for kinds in [["number", "number", "boolean", "number"]]
        for name, params in {
            "PI": {},
            "上下限": {"limit": "both", "lower": -1.5, "upper": 2},
            "上限": {"limit": "upper", "kd": 0.05},
            "下限": {"limit": "lower", "kd": 0.05, "derivative_on": "measurement"},
            "反算": {"limit": "both", "anti_windup": "back_calculation", "tracking_time": 0.3},
            "反算短": {"limit": "both", "anti_windup": "back_calculation", "tracking_time": 0.01},
            "反算無限制": {"anti_windup": "back_calculation"},
            "不抗飽和": {"limit": "both", "anti_windup": "none", "initial_integral": 0.4},
            "微分誤差": {"kd": 0.2, "filter_time": 0.0},
            "微分量測": {"kd": 0.2, "derivative_on": "measurement", "manual_start": "direct"},
        }.items()
    },
    "PID 預設輸入": one(PID, PID_BASE, ((), ())),
    "PID 一開始就自動": one(PID, {**PID_BASE, "kd": 0.2, "derivative_on": "measurement"}, ((), ())),
}


@needs_compiler
def test_each_block_matches_the_engine(tmp_path):
    def run(item):
        number, (name, harness) = item
        code, rows = check(harness, tmp_path / str(number), seed=number)
        assert len({tuple(y) for _, y in rows}) > 1 or name.startswith("比較 "), name

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, enumerate(CASES.items())))


@needs_compiler
def test_each_function_matches_the_engine(tmp_path):
    # 輸入包含 0、整數、一半與超出定義域的值；NaN 的位置也要相同。
    special = [0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 7.0, -7.0, 0.49999999999999994]
    values = [*special, *np.random.default_rng(1).normal(0, 2, 40).tolist()]
    harness = Harness()
    a, b = harness.input(), harness.input()
    for name, function in _FUNCTIONS.items():
        harness.output(harness.add(FUNCTION, {"function": name}, *[a, b][: len(function.inputs)]))
    model, path = harness.build()
    first, second = (source for source, _, _ in harness.sources)
    pairs = [(x, y) for x in values for y in (0.0, 2.0, -2.0, 0.7, -1.3)]
    rows = simulate(
        model, path, len(pairs), drive=lambda k: {first: pairs[k][0], second: pairs[k][1]}
    )
    outputs = np.array([y for _, y in rows])
    assert np.isnan(outputs).any() and np.isinf(outputs).any()
    replay(Compiled(generate_controller(model, path), tmp_path), rows, 1e-12, 1e-12)


@needs_compiler
def test_nan_follows_the_engine(tmp_path):
    # 0/0 產生 NaN，再經過比較、最大最小、飽和、死區、正負號與遲滯。有數值狀態的模組遇到 NaN 時引擎會停止。
    harness = Harness()
    a = harness.input()
    zero = harness.add(CONSTANT, {"value": 0})
    bad = harness.add(PRODUCT, {"operations": "*/"}, zero, a)
    for other in ((bad, a), (a, bad)):
        for function in ("max", "min"):
            harness.output(harness.add(MINMAX, {"function": function}, *other))
        harness.output(harness.add(COMPARE, {"operator": "!="}, *other), "boolean")
    for type_id in (SATURATION, DEAD_ZONE, HYSTERESIS):
        harness.output(harness.add(type_id, None, bad))
    harness.output(harness.add(FUNCTION, {"function": "sign"}, bad))
    model, path = harness.build()
    ((source, _, _),) = harness.sources
    rows = simulate(model, path, 6, drive=lambda k: {source: [1.0, 0.0, 0.0, 2.0, 0.0, -3.0][k]})
    assert math.isnan(rows[1][1][0])
    replay(Compiled(generate_controller(model, path), tmp_path), rows, 1e-12, 1e-12)


@needs_compiler
def test_values_on_the_limits_match_the_engine(tmp_path):
    # 剛好等於門檻或上下限的值，隨機的輸入不會出現。
    harness = Harness()
    a = harness.input()
    for type_id in (SATURATION, DEAD_ZONE, HYSTERESIS):
        harness.output(harness.add(type_id, None, a))
    zero = harness.add(CONSTANT, {"value": 0})
    harness.output(harness.add(PID, {**PID_BASE, "kp": 1, "limit": "both"}, a, zero))
    for operator in (">", ">=", "<", "<=", "==", "!="):
        harness.output(harness.add(COMPARE, {"operator": operator}, a, zero), "boolean")
    model, path = harness.build()
    ((source, _, _),) = harness.sources
    values = [0.0, 0.5, 0.0, -0.5, 0.0, 1.0, -1.0, 0.5, 1.0, 0.0, -1.0, -0.5, 0.25]
    rows = simulate(model, path, len(values), drive=lambda k: {source: values[k]})
    replay(Compiled(generate_controller(model, path), tmp_path), rows, 1e-12, 1e-12)


def test_every_supported_block_is_covered():
    text = {node.type_id for h in CASES.values() for node in h.inner.nodes}
    assert set(_EMITTERS) - text <= {CONSTANT, FUNCTION}  # 另有專屬的測試
    assert set(_EMITTERS) <= {cls.spec.type_id for cls in BUILTIN_BLOCKS}


# --- 隨機的控制器 ---


def random_controller(seed):
    """各種模組隨機連接，包含經過延遲的回授、多層子系統與沒有使用的訊號。"""
    pick = random.Random(seed)
    harness = Harness()
    numbers = [harness.input() for _ in range(pick.randint(1, 3))]
    booleans = [harness.input(kind="boolean")]
    numbers.append(harness.add(CONSTANT, {"value": round(pick.uniform(-2, 2), 3)}))
    loops = [harness.add(DELAY, {**TIMED, "initial_value": pick.uniform(-1, 1)}) for _ in range(2)]
    numbers += loops
    for _ in range(pick.randint(8, 20)):
        a, b = pick.choice(numbers), pick.choice(numbers)
        made = pick.choice(
            [
                lambda: harness.add(SUM, {"signs": pick.choice(["+-", "--", "++"])}, a, b),
                lambda: harness.add(GAIN, {"gain": pick.uniform(-1, 1)}, a),
                lambda: harness.add(MINMAX, {"function": pick.choice(["max", "min"])}, a, b),
                lambda: harness.add(FUNCTION, {"function": pick.choice(["sin", "tanh"])}, a),
                lambda: harness.add(
                    DTF, {**TIMED, "numerator": [0.3], "denominator": [1, -0.4, 0.2]}, a
                ),
                lambda: harness.add(SATURATION, None, a),
                lambda: harness.add(HYSTERESIS, None, a),
                lambda: harness.add(SWITCH, None, pick.choice(booleans), a, b),
                lambda: harness.add(
                    PID, {**PID_BASE, "limit": "both", "kd": 0.03}, a, b, pick.choice(booleans)
                ),
                None,
            ]
        )
        if made is None:
            booleans.append(harness.add(COMPARE, None, a, b))
        else:
            numbers.append(made())
    for node, _ in loops:
        # 先限制大小，避免回授發散。
        limited = harness.add(SATURATION, {"lower": -5, "upper": 5}, pick.choice(numbers))
        harness.inner.connect(limited, (node, "u"))
    for source in pick.sample(numbers, 3):
        harness.output(source if source[0] else numbers[0])
    harness.output(pick.choice(booleans), "boolean")
    harness.add(TERMINATOR, None, pick.choice(numbers))
    return harness


@needs_compiler
def test_random_controllers_match_the_engine(tmp_path):
    def run(seed):
        check(random_controller(seed), tmp_path / str(seed), seed, 80, 1e-9, 1e-9)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(40)))


# --- 閉迴路與單精度 ---


def closed_loop(plant, controller):
    """單位回授：目標與連續受控體的輸出進入子系統，輸出控制連續受控體。"""
    harness = Harness()
    target, actual = harness.input(), harness.input()
    harness.output(harness.add(PID, controller, target, actual))
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.step", "目標", {"step_time": 0.2, "final_value": 1.0})
    system = model.add_subsystem(harness.inner, "控制器")
    body = model.add(TF, "受控體", plant)
    output = harness.inner.nodes[-1].id
    model.connect((source, "y"), (system, harness.ports[0][0]))
    model.connect((body, "y"), (system, harness.ports[1][0]))
    model.connect((system, output), (body, "u"))
    return model, system


LOOPS = {
    "直流馬達（二階）": closed_loop(
        {"numerator": [2.0], "denominator": [0.05, 0.6, 1.0]},
        {**PID_BASE, "kp": 2.0, "ki": 3.0, "limit": "both", "lower": -1.5, "upper": 1.5},
    ),
    "加熱器（一階）": closed_loop(
        {"numerator": [0.8], "denominator": [5.0, 1.0]},
        {**PID_BASE, "kp": 6.0, "ki": 1.0, "kd": 0.2, "limit": "both", "lower": 0, "upper": 3},
    ),
}


@needs_compiler
@pytest.mark.parametrize("name", LOOPS)
@pytest.mark.parametrize(("real", "tolerance"), [("double", 1e-12), ("float", 5e-6)])
def test_closed_loops_match_the_engine(tmp_path, name, real, tolerance):
    model, path = LOOPS[name]
    rows = simulate(model, path, 100, step=0.01, every=10)
    outputs = [y[0] for _, y in rows]
    assert max(outputs) in (1.5, 3.0)  # 有到達上限，才會用到抗積分飽和
    replay(Compiled(generate_controller(model, path), tmp_path, real), rows, 0, tolerance)


@needs_compiler
def test_pi_matches_a_hand_written_difference_equation(tmp_path):
    # 不經過模擬引擎：y = kp e + I，之後 I 加上 h ki e；到上限且誤差為正時不累積。
    harness = one(PID, {**PID_BASE, "limit": "upper", "upper": 2.0}, ((), ()))
    compiled = Compiled(generate_controller(*harness.build()), tmp_path)
    integral = 0.0
    for k in range(50):
        target, actual = math.sin(0.3 * k) + 1.2, 0.02 * k
        error = target - actual
        raw = 1.3 * error + integral
        assert compiled.step([target, actual])[0] == pytest.approx(min(raw, 2.0), abs=1e-12)
        if raw < 2.0 or error < 0:
            integral += 0.1 * 0.7 * error


@needs_compiler
def test_reset_restores_the_initial_state(tmp_path):
    harness = random_controller(3)
    model, path = harness.build()
    compiled = Compiled(generate_controller(model, path), tmp_path)
    inputs = np.random.default_rng(0).normal(size=(20, compiled.inputs)).tolist()
    first = [compiled.step(u) for u in inputs]
    assert compiled.step(inputs[0]) != first[0]
    compiled.reset()
    assert [compiled.step(u) for u in inputs] == first


# --- 子系統的埠 ---


@needs_compiler
def test_ports_fed_by_the_same_signal_stay_separate(tmp_path):
    # 模型中兩個輸入接到同一個來源，產生的程式仍須分別讀取。
    harness = Harness()
    a, b = harness.input(), harness.input()
    harness.output(harness.add(SUM, {"signs": "+-"}, a, b))
    model = Model(LIBRARY)
    system = model.add_subsystem(harness.inner, "差")
    source = model.add(CONSTANT, "來源")
    for port, _, _ in harness.ports:
        model.connect((source, "y"), (system, port))
    assert Compiled(generate_controller(model, system), tmp_path).step([5, 2]) == [3]


@needs_compiler
def test_nested_subsystem_and_port_order(tmp_path):
    inner = Harness()
    a, b = inner.input((2,)), inner.input()
    inner.inner.set_params(inner.ports[0][0], {"order": 2})  # 第二個輸入排在前面
    inner.output(inner.add(GAIN, {"gain": 10}, a))
    inner.output(b)
    outer = Harness()
    x, y = outer.input((2,), hold=False), outer.input(hold=False)
    system = outer.inner.add_subsystem(inner.inner, "內")
    outer.inner.connect(x, (system, inner.ports[0][0]))
    outer.inner.connect(y, (system, inner.ports[1][0]))
    for port in outer.inner.node(system).block.output_ports:
        outer.output((system, port.name))
    model, path = outer.build()

    code = generate_controller(model, path)
    assert Compiled(code, tmp_path / "a").step([1, 2, 7]) == [10, 20, 7]
    nested = generate_controller(model, f"{path}/{system}")
    assert nested.name == "控制器 › 內"
    assert [(p.offset, p.shape) for p in nested.inputs] == [(0, ()), (1, (2,))]
    assert Compiled(nested, tmp_path / "b").step([7, 1, 2]) == [10, 20, 7]


# --- 不能轉換 ---


def reasons(harness):
    with pytest.raises(ControllerCodeError) as caught:
        generate_controller(*harness.build())
    return [(p.error.block, p.error.reason) for p in caught.value.problems]


def test_unsupported_blocks_are_all_listed():
    harness = Harness()
    a = harness.input()
    harness.output(harness.add("labcontrol.continuous.integrator", None, a))
    harness.output(harness.add(PID, {"kp": 1}, a, a))
    code = "def outputs(t, u, p):\n    raise SystemExit\n"
    harness.add("labcontrol.custom.python_function", {"code": code, "inputs": 0})
    harness.add("labcontrol.hardware.analog_output", None, a)
    found = reasons(harness)
    assert len(found) == 4
    assert sum("不能在控制板上執行" in reason for _, reason in found) == 3
    assert any("以連續方式執行" in reason for _, reason in found)
    assert all(block.startswith("控制器 › ") for block, _ in found)


def test_custom_code_outside_the_controller_is_not_run():
    harness = Harness()
    harness.output(harness.add(GAIN, None, harness.input()))
    model, path = harness.build()
    code = "raise SystemExit\ndef outputs(t, u, p):\n    return 0\n"
    model.add("labcontrol.custom.python_function", "函數", {"code": code, "inputs": 0})
    assert generate_controller(model, path).outputs
    assert model.pending_code  # 沒有替使用者同意


def test_unsampled_input_is_rejected():
    harness = Harness()
    a = harness.input(hold=False)
    held = harness.add(HOLD, TIMED, a)
    harness.output(harness.add(GAIN, None, a))
    harness.output(held)
    model = Model(LIBRARY)
    system = model.add_subsystem(harness.inner, "控制器")
    clock = model.add("labcontrol.sources.clock", "時鐘")
    model.connect((clock, "y"), (system, harness.ports[0][0]))
    with pytest.raises(ControllerCodeError, match="跟隨連續的訊號") as caught:
        generate_controller(model, system)
    assert "零階保持" in caught.value.problems[0].error.fix


@pytest.mark.parametrize(
    ("params", "text"),
    [({"period": 0.2}, "1/5 秒不同"), ({**TIMED, "offset": 0.05}, "取樣偏移是 1/20 秒")],
)
def test_other_sample_times_are_rejected(params, text):
    harness = Harness()
    harness.output(harness.add(DELAY, params, harness.input()))
    ((_, reason),) = reasons(harness)
    assert text in reason


def test_structure_problems():
    harness = Harness()
    harness.add(TERMINATOR, None, harness.input())
    assert reasons(harness) == [("控制器", "沒有輸出")]

    harness = Harness()
    harness.output(harness.add(GAIN, None, harness.add(CONSTANT)))
    assert "無法決定取樣週期" in reasons(harness)[0][1]

    harness = Harness()
    harness.output(harness.input(hold=False))
    harness.output(harness.input())
    assert "沒有取樣" in reasons(harness)[0][1]

    harness = Harness()
    harness.output(harness.input((33,)))
    assert [text[:2] for _, text in reasons(harness)] == ["輸入", "輸出"]


def test_number_of_values_is_limited_by_the_protocol():
    # 32 個輸出正好可以；輸入另外含有步數，因此少一個。
    harness = Harness()
    harness.output(harness.input((31,)))
    harness.output(harness.input())
    ((_, reason),) = reasons(harness)
    assert reason == "輸入共有 32 個數值，和控制板通訊時一次最多 31 個"


def test_memory_counts_every_variable():
    harness = Harness()
    flag = harness.input((5,), "boolean")
    a = harness.input((3,))
    harness.output(harness.add(DELAY, {**TIMED, "initial_value": [1, 2, 3]}, a))
    harness.output(harness.add(LOGIC, {"operator": "not"}, flag), "boolean")
    code = generate_controller(*harness.build())
    # 零階保持的輸出 5 與 12；延遲的初值、狀態與輸出各 12；反相的輸出 5。
    assert code.memory == 5 + 12 + 3 * 12 + 5


@pytest.mark.parametrize("value", [1e39, -1e39, 1e-60])
def test_values_outside_single_precision_are_rejected(value):
    harness = Harness()
    harness.output(harness.add(GAIN, {"gain": [1.0, value]}, harness.input()))
    ((block, reason),) = reasons(harness)
    assert block == "控制器 › 模組3" and "單精度" in reason


def test_only_subsystems_can_be_converted():
    model = Model(LIBRARY)
    gain = model.add(GAIN, "增益")
    with pytest.raises(LabControlError, match="不是子系統"):
        generate_controller(model, gain)


def test_model_errors_are_reported_first():
    harness = Harness()
    harness.output(harness.add(GAIN))
    with pytest.raises(CompileError):
        generate_controller(*harness.build())


# --- 內容 ---


@needs_compiler
def test_names_cannot_become_code(tmp_path):
    harness = Harness()
    a = harness.input()
    gain = harness.add(GAIN, {"gain": 2}, a)
    harness.output(gain)
    before = generate_controller(*harness.build())
    for text in ("\\", "??/", "*/ #error", "%s{0}"):
        harness.inner.rename(gain[0], text)
        harness.inner.rename(harness.ports[0][0], f"埠{text}")
        code = generate_controller(*harness.build())
        assert code.id == before.id  # 只改名時不必重新燒錄
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        assert Compiled(code, folder).step([4]) == [8]


def test_id_follows_the_calculation():
    def code(gain=2.0, period=PERIOD):
        harness = Harness()
        source = harness.add(IN)
        harness.ports.append((source[0], "number", ()))
        held = harness.add(HOLD, {"period": period}, source)
        harness.output(harness.add(GAIN, {"gain": gain}, held))
        return generate_controller(*harness.build()).id

    assert code() == code()
    assert len({code(), code(2.0000001), code(period=0.2)}) == 3


def test_recording_blocks_are_skipped():
    harness = Harness()
    a = harness.input()
    harness.output(a)
    harness.add(SCOPE, None, a)
    code = generate_controller(*harness.build())
    assert code.skipped == ("控制器 › 模組4",)


# --- 命令列 ---


def test_command_line(tmp_path, capsys):
    model, path = LOOPS["加熱器（一階）"]
    file, output = tmp_path / "loop.lcmodel", tmp_path / "controller.cpp"
    save_model(file, model, SimulationSettings())
    command = ["controller", str(file), "控制器", "-o", str(output)]
    assert cli.main(command) == 0
    assert output.read_text(encoding="utf-8") == generate_controller(model, path).source
    text = capsys.readouterr().out
    assert "尚未實機驗證" in text and "記憶體：最多 " in text and "Uno" not in text

    output.write_text("保留")
    assert cli.main(command) == 2
    assert "已經存在" in capsys.readouterr().err
    assert output.read_text() == "保留"
    assert cli.main([*command, "--overwrite"]) == 0
    assert output.read_text(encoding="utf-8").startswith("//")

    assert cli.main(["controller", str(file), "沒有"]) == 2
    assert "「控制器」" in capsys.readouterr().err
    assert cli.main([*command[:-1], str(tmp_path / "x" / "y.cpp")]) == 2
    assert "無法寫入" in capsys.readouterr().err


def test_command_line_warns_about_the_uno_memory(tmp_path, capsys):
    harness = Harness()
    a = harness.input((31,))
    for _ in range(4):
        a = harness.add(DELAY, {**TIMED, "initial_value": 0}, a)
    harness.output(a)
    model, _ = harness.build()
    file = tmp_path / "large.lcmodel"
    save_model(file, model, SimulationSettings())
    assert cli.main(["controller", str(file), "控制器", "-o", str(tmp_path / "c.cpp")]) == 0
    assert "超過 Uno 與 Nano" in capsys.readouterr().out
