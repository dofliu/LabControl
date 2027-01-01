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
import scipy.signal

from test_control_design import PLANT, REGISTRY, WEIGHTS, pendulum_model

from labcontrol import cli
from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.estimation import kalman, sampled_noise
from labcontrol.analysis.filters import Band, Family, design_fir, design_iir
from labcontrol.analysis.statefeedback import lqr
from labcontrol.apps import controller_code
from labcontrol.apps.controller_code import (
    _EMITTERS,
    FILTER_TOLERANCE,
    LARGEST_COUNT,
    MAX_MEMORY,
    ControllerCodeError,
    _linear_error,
    _single_precision_error,
    generate_controller,
)
from labcontrol.blocks.control import add_estimator, add_state_feedback
from labcontrol.blocks.library import BUILTIN_BLOCKS, load_library
from labcontrol.blocks.math_ops import _FUNCTIONS
from labcontrol.blocks.signal_processing import add_filter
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
ROTATION = "labcontrol.math.rotation"
TO_DQ, TO_ABC = "labcontrol.math.abc_to_dq", "labcontrol.math.dq_to_abc"
SPLIT, MINMAX = "labcontrol.logic.split", "labcontrol.math.minmax"
SCOPE, TERMINATOR = "labcontrol.output.scope", "labcontrol.output.terminator"
ABS, TF = "labcontrol.math.abs", "labcontrol.continuous.transfer_function"
SATURATION, DEAD_ZONE, HYSTERESIS = (
    f"labcontrol.nonlinear.{name}" for name in ("saturation", "dead_zone", "hysteresis")
)
FILTER, SECTIONS, FIR, AVERAGE = (
    f"labcontrol.signal.{name}" for name in ("filter", "sections", "fir", "moving_average")
)
SPACE = "labcontrol.discrete.state_space"
SCALING = "labcontrol.sensors.analog_scaling"
ENCODER, READING = "labcontrol.sensors.encoder", "labcontrol.sensors.encoder_reading"
FEEDBACK, ESTIMATOR = (f"labcontrol.control.state_{name}" for name in ("feedback", "estimator"))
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
void lc_run(int n, const LC_REAL *u, LC_REAL *y) {
  for (; n > 0; --n, u += lc_inputs(), y += lc_outputs()) labcontrol::controller::step(u, y);
}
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

    def run(self, values):
        """由起始狀態計算多步；``values`` 與結果的每一列是一步。"""
        self.reset()
        u = np.ascontiguousarray(values, "f8" if self.real == "double" else "f4").reshape(
            -1, self.inputs
        )
        y = np.zeros((len(u), self.outputs), u.dtype)
        self._library.lc_run(len(u), *(ctypes.c_void_p(a.ctypes.data) for a in (u, y)))
        return y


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
    compiled = Compiled(code, folder)
    for _ in range(2):  # 重設後的結果相同
        replay(compiled, rows, rtol, atol)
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


def without_zero():
    harness = Harness()
    d, q, angle = (harness.input() for _ in range(3))
    node, _ = harness.add(TO_ABC, None, d, q, None, angle)
    for phase in "abc":
        harness.output((node, phase))
    return harness


V, M = (3,), (2, 2)
TIMED = {"period": PERIOD}
# 第二個區段的 b0 是 0；由 0 開始時，目前的輸入不影響目前的輸出。
DELAYED = [[0.3, 0.1, 0, 1, -0.6, 0], [0, 0.5, 0.2, 2, -1, 0.3], [1, 0.4, 0.1, 1, 0.2, -0.3]]
BAND = {"order": 3, "cutoff": 0.8, "upper": 2.5}
SAMPLED = {"timing": "discrete", "period": PERIOD}
# 對角線接近 1 的狀態累加變化量，其餘直接計算；兩種都要有。
SYSTEM = {"a": [[0.9, 0.2, 0], [-0.1, 0.95, 0.3], [0.1, 0, -0.4]], "initial_state": [1, -2, 0.5]}
PLANT_2 = {"a": [[1, 0.1], [-0.2, 0.9]], "b": [[0, 0.1], [0.1, 0]], "initial_state": [0.3, -1]}
SEEN = {"c": [[1, 0], [0.5, 1]], "gain": [[0.5, 0.1], [0.2, 0.4]]}
TWO = {"gain": [[1, -2, 0.5], [0.3, 0, 1]], "limit": "both", "lower": [-2, -3], "upper": [1.5, 4]}
INTEGRAL = {**SAMPLED, "command": "integral"}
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
        f"座標旋轉 {way}": one(ROTATION, {"direction": way, "multiple": 3}, ((), V, V))
        for way in ("to_fixed", "to_rotating")
    },
    "三相轉 d-q": one(TO_DQ, {"multiple": 4}, (V, V, (), ())),
    "三相轉 d-q 純量": one(TO_DQ, None, ((),) * 4),
    "d-q 轉三相": one(TO_ABC, {"multiple": -2}, ((), V, (), V)),
    "d-q 轉三相沒有零序": without_zero(),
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
    "類比換算": one(
        SCALING, {"low": -20, "high": 60, "voltage_low": -2, "voltage_high": 3, "over": 0.2}
    ),
    "類比換算反向電流": one(
        SCALING,
        {"low": 5, "high": -1, "signal": "current", "current_low": -1, "current_high": 2}
        | {"under": 0.3},
    ),
    # 輸入不是整數，也會超出範圍好幾倍；整數的計數另有專屬的測試。
    **{
        f"編碼器換算 {name}": one(READING, {**TIMED, "pulses": 3, **params})
        for name, params in {
            "每轉": {"range": "turn", "decoding": "1", "zero": 0.4},
            "每轉反向": {"range": "turn", "decoding": "2", "reversed": True, "span": 2},
            "間隔": {"range": "turn", "decoding": "1", "span": 5},
            "有正負號": {"bits": 8, "span": 3},
            "沒有負數": {"bits": 24, "range": "unsigned"},
        }.items()
    },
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
    **{
        f"濾波器 {band} {initial}": one(
            FILTER, {**TIMED, **BAND, "band": band, "family": family, "initial": initial}, (shape,)
        )
        for band, family, shape in (
            ("lowpass", "butterworth", ()),
            ("highpass", "chebyshev", V),
            ("bandpass", "bessel", M),
            ("bandstop", "butterworth", (1,)),
        )
        for initial in ("hold", "zero")
    },
    "二階區段延遲": one(SECTIONS, {**TIMED, "sections": DELAYED, "initial": "zero"}, (V,)),
    "二階區段延遲保持": one(SECTIONS, {**TIMED, "sections": DELAYED}, (V,)),
    "二階區段第一段延遲": one(SECTIONS, {**TIMED, "sections": DELAYED[1:], "initial": "zero"}),
    "FIR": one(FIR, {**TIMED, "coefficients": [0.4, -0.3, 0.2, 1.5]}, (M,)),
    "FIR 由零開始": one(FIR, {**TIMED, "coefficients": [0.4, -0.3, 2], "initial": "zero"}, (V,)),
    "FIR 延遲": one(FIR, {**TIMED, "coefficients": [0, 0.5, 0.25], "initial": "zero"}),
    "FIR 延遲保持": one(FIR, {**TIMED, "coefficients": [0, 0.5, 0.5]}, ((1,),)),
    "FIR 一個係數": one(FIR, {**TIMED, "coefficients": [2.5]}, (V,)),
    "FIR 兩個係數": one(FIR, {**TIMED, "coefficients": [2.5, 1]}, (V,)),
    "移動平均": one(AVERAGE, {**TIMED, "count": 7}, (M,)),
    "移動平均兩筆": one(AVERAGE, {**TIMED, "count": 2}),
    "移動平均一筆": one(AVERAGE, {**TIMED, "count": 1}, (V,)),
    "狀態空間": one(SPACE, {**TIMED, **SYSTEM, "b": [1, 0, 0.5], "c": [1, 0, 2]}),
    "狀態空間直接饋通": one(SPACE, {**TIMED, "a": 0.7, "d": 0.4}),
    "狀態空間多輸入多輸出": one(
        SPACE,
        {**TIMED, **SYSTEM, "b": [[1, 0], [0, 2], [0.1, 0]], "c": [[1, 0, 2], [0, 0, 1]]}
        | {"d": [[0, 0.5], [0, 0]]},
        ((2,),),
    ),
    "狀態估計": one(ESTIMATOR, {**SAMPLED, **PLANT_2, **SEEN}, ((2,), (2,))),
    "狀態估計直接饋通": one(
        ESTIMATOR, {**SAMPLED, **PLANT_2, **SEEN, "d": [[0.1, 0], [0, 0.2]]}, ((2,), (2,))
    ),
    "狀態估計之前的量測": one(
        ESTIMATOR,
        {**SAMPLED, **PLANT_2, **SEEN, "current": False, "d": [[0.1, 0], [0, 0.2]]},
        ((2,), (2,)),
    ),
    "狀態估計一個狀態": one(ESTIMATOR, {**SAMPLED, "a": 0.9}, ((), ())),
    "狀態回授沒有命令": one(FEEDBACK, {**SAMPLED, "gain": [1, -2, 0.5]}, (V, ())),
    "狀態回授倍率": one(FEEDBACK, {**SAMPLED, "gain": 1.5, "reference_gain": 0.7}, ((), ())),
    "狀態回授多輸出": one(
        FEEDBACK, {**SAMPLED, **TWO, "reference_gain": [[1, 0], [-0.5, 2]]}, (V, (2,))
    ),
    "狀態回授積分": one(
        FEEDBACK, {**INTEGRAL, "gain": [1, -2, 0.5], "initial_integral": 0.3}, (V, (), ())
    ),
    **{
        f"狀態回授積分{name}": one(
            FEEDBACK,
            {**INTEGRAL, **TWO, "limit": limit, "integral_gain": [[1, 0], [-0.5, 2]]}
            | {"initial_integral": [0.2, -0.1]},
            (V, (2,), (2,)),
        )
        for name, limit in (("上下限", "both"), ("上限", "upper"), ("下限", "lower"))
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
    for type_id in (SATURATION, DEAD_ZONE, HYSTERESIS, SCALING):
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
    scaling = harness.add(SCALING, {"voltage_low": -1, "voltage_high": 0.5}, a)
    harness.output(scaling)
    harness.output((scaling[0], "outside"), "boolean")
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
                lambda: harness.add(FILTER, {**TIMED, **BAND, "order": 2}, a),
                lambda: harness.add(AVERAGE, {**TIMED, "count": 4}, a),
                lambda: harness.add(
                    SPACE, {**TIMED, **SYSTEM, "b": [1, 0, 0.5], "c": [1, 0, 2]}, a
                ),
                lambda: harness.add(ESTIMATOR, {**SAMPLED, "a": 0.9}, a, b),
                lambda: harness.add(
                    FEEDBACK, {**INTEGRAL, "gain": 0.4, "limit": "both"}, a, b, pick.choice(numbers)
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
    harness = random_controller(4)
    model, path = harness.build()
    compiled = Compiled(generate_controller(model, path), tmp_path)
    inputs = np.random.default_rng(0).normal(size=(20, compiled.inputs)).tolist()
    first = [compiled.step(u) for u in inputs]
    assert compiled.step(inputs[0]) != first[0]
    compiled.reset()
    assert [compiled.step(u) for u in inputs] == first


# --- 編碼器換算 ---


def wrapped(total, modulus, signed):
    """計數器中的數值：以整數計算。"""
    return (total + modulus // 2) % modulus - modulus // 2 if signed else total % modulus


COUNTERS = {
    "8 位元": ({"bits": 8}, 2**8, True),
    "16 位元": ({"bits": 16}, 2**16, True),
    "24 位元沒有負數": ({"bits": 24, "range": "unsigned"}, 2**24, False),
    "每轉": ({"range": "turn"}, 4 * 1023, False),
}


@needs_compiler
@pytest.mark.parametrize("name", COUNTERS)
@pytest.mark.parametrize("backwards", [False, True])
def test_counts_stay_exact_in_single_precision(tmp_path, name, backwards):
    """正反轉並一再溢位，累計超過 2^24 很多倍；和 Python 的整數比對，不經過模擬引擎。"""
    counter, modulus, signed = COUNTERS[name]
    span, half = 7, modulus // 2
    params = {**TIMED, **counter, "pulses": 1023, "span": span, "zero": 0.5, "reversed": backwards}
    code = generate_controller(*one(READING, params).build())
    rng = np.random.default_rng(3)
    # 大多往同一個方向，包含靜止、反轉，以及剛好小於一半的最大移動量。
    steps = 2000 if modulus == 2**24 else 1_000_000
    moves = rng.integers(-half // 4, (modulus + 1) // 2, steps)
    moves[rng.random(steps) < 0.1] = 0
    moves[rng.random(steps) < 0.05] = (modulus - 1) // 2
    totals = np.cumsum(np.concatenate(([100], moves))).tolist()
    assert max(totals) > 2 * 2**24
    counts = [wrapped(total, modulus, signed) for total in totals]
    assert sum(abs(b - a) > half for a, b in zip(counts, counts[1:], strict=False)) > 100
    angle, speed = Compiled(code, tmp_path, "float").run(counts).T.astype(float)
    sign, turn = -1 if backwards else 1, 4 * 1023
    total = np.array(totals, dtype=float)  # 遠小於 2^53，沒有捨入
    before = np.concatenate((np.full(span, total[0]), total[:-span]))
    # 單精度的相對誤差是 2^-24；角度有係數、乘法、加法與累計各一次。
    expected = 0.5 + sign * total * math.tau / turn
    np.testing.assert_allclose(angle, expected, 4 * 2.0**-24, 4 * 2.0**-24)
    # 靜止時，角度也不可因為捨入而改變。
    still = np.flatnonzero(moves == 0)
    assert np.array_equal(angle[still + 1], angle[still])
    expected = sign * (total - before) * math.tau / turn / (span * PERIOD)
    # 24 位元時，七次移動量的和可能超過 2^24，每次相加再有一次捨入。
    np.testing.assert_allclose(speed, expected, (9 if modulus == 2**24 else 3) * 2.0**-24, 0)


@needs_compiler
def test_counts_on_the_edge_match_the_engine(tmp_path):
    """移動量剛好是一半、第一筆不是 0，以及超出範圍的計數。"""
    harness = Harness()
    a = harness.input()
    for counter in ({"bits": 8}, {"range": "turn", "pulses": 64}, {"range": "turn", "pulses": 7}):
        node, _ = harness.add(READING, {**TIMED, **counter, "span": 3}, a)
        harness.output((node, "angle"))
        harness.output((node, "w"))
    model, path = harness.build()
    ((source, _, _),) = harness.sources
    values = [90, -38, 90, 90, -38, -38, 127, -128, -1, 127, 0, 128, 0, -128, 14, 0, 14, 28, 1000]
    values += [-1000, 5, 5, 5, 5]
    rows = simulate(model, path, len(values), drive=lambda k: {source: float(values[k])})
    replay(Compiled(generate_controller(model, path), tmp_path), rows, 1e-12, 1e-12)


@needs_compiler
def test_invalid_count_is_not_hidden(tmp_path):
    compiled = Compiled(generate_controller(*one(READING, TIMED).build()), tmp_path, "float")
    compiled.step([5])
    for bad in (math.nan, 7):  # 之後的計數無法接續，直到重設
        assert all(map(math.isnan, compiled.step([bad])))
    compiled.reset()
    assert compiled.step([7])[1] == 0


@pytest.mark.parametrize(
    ("params", "text"),
    [
        ({"range": "none"}, "沒有限制範圍"),
        ({"bits": 25}, "33,554,432"),
        ({"bits": 32, "range": "unsigned"}, "4,294,967,296"),
        ({"range": "turn", "pulses": 2**22 + 1}, "16,777,220"),
    ],
)
def test_counts_outside_single_precision_are_rejected(params, text):
    with pytest.raises(ControllerCodeError) as caught:
        generate_controller(*one(READING, {**TIMED, **params}).build())
    (problem,) = caught.value.problems
    assert problem.error.block == "控制器 › 模組3" and text in problem.error.reason
    assert "餘數" in problem.error.fix


@needs_compiler
@pytest.mark.parametrize("counter", [{"range": "none"}, {"bits": 32}])
def test_larger_counters_can_be_reduced_outside_the_controller(tmp_path, counter):
    """無法轉換時建議的做法：在子系統外取 65536 的餘數，轉速和直接換算相同。"""
    harness = Harness()
    a = harness.input()
    reading, _ = harness.add(READING, {**TIMED, "range": "unsigned", "span": 3}, a)
    harness.output((reading, "angle"))
    harness.output((reading, "w"))
    model, path = harness.build()
    ((source, _, _),) = harness.sources
    size = model.add(CONSTANT, None, {"value": 65536.0})
    rest = model.add(FUNCTION, None, {"function": "mod"})
    model.disconnect((path, harness.ports[0][0]))
    model.connect((source, "y"), (rest, "u1"))
    model.connect((size, "y"), (rest, "u2"))
    model.connect((rest, "y"), (path, harness.ports[0][0]))
    moves = np.random.default_rng(6).integers(-9000, 32767, 300)
    counts = (1_000_000_000 + np.cumsum(moves) - moves[0]).tolist()
    rows = simulate(model, path, len(counts), drive=lambda k: {source: float(counts[k])})
    plain = one(READING, {**TIMED, **counter, "span": 3})
    model2, path2 = plain.build()
    ((source2, _, _),) = plain.sources
    wanted = simulate(model2, path2, len(counts), drive=lambda k: {source2: float(counts[k])})
    actual = Compiled(generate_controller(model, path), tmp_path, "float").run([u for u, _ in rows])
    actual = actual.astype(float)
    angle, speed = np.array([y for _, y in wanted]).T
    np.testing.assert_allclose(actual[:, 1], speed, 3e-7, 0)
    # 角度相差固定的整數個 65536，由開始的計數決定。
    offset = (counts[0] - counts[0] % 65536) * math.tau / 4000
    np.testing.assert_allclose(actual[:, 0] + offset, angle, 1e-9, 1e-2)


def test_largest_count_range_is_accepted():
    assert float(np.float32(LARGEST_COUNT - 1)) == LARGEST_COUNT - 1
    assert float(np.float32(LARGEST_COUNT + 1)) != LARGEST_COUNT + 1
    for params in ({"bits": 24}, {"range": "turn", "pulses": 2**22}):
        generate_controller(*one(READING, {**TIMED, **params}).build())


def encoder_loop():
    """馬達以編碼器量測轉速：先正轉再反轉，8 位元的計數一再溢位。輸出是電壓、角度與轉速。"""
    timed = {"period": 0.01}
    disc = {"pulses": 500, "bits": 8, **timed}
    harness = Harness()
    target, count = (harness.add(HOLD, timed, harness.input(hold=False)) for _ in range(2))
    reading, _ = harness.add(READING, {**disc, "span": 4}, count)
    gains = {"timing": "discrete", **timed, "kp": 0.05, "ki": 1.0, "limit": "both"}
    control = harness.add(PID, {**gains, "lower": -6, "upper": 6}, target, (reading, "w"))
    outputs = [
        harness.add(OUT, None, source)[0]
        for source in (control, (reading, "angle"), (reading, "w"))
    ]
    model = Model(LIBRARY)
    step = {"step_time": 1.0, "initial_value": 30.0, "final_value": -25.0}
    source = model.add("labcontrol.sources.step", "目標", step)
    system = model.add_subsystem(harness.inner, "控制器")
    motor = model.add("labcontrol.motors.dc_motor", "馬達")
    encoder = model.add(ENCODER, "編碼器", disc)
    model.connect((source, "y"), (system, harness.ports[0][0]))
    model.connect((encoder, "count"), (system, harness.ports[1][0]))
    model.connect((system, outputs[0]), (motor, "v"))
    load = model.add(CONSTANT, "負載", {"value": 0.005})
    model.connect((load, "y"), (motor, "t1"))
    model.connect((motor, "angle"), (encoder, "angle"))
    return model, system


def check_encoder_loop(rows):
    counts = [u[1] for u, _ in rows]
    jumps = [b - a for a, b in zip(counts, counts[1:], strict=False)]
    assert min(jumps) < -128 and max(jumps) > 128  # 兩個方向都有溢位
    speeds = [y[2] for _, y in rows]
    assert speeds[99] == pytest.approx(30, abs=1) and speeds[-1] == pytest.approx(-25, abs=1)


@needs_compiler
@pytest.mark.parametrize(
    ("real", "rtol", "atol"), [("double", 1e-12, 1e-12), ("float", 1e-6, 5e-6)]
)
def test_encoder_loop_matches_the_engine(tmp_path, real, rtol, atol):
    model, path = encoder_loop()
    rows = simulate(model, path, 200, step=0.001, every=10)
    check_encoder_loop(rows)
    replay(Compiled(generate_controller(model, path), tmp_path, real), rows, rtol, atol)


# --- 狀態空間、狀態回授與狀態估計 ---


def pendulum_loop(integral=True, current=True):
    """非線性的倒單擺（一般的模組組成）；控制器只量測位置與角度，由狀態估計與狀態回授組成。"""
    period = 0.01
    sampled = discretize(PLANT, period).system
    noise = sampled_noise(PLANT, 0.01, period, noise_input=PLANT.b)
    feedback = lqr(sampled, *WEIGHTS, tracked=0, integral_weight=50 if integral else None)
    observer = kalman(sampled, noise, [1e-6, 2.5e-5], current=current)
    harness = Harness()
    harness.inner = inner = Model(REGISTRY)
    held = {"period": period}
    target, place, angle = (harness.add(HOLD, held, harness.input(hold=False)) for _ in range(3))
    estimate = add_estimator(inner, observer, "狀態估計")
    control = add_state_feedback(inner, feedback, "狀態回授", lower=-6, upper=6)
    links = [
        (harness.add(MERGE, {"inputs": 2}, place, angle), (estimate, "y")),
        ((control, "u"), (estimate, "u")),
        ((estimate, "x"), (control, "x")),
        (target, (control, "r")),
        *([(place, (control, "y"))] if integral else []),
    ]
    for source, port in links:
        inner.connect(source, port)
    harness.output((control, "u"))

    model = pendulum_model((0.0, 0.0, 0.12, 0.0))
    names = {node.name: node.id for node in model.nodes}
    pushed = [c.target for c in model.connections if c.source.block_id == names["推力"]]
    model.remove(names["推力"])
    system = model.add_subsystem(inner, "控制器")
    command = model.add(CONSTANT, "命令", {"value": 0.2})
    sources = ((command, "y"), (names["位置"], "y"), (names["角度"], "y"))
    for source, (port, _, _) in zip(sources, harness.ports, strict=True):
        model.connect(source, (system, port))
    for port in pushed:
        model.connect((system, inner.nodes[-1].id), port)
    return model, system


@needs_compiler
@pytest.mark.parametrize(("integral", "current"), [(True, True), (False, True), (True, False)])
def test_pendulum_controller_matches_the_engine(tmp_path, integral, current):
    model, path = pendulum_loop(integral, current)
    rows = simulate(model, path, 600, step=0.001, every=10)
    forces = np.array([y[0] for _, y in rows])
    assert np.abs(forces).max() == 6  # 有到達上限
    assert abs(rows[-1][0][2]) < 0.02 and rows[-1][0][1] == pytest.approx(0.2, abs=0.05)
    code = generate_controller(model, path)
    replay(Compiled(code, tmp_path, "double"), rows, 0, 1e-9)
    replay(Compiled(code, tmp_path, "float"), rows, 0, 2e-4)


def random_system(rng):
    """極點接近 1（取樣很快）到遠離 1 的隨機系統，各狀態的大小也不同。"""
    n, m, p = (int(k) for k in rng.integers(1, (6, 3, 3)))
    slow = 10 ** rng.uniform(-4, 0)
    a = np.eye(n) + slow * (rng.normal(0, 0.4, (n, n)) - np.eye(n))
    radius = np.abs(np.linalg.eigvals(a)).max()
    if radius >= 1:  # 向 0 縮小到穩定
        a *= (1 - 0.1 * slow) / radius
    scale = np.diag(10 ** rng.uniform(-2, 2, n))
    return (
        scale @ a @ np.linalg.inv(scale),
        scale @ rng.normal(size=(n, m)),
        rng.normal(size=(p, n)) @ np.linalg.inv(scale),
        rng.normal(size=(p, m)) * rng.integers(0, 2),
    )


def split_change(a):
    near = (np.diag(a) > 0.5) & (np.diag(a) < 2)
    return a - np.diag(near.astype(float))


@needs_compiler
def test_linear_error_is_within_the_estimate(tmp_path):
    """單精度和雙精度的差不超過估計值，而估計值也不會離譜地大。"""

    def run(seed):
        rng = np.random.default_rng(seed)
        a, b, c, d = random_system(rng)
        estimate = _linear_error(a, b, c, d, split_change(a))
        m = b.shape[1]
        params = {k: v.tolist() for k, v in zip("abcd", (a, b, c, d), strict=True)}
        harness = one(SPACE, {**TIMED, **params}, ((m,) if m > 1 else (),))
        if estimate > FILTER_TOLERANCE:
            assert any("單精度" in reason for _, reason in reasons(harness))
            return None
        code = generate_controller(*harness.build())
        kinds = [Compiled(code, tmp_path / str(seed), real) for real in ("float", "double")]
        # 各輸入不超過 1 時的最大輸出，由脈衝響應逐步相加，和估計的程式分開計算。
        largest, x = np.abs(d), b
        for _ in range(200_000):
            largest = largest + np.abs(c @ x)
            x = a @ x
            if np.abs(x).max() < 1e-12 * np.abs(b).max():
                break
        worst = 0.0
        single = rng.uniform(-1, 1, (20_000, m)).astype("f4")
        for u in (single, np.sign(single), np.ones_like(single)):
            low, high = (kind.run(u) for kind in kinds)
            worst = max(worst, float((np.abs(low - high).max(axis=0) / largest.sum(axis=1)).max()))
        assert worst <= estimate, (seed, worst, estimate)
        return estimate / worst

    with ThreadPoolExecutor(4) as pool:
        ratios = [r for r in pool.map(run, range(60)) if r is not None]
    assert 40 <= len(ratios) and np.median(ratios) < 300


@needs_compiler
def test_fast_sampling_keeps_its_accuracy_in_single_precision(tmp_path):
    # 時間常數是取樣週期的 10⁵ 倍。逐項相乘再相加時，很小的變化被捨去而停在錯誤的值。
    pole = 1 - 1e-5
    params = {**TIMED, "a": pole, "b": 1 - pole, "initial_state": 0.0}
    code = generate_controller(*one(SPACE, params).build())
    y = Compiled(code, tmp_path, "float").run(np.ones(1_000_000))[:, 0]
    np.testing.assert_allclose(y, 1 - pole ** np.arange(len(y)), 0, 5e-7)
    direct = np.float32(0)
    for _ in range(1_000_000):
        direct = np.float32(pole) * direct + np.float32(1 - pole)
    assert abs(direct - y[-1]) > 1e-3


@needs_compiler
def test_integral_does_not_lose_small_increments(tmp_path):
    # 每步的增量是累積值的 10⁻⁹，單精度直接相加時完全沒有作用。
    params = {**INTEGRAL, "gain": 0.0, "initial_integral": 100.0}
    code = generate_controller(*one(FEEDBACK, params, ((), (), ())).build())
    y = Compiled(code, tmp_path, "float").run(np.tile([0, 1e-6, 0], (1_000_000, 1)))[:, 0]
    assert np.float32(100) + np.float32(1e-7) == 100
    np.testing.assert_allclose(y, 100 + 1e-7 * np.arange(len(y)), 0, 1e-5)


def test_estimate_covers_systems_that_do_not_decay():
    def estimate(a, b):
        a = np.array(a)
        n = len(a)
        return _linear_error(a, np.array(b), np.eye(n), np.zeros((n, 1)), split_change(a))

    assert estimate([[1.0]], [[0.1]]) < 1e-6  # 積分
    assert estimate([[1, 1e-3], [0, 1]], [[0], [1e-3]]) < 1e-5
    assert estimate([[1.2, 0.1], [0, 1.1]], [[0], [1]]) < 1e-4  # 發散


@needs_compiler
def test_estimate_covers_a_growing_system(tmp_path):
    a, b = np.array([[1.02, 0.05], [0, 1.01]]), np.array([[0.0], [1.0]])
    c, d = np.array([[1.0, 0.0]]), np.zeros((1, 1))
    estimate = _linear_error(a, b, c, d, split_change(a))
    params = {"a": a.tolist(), "b": [0, 1], "c": [1, 0]}
    code = generate_controller(*one(SPACE, {**TIMED, **params}).build())
    low, high = (Compiled(code, tmp_path, r).run(np.ones(1000)) for r in ("float", "double"))
    # 固定的正輸入使各項都不互相抵消，因此輸出就是當時可能的最大值。
    actual = (np.abs(low - high)[2:] / high[2:]).max()
    assert high[-1] > 1e8 and actual <= estimate < 1e-4


def test_input_without_effect_does_not_reject_the_system():
    # 兩個互不影響的部分，換成混合的狀態後，另一個輸入的作用只剩捨入誤差，不可當成很小的輸出。
    turn = np.array([[0.6, -0.8], [0.8, 0.6]])
    a = turn @ np.diag([0.9, 0.7]) @ turn.T
    b, c = turn * 0.1, turn.T
    assert 0 < np.abs((c @ a @ a @ b)[0, 1]) < 1e-15
    params = {k: v.tolist() for k, v in zip("abc", (a, b, c), strict=True)}
    generate_controller(*one(SPACE, {**TIMED, **params}, ((2,),)).build())


def test_linear_system_with_too_little_precision_is_explained():
    # 轉折頻率很低的二階系統以標準型表示時，係數是接近的大數。
    params = {"a": [[1.999, 1], [-0.999001, 0]], "b": [1e-6, 0], "c": [1, 0]}
    ((block, reason),) = reasons(one(SPACE, {**TIMED, **params}))
    assert block == "控制器 › 模組3" and "單精度" in reason and "超過 0.001 倍" in reason
    # 相同的系統以位置與速度表示時可以使用
    params = {"a": [[1, 1e-3], [-1e-3, 0.998]], "b": [0, 1e-3], "c": [1, 0]}
    generate_controller(*one(SPACE, {**TIMED, **params}).build())


def test_memory_of_the_state_blocks():
    def memory(type_id, params, shapes, held):
        return generate_controller(*one(type_id, params, shapes).build()).memory - 4 * held

    accumulate = 4  # 輔助函數的 sum
    # 3 個狀態、初值與新的值，2 個補償；輸出 1 個。係數不占用記憶體。
    system = {**TIMED, **SYSTEM, "b": [1, 0, 0.5], "c": [1, 0, 2]}
    assert memory(SPACE, system, ((),), 1) == 4 * (3 + 3 + 3 + 2 + 1) + accumulate
    # 限制之前與之後的輸出；積分、初值不占用（各元素相同），補償與誤差各 2 個。
    feedback = {**INTEGRAL, **TWO, "integral_gain": [[1, 0], [-0.5, 2]]}
    assert memory(FEEDBACK, feedback, (V, (2,), (2,)), 7) == 4 * (2 + 2 + 2 + 2 + 2) + accumulate


# --- 濾波器 ---


def filtered(design, **options):
    """只含一個濾波器的控制器，由設計的結果建立。"""
    harness = Harness()
    a = harness.input()
    node = add_filter(harness.inner, design)
    if options:
        harness.inner.set_params(node, options)
    harness.inner.connect(a, (node, "u"))
    harness.output((node, "y"))
    return harness


@needs_compiler
@pytest.mark.parametrize(
    ("type_id", "params"),
    [
        (SECTIONS, {"sections": DELAYED}),
        (SECTIONS, {"sections": DELAYED[1:]}),
        (SECTIONS, {"sections": DELAYED[:2]}),
        (FIR, {"coefficients": [0, 0.5, 0.25]}),
    ],
)
def test_feedback_through_a_delayed_filter(tmp_path, type_id, params):
    # 輸出不需要目前的輸入，因此可以直接接成回授；程式必須先算出濾波器的輸出，才有它的輸入。
    harness = Harness()
    a = harness.input()
    total = harness.add(SUM, {"signs": "+-"}, a)
    node = harness.add(type_id, {**TIMED, **params, "initial": "zero"}, total)
    harness.inner.connect(node, (total[0], "u2"))
    harness.output(node)
    harness.output(total)
    check(harness, tmp_path)


@needs_compiler
@pytest.mark.parametrize("band", ["lowpass", "highpass", "bandpass", "bandstop"])
def test_filters_match_scipy_without_the_engine(tmp_path, band):
    edges = (0.4, 1.1) if band.startswith("band") else 0.6
    design = design_iir(Band[band.upper()], edges, 1 / PERIOD, 4)
    u = np.random.default_rng(2).normal(size=500)
    code = generate_controller(*filtered(design, initial="zero").build())
    expected = scipy.signal.sosfilt(np.array(design.sections), u)
    np.testing.assert_allclose(Compiled(code, tmp_path).run(u)[:, 0], expected, 0, 1e-12)


@needs_compiler
def test_single_precision_error_is_within_the_estimate(tmp_path):
    """單精度和雙精度的差不超過估計值，而估計值也不會離譜地大。"""
    cases = [
        (band, family, order, cutoff)
        for band in ("lowpass", "highpass", "bandpass", "bandstop")
        for family, order in (("butterworth", 1), ("butterworth", 2), ("chebyshev", 4))
        for cutoff in (2e-4, 5e-3, 0.1, 0.44)
    ]

    def run(item):
        number, (band, family, order, cutoff) = item
        edges = (cutoff, 1.3 * cutoff) if cutoff < 0.4 else (cutoff, cutoff + 0.04)
        edges = np.array(edges if band.startswith("band") else cutoff) / PERIOD
        design = design_iir(
            Band[band.upper()],
            edges.tolist(),
            1 / PERIOD,
            order,
            family=Family[family.upper()],
            ripple=1.0 if family == "chebyshev" else None,
        )
        estimate = _single_precision_error(design.sections)
        harness = filtered(design)
        if estimate > FILTER_TOLERANCE:
            assert any("單精度" in reason for _, reason in reasons(harness))
            return False
        code = generate_controller(*harness.build())
        count = int(np.clip(20 / cutoff, 2000, 100_000))
        t, rng = np.arange(count), np.random.default_rng(number)
        kinds = [Compiled(code, tmp_path / str(number), real) for real in ("float", "double")]
        errors = []
        for u in (
            0.4 + 0.6 * np.sin(2 * np.pi * cutoff * 0.3 * t),
            np.sin(2 * np.pi * cutoff * 1.05 * t),
            np.where(np.sin(np.pi * cutoff / 3 * t + 0.1) > 0, 1.0, -1.0),
            rng.uniform(-1, 1, count),
        ):
            single, double = (compiled.run(u) for compiled in kinds)
            errors.append(np.abs(single - double).max())
        assert max(errors) <= estimate <= 1000 * max(errors), (item, errors, estimate)
        return True

    with ThreadPoolExecutor(4) as pool:
        accepted = list(pool.map(run, enumerate(cases)))
    assert 30 <= sum(accepted) < len(cases)


@needs_compiler
def test_estimate_covers_a_very_narrow_band(tmp_path, monkeypatch):
    # 頻帶極窄時，誤差來自係數的捨入改變了頻帶，而不是隨機的捨入。這種濾波器平常會被拒絕。
    monkeypatch.setattr(controller_code, "FILTER_TOLERANCE", 1.0)
    for number, center in enumerate((0.05, 0.11, 0.23, 0.31)):
        edges = [(center + d) / PERIOD for d in (-1e-5, 1e-5)]
        design = design_iir(Band.BANDPASS, edges, 1 / PERIOD, 1)
        code = generate_controller(*filtered(design).build())
        u = np.sin(2 * np.pi * center * np.arange(100_000))
        single, double = (
            Compiled(code, tmp_path / str(number), r).run(u) for r in ("float", "double")
        )
        error = np.abs(single - double).max()
        estimate = _single_precision_error(design.sections)
        assert FILTER_TOLERANCE < estimate and error <= estimate <= 1000 * error


def test_estimate_does_not_depend_on_the_gain():
    sections = np.array(design_iir(Band.HIGHPASS, 0.02, 1 / PERIOD, 3).sections)
    estimate = _single_precision_error(sections)
    sections[0, :3] *= 1000  # 誤差和輸出一起放大，比例不變
    assert _single_precision_error(sections) == pytest.approx(estimate, rel=1e-9)


@needs_compiler
def test_low_cutoff_keeps_its_accuracy_in_single_precision(tmp_path):
    # 截止頻率是取樣率的 1/5000。逐項相減的寫法在單精度的誤差大得多，因此才改為累加差值。
    design = design_iir(Band.LOWPASS, 2e-3, 1 / PERIOD, 2)
    u = np.ones(40_000)
    code = generate_controller(*filtered(design, initial="zero").build())
    exact = scipy.signal.sosfilt(np.array(design.sections), u)
    direct = scipy.signal.sosfilt(design.sections.astype("f4"), u.astype("f4"))
    error = np.abs(Compiled(code, tmp_path, "float").run(u)[:, 0] - exact).max()
    assert error < 1e-4 < 0.01 * np.abs(direct - exact).max()


@needs_compiler
def test_first_value_is_held_in_single_precision(tmp_path):
    for number, band in enumerate(("lowpass", "highpass", "bandstop")):
        design = design_iir(Band[band.upper()], (0.5, 1.0) if band == "bandstop" else 0.5, 10.0, 3)
        code = generate_controller(*filtered(design).build())
        y = Compiled(code, tmp_path / str(number), "float").run(np.full(2000, 0.3))
        np.testing.assert_allclose(y, 0 if band == "highpass" else 0.3, 0, 1e-6)


@needs_compiler
def test_fir_design_and_long_average_in_single_precision(tmp_path):
    design = design_fir(Band.LOWPASS, 1.0, 10.0, transition=1.0)
    u = np.random.default_rng(3).normal(size=3000)
    code = generate_controller(*filtered(design, initial="zero").build())
    expected = np.convolve(u, design.numerator)[: len(u)]
    y = Compiled(code, tmp_path / "fir", "float").run(u)[:, 0]
    np.testing.assert_allclose(y, expected, 0, 5e-6)

    code = generate_controller(*one(AVERAGE, {**TIMED, "count": 1000}).build())
    sums = np.concatenate(([0], np.cumsum(u + 5)))
    first = np.maximum(np.arange(len(u)) - 999, 0)
    expected = (sums[1:] - sums[first]) / (np.arange(len(u)) + 1 - first)
    y = Compiled(code, tmp_path / "average", "float").run(u + 5)[:, 0]
    np.testing.assert_allclose(y, expected, 1e-5)


@needs_compiler
def test_section_with_no_output(tmp_path):
    params = {**TIMED, "sections": [[0, 0, 0, 1, -0.5, 0], [1, 0, 0, 1, 0, 0]]}
    code = generate_controller(*one(SECTIONS, params, (V,)).build())
    assert Compiled(code, tmp_path).step([1, 2, 3]) == [0, 0, 0]


def test_too_little_precision_is_explained():
    params = {**TIMED, "band": "highpass", "order": 4, "cutoff": 0.001}
    ((block, reason),) = reasons(one(FILTER, params))
    assert block == "控制器 › 模組3" and "單精度" in reason and "超過 0.001 倍" in reason
    generate_controller(*one(FILTER, {**params, "cutoff": 0.1}).build())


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


def test_memory_of_the_signal_blocks():
    def memory(type_id, params):
        # 扣除零階保持的輸出與模組的輸出，各 3 個數值。
        return generate_controller(*one(type_id, {**TIMED, **params}, (V,)).build()).memory - 24

    # 各元素：輸入與兩個區段的（差，值）；另有一個旗標與計算時的 du、u、d。
    assert memory(FILTER, {"order": 4}) == 3 * 6 * 4 + 1 + 12
    # 前 4 筆、4 個係數與總和，另有一個旗標。
    assert memory(FIR, {"coefficients": [1, 2, 3, 4, 5]}) == 3 * 4 * 4 + 4 * 4 + 12 + 1
    assert memory(AVERAGE, {"count": 5}) == 3 * 4 * 4 + 12 + 2


def test_memory_of_the_encoder_reading():
    def memory(span):
        return generate_controller(*one(READING, {**TIMED, "span": span}).build()).memory

    # 零階保持與兩個輸出；計數、累計與捨去的部分，旗標；移動量、目前的累計與累加時的和。
    assert memory(1) == 3 * 4 + 3 * 4 + 1 + 3 * 4
    assert memory(10) == memory(1) + 9 * 4 + 4  # 先前的移動量與它們的和


def test_too_much_memory_names_the_largest_block():
    harness = Harness()
    a = harness.input(V)
    b = harness.add(AVERAGE, {**TIMED, "count": 10}, a)
    harness.output(harness.add(AVERAGE, {**TIMED, "count": 9000}, b))
    ((block, reason),) = reasons(harness)
    assert block == "控制器 › 模組4"
    assert f"{MAX_MEMORY:,}" in reason and f"{12 * 8999 + 12 + 2 + 12:,}" in reason
    assert generate_controller(*one(AVERAGE, {**TIMED, "count": 8000}, (V,)).build()).memory < 1e5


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
