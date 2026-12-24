"""Python 函數模組：數值、錯誤訊息，以及未經同意不執行任何自訂程式碼。"""

import gc
import json
import math
import sys
import warnings
import weakref
from textwrap import dedent

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from labcontrol.blocks.custom import CodeError, PythonFunction
from labcontrol.blocks.library import load_library
from labcontrol.core.block import InitContext
from labcontrol.core.model import Model, ModelError
from labcontrol.core.modelfile import dump_model, load_model, parse_model, save_model
from labcontrol.core.spec import ParameterError
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
KIND = "labcontrol.custom.python_function"


def make(code, shapes=((),), **params):
    """建立模組並開始執行，不經過模型。"""
    block = PythonFunction("函數", {"code": dedent(code), "inputs": len(shapes), **params})
    block.initialize(InitContext(tuple(shapes)))
    return block


def call(block, *u, t=0.0):
    return block.outputs(t, u, np.zeros(0), np.zeros(0))


def body(expression):
    return f"def outputs(t, u, p):\n    return {expression}\n"


def approve(model):
    model.approve_code(model.pending_code)


def custom_model(code, inputs=1, **params):
    """正弦 → 函數 → 示波器。"""
    model = Model(LIBRARY)
    block = model.add(KIND, "函數", {"code": dedent(code), "inputs": inputs, **params})
    for i in range(1, inputs + 1):
        source = model.add("labcontrol.sources.sine", f"來源 {i}", {"frequency": i})
        model.connect((source, "y"), (block, f"u{i}"))
    ports = model.node(block).block.output_ports
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": len(ports)})
    for i in range(1, len(ports) + 1):
        model.connect((block, f"y{i}"), (scope, f"u{i}"))
    return model, block


def run(model, stop="1", step="0.01", solver="rk4", **options):
    with Simulation(compile_model(model), step, solver, **options) as sim:
        sim.run(stop)
    return sim.result["示波器"]


# --- 數值 ---


def test_default_code_is_a_gain():
    block = PythonFunction("函數", {"values": [2.5]})
    block.initialize(InitContext(((),)))
    (y,) = call(block, np.float64(3))
    assert y == 7.5 and type(y) is np.float64


def test_time_inputs_parameters_and_preloaded_modules():
    block = make(
        body("math.exp(-p[0] * t) * np.dot(u[0], u[1]) + p[1]"), ((3,), (3,)), values=[2, 5]
    )
    (y,) = call(block, np.array([1.0, 2, 3]), np.array([4.0, 5, 6]), t=0.5)
    assert y == pytest.approx(math.exp(-1) * 32 + 5, rel=1e-15)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3)])
def test_output_can_follow_the_input(shape):
    block = make(body("u[0] ** 2 + u[1]"), (shape, ()), sizes=[0])
    u = np.arange(6.0)[: math.prod(shape)].reshape(shape)[()]
    (y,) = call(block, u, np.float64(1))
    assert np.shape(y) == shape and np.array_equal(y, u**2 + 1)


def test_several_outputs_with_different_sizes():
    block = make(body("[u[0].sum(), (1, 2, 3), u[0]]"), ((2,),), sizes=[1, 3, 0])
    a, b, c = call(block, np.array([4.0, 5]))
    assert a == 9 and b.tolist() == [1, 2, 3] and c.tolist() == [4, 5]
    assert all(np.asarray(x).dtype == np.float64 for x in (a, b, c))


def test_fixed_outputs_accept_inputs_of_different_shapes():
    block = make(body("u[0] @ u[1]"), ((2, 3), (3,)), sizes=[2])
    (y,) = call(block, np.arange(6.0).reshape(2, 3), np.ones(3))
    assert y.tolist() == [3, 12]


def test_no_input_works_as_a_source():
    model, _ = custom_model(body("t ** 2"), inputs=0)
    approve(model)
    record = run(model)
    assert np.array_equal(record.values, record.time**2)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_same_as_built_in_blocks(solver):
    model, block = custom_model(body("u[0] * u[1]"), inputs=2)
    product = model.add("labcontrol.math.product", "乘除")
    scope = model.add("labcontrol.output.scope", "比對")
    for link in model.connections:
        if link.target.block_id == block:
            model.connect(link.source, (product, link.target.port))
    model.connect((product, "y"), (scope, "u1"))
    approve(model)
    with Simulation(compile_model(model), "0.01", solver) as sim:
        sim.run(1)
    assert np.array_equal(sim.result["示波器"].values, sim.result["比對"].values)


def test_nonlinear_feedback_against_scipy():
    """凡得波振盪器：x'' = μ(1 − x²)x' − x，和 SciPy 的獨立積分比對。"""
    model = Model(LIBRARY)
    code = body("(u[0][1], p[0] * (1 - u[0][0] ** 2) * u[0][1] - u[0][0])")
    block = model.add(KIND, "函數", {"code": code, "sizes": [2], "values": [1.5]})
    state = model.add("labcontrol.continuous.integrator", "狀態", {"initial_value": [2, 0]})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((block, "y1"), (state, "u"))
    model.connect((state, "y"), (block, "u1"))
    model.connect((state, "y"), (scope, "u1"))
    approve(model)
    exact = solve_ivp(
        lambda t, x: [x[1], 1.5 * (1 - x[0] ** 2) * x[1] - x[0]],
        (0, 10),
        [2, 0],
        "Radau",
        t_eval=np.linspace(0, 10, 101),
        rtol=1e-11,
        atol=1e-12,
    ).y.T
    # 兩邊的方法不同；容許誤差取求解器相對容許誤差的約 100 倍，因為誤差會累積。
    record = run(model, 10, "0.1", "dop853", rtol=1e-10, atol=1e-11)
    assert np.abs(record.values - exact).max() < 1e-8


def test_inherits_discrete_sample_time():
    model = Model(LIBRARY)
    clock = model.add("labcontrol.sources.clock")
    hold = model.add("labcontrol.discrete.zero_order_hold", None, {"period": 0.25})
    block = model.add(KIND, "函數", {"code": body("t + 10 * u[0]")})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((clock, "y"), (hold, "u"))
    model.connect((hold, "y"), (block, "u1"))
    model.connect((block, "y1"), (scope, "u1"))
    approve(model)
    record = run(model, 1, "0.05")
    assert record.time.tolist() == [0, 0.25, 0.5, 0.75, 1]
    assert record.values.tolist() == [0, 2.75, 5.5, 8.25, 11]


def test_division_by_zero_with_signals_gives_infinity():
    model, _ = custom_model(body("1 / (u[0] * 0)"))
    approve(model)
    with np.errstate(all="raise"):  # 引擎自行關閉 NumPy 的警告
        assert not np.isfinite(run(model).values).any()


# --- 與其他模組及前一次模擬互不影響 ---


def test_code_cannot_change_input_signals():
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", None, {"value": [1, 2]})
    block = model.add(
        KIND,
        "函數",
        {"code": "def outputs(t, u, p):\n    u[0][0] = 9\n    return u[0]", "sizes": [2]},
    )
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (block, "u1"))
    model.connect((block, "y1"), (scope, "u1"))
    approve(model)
    with pytest.raises(CodeError, match="第 2 行.*read-only"):
        run(model)


def test_inputs_are_read_only_even_when_the_signal_is_not():
    u = np.array([1.0, 2])
    block = make("def outputs(t, u, p):\n    u[0][:] = 0\n    return u[0]", ((2,),), sizes=[2])
    with pytest.raises(CodeError):
        call(block, u)
    assert u.tolist() == [1, 2] and u.flags.writeable


def test_returned_array_is_copied():
    block = make(
        """\
        buffer = np.zeros(2)
        def outputs(t, u, p):
            buffer[:] = t
            return buffer
        """,
        ((),),
        sizes=[2],
    )
    (first,) = call(block, 0.0, t=1.0)
    (second,) = call(block, 0.0, t=2.0)
    assert first.tolist() == [1, 1] and second.tolist() == [2, 2]


def test_every_run_starts_with_fresh_globals():
    code = """\
        count = 0
        def outputs(t, u, p):
            global count
            count += 1
            return count
        """
    model, _ = custom_model(code)
    approve(model)
    simulation = Simulation(compile_model(model), "0.1", "euler")
    runs = []
    for _ in range(2):
        simulation.start()
        simulation.run(1)
        runs.append(simulation.result["示波器"].values.tolist())
    simulation.close()
    assert runs[0] == runs[1] and runs[0][0] == 1


def test_ending_a_simulation_releases_the_data():
    block = make("class Data: pass\ndata = Data()\ndef outputs(t, u, p):\n    return 0.0")
    held = weakref.ref(block._function.__globals__["data"])
    block.terminate()
    gc.collect()
    assert held() is None


def test_code_does_not_inherit_future_imports():
    """本專案的模組使用 ``from __future__ import annotations``，不可影響使用者的程式碼。"""
    block = make(
        "def outputs(t: float, u, p):\n    return outputs.__annotations__['t'] is float and 1.0"
    )
    assert call(block, 0.0) == (1.0,)


# --- 調整參數 ---


def test_values_can_be_tuned_without_recompiling(monkeypatch):
    model, block = custom_model(body("p[0]"), values=[1, 2])
    approve(model)
    simulation = Simulation(compile_model(model), "0.5")
    simulation.start()
    monkeypatch.setattr(PythonFunction, "_compile", lambda *_: pytest.fail("不需要重新編譯"))
    simulation.advance()
    simulation.tune(block, {"values": [7, 2]})
    simulation.advance()
    with pytest.raises(ParameterError, match="有 2 個，執行中不能改成 1 個"):
        simulation.tune(block, {"values": [7]})
    assert simulation.running
    simulation.close()
    assert simulation.result["示波器"].values.tolist() == [1, 1, 7]


def test_code_and_ports_cannot_change_while_running():
    model, block = custom_model(body("1.0"))
    approve(model)
    simulation = Simulation(compile_model(model), "0.5")
    simulation.start()
    for change in ({"code": body("2.0")}, {"inputs": 2}, {"sizes": [1, 1]}):
        with pytest.raises(ParameterError, match="不能在執行中調整"):
            simulation.tune(block, change)
    simulation.advance()
    simulation.close()
    assert simulation.result["示波器"].values.tolist() == [1, 1]


# --- 錯誤訊息 ---


def test_exception_names_the_block_and_line():
    code = """\
        def helper(x):
            return 1 / x

        def outputs(t, u, p):
            if t < 0.5:
                return 0.0
            return helper(0)
        """
    model, _ = custom_model(code)
    approve(model)
    simulation = Simulation(compile_model(model), "0.25")
    with pytest.raises(CodeError) as caught:
        simulation.run(1)
    error = caught.value
    assert (error.block, error.line) == ("函數", 2)
    assert "第 2 行發生例外（ZeroDivisionError：division by zero）" in error.reason
    assert "這一行是：return 1 / x" in error.reason
    assert isinstance(error.__cause__, ZeroDivisionError)
    assert not simulation.running
    assert simulation.result["示波器"].time.tolist() == [0, 0.25]  # 之前的資料仍可取得


def test_exception_inside_a_library_points_to_the_calling_line():
    block = make("def outputs(t, u, p):\n    a = np.eye(2)\n    return np.linalg.inv(a * 0)[0, 0]")
    with pytest.raises(
        CodeError, match="第 3 行發生例外（LinAlgError：Singular matrix）"
    ) as caught:
        call(block, 0.0)
    assert caught.value.line == 3


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_value_error_during_integration_is_not_mistaken_for_divergence(solver):
    model = Model(LIBRARY)
    code = "def outputs(t, u, p):\n    return math.sqrt(0.5 - t) + 0 * u[0]"
    block = model.add(KIND, "函數", {"code": code})
    state = model.add("labcontrol.continuous.integrator", "狀態")
    model.connect((block, "y1"), (state, "u"))
    model.connect((state, "y"), (block, "u1"))
    approve(model)
    with (
        pytest.raises(CodeError, match="第 2 行發生例外（ValueError"),
        Simulation(compile_model(model), "0.2", solver) as simulation,
    ):
        simulation.run(1)


@pytest.mark.parametrize("statement", ["raise SystemExit", "exit()", "import no_such_package"])
def test_top_level_failure(statement):
    with pytest.raises(CodeError, match="第 2 行發生例外") as caught:
        make(f"x = 1\n{statement}\n{body('0.0')}")
    assert (caught.value.block, caught.value.line) == ("函數", 2)


def test_keyboard_interrupt_is_not_swallowed():
    block = make("def outputs(t, u, p):\n    raise KeyboardInterrupt")
    with pytest.raises(KeyboardInterrupt):
        call(block, 0.0)


def test_exception_without_usable_text():
    code = """\
        class Broken(Exception):
            def __str__(self):
                raise RuntimeError
        def outputs(t, u, p):
            raise Broken
        """
    with pytest.raises(CodeError, match="第 5 行發生例外（Broken）"):
        call(make(code), 0.0)
    long = make("def outputs(t, u, p):\n    raise ValueError('長\\n' * 1000)")
    with pytest.raises(CodeError) as caught:
        call(long, 0.0)
    assert len(caught.value.reason) < 400 and "\n" not in caught.value.reason


@pytest.mark.parametrize(
    "code", ["", "x = 1", "outputs = 3", "def output(t, u, p):\n    return 0.0"]
)
def test_missing_function(code):
    with pytest.raises(CodeError, match="沒有定義函數 outputs"):
        make(code)


def test_wrong_arguments():
    block = make("def outputs(t, u):\n    return 0.0")
    with pytest.raises(CodeError, match="takes 2 positional arguments") as caught:
        call(block, 0.0)
    assert caught.value.line is None and "def outputs(t, u, p):" in caught.value.fix


@pytest.mark.parametrize(
    ("expression", "sizes", "message"),
    [
        ("None", [1], "None（可能漏寫 return）"),
        ("u[0] > 0", [1], "bool"),
        ("1j", [1], "complex"),
        ("'3'", [1], "str"),
        ("[[1], [1, 2]]", [2], "list"),
        ("(1.0,)", [1], "需要純量，但函數 outputs 回傳長度 1 的向量"),
        ("1.0", [3], "需要長度 3 的向量，但函數 outputs 回傳純量"),
        ("[1, 2]", [3], "需要長度 3 的向量，但函數 outputs 回傳長度 2 的向量"),
        ("[1, 2]", [0], "需要純量，但函數 outputs 回傳長度 2 的向量"),
        ("1.0", [1, 1], "有 2 個輸出，但函數 outputs 回傳型別 float"),
        ("None", [1, 1], "有 2 個輸出，但函數 outputs 回傳 None"),
        ("(1, 2, 3)", [1, 1], "有 2 個輸出，但函數 outputs 回傳3 個值"),
        ("(1, [2, 3])", [1, 1], "輸出「y2」需要純量"),
    ],
)
def test_wrong_return_value(expression, sizes, message):
    block = make(body(expression), sizes=sizes)
    with pytest.raises(CodeError) as caught:
        call(block, np.float64(1))
    assert message in caught.value.reason and caught.value.block == "函數"


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("def outputs(t, u, p):\n    return (1", "第 2 行語法錯誤.*這一行是：return \\(1"),
        ("x = 1\r\ny = = 2", "第 2 行語法錯誤.*這一行是：y = = 2"),
        ("def outputs(t, u, p):\nreturn 1", "第 2 行語法錯誤"),
        ("return 1", "第 1 行語法錯誤"),
        ("x = 1\0", "語法錯誤|無法處理的字元"),
        ("x = '\ud800'", "無法處理的字元"),
        ("x = " + "(" * 5000 + ")" * 5000, "語法錯誤|結構過深"),
        ("x = " + "-" * 100_000 + "1", "語法錯誤|結構過深"),
    ],
)
def test_syntax_error_is_found_when_editing(code, message):
    with pytest.raises(ParameterError, match=message) as caught:
        PythonFunction("函數", {"code": code})
    assert caught.value.block == "函數"


def test_harmless_syntax_warnings_are_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PythonFunction("函數", {"code": "pattern = '\\d'"})


@pytest.mark.parametrize(
    "params",
    [
        {"inputs": 33},
        {"inputs": -1},
        {"sizes": [1.5]},
        {"sizes": [-1]},
        {"sizes": [1] * 33},
        {"sizes": []},
        {"code": 3},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ParameterError) as caught:
        PythonFunction("函數", params)
    assert caught.value.block == "函數"


# --- 信任機制 ---

# 任何位置的程式碼被執行都會留下紀錄：最外層、裝飾器、預設引數、類別內容與註記。
SPY = """\
import sys
sys.labcontrol_spy.append("頂層")
def note(x):
    sys.labcontrol_spy.append(x)
    return lambda f: f
class A:
    note("類別")
@note("裝飾器")
def outputs(t: note("註記"), u, p, extra=note("預設引數")):
    sys.labcontrol_spy.append("呼叫")
    return 1.0
"""


@pytest.fixture
def spy(monkeypatch):
    executed = []
    monkeypatch.setattr(sys, "labcontrol_spy", executed, raising=False)
    return executed


def test_nothing_runs_without_consent(spy, tmp_path):
    original, _ = custom_model(SPY)
    path = tmp_path / "unknown.lcmodel"
    save_model(path, original)
    approve(original)  # 對原本模型的同意不隨檔案傳遞
    model = load_model(path, LIBRARY).model
    (block,) = model.pending_code
    model.rename(block, "改名")
    model.set_params(block, {"values": [2]})
    result = model.check()
    assert [p.error.reason for p in result.errors] == ["含有自訂程式碼，尚未同意執行"]
    assert result.errors[0].block_id == block and result.errors[0].error.block == "改名"
    with pytest.raises(CompileError, match="尚未同意執行"):
        compile_model(model)
    save_model(path, model)
    parse_model(dump_model(model), LIBRARY)
    str(model.node(block).block), repr(model.pending_code)
    assert spy == []

    assert dict(model.pending_code) == {block: SPY}
    model.approve_code(model.pending_code)
    assert not model.pending_code and model.check().ok
    plan = compile_model(model)
    assert spy == []  # 編譯模型也不執行，開始模擬才執行
    with Simulation(plan, 1) as simulation:
        simulation.start()
    assert set(spy) >= {"頂層", "類別", "裝飾器", "預設引數", "呼叫"}  # 確認上面的檢查有效


def test_consent_is_not_stored_in_the_file():
    model, _ = custom_model(body("1.0"))
    before = dump_model(model)
    approve(model)
    assert dump_model(model) == before
    assert parse_model(before, LIBRARY).model.pending_code


def test_changed_code_needs_consent_again():
    first, second = body("1.0"), body("2.0")
    model, block = custom_model(first)
    approve(model)
    model.set_params(block, {"values": [3]})
    model.rename(block, "其他名稱")
    assert not model.pending_code
    model.set_params(block, {"code": second})
    assert dict(model.pending_code) == {block: second}
    model.set_params(block, {"code": first})  # 改回看過的內容
    assert not model.pending_code


def test_consent_only_covers_the_code_that_was_shown():
    model, block = custom_model(body("1.0"))
    shown = dict(model.pending_code)
    other = model.add(KIND, "另一個", {"code": body("3.0")})
    model.set_params(block, {"code": body("2.0")})
    with pytest.raises(ModelError, match="程式碼與同意的內容不同"):
        model.approve_code(shown)
    # 有一個不符就全部不生效。
    with pytest.raises(ModelError):
        model.approve_code({other: body("3.0"), block: body("1.0")})
    assert set(model.pending_code) == {block, other}
    model.approve_code({other: body("3.0")})
    assert set(model.pending_code) == {block}


def test_blocks_without_code_cannot_be_approved():
    model = Model(LIBRARY)
    clock = model.add("labcontrol.sources.clock")
    assert not model.pending_code
    with pytest.raises(ModelError):
        model.approve_code({clock: "x = 1"})


def test_file_with_syntax_error_opens_and_can_be_repaired():
    model, block = custom_model(body("1.0"))
    data = json.loads(dump_model(model))
    next(b for b in data["blocks"] if b["id"] == block)["params"]["code"] = "def ("
    opened = parse_model(json.dumps(data), LIBRARY).model
    assert any("第 1 行語法錯誤" in p.error.reason for p in opened.check().errors)
    assert opened.node(block).params["code"] == "def ("
    opened.set_params(block, {"code": body("4.0")})
    assert set(opened.pending_code) == {block}
    approve(opened)
    assert set(run(opened).values) == {4}
