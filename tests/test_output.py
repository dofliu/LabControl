"""輸出模組與模擬結果。預期值來自有理數列舉、解析解，或以 on_step 另外記下的訊號。"""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from labcontrol.blocks import output
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, Recording
from labcontrol.core.errors import SpecError
from labcontrol.core.model import Model, Severity
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.spec import BlockSpec, ParameterError, PortSpec
from labcontrol.core.units import Temperature, UnitError
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.recording import RecordingLimitWarning, ResultError
from labcontrol.engine.simulation import DivergenceError, Simulation

CLOCK = ("sources.clock", {})
MODE = EnumSpec("模式", {0: "停止", 1: "運轉"})


def build(blocks, links):
    """``blocks``：名稱 → (類型, 參數)；``links``：(來源, 目標, 目標埠)。"""
    model = Model(load_library())
    ids = {name: model.add(f"labcontrol.{kind}", name, p) for name, (kind, p) in blocks.items()}
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    return model, ids


def clock_scope(**params):
    return build({"時鐘": CLOCK, "示波器": ("output.scope", params)}, [("時鐘", "示波器", "u1")])[0]


def run(model, step, stop, solver="rk4", on_step=None):
    with Simulation(compile_model(model), step, solver) as sim:
        sim.run(stop, on_step)
    return sim.result


# --- 內容 ---


@pytest.mark.parametrize("solver", ["euler", "rk4", "rk45", "dop853", "radau"])
def test_records_every_signal_with_name_and_unit(solver):
    blocks = {
        "時鐘": CLOCK,
        "常數": ("sources.constant", {"value": [[1, 2, 3], [4, 5, 6]]}),
        "門檻": ("sources.constant", {"value": 0.35}),
        "比較": ("logic.compare", {"operator": ">="}),
        "示波器": ("output.scope", {"inputs": 3}),
    }
    links = [("時鐘", "比較", "u1"), ("門檻", "比較", "u2"), ("時鐘", "示波器", "u1")]
    links += [("常數", "示波器", "u2"), ("比較", "示波器", "u3")]
    model, ids = build(blocks, links)
    seen = []
    record = run(model, "0.1", 1, solver, lambda s: seen.append((s.time, s.signals)))["示波器"]
    assert np.array_equal(record.time, [t for t, _ in seen])
    clock, constant, compare = record.series
    assert [s.name for s in record.series] == ["時鐘", "常數", "比較"]
    assert [s.source.block_id for s in record.series] == [ids["時鐘"], ids["常數"], ids["比較"]]
    assert [s.unit for s in record.series] == ["s", None, None]
    assert [s.values.dtype for s in record.series] == [np.float64, np.float64, np.bool_]
    assert constant.values.shape == (len(seen), 2, 3)
    assert np.array_equal(constant.values, [[[1, 2, 3], [4, 5, 6]]] * len(seen))
    assert np.array_equal(clock.values, record.time)
    assert np.array_equal(compare.values, record.time >= 0.35)
    assert (record.dropped, record.block_id, record.variable) == (0, ids["示波器"], None)


def test_variable_step_adds_the_crossing_time():
    """步階在 0.37 s：定步長 11 筆，變步長多一筆，且該筆已是跳變後的值。"""
    blocks = {"步階": ("sources.step", {"step_time": 0.37}), "記錄": ("output.to_workspace", {})}
    model, _ = build(blocks, [("步階", "記錄", "u")])
    grid = [k / 10 for k in range(11)]
    assert np.array_equal(run(model, "0.1", 1).variables["data"].time, grid)
    record = run(model, "0.1", 1, "rk45").variables["data"]
    assert np.allclose(record.time, sorted([*grid, 0.37]), rtol=0, atol=1e-14)
    assert np.array_equal(record.values, [0] * 4 + [1] * 8)
    assert (np.diff(record.time) > 0).all()


def test_decimation_skips_crossings_and_keeps_equal_spacing():
    blocks = {
        "步階": ("sources.step", {"step_time": 0.37}),
        "記錄": ("output.to_workspace", {"every": 2}),
    }
    model, _ = build(blocks, [("步階", "記錄", "u")])
    record = run(model, "0.1", 1, "rk45").variables["data"]
    assert np.array_equal(record.time, [0, 0.2, 0.4, 0.6, 0.8, 1])
    assert np.array_equal(record.values, [0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize("every", [1, 3])
@pytest.mark.parametrize(("period", "offset"), [("0.3", "0"), ("0.3", "0.1"), ("0.25", "0.2")])
def test_discrete_input_is_recorded_at_its_sample_times(period, offset, every, solver):
    """同時有步階造成的零交越，不可影響離散訊號的紀錄。"""
    blocks = {
        "時鐘": CLOCK,
        "保持": (
            "discrete.zero_order_hold",
            {"period": float(period), "offset": float(offset)},
        ),
        "記錄": ("output.to_workspace", {"every": every}),
        "步階": ("sources.step", {"step_time": 0.37}),
        "終端": ("output.terminator", {}),
    }
    links = [("時鐘", "保持", "u"), ("保持", "記錄", "u"), ("步階", "終端", "u")]
    record = run(build(blocks, links)[0], "0.05", 5, solver).variables["data"]
    expected, k = [], 0
    while (t := Fraction(offset) + k * Fraction(period)) <= 5:
        expected.append(float(t))
        k += every
    assert np.array_equal(record.time, expected)
    assert np.array_equal(record.values, expected)


def test_mixed_inputs_are_recorded_continuously():
    blocks = {
        "時鐘": CLOCK,
        "保持": ("discrete.zero_order_hold", {"period": 0.5}),
        "示波器": ("output.scope", {"inputs": 2}),
    }
    links = [("時鐘", "保持", "u"), ("時鐘", "示波器", "u1"), ("保持", "示波器", "u2")]
    record = run(build(blocks, links)[0], "0.25", 1)["示波器"]
    assert np.array_equal(record.time, [0, 0.25, 0.5, 0.75, 1])
    assert np.array_equal(record.series[1].values, [0, 0, 0.5, 0.5, 1])


def test_result_matches_the_analytic_response():
    blocks = {
        "輸入": ("sources.constant", {"value": 1}),
        "系統": ("continuous.transfer_function", {}),
        "記錄": ("output.to_workspace", {"variable": "響應"}),
    }
    model, _ = build(blocks, [("輸入", "系統", "u"), ("系統", "記錄", "u")])
    record = run(model, "0.01", 5).variables["響應"]
    # RK4 的整體誤差約 h⁴/120 ≈ 1e-10。
    assert np.allclose(record.values, 1 - np.exp(-record.time), rtol=0, atol=1e-9)


# --- 筆數上限 ---


@pytest.mark.parametrize("total", [1, 6, 7, 8, 13, 14, 15, 40])
@pytest.mark.parametrize("keep", ["latest", "first"])
def test_limit(keep, total):
    model = clock_scope(limit=7, keep=keep)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(model, 1, total - 1)
    record = result["示波器"]
    times = list(range(total))
    assert record.time.tolist() == (times[-7:] if keep == "latest" else times[:7])
    assert np.array_equal(record.values, record.time)
    assert record.dropped == max(0, total - 7)
    if total <= 7:
        assert not caught and not result.problems
        return
    assert [w.category for w in caught] == [RecordingLimitWarning]  # 每次執行只提醒一次
    assert "模組「示波器」" in str(caught[0].message) and "7 筆" in str(caught[0].message)
    (problem,) = result.problems
    assert (problem.severity, problem.block_id) == (Severity.WARNING, record.block_id)
    lost = "最早的" if keep == "latest" else "後來的"
    assert f"沒有保留{lost} {total - 7} 筆資料" in problem.error.reason
    assert problem.error.block == "示波器" and "筆數上限" in problem.error.fix


@pytest.mark.parametrize("limit", [1023, 1024, 1025, 3000, 10_000])
def test_buffer_growth(limit):
    """緩衝區由 1024 筆開始成長；資料跨過各個界線都要正確。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Simulation(compile_model(clock_scope(limit=limit)), "0.001") as sim:
            sim.run(5)
    record = sim.result["示波器"]
    assert len(sim._recorders[0]._time) <= limit  # 不超過上限的記憶體
    expected = np.arange(5001)[-limit:] / 1000
    assert np.array_equal(record.time, expected)
    assert np.array_equal(record.values, expected)


def test_large_limit_does_not_allocate_up_front():
    sim = Simulation(compile_model(clock_scope(limit=100_000_000)), 1)
    assert sum(r._time.nbytes for r in sim._recorders) < 100_000


def test_warning_turned_into_an_error_still_releases_blocks():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = Simulation(compile_model(clock_scope(limit=2)), 1)
        with pytest.raises(RecordingLimitWarning):
            sim.run(5)
    assert not sim.running and not sim._opened


# --- 執行過程 ---


def test_snapshot_is_independent_and_continues():
    sim = Simulation(compile_model(clock_scope()), 1)
    assert sim.result["示波器"].time.size == 0
    sim.run(2)
    first = sim.result["示波器"]
    sim.run(4)
    assert first.time.tolist() == [0, 1, 2]
    assert sim.result["示波器"].time.tolist() == [0, 1, 2, 3, 4]  # 接續處不重複
    for array in (first.time, first.values):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 9
    sim.close()
    assert sim.result["示波器"].time.tolist() == [0, 1, 2, 3, 4]
    sim.start()
    assert sim.result["示波器"].time.tolist() == [0]
    sim.close()


def test_restart_after_the_limit_warns_and_counts_again():
    sim = Simulation(compile_model(clock_scope(limit=2)), 1)
    for _ in range(2):
        sim.start()
        with pytest.warns(RecordingLimitWarning):
            sim.run(3)
        assert sim.result["示波器"].dropped == 2
        assert sim.result["示波器"].time.tolist() == [2, 3]


def test_current_step_is_recorded_before_on_step():
    sizes = []
    run(clock_scope(), 1, 3, on_step=lambda s: sizes.append(s.result["示波器"].time.size))
    assert sizes == [1, 2, 3, 4]


def test_data_before_divergence_is_kept():
    """x' = x²、x(0) = 1 的解是 1 / (1 - t)，在 1 秒發散。"""
    blocks = {
        "積分": ("continuous.integrator", {"initial_value": 1}),
        "平方": ("math.product", {}),
        "記錄": ("output.to_workspace", {"variable": "x"}),
    }
    links = [("積分", "平方", "u1"), ("積分", "平方", "u2"), ("平方", "積分", "u")]
    model, _ = build(blocks, [*links, ("積分", "記錄", "u")])
    sim = Simulation(compile_model(model), "0.001")
    with pytest.raises(DivergenceError):
        sim.run(2)
    record = sim.result.variables["x"]
    before = record.time <= 0.9
    assert before.sum() == 901 and np.isfinite(record.values).all()
    assert np.allclose(record.values[before], 1 / (1 - record.time[before]), rtol=1e-8)


def test_tuning_does_not_change_recorded_values():
    blocks = {"常數": ("sources.constant", {"value": 1}), "記錄": ("output.to_workspace", {})}
    model, ids = build(blocks, [("常數", "記錄", "u")])
    sim = Simulation(compile_model(model), 1)
    sim.run(1)
    sim.tune(ids["常數"], {"value": 5})
    sim.run(3)
    assert sim.result.variables["data"].values.tolist() == [1, 1, 5, 5]
    sim.close()


# --- 名稱、單位與型別 ---


def custom(name, *ports, **methods):
    spec = BlockSpec(f"labcontrol.test.{name}", name, "測試", "測試用", outputs=ports)
    return type(name, (Block,), {"spec": spec, **methods})


Two = custom(
    "two",
    PortSpec("speed", "轉速", unit="rad/s"),
    PortSpec("temp", "溫度", unit="K", temperature=Temperature.ABSOLUTE),
    PortSpec("rise", "溫升", unit="K", temperature=Temperature.DIFFERENCE),
    PortSpec("mode", "狀態", SignalKind.ENUM, enum=MODE),
    outputs=lambda self, t, u, xc, xd: (2 * math.pi * (1 + t), 273.15 + t, t, int(t >= 1)),
)


def test_units_enums_and_port_names():
    registry = BlockRegistry()
    registry.register([Two, *output.BLOCKS])
    model = Model(registry)
    source = model.add("labcontrol.test.two", "馬達")
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 4})
    for i, port in enumerate(Two.spec.outputs, 1):
        model.connect((source, port.name), (scope, f"u{i}"))
    assert model.check().problems == ()  # 可接任何單位，不需要提示
    speed, temp, rise, mode = run(model, 1, 2)["示波器"].series
    assert [s.name for s in (speed, mode)] == ["馬達：轉速", "馬達：狀態"]
    assert np.allclose(speed.to("rpm"), [60, 120, 180], rtol=1e-14)
    assert np.allclose(temp.to("degC"), [0, 1, 2], rtol=0, atol=1e-12)
    assert np.allclose(rise.to("delta_degF"), [0, 1.8, 3.6], rtol=1e-14)
    assert mode.enum == MODE and mode.values.dtype == np.int64
    assert mode.values.tolist() == [0, 1, 1]
    with pytest.raises(UnitError):
        speed.to("V")
    with pytest.raises(ResultError, match="馬達：狀態.*沒有指定單位"):
        mode.to("s")


def test_missing_records_are_explained():
    blocks = {"時鐘": CLOCK, "示波器": ("output.scope", {"inputs": 2})}
    model, _ = build(blocks, [("時鐘", "示波器", "u1"), ("時鐘", "示波器", "u2")])
    result = run(model, 1, 1)
    with pytest.raises(ResultError, match="沒有模組「甲」") as error:
        result["甲"]
    assert "示波器" in error.value.fix
    with pytest.raises(ResultError, match="有 2 個訊號") as error:
        _ = result["示波器"].values
    assert error.value.block == "示波器"
    assert dict(result.variables) == {}


# --- 參數與接線 ---


@pytest.mark.parametrize("name", ["", " ", "1a", "a b", "a-b", "for", "a.b", " a"])
def test_bad_variable_name(name):
    with pytest.raises(ParameterError, match="變數名稱") as error:
        output.ToWorkspace("記錄", {"variable": name})
    assert error.value.block == "記錄" and error.value.fix


def test_variable_names_must_be_unique():
    save = ("output.to_workspace", {})
    model, ids = build(
        {"時鐘": CLOCK, "甲": save, "乙": save}, [("時鐘", "甲", "u"), ("時鐘", "乙", "u")]
    )
    with pytest.raises(CompileError, match="「data」已經由模組「甲」使用") as error:
        compile_model(model)
    assert [p.block_id for p in error.value.problems] == [ids["乙"]]
    model.set_params(ids["乙"], {"variable": "速度"})
    assert set(run(model, 1, 1).variables) == {"data", "速度"}


@pytest.mark.parametrize(
    ("params", "label"),
    [
        ({"every": 0}, "抽樣間隔"),
        ({"limit": 0}, "筆數上限"),
        ({"limit": 100_000_001}, "筆數上限"),
        ({"limit": 1.5}, "筆數上限"),
        ({"keep": "all"}, "達上限時"),
    ],
)
@pytest.mark.parametrize("kind", [output.Scope, output.ToWorkspace])
def test_storage_parameters_are_checked(kind, params, label):
    with pytest.raises(ParameterError, match=label):
        kind("記錄", params)


@pytest.mark.parametrize("inputs", [0, 33])
def test_scope_input_count(inputs):
    with pytest.raises(ParameterError, match="輸入個數"):
        output.Scope("示波器", {"inputs": inputs})


def test_unconnected_input_is_an_error():
    model, _ = build({"時鐘": CLOCK, "示波器": ("output.scope", {"inputs": 2})}, [])
    ports = [p.error.port for p in model.check().errors]
    assert ports == ["u1", "u2"]


def test_terminator_removes_the_unused_output_warning():
    blocks = {"時鐘": CLOCK, "終端": ("output.terminator", {})}
    model, ids = build(blocks, [])
    assert "輸出沒有使用" in {p.error.reason for p in model.check().problems}
    model.connect((ids["時鐘"], "y"), (ids["終端"], "u"))
    assert model.check().problems == ()
    assert run(model, 1, 1).records == ()


# --- 可接任何型別的埠 ---


@pytest.mark.parametrize("extra", [{"unit": "V"}, {"required": False, "default": 0.0}])
def test_any_kind_port_rules(extra):
    with pytest.raises(SpecError, match="也必須是必接"):
        PortSpec("u", "輸入", None, **extra)


def test_any_kind_is_only_for_inputs():
    with pytest.raises(SpecError, match="輸出埠「y」沒有指定型別"):
        BlockSpec("a.b", "甲", "測試", "說明", outputs=(PortSpec("y", "輸出", None),))
    with pytest.raises(SpecError, match="任何型別"):
        PortSpec("u", "輸入", None).check(1.0)


def test_any_kind_port_still_checks_a_fixed_shape():
    spec = BlockSpec(
        "labcontrol.test.v", "向量", "測試", "說明", (PortSpec("u", "輸入", None, (2,)),)
    )
    registry = BlockRegistry()
    registry.register([Two, type("V", (Block,), {"spec": spec})])
    model = Model(registry)
    source, target = model.add("labcontrol.test.two"), model.add("labcontrol.test.v")
    with pytest.raises(Exception, match="需要長度 2 的向量"):
        model.connect((source, "mode"), (target, "u"))


@pytest.mark.parametrize(
    "options", [{"limit": 0}, {"limit": 1, "every": 0}, {"limit": 1, "keep": "x"}]
)
def test_bad_recording(options):
    with pytest.raises(SpecError, match="記錄設定"):
        Recording(**options)
