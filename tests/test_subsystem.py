"""子系統：展開前後的結果相同、檢查的訊息指出是哪一層、存檔與復原。"""

import json
import random
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from labcontrol import cli
from labcontrol.apps.adjustments import adjustments, restore, unchanged
from labcontrol.apps.binding import ParamBinding
from labcontrol.apps.checking import code_listing, examine
from labcontrol.apps.clipboard import copy_blocks, read_blocks
from labcontrol.apps.diagram import place_missing
from labcontrol.apps.history import ModelHistory
from labcontrol.apps.layout import Rect
from labcontrol.apps.panelfile import SavedItem, bound_names, renamed
from labcontrol.blocks.library import load_library
from labcontrol.core.hierarchy import MAX_DEPTH, expand
from labcontrol.core.model import Model, ModelError, PortRef, Severity
from labcontrol.core.modelfile import (
    ModelFileError,
    SimulationSettings,
    dump_model,
    load_model,
    parse_model,
    save_model,
)
from labcontrol.core.registry import BlockRegistry
from labcontrol.engine.compiler import AlgebraicLoopError, CompileError, compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
IN, OUT = "labcontrol.subsystem.input", "labcontrol.subsystem.output"
SUM, GAIN = "labcontrol.math.sum", "labcontrol.math.gain"
CONSTANT, SCOPE = "labcontrol.sources.constant", "labcontrol.output.scope"
INTEGRATOR, DELAY = "labcontrol.continuous.integrator", "labcontrol.discrete.unit_delay"


def group(model, chosen, name):
    """把 ``chosen`` 換成內容相同的子系統，回傳新的模型。只使用公開的方法，和展開的程式無關。"""
    inner, outer = Model(model.registry), Model(model.registry)
    inside, outside = {}, {}
    for node in model.nodes:
        target, ids = (inner, inside) if node.id in chosen else (outer, outside)
        if node.inner is not None:
            ids[node.id] = target.add_subsystem(node.inner, node.name)
        else:
            ids[node.id] = target.add(node.type_id, node.name, node.params)
    entering, leaving = {}, {}
    for source, target in model.connections:
        ports = {p.name: p for p in model.node(source.block_id).block.output_ports}
        params = {"kind": ports[source.port].kind.value}
        if source.block_id in inside and target.block_id in inside:
            inner.connect(
                (inside[source.block_id], source.port), (inside[target.block_id], target.port)
            )
        elif target.block_id in inside:
            if source not in entering:
                entering[source] = inner.add(IN, f"入 {len(entering)}", params)
            inner.connect((entering[source], "y"), (inside[target.block_id], target.port))
        elif source.block_id in inside and source not in leaving:
            leaving[source] = inner.add(OUT, f"出 {len(leaving)}", params)
            inner.connect((inside[source.block_id], source.port), (leaving[source], "u"))
    system = outer.add_subsystem(inner, name)
    for source, port in entering.items():
        outer.connect((outside[source.block_id], source.port), (system, port))
    for source, target in model.connections:
        if target.block_id in outside:
            start = (system, leaving[source]) if source in leaving else None
            outer.connect(
                start or (outside[source.block_id], source.port),
                (outside[target.block_id], target.port),
            )
    return outer


def simulate(model, settings):
    model.approve_code(model.pending_code)
    options = {"rtol": settings.rtol, "atol": settings.atol}
    with Simulation(compile_model(model), settings.step, settings.solver, **options) as sim:
        sim.run(settings.stop_time)
    return {r.name.split(" › ")[-1]: r for r in sim.result.records}


def errors(model):
    return [p for p in model.check().problems if p.severity is Severity.ERROR]


# --- 模擬結果 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_random_grouping_gives_the_same_results(path, solver):
    opened = load_model(path, LIBRARY)
    settings = SimulationSettings(
        solver, opened.settings.step, 1000 * Fraction(opened.settings.step)
    )
    expected = simulate(opened.model, settings)
    assert expected
    source = random.Random(path.stem)
    deepest = 0
    for _ in range(4):
        model = opened.model
        for level in range(4):
            ids = [node.id for node in model.nodes]
            chosen = set(source.sample(ids, source.randrange(1, len(ids) + 1)))
            model = group(model, chosen, f"子系統 {level}")
        deepest = max(deepest, model.depth)
        model = parse_model(dump_model(model, settings), LIBRARY).model
        found = simulate(model, settings)
        assert found.keys() == expected.keys()
        for name, record in expected.items():
            if solver == "rk4":
                assert np.array_equal(found[name].time, record.time)
            for a, b in zip(found[name].series, record.series, strict=True):
                if solver == "rk4":  # 執行順序可能不同，但每個模組的計算完全相同
                    assert np.array_equal(a.values, b.values)
                else:
                    end = a.values[-1] - b.values[-1]
                    assert np.abs(end).max() <= 1e-4 * (1 + np.abs(b.values).max())
    assert deepest >= 2


def lag(gain):
    """一階系統 y' = gain·(u − y)，回授在內層。"""
    model = Model(LIBRARY)
    u = model.add(IN, "目標")
    error = model.add(SUM, "誤差", {"signs": "+-"})
    k = model.add(GAIN, "增益", {"gain": gain})
    x = model.add(INTEGRATOR, "積分")
    y = model.add(OUT, "實際")
    model.connect((u, "y"), (error, "u1"))
    model.connect((x, "y"), (error, "u2"))
    model.connect((error, "y"), (k, "u"))
    model.connect((k, "y"), (x, "u"))
    model.connect((x, "y"), (y, "u"))
    return model


def cascade():
    """常數 → 一階系統 → 一階系統 → 示波器；兩者由同一個內層建立。"""
    model = Model(LIBRARY)
    inner = lag(2.0)
    c = model.add(CONSTANT, "設定", {"value": 3.0})
    a, b = model.add_subsystem(inner, "甲"), model.add_subsystem(inner, "乙")
    s = model.add(SCOPE, "示波器")
    model.connect((c, "y"), (a, "b1"))
    model.connect((a, "b5"), (b, "b1"))
    model.connect((b, "b5"), (s, "u1"))
    return model


def test_two_copies_match_the_analytic_solution():
    """兩個相同的一階系統串接：y = 3·(1 − (1 + 2t)·e^(−2t))。"""
    record = simulate(cascade(), SimulationSettings("rk4", "0.001", "3"))["示波器"]
    t = record.time
    exact = 3 * (1 - (1 + 2 * t) * np.exp(-2 * t))
    assert np.abs(record.series[0].values - exact).max() < 1e-11


def test_plan_contains_only_running_blocks_with_path_names():
    plan = compile_model(cascade())
    names = {step.block_id: step.block.name for step in plan.steps}
    assert names == {
        "b1": "設定",
        "b4": "示波器",
        **{
            f"{i}/{j}": f"{outer} › {inner}"
            for i, outer in (("b2", "甲"), ("b3", "乙"))
            for j, inner in (("b2", "誤差"), ("b3", "增益"), ("b4", "積分"))
        },
    }


def test_sampling_and_vectors_pass_through_ports():
    inner = Model(LIBRARY)
    u, y = inner.add(IN), inner.add(OUT)
    gain = inner.add(GAIN)
    inner.connect((u, "y"), (gain, "u"))
    inner.connect((gain, "y"), (y, "u"))
    model = Model(LIBRARY)
    source = model.add(DELAY, None, {"period": 0.25, "initial_value": [1.0, 2.0]})
    system = model.add_subsystem(inner)
    model.connect((source, "y"), (system, u))
    model.connect((system, y), (source, "u"))
    step = next(s for s in compile_model(model).steps if s.block_id == f"{system}/{gain}")
    assert step.sample_time.period == 0.25 and step.input_shapes == ((2,),)


def test_wire_straight_through_a_subsystem():
    model = Model(LIBRARY)
    inner = Model(LIBRARY)
    inner.connect((inner.add(IN), "y"), (inner.add(OUT), "u"))
    middle = Model(LIBRARY)
    i, s, o = middle.add(IN), middle.add_subsystem(inner), middle.add(OUT)
    middle.connect((i, "y"), (s, "b1"))
    middle.connect((s, "b2"), (o, "u"))
    c, system, scope = model.add(CONSTANT), model.add_subsystem(middle), model.add(SCOPE)
    model.connect((c, "y"), (system, i))
    model.connect((system, o), (scope, "u1"))
    assert model.depth == 2 and model.check().ok
    assert expand(model).links == {PortRef(scope, "u1"): PortRef(c, "y")}


# --- 檢查 ---


def test_algebraic_loop_across_subsystems_lists_the_whole_path():
    inner = Model(LIBRARY)
    u, k, y = inner.add(IN), inner.add(GAIN, "放大"), inner.add(OUT)
    inner.connect((u, "y"), (k, "u"))
    inner.connect((k, "y"), (y, "u"))
    model = Model(LIBRARY)
    a = model.add_subsystem(inner, "甲")
    b = model.add_subsystem(inner, "乙")
    model.connect((a, y), (b, u))
    model.connect((b, y), (a, u))
    with pytest.raises(CompileError) as caught:
        compile_model(model)
    (problem,) = caught.value.problems
    assert isinstance(problem.error, AlgebraicLoopError)
    assert [tuple(link) for link in problem.error.path] == [
        ((f"{a}/{k}", "y"), (f"{b}/{k}", "u")),
        ((f"{b}/{k}", "y"), (f"{a}/{k}", "u")),
    ]
    assert "「甲 › 放大」的 y → 「乙 › 放大」的 u" in str(problem.error)


def test_loop_without_any_block_is_reported():
    inner = Model(LIBRARY)
    inner.connect((inner.add(IN), "y"), (inner.add(OUT), "u"))
    model = Model(LIBRARY)
    system, scope = model.add_subsystem(inner), model.add(SCOPE)
    model.connect((system, "b2"), (system, "b1"))
    model.connect((system, "b2"), (scope, "u1"))
    (problem,) = errors(model)
    assert "繞成一圈" in str(problem)
    assert problem.block_id.split("/")[0] == system


def test_problems_point_to_the_level_where_they_are():
    inner = Model(LIBRARY)
    inner.add(IN, "速度")
    inner.add(OUT, "轉矩")
    inner.add(GAIN, "放大")
    model = Model(LIBRARY)
    system = model.add_subsystem(inner, "控制器")
    found = {(p.block_id, p.error.port): str(p) for p in model.check().problems}
    assert found.keys() == {
        (system, "b1"), (system, "b2"), (f"{system}/b1", "y"), (f"{system}/b2", "u"),
        (f"{system}/b3", "u"), (f"{system}/b3", "y"),
    }  # fmt: skip
    # 子系統的埠以內層模組的名稱說明，不寫識別碼。
    assert found[system, "b1"].startswith("[錯誤] 模組「控制器」的埠「速度」：輸入沒有連接")
    assert found[system, "b2"].startswith("[警告] 模組「控制器」的埠「轉矩」：輸出沒有使用")
    assert found[f"{system}/b3", "u"].startswith("[錯誤] 模組「控制器 › 放大」的埠「u」")


def test_kind_shape_and_unit_are_checked_through_ports():
    def build(source, params, target, target_params, port, kind="number"):
        inner = Model(LIBRARY)
        u = inner.add(IN, None, {"kind": kind})
        t = inner.add(target, "目的", target_params)
        inner.connect((u, "y"), (t, port))
        model = Model(LIBRARY)
        s = model.add(source, "來源", params)
        system = model.add_subsystem(inner, "系統")
        model.connect((s, "y"), (system, u))
        return model, f"{system}/{t}"

    vector = {"value": [1.0, 2.0, 3.0]}
    model, target = build(CONSTANT, vector, "labcontrol.logic.split", {"sizes": (1, 1)}, "u")
    (problem,) = errors(model)
    assert problem.block_id == target
    assert "模組「系統 › 目的」的埠「u」：不能接模組「來源」的埠「y」" in str(problem)
    assert "長度 2 的向量" in str(problem) and "長度 3 的向量" in str(problem)

    model, _ = build("labcontrol.sources.clock", {}, GAIN, {}, "u")
    assert errors(model) == []
    with pytest.raises(Exception, match="需要布林，但來源是數值"):
        build(CONSTANT, {}, "labcontrol.logic.logic", {}, "u1", kind="boolean")

    # 內層改成布林後，外側已有的連線不符；只回報一次。
    inner = Model(LIBRARY)
    u, scope = inner.add(IN), inner.add(SCOPE)
    inner.connect((u, "y"), (scope, "u1"))
    model = Model(LIBRARY)
    c, system = model.add(CONSTANT), model.add_subsystem(inner)
    model.connect((c, "y"), (system, u))
    inner.set_params(u, {"kind": "boolean"})
    model.set_inner(system, inner)
    assert [p.block_id for p in errors(model)] == [system]


def test_ports_outside_a_subsystem_are_rejected():
    model = Model(LIBRARY)
    i, s = model.add(IN), model.add(SCOPE)
    model.connect((i, "y"), (s, "u1"))
    (problem,) = errors(model)
    assert problem.block_id == i and "只能放在子系統內" in str(problem)


# --- 編輯 ---


def test_ports_follow_the_order_parameter_and_keep_wires_when_renamed():
    inner = lag(1.0)
    extra = inner.add(IN, "干擾")
    model = Model(LIBRARY)
    c, system = model.add(CONSTANT), model.add_subsystem(inner, "系統")

    def labels():
        return [(p.name, p.label) for p in model.node(system).block.input_ports]

    assert labels() == [("b1", "目標"), (extra, "干擾")]
    model.connect((c, "y"), (system, "b1"))
    inner = model.inner(system)
    inner.rename("b1", "設定值")
    inner.set_params("b1", {"order": 2})
    assert labels() == [("b1", "目標"), (extra, "干擾")]  # 放回之前不受影響
    model.set_inner(system, inner)
    assert labels() == [(extra, "干擾"), ("b1", "設定值")]
    assert [tuple(x) for x in model.connections] == [((c, "y"), (system, "b1"))]

    inner.remove("b1")
    assert labels()[1] == ("b1", "設定值")  # 放回的是複本
    model.set_inner(system, inner)
    assert any("已經不存在" in str(p) and p.block_id == system for p in errors(model))


def test_editing_uses_only_its_own_level():
    model = cascade()
    assert model.find("b2/b3").name == "增益"
    for path in ("b2/b9", "b1/b1", "b9"):
        with pytest.raises(ModelError, match="沒有識別碼"):
            model.find(path)
    text = dump_model(model)
    for edit in (
        lambda: model.remove("b2/b3"),
        lambda: model.rename("b2/b3", "x"),
        lambda: model.set_params("b2/b3", {"gain": 1}),
        lambda: model.inner("b1"),
        lambda: model.set_inner("b1", Model(LIBRARY)),
        lambda: model.add_subsystem(Model(BlockRegistry())),
    ):
        with pytest.raises(ModelError):
            edit()
    assert dump_model(model) == text


def test_undo_restores_the_inner_model():
    model = cascade()
    history = ModelHistory(model)
    texts = [dump_model(model)]
    for value in (5.0, 7.0):
        inner = model.inner("b2")
        inner.set_params("b3", {"gain": value})
        inner.rename("b3", f"增益 {value}")
        model.set_inner("b2", inner)
        assert history.record("修改內層")
        texts.append(dump_model(model))
    assert len(set(texts)) == 3
    for text in (texts[1], texts[0]):
        assert history.go(-1) and dump_model(model) == text
    for text in texts[1:]:
        assert history.go(1) and dump_model(model) == text
    assert model.node("b3").inner.node("b3").params["gain"] == 2.0  # 另一份不受影響


def test_copy_and_paste_keep_the_inner_model():
    model = cascade()
    text = copy_blocks(model, ["b2", "b3"])
    part = read_blocks(text, model)
    ids = model.insert(part)
    place_missing(model)  # 貼上的內層已經自動排列
    for old, new in ids.items():
        a, b = model.node(old), model.node(new)
        assert dump_model(a.inner) == dump_model(b.inner)
    assert (PortRef(ids["b2"], "b5"), PortRef(ids["b3"], "b1")) in model.connections


def test_depth_is_limited():
    model = Model(LIBRARY)
    for _ in range(MAX_DEPTH):
        outer = Model(LIBRARY)
        outer.add_subsystem(model)
        model = outer
    assert model.depth == MAX_DEPTH and errors(model) == []
    assert dump_model(parse_model(dump_model(model), LIBRARY).model) == dump_model(model)
    with pytest.raises(ModelError, match="超過"):
        Model(LIBRARY).add_subsystem(model)
    data = json.loads(dump_model(model))
    data["blocks"] = [{**data["blocks"][0], "model": {k: data[k] for k in ("last_id", "blocks", "connections")}}]  # fmt: skip
    with pytest.raises(ModelError, match="超過"):
        parse_model(json.dumps(data), LIBRARY)


def test_names_that_look_like_paths_stay_unique():
    inner = Model(LIBRARY)
    inner.add(GAIN, "放大")
    model = Model(LIBRARY)
    model.add(GAIN, "甲 › 放大")
    model.add_subsystem(inner, "甲")
    assert [name for _, name, _ in model.walk()] == ["甲 › 放大", "甲", "甲 › 放大 2"]


# --- 自訂程式碼與執行中的調整 ---


CODE = "def outputs(t, u, p):\n    return 2 * t\n"


def with_code():
    inner = Model(LIBRARY)
    f = inner.add("labcontrol.custom.python_function", "函數", {"inputs": 0, "code": CODE})
    scope = inner.add(SCOPE)
    inner.connect((f, "y1"), (scope, "u1"))
    model = Model(LIBRARY)
    return model, model.add_subsystem(inner, "系統"), f


def test_inner_code_needs_consent():
    model, system, f = with_code()
    assert list(model.pending_code) == [f"{system}/{f}"]
    assert "模組「系統 › 函數」" in code_listing(model)
    assert [p.block_id for p in errors(model)] == [f"{system}/{f}"]
    assert not any(n.severity is Severity.ERROR for n in examine(model, SimulationSettings()))
    assert model.pending_code  # 檢查不代替使用者同意
    model.approve_code(model.pending_code)
    assert not model.pending_code and errors(model) == []
    inner = model.inner(system)
    inner.set_params(f, {"code": "def outputs(t, u, p):\n    return t\n"})
    model.set_inner(system, inner)
    assert list(model.pending_code) == [f"{system}/{f}"]
    assert list(model.copy().pending_code) == [f"{system}/{f}"]


def test_tuning_inner_parameters():
    model = cascade()
    execution = Execution(Simulation(compile_model(model), "0.01"), "1")
    execution.tune("b3/b3", {"gain": 9.0})
    (item,) = adjustments(execution, model)
    assert (item.block_id, item.block_name, item.current) == ("b3/b3", "乙 › 增益", 9.0)
    restore(execution, [item])
    assert adjustments(execution, model) == ()


# --- 檔案 ---


def test_file_text_nests_the_inner_model():
    inner = Model(LIBRARY)
    inner.connect((inner.add(IN, "入"), "y"), (inner.add(OUT, "出"), "u"))
    inner.place({"b1": (0, 0)})
    model = Model(LIBRARY)
    model.add_subsystem(inner, "系統")
    text = dump_model(model)
    assert (
        text.split('"blocks": ', 1)[1]
        == """\
[
    {
      "id": "b1",
      "type": "labcontrol.subsystem.system",
      "type_version": 1,
      "name": "系統",
      "position": null,
      "params": {},
      "model": {
        "last_id": 2,
        "blocks": [
          {
            "id": "b1",
            "type": "labcontrol.subsystem.input",
            "type_version": 1,
            "name": "入",
            "position": [0, 0],
            "params": {}
          },
          {
            "id": "b2",
            "type": "labcontrol.subsystem.output",
            "type_version": 1,
            "name": "出",
            "position": null,
            "params": {}
          }
        ],
        "connections": [
          {"from": ["b1", "y"], "to": ["b2", "u"]}
        ]
      }
    }
  ],
  "connections": []
}
"""
    )
    assert dump_model(parse_model(text, LIBRARY).model) == text


def test_unusable_inner_blocks_are_kept_and_reported():
    data = json.loads(dump_model(cascade()))
    data["blocks"][1]["model"]["blocks"][2]["type"] = "other.gone"
    data["blocks"][2]["type_version"] = 99  # 較新版本的子系統
    text = json.dumps(data)
    model = parse_model(text, LIBRARY).model
    found = {p.block_id: str(p) for p in errors(model)}
    assert "模組「甲 › 增益」：找不到模組類型「other.gone」" in found["b2/b3"]
    assert "第 99 版" in found["b3"]
    assert json.loads(dump_model(model)) == data
    assert json.loads(dump_model(model.copy())) == data


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.pop("model"), "缺少欄位「model」"),
        (lambda b: b.update(type=GAIN), "不認識的欄位「model」"),
        (lambda b: b["model"].pop("last_id"), "子系統「甲」缺少欄位「last_id」"),
        (lambda b: b["model"].update(last_id=-1), "子系統「甲」的欄位「last_id」"),
        (lambda b: b["model"]["blocks"][1].pop("name"), "子系統「甲」的第 2 個模組缺少"),
        (lambda b: b["model"]["connections"][0].pop("to"), "子系統「甲」的第 1 條連線缺少"),
        (lambda b: b["model"]["blocks"][1].update(id="b1"), "子系統「甲」內：模組的識別碼「b1」"),
    ],
)
def test_damaged_inner_model_names_the_subsystem(change, message):
    data = json.loads(dump_model(cascade()))
    change(data["blocks"][1])
    with pytest.raises((ModelFileError, ModelError), match=message) as caught:
        parse_model(json.dumps(data), LIBRARY)
    assert message in str(caught.value)


def test_version_2_files_still_open():
    text = dump_model(lag(2.0)).replace('"format_version": 4', '"format_version": 2')
    opened = parse_model(text, LIBRARY)
    assert opened.upgraded_from == 2
    assert dump_model(opened.model) == dump_model(lag(2.0))


# --- 其他功能也使用路徑 ---


def test_names_stay_unique_across_several_subsystems():
    inner = Model(LIBRARY)
    inner.add(GAIN, "乙 › 放大")
    nested, deepest = Model(LIBRARY), Model(LIBRARY)
    deepest.add(GAIN, "放大")
    nested.add_subsystem(deepest, "乙")
    model = Model(LIBRARY)
    model.add_subsystem(inner, "甲")
    model.add_subsystem(nested, "丙")
    inner.add_subsystem(deepest, "乙")
    model.set_inner("b1", inner)
    names = [name for _, name, _ in model.walk()]
    assert names[:4] == ["甲", "甲 › 乙 › 放大", "甲 › 乙", "甲 › 乙 › 放大 2"]
    assert len(set(names)) == len(names)


def test_shared_inner_problems_name_each_subsystem():
    """兩個子系統共用同一份內層資料；檢查不可改到原本的錯誤。"""
    data = json.loads(dump_model(lag(2.0)))
    data["blocks"][2]["type"] = "other.gone"
    model = Model(LIBRARY)
    inner = parse_model(json.dumps(data), LIBRARY).model
    model.add_subsystem(inner, "甲")
    model.insert(model.copy())
    for _ in range(2):
        found = {p.block_id: p.error.block for p in errors(model) if p.block_id.endswith("/b3")}
        assert found == {"b1/b3": "甲 › 增益", "b2/b3": "甲 2 › 增益"}
    assert model.find("b1/b3").problem.block == "增益"


def test_editing_the_original_does_not_change_the_subsystem():
    inner = lag(2.0)
    model = Model(LIBRARY)
    system = model.add_subsystem(inner)
    text = dump_model(model)
    inner.remove("b3")
    assert dump_model(model) == text
    inner = model.inner(system)
    model.set_inner(system, inner)
    inner.remove("b3")
    assert dump_model(model) == text


@pytest.mark.parametrize(
    ("source", "severity"),
    [("labcontrol.sources.clock", Severity.ERROR), (CONSTANT, Severity.HINT)],
)
def test_units_are_compared_through_ports(source, severity):
    """時鐘的 s 不能接 rad；常數沒有單位，只提示。訊息指出兩端真正的模組。"""
    inner = Model(LIBRARY)
    u, function = inner.add(IN), inner.add("labcontrol.math.function", "正弦", {"function": "sin"})
    inner.connect((u, "y"), (function, "u"))
    model = Model(LIBRARY)
    a, system = model.add(source, "來源"), model.add_subsystem(inner, "系統")
    model.connect((a, "y"), (system, u))
    (problem,) = [p for p in model.check().problems if "單位" in str(p)]
    assert problem.severity is severity and problem.block_id == f"{system}/{function}"
    assert "模組「系統 › 正弦」的埠「u」" in str(problem) and "模組「來源」的埠「y」" in str(
        problem
    )


def test_kind_problem_is_reported_once():
    inner = Model(LIBRARY)
    u, logic = inner.add(IN), inner.add("labcontrol.logic.switch")
    inner.connect((u, "y"), (logic, "u1"))
    model = Model(LIBRARY)
    c, system = model.add(CONSTANT), model.add_subsystem(inner)
    model.connect((c, "y"), (system, u))
    inner.disconnect((logic, "u1"))
    inner.set_params(u, {"kind": "boolean"})
    inner.connect((u, "y"), (logic, "control"))
    model.set_inner(system, inner)
    wrong = [p for p in errors(model) if "布林" in str(p)]
    assert [p.block_id for p in wrong] == [system]


def test_panel_names_and_adjustments_use_paths():
    model = cascade()
    binding = ParamBinding("b3/b3", "gain")
    items = [SavedItem("slider", {}, binding, Rect(0, 0, 100, 50))]
    names = bound_names(items, model, {})
    assert names == {"b3/b3": "乙 › 增益"}
    assert renamed(items, model, names) == []
    model.rename("b3", "丙")
    assert renamed(items, model, names) == [("b3/b3", "乙 › 增益", "丙 › 增益")]

    execution = Execution(Simulation(compile_model(model), "0.01"), "1")
    execution.tune("b3/b3", {"gain": 9.0})
    (item,) = adjustments(execution, model)
    assert unchanged(model, item)
    inner = model.inner("b3")
    inner.set_params("b3", {"gain": 4.0})
    model.set_inner("b3", inner)
    assert not unchanged(model, item)


def test_command_line_names_inner_code_and_runs_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    model, *_ = with_code()
    save_model("a.lcmodel", model, SimulationSettings("rk4", "0.1", "1"))
    assert cli.main(["check", "a.lcmodel", "--show-code"]) == 0
    shown = capsys.readouterr().out
    assert "1 個模組、0 條連線（含子系統內共 3 個模組）" in shown
    assert "模組「系統 › 函數」含有自訂程式碼" in shown
    code = re.search(r"--approve-code (\w+)", shown)[1]
    assert cli.main(["run", "a.lcmodel"]) == 2
    assert "系統 › 函數" in capsys.readouterr().err
    assert cli.main(["run", "a.lcmodel", "--approve-code", code]) == 0
    (output,) = tmp_path.glob("*.csv")
    assert "系統" in output.name and len(output.read_text("utf-8-sig").splitlines()) == 12
