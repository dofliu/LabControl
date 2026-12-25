"""使用者模組庫：存入、放入、更新與缺檔。模型保存完整的內容，沒有模組庫時結果也相同。"""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from labcontrol import cli
from labcontrol.apps import userlibrary
from labcontrol.apps.clipboard import copy_blocks, read_blocks
from labcontrol.apps.history import ModelHistory
from labcontrol.apps.levels import group
from labcontrol.apps.userlibrary import (
    Status,
    UserLibrary,
    UserLibraryError,
    insert,
    notices,
    save_new,
    save_revision,
    update,
    uses,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.hierarchy import MAX_DEPTH
from labcontrol.core.model import LibraryRef, Model, ModelError, Severity
from labcontrol.core.modelfile import (
    ModelFileError,
    content_digest,
    dump_model,
    load_model,
    parse_model,
    save_model,
)
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
IN, OUT = "labcontrol.subsystem.input", "labcontrol.subsystem.output"
SUM, GAIN = "labcontrol.math.sum", "labcontrol.math.gain"
CONSTANT, SCOPE = "labcontrol.sources.constant", "labcontrol.output.scope"
INTEGRATOR, CODE = "labcontrol.continuous.integrator", "labcontrol.custom.python_function"
U, Y, K = "b1", "b5", "b3"  # lag() 的輸入、輸出與增益


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "模組庫"


@pytest.fixture
def library(folder):
    return UserLibrary(folder, LIBRARY)


def lag(gain=2.0):
    """y' = gain·(u − y)"""
    inner = Model(LIBRARY)
    u = inner.add(IN, "目標")
    error = inner.add(SUM, "誤差", {"signs": "+-"})
    k = inner.add(GAIN, "增益", {"gain": gain})
    state = inner.add(INTEGRATOR, "積分")
    y = inner.add(OUT, "實際")
    assert (u, k, y) == (U, K, Y)
    inner.connect((u, "y"), (error, "u1"))
    inner.connect((state, "y"), (error, "u2"))
    inner.connect((error, "y"), (k, "u"))
    inner.connect((k, "y"), (state, "u"))
    inner.connect((state, "y"), (y, "u"))
    return inner


def wired(place):
    """常數 3 → ``place(model)`` 放入的模組 → 示波器。"""
    model = Model(LIBRARY)
    source = model.add(CONSTANT, "設定", {"value": 3})
    block = place(model)
    scope = model.add(SCOPE, "示波器")
    model.connect((source, "y"), (block, U))
    model.connect((block, Y), (scope, "u1"))
    return model, block


def run(model, stop=2, step=0.01):
    model.approve_code(model.pending_code)
    with Simulation(compile_model(model), step) as simulation:
        simulation.run(stop)
    return {r.name.split(" › ")[-1]: r for r in simulation.result.records}


def assert_lag(model, gain, stop=2):
    record = run(model, stop)["示波器"]
    exact = 3 * (1 - np.exp(-gain * record.time))
    assert record.values == pytest.approx(exact, abs=1e-6)  # RK4 的截斷誤差
    z = -0.01 * gain
    factor = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24  # RK4 每一步的倍率
    assert record.values == pytest.approx(3 * (1 - factor ** np.arange(len(exact))), abs=1e-12)


def edit(model, block, change):
    inner = model.inner(block)
    result = change(inner)
    model.set_inner(block, inner)
    return result


def set_gain(value):
    return lambda inner: inner.set_params(K, {"gain": value})


# --- 存入與放入 ---


def test_saved_module_is_reused_in_another_model(library, folder, tmp_path):
    model, block = wired(lambda m: m.add_subsystem(lag(), "濾波器"))
    module = save_new(model, block, library, "一階濾波", "第一行\n第二行")
    assert (module.revision, module.path) == (1, folder / "一階濾波.lcblock")
    [use] = uses(model, library)
    assert (use.status, use.modified, use.name) == (Status.CURRENT, False, "濾波器")

    again = UserLibrary(folder, LIBRARY)  # 另一次執行
    assert not again.problems
    [found] = again.modules
    assert (found.id, found.name, found.description) == (module.id, "一階濾波", "第一行\n第二行")
    assert found.ref == module.ref == model.node(block).library

    other, new = wired(lambda m: insert(m, found))
    assert other.node(new).name == "一階濾波"
    assert insert(other, found) and other.nodes[-1].name == "一階濾波 2"
    other.remove(other.nodes[-1].id)
    assert_lag(other, 2.0)
    path = tmp_path / "a.lcmodel"
    save_model(path, other)
    opened = load_model(path, LIBRARY).model
    assert opened.node(new).library == module.ref
    assert dump_model(opened) == dump_model(other)
    assert uses(opened, again)[0].status is Status.CURRENT


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_give_the_same_result_through_the_library(path, folder):
    """範例的隨機部分收成子系統，存入模組庫，再由檔案放回；RK4 的結果逐點相同。"""
    rng = random.Random(path.stem)
    opened = load_model(path, LIBRARY)
    times = opened.settings.stop_time, opened.settings.step
    expected = run(opened.model, *times)
    for trial in range(3):
        model = load_model(path, LIBRARY).model
        chosen = [n.id for n in model.nodes if n.type_id != SCOPE and rng.random() < 0.6]
        system = group(model, chosen or [model.nodes[0].id])
        module = UserLibrary(folder, LIBRARY).create(f"部分 {trial}", model.inner(system))
        [loaded] = [m for m in UserLibrary(folder, LIBRARY).modules if m.id == module.id]
        model.set_inner(system, loaded.model)
        found = run(model, *times)
        assert found.keys() == expected.keys()
        for name, record in found.items():
            for a, b in zip(record.series, expected[name].series, strict=True):
                assert np.array_equal(a.values, b.values)


def test_library_and_models_do_not_share_contents(library):
    inner = lag()
    module = library.create("甲", inner)
    inner.set_params(K, {"gain": 9})
    model, block = wired(lambda m: insert(m, module))
    edit(model, block, set_gain(7))
    assert library.get(module.id).model.node(K).params["gain"] == 2
    assert content_digest(library.get(module.id).model) == module.ref.digest


def test_reference_survives_editing_copying_and_undo(library):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    history = ModelHistory(model)
    save_new(model, block, library, "甲")
    ref = model.node(block).library
    assert history.record("存入模組庫")  # 只有記錄的版本改變，也要能存檔與復原
    model.rename(block, "乙")
    model.set_params(block, {})
    model.configure(block, "丙", {})
    edit(model, block, set_gain(5))
    assert model.node(block).library == ref == model.copy().node(block).library
    pasted = read_blocks(copy_blocks(model, [block]), model)
    ids = model.insert(pasted)
    assert model.node(ids[block]).library == ref
    history.record("編輯")
    assert history.go(-1)
    assert model.node(block).library == ref and not uses(model, library)[0].modified
    assert history.go(-1)
    assert model.node(block).library is None


# --- 指紋 ---


def test_digest_ignores_what_does_not_change_the_result():
    base = lag()
    digest = content_digest(base)
    moved = base.copy()
    moved.place({K: (100, 200)})
    moved.remove(moved.add(GAIN))  # 最後使用的編號改變
    assert content_digest(moved) == digest
    nested, plain = Model(LIBRARY), Model(LIBRARY)
    nested.add_subsystem(moved, "甲", LibraryRef("0" * 32, 1, "0" * 64))
    plain.add_subsystem(base, "甲")
    assert content_digest(nested) == content_digest(plain)


@pytest.mark.parametrize(
    "change",
    [
        set_gain(2.5),
        set_gain(Quantity(2, "1")),
        lambda m: m.rename(U, "輸入"),
        lambda m: m.set_params(Y, {"order": 2}),
        lambda m: m.disconnect((Y, "u")),
        lambda m: m.add(GAIN),
        lambda m: m.remove(K),
    ],
)
def test_digest_changes_with_the_content(change):
    inner, outer, before = lag(), Model(LIBRARY), Model(LIBRARY)
    before.add_subsystem(inner, "甲")
    change(inner)
    assert content_digest(inner) != content_digest(lag())
    outer.add_subsystem(inner, "甲")
    assert content_digest(outer) != content_digest(before)


# --- 版本 ---


def test_new_revision_reaches_other_models_only_when_asked(library, folder):
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "濾波")
    user, b = wired(lambda m: insert(m, library.modules[0]))
    edit(author, a, set_gain(5.0))
    [use] = uses(author, library)
    assert use.modified and use.status is Status.CURRENT and not use.safe
    module = save_revision(author, a, library)
    assert module.revision == 2 and len(list(folder.iterdir())) == 1
    assert not uses(author, library)[0].replaceable

    fresh = UserLibrary(folder, LIBRARY)
    [use] = uses(user, fresh)
    assert use.status is Status.OUTDATED and use.safe
    assert_lag(user, 2.0)
    user.rename(b, "自己的名稱")
    user.place({b: (40, 60)})
    links = set(user.connections)
    assert update(user, b, fresh) == ()
    assert_lag(user, 5.0)
    assert user.node(b).name == "自己的名稱" and user.position(b) == (40, 60)
    assert set(user.connections) == links
    assert uses(user, fresh)[0].status is Status.CURRENT
    before = user.state()
    assert update(user, b, fresh) == () and user.state().same_as(before)


def test_saving_without_changes_keeps_the_revision(library):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    module = save_new(model, block, library, "甲")
    before = module.path.read_bytes()
    assert save_revision(model, block, library).revision == 1
    assert module.path.read_bytes() == before
    assert save_revision(model, block, library, description="說明").revision == 2
    assert save_revision(model, block, library, name="乙").name == "乙"
    edit(model, block, lambda m: m.place({K: (500, 500)}))  # 排版不算修改，但可以存入
    assert not uses(model, library)[0].modified
    module = save_revision(model, block, library)
    assert (module.revision, module.description, module.name) == (4, "說明", "乙")
    assert UserLibrary(library.folder, LIBRARY).modules[0].model.position(K) == (500, 500)


def test_someone_elses_revision_is_not_overwritten(library, folder):
    first, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(first, a, library, "甲")
    second, b = wired(lambda m: insert(m, library.modules[0]))
    other = UserLibrary(folder, LIBRARY)  # 另一個程式，還沒有讀到之後的修改
    edit(first, a, set_gain(5.0))
    path = save_revision(first, a, library).path
    before = path.read_bytes()
    edit(second, b, set_gain(7.0))
    state = second.state()
    with pytest.raises(UserLibraryError, match="第 2 版.*第 1 版"):
        save_revision(second, b, other)
    assert path.read_bytes() == before and second.state().same_as(state)
    other.reload()
    [use] = uses(second, other)
    assert use.status is Status.OUTDATED and use.modified and not use.safe


def test_modified_module_is_replaced_only_with_consent(library):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(model, block, library, "甲")
    edit(model, block, set_gain(5.0))
    state = model.state()
    with pytest.raises(UserLibraryError, match="修改過"):
        update(model, block, library)
    assert model.state().same_as(state)
    assert update(model, block, library, discard_changes=True) == ()
    assert_lag(model, 2.0)


def test_older_and_conflicting_library(library, folder):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    path = save_new(model, block, library, "甲").path
    old = path.read_bytes()
    edit(model, block, set_gain(5.0))
    save_revision(model, block, library)
    path.write_bytes(old)  # 由備份還原
    library.reload()
    [use] = uses(model, library)
    assert use.status is Status.AHEAD and not use.modified and not use.safe
    with pytest.raises(UserLibraryError, match="較舊"):
        update(model, block, library)

    other, b = wired(lambda m: insert(m, library.modules[0]))
    edit(other, b, set_gain(7.0))
    save_revision(other, b, library)  # 另一個不同的第 2 版
    [use] = uses(model, library)
    assert use.status is Status.CONFLICT and not use.modified
    [notice] = notices(model, library)
    assert notice.severity is Severity.WARNING
    with pytest.raises(UserLibraryError, match="另一個內容"):
        library.revise(model.node(block).library, lag(9.0))
    with pytest.raises(UserLibraryError, match="內容不同"):
        update(model, block, library)
    update(model, block, library, discard_changes=True)
    assert_lag(model, 7.0)


def test_returning_to_the_first_content_is_still_a_new_revision(library):
    module = library.create("甲", lag())
    model, block = wired(lambda m: insert(m, module))
    changed = library.revise(module.ref, lag(5.0))
    library.revise(changed.ref, lag())  # 第 3 版的內容和第 1 版相同
    [use] = uses(model, library)
    assert use.status is Status.OUTDATED and use.safe
    with pytest.raises(UserLibraryError, match="第 3 版"):
        library.revise(module.ref, lag(7.0))


def test_both_sides_upgraded_together_are_the_same(library):
    """內建模組改版後，內容會升級而和當時的指紋不同；和模組庫相同就不算修改過。"""
    module = library.create("甲", lag())
    model, block = wired(lambda m: insert(m, module))
    model.set_library(block, LibraryRef(module.id, 1, "0" * 64))
    [use] = uses(model, library)
    assert use.status is Status.CURRENT and not use.modified and not use.replaceable


def test_notices_tell_when_the_contents_were_changed(library):
    module = library.create("甲", lag())
    model, block = wired(lambda m: insert(m, module))
    assert notices(model, library) == ()
    edit(model, block, set_gain(5.0))
    [notice] = notices(model, library)
    assert "和模組庫不同" in notice.text and notice.severity is Severity.HINT
    library.revise(module.ref, lag(7.0))
    [notice] = notices(model, library)
    assert "較新的版本，而且內容在模型中修改過" in notice.text


# --- 更新時的連線 ---


def replace_input(name):
    """刪除輸入「目標」，再加入另一個輸入並接上。"""

    def change(inner):
        inner.remove(U)
        port = inner.add(IN, name)
        inner.connect((port, "y"), ("b2", "u1"))
        return port

    return change


def test_renamed_port_keeps_its_connection(library):
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "甲")
    user, b = wired(lambda m: insert(m, library.modules[0]))
    edit(author, a, lambda m: m.rename(U, "命令"))
    save_revision(author, a, library)
    assert update(user, b, library) == ()
    assert user.port_text((b, U)) == "命令"
    assert_lag(user, 2.0)


def test_port_added_again_with_the_same_name_is_reconnected(library):
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "甲")
    user, b = wired(lambda m: insert(m, library.modules[0]))
    port = edit(author, a, replace_input("目標"))
    save_revision(author, a, library)
    assert update(user, b, library) == ()
    assert [t for _, t in user.connections if t.block_id == b] == [(b, port)]
    assert_lag(user, 2.0)


def test_name_taken_over_by_another_port_is_not_connected_twice(library):
    """第 2 版刪除埠「備用」，並把「目標」改名為「備用」。"""
    first = lag()
    spare = first.add(IN, "備用")
    module = library.create("甲", first)
    model, block = wired(lambda m: insert(m, module))
    model.connect(("b1", "y"), (block, spare))
    links = model.connections
    second = first.copy()
    second.remove(spare)
    second.rename(U, "備用")
    library.revise(module.ref, second)
    assert update(model, block, library) == ()
    assert model.connections == links  # 消失的埠由檢查指出
    assert any("已經不存在" in str(p) for p in model.check().errors)


def test_removed_port_is_reported_by_check(library):
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "甲")
    user, b = wired(lambda m: insert(m, library.modules[0]))
    edit(author, a, replace_input("其他"))
    save_revision(author, a, library)
    links = user.connections
    assert update(user, b, library) == ()
    assert user.connections == links
    text = "\n".join(str(p) for p in user.check().errors)
    assert "已經不存在" in text and "其他" in text


def test_same_number_with_another_meaning_is_not_connected(library):
    """兩邊各自用 b6 加入不同的埠；不可悄悄把訊號接到意義不同的埠。"""
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "甲")
    user, b = wired(lambda m: insert(m, library.modules[0]))

    def add_output(name):
        def change(inner):
            port = inner.add(OUT, name)
            inner.connect((K, "y"), (port, "u"))
            return port

        return change

    ours = edit(user, b, add_output("速度"))
    sink = user.add(SCOPE, "速度紀錄")
    user.connect((b, ours), (sink, "u1"))
    theirs = edit(author, a, add_output("誤差輸出"))
    save_revision(author, a, library)
    assert ours == theirs == "b6"
    assert update(user, b, library, discard_changes=True) == ("速度",)
    assert all(target.block_id != sink for _, target in user.connections)
    assert len(user.connections) == 2  # 其他的連線不變


def test_move_links_is_all_or_nothing():
    model = Model(LIBRARY)
    source = model.add(CONSTANT)
    total = model.add(SUM)
    model.connect((source, "y"), (total, "u1"))
    model.connect((source, "y"), (total, "u2"))
    links = model.connections
    with pytest.raises(ModelError, match="兩條以上"):
        model.move_links(total, {"u1": "u2"})
    assert model.connections == links
    model.move_links(total, {"u1": "u2", "u2": "u1"})
    assert set(model.connections) == set(links)
    model.move_links(source, {"y": None})
    assert not model.connections


# --- 多層 ---


def test_module_inside_a_subsystem_is_updated_in_place(library):
    author, a = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(author, a, library, "甲")
    model, block = wired(lambda m: insert(m, library.modules[0]))
    system = group(place(model), [block])
    [use] = uses(model, library)
    assert use.path == f"{system}/{block}" and use.name == "子系統 › 甲"
    edit(author, a, set_gain(5.0))
    save_revision(author, a, library)
    update(model, use.path, library)
    assert_lag(model, 5.0)
    assert uses(model, library)[0].status is Status.CURRENT


def place(model):
    model.place({node.id: (200 * i, 0) for i, node in enumerate(model.nodes)})
    return model


def test_only_the_outer_module_is_listed(library):
    inner_module = library.create("內", lag())
    outer = Model(LIBRARY)
    insert(outer, inner_module)
    outer_module = library.create("外", outer)
    model = Model(LIBRARY)
    first, second = insert(model, outer_module), insert(model, inner_module)
    assert [use.path for use in uses(model, library)] == [first, second]
    library.revise(inner_module.ref, lag(5.0))
    assert [use.status for use in uses(model, library)] == [Status.CURRENT, Status.OUTDATED]
    model.set_library(first, None)  # 不再取自模組庫後，才列出內層的
    assert [use.path for use in uses(model, library)] == [f"{first}/b1", second]


def test_similar_identifiers_are_not_mistaken_for_inner_modules(library):
    module = library.create("甲", lag())
    model = Model(LIBRARY)
    paths = [insert(model, module) for _ in range(11)]
    for path in paths[1:9]:
        model.remove(path)
    assert [use.path for use in uses(model, library)] == ["b1", "b10", "b11"]


def test_module_cannot_contain_itself(library):
    module = library.create("甲", lag())
    inner = lag()
    system = inner.add_subsystem(Model(LIBRARY), "中間")
    nested = inner.inner(system)
    insert(nested, module)
    inner.set_inner(system, nested)
    with pytest.raises(UserLibraryError, match="包含它自己") as caught:
        library.revise(module.ref, inner)
    assert caught.value.block == "中間 › 甲"
    assert library.create("乙", inner).revision == 1


def test_update_beyond_the_depth_limit_changes_nothing(library):
    module = library.create("甲", lag())
    model = Model(LIBRARY)
    path = insert(model, module)
    for _ in range(MAX_DEPTH - 1):
        outer = Model(LIBRARY)
        path = f"{outer.add_subsystem(model)}/{path}"
        model = outer
    deeper = lag()
    deeper.add_subsystem(Model(LIBRARY))
    library.revise(module.ref, deeper)
    state = model.state()
    with pytest.raises(ModelError, match="層"):
        update(model, path, library)
    assert model.state().same_as(state)


# --- 缺檔與損壞的檔案 ---


def test_model_works_without_the_library(library, tmp_path):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    module = save_new(model, block, library, "甲")
    path = tmp_path / "a.lcmodel"
    save_model(path, model)
    module.path.unlink()
    library.reload()
    opened = load_model(path, LIBRARY).model
    assert opened.check().ok
    assert_lag(opened, 2.0)
    [use] = uses(opened, library)
    assert use.status is Status.MISSING and not use.replaceable
    [notice] = notices(opened, library)
    assert notice.severity is Severity.HINT and "沒有這個模組" in notice.text
    with pytest.raises(UserLibraryError, match="不能更新"):
        update(opened, block, library, discard_changes=True)
    with pytest.raises(UserLibraryError, match="沒有這個模組"):
        save_revision(opened, block, library)
    again = save_new(opened, block, library, "甲")  # 由模型保存的內容重新建立
    assert again.id != module.id and again.ref.digest == module.ref.digest


def test_bad_files_do_not_hide_the_others(library, folder):
    good = library.create("好的", lag())
    text = good.path.read_text("utf-8")
    (folder / "截斷.lcblock").write_text(text[:200], "utf-8")
    (folder / "太新.lcblock").write_text(
        text.replace('"format_version": 1', '"format_version": 9', 1), "utf-8"
    )
    (folder / "模型.lcblock").write_text(dump_model(lag()), "utf-8")
    (folder / "資料夾.lcblock").mkdir()
    (folder / "其他.txt").write_text("無關", "utf-8")
    library.reload()
    assert [m.name for m in library.modules] == ["好的"]
    assert len(library.problems) == 4
    named = "\n".join(p.reason for p in library.problems)
    assert all(name in named for name in ("截斷", "太新", "模型", "資料夾"))


@pytest.mark.parametrize("newer_name", ["a", "z"])
def test_newest_of_two_files_of_the_same_module_is_used(library, folder, newer_name):
    module = library.create("m", lag())
    text = module.path.read_text("utf-8")
    (folder / f"{newer_name}.lcblock").write_text(
        text.replace('"revision": 1', '"revision": 3'), "utf-8"
    )
    library.reload()
    assert [m.revision for m in library.modules] == [3]
    [problem] = library.problems
    assert problem.reason.startswith("「m.lcblock」") and "第 3 版" in problem.reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "ABC"),
        ("revision", 0),
        ("revision", True),
        ("name", " 甲"),
        ("name", ""),
        ("name", "甲\n乙"),
        ("description", None),
        ("model", []),
        ("extra", 1),
    ],
)
def test_invalid_fields_are_refused(library, field, value):
    data = json.loads(userlibrary.dump_module(library.create("甲", lag())))
    with pytest.raises(UserLibraryError):
        userlibrary.parse_module(json.dumps(data | {field: value}), LIBRARY)


@pytest.mark.parametrize(
    "value", [{}, None, {"id": "x", "revision": 1, "digest": "0" * 64}, "revision", "digest"]
)
def test_invalid_reference_in_a_model_is_refused(library, value):
    model, _ = wired(lambda m: insert(m, library.create("甲", lag())))
    data = json.loads(dump_model(model))
    if isinstance(value, str):
        data["blocks"][1]["library"][value] = 0 if value == "revision" else "0"
    else:
        data["blocks"][1]["library"] = value
    with pytest.raises(ModelFileError, match="第 2 個模組"):
        parse_model(json.dumps(data), LIBRARY)


def test_only_subsystems_can_have_a_reference(library):
    model, _ = wired(lambda m: insert(m, library.create("甲", lag())))
    data = json.loads(dump_model(model))
    data["blocks"][0]["library"] = data["blocks"][1]["library"]
    with pytest.raises(ModelFileError, match="不認識的欄位「library」"):
        parse_model(json.dumps(data), LIBRARY)
    with pytest.raises(ModelError, match="不是子系統"):
        model.set_library("b1", None)
    with pytest.raises(UserLibraryError, match="不是取自模組庫"):
        update(model, "b1", library)


def test_reference_is_kept_when_the_subsystem_cannot_be_used(library):
    model, block = wired(lambda m: insert(m, library.create("甲", lag())))
    data = json.loads(dump_model(model))
    data["blocks"][1]["type_version"] = 99
    opened = parse_model(json.dumps(data), LIBRARY).model
    assert opened.node(block).problem is not None
    assert json.loads(dump_model(opened))["blocks"] == data["blocks"]


def test_modules_without_positions_are_arranged(library):
    data = json.loads(userlibrary.dump_module(library.create("甲", lag())))
    for block in data["model"]["blocks"]:
        block["position"] = None
    module = userlibrary.parse_module(json.dumps(data), LIBRARY)
    assert all(module.model.position(node.id) is not None for node in module.model.nodes)


# --- 存入失敗 ---


def test_contents_that_cannot_be_saved(library, folder):
    with pytest.raises(UserLibraryError, match="沒有內容"):
        library.create("甲", Model(LIBRARY))
    data = json.loads(dump_model(lag()))
    data["blocks"][2]["type"] = "missing.block"
    with pytest.raises(UserLibraryError, match="無法使用的模組") as caught:
        library.create("甲", parse_model(json.dumps(data), LIBRARY).model)
    assert caught.value.block == "增益"
    for name in ("", "  ", "甲\n"):
        with pytest.raises(UserLibraryError, match="不合規定"):
            library.create(name, lag())
    assert not folder.exists() and not library.modules


def test_names_and_file_names(library, folder):
    names = ["a/b:c", "a b c", "CON", "..", "長" * 90]
    paths = [library.create(name, lag()).path for name in names]
    assert [p.name for p in paths[:4]] == [
        "a_b_c.lcblock",
        "a_b_c-2.lcblock",
        "_CON.lcblock",
        "_...lcblock",
    ]
    assert all(p.parent == folder for p in paths) and len(paths[4].stem) == 60
    assert {m.name for m in UserLibrary(folder, LIBRARY).modules} == set(names)
    with pytest.raises(UserLibraryError, match="已經有「CON」"):
        library.create(" CON ", lag())
    first = library.modules[0]
    with pytest.raises(UserLibraryError, match="已經有「CON」"):
        library.revise(first.ref, lag(), name="CON")


def test_failed_write_changes_nothing(library, monkeypatch):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    module = save_new(model, block, library, "甲")
    before, state = module.path.read_bytes(), None
    edit(model, block, set_gain(5.0))
    state = model.state()

    def refuse(*_):
        raise PermissionError(13, "拒絕存取")

    monkeypatch.setattr("os.replace", refuse)
    with pytest.raises(UserLibraryError, match="拒絕存取"):
        save_revision(model, block, library)
    with pytest.raises(UserLibraryError, match="拒絕存取"):
        library.create("乙", lag())
    assert [p.name for p in library.folder.iterdir()] == ["甲.lcblock"]
    assert module.path.read_bytes() == before and model.state().same_as(state)
    assert library.get(module.id).revision == 1 and len(library.modules) == 1


def test_folder_that_is_a_file(tmp_path):
    path = tmp_path / "檔案"
    path.write_text("x")
    library = UserLibrary(path, LIBRARY)
    assert len(library.problems) == 1 and not library.modules
    with pytest.raises(UserLibraryError, match="無法建立"):
        library.create("甲", lag())


# --- 自訂程式碼 ---


def test_code_from_the_library_needs_consent(library, tmp_path):
    marker = tmp_path / "執行過"
    inner = Model(LIBRARY)
    code = f"open({str(marker)!r}, 'w').close()\ndef outputs(t, u):\n    return u\n"
    inner.add(CODE, "程式", {"code": code})
    inner.approve_code(inner.pending_code)
    module = library.create("甲", inner)
    library.reload()
    model = Model(LIBRARY)
    block = insert(model, library.modules[0])
    assert list(model.pending_code.values()) == [code]
    model.approve_code(model.pending_code)
    changed = inner.copy()
    changed.set_params("b1", {"code": code + "# 新版\n"})
    library.revise(module.ref, changed)
    update(model, block, library)
    assert len(model.pending_code) == 1  # 更新後的程式碼須重新同意
    assert not marker.exists()


# --- 命令列 ---


def test_cli_lists_and_compares(library, folder, tmp_path, capsys, monkeypatch):
    model, block = wired(lambda m: m.add_subsystem(lag(), "甲"))
    save_new(model, block, library, "濾波", "一階\n細節")
    path = tmp_path / "a.lcmodel"
    save_model(path, model)
    assert cli.main(["library", str(folder)]) == 0
    text = capsys.readouterr().out
    assert "濾波（第 1 版，濾波.lcblock）：一階\n" in text and "共 1 個模組" in text
    assert cli.main(["check", str(path), "--library", str(folder)]) == 0
    assert "模組庫" not in capsys.readouterr().out
    library.revise(model.node(block).library, lag(5.0))
    monkeypatch.setenv(userlibrary.FOLDER_VARIABLE, str(folder))
    assert cli.main(["check", str(path)]) == 0
    text = capsys.readouterr().out
    assert "模組「甲」：模組庫有較新的版本（模型使用第 1 版，模組庫是第 2 版）" in text
    monkeypatch.setenv(userlibrary.FOLDER_VARIABLE, str(tmp_path / "沒有"))
    assert cli.main(["check", str(path)]) == 0
    assert "沒有這個模組" in capsys.readouterr().out
    assert cli.main(["library"]) == 0
    assert "共 0 個模組" in capsys.readouterr().out
    (folder / "壞.lcblock").write_text("{", "utf-8")
    assert cli.main(["library", str(folder)]) == 1
    assert "[無法使用]" in capsys.readouterr().out


def test_default_folder(monkeypatch, tmp_path):
    monkeypatch.delenv(userlibrary.FOLDER_VARIABLE, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert userlibrary.default_folder() == tmp_path / "LabControl" / "library"
    monkeypatch.setenv(userlibrary.FOLDER_VARIABLE, " ")
    assert userlibrary.default_folder() == tmp_path / "LabControl" / "library"
