"""執行中調整參數與逐次讀取資料：不在一步中途生效，讀到的資料不重複、不遺漏，也不錯位。"""

import re
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from test_modelfile import CASES, assert_same_result, attach, simulate

from labcontrol.blocks.library import load_library
from labcontrol.core.block import Block, BlockState
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, ParamSpec, PortSpec, SampleTime
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.recording import RecordingLimitWarning
from labcontrol.engine.simulation import Simulation, SimulationError

LONG = 20.0  # 等待的上限，只用來避免測試卡住


def settle(execution, state=RunState.PAUSED):
    assert execution.wait(LONG)
    status = execution.status
    assert status.state is state, status.error
    return status


def first_order(step="0.01", gain=1.0, **scope):
    """x' = u − k·x，u 是常數 1，k 是增益模組。回傳模擬與各模組的識別碼。"""
    model = Model(load_library())
    ids = {
        "u": model.add("labcontrol.sources.constant", "輸入", {"value": 1.0}),
        "sum": model.add("labcontrol.math.sum", "誤差", {"signs": "+-"}),
        "x": model.add("labcontrol.continuous.integrator", "狀態"),
        "k": model.add("labcontrol.math.gain", "增益", {"gain": gain}),
        "scope": model.add("labcontrol.output.scope", "示波器", scope),
    }
    model.connect((ids["u"], "y"), (ids["sum"], "u1"))
    model.connect((ids["k"], "y"), (ids["sum"], "u2"))
    model.connect((ids["sum"], "y"), (ids["x"], "u"))
    model.connect((ids["x"], "y"), (ids["k"], "u"))
    model.connect((ids["x"], "y"), (ids["scope"], "u1"))
    return Simulation(compile_model(model), step), ids


def counter(step="0.1", **scope):
    """記錄時鐘與它的兩倍向量，因此每一筆都能檢查時間與數值是否對應。"""
    model = Model(load_library())
    clock = model.add("labcontrol.sources.clock", "時鐘")
    vector = model.add("labcontrol.math.gain", "向量", {"gain": [2.0, -3.0]})
    record = model.add("labcontrol.output.scope", "示波器", {"inputs": 2, **scope})
    model.connect((clock, "y"), (vector, "u"))
    model.connect((clock, "y"), (record, "u1"))
    model.connect((vector, "y"), (record, "u2"))
    return Simulation(compile_model(model), step), record


def rows(record, step=0.1):
    """各筆的編號；同時確認所有欄位都屬於同一時刻。"""
    index = np.rint(record.time / step).astype(int)
    np.testing.assert_allclose(record.time, index * step, rtol=1e-12)
    np.testing.assert_array_equal(record.series[0].values, record.time)
    np.testing.assert_allclose(
        record.series[1].values, np.outer(record.time, [2.0, -3.0]), rtol=1e-12
    )
    return index.tolist()


# --- 調整參數 ---


def test_tuned_run_matches_the_piecewise_solution():
    """在已知時刻改變兩個參數，和分段的矩陣指數精確解比對。"""
    simulation, ids = first_order()
    with Execution(simulation, 3, speed=None) as execution:
        execution.start(paused=True)
        settle(execution)
        for changes in ({"k": {"gain": 4.0}}, {"k": {"gain": 0.5}, "u": {"value": -2.0}}):
            for _ in range(100):
                execution.step()
            settle(execution)
            for name, params in changes.items():
                execution.tune(ids[name], params)
            settle(execution)
        execution.resume()
        settle(execution, RunState.FINISHED)
    record = simulation.result["示波器"]
    expected, state = [0.0], np.array([0.0, 1.0])
    for k, u in ((1.0, 1.0), (4.0, 1.0), (0.5, -2.0)):
        for _ in range(100):
            state = expm(np.array([[-k, u], [0.0, 0.0]]) * 0.01) @ [state[0], 1.0]
            expected.append(state[0])
    # RK4 的整段誤差約 (kh)^4/120·t，k = 4 時約 2e-8。
    np.testing.assert_allclose(record.values, expected, atol=3e-8, rtol=0)


class Stage(Block):
    """微分是參數 a；記下每次試算使用的 a 與 b，並讓測試停在一步中途。"""

    spec = BlockSpec(
        "test.stage",
        "試算",
        "測試",
        "測試用",
        (),
        (PortSpec("y", "輸出"),),
        (ParamSpec("a", "A", 1.0, tunable=True), ParamSpec("b", "B", 1.0, tunable=True)),
        SampleTime.continuous(),
    )
    hook = staticmethod(lambda count: None)
    log: list = []

    def initialize(self, context):
        return BlockState(continuous=np.zeros(1))

    def outputs(self, t, u, xc, xd):
        return (float(xc[0]),)

    def derivatives(self, t, u, xc, xd):
        self.hook(len(self.log))
        self.log.append((t, self.params["a"], self.params["b"]))
        return np.array([self.params["a"]])


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.setattr(Stage, "log", [])
    monkeypatch.setattr(Stage, "hook", staticmethod(lambda count: None))
    registry = BlockRegistry()
    registry.register([Stage], "測試")
    model = Model(registry)
    block = model.add("test.stage", "試算")
    return Simulation(compile_model(model), "0.1"), block


def test_change_never_takes_effect_inside_a_step(stage, monkeypatch):
    simulation, block = stage
    reached, release = threading.Event(), threading.Event()

    def hook(count):
        if count == 5:  # 第二步的第二次試算
            reached.set()
            assert release.wait(LONG)

    monkeypatch.setattr(Stage, "hook", staticmethod(hook))
    with Execution(simulation, "0.4", speed=None) as execution:
        execution.start()
        assert reached.wait(LONG)
        execution.tune(block, {"a": 5.0})  # 不等待目前這一步
        execution.tune(block, {"b": 7.0})
        assert dict(simulation.plan.steps[0].block.params) == {"a": 1.0, "b": 1.0}
        release.set()
        settle(execution, RunState.FINISHED)
        assert execution.latest == (0.4, (pytest.approx(0.1 * (1 + 1 + 5 + 5)),))
    # RK4 每步試算 4 次；第二步全部使用原本的值，第三步起全部使用新的值。
    assert [entry[1:] for entry in Stage.log] == [(1.0, 1.0)] * 8 + [(5.0, 7.0)] * 8


def test_tuning_while_waiting_does_not_wait_for_the_next_step():
    simulation, ids = first_order()
    with Execution(simulation, speed=1e-6) as execution:  # 下一步在一萬秒之後
        execution.start()
        deadline = time.monotonic() + LONG
        execution.tune(ids["u"], {"value": 8.0})
        while 8.0 not in execution.latest[1]:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert execution.latest[0] == 0.0


def test_paused_tuning_updates_the_present_but_not_the_past():
    simulation, ids = first_order()
    with Execution(simulation, speed=None) as execution:
        assert execution.latest == (0.0, ())
        execution.start(paused=True)
        settle(execution)
        for _ in range(3):
            execution.step()
        settle(execution)
        before = simulation.result["示波器"]
        x = before.values[-1]
        execution.tune(ids["k"], {"gain": 10.0})
        assert settle(execution).time == pytest.approx(0.03)
        now, signals = execution.latest
        assert now == pytest.approx(0.03)
        assert signals == simulation.signals
        assert {float(s) for s in signals} == {1.0, x, 10 * x, 1 - 10 * x}
        after = simulation.result["示波器"]
        np.testing.assert_array_equal(after.values, before.values)  # 不多一筆，也不改寫
    assert execution.latest == (now, signals)  # 結束後仍保留


def test_bad_changes_are_refused_at_once():
    simulation, ids = first_order()
    with Execution(simulation, speed=None) as execution:
        execution.start(paused=True)
        status = settle(execution)
        for name, changes, message in (
            ("k", {"沒有": 1}, "沒有參數"),
            ("k", {"gain": "文字"}, "增益"),
            ("scope", {"limit": 5}, "不能在執行中調整"),
            ("k", {"gain": [1.0, 2.0]}, "會改變埠"),
            ("sum", {"signs": "+-+"}, "埠"),
        ):
            with pytest.raises(LabControlError, match=message):
                execution.tune(ids[name], changes)
            assert execution.status == status  # 沒有任何要求送出，也沒有停止
        with pytest.raises(SimulationError, match="沒有識別碼"):
            execution.tune("b99", {})
        execution.step()
        settle(execution)


def test_limits_are_checked_against_changes_still_waiting(monkeypatch):
    """上下限必須一起看：先提高上限再提高下限時，兩者都還沒套用也要接受。"""
    model = Model(load_library())
    clock = model.add("labcontrol.sources.clock", "時鐘")
    limit = model.add("labcontrol.nonlinear.saturation", "飽和", {"lower": 0.0, "upper": 1.0})
    model.connect((clock, "y"), (limit, "u"))
    simulation = Simulation(compile_model(model), "0.1")
    execution = Execution(simulation, 1, speed=None)
    execution.tune(limit, {"upper": 5.0})  # 尚未開始，下次開始時套用
    execution.tune(limit, {"lower": 3.0})
    with pytest.raises(LabControlError):
        execution.tune(limit, {"upper": 2.0})
    execution.tune(limit, {"upper": 4.0})
    assert simulation.plan.steps[1].block.params["lower"] == 0.0
    tuned = []
    original = Simulation.tune
    monkeypatch.setattr(
        Simulation, "tune", lambda self, *args: (tuned.append(args), original(self, *args))
    )
    with execution:
        execution.start()
        settle(execution, RunState.FINISHED)
    assert tuned == [(limit, {"upper": 4.0, "lower": 3.0})]  # 合併成一次
    assert execution.latest[1] == (1.0, 3.0)
    # 結束後的調整留到下次開始，之前的調整也仍然有效。
    execution.tune(limit, {"lower": 3.5})
    assert execution.latest[1] == (1.0, 3.0)
    with execution:
        execution.start()
        settle(execution, RunState.FINISHED)
    assert execution.latest[1] == (1.0, 3.5)


def test_changes_being_applied_still_count(stage, monkeypatch):
    """正在套用、還沒寫入模組的參數，也要納入下一次檢查。"""
    simulation, block = stage
    reached, release = threading.Event(), threading.Event()
    seen = []
    original_tune, original_check = Simulation.tune, Simulation.check_tune

    def slow(self, *args):
        reached.set()
        assert release.wait(LONG)
        original_tune(self, *args)

    def check(self, block_id, changes, pending):
        seen.append(dict(pending))
        return original_check(self, block_id, changes, pending)

    monkeypatch.setattr(Simulation, "tune", slow)
    monkeypatch.setattr(Simulation, "check_tune", check)
    with Execution(simulation, speed=None) as execution:
        execution.start(paused=True)
        settle(execution)
        execution.tune(block, {"a": 2.0})
        assert reached.wait(LONG)
        execution.tune(block, {"b": 3.0})
        release.set()
        settle(execution)
        execution.tune(block, {"b": 4.0})
        settle(execution)
    assert seen == [{}, {"a": 2.0}, {}]
    assert dict(simulation.plan.steps[0].block.params) == {"a": 2.0, "b": 4.0}


def test_simultaneous_changes_are_checked_together(monkeypatch):
    """兩個執行緒各自合格、合在一起不合格的調整，後到的要被拒絕，不可兩個都收下。"""
    model = Model(load_library())
    clock = model.add("labcontrol.sources.clock", "時鐘")
    limit = model.add("labcontrol.nonlinear.saturation", "飽和", {"lower": 0.0, "upper": 10.0})
    model.connect((clock, "y"), (limit, "u"))
    execution = Execution(Simulation(compile_model(model), "0.1"), 1)
    reached, release = threading.Event(), threading.Event()
    original, refused = Simulation.check_tune, []

    def check(self, *args):
        result = original(self, *args)
        if not reached.is_set():
            reached.set()
            assert release.wait(LONG)
        return result

    def lower():
        try:
            execution.tune(limit, {"lower": 8.0})
        except LabControlError as error:
            refused.append(error)

    monkeypatch.setattr(Simulation, "check_tune", check)
    first = threading.Thread(target=execution.tune, args=(limit, {"upper": 5.0}))
    second = threading.Thread(target=lower)
    first.start()
    assert reached.wait(LONG)
    second.start()
    second.join(0.1)  # 沒有依序檢查時，這段時間內就會收下
    release.set()
    for thread in (first, second):
        thread.join(LONG)
        assert not thread.is_alive()
    assert len(refused) == 1


def test_restart_clears_the_latest_signals(stage, monkeypatch):
    simulation, _ = stage
    with Execution(simulation, "0.2", speed=None) as execution:
        execution.start()
        settle(execution, RunState.FINISHED)
        assert execution.latest[0] == 0.2
        reached, release = threading.Event(), threading.Event()

        def wait(self, context):
            reached.set()
            assert release.wait(LONG)
            return BlockState(continuous=np.zeros(1))

        monkeypatch.setattr(Stage, "initialize", wait)
        execution.start()
        assert reached.wait(LONG)
        assert execution.latest == (0.0, ())
        release.set()
        settle(execution, RunState.FINISHED)


def test_values_are_converted_and_copied():
    simulation, ids = first_order()
    gain = np.array(2.0)
    execution = Execution(simulation, 1, speed=None)
    execution.tune(ids["k"], {"gain": gain})
    gain[...] = 99.0
    model = Model(load_library())
    step = model.add("labcontrol.sources.step", "步階")
    other = Simulation(compile_model(model), "0.1")
    assert other.check_tune(step, {"step_time": Quantity(500, "ms")}) == {"step_time": 0.5}
    with execution:
        execution.start()
        settle(execution, RunState.FINISHED)
    params = {s.block_id: s.block.params for s in simulation.plan.steps}
    assert params[ids["k"]]["gain"] == 2.0


@pytest.mark.parametrize(("kind", "params"), CASES)
def test_every_builtin_block_can_be_tuned(kind, params):
    """以原本的值調整每個可調參數：檢查用的模組能由已換算的參數建立，且結果逐點不變。"""
    model = Model(load_library())
    block_id = attach(model, kind, params)
    settings = SimulationSettings("rk4", "0.01", "1")
    expected = simulate(model, settings)
    simulation = Simulation(compile_model(model), settings.step, settings.solver)
    block = model.node(block_id).block
    changes = {p.name: block.params[p.name] for p in block.spec.params if p.tunable}
    with warnings.catch_warnings(), Execution(simulation, 1, speed=None) as execution:
        warnings.simplefilter("ignore", RecordingLimitWarning)
        execution.start(paused=True)
        settle(execution)
        for _ in range(5):
            execution.step()
        settle(execution)
        execution.tune(block_id, changes)
        settle(execution)
        execution.resume()
        settle(execution, RunState.FINISHED)
    assert_same_result(simulation.result, expected)


@pytest.mark.parametrize("started", [False, True])
def test_failure_while_applying_stops_and_releases(stage, monkeypatch, started):
    simulation, block = stage
    closed = []
    monkeypatch.setattr(Stage, "terminate", lambda self: closed.append(self.name))
    with Execution(simulation, speed=None) as execution:
        if started:
            execution.start(paused=True)
            settle(execution)

        def fail(self, changes):
            raise ValueError("測試")

        original = Stage.tune
        monkeypatch.setattr(simulation, "check_tune", lambda *_: {"a": 2.0})
        monkeypatch.setattr(Stage, "tune", fail)
        execution.tune(block, {"a": 2.0})
        if not started:
            execution.start()
        assert isinstance(settle(execution, RunState.FAILED).error, ValueError)
        assert not simulation.running
        assert closed == ["試算"] * started
        monkeypatch.setattr(Stage, "tune", original)
        execution.start(paused=True)  # 失敗的調整不會留到下一次
        settle(execution)
        assert simulation.plan.steps[0].block.params["a"] == 1.0


def test_error_from_a_new_value_is_reported():
    """參數本身合格，但使狀態發散：停止並說明，紀錄保留。"""
    simulation, ids = first_order()
    with Execution(simulation, speed=None) as execution:
        execution.start(paused=True)
        settle(execution)
        execution.step()
        settle(execution)
        execution.tune(ids["k"], {"gain": 1e300})
        execution.resume()
        status = settle(execution, RunState.FAILED)
        assert isinstance(status.error, SimulationError)
        assert execution.latest[0] <= status.time
        assert simulation.result["示波器"].time[1] == 0.01


# --- 逐次讀取 ---


@pytest.mark.parametrize("keep", ["latest", "first"])
@pytest.mark.parametrize("limit", [1, 7, 1500])
def test_reading_in_pieces(keep, limit):
    """以隨機間隔讀取，和逐筆模擬的佇列比對；涵蓋容量成長、覆寫與跨過緩衝區結尾。"""
    simulation, block = counter(limit=limit, keep=keep)
    rng = np.random.default_rng(limit)
    reader = simulation.reader(block)
    empty = reader.read()
    assert (empty.record.time.size, empty.missed, empty.restarted) == (0, 0, True)
    total = consumed = 0
    with warnings.catch_warnings(), simulation:
        warnings.simplefilter("ignore", RecordingLimitWarning)
        simulation.start()
        total = 1
        while total < 4000:
            new = reader.read()
            retained = range(max(0, total - limit), total) if keep == "latest" else range(limit)
            expected = [k for k in range(consumed, total) if k in retained]
            assert rows(new.record) == expected
            assert new.missed == total - consumed - len(expected)
            assert new.restarted == (consumed == 0)
            assert new.record.dropped == max(0, total - limit)
            consumed = total
            for _ in range(int(rng.integers(0, max(3, limit * 2 // 3) if total % 3 else 60))):
                simulation.advance()
                total += 1
        reader.read()
        again = reader.read()
        assert (again.record.time.size, again.missed, again.restarted) == (0, 0, False)
        assert again.record.series[1].values.shape == (0, 2)
        # 完整的結果仍包含所有保留的資料。
        expected = range(total - limit, total) if keep == "latest" else range(limit)
        assert rows(simulation.result["示波器"]) == list(expected)


def test_readers_are_independent_and_restart_is_reported():
    simulation, block = counter()
    fast, slow = simulation.reader(block), simulation.reader(block)
    simulation.run("0.5")
    assert rows(fast.read().record) == [0, 1, 2, 3, 4, 5]
    simulation.run("0.7")
    assert rows(fast.read().record) == [6, 7]
    assert rows(slow.read().record) == list(range(8))
    simulation.start()
    simulation.run("1.2")  # 新的一次已超過先前讀到的位置，仍須由頭讀取
    new = fast.read()
    assert new.restarted and new.missed == 0
    assert rows(new.record) == list(range(13))
    simulation.close()
    assert rows(slow.read().record) == list(range(13))  # 結束後仍可讀取
    late = simulation.reader(block).read()
    assert late.restarted and rows(late.record) == list(range(13))


def test_data_already_read_does_not_change():
    simulation, block = counter(limit=4)
    reader = simulation.reader(block)
    with pytest.warns(RecordingLimitWarning), simulation:
        simulation.run("0.3")
        record = reader.read().record
        simulation.run(2)
    assert rows(record) == [0, 1, 2, 3]
    assert not record.time.flags.writeable
    assert not record.series[1].values.flags.writeable


def test_only_recording_blocks_have_readers():
    simulation, ids = first_order()
    with pytest.raises(SimulationError, match="不記錄資料"):
        simulation.reader(ids["k"])
    with pytest.raises(SimulationError, match="沒有識別碼"):
        simulation.reader("b99")


# --- 執行緒 ---


@pytest.fixture
def busy_switching():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(interval)


@pytest.mark.parametrize("limit", [50, 1_000_000])
def test_reading_while_running(busy_switching, limit):
    """模擬不限速執行時，由兩個執行緒讀取；每一筆不是讀到，就是計入讀不到的筆數。"""
    simulation, block = counter(limit=limit)
    problems, gaps = [], []

    def follow():
        try:
            reader, position = simulation.reader(block), 0
            done = False
            while not done:
                done = not execution.status.state.active  # 結束後再讀一次
                new = reader.read()
                index = rows(new.record)
                assert index == list(
                    range(position + new.missed, position + new.missed + len(index))
                )
                position += new.missed + len(index)
                gaps.append(new.missed)
                whole = simulation.result["示波器"]
                whole_index = rows(whole)
                assert whole_index == list(range(whole.dropped, whole.dropped + len(whole_index)))
                now, signals = execution.latest
                assert not signals or signals[0] == now
                np.testing.assert_allclose(signals[1], [2 * now, -3 * now], rtol=1e-12)
            assert position == 6001
        except BaseException as error:
            problems.append(error)

    with Execution(simulation, 600, speed=None) as execution, warnings.catch_warnings():
        warnings.simplefilter("ignore", RecordingLimitWarning)
        execution.start(paused=True)
        settle(execution)
        threads = [threading.Thread(target=follow) for _ in range(2)]
        for thread in threads:
            thread.start()
        execution.resume()
        for thread in threads:
            thread.join(3 * LONG)
            assert not thread.is_alive()
        settle(execution, RunState.FINISHED)
    if problems:
        raise problems[0]
    if limit == 1_000_000:
        assert not any(gaps)


def test_tuning_from_several_threads(stage, busy_switching):
    """各執行緒調整不同的參數，每次成對改變；最後的值都要生效，且每一步內的值不變。"""
    simulation, block = stage
    problems = []

    def operate(name, sign):
        try:
            for k in range(1, 301):
                execution.tune(block, {name: float(sign * k)})
        except BaseException as error:
            problems.append(error)

    with Execution(simulation, speed=None) as execution:
        execution.start()
        threads = [threading.Thread(target=operate, args=args) for args in (("a", 1), ("b", -1))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(LONG)
            assert not thread.is_alive()
        execution.pause()
        settle(execution)
        assert not problems
        assert dict(simulation.plan.steps[0].block.params) == {"a": 300.0, "b": -300.0}
    values = [entry[1:] for entry in Stage.log]
    steps = [values[k : k + 4] for k in range(0, len(values), 4)]
    assert all(len(set(step)) == 1 for step in steps)
    a, b = np.array([step[0] for step in steps]).T
    assert (np.diff(a) >= 0).all() and (np.diff(b[b < 0]) <= 0).all()


# --- 使用說明 ---


def test_user_guide_examples(tmp_path, monkeypatch, capsys):
    """使用說明的例子依序執行，輸出與文件相同。

    最後的值：1 秒時 y = 1 − e^−0.5，之後增益為 3，2 秒時 y = 3 + (1 − e^−0.5 − 3)·e^−1。
    """
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    monkeypatch.chdir(tmp_path)
    names = {}
    for title in ("## 存檔與載入", "### 執行中調整參數與讀取波形"):
        section = text[text.index(f"\n{title}\n") :]
        code, output = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", section, re.S).groups()
        exec(compile(code, "USER_GUIDE.md", "exec"), names)
        assert capsys.readouterr().out == output
    final = 3 + (1 - np.exp(-0.5) - 3) * np.exp(-1)
    assert names["new"].record.series[0].values[-1] == pytest.approx(final, abs=1e-9)


# --- 至少維持一步的調整 ---


def constant(value=0.0, step="0.1", stop=None):
    """一個常數；示波器記錄每一步實際使用的值。"""
    model = Model(load_library())
    ids = [model.add("labcontrol.sources.constant", f"常數{i}", {"value": value}) for i in (1, 2)]
    gain = model.add("labcontrol.nonlinear.saturation", "飽和", {"lower": 0.0, "upper": 0.0})
    record = model.add("labcontrol.output.scope", "示波器", {"inputs": 3})
    clock = model.add("labcontrol.sources.clock", "時鐘")
    model.connect((clock, "y"), (gain, "u"))
    for i, source in enumerate((*ids, gain), 1):
        model.connect((source, "y"), (record, f"u{i}"))
    simulation = Simulation(compile_model(model), step)
    return Execution(simulation, stop, speed=None), (*ids, gain)


def advance(execution, count):
    for _ in range(count):
        execution.step()
    settle(execution)


def recorded(execution):
    """各步的紀錄；第 k 筆在第 k 步結束時記錄。"""
    return [s.values.tolist() for s in execution.simulation.result.records[0].series]


def test_a_press_between_two_steps_is_seen_for_exactly_one_step():
    execution, (block, other, _) = constant()
    with execution:
        execution.start(paused=True)
        settle(execution)
        # 沒有 keep 時，兩次調整都在下一步之前生效，模擬看不到第一次。
        execution.tune(block, {"value": 5.0})
        execution.tune(block, {"value": 0.0})
        advance(execution, 1)
        execution.tune(block, {"value": 5.0}, keep=True)
        execution.tune(block, {"value": 0.0}, keep=True)
        assert execution.params(block)["value"] == 0.0  # 已接受，等下一步
        execution.tune(other, {"value": 7.0})  # 其他模組不受影響
        settle(execution)
        assert execution.latest[1][:2] == (5.0, 7.0)
        advance(execution, 3)
        first, second, _ = recorded(execution)
    assert first == [0.0, 0.0, 5.0, 0.0, 0.0]
    assert second == [0.0, 0.0, 7.0, 7.0, 7.0]


def test_repeated_presses_stay_in_order_and_other_parameters_are_not_lost():
    execution, (_, _, limit) = constant()
    with execution:
        execution.start(paused=True)
        settle(execution)
        for upper in (1.0, 0.0, 2.0, 0.0):
            execution.tune(limit, {"upper": upper}, keep=True)
        execution.tune(limit, {"lower": -1.0})  # 併入最後一批
        with pytest.raises(LabControlError):  # 檢查時包含每一批
            execution.tune(limit, {"lower": 1.5})
        settle(execution)
        seen = []
        for _ in range(5):
            seen.append(dict(execution.simulation.block(limit).params))
            advance(execution, 1)
    assert [p["upper"] for p in seen] == [1.0, 0.0, 2.0, 0.0, 0.0]
    assert [p["lower"] for p in seen] == [0.0, 0.0, 0.0, -1.0, -1.0]


def test_a_kept_value_does_not_delay_unrelated_changes_of_the_same_block():
    execution, (_, _, limit) = constant()
    with execution:
        execution.start(paused=True)
        settle(execution)
        execution.tune(limit, {"upper": 3.0}, keep=True)
        settle(execution)
        execution.tune(limit, {"lower": 1.0})
        settle(execution)
        params = execution.simulation.block(limit).params
        assert (params["lower"], params["upper"]) == (1.0, 3.0)


def test_a_release_after_the_end_is_not_replayed():
    """最後一步之後才輪到的放開，下次開始前就要生效，不可重演按下。"""
    execution, (block, *_) = constant(stop=0.2)
    execution.tune(block, {"value": 5.0}, keep=True)  # 還沒開始，不需要維持
    execution.tune(block, {"value": 1.0}, keep=True)
    with execution:
        execution.start(paused=True)
        settle(execution)
        assert execution.latest[1][0] == 1.0
        execution.tune(block, {"value": 5.0}, keep=True)
        execution.tune(block, {"value": 0.0}, keep=True)
        settle(execution)
        execution.stop()
        assert execution.params(block)["value"] == 0.0
        execution.start()
        settle(execution, RunState.FINISHED)
        assert recorded(execution)[0] == [0.0, 0.0, 0.0]


def test_every_quick_press_is_seen_while_running():
    execution, (block, *_) = constant(step="0.001")
    presses = 200
    with execution:
        execution.start()
        for _ in range(presses):
            execution.tune(block, {"value": 1.0}, keep=True)
            execution.tune(block, {"value": 0.0}, keep=True)
        limit = time.monotonic() + LONG
        while execution._waiting and time.monotonic() < limit:
            time.sleep(0.001)
        execution.pause()
        settle(execution)
        values = np.array(recorded(execution)[0])
    # 第一次按下可能在算出時刻 0 之前就生效，因此和按下前的 0 比較。
    assert np.count_nonzero(np.diff(values, prepend=0.0) > 0) == presses
