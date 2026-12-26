"""鎖步執行：子系統改由模擬的控制板計算，和純模擬逐點比對。沒有使用任何實際的控制板。"""

import math
import re
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_controller_code import (
    COMPARE,
    CONSTANT,
    DELAY,
    GAIN,
    LIBRARY,
    LOOPS,
    PID_BASE,
    SCOPE,
    TF,
    Compiled,
    Harness,
    closed_loop,
    needs_compiler,
    random_controller,
)

from labcontrol import cli
from labcontrol.apps.checking import prepare
from labcontrol.apps.controller_code import ControllerCodeError
from labcontrol.apps.lockstep import RETRIES, Lockstep
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, save_model
from labcontrol.engine import execution as execution_module
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution, RunState
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation, SimulationError
from labcontrol.io.client import Client
from labcontrol.io.device import (
    Device,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
)
from labcontrol.io.protocol import ControllerInfo, Decoder, MessageType
from labcontrol.io.simulated import SimulatedDevice
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

SINE = "labcontrol.sources.sine"
TIMED = {"period": 0.1}


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Faulty(Loopback):
    """可以遺失回應、遺失要求或中斷連線。``lose`` 由要求的次序決定要遺失哪一個。"""

    def __init__(self, firmware, sleep):
        super().__init__(firmware, sleep=sleep)
        self.steps = []  # 控制板收到的步數，包含重送
        self.lose = lambda count: None
        self.broken = False

    def send(self, data):
        if self.broken:
            raise OSError("已拔除")
        (frame,) = Decoder().feed(data)
        if frame.type != MessageType.STEP:
            return super().send(data)
        self.steps.append(int.from_bytes(frame.payload[:4], "little"))
        lost = self.lose(len(self.steps) - 1)
        if lost != "要求":
            super().send(data)
        if lost == "回應":
            self._incoming.clear()
        return None


class Board(Device):
    """經由 ``Client`` 使用模擬韌體的裝置，不經過序列埠；時間是假的，因此逾時不必等待。"""

    def __init__(self, controller):
        super().__init__("測試板", (), timeout=0.5)
        self.clock = FakeClock()
        self.firmware = SimulatedFirmware(clock=self.clock, controller=controller)
        self.transport = Faulty(self.firmware, self.clock.sleep)

    def _open(self, channels, fallback):
        self.client = Client(self.transport, clock=self.clock, timeout=self.timeout)
        self.client.open()

    def _controller(self):
        return self.client.controller()

    def _reset_controller(self, id):
        self.client.reset_controller(id)

    def _step_controller(self, number, inputs, outputs):
        return self.client.step_controller(number, inputs, outputs)

    def _read(self, channels):
        raise AssertionError

    def _write(self, values):
        raise AssertionError

    def _close(self):
        pass


class Program:
    """編譯後的控制器，介面和 ``SimulatedController`` 相同。"""

    def __init__(self, code, folder, real="float"):
        self._compiled = Compiled(code, folder, real)
        self.info = ControllerInfo(self._compiled.inputs, self._compiled.outputs, code.id)
        self.reset, self.step = self._compiled.reset, self._compiled.step


class PythonPI:
    """手寫的差分方程，不經過產生的程式與引擎：目標固定是 1，輸入是受控體的輸出。"""

    KP, KI = 2.0, 3.0

    def __init__(self, id):
        self.info = ControllerInfo(2, 1, id)
        self.computed = 0

    def reset(self):
        self.integral = 0.0

    def step(self, inputs):
        self.computed += 1
        error = inputs[0] - inputs[1]
        output = self.KP * error + self.integral
        self.integral += 0.1 * self.KI * error
        return (output,)


def pi_loop():
    """一階受控體 1/(s+1) 與不限制輸出的 PI；目標由 0 開始就是 1。"""
    model, path = closed_loop(
        {"numerator": [1.0], "denominator": [1.0, 1.0]},
        {**PID_BASE, "kp": PythonPI.KP, "ki": PythonPI.KI},
    )
    model.set_params(model.nodes[0].id, {"step_time": 0.0})
    return model, path


def connected(model, path, program=None):
    lockstep = Lockstep(model, path)
    board = Board(PythonPI(lockstep.code.id) if program is None else program(lockstep.code))
    lockstep.controller.device = board
    return lockstep, board


def by_ref(plan, simulation):
    return {s.ref: v for s, v in zip(plan.signals, simulation.signals, strict=True)}


def compare(model, path, folder, steps, step, tolerance, solver="rk4"):
    """每一步的全部訊號都和純模擬相同；回傳鎖步執行與控制板。"""
    lockstep, board = connected(model, path, lambda code: Program(code, folder))
    plan = compile_model(model)
    sizes = []
    with board.connect(), Simulation(plan, step, solver) as pure:
        with Simulation(lockstep.plan, step, solver) as remote:
            pure.start()
            remote.start()
            for k in range(steps):
                expected, actual = by_ref(plan, pure), by_ref(lockstep.plan, remote)
                assert actual.keys() <= expected.keys()
                for ref, value in actual.items():
                    np.testing.assert_allclose(
                        np.asarray(value, float),
                        np.asarray(expected[ref], float),
                        rtol=0,
                        atol=tolerance,
                        err_msg=f"第 {k} 步，{ref}",
                    )
                    assert type(value) is type(expected[ref])
                    assert np.ndim(value) == 0 or not value.flags.writeable
                    assert np.shape(value) == np.shape(expected[ref])
                sizes.append(len(actual))
                pure.advance()
                remote.advance()
    assert min(sizes) > 0
    return lockstep, board


# --- 和純模擬相同 ---


@needs_compiler
@pytest.mark.parametrize("name", LOOPS)
@pytest.mark.parametrize("solver", ["rk4", "euler", "rk45"])
def test_two_fields_match_the_pure_simulation(tmp_path, name, solver):
    model, path = LOOPS[name]
    lockstep, board = compare(model, path, tmp_path, 1000, "0.01", 5e-6, solver)
    # 最後一次前進到 10 秒，因此計算時刻 0 到 10 秒，每 0.1 秒一次。
    assert board.transport.steps == list(range(101))
    assert (lockstep.steps, lockstep.retries) == (101, 0)


def moving(harness):
    """各輸入使用不同頻率的正弦，布林由正弦的正負決定。"""
    model = Model(LIBRARY)
    path = model.add_subsystem(harness.inner, "控制器")
    for n, (port, kind, shape) in enumerate(harness.ports):
        assert shape == ()
        source = model.add(SINE, None, {"amplitude": 2.0, "frequency": 0.31 + 0.17 * n})
        if kind == "boolean":
            zero, test = model.add(CONSTANT, None, {"value": 0.1}), model.add(COMPARE)
            model.connect((source, "y"), (test, "u1"))
            model.connect((zero, "y"), (test, "u2"))
            source = test
        model.connect((source, "y"), (path, port))
    return model, path


@needs_compiler
@pytest.mark.parametrize("seed", range(12))
def test_random_controllers_match_the_pure_simulation(tmp_path, seed):
    """各種模組、多個輸出（可能來自同一個訊號）、布林與沒有使用的輸入。"""
    compare(*moving(random_controller(seed)), tmp_path, 120, "0.05", 2e-4)


@needs_compiler
def test_vectors_nested_subsystem_and_shared_outputs(tmp_path):
    harness = Harness()
    vector = harness.input((3,))
    scalar = harness.input()
    doubled = harness.add(GAIN, {"gain": [2.0, -1.0, 0.5]}, vector)
    harness.output(doubled)
    harness.output(harness.add(DELAY, TIMED, scalar))
    harness.output(doubled)
    inner, path = harness.build()
    inner.set_params(harness.sources[0][0], {"value": [1.0, 2.0, 3.0]})
    inner.set_params(harness.sources[1][0], {"value": 4.0})
    # 控制器放在另一個子系統內，路徑因此有兩層。
    model = Model(LIBRARY)
    outer = model.add_subsystem(inner, "外層")
    lockstep, _ = compare(model, f"{outer}/{path}", tmp_path, 5, "0.1", 0)
    assert lockstep.code.name == "外層 › 控制器"
    assert [port.shape for port in lockstep.controller.output_ports] == [(3,), ()]
    assert sum(port.size for port in lockstep.code.outputs) == 7


def test_closed_loop_matches_the_exact_solution():
    """受控體在兩次取樣之間輸入固定，因此有精確解；控制器由手寫的差分方程計算。"""
    model, path = pi_loop()
    lockstep, board = connected(model, path)
    body = next(n.id for n in model.nodes if n.type_id == TF)
    a = math.exp(-0.1)
    y, integral = 0.0, 0.0
    with board.connect(), Simulation(lockstep.plan, "0.01") as simulation:
        simulation.start()
        for _ in range(50):
            signals = {r.block_id: v for r, v in by_ref(lockstep.plan, simulation).items()}
            assert signals[body] == pytest.approx(y, abs=2e-6)
            u = 2 * (1 - y) + integral
            integral += 0.3 * (1 - y)
            y = a * y + (1 - a) * u
            for _ in range(10):
                simulation.advance()
    assert abs(y - 1) < 0.05  # 已接近目標，不是停在 0


@needs_compiler
def test_blocks_after_the_controller_use_the_new_output(tmp_path):
    """控制器的輸出經過直接饋通的模組時，同一時刻就要使用新的值。"""
    model, path = moving(random_controller(3))
    for port in model.node(path).block.output_ports[:2]:
        model.connect((path, port.name), (model.add(GAIN, None, {"gain": 3.0}), "u"))
    lockstep, _ = compare(model, path, tmp_path, 60, "0.05", 6e-4)
    after = [step.block_id for step in lockstep.plan.steps]
    assert len(after[after.index(path) + 1 :]) >= 2


def test_only_needed_blocks_run_before_the_controller():
    model, path = pi_loop()
    lockstep = Lockstep(model, path)
    order = [step.block_id for step in lockstep.plan.steps]
    assert sorted(order) == sorted(node.id for node in model.nodes)
    assert not any(signal.ref.block_id == path for signal in lockstep.plan.signals)
    for step in lockstep.plan.steps:
        for i in step.outputs:
            assert lockstep.plan.signals[i].ref.block_id.split("/")[0] == step.block_id


# --- 在同一時刻需要控制器的輸出 ---


def two_channels():
    """第二個輸入只經過延遲才影響輸出，因此第一個輸出接回第二個輸入時，純模擬沒有迴路。"""
    harness = Harness()
    first, second = harness.input(hold=False), harness.input(hold=False)
    timed = {"kind": "number", "period": 0.1}
    now = harness.add("labcontrol.discrete.zero_order_hold", timed, first)
    harness.output(now)
    harness.output(harness.add(DELAY, TIMED, second))
    model = Model(LIBRARY)
    path = model.add_subsystem(harness.inner, "控制器")
    source = model.add(SINE)
    ports = [port for port, _, _ in harness.ports]
    model.connect((source, "y"), (path, ports[0]))
    y1 = model.node(path).block.output_ports[0].name
    return model, path, ports[1], y1


def test_input_that_needs_the_output_is_refused():
    model, path, port, output = two_channels()
    gain = model.add(GAIN, "感測器")
    model.connect((path, output), (gain, "u"))
    model.connect((gain, "y"), (path, port))
    compile_model(model)  # 純模擬可以執行
    with pytest.raises(LabControlError, match="經過模組「感測器」.*不能鎖步執行") as caught:
        Lockstep(model, path)
    assert caught.value.block == "控制器" and "單位延遲" in caught.value.fix


def test_output_wired_straight_to_an_input_is_refused():
    model, path, port, output = two_channels()
    model.connect((path, output), (path, port))
    compile_model(model)
    with pytest.raises(LabControlError, match="直接接到控制器自己的輸出"):
        Lockstep(model, path)


@needs_compiler
def test_delay_outside_makes_the_same_feedback_acceptable(tmp_path):
    model, path, port, output = two_channels()
    delay = model.add(DELAY, "延遲", TIMED)
    model.connect((path, output), (delay, "u"))
    model.connect((delay, "y"), (path, port))
    compare(model, path, tmp_path, 40, "0.1", 1e-6)


def test_controllers_that_cannot_be_converted_are_refused():
    harness = Harness()
    harness.output(harness.add(GAIN, None, harness.input(hold=False)))
    model, path = harness.build()
    model.set_params(harness.sources[0][0], {"value": 1.0})
    source = model.add(SINE)
    model.disconnect((path, harness.ports[0][0]))
    model.connect((source, "y"), (path, harness.ports[0][0]))
    with pytest.raises(ControllerCodeError, match="零階保持"):
        Lockstep(model, path)


# --- 逾時、中斷與不相符 ---


def run(lockstep, board, stop="5"):
    simulation = Simulation(lockstep.plan, "0.01")
    with board.connect(), simulation:
        simulation.run(stop)
        return simulation, simulation.signals


@pytest.mark.parametrize("lost", ["要求", "回應"])
def test_lost_messages_are_resent_without_computing_twice(lost):
    lockstep, board = connected(*pi_loop())
    _, expected = run(lockstep, board)
    assert lockstep.retries == 0

    lockstep, board = connected(*pi_loop())
    # 每 5 個要求中連續遺失 2 個，剛好在允許的次數以內。
    board.transport.lose = lambda count: lost if count % 5 in (1, 2) else None
    _, actual = run(lockstep, board)
    assert actual == expected
    assert lockstep.steps == 51 and board.firmware._controller.computed == 51
    assert lockstep.retries == len(board.transport.steps) - 51 > 20


def test_timeout_stops_and_explains():
    lockstep, board = connected(*pi_loop())
    board.transport.lose = lambda count: "回應" if count >= 7 else None
    simulation = Simulation(lockstep.plan, "0.01")
    with board.connect():
        with pytest.raises(DeviceTimeoutError, match=r"第 7 步.*已重送 2 次") as caught:
            simulation.run("5")
        assert caught.value.device == "測試板"
        assert not simulation.running and simulation.time == pytest.approx(0.7)
        assert board.transport.steps[7:] == [7] * (RETRIES + 1)
        # 連線仍保留；恢復後可以從頭執行，重新開始後不受先前的步數影響。
        board.transport.lose = lambda count: None
        simulation.run("1")
        assert (lockstep.steps, lockstep.retries) == (11, 0)
        simulation.close()


def test_unplugged_board_stops_the_execution():
    lockstep, board = connected(*pi_loop())
    simulation = Simulation(lockstep.plan, "0.01")
    with board.connect():
        with pytest.raises(DeviceLostError, match="第 3 步時連線中斷（已拔除）"):
            simulation.run(
                "5", lambda s: setattr(board.transport, "broken", s.step_count >= 29)
            )
        assert board.state is DeviceState.LOST and not simulation.running


def test_restarted_board_is_not_continued():
    lockstep, board = connected(*pi_loop())

    def restart(simulation):
        if simulation.step_count == 25:
            board.firmware.reset()

    with board.connect(), pytest.raises(DeviceLostError, match="重新啟動"):
        Simulation(lockstep.plan, "0.01").run("5", restart)


def test_other_programs_are_refused_before_the_first_step():
    model, path = pi_loop()
    lockstep, board = connected(model, path, lambda code: PythonPI(code.id ^ 1))
    simulation = Simulation(lockstep.plan, "0.01")
    with board.connect(), pytest.raises(LabControlError, match="另一個控制器") as caught:
        simulation.run("1")
    assert f"{lockstep.code.id:08x}" in str(caught.value)
    assert f"{lockstep.code.id ^ 1:08x}" in str(caught.value)
    assert board.transport.steps == []

    lockstep, board = connected(model, path, lambda code: None)
    with board.connect(), pytest.raises(LabControlError, match="沒有控制器程式"):
        Simulation(lockstep.plan, "0.01").run("1")


def test_board_must_be_given_and_connected():
    lockstep, board = connected(*pi_loop())
    with pytest.raises(DeviceStateError, match="沒有連線"):
        Simulation(lockstep.plan, "0.01").start()
    with board.connect():
        pass
    with pytest.raises(DeviceStateError, match="沒有連線，不能計算控制器"):
        board.step_controller(0, (1.0, 0.0), 1)
    lockstep.controller.device = None
    with pytest.raises(DeviceStateError, match="還沒有指定"):
        Simulation(lockstep.plan, "0.01").start()


def test_devices_without_controllers_say_so():
    device = SimulatedDevice()
    with device.connect():
        for action in (
            device.controller,
            lambda: device.reset_controller(1),
            lambda: device.step_controller(0, (), 1),
        ):
            with pytest.raises(DeviceError, match="不能執行控制器程式"):
                action()
        assert device.state is DeviceState.OPEN


def test_values_that_are_not_finite_stop_the_simulation():
    class Broken(PythonPI):
        def step(self, inputs):
            return (math.inf,) if self.computed == 4 else super().step(inputs)

    lockstep, board = connected(*pi_loop(), lambda code: Broken(code.id))
    with board.connect(), pytest.raises(DeviceError, match="無限大"):
        Simulation(lockstep.plan, "0.01").run("5")
    assert board.transport.steps == [0, 1, 2, 3, 4]


def test_step_must_divide_the_period():
    lockstep, _ = connected(*pi_loop())
    with pytest.raises(SimulationError, match="取樣週期 0.1 秒") as caught:
        Simulation(lockstep.plan, Fraction(3, 100))
    assert caught.value.block == "控制器"


# --- 執行控制 ---


def test_tuning_does_not_step_the_board_twice():
    """調整受控體時會重算目前的時刻，但控制板已經算過，到下一個取樣時刻才使用新的值。"""
    model, path = pi_loop()
    lockstep, board = connected(model, path)
    source = model.nodes[0].id
    controller = next(i for s in lockstep.plan.steps if s.block_id == path for i in s.outputs)
    with board.connect(), Simulation(lockstep.plan, "0.1") as simulation:
        simulation.start()
        simulation.advance()
        before = simulation.signals[controller]
        simulation.tune(source, {"final_value": 5.0})
        assert simulation.signals[controller] == before
        assert board.transport.steps == [0, 1]
        simulation.advance()
        assert simulation.signals[controller] > before + 5
        assert board.transport.steps == [0, 1, 2]


def test_execution_can_pause_step_and_restart():
    lockstep, board = connected(*pi_loop())
    with board.connect():
        execution = Execution(Simulation(lockstep.plan, "0.1"), "2", speed=None)
        execution.start()
        execution.wait(10)
        assert execution.status.state is RunState.FINISHED
        assert board.transport.steps == list(range(21))
        execution.start()  # 由時刻 0 重新開始
        execution.wait(10)
        assert board.transport.steps == list(range(21)) * 2


def test_restart_after_a_single_step_computes_it_again():
    lockstep, board = connected(*pi_loop())
    with board.connect(), Simulation(lockstep.plan, "0.1") as simulation:
        simulation.start()
        simulation.start()
        assert board.transport.steps == [0, 0] and board.firmware._controller.computed == 2


# --- 即時模式：使用假時鐘，因此每次的時刻都能手算 ---


class SlowPI(PythonPI):
    """每一步花 ``cost(步數)`` 秒，重設花 0.35 秒；記下開始計算的時刻。"""

    def __init__(self, id):
        super().__init__(id)
        self.cost = lambda k: 0.03
        self.clock, self.begun = None, []

    def reset(self):
        super().reset()
        self.clock.sleep(0.35)

    def step(self, inputs):
        self.begun.append(self.clock())
        self.clock.sleep(self.cost(self.computed))
        return super().step(inputs)


@pytest.fixture
def slow(monkeypatch):
    # 假時鐘只在 sleep 時前進，因此全部的等待都改用它。
    monkeypatch.setattr(execution_module, "_PRECISE_WAIT", 100.0)

    def make(model=None, path=None, stop="5"):
        if model is None:
            model, path = pi_loop()
        lockstep, board = connected(model, path, lambda code: SlowPI(code.id))
        program = board.firmware._controller
        program.clock = board.clock
        realtime = lockstep.realtime(clock=board.clock, sleep=board.clock.sleep)
        run = Execution(Simulation(lockstep.plan, "0.01"), stop, realtime=realtime)
        return lockstep, board, program, run

    return make


def finish(board, run):
    with board.connect(), run:
        run.start()
        assert run.wait(20)
        return run.status


def test_real_time_starts_every_step_on_the_period(slow):
    lockstep, board, program, run_ = slow()
    status = finish(board, run_)
    assert status.state is RunState.FINISHED and status.error is None
    # 開始時的確認與重設花 0.35 秒，之後以第 1 步重新對時，不算逾時。
    assert np.diff(program.begun[1:]) == pytest.approx([0.1] * 49)
    timing = status.timing
    assert (timing.period, timing.cycles) == (0.1, 51)
    assert (timing.overruns, timing.skipped) == (0, 0)
    assert timing.mean_period == pytest.approx(0.1) and timing.jitter < 1e-9
    # 包含電腦的計算與通訊，但假時鐘只在控制板計算時前進。
    assert timing.mean_work == pytest.approx(0.03) == timing.max_work
    assert lockstep.response == pytest.approx((0.03, 0.03))

    # 重新開始時重新量測。
    program.computed, program.cost = 0, lambda k: 0.01
    finish(board, run_)
    assert lockstep.response == pytest.approx((0.01, 0.01))

    # 只改變時刻：結果和一般的鎖步執行完全相同。
    other, other_board = connected(*pi_loop())
    _, expected = run(other, other_board)
    assert run_.latest[1] == expected


def test_late_steps_are_measured_and_do_not_change_the_result(slow):
    lockstep, board, program, run_ = slow()
    program.cost = lambda k: 0.33 if k == 10 else 0.03
    status = finish(board, run_)
    ticks = (np.array(program.begun[1:]) - program.begun[1]) / 0.1
    # 第 10 步佔用 3.3 個週期：略過 2 個時刻，第 11 步晚 0.3 個週期開始，之後回到原本的時刻。
    assert ticks == pytest.approx([*range(10), 12.3, *range(13, 52)])
    assert (status.timing.overruns, status.timing.skipped) == (1, 2)
    assert status.timing.lag == pytest.approx(0.2)
    assert status.timing.max_work == pytest.approx(0.33)
    mean, longest = lockstep.response
    assert longest == pytest.approx(0.33) and mean == pytest.approx((50 * 0.03 + 0.33) / 51)
    assert board.transport.steps == list(range(51))
    _, expected = run(*connected(*pi_loop()))
    assert run_.latest[1] == expected


def test_resending_counts_as_response_time(slow):
    lockstep, board, _, run_ = slow()
    board.transport.lose = lambda count: "要求" if count == 5 else None
    status = finish(board, run_)
    assert lockstep.retries == 1
    assert lockstep.response[1] == pytest.approx(0.53, abs=0.01)  # 等待 0.5 秒後重送
    assert status.timing.overruns == 1 and status.timing.skipped >= 4


def test_real_time_stops_with_the_reason(slow):
    lockstep, board, _, run_ = slow()
    board.transport.lose = lambda count: "回應" if count >= 7 else None
    status = finish(board, run_)
    assert status.state is RunState.FAILED
    assert isinstance(status.error, DeviceTimeoutError)
    assert status.time == pytest.approx(0.7) and lockstep.steps == 7


def test_pause_is_not_counted(slow):
    lockstep, board, program, run_ = slow(stop=None)
    paused = []

    def cost(k):
        if k == 10:
            run_.pause()
        return 0.03

    program.cost = cost
    with board.connect(), run_:
        run_.start()
        assert run_.wait(20) and run_.status.state is RunState.PAUSED
        paused.append(run_.status.time)
        board.clock.sleep(30.0)
        run_.set_stop_time("3")
        run_.resume()
        assert run_.wait(20)
        status = run_.status
    assert paused == [pytest.approx(1.0)]
    assert status.state is RunState.FINISHED
    assert (status.timing.overruns, status.timing.skipped) == (0, 0)
    assert status.timing.max_period == pytest.approx(0.1)
    assert board.transport.steps == list(range(31))


def test_period_fits_both_the_controller_and_the_hardware_blocks():
    model, path = pi_loop()
    lockstep = Lockstep(model, path)
    run_ = Execution(Simulation(lockstep.plan, "0.01"), realtime=lockstep.realtime())
    assert run_.status.timing.period == 0.1
    model.add("labcontrol.hardware.analog_input", None, {"period": 0.04})
    lockstep = Lockstep(model, path)
    run_ = Execution(Simulation(lockstep.plan, "0.01"), realtime=lockstep.realtime())
    assert run_.status.timing.period == 0.02


def test_real_time_needs_steps_that_fit():
    lockstep, _ = connected(*pi_loop())
    with pytest.raises(SimulationError, match="變步長.*不能即時執行"):
        Execution(Simulation(lockstep.plan, "0.01", "rk45"), realtime=lockstep.realtime())
    with pytest.raises(SimulationError, match="不是步長 1/100 秒的整數倍"):
        Execution(
            Simulation(lockstep.plan, "0.01"), realtime=RealTime(exchange=Fraction(1, 30))
        )


def test_no_response_before_the_first_step():
    assert connected(*pi_loop())[0].response is None


# --- 命令列 ---


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, path = pi_loop()
    scope = model.add(SCOPE, "示波器")
    body = next(n.id for n in model.nodes if n.type_id == TF)
    model.connect((body, "y"), (scope, model.node(scope).block.input_ports[0].name))
    save_model("迴路.lcmodel", model, SimulationSettings(step="0.01", stop_time="1"))
    return Lockstep(model, path)


def test_command_line_uses_the_board(folder, capsys, monkeypatch):
    from test_serial import Board as SerialBoard

    from labcontrol.io import serial_port

    opened = []  # 保留連接埠，使它不會由垃圾回收代為關閉

    class Kept(serial_port.SerialTransport):
        def __init__(self, *args):
            super().__init__(*args)
            opened.append(self._port)

    monkeypatch.setattr(serial_port, "SerialTransport", Kept)

    board = SerialBoard(controller=PythonPI(folder.code.id))
    try:
        options = ["--controller", "控制器", "--board", board.port]
        assert cli.main(["run", "迴路.lcmodel", "-o", "板", *options]) == 0
        output = capsys.readouterr().out
        assert "尚未實機驗證" in output and "鎖步執行" in output
        assert "控制板計算了 11 步，逾時後重送 0 次" in output
        assert cli.main(["run", "迴路.lcmodel", "-o", "純"]) == 0
        remote, pure = (
            np.genfromtxt(f"{name}/迴路-示波器.csv", delimiter=",", skip_header=1)
            for name in ("板", "純")
        )
        assert remote.shape == pure.shape == (101, 2)
        np.testing.assert_allclose(remote, pure, rtol=0, atol=2e-6)
        assert board.firmware.outputs == {}  # 沒有驅動任何腳位
        capsys.readouterr()

        # 燒錄的是別的控制器：說明原因，不輸出只有一部分的檔案。
        board.firmware._controller.info = ControllerInfo(2, 1, 1)
        assert cli.main(["run", "迴路.lcmodel", "-o", "錯", *options]) == 2
        assert re.search("另一個控制器（識別碼 00000001", capsys.readouterr().err)
        assert len(opened) == 4 and not any(port.is_open for port in opened)
        assert list(Path("錯").iterdir()) == []
    finally:
        board.unplug()


def test_controller_output_can_be_recorded():
    """示波器接到控制器的輸出：來源模組不由電腦執行，名稱仍和純模擬相同。"""
    model, path = pi_loop()
    output = model.node(path).block.output_ports[0].name
    scope = model.add(SCOPE, "示波器")
    model.connect((path, output), (scope, model.node(scope).block.input_ports[0].name))
    lockstep, board = connected(model, path)
    with board.connect(), Simulation(lockstep.plan, "0.01") as remote:
        remote.run("2")
    with Simulation(compile_model(model), "0.01") as pure:
        pure.run("2")
    (found,), (expected,) = (s.result["示波器"].series for s in (remote, pure))
    assert found.name == expected.name and "控制器 › " in found.name
    np.testing.assert_allclose(found.values, expected.values, rtol=0, atol=2e-6)


def test_command_line_real_time(folder, capsys):
    from test_serial import Board as SerialBoard

    board = SerialBoard(controller=PythonPI(folder.code.id))
    options = ["--controller", "控制器", "--board", board.port]
    try:
        assert cli.main(["run", "迴路.lcmodel", "-o", "鎖步", *options]) == 0
        assert "週期設定" not in capsys.readouterr().out
        # 變步長不能即時執行，在連線之前就說明。
        assert cli.main(["run", "迴路.lcmodel", *options, "--realtime", "--solver", "rk45"]) == 2
        output = capsys.readouterr()
        assert "不能即時執行" in output.err and "由" not in output.out

        begun = time.perf_counter()
        assert cli.main(["run", "迴路.lcmodel", "-o", "即時", *options, "--realtime"]) == 0
        assert time.perf_counter() - begun > 0.9  # 10 個 0.1 秒的週期，第 1 個由重新對時起算
        output = capsys.readouterr().out
        assert "即時模式" in output and "尚未實機驗證" in output and "鎖步執行" not in output
        assert "控制板計算了 11 步" in output
        assert re.search(r"週期設定 100\.00，平均 \d+\.\d\d，最短 .*抖動 \d", output)
        assert re.search(r"控制板的回應（毫秒）：平均 \d+\.\d\d，最長 \d+", output)
        assert re.search(r"逾時 \d+ 次，略過 \d+ 個週期", output)
        first, second = (Path(name, "迴路-示波器.csv").read_bytes() for name in ("鎖步", "即時"))
        assert first == second

        # 來不及時提醒，結果仍相同。
        program = board.firmware._controller
        normal = program.step
        program.step = lambda inputs: (program.computed == 5 and time.sleep(0.25), normal(inputs))[1]
        program.computed = 0
        assert cli.main(["run", "迴路.lcmodel", "-o", "慢", *options, "--realtime"]) == 0
        output = capsys.readouterr().out
        assert "有的週期來不及算完" in output and "計算結果不受影響" in output
        assert Path("慢", "迴路-示波器.csv").read_bytes() == first

        # 中途發生錯誤：說明原因，並顯示停止前的量測。
        program.step = lambda inputs: (math.nan,)
        assert cli.main(["run", "迴路.lcmodel", "-o", "錯", *options, "--realtime"]) == 2
        output = capsys.readouterr()
        assert "無限大或不是數值" in output.err and "週期設定" in output.out
    finally:
        board.unplug()


def test_interrupt_stops_the_real_time_run(monkeypatch):
    lockstep, board = connected(*pi_loop())
    run_ = Execution(Simulation(lockstep.plan, "0.01"), realtime=lockstep.realtime())

    def interrupt(timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_, "wait", interrupt)
    with board.connect(), pytest.raises(KeyboardInterrupt):
        cli._run_realtime(run_)
    assert run_.status.state is RunState.STOPPED


def test_command_line_options_are_checked_first(folder, capsys):
    for options in (["--controller", "控制器"], ["--board", "COM3"]):
        assert cli.main(["run", "迴路.lcmodel", *options]) == 2
        assert "必須一起使用" in capsys.readouterr().err
    assert cli.main(["run", "迴路.lcmodel", "--controller", "別的", "--board", "COM3"]) == 2
    assert "可用的名稱：「控制器」" in capsys.readouterr().err
    assert cli.main(["run", "迴路.lcmodel", "--realtime"]) == 2
    assert "只能和 --controller 一起使用" in capsys.readouterr().err


def test_prepare_accepts_the_lockstep_plan():
    lockstep, _ = connected(*pi_loop())
    settings = SimulationSettings(step="0.02", stop_time="1")
    assert prepare(pi_loop()[0], settings, lockstep.plan).plan is lockstep.plan
