"""實機測試程式 R1 與 R2：以模擬裝置、虛擬序列埠和 simavr 中的 Uno 韌體走完。沒有使用任何實際的控制板。"""

import importlib
import json
import math
import os
import select
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from test_controller_code import PID_BASE, closed_loop, random_controller
from test_controller_code import simulate as simulate_controller
from test_firmware import burn, uno, uno_library  # noqa: F401
from test_lockstep import PythonPI

from labcontrol.apps.controller_code import generate_controller
from labcontrol.apps.lockstep import Lockstep
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.io.device import DeviceLostError
from labcontrol.io.protocol import ControllerInfo
from labcontrol.io.simulated import FaultKind, Operation

TOOLS = Path(__file__).parents[1] / "tools" / "hw_check"
NAMES = [
    "連線後是低電位",
    "輸出關閉時送出命令，腳位不變",
    "高電位的分壓",
    "切換 40 次，讀值跟著改變",
    "電腦的命令時限",
    "週期 50 毫秒",
    "週期 20 毫秒",
    "週期 10 毫秒",
    "控制板的看門狗",
    "軟體的緊急停止",
]
RESISTORS = ["--r1", "10k", "--r2", "10k"]
FAST = [*RESISTORS, "--seconds", "0.2"]


def loaded(name, monkeypatch, folder):
    monkeypatch.syspath_prepend(TOOLS)
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "RESULTS", folder / "results")
    return module


@pytest.fixture
def r1(monkeypatch, tmp_path):
    return loaded("r1_loopback", monkeypatch, tmp_path)


@pytest.fixture
def r2(monkeypatch, tmp_path):
    return loaded("r2_controller", monkeypatch, tmp_path)


def answers(*items):
    """依序回答；用完之後再問就是測試失敗。"""
    left = list(items)

    def ask(prompt):
        answer = left.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer() if callable(answer) else answer

    ask.left = left
    return ask


def simulate(r1, tmp_path, ask=None, arguments=FAST):
    path = tmp_path / "result.json"
    code = r1.main(["--simulate", "--output", str(path), *arguments], ask or answers("", "ON"))
    return code, json.loads(path.read_text(encoding="utf-8"))


def failed(result):
    return [check["name"] for check in result["checks"] if not check["passed"]]


@pytest.fixture
def device(r1, monkeypatch):
    """記下建立的模擬裝置與它收到的每個命令。"""
    made = []

    class Watched(r1.SimulatedLoop):
        def __init__(self):
            super().__init__()
            self.written = []
            made.append(self)

        def _write(self, values):
            super()._write(values)
            self.written.append(values["DO0"])

    monkeypatch.setattr(r1, "SimulatedLoop", Watched)
    return made


# --- 模擬裝置 ---


def test_simulated_device_completes(r1, tmp_path, device, capsys):
    ask = answers("", "on")
    code, result = simulate(
        r1, tmp_path, ask, ["--r1", "4.7k", "--r2", "10000", "--seconds", "0.2"]
    )
    assert code == 0 and ask.left == []
    assert result["simulated"] and result["passed"] and result["complete"]
    assert result["driver"] is None and result["problem"] is None
    assert [check["name"] for check in result["checks"]] == NAMES
    data = {check["name"]: check["data"] for check in result["checks"]}
    assert data["高電位的分壓"]["volts"] == pytest.approx([5 * 10 / 14.7] * 50)
    assert device[0].output("DO0") is False
    assert "不能當成實機驗證" in capsys.readouterr().out
    # 每 3 個週期切換一次；讀值是前一個週期的命令，第一次讀取時還是安全值。
    period = data["週期 10 毫秒"]
    assert period["commands"][:9] == [True] * 3 + [False] * 3 + [True] * 3
    assert period["volts"][0] == 0


def test_simulated_result_is_not_saved_by_default(r1, tmp_path):
    assert r1.main(["--simulate", *FAST], answers("", "no")) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("answer", ["", "off", EOFError(), KeyboardInterrupt()])
def test_nothing_is_driven_high_without_consent(r1, tmp_path, device, answer):
    code, result = simulate(r1, tmp_path, answers("", answer))
    assert code == 1
    assert not result["passed"] and not result["complete"] and result["problem"]
    assert [check["name"] for check in result["checks"]] == NAMES[:2]
    assert device[0].written and not any(device[0].written)


def test_cancelling_before_the_connection(r1, device, capsys):
    assert r1.main(["--simulate", *FAST], answers(KeyboardInterrupt())) == 2
    assert device[0].written == []
    assert "已取消" in capsys.readouterr().err


def test_existing_file_is_kept(r1, tmp_path, device, capsys):
    path = tmp_path / "old.json"
    path.write_text("old")
    assert r1.main(["--simulate", "--output", str(path), *FAST], answers()) == 2
    assert path.read_text() == "old" and device == []
    assert "已經存在" in capsys.readouterr().err


# --- 有問題時必須不通過 ---


def test_wrong_wiring_stops_the_test(r1, tmp_path, monkeypatch, device):
    """(接成的電路, 不通過的項目)"""
    cases = [
        (lambda on: 0.0, NAMES[2]),  # 沒有接上
        (lambda on: 5.0 if on else 0.0, NAMES[2]),  # 少了接地端的電阻
        (lambda on: 0.0 if on else 2.5, NAMES[0]),  # 接反
        (lambda on: 5.0, NAMES[0]),  # 接到電源
    ]
    for index, (volts, name) in enumerate(cases):

        def wire(self, output, channel, ratio, volts=volts):
            self.set_input(channel.name, lambda _: volts(self._outputs.get(output)))

        monkeypatch.setattr(r1.SimulatedLoop, "wire", wire)
        folder = tmp_path / str(index)
        folder.mkdir()
        code, result = simulate(r1, folder)
        assert code == 1 and failed(result) == [name]
        assert result["checks"][-1]["name"] == name  # 之後的項目沒有執行
        assert not result["complete"] and not result["passed"]
        assert device[-1].output("DO0") is False


def test_late_readings_fail(r1, tmp_path, monkeypatch):
    """讀值慢一次時，切換與每一種週期都不通過。"""
    original = r1.check_sequence

    def late(loop):
        device, seen = loop.gate._device, [0.0]

        def volts(_):
            seen.append(2.5 if device.output("DO0") else 0.0)
            return seen[-2]

        device.set_input("AI0", volts)
        return original(loop)

    monkeypatch.setattr(r1, "check_sequence", late)
    _, result = simulate(r1, tmp_path)
    assert {NAMES[3], *NAMES[5:8]} <= set(failed(result))
    assert result["complete"] and not result["passed"]


@pytest.mark.parametrize("watchdog", [float("inf"), 1.2, 0.3])
def test_wrong_watchdog_fails(r1, tmp_path, monkeypatch, watchdog):
    """沒有看門狗、太晚動作，或在電腦的時限之前就動作。"""
    original = r1.SimulatedLoop._open

    def opened(self, channels, fallback):
        original(self, channels, fallback)
        self._watchdog = watchdog

    monkeypatch.setattr(r1.SimulatedLoop, "_open", opened)
    _, result = simulate(r1, tmp_path)
    assert NAMES[8] in failed(result)
    assert result["complete"] and not result["passed"]


def test_missing_time_limit_fails(r1, tmp_path, monkeypatch):
    """電腦沒有自動停用時，不可由控制板的看門狗代替而通過。"""
    monkeypatch.setattr(r1.SafeOutputs, "_expire", lambda self: None)
    monkeypatch.setattr(r1, "WATCHDOG", 5.0)
    _, result = simulate(r1, tmp_path)
    assert NAMES[4] in failed(result)


def test_stop_that_does_nothing_fails(r1, tmp_path, monkeypatch):
    monkeypatch.setattr(r1.SafeOutputs, "emergency_stop", lambda self: True)
    _, result = simulate(r1, tmp_path)
    assert failed(result) == [NAMES[9]]


def test_unconfirmed_or_forgotten_stop_fails(r1, tmp_path, monkeypatch):
    """緊急停止沒有得到裝置的確認，或停止後不必解除就能啟用。"""
    original = r1.SafeOutputs.emergency_stop

    def forgotten(self):
        confirmed = original(self)
        self.reset()
        return confirmed

    for index, stop in enumerate((lambda self: original(self) and False, forgotten)):
        monkeypatch.setattr(r1.SafeOutputs, "emergency_stop", stop)
        folder = tmp_path / str(index)
        folder.mkdir()
        _, result = simulate(r1, folder)
        assert failed(result) == [NAMES[9]]


def test_command_accepted_while_disabled_fails(r1, tmp_path, monkeypatch):
    monkeypatch.setattr(r1.SafeOutputs, "write", lambda self, values: values)
    _, result = simulate(r1, tmp_path)
    assert failed(result) == [NAMES[1]] and not result["complete"]


def test_single_wrong_reading_fails(r1, tmp_path, monkeypatch):
    """平均正確但有一次偏離。"""

    def wire(self, output, channel, ratio):
        count = iter(range(10**6))
        self.set_input(channel.name, lambda _: 1.0 if next(count) == 20 else 0.0)

    monkeypatch.setattr(r1.SimulatedLoop, "wire", wire)
    _, result = simulate(r1, tmp_path)
    assert failed(result) == [NAMES[0]]


def test_saving_never_overwrites(r1, tmp_path):
    path = tmp_path / "new" / "result.json"
    sys.modules["hw_common"].save(path, {"a": 1})
    with pytest.raises(FileExistsError):
        sys.modules["hw_common"].save(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}


@pytest.mark.parametrize("kind", FaultKind)
def test_lost_device_is_recorded(r1, tmp_path, monkeypatch, kind):
    original = r1.SimulatedLoop.wire

    def wire(self, *arguments):
        original(self, *arguments)
        self.timeout = 0.05
        self.inject(kind, Operation.READ, skip=170)  # 前三項各讀 50 次，因此發生在切換時

    monkeypatch.setattr(r1.SimulatedLoop, "wire", wire)
    code, result = simulate(r1, tmp_path)
    assert code == 1 and len(result["checks"]) == 3
    assert not result["complete"] and not result["passed"]
    expected = {FaultKind.TIMEOUT: "沒有回應", FaultKind.DISCONNECT: "連線中斷"}[kind]
    assert expected in result["problem"]
    assert ("輸出不明" in result["problem"]) == (kind is FaultKind.DISCONNECT)


def test_interrupting_leaves_the_safe_value(r1, tmp_path, monkeypatch, device):
    def interrupted(loop):
        loop.write(True)
        assert device[0].output("DO0") is True
        raise KeyboardInterrupt

    monkeypatch.setattr(r1, "check_sequence", interrupted)
    code, result = simulate(r1, tmp_path)
    assert code == 1 and result["problem"] == "使用者中斷" and not result["complete"]
    assert device[0].output("DO0") is False


def test_commands_are_sent_again_after_the_watchdog_test(r1, tmp_path, monkeypatch, device):
    """看門狗測試中途中斷時，關閉前的安全值不可被擋下。"""
    original = r1.Loop.falls

    def falls(self, name, earliest, *, block=False):
        if not block:
            return original(self, name, earliest)
        self.write(True)
        self.gate.blocked = True
        raise KeyboardInterrupt

    monkeypatch.setattr(r1.Loop, "falls", falls)
    _, result = simulate(r1, tmp_path)
    assert result["problem"] == "使用者中斷"
    assert device[0].output("DO0") is False


# --- 輸入的內容 ---


def test_resistors(r1):
    assert [r1.ohms(x) for x in ("4700", "4.7k", " 10 K ")] == [4700, 4700, 10000]
    for text in ("", "0", "-1", "1M", "nan", "k", "1e3"):
        with pytest.raises(ValueError):
            r1.ohms(text)
    for pair in ((1000, 1000), (500, 500), (3000, 1000), (1000, 3000), (20000, 20000)):
        assert r1.resistor_problem(*pair) is None
    for pair in ((499, 500), (3100, 1000), (1000, 3100), (20100, 20100)):
        assert r1.resistor_problem(*pair)


def test_resistors_are_asked_again(r1, tmp_path):
    ask = answers("abc", "100", "100", "4.7k", "4.7k", "", "no")
    _, result = simulate(r1, tmp_path, ask, [])
    assert ask.left == []
    assert (result["wiring"]["r1"], result["wiring"]["r2"]) == (4700, 4700)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--simulate", "--r1", "1", "--r2", "1"], "至少要 1 kΩ"),
        (["--simulate", "--out", "AO0", *RESISTORS], "沒有數位輸出「AO0」"),
        (["--simulate", "--in", "DI0", *RESISTORS], "沒有類比輸入「DI0」"),
    ],
)
def test_unusable_arguments(r1, capsys, arguments, message):
    assert r1.main(arguments, answers()) == 2
    captured = capsys.readouterr()
    assert message in captured.out + captured.err


def test_port_is_never_chosen_automatically(r1, capsys):
    pytest.importorskip("serial")
    assert r1.main([], answers()) == 2
    assert "--port" in capsys.readouterr().err


def test_watchdog_matches_the_driver(r1):
    pytest.importorskip("serial")
    from labcontrol.io.serial_port import WATCHDOG_MARGIN

    assert r1.WATCHDOG == r1.COMMAND_TIMEOUT + WATCHDOG_MARGIN


# --- 虛擬序列埠 ---


@pytest.fixture
def board():
    """接好分壓電路、使用模擬韌體的控制板。"""
    from test_serial import Board  # 沒有 pyserial 或虛擬序列埠時略過

    board = Board()
    firmware = board.firmware
    firmware.inputs["AI0"] = lambda _: 2.5 if firmware.outputs.get("DO0") else 0.0
    yield board
    board.unplug()


def saved(r1):
    (path,) = r1.RESULTS.iterdir()
    return path.name, json.loads(path.read_text(encoding="utf-8"))


def test_over_a_serial_port(r1, board):
    tripped = []
    original = board.firmware.poll

    def poll():
        original()
        tripped.append(board.firmware.tripped)

    board.firmware.poll = poll
    code = r1.main(["--port", board.port, *FAST], answers("測試用", "", "", "ON"))
    name, result = saved(r1)
    assert failed(result) == [] and code == 0
    assert result["passed"] and not result["simulated"]
    assert result["driver"] == "labcontrol.serial" and result["board_model"] == "測試用"
    assert name.startswith("R1-board-") and name.endswith(".json")  # 名稱只有中文
    assert any(tripped)  # 由控制板的看門狗停下，不是電腦
    assert board.firmware.outputs == {"DO0": False}


def test_unplugging_over_a_serial_port(r1, board, monkeypatch):
    def unplugged(loop):
        board.unplug()
        loop.read()

    monkeypatch.setattr(r1, "check_sequence", unplugged)
    assert r1.main(["--port", board.port, *FAST], answers("", "", "", "ON")) == 1
    _, result = saved(r1)
    assert not result["complete"] and "輸出不明" in result["problem"]


# --- Uno 的執行檔 ---


def divider(uno):  # noqa: F811
    """D8 經兩個相同的電阻接到 A0。"""
    uno.analog(0, 2.5 if uno.pin(8) else 0.0)


class UnoBoard:
    """在 simavr 中依實際時間執行的 Uno，由虛擬序列埠連線；``circuit`` 是接在腳位上的電路。"""

    def __init__(self, uno, circuit=divider):  # noqa: F811
        self.uno, self._circuit = uno, circuit
        self.behind = 0.0
        self._master, self._slave = os.openpty()
        self.port = os.ttyname(self._slave)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def _run(self):
        start = time.monotonic() - self.uno.clock()
        while not self._done.is_set():
            if select.select([self._master], [], [], 0)[0]:
                self.uno.send(os.read(self._master, 4096))
            now = time.monotonic() - start
            if self.uno.clock() >= now:
                time.sleep(0.0005)
                continue
            self.behind = max(self.behind, now - self.uno.clock())
            data = self.uno.receive(0.0005)
            self._circuit(self.uno)
            if data:
                os.write(self._master, data)

    def unplug(self):
        self._done.set()
        self._thread.join()
        os.close(self._master)
        os.close(self._slave)


def test_with_the_uno_firmware(r1, uno):  # noqa: F811
    import test_serial  # noqa: F401  沒有 pyserial 或虛擬序列埠時略過

    board = UnoBoard(uno)
    try:
        code = r1.main(["--port", board.port, *FAST], answers("simavr", "", "", "ON"))
    finally:
        board.unplug()
    name, result = saved(r1)
    assert failed(result) == [] and code == 0
    assert name.startswith("R1-Arduino-Uno-")
    assert result["wiring"]["output_pin"] == "D8" and result["wiring"]["input_pin"] == "A0"
    assert uno.pin(8) == 0


# --- R2 控制器在環 ---

R2_NAMES = [
    "控制板上是同一個控制器",
    "鎖步：控制器的輸入與輸出和純模擬相同",
    "重送相同的步數時不重算",
    "即時：結果和鎖步完全相同",
]
SHORT = ["--stop-time", "0.6"]


def practise(r2, tmp_path, *arguments, ask=None):
    path = tmp_path / "result.json"
    code = r2.main(
        ["--simulate", "--output", str(path), *(arguments or SHORT)], ask or answers("")
    )
    return code, json.loads(path.read_text(encoding="utf-8"))


def pi_file(folder, solver="rk4"):
    """一階受控體與 PI，控制器和 ``PythonPI`` 相同。"""
    model, path = closed_loop(
        {"numerator": [1.0], "denominator": [1.0, 1.0]},
        {**PID_BASE, "kp": PythonPI.KP, "ki": PythonPI.KI},
    )
    model.set_params(model.nodes[0].id, {"step_time": 0.0})
    file = folder / "迴路.lcmodel"
    save_model(file, model, SimulationSettings(solver=solver, step="0.01", stop_time="1.5"))
    return file, generate_controller(model, path)


def pi_steps(count):
    """手算的精確離散解：每個取樣時刻的（目標，量測，輸出）。"""
    integral, y, rows = 0.0, 0.0, []
    for _ in range(count):
        error = 1 - y
        u = PythonPI.KP * error + integral
        rows.append([1.0, y, u])
        integral += 0.1 * PythonPI.KI * error
        y = u + (y - u) * math.exp(-0.1)
    return np.array(rows)


def test_r2_practice_completes(r2, tmp_path, capsys):
    code, result = practise(r2, tmp_path)
    assert code == 0 and result["passed"] and result["complete"] and result["simulated"]
    assert [check["name"] for check in result["checks"]] == R2_NAMES
    assert result["driver"] is None and result["controller"]["subsystem"] == "轉速控制器"
    data = result["checks"][1]["data"]
    assert data["columns"] == ["輸入「目標」", "輸入「量測」", "輸出「電壓」"]
    # 0.2 秒開始目標是 200，誤差乘以 0.2 超過上限 24 V。
    assert np.array(data["actual"])[:12, [0, 2]].tolist() == [[0, 0]] * 10 + [[200, 24]] * 2
    timing = result["checks"][3]["data"]
    assert timing["period"] == 0.02 and timing["cycles"] == len(timing["responses"]) == 31
    output = capsys.readouterr().out
    assert "不能當成實機驗證" in output and "不需要接任何電路" in output


def test_r2_practice_is_not_saved_by_default(r2, tmp_path):
    assert r2.main(["--simulate", *SHORT], answers("")) == 0
    assert list(tmp_path.iterdir()) == []


def test_r2_reference_is_the_exact_solution(r2, tmp_path):
    file, _ = pi_file(tmp_path)
    _, result = practise(r2, tmp_path, "--model", str(file))
    data = result["checks"][1]["data"]
    np.testing.assert_allclose(data["expected"], pi_steps(16), rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["actual"], pi_steps(16), rtol=0, atol=2e-6)
    np.testing.assert_allclose(data["tolerance"], 1e-4 * pi_steps(16).max(axis=0), rtol=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_r2_practice_board_computes_any_controller(r2, seed):
    """練習用的控制器和整個模型的模擬相同，包含向量、布林與重設。"""
    harness = random_controller(seed)
    model, path = harness.build()
    drive = harness.drive(np.random.default_rng(seed))
    rows = simulate_controller(model, path, 30, drive=drive)
    controller = r2.EngineController(model, generate_controller(model, path))
    assert (controller.info.inputs, controller.info.outputs) == (len(rows[0][0]), len(rows[0][1]))
    for _ in range(2):
        controller.reset()
        for u, y in rows:
            np.testing.assert_allclose(controller.step(u), y, rtol=1e-12, atol=1e-12)


def broken(r2, monkeypatch, name, change):
    """``change(original, self, *引數)`` 取代練習用控制器的方法。"""
    original = getattr(r2.EngineController, name)
    monkeypatch.setattr(
        r2.EngineController, name, lambda self, *a: change(original, self, *a), raising=True
    )


def test_r2_wrong_or_missing_controller_stops(r2, tmp_path, monkeypatch, capsys):
    def another(original, self, model, code):
        original(self, model, code)
        self.info = ControllerInfo(self.info.inputs, self.info.outputs, code.id ^ 1)

    broken(r2, monkeypatch, "__init__", another)
    code, result = practise(r2, tmp_path)
    assert code == 1 and failed(result) == R2_NAMES[:1] and not result["complete"]
    assert len(result["checks"]) == 1 and result["problem"] is None  # 沒有繼續執行
    assert "重新產生控制器程式" in capsys.readouterr().out

    monkeypatch.setattr(r2.SimulatedBoard, "_controller", lambda self: None)
    folder = tmp_path / "沒有"
    folder.mkdir()
    code, result = practise(r2, folder)
    assert code == 1 and result["checks"][0]["data"]["found"] is None
    assert not result["passed"] and "沒有控制器程式" in result["checks"][0]["detail"]


def test_r2_small_calculation_error_fails(r2, tmp_path, monkeypatch):
    """輸出只差 0.03%，超過單精度可以解釋的範圍。"""
    broken(r2, monkeypatch, "step", lambda f, self, u: [y * 1.0003 for y in f(self, u)])
    code, result = practise(r2, tmp_path)
    assert code == 1 and failed(result) == [R2_NAMES[1]]
    assert result["complete"] and not result["passed"]


def test_r2_single_wrong_step_fails(r2, tmp_path, monkeypatch):
    """每次重設後只有第 20 步不同。"""

    def step(original, self, u):
        self.count = 0 if self._simulation is None else self.count + 1
        return [y + 0.01 * (self.count == 20) for y in original(self, u)]

    broken(r2, monkeypatch, "step", step)
    _, result = practise(r2, tmp_path)
    assert failed(result) == [R2_NAMES[1]]
    assert "第 20 步的輸出「電壓」" in result["checks"][1]["detail"]


def test_r2_reset_that_keeps_the_state_fails(r2, tmp_path, monkeypatch):
    broken(r2, monkeypatch, "reset", lambda f, self: None)
    _, result = practise(r2, tmp_path)
    assert failed(result) == [R2_NAMES[3]]
    assert result["checks"][3]["data"]["different"] > 0


def test_r2_recomputed_resend_fails(r2, tmp_path, monkeypatch):
    original, seen = r2.SimulatedBoard._step_controller, []

    def step(self, number, inputs, outputs):
        results = original(self, number, inputs, outputs)
        again = seen[-1:] == [number]
        seen.append(number)
        return tuple(y + 0.001 for y in results) if again else results

    monkeypatch.setattr(r2.SimulatedBoard, "_step_controller", step)
    _, result = practise(r2, tmp_path)
    assert failed(result) == [R2_NAMES[2]]
    data = result["checks"][2]["data"]
    assert data == {"repeated": 4, "changed": [6, 13, 20, 27]}


@pytest.mark.parametrize("error", [DeviceLostError("連線中斷", fix="檢查"), KeyboardInterrupt()])
@pytest.mark.parametrize("calls", [12, 45])  # 鎖步（31 步與 4 次重送）與即時
def test_r2_interruption_is_recorded(r2, tmp_path, monkeypatch, error, calls):
    original, count = r2.SimulatedBoard._step_controller, iter(range(10**6))

    def step(self, *arguments):
        if next(count) == calls:
            raise error
        return original(self, *arguments)

    monkeypatch.setattr(r2.SimulatedBoard, "_step_controller", step)
    code, result = practise(r2, tmp_path)
    assert code == 1 and not result["complete"] and not result["passed"]
    assert len(result["checks"]) == (1 if calls == 12 else 3)
    expected = "使用者中斷" if isinstance(error, KeyboardInterrupt) else "連線中斷"
    assert expected in result["problem"]


def test_r2_checks_the_model_before_connecting(r2, tmp_path, capsys):
    """(引數, 訊息)；都在詢問與連線之前拒絕。"""
    slow, _ = pi_file(tmp_path, solver="rk45")
    code = Model(load_library())
    code.add("labcontrol.custom.python_function", "自訂")
    save_model(tmp_path / "自訂.lcmodel", code, SimulationSettings())
    two = load_model(r2.MODEL, load_library()).model
    (first,) = [node for node in two.nodes if node.inner is not None]
    two.add_subsystem(first.inner, "第二個")
    save_model(tmp_path / "兩個.lcmodel", two, SimulationSettings())
    old = tmp_path / "old.json"
    old.write_text("old")
    cases = [
        (["--model", str(slow)], "不能即時執行"),
        (["--model", str(tmp_path / "自訂.lcmodel")], "自訂程式碼"),
        (["--model", str(tmp_path / "兩個.lcmodel")], "以 --controller 指定控制器"),
        (["--model", str(tmp_path / "沒有.lcmodel")], "無法讀取"),
        (["--controller", "PI"], "「轉速控制器」"),
        (["--stop-time", "0.007"], "0.007"),
        (["--output", str(old)], "已經存在"),
    ]
    for arguments, message in cases:
        assert r2.main(["--simulate", *arguments], answers()) == 2, arguments
        assert message in capsys.readouterr().err
    assert old.read_text() == "old"


def test_r2_cancelling_before_the_connection(r2, monkeypatch, capsys):
    monkeypatch.setattr(r2.SimulatedBoard, "_open", lambda *_: pytest.fail("不可連線"))
    assert r2.main(["--simulate"], answers(KeyboardInterrupt())) == 2
    assert "已取消" in capsys.readouterr().err


def test_r2_port_is_never_chosen_automatically(r2, capsys):
    pytest.importorskip("serial")
    assert r2.main([], answers()) == 2
    assert "--port" in capsys.readouterr().err


def test_r2_over_a_serial_port(r2, tmp_path):
    """控制板以手寫的差分方程計算，不經過產生的程式與引擎。"""
    from test_serial import Board  # 沒有 pyserial 或虛擬序列埠時略過

    file, code = pi_file(tmp_path)
    board = Board(controller=PythonPI(code.id))
    try:
        ask = answers("測試用", "某人", "")
        status = r2.main(["--port", board.port, "--model", str(file)], ask)
    finally:
        board.unplug()
    name, result = saved(r2)
    assert failed(result) == [] and status == 0 and ask.left == []
    assert name.startswith("R2-board-") and not result["simulated"]
    assert (result["board_model"], result["tester"]) == ("測試用", "某人")
    assert result["driver"] == "labcontrol.serial"
    np.testing.assert_allclose(
        result["checks"][1]["data"]["actual"], pi_steps(16), rtol=0, atol=2e-6
    )
    assert board.firmware.outputs == {}  # 沒有驅動任何腳位


def test_r2_with_the_uno_firmware(r2, burn):  # noqa: F811
    """預設的模型：產生的程式和韌體一起編譯，在 simavr 中依實際時間執行。"""
    import test_serial  # noqa: F401  沒有 pyserial 或虛擬序列埠時略過

    model = load_model(r2.MODEL, load_library()).model
    uno = burn(Lockstep(model, r2._subsystem(model, None)).code)  # noqa: F811
    board = UnoBoard(uno)
    try:
        status = r2.main(["--port", board.port, "--stop-time", "3"], answers("simavr", "", ""))
    finally:
        board.unplug()
    name, result = saved(r2)
    assert failed(result) == [] and status == 0
    assert name.startswith("R2-Arduino-Uno-")
    assert all(uno.pin(pin) is None for pin in range(2, 14))  # 全部維持高阻抗
