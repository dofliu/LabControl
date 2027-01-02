"""實機測試程式 R1 到 R5：以模擬裝置、虛擬序列埠、本機的網路和 simavr 中的 Uno 韌體走完。沒有使用任何實際的控制板。"""

import errno
import importlib
import itertools
import json
import math
import os
import select
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from test_controller_code import PID_BASE, closed_loop, random_controller
from test_controller_code import simulate as simulate_controller
from test_firmware import burn, libraries, uno, uno_library  # noqa: F401
from test_lockstep import PythonPI

from labcontrol.apps.controller_code import generate_controller
from labcontrol.apps.lockstep import Lockstep
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation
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
    ohms = sys.modules["hw_common"].ohms
    assert [ohms(x) for x in ("4700", "4.7k", " 10 K ")] == [4700, 4700, 10000]
    for text in ("", "0", "-1", "1M", "nan", "k", "1e3"):
        with pytest.raises(ValueError):
            ohms(text)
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


def test_udp_needs_an_address(r1, capsys):
    with pytest.raises(SystemExit):
        r1.main(["--port", "COM3", "--udp"], answers())
    assert "--udp 須和 --address 一起使用" in capsys.readouterr().err


def test_port_is_never_chosen_automatically(r1, capsys):
    pytest.importorskip("serial")
    assert r1.main([], answers()) == 2
    assert "--port" in capsys.readouterr().err


def test_watchdog_matches_the_driver(r1):
    pytest.importorskip("serial")
    from labcontrol.io.board import WATCHDOG_MARGIN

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


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_over_the_network(r1, kind, libraries, monkeypatch, capsys):  # noqa: F811
    """ESP32 韌體的 C++ 核心與網路程式在電腦上執行，腳位由記憶體模擬。"""
    from network_board import TEXT
    from test_wireless_firmware import Served

    served = Served(libraries["ESP32"])
    firmware, serve = served.firmware, served.firmware.serve

    def wired(port):
        firmware.inputs["AI34"] = 1.65 if firmware.outputs.get("DO27") else 0.0
        return serve(port)

    firmware.serve = wired
    for name in ("LABCONTROL_TCP_KEY", "LABCONTROL_UDP_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("getpass.getpass", lambda prompt: TEXT)
    arguments = ["--address", f"127.0.0.1:{served.port}", *(["--udp"] if kind == "udp" else [])]
    try:
        code = r1.main([*arguments, *FAST], answers("測試用", "", "", "ON"))
    finally:
        served.stop()
    _, result = saved(r1)
    assert failed(result) == [] and code == 0
    assert result["driver"] == f"labcontrol.{kind}" and result["board"] == "ESP32，韌體 0.7.0"
    assert firmware.outputs == {"DO27": False} and firmware.violations == 0
    shown = json.dumps(result, ensure_ascii=False) + "".join(capsys.readouterr())
    assert TEXT not in shown and "127.0.0.1" not in json.dumps(result)


def test_unplugging_over_a_serial_port(r1, board, monkeypatch):
    def unplugged(loop):
        board.unplug()
        loop.read()

    monkeypatch.setattr(r1, "check_sequence", unplugged)
    assert r1.main(["--port", board.port, *FAST], answers("", "", "", "ON")) == 1
    _, result = saved(r1)
    assert not result["complete"] and "輸出不明" in result["problem"]
    assert "連線中斷" in result["problem"]
    assert board.port not in json.dumps(result)  # 結果檔會公開，不含連接埠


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
    code = r2.main(["--simulate", "--output", str(path), *(arguments or SHORT)], ask or answers(""))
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


# --- R3 伺服機的位置響應 ---

R3_NAMES = [
    "輸出關閉時不送出命令",
    "小幅試轉",
    "控制板的看門狗",
    "軟體的緊急停止",
    "使用的範圍",
    "速度與延遲",
    "驗證用的動作",
    "死區",
]


@pytest.fixture
def r3(monkeypatch, tmp_path):
    """各個停留的時間縮短，其餘和實際執行相同。"""
    module = loaded("r3_servo", monkeypatch, tmp_path)
    monkeypatch.setattr(module, "ACTUAL_HOLD", module.HOLD, raising=False)
    monkeypatch.setattr(module, "HOLD", 0.03)
    monkeypatch.setattr(module, "SETTLE", 0.05)
    monkeypatch.setattr(module, "PAUSE", 0.05)
    monkeypatch.setattr(module, "RAMP", 20000)
    return module


class Operator:
    """依問題回答。``look`` 在每次回答之前呼叫；``changes`` 是「問題中的文字 → 依序的回答」。"""

    USUAL = (
        ("通過 R1", "y"),
        ("控制板的型號", "測試用"),
        ("測試人員", ""),
        ("舵機的型號", "SG90"),
        ("1 或 2", "1"),
        ("按 Enter", ""),
        ("輸入 ON", "on"),
        ("y", "y"),
    )

    def __init__(self, look=lambda prompt: None, **changes):
        self.look, self.asked = look, []
        self.changes = {text: list(items) for text, items in changes.items()}

    def __call__(self, prompt):
        self.asked.append(prompt)
        self.look(prompt)
        for text, items in self.changes.items():
            if text in prompt and items:
                answer = items.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return answer
        return next(answer for text, answer in self.USUAL if text in prompt)


@pytest.fixture
def arm(r3, monkeypatch):
    """記下建立的模擬裝置與它收到的每個命令。"""
    made = []

    class Watched(r3.SimulatedDevice):
        def __init__(self):
            super().__init__()
            self.written = []
            made.append(self)

        def _write(self, values):
            super()._write(values)
            self.written.append((values["SERVO0"], values["DO0"]))

    monkeypatch.setattr(r3, "SimulatedDevice", Watched)
    return made


def practice(r3, tmp_path, operator=None, *arguments):
    path = tmp_path / "result.json"
    arguments = ["--simulate", "--output", str(path), *arguments]
    code = r3.main(arguments, operator or Operator())
    return code, json.loads(path.read_text(encoding="utf-8"))


def table(path):
    import csv

    with path.open(encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    assert header == ["時間 (s)", "脈寬 (us)", "指示燈"]
    return [(float(t), float(pulse), lit == "true") for t, pulse, lit in rows]


def test_r3_completes(r3, tmp_path, arm):
    idle = []

    def look(prompt):
        # 看門狗的測試刻意擋下寫入，模擬裝置沒有看門狗，因此只有這時還有脈波。
        if arm and arm[0].written and "自己熄滅" not in prompt:
            idle.append((arm[0].output("SERVO0"), arm[0].output("DO0")))

    code, result = practice(r3, tmp_path, Operator(look))
    assert code == 0 and result["passed"] and result["complete"] and result["simulated"]
    assert [check["name"] for check in result["checks"]] == R3_NAMES
    assert len(idle) >= 10 and set(idle) == {(0.0, False)}  # 等待回答時沒有脈波
    assert arm[0].output("SERVO0") == 0 and arm[0].output("DO0") is False
    widths = {width for width, _ in arm[0].written if width}
    assert min(widths) == pytest.approx(0.001) and max(widths) == pytest.approx(0.002)

    changes = {check["name"]: check["data"] for check in result["checks"]}
    expected = {
        "speed": ("速度與延遲", 1000, [2000, 1000] * 5),
        "validation": ("驗證用的動作", 1250, [1750, 1250] * 5),
        "deadband": (
            "死區",
            1500,
            [*range(1504, 1601, 4), *range(1596, 1499, -4)],
        ),
    }
    for name, (title, start, pulses) in expected.items():
        rows = table(tmp_path / f"result-{name}.csv")
        times = [t for t, _, _ in rows]
        assert times == sorted(set(times)) and len(rows) == 2 + 2 * len(pulses)
        assert (times[1] + times[2]) / 2 == pytest.approx(0, abs=1e-5)  # 第一次亮燈
        assert [pulse for _, pulse, _ in rows[2::2]] == pulses and rows[0][1] == start
        lit = [on for _, _, on in rows[2:-1:2]]
        assert lit == [True, False] * (len(pulses) // 2)
        # 改變之前與之後各一筆，數值只在兩者之間改變。
        assert all(a[1:] == b[1:] for a, b in zip(rows[::2], rows[1::2], strict=True))
        data = changes[title]
        assert data["start"] == start and [c[2] for c in data["commands"]] == pulses
        assert np.diff([c[0] for c in data["commands"]]) == pytest.approx(0.03, abs=0.02)


def test_r3_moves_slowly_between_the_steps(r3, tmp_path, arm, monkeypatch):
    """步階只出現在拍攝時；其餘的移動每次最多改變一小段。"""
    monkeypatch.setattr(r3, "RAMP", 500)
    monkeypatch.setattr(r3, "RAMP_INTERVAL", 0.0005)
    monkeypatch.setattr(r3, "film", lambda *arguments: True)
    practice(r3, tmp_path)
    widths = [width for width, _ in arm[0].written]
    moving = [(a, b) for a, b in itertools.pairwise(widths) if a and b]
    assert max(abs(a - b) for a, b in moving) <= 500e-6 * 0.0005 + 1e-12
    # 停止脈波之後，由相同的位置繼續。
    pulses = [w for w in widths if w]
    assert max(abs(a - b) for a, b in itertools.pairwise(pulses)) <= 500e-6 * 0.0005 + 1e-12


@pytest.mark.parametrize("answer", ["", "off", EOFError(), KeyboardInterrupt()])
def test_r3_sends_no_pulse_without_consent(r3, tmp_path, arm, answer):
    code, result = practice(r3, tmp_path, Operator(**{"輸入 ON": [answer]}))
    assert code == 1 and not result["complete"] and result["problem"]
    assert arm[0].written and set(arm[0].written) == {(0.0, False)}


@pytest.mark.parametrize(
    ("question", "count"),
    [("小幅來回", 2), ("自己熄滅", 3), ("沒有轉動", 4), ("兩端", 5), ("清楚入鏡", 6)],
)
def test_r3_stops_when_something_is_wrong(r3, tmp_path, arm, question, count):
    """回答沒有之後，不再送出脈波；不合規定的回答會再問一次。"""
    operator = Operator(**{question: ["?", "N"]})
    code, result = practice(r3, tmp_path, operator)
    assert code == 1 and failed(result) == [R3_NAMES[count - 1]]
    assert len(result["checks"]) == count and not result["complete"]
    assert question in operator.asked[-1] and question in operator.asked[-2]
    assert arm[0].written[-1] == (0.0, False)
    assert (tmp_path / "result-speed.csv").exists() == (count == 6)


def test_r3_films_again(r3, tmp_path):
    code, result = practice(r3, tmp_path, Operator(清楚入鏡=["r", "r"]))
    attempts = [check["data"].get("attempts") for check in result["checks"][5:]]
    assert code == 0 and attempts == [3, 1, 1]
    assert len(table(tmp_path / "result-speed.csv")) == 22


def test_r3_interrupted_while_moving(r3, tmp_path, arm, monkeypatch):
    original = r3.Rig.play

    def play(self, pulses):
        monkeypatch.setattr(r3.time, "sleep", interrupt)
        return original(self, pulses)

    def interrupt(seconds):
        assert arm[0].output("SERVO0") > 0
        monkeypatch.undo()
        raise KeyboardInterrupt

    monkeypatch.setattr(r3.Rig, "play", play)
    path = tmp_path / "result.json"
    assert r3.main(["--simulate", "--output", str(path)], Operator()) == 1
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["problem"] == "使用者中斷" and len(result["checks"]) == 5
    assert arm[0].output("SERVO0") == 0 and arm[0].output("DO0") is False


def test_r3_late_or_limited_commands_stop_the_test(r3, tmp_path, monkeypatch):
    """命令逾時或被限制時，實際的動作和紀錄不同，不可繼續。"""
    with monkeypatch.context() as patch:
        patch.setattr(r3, "RESEND", 0.7)
        patch.setattr(r3, "PAUSE", 1.5)
        _, result = practice(r3, tmp_path)
    assert "沒有新的命令" in result["problem"] and not result["complete"]

    original = r3.SafeOutputs.write

    def limited(self, values):
        sent = original(self, values)
        return sent and {**sent, "SERVO0": min(sent["SERVO0"], 0.0015)}

    monkeypatch.setattr(r3.SafeOutputs, "write", limited)
    (tmp_path / "b").mkdir()
    _, result = practice(r3, tmp_path / "b")
    assert "被限制成 1500 us" in result["problem"]


def test_r3_stop_that_does_nothing_fails(r3, tmp_path, monkeypatch):
    monkeypatch.setattr(r3.SafeOutputs, "emergency_stop", lambda self: True)
    _, result = practice(r3, tmp_path)
    assert failed(result) == [R3_NAMES[3]]


@pytest.mark.parametrize("name", ["result.json", "result-deadband.csv"])
def test_r3_keeps_existing_files(r3, tmp_path, arm, capsys, name):
    (tmp_path / name).write_text("old")
    path = tmp_path / "result.json"
    assert r3.main(["--simulate", "--output", str(path)], Operator()) == 2
    assert (tmp_path / name).read_text() == "old" and arm == []
    assert "已經存在" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments", [["--low", "499"], ["--low", "1301"], ["--high", "1699"], ["--high", "nan"]]
)
def test_r3_unusable_range(r3, arguments, capsys):
    with pytest.raises(SystemExit):
        r3.main(["--simulate", *arguments], Operator())
    assert "--low 須在 500 到 1300 之間" in capsys.readouterr().err


def test_r3_wider_range(r3, tmp_path, arm):
    code, result = practice(r3, tmp_path, None, "--low", "600", "--high", "2300")
    assert code == 0 and (result["low_us"], result["high_us"]) == (600, 2300)
    assert max(width for width, _ in arm[0].written) == pytest.approx(0.0023)


def test_r3_limits_are_given_to_the_safety_layer(r3, tmp_path, monkeypatch):
    """動作的計算有錯時，安全管理仍須擋在使用者指定的範圍內。"""
    given = []

    class Kept(r3.SafeOutputs):
        def __init__(self, device, limits, **options):
            super().__init__(device, limits, **options)
            given.append(self.limits)

    monkeypatch.setattr(r3, "SafeOutputs", Kept)
    arguments = ("--low", "900", "--high", "1800")
    practice(r3, tmp_path, Operator(**{"輸入 ON": ["no"]}), *arguments)
    servo, lamp = given[0]["SERVO0"], given[0]["DO0"]
    assert (servo.minimum, servo.maximum) == pytest.approx((0.0009, 0.0018))
    assert servo.safe == 0 and lamp.safe is False


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"通過 R1": ["n"]}, "先完成 R1"),
        ({"1 或 2": ["2"]}, "不可由板上供電"),
    ],
)
def test_r3_conditions_before_connecting(r3, plugged, capsys, changes, message):
    """模擬的控制板沒有 SERVO9，因此當成不可由板上供電的板子。"""
    assert r3.main(["--port", plugged.port], Operator(**changes)) == 2
    assert message in capsys.readouterr().err
    assert plugged.firmware.outputs == {} and not r3.RESULTS.exists()


def test_r3_board_power_needs_an_unloaded_servo(r3, tmp_path, arm, capsys):
    arguments = ["--simulate"]
    assert r3.main(arguments, Operator(**{"1 或 2": ["2"], "沒有負載": ["n"]})) == 2
    assert "外接的 5 V 電源" in capsys.readouterr().err and arm[0].written == []


@pytest.fixture
def plugged():
    from test_serial import Board  # 沒有 pyserial 或虛擬序列埠時略過

    board = Board()
    yield board
    board.unplug()


def test_r3_over_a_serial_port(r3, plugged, monkeypatch):
    monkeypatch.setattr(r3, "PAUSE", 0.5)  # 看門狗動作之後才提問
    seen = []

    def look(prompt):
        if "自己熄滅" in prompt:  # 電腦沒有送出安全值，由控制板的看門狗停止
            seen.append((plugged.firmware.tripped, dict(plugged.firmware.outputs)))

    assert r3.main(["--port", plugged.port], Operator(look)) == 0
    names = sorted(path.name for path in r3.RESULTS.iterdir())
    assert len(names) == 4 and all(name.startswith("R3-board-") for name in names)
    (path,) = r3.RESULTS.glob("*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["passed"] and not result["simulated"]
    assert (result["servo_model"], result["power"]) == ("SG90", "外接 5 V 電源")
    safe = {"SERVO0": 0.0, "DO0": False}
    assert seen == [(True, safe)] and plugged.firmware.outputs == safe


def test_r3_with_the_uno_firmware(r3, uno, monkeypatch):  # noqa: F811
    """以 simavr 量測腳位 9 的脈波與指示燈，和紀錄的命令比對。"""
    import test_serial  # noqa: F401  沒有 pyserial 或虛擬序列埠時略過

    monkeypatch.setattr(r3, "HOLD", 0.107)
    monkeypatch.setattr(r3, "PAUSE", 0.5)
    edges, lights = [], []

    def circuit(uno):
        edges.extend(e for e in uno.edges() if e[1] == 9)
        lit = uno.pin(13)
        if not lights or lights[-1][1] != lit:
            lights.append((uno.clock(), lit))

    board = UnoBoard(uno, circuit)
    dark = []

    def look(prompt):
        if "自己熄滅" in prompt or "沒有轉動" in prompt or "清楚入鏡" in prompt:
            dark.append(uno.pin(13))

    try:
        code = r3.main(["--port", board.port], Operator(look, **{"1 或 2": ["2"]}))
    finally:
        board.unplug()
    assert code == 0 and dark == [0] * 5
    (path,) = r3.RESULTS.glob("*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert path.name.startswith("R3-Arduino-Uno-") and result["power"] == "控制板的 5V 腳位"
    assert result["wiring"]["servo_pin"] == "D9" and result["wiring"]["led_pin"] == "D13"

    assert [level for _, _, level in edges] == [1, 0] * (len(edges) // 2)  # 沒有被截斷
    starts = np.array([t for t, _, _ in edges[::2]])
    widths = 1e6 * (np.array([t for t, _, _ in edges[1::2]]) - starts)
    assert widths.min() > 999 and widths.max() < 2001
    # 死區是最後一組：由指示燈每次改變之後第二個脈波，得到和紀錄相同的脈寬。
    commands = result["checks"][-1]["data"]["commands"]
    changes = [t for t, lit in lights if lit is not None][-len(commands) :]
    for at, (_, _, pulse, _) in zip(changes, commands, strict=True):
        after = np.flatnonzero(starts > at)[:2]
        assert starts[after[0]] - at < 0.0205  # 最晚在下一個脈波生效
        assert widths[after[1]] == pytest.approx(pulse, abs=0.6)
    assert uno.pin(9) == 0


def positions(pulses, hold, rate, band=10, speed=600):
    """以「位置伺服」模組模擬這一組動作，每 1 ms 一步，再取出每一格的角度（deg）。

    第一次命令在 0 秒，之前有一段靜止。
    """
    params = {"pulse_low": 0.0005, "pulse_high": 0.0024, "angle_low": -np.pi / 2}
    params |= {"angle_high": np.pi / 2, "max_speed": np.radians(speed), "dead_band": band * 1e-6}
    params["initial_angle"] = float((pulses[0] - 1450) / 1900 * np.pi)
    model = Model(load_library())
    pulse = model.add("labcontrol.sources.constant", "脈寬", {"value": pulses[0] * 1e-6})
    servo = model.add("labcontrol.actuators.position_servo", "伺服機", params)
    scope = model.add("labcontrol.output.scope", "紀錄")
    model.connect((pulse, "y"), (servo, "u"))
    model.connect((servo, "y"), (scope, "u1"))
    with Simulation(compile_model(model), step="0.001") as simulation:
        for k, width in enumerate(pulses):
            simulation.tune(pulse, {"value": width * 1e-6})
            simulation.run(f"{(k + 1) * hold:.3f}")
    record = simulation.result["紀錄"]
    frames = np.arange(int(hold * len(pulses) * rate)) / rate
    return frames - hold, np.degrees(np.interp(frames, record.time, record.series[0].values))


def test_r3_steps_recover_the_speed_and_delay(r3):
    """以程式中的動作模擬每秒 240 格的量測，由指示燈得到已知的速度；延遲是等待更新的時間。"""
    from labcontrol.analysis.positioning import command_times, measure_motion
    from labcontrol.analysis.workspace import Variable

    hold = r3.ACTUAL_HOLD
    for pulses in (r3.speed_pulses(1000, 2000), r3.speed_pulses(1250, 1750)):
        time_, angle = positions(pulses, hold, 240)
        angle += np.random.default_rng(1).normal(0, 0.1, len(angle))
        measured = Variable("角度", angle, "deg", time_)
        lit = np.floor(time_ / hold + 1e-9).astype(int) % 2 == 0
        lamp = Variable("指示燈", lit & (time_ >= -1e-9), None, time_)
        at, late = command_times(lamp)
        found = measure_motion(measured, at, command_error=late)
        assert len(found.moves) == 10
        assert abs(found.speed.value - 600) < found.speed.error < 40
        # 每次命令在脈波週期中的位置不同，因此各次等待更新的時間不同，涵蓋大部分的週期。
        waits = [-(k * 1007) % 20 / 1000 for k in range(1, 11)]
        assert max(waits) - min(waits) == 0.015
        for move, wait in zip(found.moves, waits, strict=True):
            assert abs(move.delay.value - wait) < move.delay.error < 0.004
        assert abs(found.delay.value - np.mean(waits)) < found.delay.error


@pytest.mark.parametrize(("band", "most"), [(6, 8), (10, 4), (20, 4)])
def test_r3_steps_recover_the_dead_band(r3, tmp_path, band, most):
    """由存成的 CSV 匯入脈寬，和每秒 30 格的角度一起估計死區。"""
    from labcontrol.analysis.importing import TimeAxis, import_table, time_title
    from labcontrol.analysis.positioning import measure_dead_band, resting_positions
    from labcontrol.analysis.textfile import read_table
    from labcontrol.analysis.workspace import Variable

    hold, pulses = r3.ACTUAL_HOLD, r3.dead_band_pulses()
    commands = [
        r3.Command(50 + k * hold - 0.004, 50 + k * hold + 0.004, pulse, k % 2 == 0)
        for k, pulse in enumerate(pulses[1:])
    ]
    path = tmp_path / "r-deadband.csv"
    path.write_text(r3.as_csv(pulses[0], commands), encoding="utf-8-sig")
    text = read_table(path)
    imported = import_table(text, TimeAxis(time_title(text)))  # 精靈預先選擇的時間欄
    given = {v.name: v for v in imported.variables}
    assert given["脈寬"].unit == "us" and given["指示燈"].values.dtype == np.bool_

    time_, angle = positions(pulses, hold, 30, band)
    # 影片壓縮使每次停止的位置各有固定的偏差，停止期間的起伏看不出來。
    rng = np.random.default_rng(2)
    offsets = rng.normal(0, 0.035, len(pulses) + 1)
    angle += offsets[np.floor((time_ + hold) / hold + 1e-9).astype(int)]
    angle += rng.normal(0, 0.01, len(angle))
    rests = resting_positions(Variable("角度", angle, "deg", time_), given["脈寬"])
    assert rests.commands.values.tolist() == pulses
    # 由沒有移動的命令得到每次停止之間的偏差，因此程序不要求使用者自行填入。
    assert rests.noise == pytest.approx(0.07, rel=0.35) and "沒有移動時" in rests.notes[0]
    for noise in (rests.noise, 0.1):
        found = measure_dead_band(rests.commands, rests.positions, noise)
        assert abs(found.band.value - band) < found.band.error < most
    assert found.slope.value == pytest.approx(180 / 1900, rel=0.03)


def test_r3_example_is_the_same_motion(r3):
    """範例的脈寬和程式送出的相同，因此可以直接和量測比對。"""
    opened = load_model(
        Path(__file__).parents[1] / "examples" / "sg90_steps.lcmodel", load_library()
    )
    pulse = next(node for node in opened.model.nodes if node.name == "脈寬").block
    pulses = r3.speed_pulses(1000, 2000)
    assert float(opened.settings.stop_time) == pytest.approx(r3.ACTUAL_HOLD * (len(pulses) - 1))
    for k, expected in enumerate(pulses[1:]):
        (value,) = pulse.outputs((k + 0.5) * r3.ACTUAL_HOLD, (), np.empty(0), np.empty(0))
        assert value == pytest.approx(expected * 1e-6)


def test_r3_analysis_corrects_the_model(r3):
    """R3 的分析：估計參數、修正範例，再以沒有用過的動作確認誤差變小。

    「實體」是參數不同、另外晚 8 ms 的模型加上雜訊，不是實際的量測。
    """
    from labcontrol.analysis.comparison import compare
    from labcontrol.analysis.positioning import (
        command_times,
        measure_dead_band,
        measure_motion,
        resting_positions,
    )
    from labcontrol.analysis.workspace import Variable

    rng, hold = np.random.default_rng(5), r3.ACTUAL_HOLD

    def filmed(pulses, rate, noise):
        moment, angle = positions(pulses, hold, rate, 14, 480)
        angle = np.interp(moment - 0.008, moment, angle) + rng.normal(0, noise, len(moment))
        steps = np.floor((moment + hold) / hold + 1e-9).astype(int)
        lamp = Variable("指示燈", steps % 2 == 1, None, moment)
        return Variable("角度", angle, "deg", moment), lamp, np.array(pulses, float)[steps]

    speed, lamp, _ = filmed(r3.speed_pulses(1000, 2000), 240, 0.1)
    at, late = command_times(lamp)
    motion = measure_motion(speed, at, command_error=late)
    assert len(motion.moves) == 10
    assert abs(motion.speed.value - 480) < motion.speed.error < 20
    staircase, _, pulse = filmed(r3.dead_band_pulses(), 30, 0.03)
    rests = resting_positions(staircase, Variable("脈寬", pulse, "us", staircase.time))
    band = measure_dead_band(rests.commands, rests.positions, 0.1).band
    assert abs(band.value - 14) < band.error < 5

    measured, _, _ = filmed(r3.speed_pulses(1250, 1750), 240, 0.1)
    path = Path(__file__).parents[1] / "examples" / "sg90_steps.lcmodel"

    def difference(changes):
        opened = load_model(path, load_library())
        ids = {node.name: node.id for node in opened.model.nodes}
        opened.model.set_params(ids["脈寬"], {"amplitude": 250e-6})
        start = {"initial_angle": np.radians(-200 / 1900 * 180)}
        opened.model.set_params(ids["SG90"], start | changes)
        with Simulation(compile_model(opened.model), step=opened.settings.step) as simulation:
            simulation.run(opened.settings.stop_time)
        record = simulation.result["示波器"]
        found = Variable("模擬", record.series[0].values, "rad", record.time)
        return compare(found, measured, delay=(-0.02, 0.05), at_rest=True)

    def best(changes):
        """控制板的脈波何時開始是未知的，因此各試四個更新偏移，取誤差最小的。"""
        tried = [difference({**changes, "offset": ms / 1000}) for ms in (0, 5, 10, 15)]
        return min(tried, key=lambda found: found.rmse.values), tried

    before, _ = best({})
    corrected = {"max_speed": np.radians(motion.speed.value), "dead_band": band.value * 1e-6}
    after, tried = best(corrected)
    assert after.rmse.unit == "deg" and after.rmse.values < 0.5 * before.rmse.values
    # 偏移不正確時，誤差主要來自等待脈波的時間，看不出參數是否正確。
    assert max(found.rmse.values for found in tried) > 2 * after.rmse.values


# --- R4 計數通道 ---

R4_NAMES = [
    "輸出關閉時送出命令，計數不變",
    "兩條線都有作用，A 領先 B 時增加",
    "正反轉，每次改變後讀取",
    "連續改變多次才讀取",
    "正轉並換算角度，週期 50 毫秒",
    "反轉並換算角度，週期 20 毫秒",
]
R4_FAST = ["--ra", "1k", "--rb", "4.7k", "--seconds", "0.3"]


@pytest.fixture
def r4(monkeypatch, tmp_path):
    return loaded("r4_counter", monkeypatch, tmp_path)


@pytest.fixture
def loop(r4, monkeypatch):
    """記下建立的模擬裝置；``start`` 是開始時的計數。"""
    made = []

    class Watched(r4.SimulatedLoop):
        start = 0

        def __init__(self):
            super().__init__()
            self.total = self.start
            made.append(self)

    monkeypatch.setattr(r4, "SimulatedLoop", Watched)
    return made


def turning(r4, tmp_path, ask=None):
    path = tmp_path / "result.json"
    arguments = ["--simulate", "--output", str(path), *R4_FAST]
    code = r4.main(arguments, ask or answers("", "ON"))
    return code, json.loads(path.read_text(encoding="utf-8"))


def positions_of(counts):
    """不使用程式中的方法，由 16 位元的計數還原連續的位置。"""
    return np.unwrap(np.array(counts, dtype=float), period=2**16)


@pytest.mark.parametrize("start", [0, 32700, -32760])
def test_r4_completes(r4, tmp_path, loop, capsys, start):
    """包含計數在測試中溢位。"""
    r4.SimulatedLoop.start = start
    ask = answers("", "on")
    code, result = turning(r4, tmp_path, ask)
    assert failed(result) == [] and code == 0 and ask.left == []
    assert result["test"] == "R4" and result["simulated"] and result["complete"]
    assert [check["name"] for check in result["checks"]] == R4_NAMES
    data = [check["data"] for check in result["checks"]]
    moved = np.diff(positions_of(data[2]["counts"]))
    assert moved.tolist() == data[2]["steps"] and {*data[2]["steps"]} == {1, -1}
    assert min(np.cumsum(moved)) < 0 < max(np.cumsum(moved))
    assert all(expected == seen for expected, seen in data[3]["samples"])
    for values, direction, period in ((data[4], 1, 0.05), (data[5], -1, 0.02)):
        assert np.diff(positions_of(values["counts"])).tolist() == (
            [0] + [direction] * (len(values["counts"]) - 2)
        )
        turns = np.diff(values["angles"]) / (2 * np.pi)  # 每轉 40 個計數
        assert turns[1:] == pytest.approx(direction / 40)
        assert values["speeds"][2:] == pytest.approx(
            [2 * np.pi * direction / 40 / period] * (len(turns) - 1)
        )
    if start:
        assert any(
            abs(b - a) > 60000
            for d in data[2:]
            if "counts" in d
            for a, b in itertools.pairwise(d["counts"])
        )
    assert loop[0].output("DO0") is False and loop[0].output("DO1") is False
    assert "不能當成實機驗證" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["", "off", EOFError(), KeyboardInterrupt()])
def test_r4_drives_nothing_without_consent(r4, tmp_path, loop, answer):
    code, result = turning(r4, tmp_path, answers("", answer))
    assert code == 1 and not result["complete"] and result["problem"]
    assert [check["name"] for check in result["checks"]] == R4_NAMES[:1]
    assert loop[0].output("DO0") is False and loop[0].output("DO1") is False


# 腳位的電位與應該指出的內容；斷線的一端由上拉電阻維持高電位，或短路到 GND。
WIRING = {
    "對調": (lambda a, b: (b, a), ["A、B 對調", "DO0 應接到 CNTA"]),
    "A 斷線": (lambda a, b: (True, b), ["檢查 DO0 經電阻到 CNTA"]),
    "B 斷線": (lambda a, b: (a, True), ["檢查 DO1 經電阻到 CNTB"]),
    "A 接地": (lambda a, b: (False, b), ["檢查 DO0 經電阻到 CNTA"]),
    "B 接地": (lambda a, b: (a, False), ["檢查 DO1 經電阻到 CNTB"]),
    "對調且 B 斷線": (lambda a, b: (True, a), ["檢查 DO1 經電阻到 CNTB"]),
    "都斷線": (lambda a, b: (True, True), ["計數沒有變化", "DO0", "DO1"]),
    "碰在一起": (lambda a, b: (a and b, a and b), ["計數沒有變化", "碰在一起"]),
}


@pytest.mark.parametrize("case", WIRING)
def test_r4_points_out_wrong_wiring(r4, tmp_path, loop, monkeypatch, case):
    levels, words = WIRING[case]
    monkeypatch.setattr(r4.SimulatedLoop, "levels", lambda self, a, b: levels(a, b))
    code, result = turning(r4, tmp_path)
    assert code == 1 and failed(result) == [R4_NAMES[1]]
    assert result["checks"][-1]["name"] == R4_NAMES[1]  # 之後的項目沒有執行
    assert not result["complete"] and not result["passed"]
    assert all(word in result["checks"][-1]["detail"] for word in words)
    assert loop[0].output("DO0") is False and loop[0].output("DO1") is False


def disturbed(r4, monkeypatch, when, extra):
    """第 ``when`` 次寫入時另外多計 ``extra`` 個；負值在正轉時就是遺失。"""
    original, writes = r4.SimulatedLoop._write, itertools.count(1)

    def write(self, values):
        original(self, values)
        if next(writes) == when:
            self.total += extra

    monkeypatch.setattr(r4.SimulatedLoop, "_write", write)


@pytest.mark.parametrize("extra", [-1, 1, 2, 100])
def test_r4_loose_wire(r4, tmp_path, loop, monkeypatch, extra):
    """只有一次不符，不可當成對調或斷線。"""
    disturbed(r4, monkeypatch, 10, extra)
    _, result = turning(r4, tmp_path)
    assert failed(result) == [R4_NAMES[1]]
    assert "20 次中有 1 次不是增加 1" in result["checks"][-1]["detail"]


def test_r4_single_wrong_count(r4, tmp_path, loop, monkeypatch):
    """之後的項目仍繼續，而且只有發生的那一項不通過。"""
    seen = []
    for name in ("check_turning", "check_bursts"):
        original = getattr(r4, name)

        def once(loop, original=original):
            device, change = loop.outputs._device, loop.outputs._device._write
            count = itertools.count(1)

            def write(values):
                change(values)
                device.total += next(count) == 30

            device._write = write
            try:
                return original(loop)
            finally:
                device._write = change

        with monkeypatch.context() as patch:
            patch.setattr(r4, name, once)
            folder = tmp_path / name
            folder.mkdir()
            _, result = turning(r4, folder)
        assert result["complete"] and not result["passed"]
        seen.append((failed(result), [c["detail"] for c in result["checks"] if not c["passed"]]))
    (names, (detail,)), (others, (lost,)) = seen
    assert names == [R4_NAMES[2]] and others == [R4_NAMES[3]]
    assert "340 次中有 1 次不符" in detail and "第 30 次，移動 2，預期 1" in detail
    assert "10 次中有 1 次不符，相差共 1 個計數" in lost


@pytest.mark.parametrize("direction", [1, -1])
def test_r4_wrong_count_in_the_engine(r4, tmp_path, loop, monkeypatch, direction):
    original = r4.check_period

    def wrong(loop, period, way, seconds):
        device = loop.outputs._device
        start = device._clock()
        if way == direction:
            device.set_input("CNT0", lambda _: device.total + (device._clock() > start + 0.15))
        try:
            return original(loop, period, way, seconds)
        finally:
            device.set_input("CNT0", lambda _: device.total)

    monkeypatch.setattr(r4, "check_period", wrong)
    _, result = turning(r4, tmp_path)
    assert failed(result) == [R4_NAMES[4 if direction > 0 else 5]] and result["complete"]


@pytest.mark.parametrize(
    ("change", "wrong"),
    [({"pulses": 11}, "中有 19 次"), ({"span": 2}, "中有 1 次"), ({"zero": 0.1}, "中有 21 次")],
)
def test_r4_wrong_conversion_with_the_right_count(r4, tmp_path, loop, monkeypatch, change, wrong):
    """計數正確，只有角度或角速度不正確；``span`` 只影響開始轉動時的角速度。"""
    original = r4._model

    def changed(*arguments):
        model = original(*arguments)
        (node,) = [node for node in model.nodes if node.name == "換算"]
        model.set_params(node.id, change)
        return model

    def only_periods(loop, confirm, seconds):  # 由計數 0 開始，角度的偏差才能手算
        confirm()
        for period, direction in zip(r4.PERIODS, (1, -1), strict=True):
            r4.check_period(loop, period, direction, 1.0 if direction > 0 else 0.4)

    monkeypatch.setattr(r4, "_model", changed)
    monkeypatch.setattr(r4, "run", only_periods)
    _, result = turning(r4, tmp_path)
    assert failed(result) == R4_NAMES[4:]
    assert wrong in result["checks"][0]["detail"]


def test_r4_count_that_moves_by_itself_stops(r4, tmp_path, loop, monkeypatch):
    """沒有接好又沒有上拉電阻的腳位會受到干擾。"""

    def read(self, channels):
        self.total += 1
        return super(r4.SimulatedLoop, self)._read(channels)

    monkeypatch.setattr(r4.SimulatedLoop, "_read", read)
    _, result = turning(r4, tmp_path, answers(""))  # 不詢問是否啟用
    assert failed(result) == [R4_NAMES[0]] and not result["complete"]


def test_r4_command_accepted_while_disabled_fails(r4, tmp_path, loop, monkeypatch):
    monkeypatch.setattr(r4.SafeOutputs, "write", lambda self, values: values)
    _, result = turning(r4, tmp_path, answers(""))
    assert failed(result) == [R4_NAMES[0]] and "沒有被擋下" in result["checks"][0]["detail"]


@pytest.mark.parametrize("name", ["check_turning", "check_bursts"])
def test_r4_interruption_leaves_the_safe_value(r4, tmp_path, loop, monkeypatch, name):
    def interrupted(running):
        running.move(2)
        assert loop[0].output("DO0") and loop[0].output("DO1")
        raise KeyboardInterrupt

    monkeypatch.setattr(r4, name, interrupted)
    code, result = turning(r4, tmp_path)
    assert code == 1 and result["problem"] == "使用者中斷" and not result["complete"]
    assert loop[0].output("DO0") is False and loop[0].output("DO1") is False


def test_r4_disconnection_is_recorded(r4, tmp_path, loop, monkeypatch):
    def unplugged(running):
        loop[0].unplug()
        running.read()

    monkeypatch.setattr(r4, "check_turning", unplugged)
    code, result = turning(r4, tmp_path)
    assert code == 1 and not result["complete"] and "輸出不明" in result["problem"]


def test_r4_resistors(r4):
    for pair in ((330, 330), (1000, 4700), (5000, 5000)):
        assert r4.resistor_problem(*pair) is None
    for pair in ((329, 1000), (1000, 329), (5001, 1000), (1000, 10000)):
        assert "330 Ω 到 5 kΩ" in r4.resistor_problem(*pair)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--ra", "10k", "--rb", "1k"], "改正 --ra 與 --rb"),
        (["--a", "AO0"], "沒有數位輸出「AO0」"),
        (["--counter", "AI0"], "沒有計數輸入「AI0」"),
        (["--a", "DO1"], "同一支腳位不能重複使用"),
        (["--seconds", "0"], "--seconds 須大於 0"),
    ],
)
def test_r4_unusable_arguments(r4, loop, capsys, arguments, message):
    try:
        code = r4.main(["--simulate", *R4_FAST, *arguments], answers())
    except SystemExit as error:
        code = error.code
    captured = capsys.readouterr()
    assert code == 2 and message in captured.out + captured.err
    assert all(device.output("DO0") is None for device in loop)


def test_r4_port_is_never_chosen_automatically(r4, capsys):
    pytest.importorskip("serial")
    assert r4.main([], answers()) == 2
    assert "--port" in capsys.readouterr().err


def test_r4_old_firmware_is_explained(r4, plugged, capsys):
    """模擬的韌體預設沒有計數通道，和 0.4.0 之前的韌體相同。"""
    assert r4.main(["--port", plugged.port, *R4_FAST], answers()) == 2
    assert "0.4.0 以上" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["Arduino Uno", "ESP32"])
def test_r4_default_channels_exist_on_the_board(r4, libraries, name):  # noqa: F811
    from test_firmware import FakeClock, HostFirmware

    channels = HostFirmware(libraries[name], FakeClock()).channels
    device = r4.SimulatedDevice(channels=channels)
    args = r4._parser().parse_args([])
    pins = [pin for channel in r4._channels(device, args) for pin in channel.pins]
    expected = {"Arduino Uno": [4, 5, 2, 3], "ESP32": [21, 22, 18, 19]}[name]
    assert [int(pin.strip("PD")) for pin in pins] == expected


def jumpers(change=lambda a, b: (a, b)):
    """D4 接到 D2、D5 接到 D3；沒有驅動時由上拉電阻維持高電位。"""
    last = []

    def circuit(uno):  # noqa: F811
        levels = change(*(uno.pin(pin) != 0 for pin in (4, 5)))
        if last != [levels]:
            last[:] = [levels]
            position = [(False, False), (True, False), (True, True), (False, True)].index(levels)
            uno.encoder([0], [position])  # 時刻已經過去，因此立即改變

    return circuit


def uno_turning(r4, uno, circuit):  # noqa: F811
    import test_serial  # noqa: F401  沒有 pyserial 或虛擬序列埠時略過

    board = UnoBoard(uno, circuit)
    try:
        code = r4.main(["--port", board.port, *R4_FAST], answers("simavr", "", "", "ON"))
    finally:
        board.unplug()
    name, result = saved(r4)
    assert name.startswith("R4-Arduino-Uno-") and not result["simulated"]
    assert uno.pin(4) == 0 and uno.pin(5) == 0 and uno.pin(2) is None and uno.pin(3) is None
    return code, result


def test_r4_with_the_uno_firmware(r4, uno):  # noqa: F811
    code, result = uno_turning(r4, uno, jumpers())
    assert failed(result) == [] and code == 0 and result["passed"]
    assert result["wiring"]["counter_pins"] == ["D2", "D3"]
    assert (result["wiring"]["a_pin"], result["wiring"]["b_pin"]) == ("D4", "D5")


@pytest.mark.parametrize("case", ["對調", "A 斷線", "B 斷線", "都斷線"])
def test_r4_wrong_wiring_with_the_uno_firmware(r4, uno, case):  # noqa: F811
    levels, words = WIRING[case]
    code, result = uno_turning(r4, uno, jumpers(levels))
    assert code == 1 and failed(result) == [R4_NAMES[1]]
    names = {"DO0": "D4", "DO1": "D5", "CNTA": "D2", "CNTB": "D3"}
    for word in words:
        for old, new in names.items():
            word = word.replace(old, new)
        assert word in result["checks"][-1]["detail"]


# --- R5 無線中斷 ---

R5_NAMES = [
    "連線後是低電位",
    "高電位的分壓",
    "發現中斷，並回報輸出不明",
    "中斷期間自行回到低電位",
    "恢復後重新連線，控制板沒有重新開機",
    "重新連線後輸出仍是關閉",
    "再次啟用後才輸出",
    "錯誤的金鑰被拒絕，使用中的連線不受影響",
]


@pytest.fixture
def r5(monkeypatch, tmp_path):
    module = loaded("r5_outage", monkeypatch, tmp_path)
    monkeypatch.setattr(module, "CONFIRM", 1.0)
    monkeypatch.setattr(module, "EXTRA", 1.0)
    return module


class WirelessBoard:
    """ESP32 韌體的 C++ 核心在電腦上執行，接好分壓電路；``cut`` 之後不處理網路。"""

    def __init__(self, library):
        from test_wireless_firmware import Served

        self._make = lambda: Served(library)
        self.served = self._make()
        self._wire()

    def _wire(self):
        firmware, serve = self.served.firmware, self.served.firmware.serve
        self.levels = []  # 每次處理網路之前的輸出

        def wired(port):
            level = firmware.outputs.get("DO27")
            self.levels.append(level)
            firmware.inputs["AI34"] = 1.65 if level else 0.0
            return serve(port)

        firmware.serve = wired

    def cut(self):
        self.served.pause.set()

    def consent(self):
        """輸入 ON，並在 0.5 秒後中斷網路。"""
        threading.Timer(0.5, self.cut).start()
        return "ON"

    def restore(self):
        self.served.pause.clear()
        return ""

    def run(self, r5, kind, ask, *arguments):
        place = ["--address", f"127.0.0.1:{self.served.port}", *(["--udp"] * (kind == "udp"))]
        code = r5.main([*place, *RESISTORS, "--patience", "5", *arguments], ask)
        # 等這次的處理完成；否則最後一個命令可能已經生效，但還沒有記下。
        self.levels.append(self.served.outputs.get("DO27"))
        return code, saved(r5)[1]


@pytest.fixture
def wireless(libraries, monkeypatch):  # noqa: F811
    from network_board import TEXT

    for name in ("LABCONTROL_TCP_KEY", "LABCONTROL_UDP_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("getpass.getpass", lambda prompt: TEXT)
    made = []

    def make(library=libraries["ESP32"]):
        made.append(WirelessBoard(library))
        return made[-1]

    yield make
    for board in made:
        board.served.stop()
        assert board.served.firmware.violations == 0


def close_sockets(port):
    """關閉韌體使用這個號碼的 socket，和重新開機相同。"""
    for name in os.listdir("/dev/fd"):
        try:
            with socket.socket(fileno=os.dup(int(name))) as found:
                mine = found.getsockname()[1:2] == (port,)
        except OSError:  # 不是 socket
            continue
        if mine:
            os.close(int(name))


def data_of(result, name):
    (found,) = [check["data"] for check in result["checks"] if check["name"] == name]
    return found


def test_r5_practice_completes(r5, tmp_path, capsys):
    path, ask = tmp_path / "result.json", answers("", "ON", "?", "low", "", "on")
    assert r5.main(["--simulate", "--output", str(path), *RESISTORS], ask) == 0
    result = json.loads(path.read_text(encoding="utf-8"))
    assert [check["name"] for check in result["checks"]] == R5_NAMES and ask.left == []
    assert result["simulated"] and result["passed"] and result["driver"] is None
    shown = capsys.readouterr().out
    assert "不能當成實機驗證" in shown and "「?」不是 LOW 或 HIGH" in shown


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r5_over_the_network(r5, kind, wireless, capsys):
    from network_board import TEXT

    board = wireless()
    ask = answers("測試用", "", "", board.consent, "", board.restore, "ON")
    code, result = board.run(r5, kind, ask)
    assert failed(result) == [] and code == 0 and ask.left == []
    assert [check["name"] for check in result["checks"]] == R5_NAMES
    assert result["test"] == "R5" and result["driver"] == f"labcontrol.{kind}"
    found = data_of(result, R5_NAMES[2])
    assert 1.0 <= found["elapsed"] <= 1.5  # 裝置的逾時是 1 秒
    found = data_of(result, R5_NAMES[3])
    assert found["source"] == "reading" and found["volts"] == [0.0] * 10
    found = data_of(result, R5_NAMES[4])
    assert found["board"] == pytest.approx(found["computer"], abs=0.3)
    assert found["outage"] > 1.5 and found["waited"] < 2
    # 只有兩段高電位：中斷之前，以及再次啟用之後；最後是低電位。
    changes = [bool(level) for level, _ in itertools.groupby(board.levels, key=bool)]
    assert changes == [False, True, False, True, False] and board.levels[-1] is False
    shown = json.dumps(result, ensure_ascii=False) + "".join(capsys.readouterr())
    assert TEXT not in shown and "127.0.0.1" not in json.dumps(result)


@pytest.fixture(scope="module")
def no_watchdog(tmp_path_factory):
    """看門狗沒有作用的韌體。"""
    import shutil

    from test_firmware import CORE, ESP32, SKETCH, build, prepare

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None or sys.platform == "win32":
        pytest.skip("沒有 C++ 編譯器")
    folder = tmp_path_factory.mktemp("no_watchdog")
    text = (SKETCH / "firmware.cpp").read_text(encoding="utf-8")
    condition = "if (unsafe && board_.microseconds() - written_ >= watchdog_) {"
    assert text.count(condition) == 1
    broken = folder / "firmware.cpp"
    broken.write_text(text.replace(condition, "if (unsafe && false) {"), encoding="utf-8")
    sources = [broken if each.name == "firmware.cpp" else each for each in CORE]
    sources.append(SKETCH / "no_controller.cpp")
    options = [compiler, "-std=c++11", "-O1", ESP32, f"-I{SKETCH}"]
    return prepare(build(folder / "host.so", *options, *map(str, sources)))


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r5_finds_a_board_that_stays_high(r5, kind, wireless, no_watchdog, capsys):
    """重新連線與停用時送出的安全值，都不可掩蓋沒有作用的看門狗。"""
    board = wireless(no_watchdog)
    ask = answers("", "", "", board.consent, "", board.restore)
    code, result = board.run(r5, kind, ask)
    assert code == 1 and failed(result) == [R5_NAMES[3]] and len(result["checks"]) == 4
    assert data_of(result, R5_NAMES[3])["volts"] == pytest.approx([1.65] * 10)
    assert "立即切斷控制板的電源" in capsys.readouterr().out
    assert not result["complete"] and board.levels[-1] is False  # 發現之後送出安全值


def test_r5_operator_sees_a_high_level(r5, wireless):
    """操作者已看到高電位時立即結束，不等待網路恢復。"""
    board = wireless()
    code, result = board.run(r5, "udp", answers("", "", "", board.consent, "HIGH"))
    assert code == 1 and failed(result) == [R5_NAMES[3]]
    assert "輸出不明" in result["problem"]


def broken_line(r5, monkeypatch):
    """中斷前的連線不能再使用，例如作業系統已經放棄。"""

    def fail(self, channel):
        raise ConnectionResetError

    monkeypatch.setattr(r5.Cut, "read_again", fail)


@pytest.mark.parametrize("replies", [("LOW", ""), ("", "LOW")])
def test_r5_operator_confirms_when_the_old_connection_is_dead(r5, wireless, monkeypatch, replies):
    broken_line(r5, monkeypatch)
    board = wireless()
    first, second = replies
    ask = answers("", "", "", board.consent, first, board.restore, second, "ON")
    code, result = board.run(r5, "tcp", ask)
    assert code == 0 and ask.left == []
    found = data_of(result, R5_NAMES[3])
    assert found["source"] == "operator" and found["operator"] == list(replies)


@pytest.mark.parametrize("replies", [("", ""), ("LOW", "HIGH")])
def test_r5_does_not_pass_without_evidence(r5, wireless, monkeypatch, replies):
    broken_line(r5, monkeypatch)
    board = wireless()
    first, second = replies
    ask = answers("", "", "", board.consent, first, board.restore, second)
    code, result = board.run(r5, "tcp", ask)
    assert code == 1 and not result["passed"] and not result["complete"]
    if second:
        assert failed(result) == [R5_NAMES[3]]
    else:
        assert "沒有讀值，也沒有人確認" in result["problem"]


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r5_restart_is_not_the_watchdog(r5, kind, wireless, libraries):  # noqa: F811
    """重新開機也會回到低電位，即使操作者確認也不通過。"""
    from network_board import TEXT
    from test_wireless_firmware import HostFirmware

    board = wireless()

    def restart():
        served = board.served
        with served._lock:
            old = served.firmware
            port, served.port = served.port, 0
            fresh = HostFirmware(libraries["ESP32"], time.monotonic, salt=99)
            assert fresh.secure(TEXT)
            close_sockets(port)
            old._library.lc_delete(old._self)
            served.firmware, served.port = fresh, port
            board._wire()
        return board.restore()

    ask = answers("", "", "", board.consent, "LOW", restart, "LOW")
    code, result = board.run(r5, kind, ask)
    assert code == 1 and failed(result) == [R5_NAMES[4]] and ask.left == []
    assert "重新開機過" in result["checks"][-1]["detail"]


def test_r5_must_not_claim_the_safe_value(r5, wireless, monkeypatch):
    """中斷時送不出安全值，軟體不可顯示已經回到安全值。"""

    class Confident(r5.SafeOutputs):
        uncertain = False

    monkeypatch.setattr(r5, "SafeOutputs", Confident)
    board = wireless()
    ask = answers("", "", "", board.consent, "", board.restore, "ON")
    code, result = board.run(r5, "udp", ask)
    assert code == 1 and result["complete"] and failed(result) == [R5_NAMES[2]]


def test_r5_output_disabled_before_the_outage(r5, wireless, monkeypatch):
    """還沒有中斷就停用輸出時，之後的低電位不能證明看門狗有作用。"""
    board = wireless()
    original = r5.Outage.hold

    def hold(self, patience):
        self.loop.outputs.disable("測試用的停用")
        return original(self, patience)

    monkeypatch.setattr(r5.Outage, "hold", hold)
    code, result = board.run(r5, "udp", answers("", "", "", "ON"), "--patience", "2")
    assert code == 1 and "測試用的停用" in result["problem"]


@pytest.mark.parametrize("place", ["10.1.2.3:5000", "board.example", "COM3"])
def test_places_are_removed_from_results(r5, place):
    import hw_common

    class Board:
        name = f"ESP32（{place}）"

        class welcome:
            board = "ESP32"

    host = place.split(":")[0]
    found = {"problem": f"裝置「ESP32（{place}）」中斷", "checks": [{"n": 1.5, "t": (host, None)}]}
    assert hw_common.without_place(found, Board()) == {
        "problem": "裝置「ESP32（…）」中斷",
        "checks": [{"n": 1.5, "t": ["…", None]}],
    }


def test_r5_reconnecting_must_not_enable(r5, wireless, monkeypatch):
    class Eager(r5.SafeOutputs):
        connections = 0

        def connect(self, *inputs):
            super().connect(*inputs)
            Eager.connections += 1
            if Eager.connections == 2:
                self.enable()

    monkeypatch.setattr(r5, "SafeOutputs", Eager)
    board = wireless()
    code, result = board.run(r5, "udp", answers("", "", "", board.consent, "", board.restore))
    assert code == 1 and failed(result) == [R5_NAMES[5]] and not result["complete"]


def test_r5_short_loss_is_not_an_outage(r5, wireless):
    board = wireless()

    def consent():
        threading.Timer(0.5, board.cut).start()
        threading.Timer(1.9, board.restore).start()
        return "ON"

    code, result = board.run(r5, "udp", answers("", "", "", consent))
    assert code == 1 and "不是網路已關閉" in result["problem"]
    assert board.levels[-1] is False


def test_r5_network_that_never_stops_or_returns(r5, wireless):
    board = wireless()
    code, result = board.run(r5, "udp", answers("", "", "", "ON"), "--patience", "1")
    assert code == 1 and "1 秒內沒有發現網路中斷" in result["problem"]
    assert board.levels[-1] is False
    saved_path = next(r5.RESULTS.iterdir())
    saved_path.unlink()
    ask = answers("", "", "", board.consent, "LOW", "")
    code, result = board.run(r5, "udp", ask, "--patience", "1")
    assert code == 1 and "1 秒內無法重新連線" in result["problem"]
    assert "輸出不明" in result["problem"] and "127.0.0.1" not in json.dumps(result)


@pytest.mark.parametrize("stop", [1, 2])
def test_r5_needs_consent_each_time(r5, wireless, stop):
    board = wireless()
    replies = ["", "", "", board.consent, "", board.restore, "no"]
    code, result = board.run(r5, "udp", answers(*(replies if stop == 2 else ["", "", "", "no"])))
    assert code == 1 and "沒有啟用輸出" in result["problem"]
    assert sum(1 for level, _ in itertools.groupby(board.levels, key=bool) if level) == stop - 1
    assert board.levels[-1] is False


def test_r5_interrupted_during_the_outage(r5, wireless):
    board = wireless()
    ask = answers("", "", "", board.consent, KeyboardInterrupt())
    code, result = board.run(r5, "udp", ask)
    assert code == 1 and "使用者中斷" in result["problem"] and "輸出不明" in result["problem"]
    assert len(result["checks"]) == 3


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r5_computer_leaves_the_network(r5, kind, wireless, monkeypatch):
    """電腦的網路介面關閉時是連線中斷，不是逾時；恢復後仍由中斷前的連線讀取。"""
    from labcontrol.io import network

    board = wireless()
    transport = {"tcp": network.TcpTransport, "udp": network.UdpTransport}[kind]
    original = transport.send

    def send(self, data):
        if board.served.pause.is_set():
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        original(self, data)

    monkeypatch.setattr(transport, "send", send)
    ask = answers("", "", "", board.consent, "", board.restore, "ON")
    code, result = board.run(r5, kind, ask)
    assert failed(result) == [] and code == 0
    assert "連線中斷" in data_of(result, R5_NAMES[2])["reason"]
    assert data_of(result, R5_NAMES[3])["source"] == "reading"


@pytest.mark.parametrize(
    "problem, message",
    [
        ("accepted", "錯誤的金鑰被接受"),
        ("silent", "沒有得到拒絕的回應"),
        ("disturbed", "已拒絕；使用中的連線受到影響"),
    ],
)
def test_r5_wrong_key_must_be_refused(r5, wireless, monkeypatch, problem, message):
    from network_board import TEXT

    from labcontrol.io.client import IdentityError
    from labcontrol.io.device import DeviceTimeoutError

    board = wireless()
    common = sys.modules["hw_common"]
    original = common.NetworkBoard.identify

    def identify(*args, **options):
        if problem == "silent":
            raise DeviceTimeoutError("沒有回應", fix="再試一次")
        board.cut()
        time.sleep(0.2)
        raise IdentityError("拒絕", fix="改正金鑰")

    def only_the_wrong_key(self, **secrets):
        return identify() if secrets else original(self)

    if problem == "accepted":  # 相同的金鑰會被接受，並取代使用中的連線
        monkeypatch.setattr(r5, "new_key", lambda: TEXT)
    else:
        monkeypatch.setattr(common.NetworkBoard, "identify", only_the_wrong_key)
    ask = answers("", "", "", board.consent, "", board.restore, "ON")
    code, result = board.run(r5, "udp", ask)
    assert code == 1 and failed(result) == [R5_NAMES[7]]
    assert message in result["checks"][-1]["detail"]


@pytest.mark.parametrize(
    "arguments, message",
    [
        ([], "--address"),
        (["--simulate", "--udp"], "--udp 須和 --address 一起使用"),
        (["--simulate", "--mqtt", "a"], "--mqtt 須和 --address 一起使用"),
        (["--address", "a", "--mqtt", "a", "--udp"], "--mqtt 與 --udp 只能選擇一個"),
        (["--address", "a", "--user", "a"], "--user 須和 --mqtt 一起使用"),
        (["--address", "a", "--stop-broker"], "--stop-broker 須和 --mqtt 一起使用"),
        (["--simulate", "--patience", "nan"], "--patience 須在 1 到 3600 之間"),
        (["--simulate", "--patience", "0"], "--patience 須在 1 到 3600 之間"),
    ],
)
def test_r5_unusable_arguments(r5, capsys, arguments, message):
    with pytest.raises(SystemExit):
        r5.main(arguments, answers())
    assert message in capsys.readouterr().err
