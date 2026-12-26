"""實機測試程式：以模擬裝置、虛擬序列埠和 simavr 中的 Uno 韌體走完。沒有使用任何實際的控制板。"""

import importlib.util
import json
import os
import select
import sys
import threading
import time
from pathlib import Path

import pytest
from test_firmware import uno, uno_library  # noqa: F401

from labcontrol.io.simulated import FaultKind, Operation

ROOT = Path(__file__).parents[1]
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


@pytest.fixture
def r1(monkeypatch, tmp_path):
    path = ROOT / "tools" / "hw_check" / "r1_loopback.py"
    spec = importlib.util.spec_from_file_location("r1_loopback", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclass 需要
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    return module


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
    r1._save(path, {"a": 1})
    with pytest.raises(FileExistsError):
        r1._save(path, {"a": 2})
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


class UnoBoard:
    """在 simavr 中依實際時間執行的 Uno，D8 經兩個相同的電阻接到 A0，由虛擬序列埠連線。"""

    def __init__(self, uno):  # noqa: F811
        self.uno = uno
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
            self.uno.analog(0, 2.5 if self.uno.pin(8) else 0.0)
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
