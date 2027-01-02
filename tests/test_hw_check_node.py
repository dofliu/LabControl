"""實機測試程式 R6：經由遠端節點執行 R1 與 R5，再強制結束節點。

電腦 → 節點（另一個程序）→ 虛擬序列埠 → 模擬的韌體。沒有經過實際的網路，也沒有使用任何硬體。
"""

import itertools
import json
import os
import select
import signal
import socket
import sys
import threading

import pytest
from test_firmware import uno, uno_library  # noqa: F401
from test_hw_check import (
    FAST,
    NAMES,
    R5_NAMES,
    RESISTORS,
    UnoBoard,
    answers,
    data_of,
    failed,
    loaded,
    r1,  # noqa: F401
    r5,  # noqa: F401
    saved,
)
from test_node import TEXT, Cable, Process, config  # noqa: F401

R6_NAMES = [
    "連線後是低電位",
    "高電位的分壓",
    "指示燈亮起",
    "發現中斷，並回報輸出不明",
    "節點結束後，輸出自行關閉",
    "重新連線後輸出仍是關閉",
    "再次啟用後才輸出",
]
OUTPUTS = ("--output", "DO0", "--output", "DO1")


@pytest.fixture
def r6(monkeypatch, tmp_path):
    """控制板的看門狗是 1 秒；縮短確認節點已經結束的時間。"""
    module = loaded("r6_node", monkeypatch, tmp_path)
    monkeypatch.setattr(sys.modules["r5_outage"], "CONFIRM", 1.5)
    return module


class DatagramCable:
    """``Cable`` 的 UDP 版本；中斷期間的資料包直接遺失。"""

    def __init__(self, address):
        host, port = address.split(":")
        self._near = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._near.bind(("127.0.0.1", 0))
        self.address = f"127.0.0.1:{self._near.getsockname()[1]}"
        self._target, self._far, self.cut = (host, int(port)), {}, False
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def _run(self):
        while not self._done.is_set():
            for ready in select.select([self._near, *self._far.values()], [], [], 0.005)[0]:
                data, source = ready.recvfrom(65535)
                if self.cut:
                    continue
                if ready is not self._near:
                    (user,) = [user for user, far in self._far.items() if far is ready]
                    self._near.sendto(data, user)
                    continue
                if source not in self._far:
                    self._far[source] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._far[source].sendto(data, self._target)

    def close(self):
        self._done.set()
        self._thread.join()
        for each in (self._near, *self._far.values()):
            each.close()


class Bench:
    """接好分壓電路與指示燈的控制板，以及使用它的節點。"""

    def __init__(self, kind, outputs=OUTPUTS):
        from test_serial import Board  # 沒有 pyserial 或虛擬序列埠時略過

        self.kind, self.board = kind, Board()
        self.firmware = self.board.firmware
        self.levels, self.sessions = [], set()
        self.firmware.inputs["AI0"] = lambda _: 2.5 if self.firmware.outputs.get("DO0") else 0.0
        receive = self.firmware.receive

        def watched(data):
            reply = receive(data)
            self.levels.append(bool(self.firmware.outputs.get("DO0")))
            self.sessions.add(self.firmware._session)
            return reply

        self.firmware.receive = watched
        self._outputs, self.cable, self.node = outputs, None, None
        self.start()
        self.port = int(self.node.address.rsplit(":", 1)[1])

    def start(self, port=0):
        udp = ["--udp"] * (self.kind == "udp")
        self.node = Process(self.board.port, *self._outputs, *udp, port=port)
        return ""

    def restart(self):
        return self.start(self.port)

    def lit(self, yes, no):
        return lambda: yes if self.firmware.outputs.get("DO1") else no

    def after(self, answer, action):
        """回答，並在 0.5 秒後執行。"""

        def reply():
            threading.Timer(0.5, action).start()
            return answer() if callable(answer) else answer

        return reply

    def killing(self, *rest):
        """啟用輸出，並在確認指示燈亮起之後強制結束節點。"""
        lit = self.after(self.lit("y", "n"), lambda: self.node.process.kill())
        return answers("測試用", "", "", "ON", lit, *rest)

    def connect_cable(self):
        self.cable = {"tcp": Cable, "udp": DatagramCable}[self.kind](self.node.address)

    def switch(self, cut):
        self.cable.cut = cut
        return ""

    def run(self, program, ask, *arguments):
        address = self.cable.address if self.cable else self.node.address
        place = ["--address", address, *(["--udp"] * (self.kind == "udp"))]
        code = program.main([*place, *arguments], ask)
        return code, *saved(program)

    def close(self):
        if self.cable is not None:
            self.cable.close()
        if self.node is not None:
            self.node.process.kill()
            self.node.process.wait()
        self.board.unplug()


@pytest.fixture
def bench(monkeypatch):
    pytest.importorskip("serial")
    if not hasattr(os, "openpty"):
        pytest.skip("這個作業系統沒有虛擬序列埠")
    for name in ("LABCONTROL_TCP_KEY", "LABCONTROL_UDP_KEY"):
        monkeypatch.setenv(name, TEXT)
    made = []

    def make(*args, **options):
        made.append(Bench(*args, **options))
        return made[-1]

    yield make
    for each in made:
        each.close()


def assert_private(bench, name, result):
    """結果檔與檔名會公開，不含金鑰、網路位址與節點後方的連接埠。"""
    shown = json.dumps(result, ensure_ascii=False) + name
    for secret in (TEXT, "127.0.0.1", bench.board.port, "/dev", "-pts-"):
        assert secret not in shown


# --- R1 與 R5 經由節點 ---


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r1_through_the_node(r1, kind, bench):  # noqa: F811
    bench = bench(kind)
    code, name, result = bench.run(r1, answers("測試用", "", "", "ON"), *FAST)
    assert failed(result) == [] and code == 0
    # 由節點的看門狗動作，不可當成控制板的結果。
    assert [c["name"] for c in result["checks"]] == [
        n.replace("控制板的看門狗", "遠端節點的看門狗") for n in NAMES
    ]
    assert not bench.firmware.tripped and bench.firmware.outputs["DO0"] is False
    assert result["driver"] == f"labcontrol.{kind}"
    assert result["board"].startswith("遠端節點：模擬控制板（…），版本 node ")
    assert name.startswith("R1-node-board-")
    assert_private(bench, name, result)


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r5_through_the_node(r5, kind, bench, capsys):  # noqa: F811
    bench = bench(kind)
    bench.connect_cable()
    cut = bench.after("ON", lambda: bench.switch(True))
    ask = answers("測試用", "", "", cut, "", lambda: bench.switch(False), "ON")
    code, name, result = bench.run(r5, ask, *RESISTORS, "--patience", "5")
    assert failed(result) == [] and code == 0 and ask.left == []
    assert [c["name"] for c in result["checks"]] == R5_NAMES
    assert data_of(result, R5_NAMES[3])["source"] == "reading"
    # 由節點送出安全值，控制板的看門狗沒有動作；中斷的期間沒有重新開啟控制板。
    assert not bench.firmware.tripped and "輸出啟用" in bench.node.text
    assert len(bench.sessions - {0}) == 2  # 讀取通道，以及第一次設定
    changes = [level for level, _ in itertools.groupby(bench.levels)]
    assert changes == [False, True, False, True, False]
    shown = capsys.readouterr().out
    assert "不可結束節點" in shown and "行動熱點" not in shown
    assert name.startswith("R5-node-board-")
    assert_private(bench, name, result)


# --- R6 ---


def names(result):
    return [check["name"] for check in result["checks"]]


QUICK = (*RESISTORS, "--patience", "5")


def test_r6_practice_completes(r6, tmp_path, capsys):
    path, ask = tmp_path / "result.json", answers("", "ON", "?", "y", "n", "off", "", "on")
    assert r6.main(["--simulate", "--output", str(path), *RESISTORS], ask) == 0
    result = json.loads(path.read_text(encoding="utf-8"))
    assert names(result) == R6_NAMES and ask.left == []
    assert result["simulated"] and result["passed"] and result["driver"] is None
    assert "不能當成實機驗證" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r6_kills_the_node(r6, kind, bench):
    bench = bench(kind)
    off = bench.lit("on", "off")
    ask = bench.killing("n", off, bench.restart, "ON")
    code, name, result = bench.run(r6, ask, *QUICK)
    assert failed(result) == [] and code == 0 and ask.left == []
    assert names(result) == R6_NAMES and result["test"] == "R6"
    assert result["wiring"]["led"] == "DO1"
    assert bench.firmware.outputs == {"DO0": False, "DO1": False}
    assert name.startswith("R6-node-board-")
    assert_private(bench, name, result)


@pytest.mark.parametrize("name", ["tcp", "udp"])
def test_r6_with_the_uno_firmware(r6, name, uno, monkeypatch):  # noqa: F811
    """說明文件中 Uno 的通道與命令；由 Uno 的執行檔的看門狗熄滅指示燈。"""
    import test_serial  # noqa: F401  沒有 pyserial 或虛擬序列埠時略過

    monkeypatch.setenv(f"LABCONTROL_{name.upper()}_KEY", TEXT)
    board, nodes = UnoBoard(uno), []
    udp = ["--udp"] * (name == "udp")

    def start(port=0):
        nodes.append(Process(board.port, "--output", "DO8", "--output", "DO13", *udp, port=port))
        return ""

    def lit():
        threading.Timer(0.5, nodes[0].process.kill).start()
        return "y" if uno.pin(13) else "n"

    try:
        start()
        address = nodes[0].address
        again = lambda: start(int(address.rsplit(":", 1)[1]))  # noqa: E731
        ask = answers(
            "", "", "", "ON", lit, "n", lambda: "on" if uno.pin(13) else "off", again, "ON"
        )
        code = r6.main(["--address", address, *udp, *QUICK], ask)
    finally:
        for node in nodes:
            node.process.kill()
            node.process.wait()
        board.unplug()
    path, result = saved(r6)
    assert failed(result) == [] and code == 0
    assert path.startswith("R6-node-Arduino-Uno-2") and result["wiring"]["led_pin"] == "D13"


def test_r6_waits_longer_than_the_watchdog_of_the_board(r6, bench):
    """詢問指示燈時，控制板的看門狗必須已經有時間動作。"""
    import r5_outage
    from hw_common import COMMAND_TIMEOUT, WATCHDOG

    from labcontrol.io.board import WATCHDOG_MARGIN

    assert r5_outage.CONFIRM > WATCHDOG + WATCHDOG_MARGIN > COMMAND_TIMEOUT
    bench = bench("tcp")
    tripped = []

    def look():
        tripped.append(bench.firmware.tripped)
        return "n"

    bench.run(r6, bench.killing(look, "off", KeyboardInterrupt()), *QUICK)
    assert tripped == [True]


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r6_finds_a_board_that_stays_high(r6, kind, bench, capsys):
    """節點結束後控制板的看門狗沒有作用；不可在重新執行節點之後才判斷。"""
    bench = bench(kind)
    bench.firmware.poll = lambda: None
    ask = bench.killing("n", bench.lit("on", "off"))
    code, _, result = bench.run(r6, ask, *QUICK)
    assert code == 1 and failed(result) == [R6_NAMES[4]] and names(result) == R6_NAMES[:5]
    assert not result["complete"] and "輸出不明" in result["problem"]
    assert bench.firmware.outputs["DO0"] is True
    assert "立即切斷控制板的電源" in capsys.readouterr().out


def test_r6_ending_normally_is_not_evidence(r6, bench):
    """以 Ctrl+C 結束時由節點送出安全值，看門狗沒有動作。"""
    bench = bench("tcp")
    bench.firmware.poll = lambda: None
    stop = bench.after(bench.lit("y", "n"), lambda: bench.node.process.send_signal(signal.SIGINT))

    def said():
        assert "已結束" in bench.node.text  # 程式的提問和節點實際顯示的文字相同
        return "y"

    code, _, result = bench.run(r6, answers("", "", "", "ON", stop, said), *QUICK)
    assert code == 1 and names(result) == R6_NAMES[:4]
    assert "節點是正常結束" in result["problem"] and not result["complete"]


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_r6_network_outage_is_not_the_end_of_the_node(r6, kind, bench, monkeypatch):
    """網路中斷時由節點送出安全值，也會使指示燈熄滅。"""
    monkeypatch.setattr(r6, "REFUSAL", 0.3)
    bench = bench(kind)
    bench.connect_cable()
    cut = bench.after(bench.lit("y", "n"), lambda: bench.switch(True))
    code, _, result = bench.run(r6, answers("", "", "", "ON", cut), *QUICK)
    assert code == 1 and names(result) == R6_NAMES[:4]
    assert "沒有拒絕連線" in result["problem"]


def test_r6_dark_lamp_stops_the_test(r6, bench):
    """一開始就沒有亮的指示燈，熄滅不能證明任何事。"""
    bench = bench("tcp")
    code, _, result = bench.run(r6, answers("", "", "", "ON", "n"), *QUICK)
    assert code == 1 and failed(result) == [R6_NAMES[2]] and not result["complete"]
    assert bench.firmware.outputs == {"DO0": False, "DO1": False}


def test_r6_output_is_held_while_waiting_for_an_answer(r6, bench):
    """回答超過命令的時限時，輸出仍須保持。"""
    bench = bench("tcp")
    seen = []

    def slowly():
        for _ in range(12):
            threading.Event().wait(0.1)
            seen.append(bench.firmware.outputs["DO1"])
        return "n"

    bench.run(r6, answers("", "", "", "ON", slowly), *QUICK)
    assert seen == [True] * 12


def test_r6_node_that_ends_during_the_question(r6, bench):
    bench = bench("tcp")

    def early():
        bench.node.process.kill()
        bench.node.process.wait()
        threading.Event().wait(0.5)
        return "y"

    code, _, result = bench.run(r6, answers("", "", "", "ON", early), *QUICK)
    assert code == 1 and "回答之前就已經沒有回應" in result["problem"]
    assert names(result) == R6_NAMES[:2]


def test_r6_node_that_never_returns(r6, bench):
    bench = bench("tcp")
    code, _, result = bench.run(r6, bench.killing("n", "off", ""), *RESISTORS, "--patience", "1")
    assert code == 1 and "無法重新連線；節點的通道與號碼須和先前相同" in result["problem"]


def test_r6_reconnecting_must_not_enable(r6, bench, monkeypatch):
    class Eager(r6.SafeOutputs):
        connections = 0

        def connect(self, *inputs):
            super().connect(*inputs)
            Eager.connections += 1
            if Eager.connections == 2:
                self.enable()

    monkeypatch.setattr(r6, "SafeOutputs", Eager)
    bench = bench("tcp")
    code, _, result = bench.run(r6, bench.killing("n", "off", bench.restart), *QUICK)
    assert code == 1 and failed(result) == [R6_NAMES[5]] and not result["complete"]


@pytest.mark.parametrize("stop", [1, 2])
def test_r6_needs_consent_each_time(r6, bench, stop):
    bench = bench("tcp")
    if stop == 1:
        ask = answers("", "", "", "no")
    else:
        ask = bench.killing("n", "off", bench.restart, "no")
    code, _, result = bench.run(r6, ask, *QUICK)
    assert code == 1 and "沒有啟用輸出" in result["problem"]
    assert sum(1 for level, _ in itertools.groupby(bench.levels) if level) == stop - 1


# --- 連線之前的檢查 ---


@pytest.mark.parametrize("program", ["r1_loopback", "r5_outage", "r6_node"])
def test_simulated_device_behind_the_node_is_refused(
    program,
    monkeypatch,
    tmp_path,
    config,  # noqa: F811
    capsys,
):
    """由另一台電腦看來不是模擬裝置，因此結果檔會被誤認為實機的結果。"""
    monkeypatch.setenv("LABCONTROL_TCP_KEY", TEXT)
    module = loaded(program, monkeypatch, tmp_path)
    node = Process(config)
    try:
        assert module.main(["--address", node.address, *RESISTORS], answers()) == 2
    finally:
        node.process.kill()
    assert "節點使用的是模擬裝置" in capsys.readouterr().err
    assert not module.RESULTS.exists()


@pytest.mark.parametrize(
    "outputs, arguments, message",
    [
        ((), (), "結束節點後加上 --output DO8"),
        (("--output", "DO0"), (), "結束節點後加上 --output DO1 再執行"),
        (OUTPUTS, ("--led", "DO0"), "不可是同一個通道"),
        (OUTPUTS, ("--out", "DO1"), "以 --led 指定"),
    ],
)
def test_r6_missing_channels_are_explained(r6, bench, capsys, outputs, arguments, message):
    bench = bench("tcp", outputs=outputs)
    assert r6.main(["--address", bench.node.address, *RESISTORS, *arguments], answers()) == 2
    assert message in capsys.readouterr().err


def test_r6_needs_a_node(r6, monkeypatch, capsys):
    from network_board import NetworkBoard

    monkeypatch.setenv("LABCONTROL_TCP_KEY", TEXT)
    board = NetworkBoard("tcp")
    try:
        assert r6.main(["--address", board.address, *RESISTORS], answers()) == 2
    finally:
        board.unplug()
    assert "不是遠端節點" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text, expected",
    [
        ("裝置「Uno（/dev/serial/by-id/usb-Arduino_5573", "裝置「Uno（…"),  # 名稱太長而截短
        ("連接埠「/dev/ttyUSB0」中斷", "連接埠「…」中斷"),
        ("連接埠COM12、COM3", "連接埠…、…"),
        ("TELECOM5 與 COMMAND", "TELECOM5 與 COMMAND"),
    ],
)
def test_ports_behind_the_node_are_removed(r6, text, expected):
    import hw_common

    class Board:
        name = "遠端節點：Uno（10.1.2.3）"

        class welcome:
            board = "遠端節點：Uno"

    assert hw_common.without_place(text, Board()) == expected


@pytest.mark.parametrize(
    "arguments, message",
    [
        ([], "--address"),
        (["--simulate", "--udp"], "--udp 須和 --address 一起使用"),
        (["--simulate", "--patience", "nan"], "--patience 須在 1 到 3600 之間"),
    ],
)
def test_r6_unusable_arguments(r6, capsys, arguments, message):
    with pytest.raises(SystemExit):
        r6.main(arguments, answers())
    assert message in capsys.readouterr().err
