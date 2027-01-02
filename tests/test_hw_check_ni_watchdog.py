"""NI 看門狗的測試程式：以真正的另一個程序輸出、停住與強制結束，原廠驅動是替身。沒有使用硬體。"""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("nidaqmx")

from ni_runtime import install
from ni_shared import Shared, machine
from test_hw_check import failed, loaded, saved

NAMES = [
    "接線與兩種電位",
    "正常結束後回到安全值",
    "停住後回到安全值",
    "強制結束後回到安全值（安全值是低）",
    "強制結束後回到安全值（安全值是高）",
]
ARGUMENTS = ["--device", "Dev1", "--out", "DO0_0", "--in", "AI0"]


@pytest.fixture
def shared(tmp_path):
    found = Shared(tmp_path / "state.json")
    found.save()
    return found


@pytest.fixture
def check(monkeypatch, tmp_path, shared):
    module = loaded("ni_watchdog", monkeypatch, tmp_path)
    worker = [sys.executable, str(Path(__file__).with_name("ni_shared.py")), str(shared.path)]
    monkeypatch.setattr(module, "WORKER", [*worker, "--worker"])
    monkeypatch.setattr(module, "COMMAND_TIMEOUT", 0.6)
    monkeypatch.setattr(module, "HOLD", 0.3)
    monkeypatch.setattr(module, "GAP", 1.0)  # 平行執行測試時可能停頓
    return module


@pytest.fixture
def ni(monkeypatch, shared):
    return install(monkeypatch, machine(shared.path))


@pytest.fixture
def operator(shared):
    """依提示操作的人；``asked`` 記下每個問題，``answers`` 可以改變其中的回答。"""

    def ask(prompt):
        ask.asked.append(prompt)
        for part, answer in ask.answers.items():
            if part in prompt:
                return answer()
        if "Reset Device" in prompt:
            shared.save(expired=False, begin=None, levels={})
        return "ON" if "ON" in prompt else "PCIe-6321" if "型號" in prompt else ""

    ask.asked, ask.answers = [], {}
    return ask


def checks(result):
    return {c["name"]: c for c in result["checks"]}


@pytest.mark.parametrize(
    "arguments",
    [
        ARGUMENTS,
        ["--device", "Dev1", "--out", "AO0", "--in", "AI1", "--input-device", "Dev2"],
        ["--device", "Dev1", "--out", "DO0_0", "--in", "P1_0"],
    ],
    ids=["數位接到類比", "類比與另一個裝置", "數位接到另一個埠"],
)
def test_watchdog_that_survives(check, ni, operator, capsys, arguments):
    assert check.main(arguments, operator) == 0, capsys.readouterr().out
    name, result = saved(check)
    assert name.startswith("NI-watchdog-PCIe-6321-") and not result["simulated"]
    assert list(checks(result)) == NAMES and result["passed"]
    assert result["wiring"]["same_device"] == ("Dev2" not in arguments)
    assert "Dev1" not in json.dumps(result)
    settled = [checks(result)[n]["data"]["settled"] for n in NAMES[1:]]
    assert settled[0] < 0.65 and all(0.65 <= s <= 1.2 for s in settled[1:])
    assert sum("Reset Device" in text for text in operator.asked) == 2
    assert not ni.tasks


def run(check, operator):
    assert check.main(ARGUMENTS, operator) == 1
    return saved(check)[1]


def test_watchdog_cleared_with_the_program(check, ni, shared, operator, capsys):
    """最重要的情形：程式被強制結束時看門狗也被清除，輸出停在最後的命令。"""
    shared.save(after="clear")
    result = run(check, operator)
    assert failed(result) == NAMES[3:] and result["complete"] and not result["passed"]
    assert checks(result)[NAMES[3]]["data"]["settled"] is None
    assert "不可用這個裝置的輸出控制會動作的設備" in capsys.readouterr().out


def test_pins_reset_with_the_program(check, ni, shared, operator):
    """腳位重設後剛好和低的安全值相同，由高的安全值才能發現。"""
    shared.save(after="low")
    assert failed(run(check, operator)) == [NAMES[4]]


def test_runtime_sends_the_safe_values(check, ni, shared, operator, capsys):
    shared.save(after="safe")
    assert check.main(ARGUMENTS, operator) == 0
    assert capsys.readouterr().out.count("可能是原廠驅動在程式結束時處理") == 2


def test_watchdog_without_effect(check, ni, shared, operator):
    shared.save(broken=True)
    result = run(check, operator)
    assert list(checks(result)) == NAMES[:3] and failed(result) == [NAMES[2]]


def test_late_watchdog(check, ni, shared, operator):
    shared.save(late=0.45)
    result = run(check, operator)
    assert failed(result) == [NAMES[2]]
    assert "才回到安全值" in checks(result)[NAMES[2]]["detail"]


def test_freezing_that_ends_by_itself(check, ni, shared, operator, monkeypatch):
    """停住的程序不是由看門狗保護時，不能算通過。"""
    usual = check.Worker.send
    monkeypatch.setattr(
        check.Worker, "send", lambda self, c: usual(self, "end" if c == "freeze" else c)
    )
    result = run(check, operator)
    assert not result["complete"] and "提早結束" in result["problem"]


def test_wrong_wiring(check, ni, shared, operator):
    ni.devices["Dev1"].signals["ai0"] = lambda t: 0.0
    result = run(check, operator)
    assert not result["checks"] and "應該是高電位" in result["problem"]
    assert shared.now()["levels"] == {"port0/line0": False}  # 仍以安全值結束


@pytest.mark.parametrize("answer", ["", "y"])
def test_nothing_is_sent_without_consent(check, ni, shared, operator, answer):
    operator.answers["ON"] = lambda: answer
    assert "沒有同意" in run(check, operator)["problem"]
    assert shared.load()["pid"] == 0  # 沒有連線


def test_forgotten_reset_is_explained(check, ni, shared, operator, capsys):
    """忘記重設時說明原因，重設之後可以繼續。"""
    left = [1]

    def reset():
        if left:
            left.pop()  # 第一次忘記
        else:
            shared.save(expired=False, begin=None, levels={})
        return ""

    operator.answers = {"Reset Device": reset, "再試一次": lambda: reset()}
    assert check.main(ARGUMENTS, operator) == 0
    assert "看門狗已經動作" in capsys.readouterr().out


def test_interrupted_while_sending(check, ni, shared, operator, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(check.Steps, "_end", interrupted)
    assert "使用者中斷" in run(check, operator)["problem"]
    state = shared.now()
    assert state["levels"] == {"port0/line0": False} and not state["expired"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([], "Dev1  PCIe-6321"),
        (["--device", "Dev1"], "以 --out 指定接線的通道；可以使用：AO0、DO0_0"),
        (["--device", "Dev1", "--out", "DO0_0"], "以 --in"),
        (["--device", "Dev1", "--out", "DO0_0", "--in", "P0_1"], "同一個埠"),
        (["--device", "Dev1", "--out", "AO0", "--in", "P1_0"], "類比輸入"),
        (["--device", "Dev1", "--out", "DO9_9", "--in", "AI0"], "沒有數位輸出「DO9_9」"),
        (["--device", "Dev2", "--out", "DO0_0", "--in", "AI0"], "看門狗"),
    ],
)
def test_unusable_arguments(check, ni, operator, capsys, arguments, message):
    assert check.main(arguments, operator) == 2
    assert message in capsys.readouterr().err
    assert operator.asked == []


def test_devices_that_cannot_be_tested(check, ni, operator, capsys):
    ni.devices["Dev1"].guards = ""
    assert check.main(ARGUMENTS, operator) == 2
    assert "沒有可以使用的看門狗" in capsys.readouterr().err
    ni.devices["Dev1"].guards, ni.devices["Dev1"].simulated = "AD", True
    assert check.main(ARGUMENTS, operator) == 2
    assert "模擬裝置" in capsys.readouterr().err
    ni.devices["Dev1"].simulated, ni.devices["Dev1"].ranges = False, (-1.0, 1.0)
    assert check.main(ARGUMENTS, operator) == 2
    assert "須能量測到 5 V" in capsys.readouterr().err
    assert operator.asked == []


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([3.3, 3.3, 0.0, 0.0], 0.2),
        ([0.0, 3.3, 0.0, 0.0], 0.2),  # 曾經回到安全值，但又改變
        ([3.3, 0.0, 0.0, 3.3], None),  # 最後又離開安全值
        ([3.3, 1.5, 1.5, 0.0], 0.3),  # 高低之間不算
        ([0.0, 0.0, 0.0, 0.0], 0.0),
    ],
)
def test_when_the_output_stays_safe(check, ni, values, expected):
    device = check._open(check.ni_driver(), "Dev1", "auto")
    channels = {c.name: c for c in device.channels}
    levels = check.Levels(channels["DO0_0"], channels["AI0"])
    record = check.Record([0.0, 0.1, 0.2, 0.3], values)
    assert record.settled(levels, False) == expected


def test_time_limits(check, ni):
    """停住時太早或太晚都不通過；強制結束時只限制最晚的時間。看門狗是 0.85 秒。"""
    device = check._open(check.ni_driver(), "Dev1", "auto")
    channels = {c.name: c for c in device.channels}
    steps = check.Steps("Dev1", device, check.Levels(channels["DO0_0"], channels["AI0"]), None)

    def judge(since, earliest):
        record = check.Record([0.0, since, 2.0], [3.3, 0.0, 0.0])
        return steps._judge("測試", False, record, earliest, steps._latest)

    assert [judge(t, 0.65) for t in (0.3, 0.64, 0.66, 1.19, 1.21)] == [False] * 2 + [
        True,
        True,
        False,
    ]
    assert [judge(t, 0.0) for t in (0.3, 1.19, 1.21)] == [True, True, False]
