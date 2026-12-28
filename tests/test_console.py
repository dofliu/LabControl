"""主控台核心：獨立程序的執行、中斷、強制結束，以及和工作區交換變數。"""

import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis import console as console_module
from labcontrol.analysis.console import Console, ConsoleError, Ended, Finished, Output, read_message
from labcontrol.analysis.console_worker import Channel
from labcontrol.analysis.workspace import Variable, Workspace
from labcontrol.analysis.workspacefile import dump_workspace

LIMIT = 30.0


@pytest.fixture
def console(tmp_path):
    made = Console(tmp_path)
    yield made
    made.kill()


def finish(console):
    """等待目前的工作結束，回傳合併後的輸出與結束的事件。

    不經過 ``print`` 的輸出使用另一條管道，可能排在結束之後而一起取出，因此不可丟棄。
    """
    outputs, ending, end = [], None, time.monotonic() + LIMIT
    while time.monotonic() < end:
        for event in console.take(1.0):
            if not isinstance(event, Output):
                ending = ending or event
                continue
            if outputs and outputs[-1].error == event.error:
                event = Output(outputs.pop().text + event.text, event.error)
            outputs.append(event)
        if ending is not None:
            return outputs, ending
    raise AssertionError(f"沒有在時限內結束；輸出：{outputs[-3:]}")


def run(console, code):
    """執行並回傳標準輸出；失敗時測試不通過。"""
    task = console.run(code)
    outputs, event = finish(console)
    assert isinstance(event, Finished) and event.task == task, event
    assert event.failure is None and not event.interrupted, event
    return "".join(o.text for o in outputs if not o.error)


def fail(console, code):
    console.run(code)
    _, event = finish(console)
    assert event.failure is not None and not event.interrupted
    assert event.failure.reason and event.failure.fix
    return event.failure


def wait_output(console, text):
    seen, end = "", time.monotonic() + LIMIT
    while text not in seen:
        assert time.monotonic() < end
        seen += "".join(e.text for e in console.take(1.0))
    time.sleep(0.1)  # 讓程式進入之後的迴圈


def assert_same(a, b):
    assert dump_workspace(Workspace(a)) == dump_workspace(Workspace(b))


def gone(pid):
    end = time.monotonic() + LIMIT
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as file:
                if file.read().rsplit(")", 1)[1].split()[0] == "Z":  # 已結束，尚未被回收
                    return True
        except (ProcessLookupError, FileNotFoundError):
            return True
        time.sleep(0.05)
    return False


# 執行與顯示


def test_last_expression_is_shown_and_names_remain(console):
    assert run(console, "x = 3\ny = x * 2\ny + 1") == "7\n"
    assert run(console, "x = x + 1") == ""
    assert run(console, "_ + x") == "11\n"  # _ 是上一個顯示的值
    assert run(console, "None") == ""
    assert run(console, "") == ""


def test_outputs_keep_their_order_and_kind(console):
    console.run("import sys\nprint('甲')\nprint('乙', file=sys.stderr)\nprint('丙')")
    outputs, _ = finish(console)
    assert outputs == [Output("甲\n"), Output("乙\n", True), Output("丙\n")]


def test_output_outside_print_is_shown(console):
    console.run(
        "import os, subprocess, sys\nos.write(1, '底層'.encode())\n"
        "subprocess.run([sys.executable, '-c', 'print(12345)'])\nNone"
    )
    outputs, event = finish(console)
    assert event.failure is None
    end = time.monotonic() + LIMIT
    while "12345" not in "".join(o.text for o in outputs) and time.monotonic() < end:
        outputs += console.take(0.1)  # 經由另一條管道，順序不保證
    text = "".join(o.text for o in outputs)
    assert "底層" in text and "12345" in text
    assert run(console, "1 + 1") == "2\n"


def test_long_output_and_characters_that_cannot_be_encoded(console):
    assert run(console, "print('長' * 200_000)") == "長" * 200_000 + "\n"
    assert run(console, r"print('\ud800')") == "\\ud800\n"


def test_definitions_work_as_in_a_normal_program(console):
    code = (
        "import dataclasses, pickle\n@dataclasses.dataclass\nclass P:\n    x: int\n"
        "pickle.loads(pickle.dumps(P(4)))"
    )
    assert run(console, code) == "P(x=4)\n"


def test_only_one_task_at_a_time(console):
    console.run("import time; time.sleep(0.5)")
    assert console.busy
    for action in (
        lambda: console.run("1"),
        lambda: console.send([]),
        lambda: console.fetch([]),
        lambda: console.run_script("a.py"),
    ):
        with pytest.raises(ConsoleError, match="正在執行"):
            action()
    finish(console)
    assert not console.busy


def test_modules_beside_the_data_are_not_loaded(tmp_path):
    for name in ("json", "numpy", "labcontrol"):
        (tmp_path / f"{name}.py").write_text("raise SystemExit('不可執行')")
    console = Console(tmp_path)
    try:
        assert run(console, "import json; json.dumps([1])") == "'[1]'\n"
    finally:
        console.kill()


def test_missing_folder(tmp_path):
    with pytest.raises(ConsoleError, match="無法啟動"):
        Console(tmp_path / "沒有")


# 錯誤訊息


@pytest.mark.parametrize(
    ("code", "line", "reason"),
    [
        ("a = 1\nb = a / 0", 2, "除以零"),
        ("a = 1\n\ndef f(:\n  pass", 3, "語法"),
        ("a = 1\nreturn a", 2, "語法"),
        ("x = 1\nabcd", 2, "abcd"),
        ("import not_there_at_all", 1, "not_there_at_all"),
        ("open('沒有.txt')", 1, "沒有.txt"),
        ("def f():\n    return f()\nf()", 2, "層數"),
        ("\nnp.linalg.inv(np.zeros((2, 2)))", 2, "Singular"),
        ("\neval('1 +')", 2, "語法"),
        ("\ninput('?')", 2, "input"),
        ("v = Variable('v', 1.0, 'V')\nv * 2", 2, "不能直接計算"),
        ("v = Variable('v', 1.0)\nv.to('V')", 2, "沒有指定單位"),
        ("import sys\nsys.exit(3)", 2, "3"),
        ("class E(Exception):\n    def __str__(self): raise ValueError\nraise E", 3, "E"),
        ("raise ValueError('自訂')", 1, "自訂"),
    ],
)
def test_failures_point_to_the_line(console, code, line, reason):
    failure = fail(console, code)
    assert failure.line == line
    assert reason in failure.reason
    assert "console_worker" not in failure.traceback or "input" in code
    assert "ast.py" not in failure.traceback
    assert run(console, "'可以繼續'") == "'可以繼續'\n"


def test_syntax_error_runs_nothing(console):
    run(console, "x = 1")
    fail(console, "x = 2\nx +")
    fail(console, "x = 2\nreturn")
    assert run(console, "x") == "1\n"


def test_error_in_an_earlier_function_shows_its_source(console):
    run(console, "def half(v):\n    return 1 / v")
    failure = fail(console, "half(0)")
    assert failure.line == 2 and "return 1 / v" in failure.traceback


def test_huge_message_is_shortened(console):
    failure = fail(console, "raise ValueError('長' * 10**6)")
    assert len(failure.reason) < 1000 and len(failure.traceback) < 30_000
    assert "省略" in failure.traceback


def test_exit_does_not_end_the_console(console):
    run(console, "x = 5")
    run(console, "exit()")
    run(console, "import sys; sys.exit(0)")
    assert run(console, "x") == "5\n"


# 腳本


def test_script_is_the_same_as_running_python(console, tmp_path):
    folder = tmp_path / "腳本"
    folder.mkdir()
    (folder / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (folder / "data.txt").write_text("7", encoding="utf-8")
    script = folder / "main.py"
    script.write_text(
        "import sys, os\nfrom helper import VALUE\n"
        "print(VALUE, open('data.txt').read(), __name__, __file__, sys.argv)\n"
        "print(os.getcwd(), sys.path[0])\nresult = VALUE * 2\nresult\n",
        encoding="utf-8",
    )
    expected = subprocess.run(
        [sys.executable, str(script)], cwd=folder, capture_output=True, check=True
    ).stdout.decode()
    before = run(console, "import os, sys; print(os.getcwd(), sys.argv, sys.path)")
    console.run_script(script)
    outputs, event = finish(console)
    assert event.failure is None
    assert "".join(o.text for o in outputs) == expected
    assert run(console, "len(sys.path) - len(set(sys.path))") == "0\n"
    assert run(console, "result") == "84\n"  # 腳本的變數留在主控台
    assert run(console, "print(os.getcwd(), sys.argv, sys.path)") == before
    assert "NameError" in fail(console, "__file__").traceback


def test_script_encoding_errors_and_changes(console, tmp_path):
    script = tmp_path / "a.py"
    script.write_bytes("# -*- coding: big5 -*-\nprint('中文')\n".encode("big5"))
    console.run_script(script)
    outputs, event = finish(console)
    assert event.failure is None and outputs == [Output("中文\n")]

    for text, line in (("x = 1\nx / 0\n", 2), ("\n\ny = 1\ny / 0  # 改過\n", 4)):
        script.write_text(text, encoding="utf-8")
        os.utime(script, (line, line))
        console.run_script(script)
        failure = finish(console)[1].failure
        assert failure.line == line and text.splitlines()[line - 1] in failure.traceback

    console.run_script(tmp_path / "沒有.py")
    assert "沒有.py" in finish(console)[1].failure.reason
    assert run(console, "x") == "1\n"


# 中斷與結束


@pytest.mark.parametrize(
    "code",
    [
        "while True: pass",
        "import time\ntime.sleep(1000)",
        "while True: print('很多輸出' * 100)",
        "import threading\nthreading.Event().wait()",
        "try:\n    n = 0\n    while True: pass\nfinally:\n    cleaned.append(1)",
    ],
)
def test_interrupt_keeps_variables(console, code):
    run(console, "kept = 123\ncleaned = []")
    console.run(f"print('開始')\n{code}")
    wait_output(console, "開始")
    console.interrupt()
    _, event = finish(console)
    assert event.interrupted and event.failure is None
    assert "kept" in [n.name for n in event.names]
    assert run(console, "kept") == "123\n"
    assert run(console, "len(cleaned)") == ("1\n" if "cleaned" in code else "0\n")


def test_interrupt_at_random_moments_never_breaks_the_console(console):
    """中斷可能落在任何位置，包含輸出的中間與工作剛好結束時。"""
    pick = random.Random(20261227)
    interrupted = 0
    for i in range(150):
        console.run("for i in range(400): print('字' * (i % 50))")
        time.sleep(pick.uniform(0, 0.006))
        console.interrupt()
        outputs, event = finish(console)
        assert isinstance(event, Finished) and event.failure is None, event
        interrupted += event.interrupted
        lines = "".join(o.text for o in outputs).split("\n")
        whole = ["字" * (i % 50) for i in range(400)]
        assert lines[:-1] == whole[: len(lines) - 1]
        assert run(console, str(i)) == f"{i}\n"  # 不會中斷到下一個工作
    assert interrupted > 10


def test_interrupt_right_after_starting_is_not_lost(tmp_path):
    for _ in range(5):
        console = Console(tmp_path)
        try:
            for _ in range(5):
                console.run("while True: pass")
                console.interrupt()
                assert finish(console)[1].interrupted
        finally:
            console.kill()


def test_interrupt_without_a_program_does_nothing(console):
    console.interrupt()
    run(console, "x = 1")
    console.interrupt()
    assert run(console, "x") == "1\n"


def test_program_that_changes_the_signal_handler(console):
    run(console, "import signal\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nNone")
    console.run("print('開始')\nwhile True: pass")
    wait_output(console, "開始")
    console.interrupt()
    assert finish(console)[1].interrupted


def test_stubborn_program_can_be_killed(console):
    # Python 3.12 的 try 以迴圈開頭時，收不到迴圈中的中斷，因此先執行 n = 0。
    console.run(
        "print('開始')\nwhile True:\n    try:\n        n = 0\n        while True: pass\n"
        "    except BaseException: print('不理會')"
    )
    wait_output(console, "開始")
    console.interrupt()
    wait_output(console, "不理會")
    assert console.busy
    console.kill()
    assert finish(console)[1] == Ended(None)
    assert console.ended and not console.busy
    with pytest.raises(ConsoleError, match="已經結束"):
        console.run("1")
    console.interrupt()
    console.kill()
    console.close()


@pytest.mark.parametrize("code", ["import os; os._exit(7)", "import os; os.abort()"])
def test_unexpected_end_is_explained(console, code):
    console.run("print('最後的輸出', end='')\n" + code)
    outputs, event = finish(console)
    assert any(o.text == "最後的輸出" and not o.error for o in outputs)
    assert isinstance(event, Ended)
    assert "意外結束" in event.failure.reason and "重新啟動" in event.failure.fix
    if os.name == "posix":
        assert ("結束代碼 7" if "_exit" in code else "訊號 6") in event.failure.reason
    if "abort" in code:  # 當掉的位置，包含使用者程式的行號
        assert "line 2 in <module>" in "".join(o.text for o in outputs)
    assert console.ended and not console.busy


def test_broken_channel_ends_the_console(console):
    """使用者的程式直接寫入通訊的管道時，不可誤解內容，也不可一直等待。"""
    code = (
        "import os\nfor i in range(3, 20):\n"
        "    try: os.write(i, b'\\xff' * 100)\n    except OSError: pass\nwhile True: pass"
    )
    console.run(code)
    _, event = finish(console)
    assert isinstance(event, Ended) and "通訊" in event.failure.reason


def test_close_lets_files_finish(console, tmp_path):
    run(console, "f = open('結果.txt', 'w', encoding='utf-8')\nf.write('完整')\nNone")
    console.close()
    assert console.ended
    assert finish(console)[1] == Ended(None)
    assert (tmp_path / "結果.txt").read_text(encoding="utf-8") == "完整"


def test_close_ends_a_running_program(console):
    console.run("print('開始')\nwhile True: pass")
    wait_output(console, "開始")
    console.close()
    assert finish(console)[1] == Ended(None)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="以 /proc 確認程序已結束")
def test_program_ends_when_labcontrol_is_killed():
    host = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time\nfrom labcontrol.analysis.console import Console\nc = Console()\n"
            "c.run('import os; print(os.getpid())\\nwhile True: pass')\n"
            "print(c.take(30)[0].text.strip(), flush=True)\ntime.sleep(1000)",
        ],
        stdout=subprocess.PIPE,
    )
    try:
        pid = int(host.stdout.readline())
        os.kill(pid, 0)
    finally:
        host.kill()
        host.wait()
        host.stdout.close()
    assert gone(pid)


def test_unread_output_makes_the_program_wait(console, monkeypatch):
    """介面來不及取走時，輸出不會一直占用記憶體。"""
    monkeypatch.setattr(console_module, "_MAX_WAITING", 10_000)
    console.run("i = 0\nwhile True:\n    print(i)\n    i += 1")
    time.sleep(1.0)
    first = "".join(e.text for e in console.take())
    assert 10_000 <= len(first) < 10_100
    console.interrupt()
    outputs, event = finish(console)
    assert event.interrupted
    lines = (first + "".join(o.text for o in outputs)).split()
    assert lines[:-1] == [str(i) for i in range(len(lines) - 1)]  # 沒有遺漏


@pytest.mark.skipif(not hasattr(os, "fork"), reason="只有 POSIX 有 fork")
def test_forked_programs_do_not_answer(console):
    code = "import os\npid = os.fork()\nif pid: os.waitpid(pid, 0)\nelse: print('子程序')\nNone"
    console.run(code)
    outputs, event = finish(console)
    assert event.failure is None
    assert not [o for o in outputs if "子程序" in o.text and not o.error]  # 不使用通訊的管道
    assert run(console, "pid > 0") == "True\n"


def test_interrupt_in_the_middle_of_a_message(console, monkeypatch):
    """管道已滿時，一則訊息只寫入一部分就收到中斷。"""
    monkeypatch.setattr(console_module, "_MAX_WAITING", 10)
    assert run(console, "1") == "1\n"  # 啟動的時間和電腦的負載有關，不可計入下面的等待
    console.run("while True: print('x' * 50_000)")
    time.sleep(0.5)
    console.interrupt()
    time.sleep(0.2)
    outputs, event = finish(console)
    assert isinstance(event, Finished) and event.interrupted
    assert set(outputs[0].text.split("\n")[:-1]) == {"x" * 50_000}
    assert run(console, "1") == "1\n"


def test_output_while_sending_is_queued():
    """寫入途中可能釋放物件，而它的 ``__del__`` 又輸出文字；不可插入另一則訊息或卡住。"""
    read, write = os.pipe()

    class Nested(Channel):
        def _write(self, frame):
            half = len(frame) // 2
            super()._write(frame[:half])
            if b"outer" in frame:
                self.send({"text": "inner"})
            super()._write(frame[half:])

    Nested(write).send({"text": "outer"})
    os.close(write)
    with os.fdopen(read, "rb") as stream:
        assert read_message(stream) == ({"text": "outer"}, b"")
        assert read_message(stream) == ({"text": "inner"}, b"")
        assert read_message(stream) is None


def test_closing_discards_endless_output(console):
    console.run("while True: print('x' * 1000)")
    wait_output(console, "x")
    console.close()
    console.take()
    time.sleep(1.5)
    assert console.take() == [Ended(None)]


@pytest.mark.skipif(os.name != "posix", reason="以 POSIX 的訊號讓程序停住")
def test_close_ends_a_frozen_process(console):
    pid = int(run(console, "import os; os.getpid()"))
    os.kill(pid, signal.SIGSTOP)
    console.close()
    assert finish(console)[1] == Ended(None)
    assert gone(pid)


# 和工作區交換變數


def test_variables_return_unchanged(console):
    time_axis = [0.0, 0.1, 0.3]
    sent = [
        Variable("速度", [1.0, np.nan, -0.0], "rad/s", time_axis, note="量測"),
        Variable("z", np.array([[1 + 2j, 3], [4, 5]])),
        Variable("ok", [True, False]),
        Variable("a", 0.1),
    ]
    console.send(sent)
    _, event = finish(console)
    assert event.failure is None
    assert [n.name for n in event.names] == ["速度", "z", "ok", "a"]
    console.fetch(["a", "速度", "ok", "z"])
    _, event = finish(console)
    assert_same(event.variables, [sent[3], sent[0], sent[2], sent[1]])


def test_calculation_from_workspace_to_result(console):
    t = np.linspace(0, 1, 101)
    console.send([Variable("i", 2 * t, "A", t), Variable("r", 5.0, "ohm")])
    finish(console)
    run(
        console,
        "p = Variable('power', i.values**2 * r.values, 'W', i.time)\n"
        "energy = np.trapezoid(p.values, p.time)\nn = 3\nxs = [1, 2]\nb = True",
    )
    console.fetch(["p", "energy", "n", "xs", "b"])
    p, energy, n, xs, b = finish(console)[1].variables
    assert (p.name, p.unit) == ("p", "W")  # 使用主控台中的名稱
    np.testing.assert_allclose(p.values, 20 * t**2, rtol=1e-14)
    assert energy.values == pytest.approx(20 / 3, rel=1e-4)
    assert (n.values, xs.values.tolist(), b.values.dtype) == (3.0, [1.0, 2.0], np.bool_)
    assert energy.unit is None


def test_listed_names(console):
    console.run(
        "import math\ndef f(): pass\n_hidden = 1\ntext = 'a'\ns = np.array(['a'])\n"
        "x = 1.5\nm = np.zeros((2, 3))\nk = np.float64(1)\nl = [1]\nv = Variable('q', 1.0, 'V')"
    )
    names = finish(console)[1].names
    assert [n.name for n in names] == ["x", "m", "k", "l", "v"]
    kinds = {n.name: n.kind for n in names}
    assert kinds["m"] == "float64 2×3" and kinds["x"] == "float" and kinds["v"].endswith("V")


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("bad = 'text'", "不是數值"),
        ("bad = np.zeros((2, 2, 2))", "維度"),
        ("bad = [[1], [2, 3]]", "不能轉成陣列"),
        ("bad = 2**60", "53"),
        ("None", "沒有變數「bad」"),
    ],
)
def test_fetch_is_all_or_nothing(console, code, reason):
    run(console, f"good = 1\n{code}")
    console.fetch(["good", "bad"])
    _, event = finish(console)
    assert reason in event.failure.reason and event.variables == ()
    assert "good" in [n.name for n in event.names]


def test_send_with_repeated_names_is_refused(console):
    run(console, "x = 1")
    console.send([Variable("a", 1.0), Variable("a", 2.0)])
    _, event = finish(console)
    assert "重複" in event.failure.reason
    assert [n.name for n in event.names] == ["x"]
    assert run(console, "x") == "1\n"


def test_example_in_the_user_guide(tmp_path, monkeypatch, capsys):
    guide = Path(__file__).parents[1] / "docs" / "USER_GUIDE.md"
    section = guide.read_text(encoding="utf-8").split("### 以 Python 使用主控台\n")[1]
    code = section.split("```python\n")[1].split("```")[0]
    expected = section.split("```text\n")[1].split("```")[0]
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "使用說明", "exec"), {})
    assert capsys.readouterr().out == expected
