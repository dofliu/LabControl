"""命令列的 check 與 run，以及 CSV 輸出。"""

import csv
import math
import re

import numpy as np
import pytest

from labcontrol import cli
from labcontrol.apps.export import ExportError, csv_names, write_csv
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Recording
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings, load_model, save_model
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.recording import Record, Series
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    return header, rows


def first_order(path, settings=None, scope="示波器"):
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.step", "輸入", {"step_time": 0})
    plant = model.add("labcontrol.continuous.transfer_function", "受控體")
    hold = model.add("labcontrol.discrete.zero_order_hold", "取樣", {"period": Quantity(500, "ms")})
    display = model.add("labcontrol.output.scope", scope, {"inputs": 2})
    saved = model.add("labcontrol.output.to_workspace", "存檔")
    model.connect((source, "y"), (plant, "u"))
    model.connect((plant, "y"), (hold, "u"))
    model.connect((source, "y"), (display, "u1"))
    model.connect((plant, "y"), (display, "u2"))
    model.connect((hold, "y"), (saved, "u"))
    save_model(path, model, settings or SimulationSettings(stop_time="2"))
    return model


def custom(path, code="def outputs(t, u, p):\n    return 3 * t\n", name="函數"):
    model = Model(LIBRARY)
    block = model.add("labcontrol.custom.python_function", name, {"code": code, "inputs": 0})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((block, "y1"), (scope, "u1"))
    save_model(path, model, SimulationSettings(stop_time="1", step="0.5"))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def fingerprint(path, capsys):
    capsys.readouterr()
    assert cli.main(["check", str(path), "--show-code"]) == 0
    return re.search(r"--approve-code (\w+)", capsys.readouterr().out)[1]


# --- run ---


def test_run_matches_the_analytic_solution(folder, capsys):
    first_order("一階.lcmodel")
    assert cli.main(["run", "一階.lcmodel"]) == 0
    header, rows = read("一階-示波器.csv")
    assert header == ["時間 [s]", "輸入", "受控體"]
    assert [row[0] for row in rows] == [repr(i / 100) for i in range(201)]
    for t, u, y in np.array(rows, float):
        assert u == 1
        assert y == pytest.approx(1 - math.exp(-t), abs=1e-9)  # RK4，步長 0.01
    # 離散訊號有自己的時間軸。
    _, sampled = read("一階-存檔.csv")
    assert [row[0] for row in sampled] == ["0.0", "0.5", "1.0", "1.5", "2.0"]
    output = capsys.readouterr().out
    assert "（201 筆）" in output and "（5 筆）" in output and "模擬完成" in output


def test_csv_restores_exactly_the_same_values_as_python(folder):
    first_order("a.lcmodel", SimulationSettings(solver="rk45", step="0.1", stop_time="1"))
    assert cli.main(["run", "a.lcmodel"]) == 0
    opened = load_model("a.lcmodel", LIBRARY)
    with Simulation(compile_model(opened.model), "0.1", "rk45") as simulation:
        simulation.run("1")
    record = simulation.result["示波器"]
    data = np.array(read("a-示波器.csv")[1], float)
    assert np.array_equal(data[:, 0], record.time)
    assert np.array_equal(data[:, 1:], np.column_stack([s.values for s in record.series]))


def test_options_override_settings_without_changing_the_file(folder):
    first_order("a.lcmodel")
    before = (folder / "a.lcmodel").read_bytes()
    options = ["--stop-time", "1", "--step", "1/4", "--solver", "euler", "-o", "新/資料"]
    assert cli.main(["run", "a.lcmodel", *options]) == 0
    _, rows = read("新/資料/a-示波器.csv")
    # Euler 對 y' = 1 - y 的精確差分解。
    assert [float(r[2]) for r in rows] == pytest.approx([1 - 0.75**k for k in range(5)], abs=1e-15)
    assert (folder / "a.lcmodel").read_bytes() == before


def test_existing_files_are_kept_unless_overwrite(folder, capsys, monkeypatch):
    first_order("a.lcmodel")
    target = folder / "a-存檔.csv"
    target.write_text("重要")
    with monkeypatch.context() as patch:
        patch.setattr(Simulation, "start", lambda self: pytest.fail("不應開始模擬"))
        assert cli.main(["run", "a.lcmodel"]) == 2
    assert "a-存檔.csv" in capsys.readouterr().err
    assert target.read_text() == "重要"
    assert not (folder / "a-示波器.csv").exists()
    assert cli.main(["run", "a.lcmodel", "--overwrite"]) == 0
    assert len(read(target)[1]) == 5


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--step", "0"], "步長必須大於 0"),
        (["--stop-time", "abc"], "abc"),
        (["--solver", "ode45"], "ode45"),
        (["--step", "0.3"], "取樣"),
        (["--stop-time", "0.015"], "整數倍"),
        (["-o", "a.lcmodel"], "資料夾"),
    ],
)
def test_wrong_options_are_explained_and_write_nothing(folder, capsys, options, expected):
    first_order("a.lcmodel")
    assert cli.main(["run", "a.lcmodel", *options]) == 2
    message = capsys.readouterr().err
    assert expected in message and "修正方式" in message
    assert [p.name for p in folder.iterdir()] == ["a.lcmodel"]


def test_divergence_keeps_the_data_before_it(folder, capsys):
    model = Model(LIBRARY)
    square = model.add("labcontrol.math.product", "平方")
    state = model.add("labcontrol.continuous.integrator", "狀態", {"initial_value": 1})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((state, "y"), (square, "u1"))
    model.connect((state, "y"), (square, "u2"))
    model.connect((square, "y"), (state, "u"))
    model.connect((state, "y"), (scope, "u1"))
    save_model("爆炸.lcmodel", model, SimulationSettings(stop_time="3"))
    assert cli.main(["run", "爆炸.lcmodel"]) == 2
    output, message = capsys.readouterr()
    assert "模擬完成" not in output
    assert "沒有執行到結束時間" in message and "模組「狀態」" in message
    _, rows = read("爆炸-示波器.csv")
    # y' = y²、y(0) = 1 的解析解是 1 / (1 - t)，在 1 秒時發散。
    assert 1 <= float(rows[-1][0]) < 1.2
    assert float(rows[50][1]) == pytest.approx(2, rel=1e-6)


def test_recording_limit_is_reported(folder, capsys, recwarn):
    model = Model(LIBRARY)
    clock = model.add("labcontrol.sources.clock", "時鐘")
    scope = model.add("labcontrol.output.scope", "示波器", {"limit": 10})
    model.connect((clock, "y"), (scope, "u1"))
    save_model("a.lcmodel", model, SimulationSettings(stop_time="1"))
    assert cli.main(["run", "a.lcmodel"]) == 0
    message = capsys.readouterr().err
    assert "上限 10 筆" in message and "91 筆" in message
    assert not recwarn.list
    assert [row[0] for row in read("a-示波器.csv")[1]] == [repr(i / 100) for i in range(91, 101)]


def test_interrupted_run_writes_nothing(folder, capsys, monkeypatch):
    def interrupt(self):
        raise KeyboardInterrupt

    first_order("a.lcmodel")
    monkeypatch.setattr(Simulation, "advance", interrupt)
    assert cli.main(["run", "a.lcmodel"]) == 130
    assert "已中斷" in capsys.readouterr().err
    assert [p.name for p in folder.iterdir()] == ["a.lcmodel"]


@pytest.mark.parametrize("command", ["run", "check"])
def test_unreadable_file(folder, capsys, command):
    assert cli.main([command, "沒有.lcmodel"]) == 2
    assert "沒有.lcmodel" in capsys.readouterr().err


# --- check ---


def test_check_accepts_a_good_model_and_writes_nothing(folder, capsys):
    first_order("a.lcmodel")
    assert cli.main(["check", "a.lcmodel"]) == 0
    output = capsys.readouterr().out
    assert "5 個模組、5 條連線" in output
    assert output.endswith("檢查結果：可以模擬\n")
    assert [p.name for p in folder.iterdir()] == ["a.lcmodel"]


def test_check_lists_every_error(folder, capsys):
    model = Model(LIBRARY)
    model.add("labcontrol.math.gain", "甲")
    model.add("labcontrol.math.gain", "乙")
    save_model("a.lcmodel", model)
    assert cli.main(["check", "a.lcmodel"]) == 1
    output = capsys.readouterr().out
    assert output.count("[錯誤]") == 2
    assert "模組「甲」" in output and "模組「乙」" in output
    assert "2 個錯誤，不能模擬" in output
    assert cli.main(["run", "a.lcmodel"]) == 2


def test_check_finds_algebraic_loops_and_wrong_settings(folder, capsys):
    model = Model(LIBRARY)
    a, b = (model.add("labcontrol.math.gain", name) for name in "甲乙")
    model.connect((a, "y"), (b, "u"))
    model.connect((b, "y"), (a, "u"))
    save_model("loop.lcmodel", model)
    assert cli.main(["check", "loop.lcmodel"]) == 1
    output = capsys.readouterr().out
    assert "迴路" in output and "1 個錯誤" in output

    first_order("step.lcmodel", SimulationSettings(step="0.3", stop_time="3"))
    assert cli.main(["check", "step.lcmodel"]) == 1
    assert "模組「取樣」" in capsys.readouterr().out
    first_order("stop.lcmodel", SimulationSettings(step="0.1", stop_time="0.25"))
    assert cli.main(["check", "stop.lcmodel"]) == 1
    assert "結束時間" in capsys.readouterr().out


def test_model_without_recording_is_a_warning_but_cannot_run(folder, capsys):
    model = Model(LIBRARY)
    model.add("labcontrol.sources.clock", "時鐘")
    save_model("a.lcmodel", model)
    assert cli.main(["check", "a.lcmodel"]) == 0
    assert "沒有記錄模組" in capsys.readouterr().out
    assert cli.main(["run", "a.lcmodel"]) == 2
    assert "沒有記錄模組" in capsys.readouterr().err


# --- 自訂程式碼 ---

SIDE_EFFECT = "open('executed', 'w').close()\ndef outputs(t, u, p):\n    return 3 * t\n"


def test_custom_code_runs_only_with_the_matching_fingerprint(folder, capsys):
    custom("a.lcmodel", SIDE_EFFECT)
    assert cli.main(["check", "a.lcmodel"]) == 0
    output = capsys.readouterr().out
    assert "--show-code" in output and "--approve-code" not in output
    assert cli.main(["run", "a.lcmodel"]) == 2
    output, message = capsys.readouterr()
    assert "模組「函數」" in message and "--show-code" in message
    code = fingerprint("a.lcmodel", capsys)
    assert code not in output + message
    assert cli.main(["run", "a.lcmodel", "--approve-code", "0" * 32]) == 2
    assert not (folder / "executed").exists()
    assert not list(folder.glob("*.csv"))

    assert cli.main(["run", "a.lcmodel", "--approve-code", code]) == 0
    assert (folder / "executed").exists()
    assert [r[1] for r in read("a-示波器.csv")[1]] == ["0.0", "1.5", "3.0"]


def test_changed_code_needs_a_new_fingerprint(folder, capsys):
    custom("a.lcmodel")
    code = fingerprint("a.lcmodel", capsys)
    custom("a.lcmodel", name="改名")
    assert fingerprint("a.lcmodel", capsys) == code
    custom("a.lcmodel", SIDE_EFFECT)
    assert cli.main(["run", "a.lcmodel", "--approve-code", code]) == 2
    assert "與同意的內容不同" in capsys.readouterr().err
    assert not (folder / "executed").exists()


def test_other_problems_are_found_before_approval(folder, capsys):
    model = Model(LIBRARY)
    a = model.add("labcontrol.custom.python_function", "函數", {"code": SIDE_EFFECT})
    model.connect((a, "y1"), (a, "u1"))
    save_model("a.lcmodel", model)
    assert cli.main(["check", "a.lcmodel"]) == 1
    output = capsys.readouterr().out
    assert "迴路" in output and "1 個錯誤" in output and "[注意]" in output
    assert not (folder / "executed").exists()


def test_shown_code_cannot_hide_anything(folder, capsys):
    # 清除畫面、只用 CR 換行（Python 視為新的一行）、改變文字方向。
    hidden = "# 無害\rx = '\x1b[2J\u202e'\n"
    custom("a.lcmodel", hidden + "def outputs(t, u, p):\n    return 0.0\n")
    assert cli.main(["check", "a.lcmodel", "--show-code"]) == 0
    output = capsys.readouterr().out
    assert "    1 | # 無害\n    2 | x = '\\x1b[2J\\u202e'\n    3 | def outputs" in output
    assert not {"\x1b", "\r", "\u202e"} & set(output)


# --- CSV ---


def test_csv_names():
    names = csv_names("m", ["甲/乙", "甲:乙", "Scope", "scope", "a b", "scope-2", "長" * 300])
    assert names[:6] == ["m-甲_乙.csv", "m-甲_乙-2.csv", "m-Scope.csv", "m-scope-2.csv", "m-a_b.csv",
                         "m-scope-2-2.csv"]  # fmt: skip
    assert len(names[6].encode()) < 200
    assert csv_names("m", ["scope", "Scope"]) == ["m-scope.csv", "m-Scope-2.csv"]


def series(name, kind, values, unit=None, enum=None):
    return Series(name, PortRef("b1", "y"), kind, unit, None, enum, np.asarray(values))


def record(time, *columns):
    return Record("b2", "示波器", Recording(10, "latest", 1), np.asarray(time), columns, 0)


def test_csv_covers_every_kind_and_shape(tmp_path):
    path = tmp_path / "a.csv"
    write_csv(
        path,
        record(
            [0.0, 0.1],
            series("角度, 主軸", SignalKind.NUMBER, [0.1 + 0.2, math.nan], "rad"),
            series("向量", SignalKind.NUMBER, [[1.0, 2.0], [math.inf, -math.inf]], "1"),
            series("矩陣", SignalKind.NUMBER, [[[1.0, 2.0]], [[3.0, 4.0]]]),
            series("開關", SignalKind.BOOLEAN, [True, False]),
            series("模式", SignalKind.ENUM, [2, 5], enum=EnumSpec("模式", {2: "手動", 5: "自動"})),
        ),
    )
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert b"\r" not in path.read_bytes()
    assert read(path) == (
        ["時間 [s]", "角度, 主軸 [rad]", "向量(1) [1]", "向量(2) [1]", "矩陣(1,1)", "矩陣(1,2)",
         "開關", "模式"],
        [
            ["0.0", "0.30000000000000004", "1.0", "2.0", "1.0", "2.0", "1", "手動"],
            ["0.1", "nan", "inf", "-inf", "3.0", "4.0", "0", "自動"],
        ],
    )  # fmt: skip


def test_csv_text_is_not_executed_as_a_formula(tmp_path):
    names = ["=1+1", "+甲", "-速度", "@甲", "甲=1"]
    mode = EnumSpec("模式", {0: "=2+2", 1: "停止"})
    columns = [series(name, SignalKind.NUMBER, [-1.0, 1.0]) for name in names]
    columns.append(series("模式", SignalKind.ENUM, [0, 1], enum=mode))
    write_csv(tmp_path / "a.csv", record([0.0, 0.1], *columns))
    header, rows = read(tmp_path / "a.csv")
    assert header[1:] == ["'=1+1", "'+甲", "'-速度", "'@甲", "甲=1", "模式"]
    assert [row[-1] for row in rows] == ["'=2+2", "停止"]
    assert rows[0][1] == "-1.0"  # 數值不受影響


@pytest.mark.parametrize("count", [0, 1, 9_999, 10_000, 10_001, 25_000])
def test_csv_keeps_every_row(tmp_path, count):
    time = np.arange(count) / 7
    write_csv(tmp_path / "a.csv", record(time, series("y", SignalKind.NUMBER, time**2)))
    data = np.array(read(tmp_path / "a.csv")[1], float).reshape(-1, 2)
    assert np.array_equal(data, np.column_stack([time, time**2]))


def test_failed_export_keeps_the_original_file(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("原本")
    # 沒有對應名稱的列舉值，使寫入中途失敗。
    broken = series("y", SignalKind.ENUM, [1], enum=EnumSpec("甲", {0: "零"}))
    with pytest.raises(KeyError):
        write_csv(path, record([0.0], broken))
    assert path.read_text() == "原本"
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


def test_failed_write_is_explained(tmp_path):
    with pytest.raises(ExportError, match="修正方式"):
        write_csv(tmp_path / "沒有" / "a.csv", record([0.0]))
