"""匯入 CSV 等文字檔：推測格式、換成變數、缺值與錯誤的內容、時間的檢查。"""

import csv
import dataclasses
import io
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.importing import (
    BadData,
    Backward,
    FieldKind,
    Repeated,
    TimeAxis,
    fields,
    import_table,
    time_title,
)
from labcontrol.analysis.textfile import (
    ENCODINGS,
    ImportDataError,
    TextFormat,
    detect_format,
    parse_table,
    read_table,
)
from labcontrol.analysis.workspace import Workspace
from labcontrol.apps.export import write_csv
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Recording
from labcontrol.core.model import Model, PortRef
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.recording import Record, Series
from labcontrol.engine.simulation import Simulation

SECONDS = TimeAxis("t", unit="s")


def table(text, format=None, encoding="utf-8"):
    return parse_table(text.encode(encoding), format, "a.csv")


def load(text, time=SECONDS, **options):
    return import_table(table(text), time, **options)


def values(result, name="x"):
    return {v.name: v for v in result.variables}[name].values.tolist()


def refused(call, *parts):
    """確認拒絕的原因與修正方式，並回傳有問題的行號。"""
    with pytest.raises(ImportDataError) as caught:
        call()
    for part in parts:
        assert part in str(caught.value)
    return [p.line for p in caught.value.problems]


# --- LabControl 匯出的檔案 ---


def record(time, *series):
    return Record("b1", "示波器", Recording(1000), np.asarray(time, float), series, 0)


def series(name, data, unit=None, kind=SignalKind.NUMBER, enum=None):
    return Series(name, PortRef("b1", "y"), kind, unit, None, enum, np.asarray(data))


def test_simulation_csv_comes_back_unchanged(tmp_path):
    """模擬 → CSV → 匯入，每個數值都逐位元相同，並和解析解比對。"""
    model = Model(load_library())
    source = model.add("labcontrol.sources.sine", "正弦", {"amplitude": 2.0, "frequency": 3.0})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (scope, "u1"))
    with Simulation(compile_model(model), "1/300") as simulation:
        simulation.run(1)
    original = simulation.result["示波器"]
    write_csv(tmp_path / "a.csv", original)

    read = read_table(tmp_path / "a.csv")
    result = import_table(read, TimeAxis(time_title(read)))
    (variable,) = result.variables
    assert variable.values.tobytes() == original.values.tobytes()
    assert variable.time.tobytes() == original.time.tobytes()
    assert result.notes == ()
    assert result.timing.uniform
    assert result.timing.median == pytest.approx(1 / 300, rel=1e-12)
    np.testing.assert_allclose(
        variable.values, 2 * np.sin(2 * np.pi * 3 * variable.time), atol=1e-12
    )


def test_every_kind_of_exported_signal(tmp_path):
    mode = EnumSpec("模式", {5: "停止", 7: "運轉", 9: "=1+1"})
    time = [0.0, 0.1, 0.30000000000000004]
    vector = np.array([[1.0, -0.0], [math.inf, 1e-300], [-math.inf, 0.1]])
    matrix = np.arange(18.0).reshape(3, 2, 3) / 7
    write_csv(
        tmp_path / "a.csv",
        record(
            time,
            series("馬達, 轉速", [1.5, math.nan, 3.0], "rad/s"),
            series("位置", vector, "m"),
            series("矩陣", matrix),
            series("開關", [True, False, True], kind=SignalKind.BOOLEAN),
            series("模式", [7, 9, 5], kind=SignalKind.ENUM, enum=mode),
            series("-差", [1.0, 2.0, 3.0], "1"),
        ),
    )
    read = read_table(tmp_path / "a.csv")
    result = import_table(read, TimeAxis("時間"))
    speed, position, gain, switch, state, difference = result.variables
    assert (speed.name, speed.unit) == ("馬達_轉速", "rad/s")
    np.testing.assert_array_equal(speed.values, [1.5, math.nan, 3.0])
    assert speed.time.tolist() == time
    assert (position.name, position.unit) == ("位置", "m")
    assert position.values.tobytes() == vector.tobytes()  # 包含 -0 與無限大
    assert gain.values.tobytes() == matrix.tobytes()
    assert switch.values.tolist() == [1, 0, 1]  # 檔案中是 0 與 1，因此預設是數值
    assert [state.enum.members[x] for x in state.values.tolist()] == ["運轉", "=1+1", "停止"]
    assert (difference.name, difference.unit) == ("差", "1")
    assert result.notes == ("「馬達, 轉速 [rad/s]」有 1 個缺值",)

    boolean = [
        dataclasses.replace(f, kind=FieldKind.BOOLEAN) for f in fields(read) if f.name == "開關"
    ]
    (switch,) = import_table(read, TimeAxis("時間"), boolean).variables
    assert switch.values.dtype == bool
    assert switch.values.tolist() == [True, False, True]


# --- 推測格式 ---


def test_random_formats_are_detected():
    """以隨機的寫法產生檔案，推測的格式與數值都和產生時相同。"""
    rng = random.Random(20261226)
    for _ in range(300):
        encoding = rng.choice(["utf-8", "utf-8-sig", "cp950", "utf-16"])
        delimiter = rng.choice([",", ";", "\t", "|", " "])
        decimal = rng.choice([".", ","]) if delimiter != "," else "."
        columns, rows = rng.randint(1, 5), rng.randint(3, 40)
        header, units = rng.random() < 0.8, rng.random() < 0.4
        preamble = rng.choice([[], ["儀器記錄"], ['型號 "A', "", "取樣率:1000"]])
        newline = rng.choice(["\n", "\r\n"])
        data = [[k / 8, *(rng.uniform(-9, 9) for _ in range(columns))] for k in range(rows)]
        lines = list(preamble)
        if header:
            lines.append(delimiter.join(["時間", *(f"電壓{i}" for i in range(columns))]))
            if units:
                lines.append(delimiter.join(["ms", *["V"] * columns]))
        first = len(lines) + 1
        lines += [delimiter.join(repr(x).replace(".", decimal) for x in row) for row in data]
        content = (newline.join(lines) + newline).encode(encoding)

        read = parse_table(content)
        found = read.format
        assert (found.delimiter, found.decimal, found.data_line) == (delimiter, decimal, first)
        assert found.encoding == {"utf-8-sig": "utf-8"}.get(encoding, encoding) or not (
            header or preamble  # 全部是 ASCII 時，Big5 和 UTF-8 的內容相同
        )
        assert found.header_line == (len(preamble) + 1 if header else None)
        assert found.unit_line == (len(preamble) + 2 if header and units else None)
        assert read.lines == tuple(range(first, first + rows))
        title = "時間" if header else "欄1"
        result = import_table(read, TimeAxis(title, unit=None if header and units else "ms"))
        got = np.array([v.values for v in result.variables]).T
        np.testing.assert_array_equal(got, np.array(data)[:, 1:])
        np.testing.assert_allclose(result.variables[0].time, np.array(data)[:, 0] / 1000)
        assert {v.unit for v in result.variables} == {"V" if header and units else None}


def test_matches_numpy_on_a_plain_file():
    rng = np.random.default_rng(1)
    expected = np.column_stack([np.arange(500) * 0.01, rng.normal(size=(500, 3)) * 1e5])
    stream = io.StringIO()
    np.savetxt(stream, expected, header="t a b c")  # 標題以「# 」開頭
    result = load(stream.getvalue())
    reference = np.loadtxt(io.StringIO(stream.getvalue()))
    assert [v.name for v in result.variables] == ["a", "b", "c"]
    np.testing.assert_array_equal(
        np.array([v.values for v in result.variables]).T, reference[:, 1:]
    )
    np.testing.assert_array_equal(result.variables[0].time, reference[:, 0])


def test_big5_file_is_recognised_and_flagged():
    text = (
        "時間(秒),溫度功率(W),備註\n0,1.5,正常\n1,2.5,許功蓋\n"  # 「許功蓋」的第二個位元組是反斜線
    )
    read = table(text, encoding="cp950")
    assert read.format.encoding == "cp950"
    assert "Big5" in read.notes[0]
    result = import_table(read, TimeAxis("時間"))
    assert values(result, "溫度功率") == [1.5, 2.5]
    assert result.variables[0].unit == "W"
    assert list(result.variables[1].enum.members.values()) == ["正常", "許功蓋"]


def test_chosen_format_replaces_the_guess():
    data = b"x\t1,234\n1\t2,345\n"
    found, notes = detect_format(data)
    assert found.decimal == ","
    assert "千分位" in notes[0]
    found, notes = detect_format(data, decimal=".")
    assert (found.decimal, notes) == (".", [])
    western = "t [s],x [°C]\n0,1\n1,2\n".encode("cp1252")
    chosen, _ = detect_format(western, encoding="cp1252")
    assert parse_table(western, chosen).columns[1].unit == "°C"


def test_titles_of_another_width_are_not_silently_ignored():
    read = table("motor speed test,1,2\nt speed\n0,1\n1,2\n")
    assert read.format.header_line is None
    assert "第 3 行之前" in read.notes[0]
    assert [c.title for c in read.columns] == ["欄1", "欄2"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_line_numbers_follow_the_file(newline):
    """空行與引號內的換行也算在行號內。"""
    text = newline.join(["t,x,記事", "", "0,1,a", f'1,2,"b{newline}c"', "", "2,ERR,d", ""])
    assert refused(lambda: load(text), "第 7 行的「x」：「ERR」不是數值") == [7]


def test_trailing_delimiters_and_blank_rows():
    result = load("t,x,\n0,1,\n1,2,\n,,\n,,\n")
    assert values(result) == [1, 2]
    assert result.notes == ("略過 2 行只有分隔字元的資料",)
    assert values(load("t,x\n0,1,,\n1,2\n")) == [1, 2]
    assert values(load("t,x,\n0,1\n1,2\n")) == [1, 2]


def test_single_column_and_single_row():
    assert values(load("1.5\n2.5\n", None), "欄1") == [1.5, 2.5]
    result = load("t,x\n3,1\n")
    assert values(result) == [1]
    assert result.timing.describe() == "1 筆，由 3 到 3 秒"


# --- 標題與單位 ---


@pytest.mark.parametrize(
    ("title", "name", "unit"),
    [
        ("轉速 [rpm]", "轉速", "rpm"),
        ("轉速(rpm)", "轉速", "rpm"),
        ("轉速（rpm）", "轉速", "rpm"),
        ("角度(度)", "角度", "deg"),
        ("電壓 (max)", "電壓_max", None),  # 不是單位，留在名稱中
        ("馬達(1)", "馬達_1", None),  # 編號，不是無單位
        ("比值 [1]", "比值", "1"),
        ("數量 [次]", "數量", None),
        ("2nd", "_2nd", None),
        ("class", "_class", None),
        ("[V]", "V", "V"),
        ("溫度➓㈱", "溫度_株", None),  # 屬於文字或數字，但不能當成名稱
        ("", "欄2", None),
    ],
)
def test_title_gives_name_and_unit(title, name, unit):
    (variable,) = load(f"t,{title}\n0,1\n1,2\n").variables
    assert (variable.name, variable.unit) == (name, unit)


def test_unknown_unit_is_reported():
    assert table("t,數量 [次]\n0,1\n1,2\n").notes == ("「數量」的單位「次」無法辨識，視為未指定",)


def test_repeated_titles_get_different_names():
    read = table("t,x,x\n0,1,2\n1,3,4\n")
    result = import_table(read, SECONDS)
    assert [(v.name, v.values.tolist()) for v in result.variables] == [
        ("x", [1, 3]),
        ("x_2", [2, 4]),
    ]
    Workspace(result.variables)
    refused(lambda: import_table(read, TimeAxis("x")), "有多個欄「x」", "x_2")
    assert values(import_table(read, TimeAxis("x_2", "s"))) == [1, 3]
    refused(lambda: import_table(read, TimeAxis("y")), "沒有欄「y」", "t、x、x_2")


@pytest.mark.parametrize(
    ("titles", "expected"),
    [
        ("v(1) [m],v(2) [m]", [("v", (2,))]),
        ("v(1) [m],v(2) [s]", [("v_1", ()), ("v_2", ())]),  # 單位不同
        ("v(1),v(3)", [("v_1", ()), ("v_3", ())]),  # 缺少編號
        ("v(2),v(1)", [("v_2", ()), ("v_1", ())]),
        ("v(1,1),v(1,2)", [("v", (1, 2))]),
        ("v(1),w(2)", [("v_1", ()), ("w_2", ())]),
        ("v(1),v(999999999999)", [("v_1", ()), ("v_999999999999", ())]),  # 不可逐一列舉
    ],
)
def test_numbered_columns_become_vectors(titles, expected):
    result = load(f't,"{titles.replace(",v", '","v').replace(",w", '","w')}"\n0,1,2\n1,3,4\n')
    assert [(v.name, v.shape) for v in result.variables] == expected
    data = np.array([v.values.reshape(2, -1) for v in result.variables])
    assert sorted(data.ravel().tolist()) == [1, 2, 3, 4]


def test_temperature_must_be_specified():
    read = table("t,溫度 [°C]\n0,25\n1,30\n")
    refused(lambda: import_table(read, SECONDS), "溫度或溫差")
    chosen = [
        dataclasses.replace(f, temperature=Temperature.ABSOLUTE)
        for f in fields(read)
        if f.name == "溫度"
    ]
    (variable,) = import_table(read, SECONDS, chosen).variables
    assert variable.to("K").values.tolist() == [298.15, 303.15]


# --- 缺值與錯誤的內容 ---


def test_bad_content_is_listed_with_line_numbers():
    text = "t,x\n0,1\n1,ERR\n2,3,4\n3,\nx,5\n4,1e999\n5,12345678901234567\n6,1_0\n7,2\n"
    assert refused(
        lambda: load(text),
        "6 處內容不能匯入",
        "第 3 行的「x」：「ERR」不是數值",
        "第 4 行有 3 欄，應為 2 欄",
        "第 6 行的「t」：「x」不是可以使用的時間",
        "「1e999」超過可以表示的範圍",
        "等",
    ) == [3, 4, 6, 7, 8, 9]


@pytest.mark.parametrize("cell", ["12345678901234567", "1_0", "1e999"])
def test_single_bad_number_in_a_clean_column(cell):
    """Python 可以換算這些文字，但結果不是檔案所寫的數值。"""
    assert refused(lambda: load(f"t,x\n0,1\n1,{cell}\n2,3\n")) == [3]


def test_numeric_missing_marker_in_a_clean_column():
    np.testing.assert_array_equal(
        values(load("t,x\n0,1\n1,-999\n", missing=["-999"])), [1, math.nan]
    )


def test_bad_content_can_be_skipped_and_is_reported():
    text = "t,x\n0,1\n1,ERR\n2,3,4\n3,\nx,5\n4,6\n"
    result = load(text, bad=BadData.SKIP)
    np.testing.assert_array_equal(values(result), [1, math.nan, math.nan, 6])
    assert result.variables[0].time.tolist() == [0, 1, 3, 4]
    assert result.notes == (
        "略過 1 行欄數不符的資料：第 4 行有 3 欄，應為 2 欄",
        "2 處內容不能解讀：第 3 行的「x」：「ERR」不是數值、"
        "第 6 行的「t」：「x」不是可以使用的時間",
        "略過 1 行沒有時間的資料：第 6 行",
        "「x」有 2 個缺值",
    )


def test_missing_markers():
    text = "t,x\n0,NaN\n1,N/A\n2,-\n3,-999\n4,5\n"
    np.testing.assert_array_equal(values(load(text)), [math.nan] * 3 + [-999, 5])
    result = load(text, missing=["-999", "nan", "n/a", "-"])
    np.testing.assert_array_equal(values(result), [math.nan] * 4 + [5])
    assert result.notes == ("「x」有 4 個缺值",)
    assert refused(lambda: load(text, missing=[])) == [2, 3, 4]
    # 時間欄的缺值代號也不可當成時間。
    assert refused(lambda: load("t,x\n0,1\n999,2\n", missing=["999"])) == [3]


def test_text_columns():
    many = "".join(f"{k},{k},說明{k},{'開' if k % 2 else ''}\n" for k in range(200))
    result = load("t,x,備註,狀態\n" + many)
    assert [v.name for v in result.variables] == ["x", "狀態"]
    assert dict(result.variables[1].enum.members) == {0: "缺值", 1: "開"}
    assert "沒有匯入不是數值的欄：備註" in result.notes
    assert "「狀態」有 100 個缺值" in result.notes
    read = table("t,x,備註,狀態\n" + many)
    refused(lambda: import_table(read, SECONDS, fields(read)), "「備註」是文字")


def test_number_column_with_the_same_title_as_a_text_column_is_kept():
    many = "".join(f"{k},{k / 2},說明{k}\n" for k in range(200))
    result = load("t,備註,備註\n" + many)
    (kept,) = result.variables
    np.testing.assert_array_equal(kept.values, np.arange(200) / 2)
    assert "沒有匯入不是數值的欄：備註" in result.notes


def test_boolean_words():
    read = table("t,x\n0,True\n1,false\n")
    assert values(import_table(read, SECONDS)) == [True, False]
    chosen = [dataclasses.replace(fields(read)[1], kind=FieldKind.NUMBER)]
    assert refused(lambda: import_table(read, SECONDS, chosen)) == [2, 3]
    blank = table("t,x\n0,true\n1,\n")
    assert refused(lambda: import_table(blank, SECONDS), "第 3 行的「x」是空白的") == [3]


def test_thousands_separator_is_refused_not_misread():
    assert refused(lambda: load('t,x\n0,"1,234"\n1,2\n2,3\n')) == [2]
    chosen = TextFormat(delimiter=";", decimal=",")
    read = table("t;x\n0;1.234,5\n1;2,5\n", chosen)
    assert refused(lambda: import_table(read, SECONDS)) == [2]


@pytest.mark.parametrize(
    ("data", "parts"),
    [
        (b"PK\x03\x04rest", ["Excel"]),
        (b"", ["找不到數值資料"]),
        ("時間,電壓\n".encode(), ["找不到數值資料"]),
        (b"a,b\nc,d\n", ["找不到數值資料"]),
        ("時間,x\n0,1\n".encode() + b"1,\xff\n", ["第 3 行", "UTF-8"]),
        (b"t\0,\0x\0\n\0", ["空字元"]),
        (b't,x\n0,1\n1,"2\n2,3\n3,4\n', ["第 3 行", "雙引號不成對"]),
    ],
)
def test_unusable_files_are_explained(data, parts):
    refused(lambda: parse_table(data), *parts)


def test_wrong_encoding_points_to_the_line():
    data = "t,x\n0,1\n1,中\n".encode("cp950")
    assert refused(lambda: parse_table(data, TextFormat("utf-8")), "第 3 行") == [3]
    wide = "t,x\n0,1\n1,中\n".encode("utf-16") + b"\x00"
    assert refused(lambda: parse_table(wide, TextFormat("utf-16")), "第 4 行") == [4]


def test_file_errors_name_the_file(tmp_path):
    refused(lambda: read_table(tmp_path / "none.csv"), "none.csv", "確認檔案存在")
    path = tmp_path / "量測.csv"
    path.write_text('t,x\n0,1\n1,"2\n', "utf-8")
    assert refused(lambda: read_table(path), "無法匯入「量測.csv」", "第 3 行") == [3]


@pytest.mark.parametrize(
    ("options", "part"),
    [
        ({"encoding": "rot13"}, "編碼"),
        ({"delimiter": "x"}, "分隔"),
        ({"decimal": ","}, "小數點"),
        ({"header_line": 2, "data_line": 2}, "行號"),
        ({"header_line": 0}, "行號"),
        ({"header_line": 3, "unit_line": 2, "data_line": 4}, "行號"),
    ],
)
def test_invalid_format_is_refused(options, part):
    refused(lambda: TextFormat(**options), part)


def test_line_choices_are_checked():
    refused(lambda: table("t,x\n0,1\n", TextFormat(data_line=9)), "第 9 行", "沒有資料")
    refused(lambda: table("\nt,x\n0,1\n", TextFormat(data_line=3)), "第 1 行沒有內容")
    refused(lambda: table("t,x\ns\n0,1\n", TextFormat(unit_line=2, data_line=3)), "單位列", "1 欄")


def test_every_listed_encoding_works():
    for encoding in ENCODINGS:
        content = "t [s],x\n0,1\n1,2\n".encode(encoding)
        assert values(import_table(parse_table(content, TextFormat(encoding)), TimeAxis("t"))) == [
            1,
            2,
        ]


def test_randomly_damaged_files_never_crash():
    """任何內容都只會匯入成功，或以 ImportDataError 說明。"""
    rng = random.Random(20261226)
    originals = [
        "時間 [s],向量(1) [m],向量(2) [m],模式\n0.0,1.0,2.0,停止\n0.1,1.5,2.5,運轉\n".encode(),
        "取樣率,1000\n\n時間(毫秒),電壓\n0,1\n1,\n3,2\n".encode("cp950"),
        b"t;x\ns;V\n0,5;1,5\n1;2\n",
        b"# t [s] x\n0 1\n1 2\n",
        "日期時間,溫度\n2026/12/26 上午 11:59:59.5,1\n2026/12/26 下午 12:00:00,2\n".encode(
            "utf-16"
        ),
        b't,"a ""b"""\n1,2\n2,"3"\n',
    ]
    pieces = [b",", b";", b"\t", b'"', b"\n", b"\r", b" ", b"nan", b"inf", b"1e999", b"\xff", b"\0"]
    pieces += [b"1e-99999999999999999999", b"(1)", b"(0)", b"[", b"]", b"#", b"'=", b"10:00", b"-"]
    pieces += [b"9" * 400, b"[2**9]", b"[1e999]", b"2026-01-01 00:00:00Z"]
    outcomes = {True: 0, False: 0}
    for _ in range(3000):
        data = bytearray(rng.choice(originals))
        for _ in range(rng.randint(1, 5)):
            i = rng.randint(0, len(data))
            if rng.random() < 0.6:
                data[i:i] = rng.choice(pieces)
            else:
                del data[i : i + rng.randint(1, 5)]
        time = TimeAxis(
            "",
            rng.choice([None, "s"]),
            rng.random() < 0.5,
            rng.choice(list(Repeated)),
            rng.choice(list(Backward)),
        )
        try:
            read = parse_table(bytes(data))
            title = time_title(read) or read.columns[0].title
            chosen = dataclasses.replace(time, title=title)
            result = import_table(read, chosen, bad=rng.choice(list(BadData)))
            assert all((np.diff(v.time) > 0).all() for v in result.variables)
            outcomes[True] += 1
        except ImportDataError:
            outcomes[False] += 1
    assert min(outcomes.values()) > 300  # 兩種結果都要測到


# --- 時間 ---


def test_time_unit():
    refused(lambda: load("t,x\n0,1\n1,2\n", TimeAxis("t")), "沒有單位")
    refused(lambda: load("t [V],x\n0,1\n1,2\n", TimeAxis("t")), "不是時間")
    refused(lambda: load("t,x\n0,1\na,2\nb,1\n", TimeAxis("x", "s")), "第 3 行")
    result = load("t [ms],x\n0,1\n500,2\n", TimeAxis("t"))
    assert result.variables[0].time.tolist() == [0, 0.5]
    result = load("t [ms],x\n0,1\n500,2\n", TimeAxis("t", unit="min"))  # 使用者的指定優先
    assert result.variables[0].time.tolist() == [0, 30000]


def test_uneven_time_and_gaps():
    result = load("t,x\n0,1\n1,1\n2,1\n\n5,1\n6.2,1\n")
    timing = result.timing
    assert (timing.shortest, timing.median, timing.longest) == pytest.approx((1, 1.1, 3))
    assert not timing.uniform
    assert timing.gaps == (6,)  # 第 5 行是空行
    assert "第 6 行之前" in timing.describe()


@pytest.mark.parametrize(("digits", "uniform"), [(6, True), (5, True), (3, False)])
def test_rounded_time_is_still_uniform(digits, uniform):
    """週期 1/30 秒捨入到不同位數：誤差超過週期的千分之一時，不再視為等間隔。"""
    text = "t,x\n" + "".join(f"{k / 30:.{digits}f},1\n" for k in range(1000))
    timing = load(text).timing
    assert timing.uniform is uniform
    assert timing.gaps == ()


BACKWARD = "t,x\n0,1\n2,2\n1,3\n1.5,4\n3,5\n"


def test_time_going_backward():
    assert refused(lambda: load(BACKWARD), "2 行早於前面的資料：第 4 行、第 5 行") == [4, 5]
    result = load(BACKWARD, TimeAxis("t", "s", backward=Backward.SORT))
    assert result.variables[0].time.tolist() == [0, 1, 1.5, 2, 3]
    assert values(result) == [1, 3, 4, 2, 5]
    assert "第 4 行、第 5 行" in result.notes[0]
    result = load(BACKWARD, TimeAxis("t", "s", backward=Backward.DROP))
    assert result.variables[0].time.tolist() == [0, 2, 3]
    assert values(result) == [1, 2, 5]


REPEATED = "t,x\n0,1\n1,2\n1.0,3\n1,4\n2,5\n"


def test_repeated_time():
    assert refused(lambda: load(REPEATED), "2 行和前一筆的時間相同") == [4, 5]
    first = load(REPEATED, TimeAxis("t", "s", repeated=Repeated.FIRST))
    last = load(REPEATED, TimeAxis("t", "s", repeated=Repeated.LAST))
    assert (values(first), values(last)) == ([1, 2, 5], [1, 4, 5])
    assert "保留最後的一筆" in last.notes[0]


def test_random_disorder_matches_a_simple_reference():
    rng = random.Random(7)
    for _ in range(200):
        times = [rng.randint(0, 12) for _ in range(rng.randint(1, 15))]
        text = "t,x\n" + "".join(f"{t},{i}\n" for i, t in enumerate(times))
        for backward in (Backward.SORT, Backward.DROP):
            for repeated in (Repeated.FIRST, Repeated.LAST):
                kept = {}
                for i, t in enumerate(times):
                    if backward is Backward.DROP and t < max(times[: i + 1]):
                        continue
                    if repeated is Repeated.LAST or t not in kept:
                        kept[t] = i
                result = load(text, TimeAxis("t", "s", False, repeated, backward))
                assert result.variables[0].time.tolist() == sorted(kept)
                assert values(result) == [kept[t] for t in sorted(kept)]


def test_large_integer_time_needs_an_origin():
    text = "t [ns],x\n1766757600123456789,1\n1766757600123456799,2\n1766757600123456809,3\n"
    refused(lambda: load(text, TimeAxis("t")), "位數太多", "第一筆")
    result = load(text, TimeAxis("t", from_zero=True))
    np.testing.assert_allclose(result.variables[0].time, [0, 1e-8, 2e-8], rtol=1e-15)
    assert "由「1766757600123456789」起算" in result.variables[0].note


@pytest.mark.parametrize(
    ("write", "zone"),
    [
        (lambda d: d.strftime("%Y-%m-%d %H:%M:%S.%f"), None),
        (lambda d: d.strftime("%Y/%m/%d %H:%M:%S.%f"), None),
        (lambda d: d.isoformat(), timezone(timedelta(hours=8))),
        (lambda d: d.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), None),
        (
            lambda d: (
                f"{d:%Y/%m/%d} {'上午' if d.hour < 12 else '下午'} {d.hour % 12 or 12}:{d:%M:%S.%f}"
            ),
            None,
        ),
        (lambda d: f"{d:%Y-%m-%d} {d.hour % 12 or 12}:{d:%M:%S.%f} {d:%p}", None),
    ],
)
def test_dates_match_the_standard_library(write, zone):
    """跨過中午、午夜與年底，和 datetime 的相減結果比對。"""
    rng = random.Random(3)
    moment = datetime(2026, 12, 31, 11, 59, 58, 250000, zone)
    moments = [moment]
    for _ in range(60):
        moment += timedelta(microseconds=rng.randint(1, 4 * 3600 * 10**6))
        moments.append(moment)
    text = "日期時間,x\n" + "".join(f"{write(m)},1\n" for m in moments)
    read = table(text)
    result = import_table(read, TimeAxis(time_title(read)))
    expected = [(m - moments[0]).total_seconds() for m in moments]
    np.testing.assert_allclose(result.variables[0].time, expected, rtol=1e-14)
    assert write(moments[0]) in result.variables[0].note


def test_clock_problems():
    at_midnight = "時刻,x\n23:59:59,1\n00:00:01,2\n"
    assert refused(lambda: load(at_midnight, TimeAxis("時刻")), "跨過午夜") == [3]
    wrong = "時刻,x\n10:00:00,1\n25:00:00,2\n10:00:60,2\n2026/02/30 10:00:00,3\n10:00:09,3\n"
    assert refused(lambda: load(wrong, TimeAxis("時刻"))) == [3, 4, 5]
    mixed = "時刻,x\n2026-01-01 10:00:00,1\n10:00:01,2\n"
    refused(lambda: load(mixed, TimeAxis("時刻")), "只有部分的行有日期")
    mixed = "時刻,x\n2026-01-01T10:00:00Z,1\n2026-01-01T10:00:01,2\n"
    refused(lambda: load(mixed, TimeAxis("時刻")), "只有部分的行有時區")
    zones = (
        "時刻,x\n2026-01-01T10:00:00Z,1\n2026-01-01T18:00:01+08:00,2\n2026-01-01T05:00:02-05:00,3\n"
    )
    assert load(zones, TimeAxis("時刻")).variables[0].time.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    ("titles", "expected"),
    [
        ("x,時間 [s]", "時間 [s]"),
        ("Time (ms),x", "Time (ms)"),
        ("溫度,Timestamp", "Timestamp"),
        ("t,x", "t"),
        ("x,torque", None),
    ],
)
def test_time_column_is_suggested_by_its_title(titles, expected):
    assert time_title(table(f"{titles}\n0,1\n1,2\n")) == expected


def test_example_in_the_guide_prints_what_it_says(tmp_path, monkeypatch, capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 匯入資料\n")[1].split("\n## ")[0]
    data, output = (part.split("```")[0] for part in section.split("```text\n")[1:3])
    monkeypatch.chdir(tmp_path)
    Path("量測.csv").write_text(data, "cp950")
    exec(compile(section.split("```python\n")[1].split("```")[0], "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == output


def test_csv_written_by_the_standard_library():
    """名稱含有分隔字元、引號與換行時，標題由使用者指定行號後仍能完整還原。"""
    names = ["t", 'a "b", c', "第一行\n第二行"]
    stream = io.StringIO()
    csv.writer(stream).writerows([names, [0, 1.5, 2], [1, 2.5, 3]])
    read = table(stream.getvalue(), TextFormat(data_line=3))
    assert [c.title for c in read.columns] == ["t", 'a "b", c', "第一行 第二行"]
    assert values(import_table(read, SECONDS), "第一行_第二行") == [2, 3]


# --- 供匯入精靈使用 ---


def test_rows_with_a_wrong_width_keep_their_content():
    read = table(f"t [s],x\n0,1\n1,2,{'長' * 300}\n2,3\n")
    (problem,) = read.problems
    assert problem.content.startswith("1,2,長") and len(problem.content) == 101
    assert str(problem) == "第 3 行有 3 欄，應為 2 欄"


def test_time_column_by_position():
    """第二個 x 的名稱是 x_2，和第三欄的標題相同，因此只能以位置指定。"""
    read = table("x,x,x_2\n9,0,5\n7,1,6\n")
    result = import_table(read, TimeAxis("", unit="s", column=1))
    assert [v.values.tolist() for v in result.variables] == [[9, 7], [5, 6]]
    assert result.variables[0].time.tolist() == [0, 1]
    refused(lambda: import_table(read, TimeAxis("", unit="s", column=3)), "沒有第 4 欄")


def test_names_are_checked_before_the_content():
    read = table("t [s],a,b\n0,壞,1\n1,2,3\n")
    time, a, b = fields(read)
    twice = [a, dataclasses.replace(b, name="a")]
    assert refused(lambda: import_table(read, SECONDS, twice), "「a」和「b」", "都是「a」") == []
