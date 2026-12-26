"""工作區的變數、存檔，以及由模擬結果取得。"""

import dataclasses
import io
import json
import math
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError, usable_name
from labcontrol.analysis.workspacefile import (
    WorkspaceFileError,
    dump_workspace,
    load_workspace,
    parse_workspace,
    save_workspace,
)
from labcontrol.apps.results import result_variables
from labcontrol.blocks.library import load_library
from labcontrol.core.block import Recording
from labcontrol.core.model import Model, PortRef
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.units import Temperature
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.recording import Record, Result, Series
from labcontrol.engine.simulation import Simulation

MODE = EnumSpec("模式", {0: "停止", 1: "運轉", -5: "故障"})
DATA = Path(__file__).parent / "data" / "workspaces"
ABSOLUTE, DIFFERENCE = Temperature.ABSOLUTE, Temperature.DIFFERENCE


def same(a, b):
    """逐位元相同，包含 NaN 的內容與 -0.0。"""
    assert (a.name, a.unit, a.temperature, a.enum, a.note) == (
        b.name,
        b.unit,
        b.temperature,
        b.enum,
        b.note,
    )
    for x, y in ((a.values, b.values), (a.time, b.time)):
        if x is None or y is None:
            assert x is y
        else:
            assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes())
            assert not y.flags.writeable


# --- 變數 ---


@pytest.mark.parametrize(
    ("value", "dtype", "shape", "text"),
    [
        (3, np.float64, (), "數值，純量"),
        (np.float32(0.5), np.float64, (), "數值，純量"),
        ([1, 2, 3], np.float64, (3,), "數值，長度 3 的向量"),
        ([[1, 2], [3, 4], [5, 6]], np.float64, (3, 2), "數值，3×2 的矩陣"),
        ([True, False], np.bool_, (2,), "布林，長度 2 的向量"),
        (1 + 2j, np.complex128, (), "複數，純量"),
        ([], np.float64, (0,), "數值，長度 0 的向量"),
    ],
)
def test_values_have_one_type_per_kind(value, dtype, shape, text):
    v = Variable("x", value)
    assert (v.values.dtype, v.values.shape, v.shape) == (dtype, shape, shape)
    np.testing.assert_array_equal(v.values, value)
    assert v.describe() == text


def test_time_series_and_enum():
    v = Variable("狀態", [0, 1, -5], time=[0, 0.5, 2], enum=MODE)
    assert v.values.dtype == np.int64
    assert v.time.tolist() == [0.0, 0.5, 2.0]
    assert v.describe() == "列舉，時間序列 3 筆，純量"
    m = Variable("m", np.zeros((4, 2, 3)), time=range(4))
    assert m.shape == (2, 3)
    assert m.describe() == "數值，時間序列 4 筆，2×3 的矩陣"


def test_variable_is_an_independent_copy():
    values, time = np.array([1.0, 2.0]), np.array([0.0, 1.0])
    v = Variable("x", values, time=time)
    values[0] = time[0] = -9
    assert v.values.tolist() == [1, 2] and v.time.tolist() == [0, 1]
    with pytest.raises(ValueError):
        v.values[0] = 5
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.name = "y"


@pytest.mark.parametrize(
    ("value", "options", "reason"),
    [
        ("文字", {}, "不是數值"),
        ([1, None], {}, "不是數值"),
        ([[1, 2], [3]], {}, "不能轉成陣列"),
        (np.ma.masked_array([1.0, 2.0], [False, True]), {}, "遮罩"),
        (np.array(["2026-01-01"], "datetime64[D]"), {}, "不是數值"),
        (np.zeros((2, 2, 2)), {}, "3 個維度"),
        (np.zeros((2, 2, 2, 2)), {"time": [0, 1]}, "3 個維度"),
        (2**53 + 1, {}, "53 次方"),
        (np.array([-(2**63)]), {}, "53 次方"),
        (np.array([2**64 - 1], np.uint64), {}, "53 次方"),
        (1.0, {"time": [0]}, "只有一個值"),
        ([1, 2], {"time": [0]}, "時間有 1 筆，數值有 2 筆"),
        ([1, 2], {"time": [[0, 1]]}, "不是一維"),
        ([1, 2], {"time": [True, False]}, "不是一維的數值"),
        ([1, 2], {"time": [0, math.nan]}, "NaN"),
        ([1, 2], {"time": [0, math.inf]}, "無限大"),
        ([1, 2, 3], {"time": [0, 1, 1]}, "第 2 筆是 1.0 秒，第 3 筆是 1.0 秒"),
        ([1, 2, 3], {"time": [0, 1, 0.5]}, "第 2 筆是 1.0 秒，第 3 筆是 0.5 秒"),
        ([0, 2], {"enum": MODE}, "值 2 不在列舉"),
        ([0.0, 1.0], {"enum": MODE}, "不是整數"),
        ([0, 1], {"enum": {0: "a"}}, "不是整數"),
        ([0, 1], {"enum": MODE, "unit": "m"}, "不能有單位"),
        (True, {"unit": "1"}, "不能有單位"),
        (1, {"unit": "不存在"}, "無法辨識單位"),
        (1, {"unit": " "}, "空白"),
        (1, {"unit": "dB"}, "對數單位"),
        (1, {"unit": "degC"}, "可能是溫度或溫差"),
        (1, {"unit": "K"}, "可能是溫度或溫差"),
        (1, {"unit": "m", "temperature": ABSOLUTE}, "不是溫度"),
        (1, {"temperature": ABSOLUTE}, "沒有單位"),
        (1, {"unit": "K", "temperature": "absolute"}, "temperature 設定"),
        (1, {"note": 5}, "說明不是文字"),
    ],
)
def test_rejects_bad_variables(value, options, reason):
    with pytest.raises(WorkspaceError, match=reason) as caught:
        Variable("x", value, **options)
    assert "變數「x」" in str(caught.value) and caught.value.fix


@pytest.mark.parametrize("name", ["", "1x", "a b", "a-b", "for", "None", "a.b", None, 5, "ｆｏｒ"])
def test_rejects_bad_names(name):
    with pytest.raises(WorkspaceError, match="不能當成變數名稱"):
        Variable(name, 1)


def test_largest_exact_integer_is_accepted():
    assert Variable("x", [2**53, -(2**53)]).values.tolist() == [2.0**53, -(2.0**53)]


def test_unit_conversion_matches_hand_calculation():
    speed = Variable("w", [0, 60], "rpm", [0, 1], note="轉速")
    si = speed.to("rad/s")
    np.testing.assert_allclose(si.values, [0, 2 * math.pi], rtol=1e-15)
    assert (si.unit, si.note, si.time.tolist()) == ("rad/s", "轉速", [0, 1])
    assert speed.values.tolist() == [0, 60]  # 原本的變數不變
    assert Variable("T", 25, "degC", temperature=ABSOLUTE).to("K").values == 298.15
    assert Variable("T", 25, "delta_degC", temperature=DIFFERENCE).to("K").values == 25
    z = Variable("z", 3 + 4j, "kohm").to("ohm")
    assert z.values == pytest.approx(3000 + 4000j, rel=1e-15)
    with pytest.raises(WorkspaceError, match="沒有指定單位"):
        Variable("x", 1).to("m")


def test_with_unit_changes_only_the_label():
    v = Variable("x", [1, 2]).with_unit("mm")
    assert v.values.tolist() == [1, 2] and v.unit == "mm"
    assert v.with_unit("degC", ABSOLUTE).to("K").values.tolist() == [274.15, 275.15]
    assert v.with_unit(None).unit is None


# --- 工作區 ---


def names(workspace):
    return [v.name for v in workspace]


def test_add_replace_rename_and_remove():
    w = Workspace([Variable("a", 1), Variable("b", 2), Variable("c", 3)])
    with pytest.raises(WorkspaceError, match="已經有變數「b」"):
        w.add(Variable("d", 4), Variable("b", 5))
    assert names(w) == ["a", "b", "c"] and w["b"].values == 2
    w.add(Variable("d", 4), Variable("b", 5), replace=True)
    assert names(w) == ["a", "b", "c", "d"] and w["b"].values == 5
    w.rename("b", "速度")
    assert names(w) == ["a", "速度", "c", "d"] and w["速度"].values == 5
    w.rename("a", "a")
    for new, reason in (("c", "已經有變數"), ("1", "不能當成")):
        with pytest.raises(WorkspaceError, match=reason):
            w.rename("a", new)
    with pytest.raises(WorkspaceError, match="沒有變數「x」"):
        w.remove("a", "x")
    assert len(w) == 4
    w.remove("a", "c", "a")
    assert names(w) == ["速度", "d"]
    with pytest.raises(WorkspaceError, match="沒有變數") as caught:
        w["a"]
    assert "速度、d" in caught.value.fix
    with pytest.raises(WorkspaceError, match="「e」重複"):
        w.add(Variable("e", 1), Variable("e", 2), replace=True)
    assert "e" not in w and 5 not in w


def test_fullwidth_name_is_the_same_variable_as_in_python():
    scope = {}
    exec("Ａ = 1", scope)
    assert "A" in scope
    w = Workspace([Variable("Ａ", 1)])
    assert names(w) == ["A"] and "Ａ" in w and w["Ａ"] is w["A"]
    with pytest.raises(WorkspaceError, match="已經有變數"):
        w.add(Variable("A", 2))
    w.remove("Ａ")
    assert len(w) == 0


# --- 存檔 ---


def every_kind():
    time = [-1.5, 0.1, 0.1 + 2**-55, 1e300]
    odd = [math.nan, -math.inf, -0.0, 5e-324]
    return [
        Variable("純量", 0.1),
        Variable("向量", odd, "kPa", note='第一行\n"引號"、\\ 與 🙂'),
        Variable("矩陣", np.arange(6).reshape(2, 3).T / 7, "1"),
        Variable("空的", []),
        Variable("空矩陣", np.zeros((0, 3))),
        Variable("布林", [[True, False]]),
        Variable("複數", [complex(math.nan, -0.0), 1e-320j]),
        Variable("列舉", [0, -5, 1, 0], time=time, enum=MODE),
        Variable("序列", odd, "m/s", time),
        Variable("矩陣序列", np.random.default_rng(1).normal(size=(4, 2, 3)), time=time),
        Variable("溫度", [20, 21], "degC", temperature=ABSOLUTE),
        Variable("溫差", 3, "K", temperature=DIFFERENCE),
        Variable("Fortran", np.asfortranarray(np.arange(6.0).reshape(2, 3))),
        Variable("反向", np.arange(5.0)[::-1]),
        Variable("大端", np.array([1.5, 2.5], ">f8")),
    ]


def test_every_kind_is_identical_after_saving(tmp_path):
    original = Workspace(every_kind())
    path = tmp_path / "資料.lcwork"
    save_workspace(path, original)
    loaded = load_workspace(path)
    assert names(loaded) == names(original)
    for a, b in zip(original, loaded, strict=True):
        same(a, b)
    assert dump_workspace(loaded) == path.read_bytes()  # 相同的工作區存出相同的檔案
    assert list(tmp_path.iterdir()) == [path]


def test_first_version_can_always_be_opened():
    """已提交的檔案不可修改；``every_kind`` 需要增加內容時，另外建立新的檔案。"""
    loaded = load_workspace(DATA / "v1.lcwork")
    for a, b in zip(every_kind(), loaded, strict=True):
        same(a, b)


def test_empty_workspace(tmp_path):
    save_workspace(tmp_path / "a.lcwork", Workspace())
    assert len(load_workspace(tmp_path / "a.lcwork")) == 0


def test_numpy_reads_the_arrays_and_shared_time_is_stored_once(tmp_path):
    time = np.linspace(0, 1, 1000)
    w = Workspace([Variable(n, k * time, time=time) for k, n in enumerate("abc", 2)])
    path = tmp_path / "a.lcwork"
    save_workspace(path, w)
    with zipfile.ZipFile(path) as z:  # 時間固定，隔天存出的檔案才會相同
        assert {e.date_time for e in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    with np.load(path, allow_pickle=False) as file:
        arrays = [file[n] for n in file.files if n != "workspace.json"]
    assert len(arrays) == 4
    assert [a.tolist() for a in arrays] == [
        x.tolist() for x in (2 * time, time, 3 * time, 4 * time)
    ]


def rebuilt(change, compression=zipfile.ZIP_STORED):
    """以 ``change(清單, 陣列)`` 修改內容後的檔案。"""
    data = dump_workspace(Workspace([Variable("a", [1, 2], time=[0, 1]), Variable("b", True)]))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    document = json.loads(entries.pop("workspace.json"))
    change(document, entries)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as z:
        z.writestr("workspace.json", json.dumps(document))
        for name, content in entries.items():
            z.writestr(name, content)
    return out.getvalue()


def npy(array, **options):
    out = io.BytesIO()
    np.lib.format.write_array(out, np.asarray(array), **options)
    return out.getvalue()


def first(**fields):
    return lambda d, e: d["variables"][0].update(fields)


def array(content):
    return lambda d, e: e.update({"0.npy": content})


HUGE = npy([1.0, 2.0]).replace(b"(2,), }" + b" " * 12, b"(2000000000000,), }")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d, e: d.update(format="其他"), "不是 LabControl 工作區檔"),
        (lambda d, e: d.update(format_version=99), "只支援到第 1 版"),
        (lambda d, e: d.update(extra=1), "不認識的欄位「extra」"),
        (lambda d, e: d.update(variables=[5]), "第 1 個變數的格式不正確"),
        (lambda d, e: d["variables"][1].pop("note"), "第 2 個變數缺少欄位「note」"),
        (first(name="b"), "「b」重複"),
        (first(name="1"), "第 1 個變數不正確：「1」不能當成"),
        (first(unit="不存在"), "第 1 個變數不正確：變數「a」：無法辨識單位"),
        (first(unit="K", temperature="熱"), "溫度或列舉設定"),
        (first(values=9), "不相符"),
        (first(values=True), "欄位「values」"),
        (first(time=None), "不相符"),
        (first(enum={"name": "x", "members": [[1, "a"]]}), "型別和列舉"),
        (first(enum={"name": "x"}), "第 1 個變數的列舉缺少欄位"),
        (lambda d, e: e.update({"9.npy": b""}), "不相符"),
        (lambda d, e: e.pop("0.npy"), "不相符"),
        (array(b""), "陣列資料"),
        (array(npy([1.0, 2.0])[:-1]), "陣列資料"),
        (array(npy([1.0, 2.0]) + b"0"), "陣列資料"),
        (array(HUGE), "陣列資料"),
        (array(npy(np.array(["ab"]))), "陣列資料"),
        (array(npy(np.array([1.0, 2.0], ">f8"))), "陣列資料"),
        (array(npy([1, 2])), "型別和列舉"),
        (array(npy([1.0, 2.0, 3.0])), "時間有 2 筆，數值有 3 筆"),
    ],
)
def test_wrong_content_is_explained(tmp_path, change, reason):
    path = tmp_path / "壞.lcwork"
    path.write_bytes(rebuilt(change))
    with pytest.raises(WorkspaceFileError, match=reason) as caught:
        load_workspace(path)
    assert "無法開啟「壞.lcwork」" in str(caught.value) and caught.value.fix


def test_huge_header_was_really_forged():
    assert b"2000000000000" in HUGE


def test_enum_file_errors():
    good = Workspace([Variable("a", [0, 1], enum=MODE)])
    text = dump_workspace(good)
    for members in ([[0, "a"], [1, "b"], [1, "c"]], [[0]], [["0", "a"]], [[[], "a"]], [[0, "a"]]):

        def change(d, e, members=members):
            d["variables"] = [d["variables"][0] | {"time": None}]
            d["variables"][0]["enum"] = {"name": "模式", "members": members}
            e.clear()
            e["0.npy"] = npy([0, 1])

        with pytest.raises(WorkspaceFileError):
            parse_workspace(rebuilt(change))
    same(parse_workspace(text)["a"], good["a"])


def test_pickle_is_never_executed():
    class Attack:
        def __reduce__(self):
            return pytest.fail, ("執行了檔案中的程式碼",)

    payload = npy(np.array([Attack()], object), allow_pickle=True)
    for content in (payload, pickle.dumps(5)):
        with pytest.raises(WorkspaceFileError, match="陣列資料"):
            parse_workspace(rebuilt(array(content)))


def test_compressed_file_is_refused_before_expanding():
    data = rebuilt(array(npy(np.zeros(1_000_000))), zipfile.ZIP_DEFLATED)
    assert len(data) < 20_000
    with pytest.raises(WorkspaceFileError, match="重新壓縮"):
        parse_workspace(data)


@pytest.mark.filterwarnings("ignore:Duplicate name")
@pytest.mark.parametrize("name", ["workspace.json", "0.npy"])
def test_repeated_entry_is_refused(name):
    data = dump_workspace(Workspace([Variable("a", 1)]))
    out = io.BytesIO(data)
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(name, z.read(name))
    with pytest.raises(WorkspaceFileError, match="重複"):
        parse_workspace(out.getvalue())


def test_truncated_or_changed_bytes_never_load_silently():
    """每一個截斷的位置都說明原因；改變任何一個位元組，不是拒絕，就是內容完全相同。"""
    original = Workspace([Variable("a", [1.5, 2.5], "m", [0, 1], note="說明")])
    data = dump_workspace(original)
    for size in range(len(data)):
        with pytest.raises(WorkspaceFileError):
            parse_workspace(data[:size])
    for i in range(len(data)):
        changed = bytearray(data)
        changed[i] ^= 0x41
        try:
            loaded = parse_workspace(bytes(changed))
        except WorkspaceFileError:
            continue
        same(loaded["a"], original["a"])


def test_other_files_and_failed_saves(tmp_path):
    path = tmp_path / "a.lcwork"
    with pytest.raises(WorkspaceFileError, match="無法讀取"):
        load_workspace(path)
    for content in (b"", b"PK", b"a,b\n1,2\n", b"\x00" * 100):
        path.write_bytes(content)
        with pytest.raises(WorkspaceFileError, match="不是工作區檔"):
            load_workspace(path)
    save_workspace(path, Workspace([Variable("a", 1)]))
    before = path.read_bytes()
    with pytest.raises(WorkspaceFileError, match="無法編碼"):
        save_workspace(path, Workspace([Variable("a", 1, note="\ud800")]))
    assert path.read_bytes() == before
    with pytest.raises(WorkspaceFileError, match="無法寫入"):
        save_workspace(tmp_path / "沒有" / "a.lcwork", Workspace())


# --- 模擬結果 ---


def simulate(blocks, links, step=0.01, stop=1, solver="rk4"):
    model = Model(load_library())
    ids = {n: model.add(f"labcontrol.{kind}", n, p) for n, (kind, p) in blocks.items()}
    for source, target, port in links:
        model.connect((ids[source], "y"), (ids[target], port))
    with Simulation(compile_model(model), step, solver) as sim:
        sim.run(stop)
    return sim.result


SOURCES = {
    "時鐘 1": ("sources.clock", {}),
    "2 倍": ("math.gain", {"gain": 2}),
    "常數": ("sources.constant", {"value": [[1, 2, 3], [4, 5, 6]]}),
    "門檻": ("sources.constant", {"value": 0.355}),
    "比較": ("logic.compare", {"operator": ">="}),
}
LINKS = [("時鐘 1", "2 倍", "u"), ("時鐘 1", "比較", "u1"), ("門檻", "比較", "u2")]


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_result_is_identical_point_by_point(tmp_path, solver):
    blocks = SOURCES | {
        "示波器": ("output.scope", {"inputs": 4}),
        "存": ("output.to_workspace", {"variable": "倍數"}),
    }
    order = ("時鐘 1", "2 倍", "常數", "比較")
    links = LINKS + [(n, "示波器", f"u{i}") for i, n in enumerate(order, 1)]
    links.append(("2 倍", "存", "u"))
    result = simulate(blocks, links, solver=solver)
    w = Workspace(result_variables(result))
    assert names(w) == ["示波器_時鐘_1", "示波器_2_倍", "示波器_常數", "示波器_比較", "倍數"]

    # 和解析值比對，不只和結果物件比對。
    t = w["示波器_時鐘_1"].values
    assert w["示波器_時鐘_1"].unit == "s"
    np.testing.assert_array_equal(w["倍數"].values, 2 * w["倍數"].time)
    np.testing.assert_array_equal(w["示波器_比較"].values, t >= 0.355)
    np.testing.assert_array_equal(
        w["示波器_常數"].values, np.broadcast_to([[1, 2, 3], [4, 5, 6]], (len(t), 2, 3))
    )
    if solver == "rk4":
        assert t.tolist() == [k / 100 for k in range(101)]

    save_workspace(tmp_path / "a.lcwork", w)
    loaded = load_workspace(tmp_path / "a.lcwork")
    series = [(r.time, s) for r in result.records for s in r.series]
    for v, (time, s) in zip(loaded, series, strict=True):
        assert (v.values.dtype, v.unit) == (s.values.dtype, s.unit)
        assert v.values.tobytes() == s.values.tobytes() and v.time.tobytes() == time.tobytes()


def test_temperature_and_enum_are_kept():
    """內建模組沒有這兩種輸出，外掛可以有，因此直接建立結果。"""
    time = np.array([0.0, 1.0])
    source = PortRef("b1", "y")
    series = (
        Series("爐溫", source, SignalKind.NUMBER, "K", ABSOLUTE, None, np.array([300.0, 301.0])),
        Series("溫差", source, SignalKind.NUMBER, "K", DIFFERENCE, None, np.array([0.0, 1.0])),
        Series("狀態", source, SignalKind.ENUM, None, None, MODE, np.array([0, -5])),
    )
    record = Record("b2", "S", Recording(10, "latest", 1), time, series, 0)
    furnace, difference, state = result_variables(Result((record,)))
    assert furnace.to("degC").values.tolist() == pytest.approx([26.85, 27.85], abs=1e-12)
    assert difference.temperature is DIFFERENCE
    assert state.enum == MODE and state.values.tolist() == [0, -5]


def test_names_are_unique_and_repeatable():
    blocks = SOURCES | {
        "A": ("output.scope", {"inputs": 2}),
        "Ａ": ("output.scope", {}),
        "3 號": ("output.scope", {}),
        "存": ("output.to_workspace", {"variable": "A_時鐘_1"}),
    }
    links = LINKS + [("時鐘 1", s, "u1") for s in ("A", "Ａ", "3 號")]
    links += [("時鐘 1", "A", "u2"), ("時鐘 1", "存", "u")]
    w = Workspace(result_variables(simulate(blocks, links, stop=0.1)))
    found = names(w)
    assert found == ["A_時鐘_1_2", "A_時鐘_1_3", "A_時鐘_1_4", "_3_號_時鐘_1", "A_時鐘_1"]
    assert "「存」" in w["A_時鐘_1"].note
    w.add(Variable("自己的", 1))
    w.add(*result_variables(simulate(blocks, links, stop=0.2)), replace=True)
    assert names(w) == [*found, "自己的"]
    assert w["A_時鐘_1"].time[-1] == 0.2


@pytest.mark.filterwarnings("ignore::labcontrol.engine.recording.RecordingLimitWarning")
@pytest.mark.parametrize(
    ("keep", "text", "start"),
    [("latest", "缺少最早的 41 筆", 0.82), ("first", "缺少後來的 41 筆", 0)],
)
def test_incomplete_record_says_so(keep, text, start):
    settings = {"variable": "x", "limit": 10, "every": 2, "keep": keep}
    blocks = SOURCES | {"存": ("output.to_workspace", settings)}
    (v,) = result_variables(simulate(blocks, [*LINKS, ("時鐘 1", "存", "u")]))
    assert text in v.note and "每 2 個取樣時刻一筆" in v.note
    assert len(v.time) == 10 and v.time[0] == start


def test_user_guide_example(tmp_path, monkeypatch, capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 工作區\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == section.split("```text\n")[1].split("```")[0]


@pytest.mark.parametrize(
    ("text", "name"),
    [("示波器_y", "示波器_y"), ("a➓b", "a_b"), ("㈱ 1", "株_1"), ("1", "_1"), ("class", "_class")],
)
def test_any_text_becomes_a_usable_name(text, name):
    assert usable_name(text) == name
    assert usable_name(text, {name, f"{name}_2"}) == f"{name}_3"


def test_every_character_gives_a_valid_name():
    for code in range(0x20000):
        name = usable_name(chr(code))
        assert Variable(name, 0).name == name
