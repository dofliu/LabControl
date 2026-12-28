"""工作區中的線性系統：存檔、改名、主控台，以及輸入時的文字與整理出的表格。"""

import io
import json
import math
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from labcontrol.analysis.console import Console, Finished
from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import (
    Form,
    LinearSystem,
    LinearSystemError,
    from_parts,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.analysis.workspace import Variable, Workspace, WorkspaceError
from labcontrol.analysis.workspacefile import (
    WorkspaceFileError,
    dump_workspace,
    load_workspace,
    parse_workspace,
    save_workspace,
)
from labcontrol.apps.system_tool import (
    TITLES,
    SystemSettings,
    analyse,
    build,
    pair_text,
    program,
    same_content,
    settings_of,
    summary,
)
from labcontrol.core.errors import LabControlError

DATA = Path(__file__).parent / "data" / "workspaces"
ARRAYS = ("a", "b", "c", "d", "numerator", "denominator")


def same_bits(x, y):
    if x is None or y is None:
        assert x is y
        return
    assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes())
    assert not y.flags.writeable


def same_system(one: LinearSystem, other: LinearSystem):
    """逐位元相同，包含直接指定的零點、極點與倍率。"""
    assert (one.sample_time, one.form, one._lead) == (other.sample_time, other.form, other._lead)
    for name in ARRAYS:
        same_bits(getattr(one, name), getattr(other, name))
    assert (one._roots is None) == (other._roots is None)
    for x, y in zip(one._roots or (), other._roots or (), strict=True):
        same_bits(x, y)


def every_form():
    """各種寫法，以及由計算得到而不能由建立的函式還原的系統。已用於 v2.lcwork，不可修改。"""
    motor = transfer_function([0.1], [0.003, 0.7, 1 / 3])
    poles = [-0.1 + 1 / 3 * 1j, -0.1 - 1 / 3 * 1j, -7]
    return [
        NamedSystem("轉移函數", motor, '第一行\n"引號" 🙂'),
        NamedSystem("零點極點", zero_pole_gain([-0.3], poles, 1 / 7)),
        Variable("夾在中間", [0.1, 0.2], "V", [0.0, 1.0]),
        NamedSystem("離散", transfer_function([0.0, 0.1, -0.0], [1, -0.9, 0.2], 0.01)),
        NamedSystem(
            "多輸入",
            state_space(
                np.asfortranarray([[0, 1], [-2, -0.1]]), np.eye(2), [[1, 0.5]], [[0, -0.0]], 0.1
            ),
        ),
        NamedSystem("只有倍率", transfer_function([5], [2])),
        NamedSystem("沒有極點", zero_pole_gain([], [], -2.5)),
    ]


def test_every_form_is_identical_after_saving(tmp_path):
    items = every_form()
    items.append(NamedSystem("換算後", discretize(zero_pole_gain([-1], [-2, -3], 4), 0.1).system))
    path = tmp_path / "系統.lcwork"
    save_workspace(path, Workspace(items))
    loaded = load_workspace(path)
    assert [v.name for v in loaded] == [v.name for v in items]
    assert [v.name for v in loaded.variables] == ["夾在中間"]
    assert len(loaded.systems) == len(items) - 1
    for a, b in zip(items, loaded, strict=True):
        assert (type(a), a.note) == (type(b), b.note)
        if isinstance(a, NamedSystem):
            same_system(a.system, b.system)
            assert a.system.stability is b.system.stability
    assert dump_workspace(loaded) == path.read_bytes()


def test_computed_roots_without_polynomials_are_kept():
    plain = state_space([[-1, 0], [1, -2]], [1, 0], [0, 1])
    roots = (np.array([], complex), np.array([-2, -1], complex))
    system = replace(plain, _roots=roots, _lead=1.0)
    assert system.form is Form.ROOTS and system.as_roots()[2] == 1.0
    (back,) = parse_workspace(dump_workspace(Workspace([NamedSystem("G", system)])))
    same_bits(system.a, back.system.a)
    assert back.system.numerator is None and back.system._lead == 1.0
    assert back.system.poles.tolist() == [-2, -1]


def test_second_version_can_always_be_opened():
    """已提交的檔案不可修改。"""
    loaded = tuple(load_workspace(DATA / "v2.lcwork"))
    for a, b in zip(every_form(), loaded, strict=True):
        assert (a.name, a.note) == (b.name, b.note)
        if isinstance(a, NamedSystem):
            same_system(a.system, b.system)
        else:
            same_bits(a.values, b.values)


def changed(change):
    items = [NamedSystem("G", zero_pole_gain([-1], [-2, -3], 4, 0.1))]
    data = dump_workspace(Workspace(items))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    document = json.loads(entries.pop("workspace.json"))
    change(document["items"][0])
    used = set(document["items"][0].get("arrays", {}).values())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("workspace.json", json.dumps(document))
        for name, content in entries.items():
            if int(name.split(".")[0]) in used:
                z.writestr(name, content)
    return out.getvalue()


def swap(first, second):
    def change(item):
        arrays = item["arrays"]
        arrays[first], arrays[second] = arrays[second], arrays[first]

    return change


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda i: i.update(kind="圖"), "欄位「note」|不認識|kind"),
        (lambda i: i.update(name="1"), "不能當成變數名稱"),
        (lambda i: i.update(sample_time=0), "取樣週期"),
        (lambda i: i.update(sample_time="快"), "欄位「sample_time」"),
        (lambda i: i.pop("note"), "缺少欄位「note」"),
        (lambda i: i["arrays"].pop("a"), "不完整"),
        (lambda i: i["arrays"].pop("poles"), "不完整"),
        (lambda i: i["arrays"].update(x=0), "不認識"),
        (lambda i: i["arrays"].update(a=True), "欄位「a」"),
        (lambda i: i["arrays"].update(a=99), "不相符"),
        (swap("a", "b"), "「a」型別或大小|「b」型別或大小"),
        (swap("zeros", "poles"), "「zeros」型別或大小|「poles」型別或大小"),
        (swap("numerator", "poles"), "型別或大小"),
        (swap("d", "denominator"), "型別或大小"),
    ],
)
def test_wrong_system_in_a_file_is_explained(change, reason):
    with pytest.raises(WorkspaceFileError, match=reason) as caught:
        parse_workspace(changed(change))
    assert caught.value.fix


def test_unknown_kind_of_item_is_refused():
    """之後的版本增加新的種類時，不可當成變數讀取。"""
    with zipfile.ZipFile(io.BytesIO(dump_workspace(Workspace([Variable("a", 1.0)])))) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in entries.items():
            z.writestr(name, content.replace(b'"variable"', b'"picture"'))
    with pytest.raises(WorkspaceFileError, match="欄位「kind」"):
        parse_workspace(out.getvalue())


def test_unchanged_copy_is_accepted():
    (item,) = parse_workspace(changed(lambda i: None))
    assert item.system.sample_time == 0.1


def test_parts_must_be_consistent():
    parts = transfer_function([1], [1, 2]).parts
    for name, value in (
        ("a", np.array([[np.nan]])),
        ("denominator", np.array([0.0, 2.0])),
        ("numerator", np.zeros(3)),
        ("d", np.zeros((0, 1))),
    ):
        with pytest.raises(LinearSystemError, match="型別或大小"):
            from_parts(parts | {name: value})
    wide = state_space([[-1]], [[1, 2]], [1]).parts
    ends = {"numerator": np.ones(1), "denominator": np.ones(2)}
    with pytest.raises(LinearSystemError, match="個數"):
        from_parts(wide | ends)


# --- 工作區 ---


def test_systems_and_variables_share_names():
    system = NamedSystem("G", transfer_function([1], [1, 1]))
    space = Workspace([Variable("x", 1), system])
    assert space["G"] is system and len(space) == 2
    with pytest.raises(WorkspaceError, match="已經有變數「G」"):
        space.add(Variable("G", 2))
    with pytest.raises(WorkspaceError, match="已經有變數「x」"):
        space.rename("G", "x")
    space.rename("G", "Ｐ")  # 全形，和變數的規則相同
    assert space["P"].system is system.system
    space.remove("P")
    assert not space.systems and len(space.variables) == 1


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [(("1", None), "不能當成"), (("G", 5), "不是線性系統"), (("G", None, 3), "說明不是文字")],
)
def test_bad_named_systems(arguments, reason):
    name, system, *note = arguments
    system = transfer_function([1], [1, 1]) if system is None else system
    with pytest.raises(WorkspaceError, match=reason):
        NamedSystem(name, system, *note)


def test_descriptions():
    texts = [v.describe() for v in every_form() if isinstance(v, NamedSystem)]
    assert texts == [
        "連續系統，轉移函數，2 階",
        "連續系統，零點與極點，3 階",
        "離散系統（0.01 s），轉移函數，2 階",
        "離散系統（0.1 s），狀態空間，2 階，2 個輸入、1 個輸出",
        "連續系統，轉移函數，0 階",
        "連續系統，零點與極點，0 階",
    ]


# --- 主控台 ---


def finish(console):
    text = ""
    while True:
        for event in console.take(30):
            if isinstance(event, Finished):
                assert event.failure is None, event.failure
                return event, text
            text += getattr(event, "text", "")


def test_console_uses_the_system_directly():
    """在主控台中直接交給分析的函式，結果送回後逐位元相同。"""
    console = Console()
    try:
        item = every_form()[1]
        console.send([item, Variable("k", 2.0)])
        finish(console)
        console.run(
            "from labcontrol.analysis.interconnection import feedback\n"
            "T = feedback(零點極點)\nprint(零點極點.steady_gain[0, 0], T.stability.value)"
        )
        event, text = finish(console)
        # 倍率 / (各極點的大小相乘)，再乘以零點：手算的穩態增益
        assert float(text.split()[0]) == pytest.approx(1 / 7 * 0.3 / ((0.01 + 1 / 9) * 7))
        assert text.split()[1] == "穩定"
        kinds = {n.name: n.kind for n in event.names}
        assert kinds["零點極點"] == item.describe()
        console.fetch(["零點極點", "T", "k"])
        event, _ = finish(console)
        same_system(item.system, event.variables[0].system)
        assert event.variables[1].describe().startswith("連續系統，狀態空間，3 階")
        assert isinstance(event.variables[2], Variable)
    finally:
        console.close()


def test_console_starts_without_loading_the_systems():
    """載入 ``scipy.linalg`` 會使啟動的時間加倍，因此有系統時才載入。"""
    code = "import sys, labcontrol.analysis.console_worker; print('scipy' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


# --- 輸入的文字 ---


@pytest.mark.parametrize("item", [v for v in every_form() if isinstance(v, NamedSystem)])
def test_text_restores_every_bit(item):
    settings = settings_of(item)
    again = build(settings)
    same_system(item.system, again)
    space = {}
    exec(program(settings), space)  # 名稱由這裡決定，不是來自檔案
    same_system(item.system, space[item.name])


def test_known_system_is_reused():
    item = every_form()[0]
    before = settings_of(item)
    after = replace(before, name="P", note="新的")
    assert same_content(before, after) and not same_content(before, replace(after, denominator="1"))
    (result,) = analyse(after, item.system).variables
    assert result.system is item.system and (result.name, result.note) == ("P", "新的")


BLANK = SystemSettings()
P, Z, M = Form.POLYNOMIALS, Form.ROOTS, Form.MATRICES


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({}, "還沒有填寫分子"),
        ({"numerator": "1"}, "還沒有填寫分母"),
        ({"numerator": "1", "denominator": "1 x"}, "分母：第 1 行第 2 個「x」不是數字"),
        ({"numerator": "1 2 3", "denominator": "1 2"}, "分子是 2 次，高於分母的 1 次"),
        ({"numerator": "1j", "denominator": "1 2"}, "分子 不是實數"),
        ({"form": Z, "poles": "-1+2j"}, "沒有對應的共軛複數"),
        ({"form": Z, "poles": "-1", "gain": ""}, "還沒有填寫倍率"),
        ({"form": Z, "poles": "-1", "gain": "1 2"}, "倍率不是一個實數"),
        ({"form": Z, "poles": "-1", "gain": "1j"}, "倍率不是一個實數"),
        ({"form": M}, "還沒有填寫A"),
        ({"form": M, "a": "0 1\n-2 -3", "b": "0 1", "c": "1 0"}, "B 是1×2 的矩陣，應為2×"),
        ({"numerator": "1", "denominator": "1 2", "discrete": True}, "還沒有填寫取樣週期"),
        (
            {"numerator": "1", "denominator": "1 2", "discrete": True, "sample_time": "-1"},
            "取樣週期 -1 秒",
        ),
        ({"numerator": "1", "denominator": "1 2", "name": "a b"}, "不能當成變數名稱"),
    ],
)
def test_wrong_text_is_explained(fields, reason):
    with pytest.raises(LabControlError, match=reason) as caught:
        analyse(replace(BLANK, **fields))
    assert caught.value.fix


def test_zero_feedthrough_fits_any_size():
    settings = SystemSettings(form=M, a="-1", b="1 2", c="1\n3\n5", d="")
    assert build(settings).d.tolist() == [[0, 0]] * 3
    with pytest.raises(LinearSystemError, match="D 是"):  # 不是 0 時大小必須相同
        build(SystemSettings(form=M, a="-1", b="1 2", c="1\n3\n5", d="1"))


# --- 表格與圖 ---


def table(system):
    found = summary(system)
    assert found.titles == TITLES
    return found.rows


def test_continuous_table_matches_hand_calculation():
    """2 / (s² + 2 s + 5)：自然頻率是 5 的平方根，阻尼比是它的倒數。"""
    assert table(transfer_function([2], [1, 2, 5])) == (
        ("整個系統", "", "", "", "", "穩定"),
        ("穩態增益", "0.4", "", "", "", ""),
        ("極點", "-1 ± 2j", "2.23607", "0.447214", "1", "穩定"),
    )


def test_discrete_table_matches_hand_calculation():
    """0.5 (z + 0.5) / ((z - 0.8) (z - 0.5))，取樣週期 0.1 秒。"""
    rows = table(zero_pole_gain([-0.5], [0.8, 0.5], 0.5, 0.1))
    assert rows[1][1] == "7.5"
    slow = -0.1 / math.log(0.8)
    assert rows[3] == ("極點", "0.8", f"{1 / slow:.6g}", "1", f"{slow:.6g}", "穩定")
    assert rows[4][:2] == ("零點", "-0.5")
    pair = table(transfer_function([1, 0, 4], [1, 6, 11, 6]))  # 共軛的一對只列一次
    assert [r[1] for r in pair if r[0] == "零點"] == ["± 2j"]
    assert [r[1] for r in pair if r[0] == "極點"] == ["-3", "-2", "-1"]


def test_special_cases_in_the_table():
    double = table(transfer_function([1], [1, 0, 0]))
    assert double[0][5] == "臨界" and double[1][1] == "∞"
    assert double[2] == ("極點（重複 2 次）", "0", "0", "—", "∞", "臨界")
    assert table(transfer_function([-1], [1, 0]))[1][1] == "-∞"
    growing = table(transfer_function([1], [1, -2]))
    assert growing[1][1:] == ("-0.5", "", "", "", "不穩定，輸出不會停在這個值")
    assert growing[2][4:] == ("—", "不穩定")
    wide = table(state_space([[-1]], [[1, 2]], [[1], [3]]))
    assert [(r[1], r[5]) for r in wide[1:5]] == [
        ("1", "輸入 1 到輸出 1"),
        ("2", "輸入 2 到輸出 1"),
        ("3", "輸入 1 到輸出 2"),
        ("6", "輸入 2 到輸出 2"),
    ]
    many = summary(state_space([[-1]], np.ones((1, 6)), np.ones((6, 1))))
    assert not any(r[0] == "穩態增益" for r in many.rows) and "36 組" in many.notes[-1]
    assert summary(transfer_function([5], [2])).charts == ()
    assert [pair_text(x) for x in (2j, -0.0, 1 - 3j)] == ["± 2j", "0", "1 ± 3j"]


def test_chart_shows_every_root_and_the_boundary():
    system = zero_pole_gain([-1, 3], [-2 + 5j, -2 - 5j, 1], 2)
    (chart,) = summary(system).charts
    poles, zeros, axis = chart.traces
    assert poles.cross and not zeros.cross and poles.marks and zeros.marks
    assert sorted(poles.x + 1j * poles.y, key=lambda p: p.imag) == [-2 - 5j, 1, -2 + 5j]
    assert zeros.x.tolist() == [-1, 3] and chart.x_label == "實部 (rad/s)"
    assert axis.x.tolist() == [0, 0] and axis.y.tolist() == [-6, 6]
    (chart,) = summary(transfer_function([1], [1, -0.5], 0.1)).charts
    upper, lower = chart.traces[1:]
    assert lower.joined and np.allclose(upper.x**2 + upper.y**2, 1)
    assert (upper.y >= 0).all() and (lower.y <= 0).all() and (np.diff(upper.x) > 0).all()
    assert chart.x_label == "實部"
