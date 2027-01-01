"""元件規格庫：來源、單位、公差、使用者的元件，以及套用到模組。"""

import json
import math
import re
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from labcontrol import __version__, cli
from labcontrol.apps.diagram import place_missing
from labcontrol.apps.levels import group
from labcontrol.apps.partlibrary import (
    BUILTIN_FOLDER,
    Basis,
    PartError,
    PartLibrary,
    PartValue,
    Source,
    Tolerance,
    apply,
    compare,
    default_folder,
    describe,
    dump_part,
    limits,
    new_part,
    parse_part,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

ROOT = Path(__file__).parents[1]
LIBRARY = load_library()
SERVO, RESISTOR = "labcontrol.actuators.position_servo", "labcontrol.electrical.resistor"
SG90, AKIZUKI = "towerpro-sg90-4v8", "towerpro-sg90-akizuki"
SHEET = {"手冊": Source("資料手冊", "https://example.com/a.pdf", date(2027, 1, 1))}


@pytest.fixture
def parts(tmp_path):
    return PartLibrary(tmp_path / "元件", LIBRARY)


def spec_of(type_id, name):
    return next(p for p in LIBRARY.get(type_id).spec.params if p.name == name)


def servo_part(**values):
    values = values or {"max_speed": PartValue(Quantity(300, "deg/s"), source="手冊")}
    return new_part(LIBRARY, "我的舵機", SERVO, values, SHEET)


def edited(change, part_id=SG90):
    """內建規格檔的內容，經過 ``change`` 修改。"""
    data = json.loads((BUILTIN_FOLDER / f"{part_id}.lcpart").read_text(encoding="utf-8"))
    change(data)
    return json.dumps(data)


# --- 內建的元件 ---


def test_builtin_parts_all_load_and_fit_their_block(parts):
    assert parts.problems == ()
    assert len(parts.parts) == len(list(BUILTIN_FOLDER.glob("*.lcpart"))) >= 2
    for part in parts.parts:
        assert part.builtin
        for item in part.values.values():
            assert item.quote and part.sources[item.source].url.startswith("https://")
        assert all(s.checked <= date.today() for s in part.sources.values())
        model = Model(LIBRARY)
        block = model.add(part.type_id, "元件")
        apply(model, block, part)  # 參數之間的限制也須符合
        # app_version 是寫出檔案的版本，程式升級後不同；其餘須逐字相同。
        written, stored = dump_part(part), part.path.read_text(encoding="utf-8")
        version = re.search(r'"app_version": "[^"]+"', stored)[0]
        assert written.replace(f'"app_version": "{__version__}"', version) == stored


def test_sg90_values_match_the_datasheets_by_hand(parts):
    def si(part_id):
        part = parts.get(part_id)
        return {n: spec_of(SERVO, n).check(v.value) for n, v in part.values.items()}

    first, second = si(SG90), si(AKIZUKI)
    assert first["max_speed"] == pytest.approx(math.radians(60) / 0.1, rel=1e-12)
    assert second["max_speed"] == pytest.approx(math.radians(60) / 0.12, rel=1e-12)
    for values in (first, second):
        assert values["stall_torque"] == pytest.approx(1.8 * 9.80665 * 0.01, rel=1e-12)
        assert values["pulse_low"] == pytest.approx(0.5e-3)
        assert values["pulse_high"] == pytest.approx(2.4e-3)
        middle = (values["pulse_low"] + values["pulse_high"]) / 2
        assert middle == pytest.approx(1.45e-3)  # 資料手冊寫明的中間位置
    assert (first["dead_band"], second["dead_band"]) == pytest.approx((10e-6, 1e-6))
    assert first["period"] == pytest.approx(0.02)
    assert "period" not in second


def test_sg90_examples_use_the_same_values(parts):
    for name in ("sg90_position", "sg90_steps"):
        model = load_model(ROOT / "examples" / f"{name}.lcmodel", LIBRARY).model
        servo = next(n for n in model.nodes if n.type_id == SERVO)
        changed = {r.param.name for r in compare(model, servo.id, parts.get(SG90)) if r.changed}
        assert changed == {"stall_torque"}  # 範例沒有負載，因此沒有填寫


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d["params"]["max_speed"].update(source=None), "沒有來源"),
        (lambda d: d["params"]["max_speed"].update(source="別的"), "不在 sources"),
        (lambda d: d["params"]["max_speed"].update(quote=" "), "原文"),
        (lambda d: d["sources"]["akizuki"].update(url=""), "網址"),
        (lambda d: d["sources"]["akizuki"].update(url="file:///etc/a"), "網址"),
        (lambda d: d["sources"]["akizuki"].update(title=""), "標題"),
        (lambda d: d["sources"]["akizuki"].update(checked="2027-02-30"), "checked"),
        (lambda d: d["sources"]["akizuki"].update(checked="20270101"), "checked"),
        (lambda d: d["sources"]["akizuki"].pop("checked"), "缺少欄位"),
    ],
)
def test_builtin_part_without_a_source_is_rejected(change, reason, tmp_path):
    (tmp_path / "a.lcpart").write_text(edited(change), encoding="utf-8")
    library = PartLibrary(tmp_path / "使用者", LIBRARY, builtin=tmp_path)
    assert library.parts == ()
    (problem,) = library.problems
    assert reason in str(problem) and "a.lcpart" in str(problem)


# --- 檢查規格檔 ---


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d["params"]["max_speed"].update(value=600), "沒有寫明單位"),
        (lambda d: d["params"]["max_speed"]["value"].update(unit="V"), "不能換算"),
        (lambda d: d["params"]["max_speed"]["value"].update(unit="Hz"), "頻率"),
        (lambda d: d["params"]["max_speed"]["value"].update(value=-1), "超出範圍"),
        (lambda d: d["params"]["max_speed"]["value"].update(value="快"), "型別不符"),
        (lambda d: d["params"]["max_speed"].update(basis="猜測"), "basis"),
        (lambda d: d["params"]["max_speed"].update(extra=1), "不認識的欄位"),
        (lambda d: d["params"].update(speed=d["params"]["max_speed"]), "沒有參數「speed」"),
        (lambda d: d.update(params={}), "沒有任何參數"),
        (lambda d: d.update(type="labcontrol.none.none"), "找不到模組類型"),
        (lambda d: d.update(type_version=9), "第 9 版"),
        (lambda d: d.update(id="../a"), "識別碼"),
        (lambda d: d.update(name="a\nb"), "名稱"),
        (lambda d: d.update(format_version=99), "第 99 版"),
        (lambda d: d.update(format="labcontrol-model"), "規格檔"),
    ],
)
def test_wrong_files_explain_the_reason(change, reason):
    with pytest.raises(LabControlError, match=reason):
        parse_part(edited(change), LIBRARY)


def test_text_parameters_cannot_carry_code():
    code = {"code": PartValue("import os")}
    with pytest.raises(PartError, match="是文字"):
        new_part(LIBRARY, "程式", "labcontrol.custom.python_function", code)
    with pytest.raises(PartError, match="是文字"):
        servo_part(signs=PartValue("-"))


# --- 公差 ---


@pytest.mark.parametrize(
    ("value", "tolerance", "expected"),
    [
        (Quantity(4.7, "kohm"), Tolerance(5, 5), (4465, 4935)),
        (Quantity(1, "kohm"), Tolerance(100, 50, "ohm"), (900, 1050)),
        (Quantity(1, "kohm"), Tolerance(0, 0.1, "kohm"), (1000, 1100)),
        (Quantity(1, "kohm"), None, None),
    ],
)
def test_tolerance_limits_match_hand_calculation(value, tolerance, expected):
    item = PartValue(value, Basis.NOMINAL, tolerance=tolerance)
    found = limits(spec_of(RESISTOR, "resistance"), item)
    assert found == (expected if expected is None else pytest.approx(expected, rel=1e-12))


def test_percent_of_a_negative_value_keeps_the_order():
    item = PartValue(Quantity(-90, "deg"), tolerance=Tolerance(10, 20))
    low, high = limits(spec_of(SERVO, "angle_low"), item)
    assert (low, high) == pytest.approx((math.radians(-99), math.radians(-72)))


def test_temperature_tolerance_is_a_difference():
    param = spec_of("labcontrol.thermal.capacity", "initial_temperature")
    for unit in ("K", "delta_degC", "degC"):
        item = PartValue(Quantity(25, "degC"), tolerance=Tolerance(2, 3, unit))
        assert limits(param, item) == pytest.approx((296.15, 301.15))
    item = PartValue(Quantity(25, "degC"), tolerance=Tolerance(1.8, 1.8, "delta_degF"))
    assert limits(param, item) == pytest.approx((297.15, 299.15))
    for value in (Quantity(25, "degC"), Quantity(300, "K")):
        with pytest.raises(PartError, match="不能用 %"):
            limits(param, PartValue(value, tolerance=Tolerance(1, 1)))


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (PartValue(Quantity(1, "ohm"), tolerance=Tolerance(-1, 1)), "負數"),
        (PartValue(Quantity(1, "ohm"), tolerance=Tolerance(math.nan, 1)), "負數"),
        (PartValue(Quantity(1, "ohm"), tolerance=Tolerance(1, -1)), "負數"),
        (PartValue(Quantity(1, "ohm"), tolerance=Tolerance(200, 1)), "超出範圍"),
        (PartValue(Quantity(1, "ohm"), tolerance=Tolerance(1, 1, "V")), "單位有誤"),
        (PartValue(Quantity(1, "ohm"), Basis.MAXIMUM, tolerance=Tolerance(1, 1)), "保證的最大值"),
    ],
)
def test_wrong_tolerances_are_rejected(item, reason):
    with pytest.raises(PartError, match=reason):
        new_part(LIBRARY, "電阻", RESISTOR, {"resistance": item})


def test_tolerance_only_applies_to_a_single_number():
    item = PartValue([1.0, 2.0], tolerance=Tolerance(1, 1))
    with pytest.raises(PartError, match="單一的數值"):
        new_part(
            LIBRARY, "濾波器", "labcontrol.continuous.transfer_function", {"denominator": item}
        )


# --- 使用者的元件 ---


def test_user_part_round_trip(parts):
    values = {
        "resistance": PartValue(
            Quantity(4.7, "kohm"),
            Basis.NOMINAL,
            "手冊",
            Tolerance(5, 4, "%"),
            "25 °C",
            "4.7 kΩ ±5 %",
            "備註",
        )
    }
    extra = {"manufacturer": "甲", "description": "第一行\n第二行"}
    part = new_part(LIBRARY, "電阻", RESISTOR, values, SHEET, **extra)
    saved = parts.add(part)
    assert replace(saved, path=None) == part and not saved.builtin
    again = PartLibrary(parts.folder, LIBRARY)
    assert again.problems == () and again.get(part.id) == saved
    assert dump_part(saved) == saved.path.read_text(encoding="utf-8")


def test_user_part_may_lack_a_source_but_says_so(parts):
    part = new_part(
        LIBRARY, "自己量的", SERVO, {"dead_band": PartValue(Quantity(8, "us"), Basis.MAXIMUM)}
    )
    text = describe(parts.add(part), LIBRARY)
    assert "死區：8 us（保證的最大值，沒有來源）" in text
    assert "速度上限：沒有資料" in text


def test_adding_never_replaces(parts):
    part = parts.add(servo_part())
    with pytest.raises(PartError, match="已經有這個元件"):
        parts.add(part)
    with pytest.raises(PartError, match="已經有「我的舵機」"):
        parts.add(servo_part())
    other = replace(servo_part(), name="另一個")
    (parts.folder / f"{other.id}.lcpart").write_text("保留", encoding="utf-8")
    with pytest.raises(PartError, match="檔案已經存在"):
        parts.add(other)
    assert (parts.folder / f"{other.id}.lcpart").read_text(encoding="utf-8") == "保留"


def test_user_file_cannot_replace_a_builtin_part(parts):
    parts.folder.mkdir()
    fake = edited(lambda d: d["params"]["max_speed"]["value"].update(value=1))
    (parts.folder / "a.lcpart").write_text(fake, encoding="utf-8")
    (parts.folder / "b.lcpart").write_text("{", encoding="utf-8")
    parts.reload()
    assert parts.get(SG90).builtin and parts.get(SG90).values["max_speed"].value.value == 600
    same, broken = map(str, parts.problems)
    assert "識別碼相同" in same and "b.lcpart" in broken


def test_folder_that_cannot_be_used(tmp_path, monkeypatch):
    (tmp_path / "檔案").write_text("")
    library = PartLibrary(tmp_path / "檔案", LIBRARY)
    assert len(library.problems) == 1 and library.get(SG90)
    with pytest.raises(PartError, match="無法建立"):
        library.add(servo_part())
    monkeypatch.setenv("LABCONTROL_PARTS", str(tmp_path / "共用"))
    assert default_folder() == tmp_path / "共用"


def test_copy_of_a_builtin_part_becomes_a_user_part(parts):
    source = parts.get(SG90)
    values = {"dead_band": PartValue(Quantity(8, "us"))}  # 自行量測，沒有來源
    copy = parts.add(replace(source, id="mine", name="A 量測過的", values=values))
    assert not copy.builtin and copy.path.parent == parts.folder
    parts.reload()
    assert [p.id for p in parts.parts] == ["mine", SG90, AKIZUKI]  # 依名稱，不是讀取的順序


def test_search(parts):
    mine = parts.add(servo_part())
    assert {p.id for p in parts.search("TOWERpro")} == {SG90, AKIZUKI}
    names = {p.id for p in parts.parts}
    assert {p.id for p in parts.search()} == names == {SG90, AKIZUKI, mine.id}
    assert {p.id for p in parts.search("ＳＧ90 towerpro")} == {SG90, AKIZUKI}
    assert {p.id for p in parts.search("sg90 秋月")} == {AKIZUKI}
    assert {p.id for p in parts.search("位置伺服")} == names
    assert parts.search("sg90", RESISTOR) == () == parts.search("不存在")


# --- 套用 ---


def servo_model(**params):
    model = Model(LIBRARY)
    pulse = model.add("labcontrol.sources.constant", "脈寬", {"value": Quantity(2400, "us")})
    servo = model.add(SERVO, "舵機", params)
    scope = model.add("labcontrol.output.scope", "紀錄")
    model.connect((pulse, "y"), (servo, "u"))
    model.connect((servo, "y"), (scope, "u1"))
    return model, servo


def test_apply_changes_only_the_listed_parameters(parts):
    start = {"initial_angle": 0.2, "period": Quantity(15, "ms"), "signs": ""}
    model, servo = servo_model(**start)
    before, links = dict(model.node(servo).params), model.connections
    part = parts.get(AKIZUKI)
    rows = apply(model, servo, part)
    after = dict(model.node(servo).params)
    assert {k: v for k, v in after.items() if k not in part.values} == before
    assert {k: after[k] for k in part.values} == {k: v.value for k, v in part.values.items()}
    # 角度的上下限和預設值相同，不算改變，但仍寫入模型
    assert {r.param.name for r in rows if r.changed} == set(part.values) - {"lower", "upper"}
    assert {r.param.name for r in rows if r.item is None} == {
        *("period", "offset", "initial_angle", "signs")
    }
    assert model.connections == links and model.node(servo).name == "舵機"
    text = dump_model(model)
    assert not any(r.changed for r in apply(model, servo, part))
    assert dump_model(model) == text


def test_same_value_in_another_unit_keeps_the_writing_in_the_model(parts):
    model, servo = servo_model(period=0.02, max_speed=10.0, dead_band=Quantity(0.01, "ms"))
    rows = {r.param.name: r for r in compare(model, servo, parts.get(SG90))}
    assert not rows["period"].changed and rows["period"].current_text == "20 ms（0.02 s）"
    assert not rows["dead_band"].changed  # 10 µs，換算有捨入誤差
    assert rows["max_speed"].changed
    assert rows["max_speed"].current_text == "572.958 deg/s（10 rad/s）"  # 10 × 180/π
    assert rows["offset"].current_text == "0 s"
    other, fast = servo_model(max_speed=Quantity(100, "rpm"))
    rows = {r.param.name: r for r in compare(other, fast, parts.get(SG90))}
    assert rows["max_speed"].current_text == "600 deg/s（100 rpm）"
    assert not rows["max_speed"].changed
    apply(model, servo, parts.get(SG90))
    params = model.node(servo).params
    assert params["period"] == 0.02 and params["dead_band"] == Quantity(0.01, "ms")
    assert params["max_speed"] == Quantity(600, "deg/s")


def test_part_replaces_a_value_the_model_cannot_use(parts):
    model, servo = servo_model(max_speed=Quantity(600, "deg/s"))
    data = json.loads(dump_model(model))
    (block,) = [b for b in data["blocks"] if b["type"] == SERVO]
    block["params"]["max_speed"] = {"value": -1, "unit": "deg/s"}
    broken = parse_model(json.dumps(data), LIBRARY).model
    assert broken.node(servo).problem is not None
    rows = {r.param.name: r for r in compare(broken, servo, parts.get(SG90))}
    assert rows["max_speed"].changed and rows["max_speed"].current_text == "-1 deg/s"
    apply(broken, servo, parts.get(SG90))
    assert broken.node(servo).problem is None
    assert broken.node(servo).params["max_speed"] == Quantity(600, "deg/s")


def test_applied_part_moves_at_the_datasheet_speed(parts):
    # 0 s 讀取脈寬，由 0° 轉到 90°：90 / 500 = 0.18 s；4.8 V 的版本是 0.15 s。
    for part_id, speed in ((AKIZUKI, 500), (SG90, 600)):
        model, servo = servo_model()
        apply(model, servo, parts.get(part_id))
        with Simulation(compile_model(model), step="0.01") as simulation:
            simulation.run("0.25")
        record = simulation.result["紀錄"]
        for t, y in zip(record.time, record.series[0].values, strict=True):
            assert math.degrees(y) == pytest.approx(min(speed * t, 90), abs=1e-9)


def test_apply_inside_a_subsystem(parts):
    model, servo = servo_model()
    place_missing(model)
    outer = group(model, [servo])
    path = next(p for p, _, n in model.walk() if n.type_id == SERVO)
    assert path != servo and path.startswith(outer)
    apply(model, path, parts.get(SG90))
    assert model.find(path).params["max_speed"] == Quantity(600, "deg/s")
    assert model.check().ok


def test_failed_apply_leaves_the_model_unchanged(parts):
    model, servo = servo_model(pulse_high=Quantity(3, "ms"))
    text = dump_model(model)
    wrong = servo_part(
        pulse_low=PartValue(Quantity(4, "ms")), max_speed=PartValue(Quantity(1, "rad/s"))
    )
    with pytest.raises(LabControlError, match="短脈寬"):
        apply(model, servo, wrong)
    scope = next(n.id for n in model.nodes if n.name == "紀錄")
    with pytest.raises(PartError, match="不能套用"):
        apply(model, scope, parts.get(SG90))
    assert dump_model(model) == text


# --- 命令列與安裝 ---


def test_command_line(parts, capsys):
    assert cli.main(["parts", "sg90", "--folder", str(parts.folder)]) == 0
    out = capsys.readouterr().out
    assert SG90 in out and "共 2 個元件" in out
    assert cli.main(["parts", AKIZUKI, "--detail", "--folder", str(parts.folder)]) == 0
    out = capsys.readouterr().out
    assert "更新週期：沒有資料" in out and "0.12 s/60 degree" in out and "2027-01-01 查閱" in out
    parts.folder.mkdir()
    (parts.folder / "x.lcpart").write_text("{", encoding="utf-8")
    assert cli.main(["parts", "--folder", str(parts.folder)]) == 1
    assert "[無法使用]" in capsys.readouterr().out


def test_builtin_parts_are_listed_in_the_package_data():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["setuptools"]["package-data"] == {"labcontrol.apps": ["parts/*.lcpart"]}


def test_guide_example_prints_what_it_says(tmp_path, monkeypatch, capsys):
    text = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    section = text.split("\n## 元件規格庫\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    expected = section.split("```text\n")[1].split("```")[0]
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == expected
