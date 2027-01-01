"""參數掃描與公差分析的介面：以滑鼠與鍵盤操作，和手算、核心的結果比對，程式在主控台得到相同的結果。"""

import math
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit
from test_linearize_gui import place
from test_linearize_gui import write as write_cell
from test_main_window import custom, errors, save, window  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled
from test_table_gui import during
from test_time_response_gui import in_console

from labcontrol.apps.partlibrary import Tolerance
from labcontrol.apps.sweep import (
    Measure,
    Metric,
    Parameter,
    SweepError,
    Trace,
    grid,
    run_sweep,
)
from labcontrol.apps.sweep_tool import (
    MOST_CURVES,
    MOST_ROWS,
    Kind,
    MetricEntry,
    StudySettings,
    StudySource,
    _histogram,
    _reading_text,
    analyse,
    check,
    program,
    read_metric,
    read_tolerance,
    read_values,
    tolerance_range,
    usual_unit,
)
from labcontrol.apps.tolerance import Distribution, Toleranced, run_sampling
from labcontrol.apps.workbench import SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model, save_model
from labcontrol.core.units import Quantity, Temperature
from labcontrol.gui.sweep_dialog import ParamEntry, StudyDialog, StudyEntries

VALUES, TOLERANCE, UNIT = 2, 3, 4
SIGNAL, MEASURE, COMMAND, RESULT_UNIT, LOW, HIGH, START, STOP, REMOVE = range(9)
LIBRARY = load_library()
SETTINGS = SimulationSettings(solver="rk4", step="0.0005", stop_time="1")
RPM = 60 / (2 * math.pi)


def motor_model():
    """12 V、2 Ω、0.05 N·m/A 的馬達帶動 0.05 N·m；識別碼依序是 b1 到 b4。"""
    model = Model(LIBRARY)
    supply = model.add("labcontrol.sources.constant", "電源", {"value": Quantity(12, "V")})
    load = model.add("labcontrol.sources.constant", "負載", {"value": Quantity(0.05, "N*m")})
    motor = model.add("labcontrol.motors.dc_motor", "馬達", {"resistance": Quantity(2, "ohm")})
    scope = model.add("labcontrol.output.scope", "示波器", {"inputs": 2})
    model.connect((supply, "y"), (motor, "v"))
    model.connect((load, "y"), (motor, "t1"))
    model.connect((motor, "w"), (scope, "u1"))
    model.connect((motor, "i"), (scope, "u2"))
    return model


SUPPLY, LOAD = Parameter("b1", "value"), Parameter("b2", "value")
OHMS, CONSTANT = Parameter("b3", "resistance"), Parameter("b3", "constant")
SPEED, CURRENT = Trace("b4", "馬達：角速度"), Trace("b4", "馬達：電流")
FINAL = Metric(Measure.FINAL, SPEED, "rpm", minimum=1900)


def final_rpm(volt=12.0, ohm=2.0, torque=0.05, k=0.05):
    return (volt - ohm * torque / k) / k * RPM


def source_model(type_id, params=None):
    """一個訊號源接到示波器。"""
    model = Model(LIBRARY)
    source = model.add(f"labcontrol.{type_id}", "來源", params)
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (scope, "u1"))
    return model


def source_of(model=None, settings=SETTINGS, title="模型", **options):
    return StudySource(motor_model() if model is None else model, settings, title, **options)


def sweep(source, columns, *metrics, **options):
    return analyse(source, StudySettings(Kind.SWEEP, metrics, tuple(columns)), **options)


@pytest.fixture
def opened(qtbot):
    def make(source=None, entries=None):
        dialog = StudyDialog(source or source_of(), entries)
        qtbot.addWidget(dialog)
        dialog.show()
        return dialog

    return make


def write(qtbot, dialog, table, name, column, text):
    """接著填寫同一格時，先等前一個編輯欄消失。"""
    qtbot.waitUntil(lambda: table.viewport().findChild(QLineEdit) is None)
    write_cell(qtbot, dialog, table, name, column, text)


def write_metric(qtbot, dialog, row, column, text):
    table = dialog.metrics
    qtbot.waitUntil(lambda: table.viewport().findChild(QLineEdit) is None)
    item = table.item(row, column)
    table.scrollToItem(item)
    where = table.visualItemRect(item).center()
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=where)
    editor = table.viewport().findChild(QLineEdit)
    editor.selectAll()
    editor.insert(text)
    QTest.keyClick(editor, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: table.item(row, column).text() == text)


def run(qtbot, dialog):
    assert dialog.run_button.isEnabled(), dialog.message.text()
    click(qtbot, dialog.run_button)
    settled(qtbot, dialog)


# --- 完整的流程 ---


def test_sweep_from_the_diagram_to_the_console(qtbot, window, errors, tmp_path):  # noqa: F811
    """掃描馬達的電阻與負載，找出轉速足夠且啟動電流不超過 5 A 的組合。"""
    path = tmp_path / "馬達.lcmodel"
    save_model(path, motor_model(), SETTINGS)
    assert window.open_file(path)
    window.show_workspace()
    space = window._workspace

    def act(dialog):
        assert "馬達" in dialog.windowTitle()
        assert "還沒有選擇要改變的參數" in dialog.message.text()
        assert not (dialog.run_button.isEnabled() or dialog.add_button.isEnabled())
        write(qtbot, dialog, dialog.params, "馬達：電樞電阻", VALUES, "0 到 4，共 3 個")
        write(qtbot, dialog, dialog.params, "負載：數值", VALUES, "20 50")
        write(qtbot, dialog, dialog.params, "負載：數值", UNIT, "mN*m")
        write_metric(qtbot, dialog, 0, RESULT_UNIT, "rpm")
        write_metric(qtbot, dialog, 0, LOW, "1900")
        click(qtbot, dialog.add_metric)
        choose(qtbot, dialog.metrics.cellWidget(1, SIGNAL), "馬達：電流")
        choose(qtbot, dialog.metrics.cellWidget(1, MEASURE), "最大值")
        assert dialog.metrics.item(1, RESULT_UNIT).text() == "A"  # 跟著訊號改變
        write_metric(qtbot, dialog, 1, HIGH, "5")
        assert dialog.progress.maximum() == 6 and dialog.progress.value() == 0
        assert "需要模擬 6 次" in dialog.message.text() and not dialog.add_button.isEnabled()
        run(qtbot, dialog)
        assert dialog.progress.value() == dialog.progress.maximum() == 6
        found = rows(dialog)
        assert [row[1] for row in found] == ["失敗", "不符合", "符合", "失敗", "不符合", "不符合"]
        assert [row[2:4] for row in found[:3]] == [["20", "0"], ["20", "2"], ["20", "4"]]
        assert "超出範圍" in found[0][-1] and found[0][4:6] == ["—", "—"]
        for row, (ohm, torque) in zip((1, 2, 4, 5), grid([2, 4], [0.02, 0.05]), strict=True):
            row = {1: 1, 2: 4, 4: 2, 5: 5}[row]  # 表格以電阻變化最快
            assert float(found[row][4]) == pytest.approx(final_rpm(12, ohm, torque), rel=1e-5)
        assert found[1][-1] == "馬達：電流 最大值不符合限制"
        assert "角速度" in found[5][-1] and "電流" not in found[5][-1]
        assert "1／6 次符合全部的限制" in dialog.message.text()
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.sweep_action, act)
    assert not errors
    names = ["負載_數值", "馬達_電樞電阻", "馬達_角速度_最終值", "馬達_電流_最大值"]
    kept = tuple(space.workspace[name] for name in names)
    assert [v.unit for v in kept] == ["mN*m", "ohm", "rpm", "A"]
    assert kept[0].values.tolist() == [20, 20, 20, 50, 50, 50]
    assert np.isnan(kept[2].values[[0, 3]]).all()
    assert "電樞電阻" in kept[1].note
    in_console(qtbot, space, {names[0]}, kept)
    assert not window._model_modified  # 掃描不改變模型


@pytest.mark.parametrize("kind", [Kind.SAMPLING, Kind.CORNERS])
def test_tolerance_with_mouse_and_console(qtbot, window, errors, tmp_path, kind):  # noqa: F811
    """和使用說明的例子相同：組合的範圍與手算相同，抽樣和核心的結果逐位元相同。"""
    path = tmp_path / "馬達.lcmodel"
    save_model(path, motor_model(), SETTINGS)
    window.open_file(path)
    window.show_workspace()
    space = window._workspace

    def act(dialog):
        choose(qtbot, dialog.kind, kind.value)
        assert dialog.count.isVisible() is (kind is Kind.SAMPLING)
        for name, text in (("電源：數值", "1%"), ("馬達：電樞電阻", "±0.2 ohm"),
                           ("馬達：馬達常數", "-3/+3 %")):  # fmt: skip
            write(qtbot, dialog, dialog.params, name, TOLERANCE, text)
        write_metric(qtbot, dialog, 0, RESULT_UNIT, "rpm")
        write_metric(qtbot, dialog, 0, LOW, "1900")
        assert "馬達：電樞電阻：1.8 到 2.2 ohm" in dialog.message.text()
        if kind is Kind.SAMPLING:
            dialog.count.setValue(60)
            assert "需要模擬 61 次（包含標稱值 1 次）" in dialog.message.text()
        else:
            assert "需要模擬 9 次" in dialog.message.text()
        run(qtbot, dialog)
        found = {row[1]: row[2:] for row in rows(dialog)}
        assert found["標稱值"] == [f"{final_rpm():.6g} rpm", "符合限制"]
        if kind is Kind.CORNERS:
            slow, fast = final_rpm(11.88, 2.2, k=0.0515), final_rpm(12.12, 1.8, k=0.0485)
            assert float(found["最小值"][0].split()[0]) == pytest.approx(slow, rel=1e-5)
            assert float(found["最大值"][0].split()[0]) == pytest.approx(fast, rel=1e-5)
            assert found["符合的組合"][0] == "4／8" and "標準差" not in found
            assert "不保證包含最差的情況" in dialog.message.text()
        else:
            assert "95% 信賴區間" in found["合格的比例"][1]
        assert found["「馬達」的馬達常數的影響"][0].startswith("-")
        assert found["「電源」的數值的影響"][0].startswith("+")
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.sweep_action, act)
    assert not errors
    kept = tuple(space.workspace.variables)
    assert [v.unit for v in kept] == ["V", "ohm", "N*m/A", "rpm"]
    if kind is Kind.SAMPLING:
        items = [
            Toleranced(SUPPLY, Tolerance(1, 1)),
            Toleranced(OHMS, Tolerance(0.2, 0.2, "ohm")),
            Toleranced(CONSTANT, Tolerance(3, 3)),
        ]
        core = run_sampling(motor_model(), SETTINGS, items, [FINAL], count=60, seed=1)
        assert np.array_equal(kept[-1].values, core.column(0))
    in_console(qtbot, space, {kept[0].name}, kept)


def test_entries_are_kept_after_the_model_changes(qtbot, window, errors, tmp_path):  # noqa: F811
    path = tmp_path / "馬達.lcmodel"
    save_model(path, motor_model(), SETTINGS)
    window.open_file(path)
    window.show_workspace()
    space = window._workspace

    def first(dialog):
        write(qtbot, dialog, dialog.params, "馬達：電樞電阻", VALUES, "1, 2")
        write(qtbot, dialog, dialog.params, "電源：數值", VALUES, "6")
        choose(qtbot, dialog.metrics.cellWidget(0, MEASURE), "安定時間")
        choose(qtbot, dialog.kind, Kind.SAMPLING.value)
        dialog.seed.setValue(7)
        dialog.reject()

    def second(dialog):
        assert dialog.kind.currentData() is Kind.SAMPLING and dialog.seed.value() == 7
        assert dialog.entries.params == {OHMS: ParamEntry("1, 2")}  # 電源已經刪除
        (metric,) = dialog.entries.metrics
        assert (metric.measure, metric.signal, metric.unit) == (Measure.SETTLING_TIME, SPEED, "s")
        dialog.reject()

    during(qtbot, space.sweep_action, first)
    assert len(space.workspace) == 0
    window.diagram.canvas.diagram.levels.model.remove("b1")
    window._model_edited()
    # 電壓沒有連接，模型不能使用
    space.sweep_action.trigger()
    assert "模型有錯誤" in str(errors[-1])
    supply = window.diagram.canvas.diagram.levels.model.add("labcontrol.sources.constant", "新電源")
    window.diagram.canvas.diagram.levels.model.connect((supply, "y"), ("b3", "v"))
    window._model_edited()
    during(qtbot, space.sweep_action, second)


def test_unusable_models_are_explained(qtbot, window, errors, tmp_path):  # noqa: F811
    window.show_workspace()
    space = window._workspace
    space.sweep_action.trigger()
    assert "還沒有模型" in str(errors[-1])
    model = motor_model()
    model.remove("b4")
    path = tmp_path / "a.lcmodel"
    save_model(path, model, SETTINGS)
    window.open_file(path)
    space.sweep_action.trigger()
    assert "沒有記錄" in str(errors[-1]) and "示波器資料" in str(errors[-1])


# --- 執行與取消 ---


def slow_source():
    """每一次約需要一秒以上。"""
    return source_of(settings=SimulationSettings(solver="rk4", step="0.0001", stop_time="5"))


def filled(values="1, 2, 3, 4, 5, 6, 7, 8"):
    return StudyEntries("模型", params={OHMS: ParamEntry(values)})


def test_window_keeps_responding_and_cancel_keeps_the_finished(qtbot, opened):
    settings = SimulationSettings(solver="rk4", step="0.0005", stop_time="1")
    dialog = opened(source_of(settings=settings), filled("1 到 8，共 200 個"))
    gaps, last = [], time.monotonic()

    def tick():
        nonlocal last
        now = time.monotonic()
        gaps.append(now - last)
        last = now

    from PySide6.QtCore import QTimer

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(5)
    last = time.monotonic()
    click(qtbot, dialog.run_button)
    assert not (dialog.run_button.isEnabled() or dialog.add_button.isEnabled())
    dialog.refresh()  # 例如鎖住表格時，編輯中的格才送出內容
    assert not dialog.run_button.isEnabled() and "執行中" in dialog.message.text()
    for widget in (dialog.kind, dialog.params, dialog.metrics, dialog.add_metric, dialog.search):
        assert not widget.isEnabled()
    qtbot.waitUntil(lambda: dialog.progress.value() >= 3, timeout=20_000)
    assert "約剩" in dialog.message.text()
    click(qtbot, dialog.cancel_button)
    settled(qtbot, dialog)
    timer.stop()
    assert max(gaps) < 1.0  # 正常約 0.05 秒；其他測試同時執行時較慢
    count = dialog.table.rowCount()
    assert 3 <= count < 200 and dialog.progress.value() == count
    assert f"已取消，只使用完成的 {count} 次（原本是 200 次）" in dialog.message.text()
    assert dialog.params.isEnabled() and dialog.run_button.isEnabled()
    click(qtbot, dialog.add_button)
    assert len(dialog.variables[0].values) == count


def test_cancel_during_the_first_case(qtbot, opened):
    dialog = opened(slow_source(), filled())
    click(qtbot, dialog.run_button)
    begun = time.monotonic()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)  # 執行中只取消，不關閉
    assert dialog.isVisible() and "取消中" in dialog.message.text()
    settled(qtbot, dialog)
    assert time.monotonic() - begun < 1  # 不必等這一次完成
    assert "已取消" in dialog.message.text() and not dialog.add_button.isEnabled()
    assert dialog.code.toPlainText() and dialog.copy_button.isEnabled()
    assert dialog.run_button.isEnabled()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()


def test_closing_twice_while_running(qtbot, opened):
    dialog = opened(slow_source(), filled())
    click(qtbot, dialog.run_button)
    job = dialog._job
    (close,) = [b for b in dialog.buttons.buttons() if b.text() == "關閉"]
    click(qtbot, close)
    assert dialog.isVisible()
    dialog.reject()
    assert not dialog.isVisible() and not dialog.busy
    assert job.wait(5)  # 背景工作也停止


def test_old_results_are_marked_after_editing(qtbot, opened):
    dialog = opened(entries=filled("2"))
    run(qtbot, dialog)
    shown = rows(dialog)
    write(qtbot, dialog, dialog.params, "馬達：電樞電阻", VALUES, "3")
    assert "圖與表格是修改設定之前的結果" in dialog.message.text()
    assert rows(dialog) == shown and dialog.add_button.isEnabled()
    write(qtbot, dialog, dialog.params, "馬達：電樞電阻", VALUES, "錯")
    assert "不是數值" in dialog.message.text() and not dialog.run_button.isEnabled()
    assert not dialog.copy_button.isEnabled() and rows(dialog) == shown
    write(qtbot, dialog, dialog.params, "馬達：電樞電阻", VALUES, "2")
    assert "修改設定之前" not in dialog.message.text()


def test_problem_found_when_running(qtbot, opened):
    """單位不符要編譯後才知道；說明原因後可以修改再執行。"""
    dialog = opened(entries=filled("2"))
    write_metric(qtbot, dialog, 0, RESULT_UNIT, "V")
    run(qtbot, dialog)
    assert "V" in dialog.message.text() and not dialog.add_button.isEnabled()
    assert dialog.table.rowCount() == 0
    write_metric(qtbot, dialog, 0, RESULT_UNIT, "rpm")
    run(qtbot, dialog)
    assert float(rows(dialog)[0][3]) == pytest.approx(final_rpm(), rel=1e-5)


# --- 表格 ---


def test_search_keeps_filled_rows(qtbot, opened):
    dialog = opened(entries=filled("2"))

    def listed():
        table = dialog.params
        return [
            table.item(r, 0).text() for r in range(table.rowCount()) if not table.isRowHidden(r)
        ]

    every = listed()
    assert "示波器：輸入個數" in every or any("示波器" in name for name in every)
    qtbot.keyClicks(dialog.search, "ABC")
    assert listed() == ["馬達：電樞電阻"]
    dialog.search.setText("數值 電源")
    assert listed() == ["電源：數值", "馬達：電樞電阻"]
    dialog.search.clear()
    choose(qtbot, dialog.kind, Kind.CORNERS.value)
    assert not any("示波器" in name for name in listed())  # 整數與選項沒有公差
    assert "還沒有選擇要改變的參數" in dialog.message.text()  # 掃描的數值不當成公差


def test_metric_rows(qtbot, opened):
    dialog = opened(entries=filled("2"))
    table = dialog.metrics
    assert table.isColumnHidden(COMMAND)
    choose(qtbot, table.cellWidget(0, MEASURE), "超越量")
    assert table.item(0, RESULT_UNIT).text() == "%" and not table.isColumnHidden(COMMAND)
    assert "不知道步階的時刻" in dialog.message.text()
    write_metric(qtbot, dialog, 0, RESULT_UNIT, "1")
    choose(qtbot, table.cellWidget(0, MEASURE), "上升時間")
    assert table.item(0, RESULT_UNIT).text() == "1"  # 使用者改過，不取代
    click(qtbot, dialog.add_metric)
    click(qtbot, table.cellWidget(0, REMOVE))
    assert table.rowCount() == 1 and table.isColumnHidden(COMMAND)
    assert dialog.entries.metrics == (MetricEntry(SPEED, Measure.FINAL, "rad/s"),)
    click(qtbot, dialog.add_metric)
    choose(qtbot, table.cellWidget(1, SIGNAL), "馬達：電流")
    click(qtbot, table.cellWidget(1, REMOVE))
    assert dialog.entries.metrics == (MetricEntry(SPEED, Measure.FINAL, "rad/s"),)
    click(qtbot, table.cellWidget(0, REMOVE))
    assert "還沒有指標" in dialog.message.text() and not dialog.run_button.isEnabled()


def test_names_are_not_html(qtbot, opened):
    model = motor_model()
    model.rename("b3", "<b>馬達</b> & 1")
    dialog = opened(source_of(model), filled("2"))
    row = place(dialog.params, "<b>馬達</b> & 1：電樞電阻")
    assert "&lt;b>" in dialog.params.item(row, 0).toolTip()
    run(qtbot, dialog)
    assert dialog._outcome.variables[0].name == "b_馬達_b_1_電樞電阻"


def test_entries_of_another_model_or_signal_are_not_used(opened):
    assert opened(entries=StudyEntries("別的", params={OHMS: ParamEntry("2")})).entries.params == {}
    gone = MetricEntry(Trace("b9", "y"))
    dialog = opened(entries=StudyEntries("模型", metrics=(gone, MetricEntry(CURRENT))))
    assert dialog.entries.metrics == (MetricEntry(CURRENT),)


# --- 填寫的文字 ---


def choice_of(parameter, source=None):
    return (source or source_of()).param(parameter)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1, 2, 4", [1, 2, 4]),
        ("１，２、4 ;5", [1, 2, 4, 5]),
        ("0.1 到 0.5 共 5 個", [0.1, 0.2, 0.3, 0.4, 0.5]),
        ("4～1，共3個", [4, 2.5, 1]),
        ("-1 到 1，共 2", [-1, 1]),
        ("1e-3 2E3", [1e-3, 2e3]),
    ],
)
def test_values(text, expected):
    found = read_values(choice_of(OHMS), text, "ohm")
    assert [v.value for v in found] == expected and {v.unit for v in found} == {"ohm"}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("1 到 4", "沒有寫明要幾個"),
        ("1 到 4，共 1 個", "沒有寫明要幾個"),
        ("1 到 x，共 3 個", "不是數值"),
        ("0 到 inf，共 3 個", "不是有限"),
        ("1, nan", "不是有限"),
        ("1 2 三", "不是數值"),
        (",", "沒有填入數值"),
        ("0 到 1，共 99999 個", "超過上限"),
    ],
)
def test_wrong_values(text, reason):
    with pytest.raises(LabControlError, match=reason):
        read_values(choice_of(OHMS), text, "ohm")


def test_integers_and_options():
    source = source_of()
    inputs = next(p for p in source.params if p.parameter.path == "b4" and p.spec.name == "inputs")
    assert read_values(inputs, "1 到 3，共 3 個", "") == (1, 2, 3)
    assert all(type(v) is int for v in read_values(inputs, "1 到 3，共 3 個", ""))
    with pytest.raises(SettingsError, match="只能是整數"):
        read_values(inputs, "1 到 2，共 3 個", "")
    listed = next(p for p in source.params if p.spec.choices)
    names = list(listed.spec.choices.items())
    text = "、".join([names[0][1], names[-1][0]])
    assert read_values(listed, text, "") == (names[0][0], names[-1][0])
    with pytest.raises(SettingsError, match="沒有「別的」這個選項"):
        read_values(listed, "別的", "")


@pytest.mark.parametrize(
    ("text", "expected", "ends"),
    [
        ("5%", Tolerance(5, 5), (1.9, 2.1)),
        ("±５ ％", Tolerance(5, 5), (1.9, 2.1)),
        ("+/-0.1 ohm", Tolerance(0.1, 0.1, "ohm"), (1.9, 2.1)),
        ("-100/+200 mohm", Tolerance(100, 200, "mohm"), (1.9, 2.2)),
        ("−1 +0 %", Tolerance(1, 0), (1.98, 2)),
    ],
)
def test_tolerance_texts(text, expected, ends):
    choice = choice_of(OHMS)
    found = read_tolerance(choice, text)
    assert found == expected
    assert tolerance_range(choice, found) == pytest.approx(ends, rel=1e-12)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("5", "沒有單位"),
        ("5 V", "單位有誤"),
        ("0%", "沒有使數值改變"),
        ("約 5%", "看不懂"),
        ("200%", "超出範圍"),
        ("-5%", "看不懂"),
    ],
)
def test_wrong_tolerances(text, reason):
    with pytest.raises(LabControlError, match=reason):
        read_tolerance(choice_of(OHMS), text)


def test_tolerance_without_a_unit():
    source = source_of(source_model("sources.constant", {"value": 10}))
    choice = choice_of(Parameter("b1", "value"), source)
    assert tolerance_range(choice, read_tolerance(choice, "2")) == (8, 12)
    assert tolerance_range(choice, read_tolerance(choice, "2%")) == (9.8, 10.2)


def test_metric_texts():
    found = read_metric(
        MetricEntry(SPEED, Measure.OVERSHOOT, " % ", "", "１０", "0.1", "0.4", CURRENT)
    )
    assert found == Metric(
        Measure.OVERSHOOT, SPEED, "%", maximum=10, start=0.1, stop=0.4, command=CURRENT
    )
    # 命令只用於步階響應的指標，改選其他指標後不會造成錯誤
    assert read_metric(MetricEntry(SPEED, command=CURRENT)) == Metric(Measure.FINAL, SPEED)
    for entry, reason in (
        (MetricEntry(SPEED, minimum="x"), "「下限」的值"),
        (MetricEntry(SPEED, minimum="2", maximum="1"), "下限大於上限"),
        (MetricEntry(SPEED, Measure.STEADY_ERROR, start="0"), "需要命令"),
        (MetricEntry(SPEED, Measure.SETTLING_TIME), "不知道步階的時刻"),
    ):
        with pytest.raises(LabControlError, match=reason):
            read_metric(entry)
    trace = source_of().trace(SPEED)
    assert [usual_unit(m, trace) for m in (Measure.RMS, Measure.RISE_TIME, Measure.OVERSHOOT)] == [
        "rad/s",
        "s",
        "%",
    ]


def test_too_many_cases_are_refused_before_running():
    many = tuple(Quantity(x, "ohm") for x in range(1, 102))
    wide = ((OHMS, many), (SUPPLY, many))
    with pytest.raises(SweepError, match="10201"):
        check(StudySettings(Kind.SWEEP, (FINAL,), wide))


# --- 結果 ---


def test_results_equal_the_core_and_the_model_is_unchanged():
    source, metric = source_of(adjusted=3), Metric(Measure.RMS, CURRENT, "mA", start=0.1)
    before = dump_model(source.model)
    values = tuple(Quantity(x, "ohm") for x in (4, 1, 2))
    found = sweep(source, [(OHMS, values)], metric)
    core = run_sweep(motor_model(), SETTINGS, [OHMS], [(v,) for v in values], [metric])
    assert np.array_equal(found.variables[1].values, core.column(0))
    assert dump_model(source.model) == before
    assert any("操作面板調整過的 3 個" in note for note in found.notes)
    line, marks = found.charts[0].traces
    assert line.x.tolist() == marks.x.tolist() == [1, 2, 4]  # 橫軸由小到大
    assert line.y.tolist() == [core.column(0)[i] for i in (1, 2, 0)]


def test_chart_uses_the_parameter_with_most_values():
    ohms = tuple(Quantity(x, "ohm") for x in (1, 2, 3))
    volts = tuple(Quantity(x, "V") for x in (6, 12))
    found = sweep(source_of(), [(SUPPLY, volts), (OHMS, ohms)], FINAL)
    (chart,) = found.charts
    assert chart.x_label == "馬達：電樞電阻 (ohm)" and chart.y_label == "馬達：角速度 最終值 (rpm)"
    assert [t.name for t in chart.traces if not t.joined] == ["6 V", "12 V", "下限"]
    for volt, trace in zip((6, 12), chart.traces[::2], strict=False):
        assert trace.y == pytest.approx([final_rpm(volt, r) for r in (1, 2, 3)], rel=1e-5)
    assert chart.traces[-1].y.tolist() == [1900, 1900]
    assert "圖例依序是：電源：數值" in found.notes


def test_many_curves_and_rows_are_limited():
    settings = SimulationSettings(solver="euler", step="0.1", stop_time="0.1")
    model = source_model("sources.step")
    source = source_of(model, settings)
    first, second = (Parameter("b1", p.spec.name) for p in source.params[:2])
    big, small = tuple(range(1, 127)), tuple(range(1, 9))
    metric = Metric(Measure.FINAL, source.traces[0].trace)
    columns = [(first, big), (second, small)]
    found = sweep(source, columns, metric)
    assert len(found.rows) == MOST_ROWS and len(found.variables[0].values) == 1008
    assert len([t for t in found.charts[0].traces if not t.joined]) == MOST_CURVES
    assert any(f"前 {MOST_ROWS} 次" in note for note in found.notes)
    assert any(f"8 組中的前 {MOST_CURVES} 組" in note for note in found.notes)


def test_options_are_listed_but_not_plotted_as_numbers():
    source = source_of()
    listed = next(p for p in source.params if p.spec.choices)
    names = listed.spec.choices
    found = sweep(source, [(listed.parameter, tuple(names))], FINAL)
    assert [row[2] for row in found.rows] == list(names.values())
    assert found.charts[0].x_label == "第幾次" and found.charts[0].traces[0].marks
    assert [v.name for v in found.variables] == ["馬達_角速度_最終值"]
    code = program(source, StudySettings(Kind.SWEEP, (FINAL,), ((listed.parameter, (*names,)),)))
    assert repr(next(iter(names))) in code
    space = {}
    exec(code.split("\n", 1)[0], space)  # 第一行是匯入


def test_temperature_and_difference():
    source = source_of(source_model("sources.constant", {"value": Quantity(25, "degC")}))
    trace = source.traces[0].trace
    metrics = Metric(Measure.FINAL, trace, "degC"), Metric(Measure.RANGE, trace, "K")
    values = (Quantity(20, "degC"), Quantity(30, "degC"))
    found = sweep(source, [(Parameter("b1", "value"), values)], *metrics)
    entered, final, gap = found.variables
    assert entered.temperature is final.temperature is Temperature.ABSOLUTE
    assert gap.temperature is Temperature.DIFFERENCE and gap.values.tolist() == [0, 0]
    assert final.values == pytest.approx([20, 30], abs=1e-9)
    assert entered.to("K").values == pytest.approx([293.15, 303.15], abs=1e-9)


def test_same_signal_twice_has_different_names():
    early = Metric(Measure.MAXIMUM, SPEED, "rpm", stop=0.01)
    late = Metric(Measure.MAXIMUM, SPEED, "rpm", start=0.01)
    found = sweep(source_of(), [(OHMS, (Quantity(2, "ohm"),))], early, late)
    assert [v.name for v in found.variables[1:]] == [
        "馬達_角速度_最大值",
        "馬達_角速度_最大值_2",
    ]
    assert [c.title for c in found.charts] == ["馬達：角速度 最大值", "馬達：角速度 最大值 2"]
    assert found.variables[1].values[0] < found.variables[2].values[0]


def test_response_that_has_not_settled_is_explained():
    """模擬太短而還在加速時，沒有數值並視為不符合，原因列在說明。"""
    source = source_of(motor_model(), SimulationSettings("rk4", "0.0005", "0.02"))
    metric = Metric(Measure.SETTLING_TIME, SPEED, start=0, maximum=1)
    found = sweep(source, [(OHMS, (Quantity(2, "ohm"),))], metric)
    (row,) = found.rows
    assert row[1:4] == ("不能計算", "2", "—") and "沒有穩定值" in row[-1]
    assert "0／1 次符合全部的限制" in found.notes


def test_histogram_counts_every_sample():
    items = (Toleranced(OHMS, Tolerance(10, 10), Distribution.NORMAL),)
    far = Metric(Measure.FINAL, SPEED, "rpm", minimum=1900, maximum=99999)
    found = analyse(
        source_of(), StudySettings(Kind.SAMPLING, (far,), items=items, count=50, seed=3)
    )
    (chart,) = found.charts
    bars = chart.traces[0]
    width = np.diff(bars.x)
    area = float(np.sum(bars.y[:-1] * width))
    assert area / width[width > 0][1] == pytest.approx(50)
    assert [t.name for t in chart.traces] == ["次數", "標稱值", "下限"]
    assert chart.traces[1].x == pytest.approx([final_rpm()] * 2, rel=1e-5)
    assert any("上限離結果很遠" in note for note in found.notes)
    assert (np.diff(bars.x) >= 0).all()


@pytest.mark.parametrize("size", [1.0, -3.0, 0.0, 1e-9, 1e17])
@pytest.mark.parametrize("gap", [0, 1, 3])
def test_histogram_of_rounding_errors(size, gap):
    """指標和參數無關時，各次只差捨入誤差，不能再分成更小的區間。"""
    low = size
    for _ in range(gap):
        low = np.nextafter(low, -np.inf)
    values = np.array([low] * 3 + [size] * 5)
    counts, edges = _histogram(values)
    assert counts.sum() == 8 and np.count_nonzero(counts) == 1
    assert edges[0] < low and edges[-1] > size and np.all(np.diff(edges) > 0)


def test_metric_that_only_changes_by_rounding():
    """同一個數值先加後減，真正的結果不隨參數改變。"""
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "來源", {"value": 0.3})
    inner = model.add("labcontrol.math.sum", "加", {"signs": "++"})
    outer = model.add("labcontrol.math.sum", "減", {"signs": "+-"})
    fixed = model.add("labcontrol.sources.constant", "固定", {"value": 1.0})
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((fixed, "y"), (inner, "u1"))
    model.connect((source, "y"), (inner, "u2"))
    model.connect((inner, "y"), (outer, "u1"))
    model.connect((source, "y"), (outer, "u2"))
    model.connect((outer, "y"), (scope, "u1"))
    found = source_of(model, SimulationSettings(solver="rk4", step="0.1", stop_time="0.1"))
    metric = Metric(Measure.FINAL, found.traces[0].trace)
    item = Toleranced(Parameter(source, "value"), Tolerance(10, 10))
    outcome = analyse(found, StudySettings(Kind.SAMPLING, (metric,), items=(item,), count=50))
    values = outcome.variables[1].values
    assert 0 < np.ptp(values) < 1e-15  # 只有捨入誤差
    assert outcome.charts[0].traces[0].y.max() == 50
    assert any("沒有隨參數改變" in row[3] for row in outcome.rows)


def test_failures_in_tolerance_analysis():
    """沒有任何一次可以求得時，說明原因而不是當掉。"""
    wrong = Metric(Measure.STEADY_ERROR, SPEED, command=CURRENT)
    items = (Toleranced(OHMS, Tolerance(10, 10)),)
    found = analyse(source_of(), StudySettings(Kind.SAMPLING, (wrong,), items=items, count=5))
    listed = {row[1]: row[2:] for row in found.rows}
    assert listed["範圍"][0] == listed["參數的影響"][0] == "—"
    assert found.charts == ()


def test_two_limits_are_combined():
    items = (Toleranced(OHMS, Tolerance(10, 10)),)
    low = Metric(Measure.MAXIMUM, CURRENT, "A", maximum=5.7)
    found = analyse(source_of(), StudySettings(Kind.CORNERS, (FINAL, low), items=items))
    last = found.rows[-1]
    # 電阻小時電流太大，電阻大時轉速不足：沒有同時符合的
    assert last[:3] == ("全部的限制", "符合的組合", "0／2")


def test_cancelling_before_anything_finishes():
    with pytest.raises(SettingsError, match="已取消"):
        sweep(source_of(), [(OHMS, (Quantity(2, "ohm"),))], FINAL, cancelled=lambda: True)


def saved_code():
    """由檔案載入、還沒有同意執行的自訂程式碼。"""
    model = Model(LIBRARY)
    custom("def compute(t, u, p):\n    return u[0]\n")(model)
    return parse_model(dump_model(model, SETTINGS), LIBRARY).model


def test_unapproved_code_is_not_used():
    with pytest.raises(SettingsError, match="還沒有同意"):
        source_of(saved_code())


def test_program_explains_unsaved_models(tmp_path):
    settings = StudySettings(Kind.SWEEP, (FINAL,), ((OHMS, (Quantity(2, "ohm"),)),))
    assert "還沒有存檔" in program(source_of(), settings)
    path = tmp_path / "a.lcmodel"
    assert "還沒有儲存的修改" in program(source_of(path=path, modified=True), settings)
    assert "#" not in program(source_of(path=path), settings)


@pytest.mark.parametrize("unit", ["1", None])
def test_program_gives_the_same_variables(tmp_path, unit):
    """沒有單位與單位是 1 的參數，程式取出數值的方法不同；種子也須相同。"""
    value = 10 if unit is None else Quantity(10, unit)
    model, path = source_model("sources.constant", {"value": value}), tmp_path / "a.lcmodel"
    settings = SimulationSettings("euler", "0.1", "0.1")
    save_model(path, model, settings)
    source = source_of(model, settings, path=path)
    items = (Toleranced(Parameter("b1", "value"), Tolerance(5, 5)),)
    metric = Metric(Measure.FINAL, source.traces[0].trace, minimum=10)
    chosen = StudySettings(Kind.SAMPLING, (metric,), items=items, count=7, seed=3)
    wanted, got = analyse(source, chosen).variables, {}
    exec(program(source, chosen), got)
    assert len(wanted) == 2
    for variable in wanted:
        same = got[variable.name]
        assert np.array_equal(same.values, variable.values) and same.unit == variable.unit


def test_arrays_are_not_listed():
    """陣列沒有單一的標稱值，也不能以一個數值取代。"""
    source = source_of(source_model("sources.constant", {"value": [1, 2]}))
    assert Parameter("b1", "value") not in [p.parameter for p in source.params]
    assert [t.label for t in source.traces] == ["來源(1)", "來源(2)"]


def test_special_values_are_not_shown_as_numbers():
    assert [_reading_text(x) for x in (math.inf, math.nan, 2.5)] == ["沒有達到", "—", "2.5"]
