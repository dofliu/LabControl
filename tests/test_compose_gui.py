"""組合系統的對話框：以滑鼠與鍵盤操作後和手算比對，顯示的程式在主控台中得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_ode_gui import fill_line
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during
from test_time_response_gui import in_console

from labcontrol.analysis.interconnection import feedback, minimal, parallel, series
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import (
    Form,
    LinearSystemError,
    state_space,
    transfer_function,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.compose_tool import ComposeSettings, Part, Sign, Way, analyse, program
from labcontrol.apps.workbench import SettingsError
from labcontrol.gui.compose_dialog import ComposeDialog

MOTOR = NamedSystem("P", transfer_function([10], [0.5, 1]))
PI = NamedSystem("C", transfer_function([0.4, 2], [1, 0]))
SENSOR = NamedSystem("H", transfer_function([1], [0.1, 1]))
UNSTABLE = NamedSystem("U", transfer_function([1], [1, -1]))
CANCEL = NamedSystem("K", transfer_function([5, -5], [1, 3]))
NEAR = NamedSystem("N", transfer_function([1, 1.001], [1, 3, 2]))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
SAMPLED = NamedSystem("D", transfer_function([1], [1, -0.5], 0.1))


@pytest.fixture
def opened(qtbot):
    def make(*items, **options):
        dialog = ComposeDialog(items, **options)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitUntil(dialog.isActiveWindow)
        settled(qtbot, dialog)
        return dialog

    return make


def fill_gain(qtbot, dialog, editor, row, text):
    """以滑鼠點選倍率的格，再以鍵盤輸入。"""
    table = editor.table
    place = table.visualItemRect(table.item(row, 1)).center()
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=place)
    line = QApplication.focusWidget()
    line.selectAll()
    qtbot.keyClicks(line, text) if text else qtbot.keyClick(line, Qt.Key.Key_Delete)
    qtbot.keyClick(line, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: editor.given()[row].gain == text)  # Qt 稍後才寫入格中
    settled(qtbot, dialog)


def shown(editor):
    names = [
        editor.table.cellWidget(row, 0).currentText() for row in range(editor.table.rowCount())
    ]
    return list(zip(names, [part.gain for part in editor.given()], strict=True))


def made(way, *parts, **options):
    """每個 ``parts`` 是系統，或（系統, 倍率）。"""

    def listed(items):
        return tuple(Part(*i) if isinstance(i, tuple) else Part(i) for i in items)

    back = listed(options.pop("back", ()))
    return ComposeSettings(way=way, parts=listed(parts), back=back, **options)


def result(settings):
    (item,) = analyse(settings).variables
    return item.system


def polynomials(system):
    numerator, denominator = system.as_transfer_function()
    return numerator / denominator[0], denominator / denominator[0]


def close(system, numerator, denominator):
    found = polynomials(system)
    assert np.allclose(np.trim_zeros(found[0], "f"), numerator, rtol=1e-9, atol=1e-9)
    assert np.allclose(found[1], denominator, rtol=1e-9, atol=1e-9)


# --- 完整的流程 ---


def test_loop_with_the_mouse_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((MOTOR, Variable("x", [1.0, 2.0]), PI, SENSOR))
    space.select({"P", "C", "x"})

    def act(dialog):
        assert shown(dialog.parts) == [("P", "1"), ("C", "1")]  # 選取的系統，依清單的順序
        click(qtbot, dialog.parts.down_button)
        settled(qtbot, dialog)
        assert shown(dialog.parts) == [("C", "1"), ("P", "1")]
        pick(qtbot, dialog, dialog.way, Way.FEEDBACK.value)
        click(qtbot, dialog.back.add_button)
        settled(qtbot, dialog)
        assert shown(dialog.back) == [("H", "1")]  # 兩條路徑都還沒有用到的
        fill_gain(qtbot, dialog, dialog.parts, 0, "0.5")
        fill_line(qtbot, dialog, dialog.name, "loop")
        assert "負回授，前向：C × 0.5 → P，回授：H" in dialog.message.text()
        assert dialog.code.toPlainText().startswith("# 先在工作區選取「C、P、H」")
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.compose_action, act)
    kept = space.selected()
    assert [v.name for v in kept] == ["loop"]
    # 前向 (0.2 s + 1) / s × 20 / (s + 2)，回授 10 / (s + 10)
    # 分子 (4 s + 20)(s + 10)，分母 s (s + 2)(s + 10) + 10 (4 s + 20)
    close(kept[0].system, [4, 60, 200], [1, 12, 60, 200])
    assert kept[0].note == "負回授，前向：C × 0.5 → P，回授：H"
    in_console(qtbot, space, {"P", "C", "H"}, kept)
    space.undo_action.trigger()
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.add_variables((Variable("x", [1.0, 2.0]),))
    space.compose_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_name_avoids_the_workspace_and_can_replace_a_system(qtbot, space):  # noqa: F811
    space.add_variables((NamedSystem("S", MOTOR.system), PI))
    space.select(set())

    def act(dialog):
        assert dialog.name.text() == "S_2" and shown(dialog.parts) == [("S", "1")]
        click(qtbot, dialog.add_button)

    during(qtbot, space.compose_action, act)
    same_system(space.workspace["S_2"].system, MOTOR.system)  # 沒有改變時保留原本的寫法


# --- 和手算比對 ---


def test_series_and_parallel():
    # (0.4 s + 2) / s × 20 / (s + 2) × 3
    close(result(made(Way.SERIES, PI, (MOTOR, "3"))), [24, 120], [1, 2, 0])
    # 20 / (s + 2) − 2 × 10 / (s + 10)：20 s + 200 − 20 s − 40
    close(result(made(Way.PARALLEL, MOTOR, (SENSOR, "-2"))), [160], [1, 12, 20])
    # 1 + 20 / (s + 2)
    close(result(made(Way.PARALLEL, (None, "1"), MOTOR)), [1, 22], [1, 2])


def test_feedback_signs_and_gains():
    close(result(made(Way.FEEDBACK, MOTOR)), [20], [1, 22])
    close(result(made(Way.FEEDBACK, MOTOR, sign=Sign.POSITIVE)), [20], [1, -18])
    close(result(made(Way.FEEDBACK, MOTOR, back=((None, "0.5"),))), [20], [1, 12])
    close(result(made(Way.FEEDBACK, (None, "2"), MOTOR, back=(SENSOR,))), [40, 400], [1, 12, 420])


def test_matrix_gains():
    gain = np.array([[1.0, 0.0], [0.5, 2.0]])
    found = result(made(Way.SERIES, (TWO, "1 0；0.5 2")))  # 全形的分號
    same_system(found, series(TWO.system, gain))
    # 輸出 2 是 0.5 y1 + 2 y2：穩態時對輸入 1 是 0.5 + 4，對輸入 2 是 2 × 3 / 5
    assert np.allclose(found.steady_gain, [[1, 0], [4.5, 1.2]], rtol=1e-12)
    # 兩個數字相乘後才接到兩個輸入的系統
    loop = result(made(Way.FEEDBACK, TWO, back=((None, "2"), (None, "0.5"))))
    same_system(loop, feedback(TWO.system))
    same_system(result(made(Way.FEEDBACK, TWO, back=((None, "3"),))), feedback(TWO.system, 3.0))


def test_only_gains():
    assert result(made(Way.SERIES, (None, "2"), (None, "-3"))).d.tolist() == [[-6]]
    assert result(made(Way.PARALLEL, (None, "2"), (None, "-3"))).d.tolist() == [[-1]]
    assert result(made(Way.FEEDBACK, (None, "3"))).d.tolist() == [[0.75]]


def test_back_path_is_ignored_unless_it_is_feedback():
    same_system(result(made(Way.SERIES, MOTOR, back=((None, "x"),))), MOTOR.system)


# --- 移除相消的部分 ---


def test_hidden_unstable_pole_is_reported_before_and_after():
    kept = analyse(made(Way.FEEDBACK, CANCEL, UNSTABLE))
    assert ("整個系統", "", "", "", "", "不穩定") in kept.rows
    assert any("輸入無法改變極點 1" in note for note in kept.notes)
    reduced = analyse(made(Way.FEEDBACK, CANCEL, UNSTABLE, reduce=True))
    close(reduced.variables[0].system, [5], [1, 8])
    listed = [(row[0], row[1], row[-1]) for row in reduced.rows]
    assert listed[:2] == [
        ("移除之前", "2 階", "不穩定"),
        ("移除的極點", "1", "不穩定，輸入無法改變"),
    ]
    assert ("整個系統", "", "穩定") in listed
    assert any("不能以移除後的系統判斷穩定性" in note for note in reduced.notes)
    assert reduced.variables[0].note.endswith("已移除 1 個極點，含不會自行衰減的部分")


def test_order_of_the_series_decides_which_side_is_hidden():
    found = analyse(made(Way.SERIES, UNSTABLE, CANCEL, reduce=True))
    assert found.rows[1][-1] == "不穩定，由輸出看不到"


def test_tolerance_and_nothing_to_remove():
    same = analyse(made(Way.SERIES, NEAR, reduce=True))
    same_system(same.variables[0].system, NEAR.system)
    assert "沒有可以移除的部分，系統不變" in same.notes
    assert same.variables[0].note == "N"
    loose = analyse(made(Way.SERIES, NEAR, reduce=True, tolerance=0.01))
    assert loose.variables[0].system.order == 1
    assert loose.variables[0].note == "N；已移除 1 個極點，都會自行衰減"
    change = next(row for row in loose.rows if row[0] == "頻率響應的改變")
    assert change[1] == "0.053%"


def test_complex_pair_is_listed_once():
    back = NamedSystem("R", transfer_function([1], [1, 2, 5]))
    zero = NamedSystem("Q", transfer_function([1, 2, 5], [1, 7, 12]))
    found = analyse(made(Way.SERIES, zero, back, reduce=True))
    removed = [row[1] for row in found.rows if row[0].startswith("移除的極點")]
    assert removed == ["-1 ± 2j"]
    assert "已移除 2 個極點" in found.variables[0].note


# --- 對應的程式 ---


@pytest.mark.parametrize("reduce", [{}, {"reduce": True}, {"reduce": True, "tolerance": 0.01}])
@pytest.mark.parametrize(
    "settings",
    [
        made(Way.SERIES, MOTOR),
        made(Way.SERIES, (PI, "0.1"), MOTOR, (None, "-3")),
        made(Way.SERIES, (None, "0.1"), (None, "0.7")),
        made(Way.PARALLEL, MOTOR, (SENSOR, "-1e-3"), (None, "0.3")),
        made(Way.PARALLEL, (TWO, "1 0; 0.1 2"), (None, "1 2; 3 4")),
        made(Way.FEEDBACK, CANCEL, UNSTABLE),
        made(Way.FEEDBACK, NEAR, back=((SENSOR, "0.1"), (None, "0.3")), sign=Sign.POSITIVE),
        made(Way.FEEDBACK, TWO, back=((None, "0.1"), (None, "0.3"))),
        made(Way.FEEDBACK, (SAMPLED, "0.2"), name="結果"),
        made(Way.FEEDBACK, (NamedSystem("series", MOTOR.system), "2"), name="feedback"),
        made(
            Way.SERIES,
            NamedSystem("whole", MOTOR.system),
            (NamedSystem("reduction", PI.system), "2"),
        ),
        made(Way.SERIES, MOTOR, PI, name="P"),
    ],
)
def test_program_gives_the_same_system(settings, reduce, capsys):
    settings = replace(settings, **reduce)
    outcome = analyse(settings)
    given = {p.item.name: p.item.system for p in (*settings.parts, *settings.back) if p.item}
    code = program(settings)
    exec(code, given)
    (item,) = outcome.variables
    same_system(item.system, given[item.name])
    printed = capsys.readouterr().out
    assert f"穩定性 {item.system.stability.value}" in printed
    assert ("取代原本的" in code) is (settings.name == "P")


# --- 錯誤的說明 ---


@pytest.mark.parametrize(
    ("settings", "text"),
    [
        (made(Way.SERIES), "表格中還沒有系統"),
        (made(Way.FEEDBACK), "前向路徑還沒有系統"),
        (made(Way.SERIES, MOTOR, (PI, " ")), "第 2 列還沒有填寫倍率"),
        (made(Way.SERIES, (MOTOR, "abc")), "第 1 列的倍率"),
        (made(Way.SERIES, (MOTOR, "1+2j")), "不是有限的實數"),
        (made(Way.SERIES, (MOTOR, "nan")), "不是有限的實數"),
        (made(Way.FEEDBACK, MOTOR, back=((SENSOR, ""),)), "回授路徑第 1 列還沒有填寫倍率"),
        (made(Way.SERIES, (TWO, "1 2 3")), "倍率有 3 行，但「T」有 2 個輸出"),
        (made(Way.SERIES, MOTOR, TWO), "第 2 個系統有 2 個輸入，前一個有 1 個輸出"),
        (made(Way.FEEDBACK, MOTOR, TWO), "前向路徑：第 2 個系統有 2 個輸入"),
        (made(Way.SERIES, MOTOR, SAMPLED), "系統的時間不同"),
        (made(Way.FEEDBACK, (None, "-1")), "代數迴路"),
    ],
)
def test_reasons(settings, text):
    for act in (analyse, program):
        with pytest.raises((SettingsError, LinearSystemError)) as error:
            act(settings)
        assert text in error.value.reason and error.value.fix


# --- 對話框 ---


def test_rows_are_added_moved_and_removed(qtbot, opened):
    dialog = opened(MOTOR, PI, together=(MOTOR,))
    editor = dialog.parts
    assert not editor.up_button.isEnabled() and not editor.down_button.isEnabled()
    for _ in range(2):
        click(qtbot, editor.add_button)
    settled(qtbot, dialog)
    assert shown(editor) == [("P", "1"), ("C", "1"), ("（只有倍率）", "1")]
    assert editor.table.currentRow() == 2
    fill_gain(qtbot, dialog, editor, 2, "4")
    click(qtbot, editor.up_button)
    click(qtbot, editor.up_button)
    settled(qtbot, dialog)
    assert shown(editor) == [("（只有倍率）", "4"), ("P", "1"), ("C", "1")]
    assert editor.table.currentRow() == 0 and not editor.up_button.isEnabled()
    same_system(dialog._outcome.variables[0].system, series(4.0, MOTOR.system, PI.system))
    editor.table.setCurrentCell(1, 0)
    click(qtbot, editor.remove_button)
    settled(qtbot, dialog)
    assert shown(editor) == [("（只有倍率）", "4"), ("C", "1")]
    pick(qtbot, dialog, editor.table.cellWidget(0, 0), "P")
    same_system(dialog._outcome.variables[0].system, series(series(MOTOR.system, 4.0), PI.system))
    for _ in range(2):
        click(qtbot, editor.remove_button)
    settled(qtbot, dialog)
    assert not editor.remove_button.isEnabled() and not dialog.add_button.isEnabled()
    assert "還沒有系統" in dialog.message.text() and rows(dialog) == []


def test_only_related_fields_are_shown_and_hidden_ones_do_not_matter(qtbot, opened):
    dialog = opened(NEAR, UNSTABLE)
    assert not any(w.isVisible() for w in (dialog.sign, dialog.back, dialog.tolerance))
    dialog.reduce.click()
    settled(qtbot, dialog)
    assert dialog.tolerance.isVisible() and "沒有可以移除" in dialog.message.text()
    fill_line(qtbot, dialog, dialog.tolerance, "1")
    assert dialog._outcome.variables[0].system.order == 1
    for wrong in ("x", "0", "100", "-1"):
        fill_line(qtbot, dialog, dialog.tolerance, wrong)
        assert "允許的改變" in dialog.message.text() and not dialog.add_button.isEnabled()
    dialog.reduce.click()
    settled(qtbot, dialog)
    assert dialog.add_button.isEnabled() and not dialog.tolerance.isVisible()
    pick(qtbot, dialog, dialog.way, Way.FEEDBACK.value)
    assert dialog.sign.isVisible() and dialog.back.isVisible()
    pick(qtbot, dialog, dialog.sign, "正回授")
    same_system(dialog._outcome.variables[0].system, feedback(NEAR.system, sign=1))
    click(qtbot, dialog.back.add_button)
    settled(qtbot, dialog)
    assert shown(dialog.back) == [("U", "1")]
    fill_gain(qtbot, dialog, dialog.back, 0, "")
    assert not dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.way, Way.PARALLEL.value)
    assert dialog.add_button.isEnabled()
    same_system(dialog._outcome.variables[0].system, parallel(NEAR.system))


def test_result_can_be_used_again(qtbot, opened):
    """保留寫法的系統與組合後的矩陣都可以再組合。"""
    first = analyse(made(Way.SERIES, PI, MOTOR, name="L")).variables[0]
    assert first.system.form is Form.MATRICES
    dialog = opened(first)
    pick(qtbot, dialog, dialog.way, Way.FEEDBACK.value)
    # L = 20 (0.4 s + 2) / (s (s + 2))
    close(dialog._outcome.variables[0].system, [8, 40], [1, 10, 40])
    dialog.reduce.click()
    settled(qtbot, dialog)
    same_system(dialog._outcome.variables[0].system, minimal(feedback(first.system)).system)
