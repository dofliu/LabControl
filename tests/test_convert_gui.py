"""轉換寫法的對話框：以滑鼠操作後和手算比對，顯示的程式在主控台中得到相同的結果。"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_main_window import errors  # noqa: F401
from test_namedsystem import same_system
from test_root_locus_gui import named_rows
from test_spectrum_gui import click, rows, settled, space  # noqa: F401
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import Form, state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.convert_tool import ConvertSettings, analyse, program
from labcontrol.apps.system_tool import block_of
from labcontrol.gui.convert_dialog import ConvertDialog

POLYNOMIALS, ROOTS, MATRICES = Form.POLYNOMIALS, Form.ROOTS, Form.MATRICES
MOTOR = NamedSystem("馬達", transfer_function([3], [1, 3, 2]))  # 3 / ((s + 1)(s + 2))
SPRING = NamedSystem("彈簧", state_space([[0, 1], [-5, -2]], [0, 1], [6, 2]))
ZEROS = NamedSystem("控制器", zero_pole_gain([-3], [-1 + 2j, -1 - 2j], 2))
TWO = NamedSystem("T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]]))
DISCRETE = NamedSystem("D", transfer_function([1, 0.5], [1, -1.5, 0.56], 0.1))


@pytest.fixture
def opened(qtbot):
    def make(*items, chosen=None):
        dialog = ConvertDialog(items, chosen)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


# --- 完整的流程 ---


def test_convert_by_mouse_and_the_same_result_in_the_console(qtbot, space):  # noqa: F811
    space.add_variables((MOTOR, Variable("x", [1.0, 2.0]), SPRING))
    space.select({"x", "彈簧"})

    def act(dialog):
        assert dialog.source.currentText() == "彈簧" and dialog.element.isHidden()
        # (2 s + 6) / (s² + 2 s + 5)
        assert dialog.target.currentData() is POLYNOMIALS
        shown = {row[0]: row[2] for row in rows(dialog)}
        assert float(shown["分子 s 的係數"]) == pytest.approx(2)
        assert float(shown["分母 常數項"]) == pytest.approx(5)
        pick(qtbot, dialog, dialog.target, ROOTS.value)
        found = dialog._outcome.variables[0].system.as_roots()
        assert found[0] == pytest.approx([-3]) and found[2] == pytest.approx(2)
        assert found[1] == pytest.approx([-1 - 2j, -1 + 2j])
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space.convert_action, act)
    (result,) = space.selected()
    assert result.name == "彈簧_零極點" and result.system.form is ROOTS
    assert result.note == "「彈簧」由狀態空間換成零點與極點"

    console = space.console
    space.console_action.setChecked(True)
    space.select({"彈簧"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    items = []

    def listed():
        every = [console.names.item(i) for i in range(console.names.count())]
        items[:] = [i for i in every if i.data(Qt.ItemDataRole.UserRole) == result.name]
        return not console.busy and len(items) == 1

    qtbot.waitUntil(listed, timeout=30_000)
    space.select({result.name})
    space.remove_action.trigger()
    assert result.name not in space.workspace
    items[0].setSelected(True)
    click(qtbot, console.fetch_button)
    qtbot.waitUntil(lambda: result.name in space.workspace, timeout=30_000)
    same_system(result.system, space.workspace[result.name].system)
    assert space.shown == []


def test_without_systems_the_reason_is_explained(space):  # noqa: F811
    space.convert_action.trigger()
    assert len(space.shown) == 1 and "沒有線性系統" in str(space.shown[0])


def test_button_is_on_the_toolbar_and_in_the_menu(space):  # noqa: F811
    assert len(space.convert_action.associatedObjects()) >= 2
    keys = [a.shortcut().toString() for a in space._designs]
    assert len(set(keys)) == len(keys)


# --- 對話框 ---


def test_first_choice_differs_from_the_source(qtbot, opened):
    dialog = opened(MOTOR, SPRING, ZEROS)
    assert dialog.target.currentData() is ROOTS and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.source, "控制器")
    assert dialog.target.currentData() is POLYNOMIALS and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.target, MATRICES.value)
    pick(qtbot, dialog, dialog.source, "馬達")  # 仍然適用的選擇不改變
    assert dialog.target.currentData() is MATRICES and dialog.add_button.isEnabled()
    pick(qtbot, dialog, dialog.target, POLYNOMIALS.value)
    assert "已經是轉移函數" in dialog.message.text() and not dialog.add_button.isEnabled()


def test_several_paths(qtbot, opened):
    dialog = opened(MOTOR, TWO, chosen=TWO)
    pick(qtbot, dialog, dialog.element, "輸入 2 到輸出 2")  # 3 / (s + 5)，另有極點 -1
    (part,) = dialog._outcome.variables
    assert part.name == "T_2_2_轉移函數" and part.note == (
        "「T」的輸入 2 到輸出 2由狀態空間換成轉移函數"
    )
    assert part.system.numerator == pytest.approx([3, 3])
    assert part.system.denominator == pytest.approx([1, 6, 5])
    text = dialog.message.text()
    assert "只轉換選擇的路徑" in text and "組合系統" in text and "和零點相消" in text
    pick(qtbot, dialog, dialog.target, MATRICES.value)
    assert "已經是狀態空間" in dialog.message.text()


# --- 表格 ---


def test_table_of_each_form():
    found = analyse(DISCRETE, ConvertSettings(ROOTS))
    assert named_rows(found, "寫法") == [("轉移函數", "零點與極點", "")]
    assert [r[:2] for r in named_rows(found, "極點")] == [("0.7", "0.7"), ("0.8", "0.8")]
    assert named_rows(found, "零點") == [("-0.5", "-0.5", "")]
    assert named_rows(found, "倍率")[0][1] == "1"
    assert float(named_rows(found, "頻率響應的差距")[0][1]) < 1e-9
    back = analyse(found.variables[0], ConvertSettings(POLYNOMIALS))
    wanted = [
        ("分子 z", 1),
        ("分子 常", 0.5),
        ("分母 z^2", 1),
        ("分母 z ", -1.5),
        ("分母 常", 0.56),
    ]
    given = [row for row in back.rows if row[0].startswith("分")]
    assert len(given) == 5
    for row, (name, value) in zip(given, wanted, strict=True):
        assert row[0].startswith(name) and float(row[2]) == pytest.approx(value)
    matrices = analyse(MOTOR, ConvertSettings(MATRICES))
    assert named_rows(matrices, "A 第 1 列")[0][1] == "-3  1"
    assert named_rows(matrices, "A 第 2 列")[0][1] == "-2  0"
    assert named_rows(matrices, "B 第 2 列")[0][1] == "3"
    assert [c.title for c in matrices.charts] == ["極零點圖"]
    twice = analyse(NamedSystem("G", transfer_function([1], [1, 2, 1])), ConvertSettings(ROOTS))
    assert named_rows(twice, "極點") == [("-1（重複 2 次）", "-1（重複 2 次）", "")]
    pairs = named_rows(analyse(SPRING, ConvertSettings(ROOTS)), "極點")
    assert pairs == [("-1 ± 2j", "-1 ± 2j", "")]


def test_large_matrices_are_not_listed():
    for order, listed in ((10, True), (11, False)):
        item = NamedSystem("G", transfer_function([1], np.poly(-np.arange(1.0, order + 1))))
        found = analyse(item, ConvertSettings(MATRICES))
        assert bool(named_rows(found, "A 第 1 列")) is listed
        assert bool(named_rows(found, "矩陣")) is not listed
    assert named_rows(found, "矩陣")[0][1] == "11 個狀態"


def test_changed_stability_is_reminded():
    """直接指定的極點 -1e-15 沒有誤差；換成多項式後，已經無法和 0 分辨。"""
    item = NamedSystem("G", zero_pole_gain([], [-1e-15, -1], 1))
    found = analyse(item, ConvertSettings(POLYNOMIALS))
    assert named_rows(found, "穩定性") == [("穩定", "臨界", "")]
    assert "由穩定變成臨界" in found.notes[0]
    assert not any(
        "變成" in n and "穩定性" in n for n in analyse(MOTOR, ConvertSettings(ROOTS)).notes
    )


def test_converted_system_becomes_another_block():
    kind, params = block_of(analyse(SPRING, ConvertSettings(POLYNOMIALS)).variables[0])
    assert kind.endswith("continuous.transfer_function")
    assert params["numerator"] == pytest.approx([2, 6])
    assert block_of(analyse(MOTOR, ConvertSettings(MATRICES)).variables[0])[0].endswith(
        "continuous.state_space"
    )


# --- 對應的 Python 程式 ---


@pytest.mark.parametrize(
    ("item", "place"),
    [
        (NamedSystem("convert", MOTOR.system), (0, 0)),  # 和函式的名稱相同
        (NamedSystem("Form", SPRING.system), (0, 0)),
        (NamedSystem("part", TWO.system), (1, 0)),
        (ZEROS, (0, 0)),
        (DISCRETE, (0, 0)),
    ],
)
@pytest.mark.parametrize("form", list(Form))
def test_program_gives_the_same_result(item, place, form, capsys):
    if item.system.form is form:  # 相同的寫法不能轉換
        return
    settings = ConvertSettings(form, place)
    known = {item.name: item.system}
    exec(program(item, settings), known)
    outcome = analyse(item, settings)
    (result,) = outcome.variables
    same_system(result.system, known[result.name])
    printed = float(capsys.readouterr().out.strip().splitlines()[-1].split(" ")[-1])
    shown = named_rows(outcome, "頻率響應的差距")[0][1]
    assert float(shown) == pytest.approx(printed, rel=1e-5)
