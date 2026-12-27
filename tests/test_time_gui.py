"""時間整理的對話框：以滑鼠與鍵盤操作後和手算比對，顯示的程式得到相同的結果。"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication
from test_fit_gui import same_values, write
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows, settled, space  # noqa: F401

from labcontrol.analysis.fitting import fit_polynomial
from labcontrol.analysis.interpolation import Method
from labcontrol.analysis.spectrum import levels
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.time_tool import Kind, TimeSettings, analyse, program, usual_step
from labcontrol.apps.workbench import SettingsError, timed
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature
from labcontrol.gui.time_dialog import TimeDialog

Key = Qt.Key
T = np.arange(2001) / 1000
# 開始時有暫態，1 秒以後是振幅 2 的弦波。
RAW = Variable("加速度", 2 * np.sin(20 * np.pi * T) + 9 * (T < 0.8), "m/s**2", T)
U = 0.25 + np.arange(40) * 0.03
VOLT = Variable("電壓", 3 * U + 1, "V", U)
LAMP = Variable("燈", U > 0.7, None, U)
MODE = Variable("模式", (U > 0.5).astype(int), None, U, enum=EnumSpec("模式", {0: "停", 1: "開"}))
WARM = Variable("溫度", 20 + U, "degC", U, Temperature.ABSOLUTE)
AXES = Variable("三軸", np.stack([k * T for k in range(1, 6)], axis=1), "g", T)
WAVE = Variable("響應", np.exp(1j * T), None, T)


@pytest.fixture
def opened(qtbot):
    def make(*variables, chosen=None, together=()):
        dialog = TimeDialog(variables, chosen, None, together)
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        return dialog

    return make


def tick(qtbot, dialog, name):
    """以滑鼠點選清單中的方塊。"""
    box = dialog.others
    (item,) = box.findItems(name, Qt.MatchFlag.MatchExactly)
    before = item.checkState()
    place = box.visualItemRect(item)
    place.setWidth(24)
    qtbot.mouseClick(box.viewport(), Qt.MouseButton.LeftButton, pos=place.center())
    assert item.checkState() != before
    settled(qtbot, dialog)


def during(qtbot, space, act):  # noqa: F811
    failures = []

    def start():
        dialog = QApplication.activeModalWidget()
        try:
            settled(qtbot, dialog)
            act(dialog)
        except BaseException as error:  # 不可留在對話框的迴圈中
            failures.append(error)
            dialog.reject()

    QTimer.singleShot(0, start)
    space.time_action.trigger()
    if failures:
        raise failures[0]


# --- 完整的流程 ---


def test_transient_is_removed_with_the_mouse(qtbot, space):  # noqa: F811
    space.add_variables((RAW, VOLT))
    space.select({"加速度"})

    def act(dialog):
        assert dialog.source.currentText() == "加速度" and dialog.settings().others == ()
        assert (dialog.start.placeholderText(), dialog.stop.placeholderText()) == ("0", "2")
        write(qtbot, dialog, dialog.start, "1")
        write(qtbot, dialog, dialog.stop, "1.999")
        box = dialog.from_zero  # 只有方塊與文字的位置有作用
        place = QPoint(8, box.height() // 2)
        qtbot.mouseClick(box, Qt.MouseButton.LeftButton, pos=place)
        settled(qtbot, dialog)
        assert rows(dialog) == [["加速度_區段", "2001", "1000", "0", "0.999", "0.001"]]
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    (part,) = space.selected()
    assert part.values == pytest.approx(2 * np.sin(20 * np.pi * np.arange(1000) / 1000), abs=1e-12)
    assert levels(part).rms.values == pytest.approx(2**0.5, rel=1e-12)  # 剛好 10 個週期
    assert part.time[0] == 0.0
    assert part.note == "由「加速度」取出一段時間，1 秒到1.999 秒，時間重新由 0 開始"
    space.undo_action.trigger()
    assert "加速度_區段" not in space.workspace and space.shown == []


def test_aligned_records_can_be_fitted_and_the_program_agrees(qtbot, space):  # noqa: F811
    space.add_variables((AXES, VOLT, RAW))
    space.select({"電壓", "三軸"})  # 一起處理選取的變數

    def act(dialog):
        choose(qtbot, dialog.kind, Kind.ALIGN.value)
        choose(qtbot, dialog.source, "電壓")
        choose(qtbot, dialog.like, "加速度")
        settled(qtbot, dialog)
        assert [row[0] for row in rows(dialog)] == ["電壓_重取樣", "三軸_重取樣", "加速度_重取樣"]
        assert "不在全部變數共同的時段" in dialog.message.text()
        dialog.tabs.setCurrentIndex(1)
        click(qtbot, dialog.copy_button)
        click(qtbot, dialog.add_button)

    during(qtbot, space, act)
    kept = {v.name: v for v in space.selected()}
    volt, axes = kept["電壓_重取樣"], kept["三軸_重取樣"]
    assert (volt.time[0], volt.time[-1], len(volt.time)) == (0.25, 1.42, 1171)
    x = replace(axes, name="x", values=axes.values[:, 1])  # 2t，因此電壓 = 1.5 x + 1
    fit = fit_polynomial(x, volt, 1)
    assert [float(fit[c].value.values) for c in ("c0", "c1")] == pytest.approx([1, 1.5], rel=1e-9)

    console = space.console
    space.console_action.setChecked(True)
    space.select({"電壓", "三軸", "加速度"})
    assert console.send()
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    console.input.paste()
    qtbot.keyClick(console.input, Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: not console.busy, timeout=30_000)
    qtbot.waitUntil(lambda: console.names.count() > 5, timeout=30_000)
    for i in range(console.names.count()):
        item = console.names.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) in kept)
    assert len(console.names.selectedItems()) == 3
    with qtbot.waitSignal(console.fetched, timeout=30_000) as received:
        console.fetched.disconnect(space.add_variables)  # 名稱重複時會詢問
        assert console.fetch()
    for variable in received.args[0]:
        same_values(variable, kept[variable.name])


# --- 程式和計算相同 ---


@pytest.mark.parametrize(
    "source, chosen",
    [
        (RAW, TimeSettings()),
        (RAW, TimeSettings(others=(VOLT, LAMP, AXES), start=0.5, from_zero=True)),
        (WAVE, TimeSettings(stop=1.0)),
        (replace(RAW, time=T - 1), TimeSettings(start=0.0)),  # 0 不是沒有指定
        (VOLT, TimeSettings(Kind.EVEN, (LAMP, MODE, WARM), step=0.01, method=Method.SPLINE)),
        (LAMP, TimeSettings(Kind.ALIGN, (VOLT, RAW), like=RAW, method=Method.MONOTONE)),
        (replace(VOLT, name="select_time"), TimeSettings(start=0.5)),
        (replace(VOLT, name="result"), TimeSettings(Kind.EVEN, step=0.02)),
        (
            replace(VOLT, name="resample"),
            TimeSettings(Kind.ALIGN, like=replace(RAW, name="Method")),
        ),
    ],
)
def test_program_gives_the_same_variables(source, chosen, capsys):
    expected = analyse(source, chosen)
    used = [source, *chosen.others, *([chosen.like] if chosen.like is not None else [])]
    given = {v.name: v for v in used}
    code = program(source, chosen)
    assert all(name in code.splitlines()[0] for name in given)
    names = dict(given)
    for _ in range(2):  # 重複執行時不可用到前一次的結果
        exec(code, names)
        assert all(names[name] is variable for name, variable in given.items())
        for variable in expected.variables:
            same_values(names[variable.name], variable)
    printed = capsys.readouterr().out
    assert all(note in printed for note in expected.notes if "圖" not in note and "畫" not in note)
    assert len(expected.variables) == len(given)


# --- 圖、表格與說明 ---


def test_charts_show_before_and_after():
    outcome = analyse(VOLT, TimeSettings(Kind.EVEN, (AXES, LAMP, WAVE), step=0.1))
    volt, axes, lamp, wave = outcome.charts
    before, after = volt.traces
    assert (volt.title, volt.x_label, volt.y_label) == ("電壓", "時間 (s)", "電壓 (V)")
    assert (before.name, before.marks, after.name, after.marks) == ("原本", False, "結果", True)
    assert np.array_equal(before.x, U) and np.array_equal(before.y, VOLT.values)
    assert after.y == pytest.approx(3 * after.x + 1)
    assert [t.name for t in axes.traces] == [
        f"{name}({k})" for name in ("原本", "結果") for k in (1, 2, 3)
    ]
    old, new = lamp.traces
    assert set(np.unique(old.y)) == {0.0, 1.0} and new.marks
    assert len(new.x) == len(outcome.variables[2].values)  # 只畫點時不需要階梯的轉角
    turn = np.flatnonzero(np.diff(old.y))[0]
    assert old.x[turn] == old.x[turn + 1] == U[U > 0.7][0]  # 階梯，不是斜線
    assert wave.traces == ()
    assert any("「三軸」的圖只畫出前 3 個元素" in n for n in outcome.notes)
    assert any("「響應」是複數" in n for n in outcome.notes)
    assert outcome.variables[1].values.shape[1] == 5


def test_only_the_result_is_drawn_when_time_restarts():
    (chart,) = analyse(LAMP, TimeSettings(start=0.5, from_zero=True)).charts
    (trace,) = chart.traces
    assert trace.name == "結果" and not trace.marks and 0 <= trace.x[0] < 0.03
    assert len(trace.x) == 2 * np.count_nonzero(U >= 0.5) - 1
    many = Variable("多", np.zeros(5000), None, np.arange(5000.0))
    assert not analyse(many, TimeSettings()).charts[0].traces[1].marks


def test_interval_in_the_table():
    uneven = Variable("y", [1.0, 2, 3, 4], None, [0.0, 1, 2, 4])
    found = [analyse(uneven, TimeSettings(stop=s)).rows[0][-1] for s in (4, 2, 0.5)]
    assert found == ["不固定", "1", "—"]


def test_notes_on_the_variables():
    done = analyse(VOLT, TimeSettings(Kind.ALIGN, (LAMP,), like=RAW)).variables
    assert done[0].note == "由「電壓」使用其他變數的時刻，「加速度」，線性"
    assert done[1].note.endswith("沿用前值")
    (one,) = analyse(VOLT, TimeSettings(Kind.EVEN, step=0.5)).variables
    assert one.note == "由「電壓」換成固定的間隔，0.5 秒，線性"


def test_which_variables_can_be_used():
    assert all(timed(v) for v in (RAW, LAMP, MODE, WAVE, AXES))
    assert not timed(Variable("a", [1.0, 2])) and not timed(Variable("a", [], None, []))
    assert usual_step(VOLT) == 0.03 and usual_step(Variable("a", [1.0], None, [0.0])) is None
    with pytest.raises(SettingsError, match="沒有其他變數"):
        analyse(VOLT, TimeSettings(Kind.ALIGN))


# --- 對話框 ---


def test_fields_follow_the_kind_and_the_source(qtbot, opened):
    dialog = opened(RAW, VOLT, LAMP, chosen=VOLT, together=(VOLT, LAMP))
    assert [v.name for v in dialog.settings().others] == ["燈"]
    tick(qtbot, dialog, "加速度")
    assert [row[0] for row in rows(dialog)] == ["電壓_區段", "加速度_區段", "燈_區段"]
    tick(qtbot, dialog, "加速度")
    assert dialog.start.isVisible() and not dialog.step.isVisible()
    write(qtbot, dialog, dialog.start, "x")
    assert "開始「x」不是數字" in dialog.message.text() and not dialog.add_button.isEnabled()

    choose(qtbot, dialog.kind, Kind.EVEN.value)  # 沒有顯示的欄位填錯不影響
    settled(qtbot, dialog)
    assert dialog.step.placeholderText() == "0.03" and dialog.settings().step == 0.03
    assert dialog.step.isVisible() and dialog.method.isVisible() and not dialog.start.isVisible()
    write(qtbot, dialog, dialog.step, "0")
    assert "間隔 0.0 不合規定" in dialog.message.text()
    write(qtbot, dialog, dialog.step, "0.1")
    assert rows(dialog)[0][-1] == "0.1"

    choose(qtbot, dialog.kind, Kind.ALIGN.value)
    settled(qtbot, dialog)
    assert [dialog.like.itemText(i) for i in range(dialog.like.count())] == ["加速度", "燈"]
    choose(qtbot, dialog.like, "燈")
    choose(qtbot, dialog.source, "加速度")
    settled(qtbot, dialog)
    assert dialog.like.currentText() == "燈"  # 仍可使用時保留
    assert dialog.others.item(0).isHidden() and not dialog.others.item(1).isHidden()
    choose(qtbot, dialog.source, "燈")
    settled(qtbot, dialog)
    assert dialog.like.currentText() == "加速度"


def test_single_variable_and_single_sample(qtbot, opened):
    dialog = opened(Variable("a", [1.0], "V", [2.0]))
    assert not dialog.others.isVisible() and rows(dialog)[0][2:] == ["1", "2", "2", "—"]
    choose(qtbot, dialog.kind, Kind.EVEN.value)
    assert "只有一筆資料" in dialog.message.text()
    choose(qtbot, dialog.kind, Kind.ALIGN.value)
    settled(qtbot, dialog)
    assert "沒有其他變數的時刻" in dialog.message.text()


def test_workspace_without_series_explains(space):  # noqa: F811
    space.add_variables((Variable("a", [1.0, 2]),))
    assert not space.arrange_time()
    assert "時間整理使用有時間的資料" in space.shown[0]
