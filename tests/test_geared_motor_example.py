"""M6 驗收：由空白畫面建立馬達、減速機與轉盤，選擇減速比並分析公差，只用滑鼠與鍵盤。

步驟與數字寫在 ``examples/README.md``，在這裡核對。預期值由 ``test_examples`` 手寫的資料手冊
數值手算，不使用本軟體的程式。
"""

import itertools
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_examples import FOLDER, GEARED, geared_motion, geared_steady
from test_from_blank import assert_same_as_example, hand, window  # noqa: F401
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows
from test_sweep_gui import (
    HIGH,
    LOW,
    MEASURE,
    RESULT_UNIT,
    SIGNAL,
    TOLERANCE,
    VALUES,
    write,
    write_metric,
)
from test_table_gui import during

from labcontrol.apps.sweep_tool import Kind

pytestmark = pytest.mark.filterwarnings("ignore:Function. 'QDrag:DeprecationWarning")

BLOCKS = [
    (
        "步階",
        "電源電壓",
        0,
        0,
        {"initial_value": ("0", "V"), "final_value": ("12", "V"), "step_time": ("20", "ms")},
    ),
    (
        "步階",
        "加工阻力",
        0,
        2,
        {"initial_value": ("0", "N*m"), "final_value": ("0.5", "N*m"), "step_time": ("250", "ms")},
    ),
    (
        "直流馬達",
        "馬達",
        1,
        0,
        {
            "resistance": ("2.18", "ohm"),
            "inductance": ("0.24", "mH"),
            "constant": ("23.4", "mN*m/A"),
            "inertia": ("11.1", "g*cm^2"),
            "static": ("1", "mN*m"),
            "kinetic": ("0.6084", "mN*m"),
            "outside": True,
        },
    ),
    (
        "齒輪",
        "減速機",
        2,
        0,
        {"ratio": "27.6", "load": ("0.002", "kg*m^2"), "efficiency": ("75", "%")},
    ),
    ("示波器", "示波器", 3, 0, {"inputs": "5"}),
]
LINKS = """
電源電壓>馬達.v  馬達.w>減速機.w1  馬達.angle>減速機.angle1  加工阻力>減速機.t2
減速機.t1>馬達.t1  減速機.added>馬達.added  減速機.friction>馬達.friction
減速機.w2>示波器.u1  馬達.i>示波器.u2  馬達.w>示波器.u3  減速機.angle2>示波器.u4
加工阻力>示波器.u5
"""
SLOWEST, MOST_CURRENT = 130.0, 1.25  # 需求：輸出軸至少 130 rpm，電流不超過連續的上限
# 名稱、對話框的寫法、手算使用的參數、下限與上限的倍率
TOLERANCES = [
    ("電源電壓：最終值", "5%", "volts", 0.95, 1.05),
    ("馬達：電樞電阻", "10%", "ohms", 0.9, 1.1),
    ("馬達：馬達常數", "10%", "constant", 0.9, 1.1),
    ("馬達：動摩擦力矩", "50%", "friction", 0.5, 1.5),
    ("減速機：效率", "-10/+0 %", "efficiency", 0.9, 1.0),
]


def section():
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    return text.split("## 馬達經減速機帶動轉盤")[1].split("\n## ")[0]


def table(header):
    """說明中以 ``header`` 開頭的表格：第一欄 → 其餘各欄。"""
    lines = section().split(f"| {header} |")[1].split("\n\n")[0].splitlines()[2:]
    return {c[0]: c[1:] for c in ([x.strip() for x in s.strip("|").split("|")] for s in lines)}


def metrics(qtbot, dialog):
    write_metric(qtbot, dialog, 0, RESULT_UNIT, "rpm")
    write_metric(qtbot, dialog, 0, LOW, f"{SLOWEST:g}")
    click(qtbot, dialog.add_metric)
    choose(qtbot, dialog.metrics.cellWidget(1, SIGNAL), "馬達：電流")
    assert dialog.metrics.cellWidget(1, MEASURE).currentText() == "最終值"
    write_metric(qtbot, dialog, 1, HIGH, f"{MOST_CURRENT:g}")


def finish(qtbot, dialog):
    assert dialog.run_button.isEnabled(), dialog.message.text()
    click(qtbot, dialog.run_button)
    qtbot.waitUntil(lambda: not dialog.busy, timeout=300_000)


def test_geared_motor_from_blank_to_tolerance(window, hand, qtbot, errors):  # noqa: F811
    # 1. 由空白建立，和以 Python 建立的範例檔內容相同，單位檢查沒有不符
    hand.build(BLOCKS, LINKS)
    hand.simulation(solver="rk4", step="0.0001", stop_time="0.6")
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert_same_as_example(window, "geared_motor")

    # 2. 執行，和 SciPy 獨立積分比對；變步長的精確比對在 test_examples
    t, found = hand.run()
    current, speed = geared_motion(t)
    np.testing.assert_allclose(found["馬達：電流"], current, rtol=0, atol=5.5 * 4e-3)
    np.testing.assert_allclose(found["馬達：角速度"], speed, rtol=0, atol=510 * 4e-3)
    assert f"最大約 {current.max():.1f} A" in section()
    assert f"空轉約 {speed.max() * 30 / np.pi:.0f} rpm" in section()

    # 3. 掃描減速比
    window.show_workspace()
    space = window._workspace
    listed = table("減速比")

    def sweep(dialog):
        write(qtbot, dialog, dialog.params, "減速機：減速比", VALUES, ", ".join(listed))
        metrics(qtbot, dialog)
        finish(qtbot, dialog)
        cases = rows(dialog)
        assert [f"{float(row[2]):g}" for row in cases] == list(listed)
        passed = []
        for row in cases:
            expected = geared_steady(ratio=float(row[2]))
            assert [float(x) for x in row[3:5]] == pytest.approx(expected, rel=2e-5)
            good = expected[0] >= SLOWEST and expected[1] <= MOST_CURRENT
            assert (row[1] == "符合") is good
            words = [f"{expected[0]:.0f}", f"{expected[1]:.2f}", row[1]]
            assert listed[f"{float(row[2]):g}"] == words
            passed += [row[2]] * good
        assert passed == ["27.6"]  # 範例檔使用的減速比
        click(qtbot, dialog.add_button)

    during(qtbot, space.sweep_action, sweep)
    assert len(space.workspace["減速機_減速比"].values) == len(listed)

    # 4. 公差：上下限的組合和手算比對，抽樣的數字和說明相同
    told = table("項目")

    def corners(dialog):
        choose(qtbot, dialog.kind, Kind.CORNERS.value)
        for name, text, *_ in TOLERANCES:
            write(qtbot, dialog, dialog.params, name, TOLERANCE, text)
        finish(qtbot, dialog)
        ends = [
            geared_steady(
                ratio=27.6, **{p[2]: GEARED[p[2]] * f for p, f in zip(TOLERANCES, k, strict=True)}
            )
            for k in itertools.product(*((p[3], p[4]) for p in TOLERANCES))
        ]
        shown = blocks(dialog)
        for values, lines in zip(zip(*ends, strict=True), shown, strict=True):
            assert number(lines["最小值"]) == pytest.approx(min(values), rel=2e-5)
            assert number(lines["最大值"]) == pytest.approx(max(values), rel=2e-5)
        check("上下限的組合", shown)

        choose(qtbot, dialog.kind, Kind.SAMPLING.value)
        dialog.count.setValue(100)
        finish(qtbot, dialog)
        shown = blocks(dialog)
        check("抽樣 100 次", shown)
        for lines, name in zip(shown, ("轉速", "電流"), strict=True):
            effects = {k: v for k, v in lines.items() if k.endswith("的影響")}
            first = max(effects, key=lambda k: abs(number(effects[k])))
            assert first == "「馬達」的馬達常數的影響"
            share = re.search(r"(\d+)%", " ".join(effects[first]))[1]
            assert f"{name}的 {share}%" in section()
        (total,) = [row for row in rows(dialog) if row[0] == "全部的限制"]
        passed, low, high = re.search(r"(\d+)／100 次.*?([\d.]+)% 到 ([\d.]+)%", total[3]).groups()
        assert f"有 {passed} 次同時符合兩個限制" in section()
        assert f"{float(low):.0f}% 到 {float(high):.0f}%" in section()
        dialog.reject()

    def check(row, shown):
        for lines, cell in zip(shown, told[row], strict=True):
            digits = 2 if "." in cell else 0
            low, high = (number(lines[k]) for k in ("最小值", "最大值"))
            assert cell.startswith(f"{low:.{digits}f} 到 {high:.{digits}f}"), (cell, low, high)

    during(qtbot, space.sweep_action, corners)
    assert not errors


def number(cells):
    return float(cells[0].split()[0])


def blocks(dialog):
    """公差的表格依指標分段：每段是「項目 → 其餘各欄」，不含全部限制的那一段。"""
    found = {}
    for metric, item, *cells in rows(dialog):
        if metric:
            name = metric
        found.setdefault(name, {})[item] = cells
    return [lines for lines in found.values() if "最小值" in lines]
