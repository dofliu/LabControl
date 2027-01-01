"""M6 驗收：由空白畫面建立加熱塊的遲滯溫度控制，選擇加熱功率並分析公差，只用滑鼠與鍵盤。

步驟與數字寫在 ``examples/README.md``，在這裡核對。預期值由 ``test_examples`` 手寫的參數與指數解
計算，不使用本軟體的程式。
"""

import itertools
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_examples import FOLDER, HEATED, heated_block, relay_range
from test_from_blank import assert_same_as_example, hand, window  # noqa: F401
from test_geared_motor_example import blocks, finish, number
from test_main_window import errors  # noqa: F401
from test_spectrum_gui import choose, click, rows
from test_sweep_gui import (
    HIGH,
    LOW,
    MEASURE,
    RESULT_UNIT,
    SIGNAL,
    START,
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
        "遲滯",
        "溫控開關",
        0,
        0,
        {
            "lower": ("59.5", "degC"),
            "upper": ("60.5", "degC"),
            "low_output": ("1", "1"),
            "high_output": ("0", "1"),
        },
    ),
    ("加熱器", "加熱器", 1, 0, {"rated_power": ("25", "W"), "rated_voltage": ("12", "V")}),
    (
        "熱容",
        "鋁塊",
        2,
        0,
        {
            "sizing": "mass",
            "mass": ("202.5", "g"),
            "specific_heat": ("896", "J/(kg*K)"),
            "initial_temperature": ("25", "degC"),
        },
    ),
    ("常數", "室溫", 1, 2, {"value": ("25", "degC")}),
    ("對流", "散熱", 2, 2, {"coefficient": ("10", "W/(m^2*K)"), "area": ("145", "cm^2")}),
    (
        "感測器特性",
        "溫度感測器",
        3,
        0,
        {
            "bias": ("0", "delta_degC"),
            "delay": ("10", "s"),
            "resolution": ("0.0625", "delta_degC"),
            "origin": ("0", "degC"),
            "period": ("1", "s"),
        },
    ),
    ("示波器", "示波器", 4, 0, {"inputs": "4"}),
]
LINKS = """
溫度感測器>溫控開關.u  溫控開關>加熱器.drive  加熱器.q>鋁塊.q1  散熱.q>鋁塊.q2
鋁塊.t>散熱.a  室溫>散熱.b  鋁塊.t>溫度感測器.u
鋁塊.t>示波器.u1  溫度感測器>示波器.u2  加熱器.q>示波器.u3  加熱器.i>示波器.u4
"""
HOTTEST, COLDEST, READY = 62.0, 59.0, 300  # 需求：全程不超過 62 °C，300 s 之後至少 59 °C
# 名稱、對話框的寫法、手算使用的參數、下限與上限
TOLERANCES = [
    ("加熱器：額定功率", "10%", "watts", 22.5, 27.5),
    ("散熱：對流係數", "30%", "coefficient", 7.0, 13.0),
    ("溫度感測器：偏移", "±0.5 delta_degC", "bias", -0.5, 0.5),
]


def section():
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    return text.split("## 加熱塊的溫度控制")[1].split("\n## ")[0]


def table(header):
    lines = section().split(f"| {header} |")[1].split("\n\n")[0].splitlines()[2:]
    return {c[0]: c[1:] for c in ([x.strip() for x in s.strip("|").split("|")] for s in lines)}


def extremes(**changes):
    actual = heated_block(**changes)[0]
    return actual.max(), actual[READY:].min()


def meets(high, low):
    return high <= HOTTEST and low >= COLDEST


def test_temperature_control_from_blank_to_tolerance(window, hand, qtbot, errors):  # noqa: F811
    # 1. 由空白建立，和以 Python 建立的範例檔內容相同，單位檢查沒有不符
    hand.build(BLOCKS, LINKS)
    hand.simulation(solver="rk4", step="1", stop_time="1200")
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert_same_as_example(window, "temperature_control")

    # 2. 執行，和指數解逐點比對，說明中的數字也在這裡核對
    t, found = hand.run()
    actual, _, heating = heated_block()
    np.testing.assert_array_equal(t, np.arange(1201))
    np.testing.assert_allclose(found["鋁塊"] - 273.15, actual, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(found["加熱器：熱流"] > 0, heating)
    switches = np.flatnonzero(np.diff(heating)) + 1
    assert f"第 {switches[0]} s 第一次關閉" in section()
    assert f"約每 {np.mean(np.diff(switches[1::2])):.0f} s 一次" in section()
    high, low = relay_range()
    assert f"最高 {high:.2f} °C、最低 {low:.2f} °C" in section()
    assert f"最高 {actual.max():.2f} °C、最低 {actual[READY:].min():.2f} °C" in section()

    # 3. 掃描加熱器的功率
    window.show_workspace()
    space = window._workspace
    listed = table("額定功率（W）")

    def sweep(dialog):
        write(qtbot, dialog, dialog.params, "加熱器：額定功率", VALUES, ", ".join(listed))
        choose(qtbot, dialog.metrics.cellWidget(0, SIGNAL), "鋁塊")
        choose(qtbot, dialog.metrics.cellWidget(0, MEASURE), "最大值")
        write_metric(qtbot, dialog, 0, RESULT_UNIT, "degC")
        write_metric(qtbot, dialog, 0, HIGH, f"{HOTTEST:g}")
        click(qtbot, dialog.add_metric)
        choose(qtbot, dialog.metrics.cellWidget(1, SIGNAL), "鋁塊")
        choose(qtbot, dialog.metrics.cellWidget(1, MEASURE), "最小值")
        write_metric(qtbot, dialog, 1, RESULT_UNIT, "degC")
        write_metric(qtbot, dialog, 1, LOW, f"{COLDEST:g}")
        write_metric(qtbot, dialog, 1, START, f"{READY}")
        finish(qtbot, dialog)
        cases = rows(dialog)
        assert [f"{float(row[2]):g}" for row in cases] == list(listed)
        for row in cases:
            expected = extremes(watts=float(row[2]))
            assert [float(x) for x in row[3:5]] == pytest.approx(expected, abs=1e-3)
            result = "符合" if meets(*expected) else "不符合"
            assert row[1] == result
            words = [f"{expected[0]:.2f}", f"{expected[1]:.2f}", result]
            assert listed[f"{float(row[2]):g}"] == words
        click(qtbot, dialog.add_button)

    during(qtbot, space.sweep_action, sweep)
    assert len(space.workspace["加熱器_額定功率"].values) == len(listed)

    # 4. 公差：上下限的組合和指數解比對，抽樣的數字和說明相同；校正偏移後再抽樣一次
    told = table("項目")

    def tolerance(dialog):
        choose(qtbot, dialog.kind, Kind.CORNERS.value)
        for name, text, *_ in TOLERANCES:
            write(qtbot, dialog, dialog.params, name, TOLERANCE, text)
        finish(qtbot, dialog)
        ends = [
            extremes(**{p[2]: value for p, value in zip(TOLERANCES, k, strict=True)})
            for k in itertools.product(*((p[3], p[4]) for p in TOLERANCES))
        ]
        shown = blocks(dialog)
        for values, lines in zip(zip(*ends, strict=True), shown, strict=True):
            assert number(lines["最小值"]) == pytest.approx(min(values), abs=1e-3)
            assert number(lines["最大值"]) == pytest.approx(max(values), abs=1e-3)
        check("上下限的組合", shown)

        choose(qtbot, dialog.kind, Kind.SAMPLING.value)
        dialog.count.setValue(100)
        finish(qtbot, dialog)
        shown = blocks(dialog)
        check("抽樣 100 次", shown)
        effects = {k: v for k, v in shown[0].items() if k.endswith("的影響")}
        first = max(effects, key=lambda k: abs(number(effects[k])))
        assert first == "「溫度感測器」的偏移的影響"
        share = re.search(r"(\d+)%", " ".join(effects[first]))[1]
        assert f"占最高溫度的 {share}%" in section()
        before = passed(dialog)

        write(qtbot, dialog, dialog.params, TOLERANCES[2][0], TOLERANCE, "±0.1 delta_degC")
        finish(qtbot, dialog)
        check("校正後抽樣 100 次", blocks(dialog))
        after = passed(dialog)
        assert after > before
        dialog.reject()

    def passed(dialog):
        (total,) = [row for row in rows(dialog) if row[0] == "全部的限制"]
        count, low, high = re.search(r"(\d+)／100 次.*?([\d.]+)% 到 ([\d.]+)%", total[3]).groups()
        assert f"{count} 次（{float(low):.0f}% 到 {float(high):.0f}%）" in section()
        return int(count)

    def check(row, shown):
        for lines, cell in zip(shown, told[row][:2], strict=True):
            low, high = (number(lines[k]) for k in ("最小值", "最大值"))
            assert cell == f"{low:.1f} 到 {high:.1f}", (row, low, high)

    during(qtbot, space.sweep_action, tolerance)
    assert not errors


def test_reference_values_are_the_nominal_ones():
    """手算使用的質量與面積由尺寸求得，須和輸入方塊圖的數值相同。"""
    assert HEATED["mass"] == pytest.approx(0.2025)
    assert HEATED["area"] == pytest.approx(0.0145)
