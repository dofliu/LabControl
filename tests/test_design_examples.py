"""M5 驗收：由方塊圖設計控制器，再接回方塊圖模擬，只用滑鼠與鍵盤完成。

步驟寫在 ``examples/README.md``，說明中的數字也在這裡核對。受控體與控制器的參考計算
由手寫的物理參數開始，使用 NumPy、SciPy 與 python-control，不使用本軟體的程式。
"""

import math

import control
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox
from scipy.linalg import expm
from test_examples import (
    AREA,
    FOLDER,
    INPUT,
    OUTLET,
    PERIOD,
    PIPE,
    PUMP,
    VOLTS,
    A,
    B,
    H,
    J,
    K,
    L,
    R,
    tank_levels,
)
from test_from_blank import Key, enter, hand, in_dialog, window, write  # noqa: F401
from test_linearize_gui import INPUT as AS_INPUT
from test_linearize_gui import OUTPUT as AS_OUTPUT
from test_linearize_gui import VALUE, mark, role
from test_linearize_gui import write as write_cell
from test_main_window import errors  # noqa: F401
from test_place_system_gui import nodes
from test_root_locus_gui import fill
from test_spectrum_gui import click as mouse
from test_spectrum_gui import rows, settled
from test_subsystem_view import double_click
from test_system_gui import pick
from test_table_gui import during
from test_wiring import click, middle

from labcontrol.apps.linearize_tool import Role

CROSSOVER, MARGIN = 100.0, 80.0


def push(qtbot, button):
    """按鈕停用時立刻失敗，否則對話框不會關閉，測試會停在這裡。"""
    assert button.isEnabled(), button.window().message.text()
    mouse(qtbot, button)


def shown(dialog):
    """表格的每一列：項目 → 其餘的欄位。"""
    return {row[0]: row[1:] for row in rows(dialog)}


def number(cells):
    return float(cells[0])


# --- 直流馬達速度控制 ---


def motor_transfer(s):
    """電壓到轉速，由電路與運動方程式消去電流。"""
    return K / ((L * s + R) * (J * s + B) + K**2)


def pi_by_hand():
    """離散 PI kp + ki h / (z - 1)，在交越頻率使 C P = -exp(j 相位裕度)；P 以零階保持換算。"""
    z = np.exp(1j * CROSSOVER * H)
    both = expm(H * np.block([[A, INPUT[:, :1]], [np.zeros((1, 3))]]))
    plant = np.linalg.solve(z * np.eye(2) - both[:2, :2], both[:2, 2])[1]
    wanted = -np.exp(1j * math.radians(MARGIN)) / plant
    ki = wanted.imag / (H / (z - 1)).imag
    return wanted.real - ki * (H / (z - 1)).real, ki


def motor_by_hand(kp, ki, target, count=601, parts=10):
    """逐一取樣週期計算，飽和且誤差向外時停止積分；每個週期分成 ``parts`` 段記錄。

    傳回時刻、電壓、電流與轉速。週期內電壓與負載不變，因此矩陣指數是精確解。
    """
    fine = expm(H / parts * np.block([[A, INPUT], [np.zeros((2, 4))]]))
    x, integral, found = np.zeros(2), 0.0, []
    for k in range(count):
        error = (target if k >= 20 else 0) - x[1]
        raw = kp * error + integral
        volts = min(max(raw, -VOLTS), VOLTS)
        if not (abs(raw) >= VOLTS and raw * error > 0):
            integral += H * ki * error
        for _ in range(parts):
            found.append((volts, *x))
            x = fine[:2, :2] @ x + fine[:2, 2:] @ (volts, 0.1 if k >= 350 else 0)
    found = np.array(found[: (count - 1) * parts + 1]).T
    return np.arange(found.shape[1]) * H / parts, *found


def metrics_by_hand(t, y, final):
    """步階後的上升時間、安定時間、超越量 (%)；時刻在兩筆之間以直線內插。"""

    def crossing(level):
        i = int(np.argmax(y >= level))
        return t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])

    last = int(np.flatnonzero(abs(y - final) > 0.02 * final)[-1])
    edge = final * (1.02 if y[last] > final else 0.98)
    settled = t[last] + (edge - y[last]) / (y[last + 1] - y[last]) * (t[last + 1] - t[last])
    return crossing(0.9 * final) - crossing(0.1 * final), settled, (y.max() / final - 1) * 100


def replace_controller(qtbot, window, hand):  # noqa: F811
    """刪除原本的控制器，把加入的 PID 設定上下限後接上。"""
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    hand.key(Key.Key_Home)
    click(hand.view, middle(hand.view, hand.id("速度控制器")))
    hand.key(Key.Key_Delete)
    assert "速度控制器" not in nodes(window)

    def limits(dialog):
        for name, content in (("limit", "both"), ("lower", "-24"), ("upper", "24")):
            enter(qtbot, dialog.form.fields[name], content)

    in_dialog(qtbot, limits, lambda: double_click(hand.view, hand.id("PID")))
    for link in (
        "目標轉速>PID.setpoint",
        "轉速>PID.measurement",
        "PID>電感電壓.u1",
        "PID>示波器.u3",
    ):
        hand.connect(link)


def set_target(qtbot, hand, text):  # noqa: F811
    in_dialog(
        qtbot,
        lambda dialog: enter(qtbot, dialog.form.fields["final_value"], text),
        lambda: double_click(hand.view, hand.id("目標轉速")),
    )


def test_motor_controller_is_designed_from_the_diagram(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
    monkeypatch,
):
    assert window.open_file(FOLDER / "dc_motor_speed.lcmodel")
    window.show_workspace()
    space = window._workspace
    space.shown = errors
    told = {}

    # 1. 由方塊圖得到電壓到轉速的線性系統
    def linearize(dialog):
        mark(qtbot, dialog, "速度控制器", AS_INPUT)
        mark(qtbot, dialog, "轉速", AS_OUTPUT)
        write(dialog.name, "馬達")
        qtbot.keyClick(dialog.name, Key.Key_Return)
        settled(qtbot, dialog)
        told["線性化"] = shown(dialog)
        push(qtbot, dialog.add_button)

    during(qtbot, space.linearize_action, linearize)
    (plant,) = space.selected()
    s = 1j * np.geomspace(0.1, 1e4, 60)
    np.testing.assert_allclose(plant.system.evaluate(s)[..., 0, 0], motor_transfer(s), rtol=1e-9)
    slow, _ = sorted(np.linalg.eigvals(A).real, key=abs)
    assert number(told["線性化"]["極點"]) == pytest.approx(slow, rel=1e-5)  # 最後一列
    assert number(told["線性化"]["穩態增益"]) == pytest.approx(motor_transfer(0), rel=1e-5)

    # 2. 指定交越頻率與相位裕度
    def tune(dialog):
        pick(qtbot, dialog, dialog.kind, "PI")
        pick(qtbot, dialog, dialog.goal, "交越頻率")
        fill(qtbot, dialog, dialog.frequency, "100")
        fill(qtbot, dialog, dialog.margin, "80")
        fill(qtbot, dialog, dialog.period, "0.001")
        told["整定"] = shown(dialog)
        push(qtbot, dialog.place_button)
        push(qtbot, dialog.add_button)

    during(qtbot, space.tuning_action, tune)
    kp, ki = pi_by_hand()
    placed = nodes(window)["PID"].params
    assert (placed["kp"], placed["ki"]) == pytest.approx((kp, ki), rel=1e-9)

    # python-control 由同一組增益求得的裕度
    sampled = control.c2d(control.ss(A, INPUT[:, :1], [[0, 1]], 0), H, "zoh")
    gain_margin, margin, _, crossover = control.margin(
        control.tf([kp, ki * H - kp], [1, -1], H) * sampled
    )
    assert (margin, crossover) == pytest.approx((MARGIN, CROSSOVER), rel=1e-5)
    assert number(told["整定"]["增益裕度"]) == pytest.approx(gain_margin, rel=1e-4)

    # 3. 接回方塊圖
    replace_controller(qtbot, window, hand)
    assert window.messages.text == "檢查完成，沒有發現問題"

    # 4. 模擬並量測，再提高目標轉速
    monkeypatch.setattr(space, "_ask_to_overwrite", lambda _: QMessageBox.StandardButton.Yes)
    for target in (100.0, 200.0):
        set_target(qtbot, hand, f"{target:g}")
        t, y = hand.run()
        times, volts, current, speed = motor_by_hand(kp, ki, target)
        np.testing.assert_allclose(t, times, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y["PID"], volts, rtol=0, atol=24e-5)
        np.testing.assert_allclose(y["電流"], current, rtol=0, atol=12e-5)
        np.testing.assert_allclose(y["轉速"], speed, rtol=0, atol=target * 1e-5)
        told[target] = measure(qtbot, window, space)
        before = (times >= 0.02) & (times <= 0.35)
        expected = metrics_by_hand(times[before] - 0.02, speed[before], target)
        found = [number(told[target][name]) for name in METRICS]
        assert found[:2] == pytest.approx(expected[:2], rel=2e-3)
        assert found[2] == pytest.approx(expected[2], abs=0.01)  # 百分點
        told[target]["最大電壓"] = [f"{volts[before].max():.6g}"]
    assert errors == []

    # 目標 100 rad/s 時沒有飽和，轉速是工作區中預測的步階響應的 100 倍
    predicted = space.workspace["馬達_步階響應"]
    _, volts, _, speed = motor_by_hand(kp, ki, 100.0)
    assert volts[:3501].max() < VOLTS
    n = min(len(predicted.values), 330)
    np.testing.assert_allclose(100 * predicted.values[:n], speed[200::10][:n], atol=1e-3)
    assert motor_by_hand(kp, ki, 200.0)[1].max() == VOLTS
    check_guide(told)


def check_guide(told):
    """範例說明中的數字和畫面上的相同。"""
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    section = text.split("### 直流馬達的 PI 控制器")[1].split("\n### ")[0].split("\n## ")[0]
    first = told["線性化"]["極點"][0].replace("-", "−")
    for value in (told["線性化"]["穩態增益"][0], first):
        assert value in section
    for name, words in (
        ("比例增益 kp", "kp = {}、"),
        ("積分增益 ki", "ki = {}，"),
        ("增益裕度", "增益裕度 {} 倍"),
        ("控制器最大的輸出", "{} × 200 = 39.4 V"),
    ):
        assert words.format(told["整定"][name][0]) in section, name
    table = {
        cells[0]: cells[1:]
        for line in section.splitlines()
        if line.startswith("|")
        for cells in [[c.strip() for c in line.strip("|").split("|")]]
    }
    for name, digits, scale in ((METRICS[0], 1, 1e3), (METRICS[1], 1, 1e3), (METRICS[2], 1, 1)):
        numbers = [told["整定"][name], told[100.0][name], told[200.0][name]]
        assert table[name] == [f"{number(cells) * scale:.{digits}f}" for cells in numbers], name
    assert table["最大電壓"][1:] == [f"{number(told[t]['最大電壓']):.1f}" for t in (100.0, 200.0)]


METRICS = ("上升時間（10% 到 90%）", "安定時間（±2%）", "超越量")


def measure(qtbot, window, space):  # noqa: F811
    """取得模擬結果，以時域分析量測加上負載之前的響應。"""
    window.show_workspace()
    space.activateWindow()
    space.result_action.trigger()
    space.select({"示波器_轉速"})
    told = {}

    def act(dialog):
        assert dialog.source.currentText() == "示波器_轉速"
        assert dialog.command.currentText().startswith("示波器_目標轉速")
        fill(qtbot, dialog, dialog.stop, "0.35")
        told.update(shown(dialog))
        dialog.reject()

    during(qtbot, space.response_action, act)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    return told


# --- 雙水槽液位控制 ---

LEVEL_CROSSOVER, LEVEL_MARGIN = 0.02, 60.0


def tanks_by_hand(level):
    """平衡時的進水量、上游水位，以及對上游與下游水位線性化的矩陣。"""
    flow = OUTLET * math.sqrt(level)
    pipe, outlet = PIPE**2 / (2 * flow), OUTLET**2 / (2 * flow)  # 流量對水位（差）的斜率
    a = np.array([[-pipe, pipe], [pipe, -pipe - outlet]]) / AREA
    return flow, level + (flow / PIPE) ** 2, a, np.array([[1 / AREA], [0]])


def pi_from(a, b, crossover, margin, h):
    """使 C P = -exp(j 相位裕度) 的離散 PI；輸出是第二個狀態。"""
    z = np.exp(1j * crossover * h)
    both = expm(h * np.block([[a, b], [np.zeros((1, 3))]]))
    plant = np.linalg.solve(z * np.eye(2) - both[:2, :2], both[:2, 2])[1]
    wanted = -np.exp(1j * math.radians(margin)) / plant
    ki = wanted.imag / (h / (z - 1)).imag
    return wanted.real - ki * (h / (z - 1)).real, ki


def assert_tanks(window, t, found, expected):
    """範例的步長 0.5 s，每兩筆是一個取樣週期。"""
    np.testing.assert_allclose(t[::2], np.arange(4001), rtol=0, atol=1e-9)
    inflow, upper, lower = expected
    np.testing.assert_allclose(found["上游水位"][::2], upper, rtol=0, atol=2e-5)
    np.testing.assert_allclose(found["下游水位"][::2], lower, rtol=0, atol=1e-5)
    flows = window._execution.simulation.result["流量波形"]
    pump = next(s.values for s in flows.series if s.name == "水位控制器")
    np.testing.assert_allclose(pump[::2], inflow, rtol=0, atol=PUMP * 1e-4)


@pytest.mark.filterwarnings("ignore:stability_margins")  # python-control 改用另一種算法
def test_tank_controller_is_designed_at_the_equilibrium(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
    monkeypatch,
):
    assert window.open_file(FOLDER / "two_tank_level.lcmodel")
    window.show_workspace()
    space = window._workspace
    space.shown = errors
    monkeypatch.setattr(space, "_ask_to_overwrite", lambda _: QMessageBox.StandardButton.Yes)
    told = {}

    def change(name, **values):
        def act(dialog):
            for param, content in values.items():
                enter(qtbot, dialog.form.fields[param], content)

        window.activateWindow()
        qtbot.waitUntil(window.isActiveWindow)
        window.views.setCurrentWidget(window.diagram)
        in_dialog(qtbot, act, lambda: double_click(hand.view, hand.id(name)))

    def simulate(label, kp, ki, target):
        t, y = hand.run()
        expected = tank_levels(kp, ki, target)
        assert_tanks(window, t, y, expected)
        told[label] = measure_level(qtbot, window, space, target)
        inflow, _, lower = expected
        share = (lower[1500:3001] - 0.25) / (target - 0.25)
        by_hand = metrics_by_hand(np.arange(1501.0), share, 1.0)
        found = [number(told[label][name]) for name in METRICS]
        assert found[:2] == pytest.approx(by_hand[:2], abs=0.5)  # s
        assert found[2] == pytest.approx(by_hand[2], abs=0.02)  # 百分點
        told[label]["最大進水量"] = [f"{inflow[1500:3001].max():.6g}"]
        told[label]["最低水位"] = [f"{lower[3000:].min():.6g}"]

    # 1. 原本的增益
    simulate("原本", 5e-4, 5e-6, 0.3)

    # 2. 尋找下游水位停在 0.25 m 的平衡點，並在該處線性化
    def linearize(dialog):
        mark(qtbot, dialog, "水位控制器", AS_INPUT)
        mark(qtbot, dialog, "下游水位", AS_OUTPUT)
        role(qtbot, dialog, "水位控制器", Role.FREE)
        role(qtbot, dialog, "下游水位", Role.WANTED)
        write_cell(qtbot, dialog, dialog.signals, "下游水位", VALUE, "0.25")
        write(dialog.name, "水槽")
        qtbot.keyClick(dialog.name, Key.Key_Return)
        settled(qtbot, dialog)
        told["線性化"] = shown(dialog)
        told["極點"] = sorted(float(r[1]) for r in rows(dialog) if r[0] == "極點")
        push(qtbot, dialog.add_button)

    during(qtbot, space.linearize_action, linearize)
    (plant,) = space.selected()
    flow, upper, a, b = tanks_by_hand(0.25)
    s = 1j * np.geomspace(1e-5, 1, 60)
    exact = np.array([np.linalg.solve(v * np.eye(2) - a, b)[1, 0] for v in s])
    np.testing.assert_allclose(plant.system.evaluate(s)[..., 0, 0], exact, rtol=1e-6)
    assert number(told["線性化"]["輸入 1"]) == pytest.approx(flow, rel=1e-5)
    assert number(told["線性化"]["狀態 1"]) == pytest.approx(upper, rel=1e-5)
    assert told["極點"] == pytest.approx(sorted(np.linalg.eigvals(a)), rel=1e-5)
    gain = 2 * math.sqrt(0.25) / OUTLET  # 平衡時水位 = (流量 / 係數)²，對流量微分
    assert number(told["線性化"]["穩態增益"]) == pytest.approx(gain, rel=1e-5)

    # 3. 整定
    def tune(dialog):
        pick(qtbot, dialog, dialog.kind, "PI")
        pick(qtbot, dialog, dialog.goal, "交越頻率")
        fill(qtbot, dialog, dialog.frequency, "0.02")
        fill(qtbot, dialog, dialog.margin, "60")
        fill(qtbot, dialog, dialog.period, "1")
        told["整定"] = shown(dialog)
        push(qtbot, dialog.add_button)

    during(qtbot, space.tuning_action, tune)
    texts = [told["整定"][name][0] for name in ("比例增益 kp", "積分增益 ki")]
    kp, ki = (float(text) for text in texts)
    assert (kp, ki) == pytest.approx(pi_from(a, b, LEVEL_CROSSOVER, LEVEL_MARGIN, PERIOD), rel=1e-5)
    sampled = control.c2d(control.ss(a, b, [[0, 1]], 0), PERIOD, "zoh")
    gain_margin, margin, _, crossover = control.margin(
        control.tf([kp, ki * PERIOD - kp], [1, -1], PERIOD) * sampled
    )
    assert (margin, crossover) == pytest.approx((LEVEL_MARGIN, LEVEL_CROSSOVER), rel=1e-4)
    assert number(told["整定"]["增益裕度"]) == pytest.approx(gain_margin, rel=1e-4)

    # 4. 把增益填入原本的控制器，連線與上下限不變
    change("水位控制器", kp=texts[0], ki=texts[1])
    placed = nodes(window)["水位控制器"].params
    assert (placed["kp"], placed["ki"], placed["lower"], placed["upper"]) == (kp, ki, 0, PUMP)
    simulate("小", kp, ki, 0.3)

    # 5. 較大的改變
    change("目標水位", final_value="0.4")
    simulate("大", kp, ki, 0.4)
    assert errors == []
    check_tank_guide(told)


def check_tank_guide(told):
    """範例說明中的數字和畫面上的相同。"""
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    section = text.split("### 雙水槽的水位控制器")[1].split("\n### ")[0].split("\n## ")[0]
    line, tuned = told["線性化"], told["整定"]
    slow, fast = (f"{-pole:.6g}" for pole in reversed(told["極點"]))
    for words in (
        f"進水量是 {line['輸入 1'][0]} m³/s、上游水位是 {line['狀態 1'][0]} m",
        f"穩態增益是 {line['穩態增益'][0]} m/(m³/s)",
        f"極點在 −{slow} 與 −{fast} rad/s",
        f"時間常數約 {1 / float(slow):.0f} 與 {1 / float(fast):.0f} 秒",
        f"kp = {tuned['比例增益 kp'][0]}、ki = {tuned['積分增益 ki'][0]}，",
        f"增益裕度 {tuned['增益裕度'][0]} 倍",
        f"最低 {number(told['小']['最低水位']) * 100:.1f} cm",
        f"{tuned['控制器最大的輸出'][0]} × 0.15 + 0.0001 = 0.0002635 m³/s",
    ):
        assert words in section, words
    before = f"{number(told['原本']['最低水位']) * 100:.1f} cm"
    assert f"原本的增益是 {before}" in section
    # 改變 1 cm 時的超越量，由另外的積分計算
    gains = (number(tuned["比例增益 kp"]), number(tuned["積分增益 ki"]))
    lower = tank_levels(*gains, 0.26, 2500)[2][1500:]
    assert f"改變 1 cm 時模擬是 {(lower.max() - 0.26) / 0.01 * 100:.1f}%" in section
    assert 0.00109 * 0.15 + 0.0001 == pytest.approx(0.0002635)
    table = {
        cells[0]: cells[1:]
        for row in section.splitlines()
        if row.startswith("|")
        for cells in [[c.strip() for c in row.strip("|").split("|")]]
    }
    columns = [told[name] for name in ("原本", "整定", "小", "大")]
    for name, digits in zip(METRICS, (0, 0, 1), strict=True):
        assert table[name] == [f"{number(c[name]):.{digits}f}" for c in columns], name
    pumps = [f"{number(told[n]['最大進水量']) * 1e4:.2f}" for n in ("原本", "小", "大")]
    assert [table["最大進水量"][i] for i in (0, 2, 3)] == pumps


def measure_level(qtbot, window, space, target):  # noqa: F811
    """取得模擬結果，以時域分析量測另外的用水之前的響應。"""
    window.show_workspace()
    space.activateWindow()
    space.result_action.trigger()
    space.select({"示波器_下游水位"})
    told = {}

    def act(dialog):
        assert dialog.source.currentText() == "示波器_下游水位"
        assert dialog.command.currentText().startswith("示波器_目標水位")
        fill(qtbot, dialog, dialog.stop, "3000")
        fill(qtbot, dialog, dialog.initial, "0.25")
        fill(qtbot, dialog, dialog.final, f"{target:g}")
        told.update(shown(dialog))
        dialog.reject()

    during(qtbot, space.response_action, act)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    return told
