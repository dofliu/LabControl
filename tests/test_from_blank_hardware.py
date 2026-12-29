"""由空白畫面，只用滑鼠與鍵盤完成溫度與馬達兩個控制系統，再接上控制板（M7a 驗收）。

同一個模型依序以三種方式執行：模擬值、即時讀寫控制板的腳位、由控制板計算控制器。控制板是在 simavr
中執行的 Uno 韌體執行檔，腳位外接的受控體由測試計算，增益故意和模型不同，才能確認使用的是讀值。
**沒有使用任何實際的控制板。** 控制器與受控體都另外手寫，不經過模擬引擎。
"""

import math
import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("serial")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog
from test_board_gui import choose as choose_port
from test_board_gui import enable
from test_board_gui import read as read_channels
from test_device_gui import click as push
from test_device_gui import enter as fill_in
from test_device_gui import messages
from test_device_gui import set_up as set_up_device
from test_firmware import burn, uno, uno_library  # noqa: F401
from test_from_blank import described, hand, recorded, window  # noqa: F401
from test_hw_check import UnoBoard
from test_lockstep_gui import connect as connect_controller
from test_lockstep_gui import leave, no_ports, set_up, texts  # noqa: F401
from test_main_window import WAIT, unlimited, wait_for
from test_serial import every_port_is_closed  # noqa: F401
from test_wiring import CTRL, PLAIN, click, middle

from labcontrol.engine.execution import RunState

Key = Qt.Key
T = 0.05  # 取樣週期（秒）
EVERY = 5  # 每個取樣週期的步數
STEP = "0.01"
PERIOD = ("50", "ms")
LSB = 5 / 1024  # Uno 類比輸入的解析度（V）


class Thermostat:
    """遲滯控制：低於目標 1 K 以上時加熱，高於 1 K 以上時停止。"""

    def __init__(self):
        self.on = False

    def __call__(self, k, value):
        error = 30 - value
        self.on = error >= 1 or (self.on and error > -1)
        return 0.8 if self.on else 0.0


class SpeedPI:
    """PI 控制，占空比 0 到 1，到達上下限時不再往外累積。目標在 0.2 秒由 0 變成 150 rad/s。"""

    KP, KI = 0.004, 0.016

    def __init__(self):
        self.integral = 0.0

    def __call__(self, k, value):
        error = (150 if k * T >= 0.2 - 1e-9 else 0) - value
        raw = self.KP * error + self.integral
        if not (raw >= 1 and error > 0 or raw <= 0 and error < 0):
            self.integral += T * self.KI * error
        return min(max(raw, 0.0), 1.0)


class Body:
    """受控體 gain ÷ ∏(τs + 1)，輸入在兩次更新之間不變；以部分分式的解析解前進。"""

    def __init__(self, gain, lags):
        self.gain, self.lags = gain, lags
        self.weights = [math.prod(a / (a - b) for b in lags if b != a) for a in lags]
        self.modes = [0.0] * len(lags)

    @property
    def value(self):
        return self.gain * sum(w * x for w, x in zip(self.weights, self.modes, strict=True))

    def move(self, duty, dt):
        self.modes = [
            x + (duty - x) * -math.expm1(-dt / lag)
            for x, lag in zip(self.modes, self.lags, strict=True)
        ]


class Rig:
    """接在 Uno 腳位上的受控體與感測器，並記錄腳位實際的占空比。"""

    def __init__(self, case):
        self.case, self.body = case, Body(case.real_gain, case.lags)
        self.at = None
        self.duties = []

    def __call__(self, uno):  # noqa: F811
        now = uno.clock()
        duty = uno.pin(self.case.pwm) or 0.0  # 高阻抗時不導通
        if self.at is not None:
            self.body.move(self.duties[-1], now - self.at)
        self.at = now
        self.duties.append(duty)
        uno.analog(self.case.analog, self.body.value * self.case.volts)


@dataclass(frozen=True)
class Case:
    blocks: list
    links: str
    group: tuple[str, ...]  # 收成控制器子系統的模組
    controller: type
    gain: float  # 模型的受控體
    real_gain: float  # 腳位外接的受控體
    lags: tuple[float, ...]
    volts: float  # 感測器：每單位幾伏特
    pwm: int
    analog: int
    maximum: float  # 裝置設定的占空比上限


HEATER = Case(
    [
        ("常數", "目標溫升", 0, 0, {"value": ("30", "delta_degC")}),
        ("加減", "溫度誤差", 1, 0, {"signs": "+-"}),
        (
            "遲滯",
            "加熱開關",
            2,
            0,
            {"lower": "-1", "upper": "1", "low_output": "0", "high_output": "0.8"},
        ),
        ("PWM 輸出", "加熱器", 3, 0, {"channel": "PWM3", "period": PERIOD}),
        ("轉移函數", "溫升", 4, 0, {"numerator": "60", "denominator": "1.5, 1"}),
        ("增益", "感測器", 4, 2, {"gain": "0.05"}),
        ("類比輸入", "感測電壓", 3, 2, {"channel": "AI0", "period": PERIOD}),
        ("增益", "換算", 2, 2, {"gain": "20"}),
        ("示波器", "示波器", 5, 1, {"inputs": "3"}),
    ],
    """
    目標溫升>溫度誤差.u1  換算>溫度誤差.u2  溫度誤差>加熱開關.u  加熱開關>加熱器.u
    加熱器>溫升.u  溫升>感測器.u  感測器>感測電壓.u  感測電壓>換算.u
    換算>示波器.u1  加熱器>示波器.u2  溫升>示波器.u3
    """,
    ("溫度誤差", "加熱開關"),
    Thermostat,
    60,
    66,
    (1.5,),
    0.05,
    3,
    0,
    0.6,
)
MOTOR = Case(
    [
        ("步階", "目標轉速", 0, 0, {"final_value": ("150", "rad/s"), "step_time": ("0.2", "s")}),
        (
            "PID",
            "速度控制",
            1,
            0,
            {
                "timing": "discrete",
                "period": PERIOD,
                "kp": str(SpeedPI.KP),
                "ki": str(SpeedPI.KI),
                "limit": "both",
                "lower": "0",
                "upper": "1",
            },
        ),
        ("PWM 輸出", "驅動器", 2, 0, {"channel": "PWM9", "period": PERIOD}),
        ("轉移函數", "轉速", 3, 0, {"numerator": "250", "denominator": "0.005, 0.27, 1"}),
        ("增益", "轉速計", 3, 2, {"gain": "0.016"}),
        ("類比輸入", "轉速電壓", 2, 2, {"channel": "AI1", "period": PERIOD}),
        ("增益", "換算", 1, 2, {"gain": "62.5"}),
        ("示波器", "示波器", 4, 1, {"inputs": "3"}),
    ],
    """
    目標轉速>速度控制.setpoint  換算>速度控制.measurement  速度控制>驅動器.u  驅動器>轉速.u
    轉速>轉速計.u  轉速計>轉速電壓.u  轉速電壓>換算.u
    換算>示波器.u1  驅動器>示波器.u2  轉速>示波器.u3
    """,
    ("換算", "速度控制"),
    SpeedPI,
    250,
    220,
    (0.25, 0.02),
    0.016,
    9,
    1,
    1.0,
)


def exact(case, count):
    """模型的精確離散解：每個取樣時刻的量測值與命令。"""
    body, controller, rows = Body(case.gain, case.lags), case.controller(), []
    for k in range(count):
        rows.append((body.value, controller(k, body.value)))
        body.move(rows[-1][1], T)
    return np.array(rows)


def samples(window):  # noqa: F811
    """每個取樣時刻的量測值與命令。"""
    t, found = recorded(window)
    values = list(found.values())
    t = t[::EVERY]
    np.testing.assert_allclose(t, np.arange(len(t)) * T, rtol=0, atol=1e-9)
    return np.column_stack([values[0][::EVERY], values[1][::EVERY]])


@pytest.fixture
def attach():
    """以 simavr 中的 Uno 作為控制板；最後一定拔除。"""
    boards = []

    def attach(uno, circuit):  # noqa: F811
        boards.append(UnoBoard(uno, circuit))
        return boards[-1]

    yield attach
    for board in boards:
        board.unplug()


def focus(qtbot, window):  # noqa: F811
    """offscreen 沒有視窗管理員，對話框關閉後不會自動回到主視窗，快速鍵因此沒有作用。"""
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)


def use_pins(qtbot, window, case, board):  # noqa: F811
    """由裝置介面連接控制板；通道名稱和模型相同，因此只須填寫限制。"""

    def act(dialog):
        try:
            choose_port(dialog, board.port)
            read_channels(qtbot, dialog)
            limit = {"safe": "0", "maximum": str(case.maximum), "rate": "不限制"}
            fill_in(dialog, **{f"PWM{case.pwm}": limit})
            assert "設定沒有問題" in dialog.message.text()
            push(qtbot, dialog.connect_button)
        finally:
            if dialog.isVisible():
                dialog.reject()

    set_up_device(qtbot, window, act)
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert bar.mode.text() == "實機（尚未實機驗證）" and bar.output.text() == "輸出關閉"
    focus(qtbot, window)


def assert_controlled(rows, case):
    """以手寫的控制器由實際的讀值重算，每一個命令都相同；讀值是類比輸入的整數倍。"""
    controller = case.controller()
    expected = [controller(k, value) for k, value in enumerate(rows[:, 0])]
    np.testing.assert_allclose(rows[:, 1], expected, rtol=0, atol=1e-6)
    counts = rows[:, 0] * case.volts / LSB
    np.testing.assert_allclose(counts, np.round(counts), rtol=0, atol=1e-3)


def assert_driven(rig, rows, case):
    """腳位只出現過關閉，或模型的命令套用上限後的占空比（8 位元）。"""
    sent = {round(min(u, case.maximum) * 255) for u in rows[:, 1]} | {0}
    assert {round(duty * 255) for duty in rig.duties} <= sent


def build(hand, qtbot, case, stop):  # noqa: F811
    hand.build(case.blocks, case.links)
    hand.simulation(solver="rk4", step=STEP, stop_time=stop)
    # 只有「無法檢查單位是否相符」的提示：遲滯、PID 與感測器的增益只填數字，不知道單位。
    hints = re.findall(r"^\[(.+?)\].*：(.*)", hand.window.messages.text, re.MULTILINE)
    assert hints and all(kind == "提示" and "無法檢查" in text for kind, text in hints)
    hand.run()
    rows = samples(hand.window)
    # RK4 的誤差約是 (0.01 ÷ 0.02)^5 ÷ 120，只出現在馬達最快的時間常數。
    np.testing.assert_allclose(rows, exact(case, len(rows)), rtol=0, atol=2e-2)
    return rows


def compute_on_board(hand, qtbot, case, attach, burn, tmp_path, monkeypatch):  # noqa: F811
    """把控制器收成子系統、儲存程式並燒錄，再由控制板計算；腳位全部維持高阻抗。"""
    window, target = hand.window, tmp_path / "controller.cpp"  # noqa: F811
    hand.key(Key.Key_Home)
    for i, name in enumerate(case.group):
        click(hand.view, middle(hand.view, hand.id(name)), CTRL if i else PLAIN)
    hand.key(Key.Key_G, CTRL)
    hand.run()
    before = samples(window)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))
    set_up(qtbot, window, lambda dialog: push(qtbot, dialog.save_button))
    chip = burn(SimpleNamespace(source=target.read_text(encoding="utf-8")))
    board = attach(chip, lambda _: None)
    connect_controller(qtbot, window, board.port)
    focus(qtbot, window)
    assert window.board_bar.connected and texts(window) == ""
    hand.run()
    assert window.board_bar.lockstep.steps == len(before)
    after = samples(window)
    np.testing.assert_allclose(after, before, rtol=0, atol=2e-4)  # 控制板使用單精度
    assert after[:, 1].max() > 0.5  # 確實有控制
    leave(qtbot, window)
    assert all(chip.pin(pin) is None for pin in range(2, 14))


def test_heater_from_blank(hand, qtbot, uno, attach, burn, tmp_path, monkeypatch):  # noqa: F811
    """溫度控制：執行後才啟用輸出，命令停在上限；緊急停止後腳位立即關閉，加熱器冷卻。"""
    window, case, rig = hand.window, HEATER, Rig(HEATER)  # noqa: F811
    build(hand, qtbot, case, "5")
    content = described(window._opened.model)
    hand.simulation(stop_time="100")

    board = attach(uno, rig)
    use_pins(qtbot, window, case, board)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.RUNNING)
    qtbot.waitUntil(lambda: window._execution.status.time > 0.3, timeout=WAIT)
    assert set(rig.duties) == {0.0}  # 模型已要求加熱，但輸出還沒有啟用
    enable(qtbot, window)
    focus(qtbot, window)
    qtbot.waitUntil(lambda: rig.body.value > 30, timeout=WAIT)
    start = len(rig.duties)
    qtbot.waitUntil(  # 停止加熱後再次加熱，才確認兩個方向都有切換
        lambda: 0.0 in rig.duties[start:] and rig.duties[-1] > 0, timeout=WAIT
    )
    qtbot.keyClick(window, Key.Key_F12)
    qtbot.waitUntil(lambda: rig.duties[-1] == 0, timeout=1000)
    stopped, hot = len(rig.duties), rig.body.value
    qtbot.waitUntil(lambda: rig.body.value < hot - 5, timeout=WAIT)
    assert set(rig.duties[stopped:]) == {0.0}  # 模型仍要求加熱
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)

    rows = samples(window)
    assert_controlled(rows, case)
    assert_driven(rig, rows, case)
    assert max(rig.duties) == pytest.approx(0.6) and rows[:, 1].max() == 0.8
    assert rows[-1, 1] == 0.8 and rows[-1, 0] < 29
    push(qtbot, window.device_bar.reset_button)
    qtbot.waitUntil(lambda: window.device_bar.output.text() == "輸出關閉", timeout=WAIT)
    push(qtbot, window.device_bar.link_button)
    qtbot.waitUntil(lambda: window.device_bar.idle, timeout=WAIT)
    assert messages(window) == [] and uno.pin(case.pwm) == 0
    assert described(window._opened.model) == content  # 切換到控制板不必修改模型

    unlimited(window)
    hand.simulation(stop_time="5")
    compute_on_board(hand, qtbot, case, attach, burn, tmp_path, monkeypatch)


def test_motor_from_blank(hand, qtbot, uno, attach, burn, tmp_path, monkeypatch):  # noqa: F811
    """馬達轉速控制：先啟用再執行，執行到結束；穩態由外接的馬達決定，不是模型的馬達。"""
    window, case, rig = hand.window, MOTOR, Rig(MOTOR)  # noqa: F811
    model = build(hand, qtbot, case, "4")
    assert model[-1, 1] == pytest.approx(150 / 250, abs=0.01)
    content = described(window._opened.model)

    board = attach(uno, rig)
    use_pins(qtbot, window, case, board)
    enable(qtbot, window)
    focus(qtbot, window)
    window.run_action.trigger()
    wait_for(qtbot, window, RunState.FINISHED)
    qtbot.waitUntil(lambda: window.device_bar.output.text() == "輸出關閉", timeout=WAIT)
    qtbot.waitUntil(lambda: rig.duties[-1] == 0, timeout=1000)  # 完成後送出安全值
    # 由執行結束主動停用，而不是等到命令的時限。
    assert window.device_bar.detail.full == "模擬已完成"

    rows = samples(window)
    assert len(rows) == 81
    assert_controlled(rows, case)
    assert_driven(rig, rows, case)
    # 類比輸入 0.3 rad/s、PWM 0.9 rad/s 的解析度，另加還沒完全穩定的部分。
    assert np.mean(rows[-10:, 0]) == pytest.approx(150, abs=3)
    assert np.mean(rows[-10:, 1]) == pytest.approx(150 / 220, abs=0.02)
    push(qtbot, window.device_bar.link_button)
    qtbot.waitUntil(lambda: window.device_bar.idle, timeout=WAIT)
    assert messages(window) == [] and uno.pin(case.pwm) == 0
    assert described(window._opened.model) == content

    unlimited(window)
    compute_on_board(hand, qtbot, case, attach, burn, tmp_path, monkeypatch)
