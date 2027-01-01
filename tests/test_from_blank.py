"""由空白畫面，只用滑鼠與鍵盤完成電路與機電兩個模型（M3 驗收）。

模組由模組面板搜尋並拖放，參數在真正開啟的對話框中以鍵盤輸入，連線由埠拖到埠。
結果和解析解或矩陣指數的精確解比對，物理參數另外寫在 ``test_examples``，不由程式讀取。
"""

import re

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import (
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QInputMethodEvent,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialogButtonBox
from test_example_panels import curves, drag, run_past
from test_examples import FOLDER, KI, KP, VOLTS, B, J, K, L, R, motor, second_order
from test_main_window import WAIT, unlimited, wait_for
from test_model_files import choose  # noqa: F401  fixture
from test_palette import drag_event
from test_subsystem_view import double_click
from test_wiring import CTRL, PLAIN, click, links, middle, port, wire

from labcontrol.blocks.library import load_library
from labcontrol.core.modelfile import SimulationSettings, load_model
from labcontrol.engine.execution import RunState
from labcontrol.gui.main_window import MainWindow

pytestmark = pytest.mark.filterwarnings("ignore:Function. 'QDrag:DeprecationWarning")
Key, ACCEPT = Qt.Key, QDialogButtonBox.ButtonRole.AcceptRole
COLUMN, ROW = 180, 110  # 模組的間隔（畫布座標）

# 每個模組：在搜尋欄輸入的文字、名稱、欄、列、參數（內容；要換單位時是內容與單位）。
RLC = [
    ("步階", "電源電壓", 0, 0, {"final_value": ("5", "V"), "step_time": ("10", "ms")}),
    ("加減", "電感電壓", 1, 0, {"signs": "+--"}),
    ("常數", "電感", 1, 1, {"value": ("10", "mH")}),
    ("乘除", "電流變化率", 2, 0, {"operations": "*/"}),
    ("積分", "電流", 3, 0, {"initial_value": ("0", "A")}),
    ("增益", "電阻壓降", 2, 2, {"gain": ("4", "ohm")}),
    ("常數", "電容", 3, 1, {"value": ("100", "uF")}),
    ("乘除", "電容電壓變化率", 4, 0, {"operations": "*/"}),
    ("積分", "電容電壓", 5, 0, {"initial_value": ("0", "V")}),
    ("示波器", "示波器", 5, 2, {"inputs": "3"}),
]
RLC_LINKS = """
電源電壓>電感電壓.u1  電阻壓降>電感電壓.u2  電容電壓>電感電壓.u3
電感電壓>電流變化率.u1  電感>電流變化率.u2  電流變化率>電流.u  電流>電阻壓降.u
電流>電容電壓變化率.u1  電容>電容電壓變化率.u2  電容電壓變化率>電容電壓.u
電源電壓>示波器.u1  電容電壓>示波器.u2  電流>示波器.u3
"""
MOTOR = [
    ("步階", "目標轉速", 0, 0, {"final_value": ("200", "rad/s"), "step_time": ("20", "ms")}),
    (
        "PID",
        "速度控制器",
        1,
        0,
        {
            "timing": "discrete",
            "period": ("1", "ms"),
            "kp": str(KP),
            "ki": str(KI),
            "limit": "both",
            "lower": str(-VOLTS),
            "upper": str(VOLTS),
        },
    ),
    ("加減", "電感電壓", 2, 0, {"signs": "+--"}),
    ("常數", "電感", 2, 1, {"value": (str(L * 1e3), "mH")}),
    ("乘除", "電流變化率", 3, 0, {"operations": "*/"}),
    ("積分", "電流", 4, 0, {"initial_value": ("0", "A")}),
    ("增益", "電阻壓降", 1, 2, {"gain": (str(R), "ohm")}),
    ("增益", "反電動勢", 1, 3, {"gain": (str(K), "V*s/rad")}),
    ("增益", "馬達轉矩", 0, 5, {"gain": (str(K), "N*m/A")}),
    ("步階", "負載轉矩", 0, 6, {"final_value": ("0.1", "N*m"), "step_time": ("350", "ms")}),
    ("增益", "摩擦轉矩", 0, 7, {"gain": (str(B), "N*m*s/rad")}),
    ("加減", "淨轉矩", 1, 5, {"signs": "+--"}),
    ("常數", "轉動慣量", 1, 6, {"value": (str(J), "kg*m^2")}),
    ("乘除", "角加速度", 2, 5, {"operations": "*/"}),
    ("積分", "轉速", 3, 5, {"initial_value": ("0", "rad/s")}),
    ("示波器", "示波器", 4, 4, {"inputs": "5"}),
]
MOTOR_LINKS = """
目標轉速>速度控制器.setpoint  轉速>速度控制器.measurement  速度控制器>電感電壓.u1
電阻壓降>電感電壓.u2  反電動勢>電感電壓.u3  電感電壓>電流變化率.u1  電感>電流變化率.u2
電流變化率>電流.u  電流>電阻壓降.u  轉速>反電動勢.u  電流>馬達轉矩.u  轉速>摩擦轉矩.u
馬達轉矩>淨轉矩.u1  負載轉矩>淨轉矩.u2  摩擦轉矩>淨轉矩.u3  淨轉矩>角加速度.u1
轉動慣量>角加速度.u2  角加速度>轉速.u
目標轉速>示波器.u1  轉速>示波器.u2  速度控制器>示波器.u3  電流>示波器.u4  負載轉矩>示波器.u5
"""


@pytest.fixture
def window(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1600, 900)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    return window


def write(field, content):
    """取代欄位的內容。中文由輸入法送出，QTest 的按鍵只能是英數字。"""
    QTest.keyClick(field, Key.Key_A, CTRL)
    event = QInputMethodEvent()
    event.setCommitString(content)
    QApplication.sendEvent(field, event)
    assert field.text() == content


def enter(qtbot, field, content):
    """以鍵盤填入一個欄位；選項用方向鍵選到為止。"""
    field.setFocus()
    if isinstance(field, QComboBox):
        for _ in range(field.count()):
            qtbot.keyClick(field, Key.Key_Up)
        while field.currentData() != content:
            before = field.currentIndex()
            qtbot.keyClick(field, Key.Key_Down)
            assert field.currentIndex() > before, f"沒有選項「{content}」"
    elif isinstance(field, QCheckBox):
        if field.isChecked() is not content:
            qtbot.keyClick(field, Key.Key_Space)
        assert field.isChecked() is content
    else:
        write(field, content)


def in_dialog(qtbot, use, trigger):
    """``trigger`` 開啟對話框後由 ``use`` 操作，再按「套用」或「加入」；沒有套用時測試失敗。"""
    window, opened, problems = QApplication.activeWindow(), [], []

    def operate():
        dialog = QApplication.activeModalWidget()
        opened.append(dialog)
        try:
            qtbot.waitUntil(dialog.isActiveWindow)
            use(dialog)
            box = dialog.findChild(QDialogButtonBox)
            (default,) = [b for b in box.buttons() if box.buttonRole(b) is ACCEPT]
            qtbot.mouseClick(default, Qt.MouseButton.LeftButton)
            if dialog.isVisible():
                problems.append(f"沒有套用：{dialog.message.text()}")
        except BaseException as error:  # 在 Qt 的事件中發生，須帶回測試
            problems.append(repr(error))
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, operate)
    trigger()
    assert len(opened) == 1 and problems == []
    window.activateWindow()  # offscreen 沒有視窗管理員，對話框關閉後不會自動回到主視窗
    qtbot.waitUntil(window.isActiveWindow)


class Hand:
    """在主視窗的方塊圖上操作的使用者；以名稱指稱模組。"""

    def __init__(self, window, qtbot, monkeypatch):
        self.window, self.qtbot = window, qtbot
        self.view, self.canvas = window.diagram, window.diagram.canvas
        self.at = QPoint()
        # 由面板拖出時，Qt 會等待真正的滑鼠；改為把同一份內容依序送到畫布。
        monkeypatch.setattr(QDrag, "exec", lambda drag, _: self._drop(drag.mimeData()))

    def _drop(self, data):
        for event in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
            assert drag_event(self.view, event, self.at, data)

    def key(self, code, modifiers=PLAIN):
        self.qtbot.keyClick(self.canvas, code, modifiers)

    def id(self, name):
        (found,) = [n.id for n in self.canvas.diagram.model.nodes if n.name == name]
        return found

    def zoom_out(self, blocks):
        """轉動滾輪，直到預定的範圍都在畫面內。"""
        columns, rows = (max(b[i] for b in blocks) + 1 for i in (2, 3))
        area = self.canvas.viewport().rect()
        middle = QPointF(area.center())
        while min(area.width() / columns / COLUMN, area.height() / rows / ROW) < self.canvas.zoom:
            event = QWheelEvent(
                middle,
                self.canvas.viewport().mapToGlobal(middle),
                QPoint(),
                QPoint(0, -120),
                Qt.MouseButton.NoButton,
                PLAIN,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(self.canvas.viewport(), event)
        self.corner = (
            area.center()
            - QPointF(
                (columns - 1) * COLUMN / 2 * self.canvas.zoom,
                (rows - 1) * ROW / 2 * self.canvas.zoom,
            ).toPoint()
        )

    def put(self, query, name, column, row, params):
        """搜尋、拖到預定的位置，再雙擊修改名稱與參數。"""
        palette = self.view.palette_view
        write(palette.search_box, query)
        shift = QPointF(column * COLUMN, row * ROW) * self.canvas.zoom
        self.at = self.corner + shift.toPoint()
        count = len(self.canvas.diagram.model.nodes)
        palette.tree.startDrag(Qt.DropAction.CopyAction)
        assert len(self.canvas.diagram.model.nodes) == count + 1
        (block,) = self.canvas.diagram.selection

        def fill(dialog):
            enter(self.qtbot, dialog.name_edit, name)
            labels = {f.accessibleName(): n for n, f in dialog.form.fields.items()}
            for param, content in params.items():
                param = labels.get(param, param)
                text, unit = content if isinstance(content, tuple) else (content, None)
                enter(self.qtbot, dialog.form.fields[param], text)
                if unit is not None:
                    enter(self.qtbot, dialog.form.units[param], unit)

        in_dialog(self.qtbot, fill, lambda: double_click(self.view, block))

    def connect(self, text, *, back=False):
        """``來源>目標.埠``，由輸出拖到輸入；``back`` 時由輸入拖回輸出。

        輸出埠不是 ``y`` 時寫成 ``來源.埠``。
        """
        source, target = text.split(">")
        source, _, start = source.partition(".")
        start = start or "y"
        target, name = target.split(".")
        ends = (
            port(self.view, self.id(source), start, output=True),
            port(self.view, self.id(target), name),
        )
        assert all(self.canvas.viewport().rect().contains(end) for end in ends)
        wire(self.view, *(reversed(ends) if back else ends))
        wanted = (self.id(source), start), (self.id(target), name)
        assert wanted in links(self.canvas.diagram.model), f"{text}：{self.canvas.notice.text()}"

    def build(self, blocks, connections):
        self.qtbot.keyClick(self.window, Key.Key_N, CTRL)
        assert self.window.views.currentWidget() is self.view
        self.zoom_out(blocks)
        for block in blocks:
            self.put(*block)
        for i, text in enumerate(connections.split()):
            self.connect(text, back=i % 2 == 1)

    def simulation(self, **values):
        def fill(dialog):
            for name, content in values.items():
                enter(self.qtbot, dialog.form.fields[name], content)

        in_dialog(self.qtbot, fill, lambda: self.qtbot.keyClick(self.window, Key.Key_E, CTRL))

    def run(self):
        self.qtbot.keyClick(self.window, Key.Key_F5)
        wait_for(self.qtbot, self.window, RunState.FINISHED)
        return recorded(self.window)


@pytest.fixture
def hand(window, qtbot, monkeypatch):
    unlimited(window)
    return Hand(window, qtbot, monkeypatch)


def recorded(window):
    record = window._execution.simulation.result["示波器"]
    return record.time.copy(), {s.name: s.values.copy() for s in record.series}


def described(model):
    """模型的內容，以名稱表示，和識別碼、位置與接線的先後無關。"""
    names = {node.id: node.name for node in model.nodes}
    return (
        {n.name: (n.type_id, dict(n.params)) for n in model.nodes},
        {(names[a], p, names[b], q) for (a, p), (b, q) in links(model)},
    )


def assert_same_as_example(window, name):
    """兩份模型由不同的方法建立：範例檔以 Python，這裡以滑鼠與鍵盤。"""
    example = load_model(FOLDER / f"{name}.lcmodel", load_library())
    assert described(window._opened.model) == described(example.model)
    assert window._opened.settings == example.settings


def assert_rlc(t, found):
    volts, ohms, henries, farads, start = 5, 4, 10e-3, 100e-6, 0.01
    wn = 1 / np.sqrt(henries * farads)
    y, slope = second_order(t - start, wn, ohms * farads * wn / 2)
    assert t[-1] == 0.05 and found["電容電壓"].max() > 1.1 * volts  # 確實有過衝
    np.testing.assert_allclose(found["電容電壓"], volts * y, rtol=0, atol=volts * 1e-6)
    np.testing.assert_allclose(found["電流"], volts * farads * slope, rtol=0, atol=0.5 * 1e-6)


def labelled(text):
    """「最終值 `5`，步階時刻 `10`、單位 `ms`」→ 欄位名稱與內容。"""
    found = re.findall(r"(\S+?) `(.+?)`(?:、單位 `(.+?)`)?", text.replace("，", " "))
    return {label: (value, unit) if unit else value for label, value, unit in found}


def test_first_model_of_the_user_guide(window, hand):
    """使用說明「建立第一個模型」的步驟；表格的內容由文件讀取，結果和解析解比對。"""
    text = (FOLDER.parent / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("## 建立第一個模型")[1].split("\n## ")[0]
    lines = [line.strip() for line in section.splitlines()]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines if x[:1] == "|"]
    blocks = [
        (query, name, i % 3, 2 * (i // 3), labelled(params))
        for i, (query, name, params) in enumerate(rows[2:])
    ]
    connections = re.findall(r"「(\S+?)」→「(\S+?)」(?:的 (\S+) 埠)?", section)
    ports = {"＋": "u1", "−": "u2"}
    names = {"示波器": "u1"}
    hand.build(
        blocks, " ".join(f"{a}>{b}.{ports.get(p) or names.get(b, 'u')}" for a, b, p in connections)
    )
    step, stop = re.search(r"步長填 `(.+?)`、結束時間填 `(.+?)`", section).groups()
    hand.simulation(step=step, stop_time=stop)
    assert window.messages.text == "檢查完成，沒有發現問題"
    t, found = hand.run()
    exact = 5 * -np.expm1(-np.maximum(t - 0.01, 0) / 0.01)
    np.testing.assert_allclose(found["電容電壓"], exact, rtol=0, atol=5e-8)
    volts = float(re.search(r"0.02 秒時約 (\S+) V", section)[1])
    assert t[200] == pytest.approx(0.02) and exact[200] == pytest.approx(volts, abs=0.005)


def test_circuit_from_blank(window, hand, qtbot, choose, tmp_path):  # noqa: F811
    """RLC 電路：漏接一條線，由訊息找到並補上；執行、存檔、收成子系統，再由另一個視窗開啟。"""
    missing = "電阻壓降>電感電壓.u2"
    hand.build(RLC, RLC_LINKS.replace(missing, ""))
    hand.simulation(solver="rk4", step="0.00005", stop_time="0.05")
    hand.key(Key.Key_Escape)
    assert not window.run_action.isEnabled() and "沒有連接" in window.messages.text
    qtbot.keyClick(window, Key.Key_F8)
    assert hand.canvas.diagram.selection == [hand.id("電感電壓")]
    hand.connect(missing)
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert_same_as_example(window, "rlc_circuit")

    t, found = hand.run()
    assert_rlc(t, found)
    path = tmp_path / "電路.lcmodel"
    choose.paths.append(path)
    qtbot.keyClick(window, Key.Key_S, CTRL)
    assert path.exists() and not window._model_modified

    hand.key(Key.Key_Home)
    for i, name in enumerate(("電容電壓變化率", "電容電壓")):
        click(hand.view, middle(hand.view, hand.id(name)), CTRL if i else PLAIN)
    hand.key(Key.Key_G, CTRL)
    assert len(window._opened.model.nodes) == len(RLC) - 1
    t2, grouped = hand.run()
    np.testing.assert_array_equal(t2, t)
    signals = list(found.values())
    for before, after in zip(signals, grouped.values(), strict=True):
        np.testing.assert_array_equal(after, before)
    qtbot.keyClick(window, Key.Key_S, CTRL)

    other = MainWindow()
    qtbot.addWidget(other)
    assert other.open_file(path)
    unlimited(other)
    other.run_action.trigger()
    wait_for(qtbot, other, RunState.FINISHED)
    for before, after in zip(signals, recorded(other)[1].values(), strict=True):
        np.testing.assert_array_equal(after, before)


def test_motor_from_blank(window, hand, qtbot, choose, tmp_path):  # noqa: F811
    """直流馬達速度控制：建立模型後加入滑桿與數值顯示，執行中拖動目標轉速。"""
    hand.build(MOTOR, MOTOR_LINKS)
    hand.simulation(solver="rk4", step="0.0001", stop_time="0.6")
    assert window.messages.text == "檢查完成，沒有發現問題"
    assert_same_as_example(window, "dc_motor_speed")
    _, y = hand.run()
    volts, current, speed = motor("clamping")
    np.testing.assert_allclose(y["轉速"][::10], speed, rtol=0, atol=200 * 1e-5)
    np.testing.assert_allclose(y["電流"][::10], current, rtol=0, atol=12 * 1e-5)
    np.testing.assert_allclose(y["速度控制器"][::10], volts, rtol=0, atol=24 * 1e-5)

    qtbot.keyClick(window, Key.Key_F9)
    hand.key(Key.Key_Home)
    click(hand.view, middle(hand.view, hand.id("目標轉速")))
    in_dialog(
        qtbot, lambda d: enter(qtbot, d.target_box, "final_value"), lambda: hand.key(Key.Key_M)
    )
    click(hand.view, middle(hand.view, hand.id("轉速")))
    in_dialog(
        qtbot, lambda d: enter(qtbot, d.type_box, "number_display"), lambda: hand.key(Key.Key_M)
    )
    slider, display = window.panel.panel.items
    assert (slider.item.type_id, display.item.type_id) == ("slider", "number_display")

    window.endless_box.click()
    run_past(qtbot, window, 0.1)
    # 停在兩次取樣之間，新的目標由下一個取樣時刻起作用，精確解才沒有歧義。
    while round(window._execution.status.time * 1e4) % 10 != 5:
        before = window._execution.status.time
        qtbot.keyClick(window, Key.Key_F10)
        qtbot.waitUntil(lambda b=before: window._execution.status.time > b, timeout=WAIT)
        wait_for(qtbot, window, RunState.PAUSED)
    changed = window._execution.status.time
    window.panel._scroll.ensureWidgetVisible(slider)
    drag(qtbot, slider.item, 0.2)
    target = slider.item.value
    assert 0 < target < 150
    run_past(qtbot, window, max(changed + 0.2, 0.65))
    t, y = curves(qtbot, window)
    volts, current, speed = motor(
        "clamping", count=len(t[::10]), target=lambda k: target if k * 1e-3 > changed else 200
    )
    np.testing.assert_allclose(y["轉速"][::10], speed, rtol=0, atol=200 * 1e-5)
    np.testing.assert_allclose(y["速度控制器"][::10], volts, rtol=0, atol=24 * 1e-5)
    qtbot.waitUntil(lambda: display.item.value == y["轉速"][-1], timeout=WAIT)

    choose.paths.append(tmp_path / "馬達.lcmodel")
    window.stop_action.trigger()
    wait_for(qtbot, window, RunState.STOPPED)
    qtbot.keyClick(window, Key.Key_S, CTRL)
    assert {p.name for p in tmp_path.iterdir()} >= {"馬達.lcmodel", "馬達.lcpanel"}

    # 逐步復原到空白，再全部重做：內容和剛才存檔的相同。
    hand.canvas.setFocus()
    saved = described(window._opened.model), window._opened.settings
    while hand.canvas.can_go(-1):
        hand.key(Key.Key_Z, CTRL)
    assert window._opened.model.nodes == () and window._opened.settings == SimulationSettings()
    while hand.canvas.can_go(1):
        hand.key(Key.Key_Y, CTRL)
    assert (described(window._opened.model), window._opened.settings) == saved
    assert not window._model_modified
