"""同時使用多個裝置的介面：加入、移除與對應通道，以及分別顯示各裝置的情形。沒有使用硬體。"""

import random
from dataclasses import replace
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QInputDialog, QMessageBox
from test_calibration_gui import EXEC
from test_device_gui import (  # noqa: F401
    LEFT,
    click,
    enable,
    enter,
    found_of,
    loop,
    messages,
    opened,
    set_up,
    window,
)
from test_device_manager import (  # noqa: F401
    Board,
    answer,
    board,
    closing,
    connecting,
    drivers,
    library,
    line,
    simulated,
)
from test_main_window import WAIT, errors  # noqa: F401
from test_safety import Gate

from labcontrol.gui import device_dialog
from labcontrol.io.safety import OutputState
from labcontrol.io.simulated import FaultKind, Operation, SimulatedDevice

BOARD = "測試板（尚未實機驗證）"
OUTPUT = {"safe": "0.5", "rate": "不限制"}


def assign(dialog, **numbers):
    """在「裝置」欄選擇提供通道的裝置（由 1 開始）。"""
    for name, number in numbers.items():
        box = dialog.rows[name].device
        assert box.isVisible()
        box.setCurrentIndex(number - 1)
        box.activated.emit(number - 1)


def read(qtbot, slot):
    click(qtbot, slot.sources.read_button)
    qtbot.waitUntil(lambda: slot.sources._reading is None, timeout=WAIT)


def use_board(qtbot, slot, address, kind=BOARD):
    slot.sources.kind.setCurrentIndex(slot.sources.kind.findText(kind))
    if kind == BOARD:
        slot.sources.address.setEditText(address)
    read(qtbot, slot)


def texts(bar):
    return [badge.text() for badge in bar.members.badges if badge.isVisible()]


def link(qtbot, window):  # noqa: F811
    """第一個裝置輸出，第二個量測 1.5 V。"""

    def fill(dialog):
        assert not dialog.rows["AI0"].device.isVisible()
        click(qtbot, dialog.add_button)
        assign(dialog, AI0=2)
        enter(dialog, AI0={"reading": "1.5"}, AO0=OUTPUT)
        assert dialog.connect_button.isEnabled(), dialog.message.text()
        qtbot.mouseClick(dialog.connect_button, LEFT)

    set_up(qtbot, window, closing(fill))
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    return bar.connection.devices


# --- 完整流程 ---


def test_whole_flow_with_the_mouse(opened, qtbot):  # noqa: F811
    bar = opened.device_bar
    assert not bar.members.isVisible()
    actuator, meter = link(qtbot, opened)
    assert (actuator.name, meter.name) == ("模擬裝置", "模擬裝置 2")
    assert bar.mode.text() == "模擬裝置"
    idle = ["模擬裝置（模擬）：輸出關閉", "模擬裝置 2（模擬）：已連線，只讀取"]
    assert bar.members.isVisible() and texts(bar) == idle
    opened.run_action.trigger()
    enable(qtbot, opened)
    assert texts(bar)[0] == "模擬裝置（模擬）：● 輸出啟用"
    # 4 × (2 − 1.5)；第一個裝置自己的讀值是 0，用錯裝置時會是上限。
    qtbot.waitUntil(lambda: actuator.output("AO0") == 2.0, timeout=WAIT)
    assert meter.output("AO0") is None
    click(qtbot, bar.output_button)
    qtbot.waitUntil(lambda: texts(bar) == idle, timeout=WAIT)
    enable(qtbot, opened)
    qtbot.waitUntil(lambda: actuator.output("AO0") == 2.0, timeout=WAIT)

    meter.unplug()
    qtbot.waitUntil(lambda: "連線中斷" in texts(bar)[1], timeout=WAIT)
    qtbot.waitUntil(lambda: actuator.output("AO0") == 0.5, timeout=WAIT)
    qtbot.waitUntil(lambda: texts(bar)[0] == idle[0], timeout=WAIT)
    assert texts(bar)[1] == "模擬裝置 2（模擬）：連線中斷"  # 沒有輸出，因此不是輸出不明
    assert any("裝置「模擬裝置 2」連線中斷" in text for text in messages(opened))
    assert not any("無法確認" in text for text in messages(opened))
    assert not bar.output_button.isEnabled()
    qtbot.waitUntil(lambda: not opened._active, timeout=WAIT)
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert not bar.members.isVisible()


def test_only_the_device_with_an_unknown_output_is_named(  # noqa: F811
    opened, qtbot, monkeypatch
):
    class Missing(SimulatedDevice):
        def __init__(self, **options):
            super().__init__(**options)
            self.unplug()

    bar = opened.device_bar
    actuator, _ = link(qtbot, opened)
    enable(qtbot, opened)
    actuator.unplug()
    opened.run_action.trigger()
    text = "模擬裝置（模擬）：連線中斷，輸出不明"
    qtbot.waitUntil(lambda: texts(bar)[0] == text, timeout=WAIT)
    assert texts(bar)[1] == "模擬裝置 2（模擬）：已連線，只讀取"
    qtbot.waitUntil(lambda: not opened._active, timeout=WAIT)
    unsure = "無法確認裝置「模擬裝置」已收到安全值"
    assert any(unsure in text for text in messages(opened))
    click(qtbot, bar.link_button)
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert any(unsure in text for text in messages(opened))  # 關閉後仍知道是哪一個

    monkeypatch.setattr(device_dialog, "SimulatedDevice", Missing)
    set_up(qtbot, opened, lambda dialog: qtbot.mouseClick(dialog.connect_button, LEFT))
    qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)
    assert any("找不到裝置" in text for text in messages(opened))
    assert any(unsure in text for text in messages(opened))  # 沒有連上，仍然不明


def test_unconfirmed_safe_value_is_shown_for_its_device(opened, qtbot):  # noqa: F811
    bar = opened.device_bar
    actuator, _ = link(qtbot, opened)
    enable(qtbot, opened)
    actuator.timeout = 0.05
    actuator.inject(FaultKind.TIMEOUT, Operation.WRITE, count=10000)
    click(qtbot, bar.output_button)
    qtbot.waitUntil(lambda: texts(bar)[0] == "模擬裝置（模擬）：輸出不明", timeout=WAIT)
    assert texts(bar)[1] == "模擬裝置 2（模擬）：已連線，只讀取"
    with actuator._lock:
        actuator._faults.clear()
    qtbot.waitUntil(lambda: texts(bar)[0] == "模擬裝置（模擬）：輸出關閉", timeout=WAIT)


def test_one_emergency_stop_for_all_even_when_one_is_stuck(  # noqa: F811
    opened, qtbot, monkeypatch
):
    monkeypatch.setattr(device_dialog, "SimulatedDevice", Gate)
    bar = opened.device_bar
    actuator, meter = link(qtbot, opened)
    enable(qtbot, opened)
    opened.run_action.trigger()
    qtbot.waitUntil(lambda: actuator.output("AO0") == 2.0, timeout=WAIT)
    meter.hold = "read"  # 量測裝置不再回應
    assert meter.entered.wait(5)
    try:
        click(qtbot, bar.stop_button)
        qtbot.waitUntil(lambda: actuator.output("AO0") == 0.5, timeout=WAIT)
        assert not meter.release.is_set()  # 還卡住時，輸出的裝置已經收到安全值
        assert bar.output.text().startswith("緊急停止")
        assert texts(bar)[0].startswith("模擬裝置（模擬）：")
    finally:
        meter.release.set()
    qtbot.waitUntil(lambda: texts(bar)[0] == "模擬裝置（模擬）：緊急停止", timeout=WAIT)
    assert bar.output.text() == "緊急停止" and bar.reset_button.isVisible()
    opened.stop_action.trigger()
    qtbot.waitUntil(lambda: not opened._active, timeout=WAIT)


# --- 對話框 ---


@pytest.fixture
def pair():
    return found_of(("analog_input", "AI0"), ("analog_output", "AO0"))


def test_every_device_must_be_used(connecting, pair, qtbot):  # noqa: F811
    single = connecting()
    assert not single.add_button.isEnabled() and "至少" in single.add_button.toolTip()
    dialog = connecting(pair)
    enter(dialog, AO0=OUTPUT)
    assert dialog.connect_button.isEnabled()
    before = dialog.setup
    assert not dialog.slots[0].remove.isVisible()
    click(qtbot, dialog.add_button)
    assert not dialog.add_button.isEnabled()
    assert "模型沒有使用裝置「模擬裝置 2」" in dialog.message.text()
    assert not dialog.connect_button.isEnabled()
    dialog.accept()
    assert dialog.connection is None
    assign(dialog, AI0=2)
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert "取樣的時刻不同" in dialog.about.text()
    click(qtbot, dialog.slots[1].remove)
    assert dialog.setup == before and dialog.connect_button.isEnabled()
    assert not dialog.rows["AI0"].device.isVisible()


def test_removing_the_first_device(connecting, library, pair, qtbot):  # noqa: F811
    library.add(simulated("量測"))
    dialog = connecting(pair)
    click(qtbot, dialog.add_button)
    kind = dialog.slots[1].sources.kind
    kind.setCurrentIndex(kind.findText("量測"))
    assign(dialog, AI0=2)
    click(qtbot, dialog.slots[0].remove)
    assert [slot.device.name for slot in dialog.slots] == ["量測"]
    assert dialog.rows["AI0"].chosen.name == "AI0"
    assert "裝置沒有類比輸出通道" in dialog.message.text()  # 輸出改由剩下的裝置提供


def test_choices_are_remembered_for_each_device(connecting, pair, qtbot):  # noqa: F811
    dialog = connecting(pair)
    click(qtbot, dialog.add_button)
    enter(dialog, AI0={"channel": "AI1", "reading": "3"})
    assign(dialog, AI0=2)
    assert dialog.rows["AI0"].chosen.name == "AI0"  # 另一個裝置的接線不同，不沿用
    enter(dialog, AI0={"channel": "AI3"})
    assign(dialog, AI0=1)
    assert dialog.rows["AI0"].chosen.name == "AI1"
    assign(dialog, AI0=2)
    assert dialog.rows["AI0"].chosen.name == "AI3"
    assert dialog.rows["AI0"].text("reading") == "3"


def test_random_assignments_reach_the_chosen_devices(connecting, qtbot):  # noqa: F811
    """隨機的對應：每個裝置收到的限制與讀值和填寫的相同，再次開啟時內容相同。"""
    rng = random.Random(7)
    inputs, outputs = [f"X{i}" for i in range(4)], ["Y0", "Y1"]
    found = found_of(
        *(("analog_input", name) for name in inputs), *(("analog_output", n) for n in outputs)
    )
    for _ in range(12):
        count = rng.choice([2, 3])
        dialog = connecting(found)
        for _ in range(count - 1):
            click(qtbot, dialog.add_button)
        names = inputs + outputs
        owner = {name: rng.randint(1, count) for name in names}
        for number, name in enumerate(rng.sample(names, count), 1):
            owner[name] = number  # 每個裝置至少用到一次
        pins, values = {}, {}
        for name in names:
            group = "AI" if name in inputs else "AO"
            pins[name] = f"{group}{names.index(name) % 4}"
            values[name] = round(rng.uniform(0, 5), 3)
            assign(dialog, **{name: owner[name]})
            key = "reading" if name in inputs else "safe"
            rate = {} if name in inputs else {"rate": "不限制"}
            enter(dialog, **{name: {"channel": pins[name], key: str(values[name])} | rate})
        assert dialog.connect_button.isEnabled(), dialog.message.text()
        again = connecting(found, dialog.setup)
        assert again.setup == dialog.setup and again.connect_button.isEnabled()
        for shown in (dialog, again):
            shown.accept()
            group = shown.connection.outputs
            devices = [slot.device.name for slot in shown.slots]
            where = {n: f"{devices[owner[n] - 1]}/{pins[n]}" for n in names}
            assert {n: group.limits[where[n]].safe for n in outputs} == {
                n: values[n] for n in outputs
            }
            assert len(group.limits) == len(outputs)
            with group.connect(*(where[n] for n in inputs)):
                got = group.read().values
            assert got == {where[n]: values[n] for n in inputs}


def test_channels_of_a_removed_device_go_to_the_first(connecting, qtbot):  # noqa: F811
    dialog = connecting(found_of(*(("analog_input", f"X{n}") for n in range(3))))
    for _ in range(2):
        click(qtbot, dialog.add_button)
    assign(dialog, X1=2, X2=3)
    enter(dialog, X0={"channel": "AI0"}, X1={"channel": "AI1"}, X2={"channel": "AI2"})
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    click(qtbot, dialog.slots[1].remove)
    assert dialog.setup.owners == {"X0": 0, "X1": 0, "X2": 1}
    assert dialog.rows["X1"].chosen is None and dialog.rows["X2"].chosen.name == "AI2"
    assert "通道「X1」：還沒有選擇" in dialog.message.text()


def test_cleared_choice_stays_cleared(connecting, pair, qtbot):  # noqa: F811
    """改成「請選擇」之後，不可因為其他裝置改變而填回先前的腳位。"""
    dialog = connecting(pair + found_of(("analog_input", "Z")))
    enter(dialog, Z={"channel": "AI3"})
    click(qtbot, dialog.add_button)
    assert dialog.rows["Z"].chosen.name == "AI3"
    enter(dialog, Z={"channel": None}, AO0={"channel": None})
    assign(dialog, AI0=2)
    assert dialog.rows["Z"].chosen is None and dialog.rows["AO0"].chosen is None


# --- 實機 ---


def test_same_device_twice_and_equal_names(connecting, library, pair, qtbot):  # noqa: F811
    library.add(board("甲板"))
    dialog = connecting(pair)
    click(qtbot, dialog.add_button)
    use_board(qtbot, dialog.slots[0], "P1")
    assert "通道" in dialog.message.text()
    dialog.slots[1].sources.kind.setCurrentIndex(dialog.slots[1].sources.kind.findText(BOARD))
    assert "裝置 2：" in dialog.message.text()  # 還沒有讀取
    dialog.slots[1].sources.address.setEditText("P1")
    assert "裝置 1 和裝置 2 是同一個" in dialog.message.text()
    kind = dialog.slots[1].sources.kind
    kind.setCurrentIndex(kind.findText("甲板"))  # 設定檔使用相同的位址
    assert "裝置 1 和裝置 2 是同一個" in dialog.message.text()
    use_board(qtbot, dialog.slots[1], "P2")
    assign(dialog, AI0=2)
    enter(dialog, AO0=OUTPUT)
    assert "有 2 個裝置的名稱都是「相同的板子」" in dialog.message.text()
    assert "存成名稱不同的裝置設定" in dialog.message.text()
    assert not dialog.connect_button.isEnabled()

    # 依說明存成裝置設定後可以使用，不必重新讀取。
    opened_before, problems = Board.opened, []
    actions = dialog.save_menu.actions()
    assert [a.text() for a in actions] == ["相同的板子：存成裝置設定…"] * 2

    def store(box):
        assert isinstance(box, QInputDialog)
        box.setTextValue("量測板")
        box.accept()

    answer(store, problems)
    with patch.object(QMessageBox, "exec", EXEC):
        actions[1].trigger()
    assert problems == []
    assert [slot.device.name for slot in dialog.slots] == ["相同的板子", "量測板"]
    assert dialog.rows["AI0"].device.currentText() == "2. 量測板"
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert Board.opened == opened_before
    assert [a.text() for a in dialog.save_menu.actions()] == ["相同的板子：存成裝置設定…"]
    saved = next(d for d in library.devices if d.config.name == "量測板")
    assert saved.config.address == "P2"
    assert "量測板：不輸出，因此不需要" in dialog.watchdog.text()
    again = connecting(pair, dialog.setup)
    assert again.setup == dialog.setup and again.connect_button.isEnabled()


def test_calibrations_belong_to_their_own_device(connecting, library, qtbot):  # noqa: F811
    """兩塊相同的板子都使用 AI0，只有一塊有校正。"""
    library.add(board("溫度", calibrations={"AI0": line()}))
    library.add(board("電壓", address="P2"))
    found = found_of(
        ("value_input", "T", {"unit": "K", "minimum": 280.0, "maximum": 370.0}),
        ("analog_input", "V"),
    )
    dialog = connecting(found)
    click(qtbot, dialog.add_button)
    use_board(qtbot, dialog.slots[0], "", "溫度")
    use_board(qtbot, dialog.slots[1], "", "電壓")
    assign(dialog, V=2)
    enter(dialog, T={"channel": "AI0"}, V={"channel": "AI0"})
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    dialog.applied(dialog.slots[1])["AI3"] = replace(line())
    dialog._explain()
    assert "「電壓」的校正和裝置設定中的不同" in dialog.message.text()
    dialog.accept()
    units = {name: c.unit for name, c in dialog.connection.outputs.available.items()}
    assert (units["溫度/AI0"], units["電壓/AI0"]) == ("K", "V")


def test_mixed_devices_confirm_only_the_real_outputs(  # noqa: F811
    opened, library, drivers, qtbot, monkeypatch
):
    """實機輸出時要核對；實機只讀取、由模擬裝置輸出時不會輸出到硬體。"""
    monkeypatch.setattr(device_dialog, "load_drivers", lambda: drivers)
    monkeypatch.setattr(device_dialog, "DeviceLibrary", lambda: library)
    bar = opened.device_bar
    asked = []

    def refuse(box):
        asked.append(box.text())
        box.escapeButton().click()

    for real_writes in (True, False):

        def fill(dialog, writer=1 if real_writes else 2):
            if len(dialog.slots) == 1:
                click(qtbot, dialog.add_button)
                use_board(qtbot, dialog.slots[0], "P1")
            assign(dialog, AO0=writer, AI0=3 - writer)
            enter(dialog, AO0={"channel": "AO0"} | OUTPUT, AI0={"channel": "AI0"})
            assert dialog.connect_button.isEnabled(), dialog.message.text()
            qtbot.mouseClick(dialog.connect_button, LEFT)

        set_up(qtbot, opened, closing(fill))
        qtbot.waitUntil(bar.output_button.isEnabled, timeout=WAIT)
        assert bar.mode.text() == "實機（尚未實機驗證）"
        shown = texts(bar)
        assert [("實機" in t, "只讀取" in t) for t in shown] == [
            (True, not real_writes),
            (False, real_writes),
        ]
        problems = []
        if real_writes:
            answer(refuse, problems)
            with patch.object(QMessageBox, "exec", EXEC):
                click(qtbot, bar.output_button)
            assert problems == [] and len(asked) == 1
            assert "硬體「相同的板子」（尚未實機驗證）。" in asked[0]
            assert "相同的板子/AO0（模型的「AO0」）" in asked[0] and "測試用的韌體" in asked[0]
            assert bar.connection.status.output is OutputState.DISABLED  # 沒有同意
            assert "會輸出到實際的硬體" in bar.mode.toolTip()
        else:
            assert "不會輸出" in bar.mode.toolTip()
            enable(qtbot, opened)
            assert len(asked) == 1
        click(qtbot, bar.link_button)
        qtbot.waitUntil(lambda: bar.idle, timeout=WAIT)


def test_long_names_do_not_widen_the_window(opened, qtbot):  # noqa: F811
    bar = opened.device_bar
    actuator, _ = link(qtbot, opened)
    narrow = bar.minimumSizeHint().width()
    status = bar.connection.status.devices[0]
    long = replace(status, device="<b>很長的名稱" * 30)
    bar.members.show_devices((long,) * 7, False)
    assert len(texts(bar)) == 7 and "…" in texts(bar)[0]
    assert bar.minimumSizeHint().width() <= max(narrow, 1100)
    assert "&lt;b>" in bar.members.badges[0].toolTip()
    bar.members.show_devices((long,), False)
    assert texts(bar) == []
