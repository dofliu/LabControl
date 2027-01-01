"""裝置管理：裝置設定的資料夾、編輯的表單，以及在「連接裝置」中選用與存回校正。沒有使用硬體。"""

import math
import random
from dataclasses import replace
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox
from test_calibration_gui import EXEC, during, finish, read_point, type_points
from test_device_gui import (  # noqa: F401
    LEFT,
    click,
    enable,
    enter,
    found_of,
    set_up,
    warm,
    window,
)
from test_deviceconfig import BUS, Bus, bus, line, listed
from test_main_window import WAIT, errors, save  # noqa: F401

from labcontrol.apps.devicelibrary import (
    DeviceLibrary,
    check_config,
    default_folder,
    driver_of,
)
from labcontrol.core.errors import MissingDependencyError
from labcontrol.core.registry import PluginProblem
from labcontrol.core.units import Quantity
from labcontrol.gui.device_dialog import DeviceDialog
from labcontrol.gui.device_editor import ChannelDialog, DeviceEditor
from labcontrol.gui.device_manager import DeviceManager
from labcontrol.io.calibration import Method
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction, Watchdog
from labcontrol.io.deviceconfig import DeviceConfig, DeviceConfigError, load_config
from labcontrol.io.drivers import (
    Driver,
    DriverRegistry,
    ListedChannel,
    SimulatedDriver,
    Target,
)
from labcontrol.io.simulated import GENERIC_CHANNELS, SimulatedDevice

ANALOG, DIGITAL, PWM, SERVO, COUNTER = ChannelKind
INPUT, OUTPUT = Direction


class Board(Driver):
    """通道由裝置查得，和控制板相同；沒有真的連接硬體。"""

    type_id, name = "sample.board", "測試板"
    opened = 0

    class device(SimulatedDevice):
        simulated = False
        watchdog = Watchdog("測試用的韌體", math.inf)

    def targets(self):
        return (Target("P1", "第一個"), Target("P2"))

    def _identify(self, address, timeout):
        type(self).opened += 1
        if address == "P9":
            raise TimeoutError("沒有回應")
        return self.device("相同的板子", GENERIC_CHANNELS, timeout=timeout)


@pytest.fixture
def drivers():
    registry = DriverRegistry()
    for driver in (Board, Bus):
        registry.register(driver)
    Board.opened = 0
    return registry


@pytest.fixture
def library(tmp_path):
    return DeviceLibrary(tmp_path / "devices")


def simulated(name="練習", **changes):
    spec = ChannelSpec("AI0", ANALOG, INPUT, 0, 5, "V")
    values = {"address": "simulated", "channels": [ListedChannel(spec, {"value": 1.5})]} | changes
    return DeviceConfig(name=name, driver="labcontrol.simulated", **values)


def board(name="板子", **changes):
    return DeviceConfig(name, "sample.board", **({"address": "P1"} | changes))


def answer(act, problems):
    """對話框開啟後執行 ``act``；事件迴圈中的例外記錄在 ``problems``。"""

    def run():
        dialog = QApplication.activeModalWidget()
        try:
            act(dialog)
        except BaseException as error:
            problems.append(error)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, run)


def press(qtbot, button, act):
    problems = []
    answer(act, problems)
    with patch.object(QMessageBox, "exec", EXEC):
        click(qtbot, button)
    if problems:
        raise problems[0]


def closing(act):
    """失敗時也關閉對話框，否則測試會一直等待。"""

    def run(dialog):
        try:
            act(dialog)
        finally:
            if dialog.isVisible():
                dialog.reject()

    return run


def choose_button(qtbot, text):
    def act(box):
        qtbot.mouseClick(next(b for b in box.buttons() if b.text() == text), LEFT)

    return act


def write(qtbot, box, text):
    box.setFocus()
    box.selectAll()
    if text.isascii():
        qtbot.keyClicks(box, text)
    else:  # 測試工具不能以按鍵輸入中文
        box.insert(text)


def names(tree, column=0):
    return [tree.topLevelItem(n).text(column) for n in range(tree.topLevelItemCount())]


def pick(tree, row):
    tree.setCurrentItem(tree.topLevelItem(row))


# --- 資料夾 ---


def test_folder_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "x"))
    assert default_folder() == tmp_path / "x" == DeviceLibrary().folder
    monkeypatch.delenv("LABCONTROL_DEVICES")
    assert default_folder().parts[-2:] == ("LabControl", "devices")


def test_files_are_added_changed_copied_and_deleted(library):
    assert library.devices == () and not library.folder.exists()
    first = library.add(simulated("水槽 1/2"))
    assert first.path.name == "水槽_1_2.lcdevice" and load_config(first.path) == first.config
    renamed = library.update(first, replace(first.config, name="乙"))
    assert renamed.path == first.path and library.devices == (renamed,)
    copies = [library.copy(renamed), library.copy(renamed)]
    assert [c.config.name for c in copies] == ["乙 複本", "乙 複本 2"]
    assert copies[0].config == replace(renamed.config, name="乙 複本")
    library.delete(copies[0])
    assert not copies[0].path.exists() and len(library.devices) == 2
    assert DeviceLibrary(library.folder).devices == library.devices


def test_names_are_unique_but_existing_files_are_still_shown(library):
    first = library.add(simulated("Tank"))
    other = library.add(simulated("B"))
    for act in (
        lambda: library.add(simulated(" tank")),
        lambda: library.update(other, simulated("TANK")),
    ):
        with pytest.raises(DeviceConfigError, match="已經有名稱是「Tank」"):
            act()
    assert library.update(first, simulated("TANK")).config.name == "TANK"  # 自己可以改大小寫
    (library.folder / "twin.lcdevice").write_bytes(first.path.read_bytes())
    library.reload()
    assert [library.title(d) for d in library.devices] == [
        "B",
        "TANK（Tank.lcdevice）",
        "TANK（twin.lcdevice）",
    ]


def test_changes_by_other_programs_are_not_lost(library):
    saved = library.add(simulated())
    text = saved.path.read_text("utf-8").replace("1.5", "2.5")
    saved.path.write_text(text, "utf-8")
    for act in (lambda: library.update(saved, simulated("新")), lambda: library.delete(saved)):
        with pytest.raises(DeviceConfigError, match="已被其他程式改過"):
            act()
    assert saved.path.read_text("utf-8") == text
    library.reload()
    library.delete(library.devices[0])
    library.add(simulated())
    library.devices[0].path.unlink()
    library.delete(library.devices[0])  # 已經不在了
    assert library.devices == ()


def test_damaged_files_do_not_hide_the_others(library, tmp_path):
    library.add(simulated())
    (library.folder / "壞.lcdevice").write_text("{", "utf-8")
    (library.folder / "無關.txt").write_text("x", "utf-8")
    library.reload()
    assert len(library.devices) == 1
    (problem,) = library.problems
    assert "壞.lcdevice" in str(problem)
    (tmp_path / "檔案").write_text("", "utf-8")
    broken = DeviceLibrary(tmp_path / "檔案")
    assert "確認它是資料夾" in str(broken.problems[0])
    with pytest.raises(DeviceConfigError, match="無法建立資料夾"):
        broken.add(simulated())


def test_missing_driver_lists_the_disabled_ones(drivers):
    config = simulated()
    assert isinstance(driver_of(config, DriverRegistry()), SimulatedDriver)
    other = replace(config, driver="sample.none")
    with pytest.raises(DeviceConfigError, match="找不到驅動「sample.none」") as caught:
        driver_of(other, drivers)
    assert "停用" not in str(caught.value)
    error = MissingDependencyError("沒有 pyserial", fix="執行 pip install pyserial")
    drivers.problems = (PluginProblem("serial", error),)
    with pytest.raises(DeviceConfigError) as caught:
        driver_of(other, drivers)
    assert "serial（沒有 pyserial）" in caught.value.reason
    assert caught.value.fix == "執行 pip install pyserial"


def test_checking_a_simulated_device_finds_values_it_cannot_use():
    spec = ChannelSpec("AO0", ANALOG, OUTPUT, 0, 5, "V")
    config = simulated(channels=[ListedChannel(spec, {"value": 1.0})])
    with pytest.raises(Exception, match="是輸出，不能設定讀值"):
        check_config(config, SimulatedDriver())


# --- 編輯 ---


@pytest.fixture
def editor(qtbot, drivers):
    def make(config=None, save=None):
        stored = []
        dialog = DeviceEditor(config, drivers, save or stored.append)
        dialog.stored = stored
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitUntil(lambda: dialog._listing is None, timeout=WAIT)
        return dialog

    return make


def random_bus(rng):
    """含有各種通道、校正與單位寫法的設定。"""
    channels, calibrations = [], {}
    for n in range(rng.randint(1, 5)):
        kind, way = rng.choice(
            [(ANALOG, INPUT), (ANALOG, OUTPUT), (DIGITAL, INPUT), (PWM, OUTPUT), (SERVO, OUTPUT),
             (COUNTER, INPUT)]
        )
        name, limits = f"C{n}", {}
        if kind is ANALOG:
            limits = {"minimum": -rng.random(), "maximum": rng.uniform(1, 1e6), "unit": "V"}
        if kind is SERVO:
            limits = {"minimum": rng.uniform(1e-4, 1e-3), "maximum": 0.0025}
        if kind is COUNTER:
            limits = {"minimum": rng.choice([0, -(2**31)]), "maximum": 2**31 - 1}
        settings = {"register": rng.randint(0, 65535)}
        if rng.random() < 0.5:
            settings["format"] = rng.choice(["int16", "float32"])
        if rng.random() < 0.5:
            settings["topic"] = rng.choice(["", "a/b", " 前後空白 "])
        pin = rng.choice(["", "A7"])
        channels.append(ListedChannel(ChannelSpec(name, kind, way, pin=pin, **limits), settings))
        if kind is ANALOG and rng.random() < 0.5:
            calibrations[name] = line()
    settings = {}
    if rng.random() < 0.5:
        settings["station"] = rng.randint(1, 247)
    if rng.random() < 0.5:
        settings["pause"] = rng.choice([Quantity(20, "ms"), 0.1 + 0.2, 0.01])
    return bus(
        timeout=rng.uniform(0.01, 9), settings=settings, channels=channels,
        calibrations=calibrations,
    )  # fmt: skip


def test_saving_without_changes_keeps_the_same_settings(editor, qtbot):
    rng = random.Random(11)
    for _ in range(40):
        config = random_bus(rng)
        dialog = editor(config)
        for n, channel in enumerate(config.channels):  # 逐一開啟並按「確定」
            pick(dialog.channels, n)
            press(qtbot, dialog.edit_button, lambda d: qtbot.mouseClick(d.ok_button, LEFT))
            assert dialog._channels[n] == channel
        click(qtbot, dialog.save_button)
        assert dialog.stored == [config] and not dialog.isVisible()


def test_everything_that_is_missing_is_explained(editor, qtbot):
    dialog = editor()
    assert "沒有填寫名稱" in dialog.message.text() and not dialog.save_button.isEnabled()
    write(qtbot, dialog.name, "水槽")
    assert "沒有列出通道" in dialog.message.text()  # 模擬裝置，不必填寫位址
    assert not dialog.address.isVisible()
    dialog.kind.setCurrentIndex(dialog.kind.findData("sample.bus"))
    assert "沒有填寫位址" in dialog.message.text() and dialog.address.isVisible()
    write(qtbot, dialog.address.lineEdit(), "10.0.0.5")
    write(qtbot, dialog.timeout, "0")
    assert "逾時時間不合規定" in dialog.message.text()
    write(qtbot, dialog.timeout, "1")

    def channel(d):
        assert "沒有填寫名稱" in d.message.text()
        write(qtbot, d.name, "T1")
        assert d.focusWidget() is d.name  # 顯示錯誤時不可移動游標
        assert "沒有填寫下限" in d.message.text()
        write(qtbot, d.low, "5")
        write(qtbot, d.high, "5")
        assert "下限須小於上限" in d.message.text()
        write(qtbot, d.high, "500")
        write(qtbot, d.unit, "mV")
        assert "不是 SI" in d.message.text() and "例如 V" in d.message.text()
        write(qtbot, d.unit, "K")
        assert "沒有填寫「暫存器」" in d.message.text() and d.form.fields["register"].text() == ""
        assert d.form.hints["register"].text().startswith("必填")
        d.accept()  # 按 Enter 也不可略過
        assert d.isVisible()
        write(qtbot, d.form.fields["register"], "0")  # 和預設值相同也算已經填寫
        assert d.message.text() == "" and d.ok_button.isEnabled()
        qtbot.mouseClick(d.ok_button, LEFT)

    press(qtbot, dialog.add_button, channel)
    click(qtbot, dialog.save_button)
    (config,) = dialog.stored
    assert config == bus(address="10.0.0.5", channels=[listed(low=5.0, register=0)])


def test_counter_channel_is_entered_with_the_mouse(editor, qtbot):
    dialog = editor()
    write(qtbot, dialog.name, "轉軸")

    def channel(d):
        d.kind.setCurrentIndex(d.kind.findText("計數輸入"))
        write(qtbot, d.name, "CNT0")
        label = d._rows.labelForField(d._range)
        assert label.text() == "範圍" and not d.unit.isVisible()
        write(qtbot, d.low, "1")
        write(qtbot, d.high, "255")
        assert "範圍包含 0" in d.message.text()
        write(qtbot, d.low, "0")
        write(qtbot, d.form.fields["value"], "300")  # 累計的計數可以超出範圍
        assert d.message.text() == "", d.message.text()
        qtbot.mouseClick(d.ok_button, LEFT)

    press(qtbot, dialog.add_button, channel)
    click(qtbot, dialog.save_button)
    ((found,),) = [config.channels for config in dialog.stored]
    assert found.spec == ChannelSpec("CNT0", COUNTER, INPUT, 0, 255)


def test_channels_are_renamed_copied_and_removed_with_their_calibrations(editor, qtbot):
    channels = [listed("AI09", register=3), listed("T", register=4)]
    found = {"AI09": line("K"), "T": line("K")}
    dialog = editor(bus(channels=channels, calibrations=found))
    assert names(dialog.channels, 4) == ["已校正", "已校正"]
    pick(dialog.channels, 0)
    click(qtbot, dialog.copy_button)
    pick(dialog.channels, 2)
    click(qtbot, dialog.copy_button)
    assert names(dialog.channels) == ["AI09", "AI10", "T", "T2"]
    assert names(dialog.channels, 4) == ["已校正", "", "已校正", ""]  # 複本是另一個感測器

    def rename(d):
        write(qtbot, d.name, "AI10")
        assert "已經有通道「AI10」" in d.message.text()
        write(qtbot, d.name, "X")
        qtbot.mouseClick(d.ok_button, LEFT)

    pick(dialog.channels, 0)
    press(qtbot, dialog.edit_button, rename)
    pick(dialog.channels, 2)
    click(qtbot, dialog.remove_button)
    assert names(dialog.channels) == ["X", "AI10", "T2"] and names(dialog.calibrations) == ["X"]
    click(qtbot, dialog.save_button)
    (config,) = dialog.stored
    assert config.calibrations == {"X": line("K")}
    assert [c.settings["register"] for c in config.channels] == [3, 3, 4]
    assert [c.spec.pin for c in config.channels] == ["X", "AI10", "T2"]


def test_removing_a_calibration(editor, qtbot):
    dialog = editor(board(calibrations={"AI0": line(), "AI1": line()}))
    assert dialog.discovered.isVisible() and not dialog.channels.isVisible()
    assert not dialog.drop_button.isEnabled()
    pick(dialog.calibrations, 1)
    click(qtbot, dialog.drop_button)
    click(qtbot, dialog.save_button)
    assert dialog.stored == [board(calibrations={"AI0": line()})]


def test_channels_of_a_discovering_driver_are_dropped(editor, qtbot):
    """手動修改檔案時可能列出通道；儲存後移除，才能使用。"""
    dialog = editor(board(channels=[ListedChannel(GENERIC_CHANNELS[0])]))
    click(qtbot, dialog.save_button)
    assert dialog.stored == [board()]


def test_copied_channels_continue_the_number(editor, qtbot):
    dialog = editor(bus(channels=[listed("AI01"), listed("AI03"), listed("B_9")]))
    for row in (0, 0, 4):
        pick(dialog.channels, row)
        click(qtbot, dialog.copy_button)
    assert names(dialog.channels) == ["AI01", "AI04", "AI02", "AI03", "B_9", "B_10"]


def test_driver_cannot_be_changed_later_and_lists_are_kept_apart(editor, qtbot):
    assert not editor(bus()).kind.isEnabled()
    dialog = editor()
    write(qtbot, dialog.name, "甲")
    dialog._listed["labcontrol.simulated"] = list(simulated().channels)
    dialog.kind.setCurrentIndex(dialog.kind.findData("sample.board"))
    qtbot.waitUntil(lambda: dialog.address.count() == 2, timeout=WAIT)
    assert dialog.address.place == ""  # 不替使用者選擇
    dialog.address.setCurrentIndex(0)
    assert dialog._built() == board("甲")  # 沒有帶入模擬裝置的通道
    dialog.kind.setCurrentIndex(0)
    assert dialog._built() == simulated("甲", timeout=1.0)
    assert Board.opened == 0


def test_failure_to_save_keeps_the_dialog(editor, qtbot):
    def refuse(config):
        raise DeviceConfigError("磁碟已滿", fix="清出空間")

    dialog = editor(simulated(), refuse)
    click(qtbot, dialog.save_button)
    assert dialog.isVisible() and "磁碟已滿" in dialog.message.text()


# --- 管理 ---


@pytest.fixture
def manager(qtbot, drivers, library):
    def make():
        dialog = DeviceManager(drivers=drivers, library=library)
        qtbot.addWidget(dialog)
        dialog.show()
        return dialog

    return make


def test_manager_shows_problems_and_never_connects(manager, library, drivers, qtbot):
    error = MissingDependencyError("沒有 pyserial", fix="執行 pip install pyserial")
    drivers.problems = (PluginProblem("serial", error),)
    library.add(board("B", calibrations={"AI0": line()}))
    library.add(replace(board("C"), driver="labcontrol.serial"))
    library.add(bus(name="D", channels=[]))
    library.add(simulated("A"))
    (library.folder / "壞.lcdevice").write_text("{", "utf-8")
    library.reload()
    dialog = manager()
    assert names(dialog.devices) == ["A", "B", "C", "D"]
    assert names(dialog.devices, 1) == ["模擬裝置", "測試板", "labcontrol.serial", "匯流排"]
    assert names(dialog.devices, 2) == ["—", "P1", "P1", "—"]
    assert names(dialog.devices, 3) == ["沒有問題", "沒有問題", "有問題", "有問題"]
    assert "壞.lcdevice" in dialog.problems.text()
    pick(dialog.devices, 1)
    assert "連接時由裝置查得" in dialog.detail.text() and "已校正：AI0" in dialog.detail.text()
    pick(dialog.devices, 2)
    assert "pip install pyserial" in dialog.detail.text()
    assert not dialog.edit_button.isEnabled() and dialog.copy_button.isEnabled()
    dialog._edit()  # 按兩下也不可開啟
    pick(dialog.devices, 3)
    assert "沒有列出通道" in dialog.detail.text() and dialog.edit_button.isEnabled()
    assert names(dialog.drivers) == ["模擬裝置", "測試板", "匯流排", "serial"]
    assert names(dialog.drivers, 1) == ["可以使用"] * 3 + ["已停用"]
    assert names(dialog.drivers, 2)[1] == "尚未實機驗證"
    assert "執行 pip install pyserial" in names(dialog.drivers, 2)[3]
    assert Board.opened == 0


def test_copy_delete_and_reload(manager, library, qtbot):
    saved = library.add(simulated("A"))
    dialog = manager()
    click(qtbot, dialog.copy_button)
    assert names(dialog.devices) == ["A", "A 複本"]
    assert dialog.selected.config.name == "A 複本"
    press(qtbot, dialog.delete_button, choose_button(qtbot, "取消"))
    assert len(library.devices) == 2
    press(qtbot, dialog.delete_button, lambda box: qtbot.keyClick(box, Qt.Key.Key_Return))
    assert len(library.devices) == 2  # 預設是取消
    press(qtbot, dialog.delete_button, choose_button(qtbot, "刪除"))
    assert names(dialog.devices) == ["A"] and saved.path.exists()
    saved.path.write_text(saved.path.read_text("utf-8").replace('"A"', '"Z"'), "utf-8")
    with pytest.raises(DeviceConfigError):
        library.delete(dialog.selected)
    click(qtbot, dialog.reload_button)
    assert names(dialog.devices) == ["Z"]
    press(qtbot, dialog.delete_button, choose_button(qtbot, "刪除"))
    assert names(dialog.devices) == [] and not dialog.edit_button.isEnabled()
    assert "還沒有裝置" in dialog.detail.text()


# --- 在「連接裝置」中使用 ---


@pytest.fixture
def connecting(qtbot, drivers, library):
    def make(found=None, setup=None):
        found = found or found_of(("analog_input", "AI0"))
        dialog = DeviceDialog(found, setup, drivers=drivers, library=library)
        qtbot.addWidget(dialog)
        dialog.show()
        return dialog

    return make


def select(dialog, name):
    kind = dialog.sources.kind
    kind.setCurrentIndex(kind.findText(name))


def read(qtbot, dialog):
    click(qtbot, dialog.sources.read_button)
    qtbot.waitUntil(lambda: dialog.sources._reading is None, timeout=WAIT)


def test_whole_flow_with_the_mouse(window, qtbot, tmp_path, monkeypatch):  # noqa: F811
    """由空的資料夾建立模擬裝置、校正、存回、連線並輸出；結果和手算相同。"""
    monkeypatch.setenv("LABCONTROL_DEVICES", str(tmp_path / "devices"))
    assert window.open_file(save(tmp_path / "a.lcmodel", warm, stop_time="1000"))

    def channel(name, kind, low="", high="", value=""):
        def act(d):
            assert isinstance(d, ChannelDialog)
            write(qtbot, d.name, name)
            d.kind.setCurrentIndex(d.kind.findText(kind))
            if low:
                write(qtbot, d.low, low)
                write(qtbot, d.high, high)
            if value:
                write(qtbot, d.form.fields["value"], value)
            assert d.ok_button.isEnabled(), d.message.text()
            qtbot.mouseClick(d.ok_button, LEFT)

        return act

    def edit(d):
        write(qtbot, d.name, "加熱練習")
        press(qtbot, d.add_button, channel("AI3", "類比輸入", "0", "5", "1.75"))
        press(qtbot, d.add_button, channel("PWM1", "PWM輸出"))
        assert names(d.channels, 2) == ["0 到 5 V", "0 到 1"]
        click(qtbot, d.save_button)

    def manage(d):
        assert isinstance(d, DeviceManager)
        press(qtbot, d.add_button, edit)
        assert names(d.devices) == ["加熱練習"] and names(d.devices, 3) == ["沒有問題"]

    problems = []
    answer(manage, problems)
    window.devices_action.trigger()
    assert problems == []
    assert window.device_bar.idle  # 沒有自動連線

    def sensor(d):
        d.unit.setText("degC")
        d.method.setCurrentIndex(d.method.findData(Method.TWO_POINT))
        read_point(qtbot, d, 0.5, 0)
        read_point(qtbot, d, 3.0, 100)
        finish(qtbot, d)

    def heater(d):
        d.method.setCurrentIndex(d.method.findData(Method.TWO_POINT))
        type_points(qtbot, d, [(0.04, 0), (1, 48)])
        finish(qtbot, d, "示範：功率計")

    def first(d):
        select(d, "加熱練習")
        assert not d.sources.read_button.isVisible()  # 沒有硬體，不必讀取
        assert "來自「裝置管理」中的設定" in d.about.text()
        enter(d, IN0={"channel": "AI3"}, OUT0={"channel": "PWM1"})
        assert not d.save_button.isEnabled()
        during(qtbot, d, "IN0", sensor)
        during(qtbot, d, "OUT0", heater)
        enter(d, OUT0={"safe": "0", "rate": "不限制"})
        assert "還沒有存回" in d.message.text()
        click(qtbot, d.save_button)
        assert not d.save_button.isEnabled() and "還沒有存回" not in d.message.text()
        with d.slots[0].device.connect("AI3") as device:  # 校正時設定的電壓不可留下
            assert device.read().values == {"AI3": 1.75}
        assert d.connect_button.isEnabled(), d.message.text()
        d.reject()

    set_up(qtbot, window, closing(first))
    window._device_setup = None  # 和重新開啟程式相同，只剩下檔案

    def second(d):
        select(d, "加熱練習")
        enter(
            d,
            IN0={"channel": "AI3"},
            OUT0={"channel": "PWM1", "safe": "0", "rate": "不限制"},
        )
        assert d.connect_button.isEnabled(), d.message.text()
        qtbot.mouseClick(d.connect_button, LEFT)

    set_up(qtbot, window, closing(second))
    bar = window.device_bar
    qtbot.waitUntil(lambda: bar.connected and bar.connection.status.busy == "", timeout=WAIT)
    assert bar.mode.text() == "模擬裝置"
    device = bar.connection.devices[0]._device
    window.run_action.trigger()
    enable(qtbot, window)
    # 1.75 V → 50 °C；2 × (60 - 50) = 20 W → (20 + 2) / 50
    qtbot.waitUntil(lambda: device.output("PWM1") == pytest.approx(0.44, abs=1e-9), timeout=WAIT)
    window.stop_action.trigger()
    qtbot.waitUntil(lambda: device.output("PWM1") == pytest.approx(0.04, abs=1e-9), timeout=WAIT)


def test_read_board_is_saved_and_used_again(connecting, library, qtbot):
    dialog = connecting()
    assert not dialog.save_button.isVisible()  # 依模型產生的模擬裝置沒有東西可以保存
    select(dialog, "測試板（尚未實機驗證）")
    dialog.sources.address.setEditText("P2")
    assert not dialog.save_button.isEnabled()
    read(qtbot, dialog)
    dialog.applied(dialog.slots[0])["AI1"] = line()
    library.add(simulated("重複"))
    asked = []

    def store(d):
        assert isinstance(d, QInputDialog)
        asked.append(d.textValue())
        d.setTextValue("重複" if len(asked) == 1 else " 感測器 ")
        if len(asked) == 1:
            answer(refused, problems)
        d.accept()

    def refused(box):
        assert "已經有名稱是「重複」" in box.text()
        answer(store, problems)
        box.accept()

    problems = []
    press(qtbot, dialog.save_button, store)
    assert problems == [] and asked == ["相同的板子", "重複"]
    saved = next(d for d in library.devices if d.config.name == "感測器")
    assert saved.config == board("感測器", address="P2", calibrations={"AI1": line()})
    assert dialog.sources.saved == saved and dialog.connect_button.isEnabled()
    assert Board.opened == 1  # 存檔後不必重新讀取
    assert not dialog.sources.address.isEnabled() and not dialog.save_button.isEnabled()

    kept = dialog.setup
    again = connecting(setup=kept)
    assert again.setup == kept and again.connect_button.isEnabled() and Board.opened == 1

    library.update(saved, replace(saved.config, calibrations={"AI0": line()}))
    changed = connecting(setup=kept)  # 檔案改過，先前讀取的內容不再使用
    assert changed.slots[0].device is None and not changed.connect_button.isEnabled()
    assert "還沒有讀取裝置的通道" in changed.message.text()
    read(qtbot, changed)
    assert changed.applied(changed.slots[0]) == {"AI0": line()} and Board.opened == 2

    library.delete(library.find(saved.path))
    gone = connecting(setup=kept)
    assert gone.sources.simulated and gone.applied(gone.slots[0]) == {}


def test_equal_boards_keep_their_own_calibrations(connecting, library, qtbot):
    """相同的板子接不同的感測器，校正不可混用。"""
    library.add(board("甲", calibrations={"AI0": line()}))
    library.add(board("乙", address="P2"))
    dialog = connecting()
    select(dialog, "甲")
    read(qtbot, dialog)
    assert dialog.applied(dialog.slots[0]) == {"AI0": line()}
    assert dialog.rows["AI0"].chosen is None  # 校正成 K，和模型的 V 不同，因此不預先選擇
    enter(dialog, AI0={"channel": "AI0"})
    assert "K" in dialog.message.text() and not dialog.connect_button.isEnabled()
    enter(dialog, AI0={"channel": "AI2"})
    select(dialog, "乙")
    assert dialog.slots[0].device is None
    read(qtbot, dialog)
    assert dialog.applied(dialog.slots[0]) == {} and dialog.connect_button.isEnabled()
    assert dialog.rows["AI0"].chosen.name == "AI0"  # 沒有沿用另一塊板子的選擇
    select(dialog, "甲")
    read(qtbot, dialog)
    assert dialog.applied(dialog.slots[0]) == {"AI0": line()} and dialog.rows["AI0"].chosen.name == "AI2"
    select(dialog, "測試板（尚未實機驗證）")
    dialog.sources.address.setEditText("P1")
    read(qtbot, dialog)
    assert dialog.applied(dialog.slots[0]) == {}


def test_calibrated_channel_with_the_same_name_is_chosen(connecting, library):
    """通道原本是 V，校正後才符合模型的 K。"""
    found = found_of(("value_input", "AI0", {"unit": "K", "minimum": 280.0, "maximum": 370.0}))
    library.add(simulated("有校正", calibrations={"AI0": line()}))
    library.add(simulated("沒有校正"))
    dialog = connecting(found)
    select(dialog, "有校正")
    assert dialog.rows["AI0"].chosen.name == "AI0" and dialog.connect_button.isEnabled()
    select(dialog, "沒有校正")
    assert dialog.rows["AI0"].chosen is None


def test_unusable_settings_are_explained_before_reading(connecting, library, qtbot):
    library.add(replace(board("無"), driver="sample.none"))
    library.add(bus(name="缺", channels=[]))
    library.add(board("慢", address="P9"))
    (library.folder / "壞.lcdevice").write_text("{", "utf-8")
    library.reload()
    dialog = connecting()
    assert "另有 1 個裝置設定檔無法使用" in dialog.message.text()
    for name, reason in (("無", "找不到驅動「sample.none」"), ("缺", "沒有列出通道")):
        select(dialog, name)
        assert reason in dialog.message.text() and not dialog.sources.read_button.isEnabled()
        assert not dialog.connect_button.isEnabled()
    select(dialog, "慢")
    assert "還沒有讀取" in dialog.message.text() and Board.opened == 0
    read(qtbot, dialog)
    assert "沒有回應" in dialog.message.text() and not dialog.connect_button.isEnabled()


def test_bus_receives_the_listed_channels(connecting, library, qtbot, monkeypatch):
    monkeypatch.setenv(BUS.secrets[0].variable("sample.bus"), "密")
    library.add(bus(name="匯", channels=[listed("AI0", unit="V", low=0.0, high=5.0)]))
    dialog = connecting()
    select(dialog, "匯")
    read(qtbot, dialog)
    assert dialog.connect_button.isEnabled(), dialog.message.text()
    assert Bus.received.channels[0].settings["register"] == 7
