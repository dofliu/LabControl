"""驅動的清單與命令列，不需要 pyserial。外掛使用真正的安裝資訊。"""

import subprocess
import sys

import pytest

from labcontrol import cli
from labcontrol.core.errors import SpecError
from labcontrol.io import drivers
from labcontrol.io.device import ChannelKind, ChannelSpec, DeviceDataError, Direction, WatchdogError
from labcontrol.io.drivers import Driver, DriverRegistry, Target, UnknownDriverError
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice


class Sample(Driver):
    type_id = "sample.a"
    name = "甲"
    device = SimulatedDevice
    unit = "V"

    def targets(self):
        return (Target("P1", "說明\x1b[2J"), Target("P2"))

    def _identify(self, address, timeout):
        channel = ChannelSpec("A0", ChannelKind.ANALOG, Direction.INPUT, 0.0, 5.0, self.unit)
        return SimulatedDevice(address, [channel], timeout=timeout)


def test_registered_drivers_identify_devices():
    registry = DriverRegistry()
    registry.register(Sample)
    assert len(registry) == 1
    device = registry.get("sample.a").identify("P1", timeout=0.4)
    assert device.name == "P1" and device.timeout == 0.4
    assert [driver.name for driver in registry] == ["甲"]
    with pytest.raises(UnknownDriverError, match="sample.b"):
        registry.get("sample.b")


@pytest.mark.parametrize("unit", ["mV", "不是單位"])
def test_channels_must_use_si_units(unit):
    driver = type("Bad", (Sample,), {"unit": unit})()
    with pytest.raises(DeviceDataError, match="單位") as caught:
        driver.identify("P1")
    assert caught.value.channel == "A0"


@pytest.mark.parametrize(
    ("loaded", "reason"),
    [
        (Sample(), "不是驅動類別"),
        (SimulatedDevice, "不是驅動類別"),
        (type("X", (Sample,), {"type_id": " "}), "沒有 type_id"),
        (type("X", (Sample,), {"name": None}), "沒有 name"),
        (type("X", (Sample,), {"device": int}), "沒有裝置類別"),
        (type("X", (Sample,), {"name": "乙"}), "重複"),
    ],
)
def test_unusable_drivers_are_rejected(loaded, reason):
    registry = DriverRegistry()
    registry.register(Sample)
    with pytest.raises(SpecError, match=reason):
        registry.register(loaded)
    assert [driver.name for driver in registry] == ["甲"]


def test_command_line_lists_targets_and_disabled_drivers(monkeypatch, capsys):
    registry = DriverRegistry()
    registry.register(Sample)
    monkeypatch.setattr(drivers, "load_drivers", lambda: registry)
    assert cli.main(["devices"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "甲（模擬裝置）：2 個",
        r"  P1：說明\x1b[2J",
        "  P2",
    ]


# 每種情形都在新的程序執行，因為已載入的模組不會再次載入。
@pytest.mark.parametrize(
    ("prepare", "plugin", "package", "name"),
    [
        # 和沒有安裝相同
        ("sys.modules['serial'] = None", "serial", "pyserial", "序列埠"),
        ("sys.modules['paho'] = None", "mqtt", '"paho-mqtt>=2.1,<3"', "MQTT"),
        # 名稱相同但內容無關的套件
        ("sys.modules['serial'] = types.ModuleType('serial')", "serial", "pyserial", "序列埠"),
    ],
)
def test_software_works_without_optional_packages(prepare, plugin, package, name):
    code = f"import sys, types\n{prepare}\nfrom labcontrol import cli\n"
    for command, status in (("info", 0), ("devices", 1)):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", f"{code}sys.exit(cli.main(['{command}']))"],
            capture_output=True,
            encoding="utf-8",
        )
        assert result.returncode == status, result.stderr
        assert f"[停用] 外掛「labcontrol：{plugin}」已停用" in result.stdout
        assert f"pip install {package}" in result.stdout
        assert f"[驅動] {name}" not in result.stdout  # 其他驅動不受影響


def test_plugin_without_a_watchdog_can_only_read():
    """外掛漏填時，經由驅動取得的裝置也不能輸出。"""

    class Plugin(SimulatedDevice):
        simulated = False

    class Careless(Sample):
        device = Plugin

        def _identify(self, address, timeout):
            return Plugin(address, timeout=timeout)

    registry = DriverRegistry()
    registry.register(Careless)
    device = registry.get("sample.a").identify("P1")
    with pytest.raises(WatchdogError):
        SafeOutputs(device, {"AO0": OutputLimit(0.0, rate=1.0)})
    with pytest.raises(WatchdogError):
        device.connect("AO0")
    with device.connect("AI0"):
        assert device.read().values["AI0"] == 0.0
