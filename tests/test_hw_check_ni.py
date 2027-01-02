"""NI-DAQmx 的測試程式，在原廠驅動的替身上執行。沒有使用原廠驅動與硬體。"""

import json
import math
import time

import pytest

pytest.importorskip("nidaqmx")

from ni_runtime import E, Hardware, Runtime, install
from test_hw_check import answers, failed, loaded, saved

from labcontrol.io import ni_daq

NAMES = [
    "向驅動查詢通道",
    "逐點讀取",
    "同時使用時說明原因",
    "連續擷取",
    "擷取之後逐點讀取",
    "太久沒有取回時發現遺失",
]


class RealTime(Runtime):
    """時鐘配合實際的時間。"""

    now = property(lambda self: time.monotonic(), lambda self, value: None)


@pytest.fixture
def check(monkeypatch, tmp_path):
    module = loaded("ni_daqmx", monkeypatch, tmp_path)
    monkeypatch.setattr(module, "COUNT", 300)
    monkeypatch.setattr(ni_daq, "BUFFER_SECONDS", 0.2)
    monkeypatch.setattr(ni_daq, "_LEAST_BUFFER", 10)
    return module


@pytest.fixture
def ni(monkeypatch):
    found = install(monkeypatch, RealTime(Dev1=Hardware("USB-6009", simulated=True)))
    found.devices["Dev1"].signals["ai0"] = lambda t: 10.2 * math.sin(20 * t)  # 含雜訊的滿刻度
    return found


def test_imitation(check, ni, tmp_path, capsys):
    path = tmp_path / "a.json"
    assert check.main(["--device", "Dev1", "--output", str(path)], answers()) == 0
    result = json.loads(path.read_text(encoding="utf-8"))
    assert [c["name"] for c in result["checks"]] == NAMES and failed(result) == []
    assert result["simulated"] and result["passed"] and result["ni_daqmx"] == "26.5.0"
    shown = capsys.readouterr().out
    assert "不是實測資料" in shown and "不能當成實機驗證" in shown
    assert not ni.tasks


def test_hardware_result_is_saved(check, ni):
    ni.devices["Dev1"].simulated = False
    assert check.main(["--device", "Dev1", "--wiring", "rse"], answers("USB-6009", "甲")) == 0
    name, result = saved(check)
    assert name.startswith("NI-USB-6009-") and not result["simulated"]
    assert result["driver"] == "labcontrol.nidaqmx" and result["tester"] == "甲"
    # 型號不可和裝置的名稱一起移除。
    assert result["board_model"] == "USB-6009" and result["board"].startswith("USB-6009，")


def test_device_without_a_clock(check, ni, tmp_path):
    ni.devices["Dev1"].rates = None
    path = tmp_path / "a.json"
    assert check.main(["--device", "Dev1", "--output", str(path)], answers()) == 0
    result = json.loads(path.read_text(encoding="utf-8"))
    assert [c["name"] for c in result["checks"]] == NAMES[:3] and result["complete"]


def test_problems_are_found(check, ni, tmp_path, monkeypatch):
    """取樣率錯誤、沒有獨占與沒有發現遺失時不通過。"""
    usual = ni.get_timing_attribute_double

    def wrong(handle, attribute):
        return usual(handle, attribute) * (2 if attribute == 0x1344 else 1)

    monkeypatch.setattr(ni, "get_timing_attribute_double", wrong, raising=False)
    monkeypatch.setattr(ni, "_reserve", lambda task: None, raising=False)
    monkeypatch.setattr(ni_daq, "BUFFER_SECONDS", 0.05)
    monkeypatch.setattr(ni_daq, "_LEAST_BUFFER", 100_000)
    path = tmp_path / "a.json"
    assert check.main(["--device", "Dev1", "--output", str(path)], answers()) == 1
    result = json.loads(path.read_text(encoding="utf-8"))
    assert {NAMES[2], NAMES[5]} <= set(failed(result))


def test_unplugged_while_testing(check, ni, tmp_path):
    ni.devices["Dev1"].fault = E.DEV_CANNOT_BE_ACCESSED
    path = tmp_path / "a.json"
    assert check.main(["--device", "Dev1", "--output", str(path)], answers()) == 1
    result = json.loads(path.read_text(encoding="utf-8"))
    assert not result["complete"] and "找不到裝置" in result["problem"]


def test_devices_are_listed(check, ni, capsys):
    assert check.main([], answers()) == 2
    assert "Dev1  USB-6009，原廠驅動的模擬裝置" in capsys.readouterr().err


def test_without_the_runtime(check, capsys):
    """這台電腦沒有原廠驅動時說明原因。"""
    try:
        ni_daq.NiDriver()
    except ni_daq.MissingDependencyError:
        assert check.main(["--device", "Dev1"], answers()) == 2
        assert "原廠驅動" in capsys.readouterr().err
    else:
        pytest.skip("這台電腦安裝了原廠驅動")
