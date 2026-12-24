"""執行前的檢查：命令列與圖形介面共用。"""

import pytest

from labcontrol.apps.checking import code_listing, examine, prepare
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model, Severity
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.engine.compiler import CompileError

PYTHON = "labcontrol.custom.python_function"
SETTINGS = SimulationSettings(step="0.01", stop_time="1")


def custom_model(code: str) -> Model:
    model = Model(load_library())
    source = model.add("labcontrol.sources.constant")
    block = model.add(PYTHON, "自訂", {"code": code})
    scope = model.add("labcontrol.output.scope")
    model.connect((source, "y"), (block, "u1"))
    model.connect((block, "y1"), (scope, "u1"))
    return model


def test_examining_neither_runs_nor_approves_custom_code(tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w')\n\ndef outputs(t, u, p):\n    return u[0]"
    model = custom_model(code)
    assert examine(model, SETTINGS) == ()
    assert not marker.exists()
    assert list(model.pending_code.values()) == [code]  # 原模型仍須由使用者同意
    with pytest.raises(CompileError, match="尚未同意"):
        prepare(model, SETTINGS)


def test_other_problems_are_listed_together_with_custom_code():
    model = custom_model("def outputs(t, u, p):\n    return u[0]")
    gain = model.add("labcontrol.math.gain", "沒有接線")
    notices = examine(model, SETTINGS)
    assert any(n.severity is Severity.ERROR and "沒有接線" in n.text for n in notices)
    assert not any("尚未同意" in n.text for n in notices)
    model.remove(gain)
    assert examine(model, SETTINGS) == ()


@pytest.mark.parametrize(
    ("settings", "word"),
    [
        (SimulationSettings(solver="不存在"), "沒有求解器"),
        (SimulationSettings(step="0.3", stop_time="1"), "結束時間"),
    ],
)
def test_simulation_settings_are_checked(settings, word):
    model = custom_model("def outputs(t, u, p):\n    return u[0]")
    (notice,) = examine(model, settings)
    assert notice.severity is Severity.ERROR
    assert word in notice.text


def test_model_without_recorder_gets_a_warning():
    model = Model(load_library())
    model.add("labcontrol.sources.constant")
    notices = examine(model, SETTINGS)
    assert [n.severity for n in notices if "記錄模組" in n.text] == [Severity.WARNING]


def test_code_listing_cannot_hide_content():
    model = custom_model("def outputs(t, u, p):\r    x = '\u202e\x1b[2K'\n    return u[0]")
    lines = code_listing(model).split("\n")
    assert lines[0].startswith("模組「自訂」")
    assert [line.split(" | ")[0].strip() for line in lines[1:]] == ["1", "2", "3"]
    assert "\\u202e\\x1b[2K" in lines[2]
