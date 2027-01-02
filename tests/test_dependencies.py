"""檢查藍圖第 3 節的相依方向：只能由上往下。"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import labcontrol

ROOT = Path(labcontrol.__file__).parent
# 由下往上；每一層只能使用自己與排在前面的層。
LAYERS = ("core", "io", "analysis", "blocks", "engine", "apps", "gui")
GUI_ONLY = {"PySide6", "shiboken6", "pyqtgraph"}


def imported_modules(source: str, package: str) -> set[str]:
    """列出原始碼 import 的完整模組名稱；相對 import 以 package 還原。"""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                parent = ".".join(parts[: len(parts) - node.level + 1])
                base = f"{parent}.{base}" if base else parent
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return found


def violations(source: str, package: str) -> list[str]:
    layer = package.split(".")[1]
    allowed = LAYERS[: LAYERS.index(layer) + 1]
    bad = []
    for name in sorted(imported_modules(source, package)):
        parts = name.split(".")
        if parts[0] in GUI_ONLY and layer != "gui":
            bad.append(name)
        elif parts[0] == "labcontrol" and len(parts) > 1:
            # 分層以外只允許套件本身的屬性，例如 __version__。
            if parts[1] not in allowed and parts[1] != "__version__":
                bad.append(name)
    return bad


def test_every_package_is_a_known_layer():
    packages = {p.parent.name for p in ROOT.glob("*/__init__.py")}
    assert packages == set(LAYERS)


@pytest.mark.parametrize("layer", LAYERS)
def test_layer_only_depends_downwards(layer):
    bad = {}
    for path in (ROOT / layer).rglob("*.py"):
        package = ".".join(("labcontrol", *path.parent.relative_to(ROOT).parts))
        found = violations(path.read_text(encoding="utf-8"), package)
        if found:
            bad[str(path.relative_to(ROOT))] = found
    assert not bad


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("import labcontrol.gui.app", "labcontrol.core"),
        ("from labcontrol import gui", "labcontrol.engine"),
        ("from ..gui import app", "labcontrol.blocks"),
        ("from ... import engine", "labcontrol.blocks.sources"),
        ("def f():\n    import PySide6.QtCore", "labcontrol.io"),
        ("import labcontrol.cli", "labcontrol.apps"),
    ],
)
def test_checker_detects_violations(source, package):
    assert violations(source, package)


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("from labcontrol.core import errors", "labcontrol.blocks"),
        ("from ..core import errors", "labcontrol.io"),
        ("from labcontrol import __version__", "labcontrol.core"),
        ("import PySide6", "labcontrol.gui"),
    ],
)
def test_checker_accepts_valid_imports(source, package):
    assert not violations(source, package)


def test_non_gui_layers_do_not_load_qt_at_runtime():
    # 逐一列出檔案，不用 pkgutil.walk_packages：它會自行載入 gui 套件。
    modules = ["labcontrol.cli"]
    for layer in LAYERS:
        if layer != "gui":
            for path in (ROOT / layer).rglob("*.py"):
                parts = path.relative_to(ROOT).with_suffix("").parts
                modules.append(".".join(("labcontrol", *parts)).removesuffix(".__init__"))
    code = (
        "import importlib, sys\n"
        "from labcontrol.core.errors import MissingDependencyError\n"
        f"for name in {modules!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except MissingDependencyError:\n"
        "        assert name in ('labcontrol.io.serial_port', 'labcontrol.io.mqtt'), name\n"
        "loaded = {'PySide6', 'pyqtgraph', 'labcontrol.gui'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_creating_blocks_does_not_load_pint():
    # 單位換算只在編輯與檢查時需要；引擎載入模組規格時不應付出載入 pint 的時間。
    code = (
        "import sys\n"
        "from labcontrol.core.block import Block\n"
        "from labcontrol.core.spec import BlockSpec, ParamSpec\n"
        "p = ParamSpec('t', '時間', 1.0, unit='s')\n"
        "spec = BlockSpec('a.b', '甲', '測試', '說明', params=(p,))\n"
        "type('A', (Block,), {'spec': spec})('甲', {'t': 2})\n"
        "assert 'pint' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def direct_writes(source: str, package: str) -> list[int]:
    """使用 ``io`` 的程式中，呼叫 ``write`` 的行號。"""
    if not any(n.startswith("labcontrol.io") for n in imported_modules(source, package)):
        return []
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write"
    ]


def test_only_the_safety_layer_writes_to_devices():
    # 其他檔案改為呼叫 SafeOutputs.write 時，逐一確認對象後列在這裡。
    # board.py 是控制板的驅動，由 Device.write 呼叫；serial_port.py 寫入的是傳輸層。
    # node.py 呼叫的是 SafeOutputs.write。
    # calibration.py 也是裝置，同樣由 Device.write 呼叫，換算後交給原本的裝置。
    # deviceconfig.py 寫入的是設定檔，不是裝置。
    reviewed = {
        Path("io/deviceconfig.py"),
        Path("io/safety.py"),
        Path("io/safetygroup.py"),
        Path("io/board.py"),
        Path("io/node.py"),
        Path("io/serial_port.py"),
        Path("io/calibration.py"),
        Path("engine/realtime.py"),
    }
    found = {}
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        package = ".".join(("labcontrol", *relative.parent.parts))
        lines = direct_writes(path.read_text(encoding="utf-8"), package)
        if lines:
            found[relative] = lines
    assert found.keys() == reviewed


def test_direct_writes_are_detected():
    source = "from labcontrol.io.simulated import SimulatedDevice\nSimulatedDevice().write({})\n"
    assert direct_writes(source, "labcontrol.engine") == [2]
    assert direct_writes("open('a', 'w').write('b')", "labcontrol.apps") == []
