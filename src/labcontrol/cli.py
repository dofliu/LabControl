"""命令列入口。圖形介面採延後載入，沒有安裝 PySide6 時其他指令仍可使用。"""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys
from collections.abc import Sequence

from labcontrol import __version__
from labcontrol.core.errors import LabControlError, MissingDependencyError

REQUIRED_PACKAGES = ("numpy", "scipy", "pint")
GUI_PACKAGES = ("PySide6", "pyqtgraph")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _show_info() -> int:
    print(f"LabControl {__version__}")
    print(f"Python {platform.python_version()}（{platform.system()}）")
    missing = False
    for kind, names in (("必要", REQUIRED_PACKAGES), ("圖形介面", GUI_PACKAGES)):
        for name in names:
            version = _package_version(name)
            print(f"[{kind}] {name}: {version or '未安裝'}")
            missing |= version is None and kind == "必要"
    return 1 if missing else 0


def _run_gui() -> int:
    absent = [name for name in GUI_PACKAGES if _package_version(name) is None]
    if absent:
        raise MissingDependencyError(
            f"沒有安裝圖形介面套件：{'、'.join(absent)}",
            fix="在專案目錄執行 pip install -e .[gui]",
        )
    from labcontrol.gui.app import run

    return run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labcontrol", description="LabControl 命令列")
    parser.add_argument("--version", action="version", version=f"LabControl {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("gui", help="開啟圖形介面（未指定指令時的預設動作）")
    commands.add_parser("info", help="顯示版本與套件安裝情形")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _show_info() if args.command == "info" else _run_gui()
    except LabControlError as error:
        print(f"錯誤：{error}", file=sys.stderr)
        return 2
