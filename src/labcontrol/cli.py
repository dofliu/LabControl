"""命令列入口。圖形介面採延後載入，沒有安裝 PySide6 時其他指令仍可使用。"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import io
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
    if missing:
        return 1  # 載入模組庫需要全部的必要套件
    _show_library()
    return 0


def _show_library() -> None:
    from labcontrol.blocks.library import load_library
    from labcontrol.core.registry import BUILTIN

    registry = load_library()
    sources = [registry.source(cls.spec.type_id) for cls in registry]
    print(f"[模組] 內建：{sources.count(BUILTIN)} 個")
    for source in dict.fromkeys(sources):
        if source != BUILTIN:
            print(f"[模組] 外掛「{source}」：{sources.count(source)} 個")
    for problem in registry.problems:
        print(f"[停用] {problem}")


def _run_gui() -> int:
    absent = [name for name in GUI_PACKAGES if _package_version(name) is None]
    if absent:
        raise MissingDependencyError(
            f"沒有安裝圖形介面套件：{'、'.join(absent)}",
            fix="在專案目錄執行 pip install -e .[gui]",
        )
    try:
        importlib.import_module("PySide6.QtWidgets")
        importlib.import_module("pyqtgraph")
    except ImportError as error:  # 套件已安裝，但缺少系統程式庫或檔案損壞
        raise MissingDependencyError(
            f"圖形介面套件無法載入：{error}",
            fix="Linux 依 docs/USER_GUIDE.md 的「常見問題」安裝系統程式庫；其他情形重新安裝 PySide6 與 pyqtgraph",
        ) from error
    from labcontrol.gui.app import run

    return run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labcontrol", description="LabControl 命令列")
    parser.add_argument("--version", action="version", version=f"LabControl {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("gui", help="開啟圖形介面（未指定指令時的預設動作）")
    commands.add_parser("info", help="顯示版本、套件安裝情形與外掛狀態")
    return parser


def _tolerate_encoding() -> None:
    """輸出導向檔案時，Windows 可能使用不支援中文的編碼；改以跳脫字元輸出，不讓程式中斷。"""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    _tolerate_encoding()
    args = build_parser().parse_args(argv)
    try:
        return _show_info() if args.command == "info" else _run_gui()
    except LabControlError as error:
        print(f"錯誤：{error}", file=sys.stderr)
        return 2
