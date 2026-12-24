"""命令列入口。圖形介面採延後載入，沒有安裝 PySide6 時其他指令仍可使用。"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import io
import json
import platform
import re
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from labcontrol import __version__
from labcontrol.core.errors import LabControlError, MissingDependencyError

if TYPE_CHECKING:
    from labcontrol.core.model import Model
    from labcontrol.core.modelfile import ModelFile, SimulationSettings
    from labcontrol.engine.simulation import Simulation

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


# --- 檢查與執行模型 ---


def _visible(text: str) -> str:
    """把控制字元與改變文字方向的字元換成跳脫寫法。

    模型檔可能來自別人；原樣輸出時，這些字元可以隱藏或改寫終端機上的內容。
    """
    return "".join(
        c if c.isprintable() or c in "\n\t" else c.encode("unicode_escape").decode("ascii")
        for c in text
    )


def _fingerprint(model: Model) -> str:
    """尚未同意的自訂程式碼的指紋。內容改變時指紋也改變，因此只會同意看過的內容。"""
    codes = {(model.node(key).type_id, code) for key, code in model.pending_code.items()}
    return hashlib.sha256(json.dumps(sorted(codes)).encode("ascii")).hexdigest()[:32]


def _show_code(model: Model) -> None:
    for block_id, code in model.pending_code.items():
        node = model.node(block_id)
        print(_visible(f"\n模組「{node.name}」（{node.type_id}）的程式碼："))
        # 換行的規則與 Python 相同。每行都有行號，程式碼無法假冒成其他輸出。
        for number, line in enumerate(re.split(r"\r\n|\r|\n", code), 1):
            print(f"{number:5} | {_visible(line)}")


def _open(path: str) -> ModelFile:
    from labcontrol.blocks.library import load_library
    from labcontrol.core.modelfile import load_model

    return load_model(path, load_library())


def _prepare(model: Model, settings: SimulationSettings) -> Simulation:
    """編譯並檢查模擬設定；不執行模型中的自訂程式碼。"""
    from labcontrol.engine.compiler import compile_model
    from labcontrol.engine.simulation import Simulation

    simulation = Simulation(
        compile_model(model),
        settings.step,
        settings.solver,
        rtol=settings.rtol,
        atol=settings.atol,
    )
    simulation.steps_until(settings.stop_time)
    return simulation


def _check(args: argparse.Namespace) -> int:
    from labcontrol.engine.compiler import CompileError

    opened = _open(args.model)
    model, settings = opened.model, opened.settings
    print(f"{len(model.nodes)} 個模組、{len(model.connections)} 條連線")
    print(
        _visible(f"求解器 {settings.solver}，步長 {settings.step} 秒，到 {settings.stop_time} 秒")
    )
    if args.show_code:
        _show_code(model)
        print()

    # 只在這次檢查中視為同意，才能繼續檢查其他問題；檢查與編譯都不會執行程式碼。
    pending, fingerprint = dict(model.pending_code), _fingerprint(model)
    model.approve_code(pending)
    result = model.check()
    problems = [str(p) for p in result.problems]
    errors = len(result.errors)
    if result.ok:
        try:
            if not _prepare(model, settings).result.records:
                problems.append("[警告] 沒有記錄模組，執行後不會有資料；先加入示波器資料")
        except CompileError as error:
            problems += [str(p) for p in error.problems]
            errors = len(error.problems)
        except LabControlError as error:
            problems.append(f"[錯誤] {error}")
            errors = 1
    for problem in problems:
        print(_visible(problem))
    if pending:
        names = "、".join(f"「{model.node(key).name}」" for key in pending)
        print(
            _visible(
                f"[注意] 模組{names}含有自訂程式碼，沒有隔離保護，擁有與 LabControl 相同的權限"
            )
        )
        if args.show_code:
            print(f"看過全文並確認可信後，執行時加上：--approve-code {fingerprint}")
        else:
            print("執行前先以 --show-code 檢視全文")
    print(f"檢查結果：{f'{errors} 個錯誤，不能模擬' if errors else '可以模擬'}")
    return 1 if errors else 0


def _approve(model: Model, fingerprint: str | None) -> None:
    pending = model.pending_code
    if not pending:
        return
    if fingerprint is None or fingerprint.lower() != _fingerprint(model):
        names = "、".join(f"「{model.node(key).name}」" for key in pending)
        reason = "尚未同意執行" if fingerprint is None else "與同意的內容不同"
        raise LabControlError(
            f"模組{names}含有自訂程式碼，{reason}",
            fix="執行 labcontrol check 模型檔 --show-code 檢視全文，確認可信後依說明加上 --approve-code",
        )
    model.approve_code(pending)


def _run(args: argparse.Namespace) -> int:
    from labcontrol.apps.export import write_csv
    from labcontrol.engine.recording import RecordingLimitWarning

    opened = _open(args.model)
    changes = {"solver": args.solver, "step": args.step, "stop_time": args.stop_time}
    settings = dataclasses.replace(
        opened.settings, **{key: value for key, value in changes.items() if value is not None}
    )
    _approve(opened.model, args.approve_code)
    simulation = _prepare(opened.model, settings)
    names = [record.name for record in simulation.result.records]
    paths = _output_paths(args, names)

    failure = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RecordingLimitWarning)  # 結束後由 problems 說明
        try:
            with simulation:
                simulation.run(settings.stop_time)
        except LabControlError as error:
            failure = error
    result = simulation.result
    for path, record in zip(paths, result.records, strict=True):
        if failure is None or len(record.time):
            write_csv(path, record)
            print(_visible(f"已輸出 {path}（{len(record.time)} 筆）"))
    for problem in result.problems:
        print(_visible(str(problem)), file=sys.stderr)
    if failure is not None:
        print(f"模擬在 {simulation.time:g} 秒停止，沒有執行到結束時間", file=sys.stderr)
        raise failure
    print(f"模擬完成：{settings.solver}，步長 {settings.step} 秒，到 {settings.stop_time} 秒")
    return 0


def _output_paths(args: argparse.Namespace, names: Sequence[str]) -> list[Path]:
    """決定並檢查輸出位置。在模擬之前完成，才不會算完才發現不能存檔。"""
    from labcontrol.apps.export import ExportError, csv_names

    if not names:
        raise ExportError(
            "模型沒有記錄模組，執行後不會有資料", fix="先加入示波器資料或記錄到工作區"
        )
    folder = Path(args.output)
    paths = [folder / name for name in csv_names(Path(args.model).stem, names)]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        existing = [path for path in paths if path.exists()]
    except OSError as error:
        raise ExportError(
            f"無法使用輸出資料夾「{folder}」：{error.strerror or error}",
            fix="以 -o 指定可以寫入的資料夾",
        ) from error
    if existing and not args.overwrite:
        raise ExportError(
            f"檔案已經存在：{'、'.join(map(str, existing))}",
            fix="加上 --overwrite 覆寫，或以 -o 指定其他資料夾",
        )
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labcontrol", description="LabControl 命令列")
    parser.add_argument("--version", action="version", version=f"LabControl {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("gui", help="開啟圖形介面（未指定指令時的預設動作）")
    commands.add_parser("info", help="顯示版本、套件安裝情形與外掛狀態")

    check = commands.add_parser("check", help="檢查模型檔，不執行模擬")
    check.add_argument("model", metavar="模型檔")
    check.add_argument("--show-code", action="store_true", help="顯示自訂程式碼的全文")

    run = commands.add_parser("run", help="執行模型檔，每個記錄模組輸出一個 CSV")
    run.add_argument("model", metavar="模型檔")
    run.add_argument("-o", "--output", metavar="資料夾", default=".", help="預設為目前的資料夾")
    run.add_argument("--overwrite", action="store_true", help="覆寫已經存在的 CSV")
    run.add_argument("--stop-time", metavar="秒", help="改用其他結束時間，不修改模型檔")
    run.add_argument("--step", metavar="秒", help="改用其他步長，不修改模型檔")
    run.add_argument("--solver", metavar="名稱", help="改用其他求解器，不修改模型檔")
    run.add_argument(
        "--approve-code", metavar="指紋", help="同意執行自訂程式碼；指紋由 check --show-code 取得"
    )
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
        match args.command:
            case "info":
                return _show_info()
            case "check":
                return _check(args)
            case "run":
                return _run(args)
            case _:
                return _run_gui()
    except LabControlError as error:
        print(f"錯誤：{_visible(str(error))}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已中斷", file=sys.stderr)
        return 130
