"""命令列入口。圖形介面採延後載入，沒有安裝 PySide6 時其他指令仍可使用。"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import getpass
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import signal
import sys
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from labcontrol import __version__
from labcontrol.core.errors import LabControlError, MissingDependencyError, visible

if TYPE_CHECKING:
    from labcontrol.apps.lockstep import Lockstep
    from labcontrol.core.model import Model
    from labcontrol.core.modelfile import ModelFile
    from labcontrol.engine.execution import Execution
    from labcontrol.io.device import Device

REQUIRED_PACKAGES = ("numpy", "scipy", "pint")
GUI_PACKAGES = ("PySide6", "pyqtgraph")
VIDEO_PACKAGES = ("av",)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _show_info() -> int:
    print(f"LabControl {__version__}")
    print(f"Python {platform.python_version()}（{platform.system()}）")
    missing = False
    groups = (("必要", REQUIRED_PACKAGES), ("圖形介面", GUI_PACKAGES), ("影片", VIDEO_PACKAGES))
    for kind, names in groups:
        for name in names:
            version = _package_version(name)
            print(f"[{kind}] {name}: {version or '未安裝'}")
            missing |= version is None and kind == "必要"
    if missing:
        return 1  # 載入模組庫需要全部的必要套件
    _show_library()
    _show_drivers()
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


def _show_drivers() -> None:
    from labcontrol.io.drivers import load_drivers

    registry = load_drivers()
    for driver in registry:
        print(visible(f"[驅動] {driver.name}：{driver.device.verification_label()}"))
    for problem in registry.problems:
        print(visible(f"[停用] {problem}"))


def _check_device(path: str) -> int:
    """檢查裝置設定檔，不連線。"""
    from labcontrol.io.deviceconfig import find_problems, load_config
    from labcontrol.io.drivers import load_drivers

    config = load_config(path)
    driver = load_drivers(simulated=True).get(config.driver)
    print(visible(f"{config.name}：{driver.name}（{driver.device.verification_label()}）"))
    print(visible(f"位址：{config.address}"))
    for channel in config.channels:
        print(visible(f"通道 {channel.spec.name}：{channel.spec.label}"))
    for name, calibration in config.calibrations.items():
        print(visible(f"校正 {name}：{calibration.method.label}，{calibration.day.isoformat()}"))
    issues = find_problems(config, driver)
    for issue in issues:
        print(visible(f"[錯誤] {issue}"))
    if not issues:
        print("設定沒有問題（沒有連線，不代表裝置可以使用）")
    return 1 if issues else 0


def _show_devices() -> int:
    from labcontrol.io.drivers import load_drivers

    registry = load_drivers()
    failed = False
    for driver in registry:
        try:
            targets = driver.targets() if driver.searchable else ()
        except LabControlError as error:  # 一個驅動有問題時，其他驅動仍然要列出
            print(visible(f"[錯誤] {driver.name}：{error}"))
            failed = True
            continue
        found = f"{len(targets)} 個" if driver.searchable else f"無法列出，須自行輸入{driver.place}"
        print(visible(f"{driver.name}（{driver.device.verification_label()}）：{found}"))
        for target in targets:
            detail = f"：{target.description}" if target.description else ""
            print(visible(f"  {target.address}{detail}"))
    for problem in registry.problems:
        print(visible(f"[停用] {problem}"))
    return 1 if registry.problems or failed else 0


def _run_gui(model: str | None) -> int:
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

    return run(model)


# --- 檢查與執行模型 ---


def _fingerprint(model: Model) -> str:
    """尚未同意的自訂程式碼的指紋。內容改變時指紋也改變，因此只會同意看過的內容。"""
    codes = {(model.find(key).type_id, code) for key, code in model.pending_code.items()}
    return hashlib.sha256(json.dumps(sorted(codes)).encode("ascii")).hexdigest()[:32]


def _names(model: Model, paths: Iterable[str]) -> str:
    names = {path: name for path, name, _ in model.walk()}
    return "、".join(f"「{names[path]}」" for path in paths)


def _open(path: str) -> ModelFile:
    from labcontrol.blocks.library import load_library
    from labcontrol.core.modelfile import load_model

    return load_model(path, load_library())


def _show_user_library(folder: str | None) -> int:
    from labcontrol.apps.userlibrary import UserLibrary, default_folder
    from labcontrol.blocks.library import load_library

    library = UserLibrary(folder or default_folder(), load_library())
    print(visible(f"模組庫：{library.folder}"))
    for module in library.modules:
        text = f"{module.name}（第 {module.revision} 版，{module.path.name}）"
        # 說明可能有好幾行，或來自別人的檔案，因此只顯示第一行。
        summary = next(iter(module.description.strip().splitlines()), "")
        print(visible(f"  {text}{f'：{summary}' if summary else ''}"))
    print(f"共 {len(library.modules)} 個模組")
    for problem in library.problems:
        print(visible(f"[無法使用] {problem}"))
    return 1 if library.problems else 0


def _show_parts(text: str, folder: str | None, detail: bool) -> int:
    from labcontrol.apps.partlibrary import PartLibrary, default_folder, describe
    from labcontrol.blocks.library import load_library

    registry = load_library()
    library = PartLibrary(folder or default_folder(), registry)
    print(visible(f"使用者的元件：{library.folder}"))
    parts = library.search(text)
    for part in parts:
        if detail:
            print(visible(f"\n{describe(part, registry)}"))
        else:
            label = registry.get(part.type_id).spec.label
            origin = "內建" if part.builtin else "使用者加入"
            print(visible(f"  {part.name}（{part.id}，{label}，{origin}）"))
    print(f"共 {len(parts)} 個元件")
    for problem in library.problems:
        print(visible(f"[無法使用] {problem}"))
    return 1 if library.problems else 0


def _check(args: argparse.Namespace) -> int:
    from labcontrol.apps import userlibrary
    from labcontrol.apps.checking import code_listing, count_text, examine
    from labcontrol.core.model import Severity

    opened = _open(args.model)
    model, settings = opened.model, opened.settings
    print(count_text(model))
    print(visible(f"求解器 {settings.solver}，步長 {settings.step} 秒，到 {settings.stop_time} 秒"))
    if args.show_code:
        print(f"\n{listing}\n" if (listing := code_listing(model)) else "")

    pending = model.pending_code
    notices = examine(model, settings)
    if any(node.library is not None for _, _, node in model.walk()):
        folder = args.library or userlibrary.default_folder()
        notices += userlibrary.notices(model, userlibrary.UserLibrary(folder, model.registry))
    errors = sum(notice.severity is Severity.ERROR for notice in notices)
    for notice in notices:
        print(notice)
    if pending:
        names = _names(model, pending)
        print(
            visible(f"[注意] 模組{names}含有自訂程式碼，沒有隔離保護，擁有與 LabControl 相同的權限")
        )
        if args.show_code:
            print(f"看過全文並確認可信後，執行時加上：--approve-code {_fingerprint(model)}")
        else:
            print("執行前先以 --show-code 檢視全文")
    print(f"檢查結果：{f'{errors} 個錯誤，不能模擬' if errors else '可以模擬'}")
    return 1 if errors else 0


def _approve(model: Model, fingerprint: str | None) -> None:
    pending = model.pending_code
    if not pending:
        return
    if fingerprint is None or fingerprint.lower() != _fingerprint(model):
        names = _names(model, pending)
        reason = "尚未同意執行" if fingerprint is None else "與同意的內容不同"
        raise LabControlError(
            f"模組{names}含有自訂程式碼，{reason}",
            fix="執行 labcontrol check 模型檔 --show-code 檢視全文，確認可信後依說明加上 --approve-code",
        )
    model.approve_code(pending)


def _run(args: argparse.Namespace) -> int:
    from labcontrol.apps.checking import prepare
    from labcontrol.apps.export import write_csv
    from labcontrol.engine.recording import RecordingLimitWarning

    opened = _open(args.model)
    changes = {"solver": args.solver, "step": args.step, "stop_time": args.stop_time}
    settings = dataclasses.replace(
        opened.settings, **{key: value for key, value in changes.items() if value is not None}
    )
    if (args.controller is None) != (args.board is None):
        raise LabControlError(
            "--controller 與 --board 必須一起使用",
            fix="以 --controller 指定子系統，以 --board 指定控制板的位置，"
            "位置可以用 labcontrol devices 列出",
        )
    if args.realtime and args.controller is None:
        raise LabControlError(
            "--realtime 只能和 --controller 一起使用",
            fix="以 --controller 與 --board 指定由控制板計算的子系統，或移除 --realtime",
        )
    _approve(opened.model, args.approve_code)
    lockstep = execution = None
    if args.controller is not None:
        from labcontrol.apps.lockstep import Lockstep

        lockstep = Lockstep(opened.model, _subsystem(opened.model, args.controller))
    simulation = prepare(opened.model, settings, None if lockstep is None else lockstep.plan)
    if args.realtime:
        from labcontrol.engine.execution import Execution

        execution = Execution(simulation, settings.stop_time, realtime=lockstep.realtime())
    names = [record.name for record in simulation.result.records]
    paths = _output_paths(args, names)
    board = contextlib.nullcontext() if lockstep is None else _connect_board(args, lockstep)

    failure = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RecordingLimitWarning)  # 結束後由 problems 說明
        try:
            with board, simulation:
                if execution is None:
                    simulation.run(settings.stop_time)
                else:
                    _run_realtime(execution)
        except LabControlError as error:
            failure = error
    result = simulation.result
    for path, record in zip(paths, result.records, strict=True):
        if failure is None or len(record.time):
            write_csv(path, record)
            print(visible(f"已輸出 {path}（{len(record.time)} 筆）"))
    for problem in result.problems:
        print(visible(str(problem)), file=sys.stderr)
    if failure is not None:
        print(f"模擬在 {simulation.time:g} 秒停止，沒有執行到結束時間", file=sys.stderr)
        if execution is not None:
            _show_timing(execution, lockstep)
        raise failure
    print(f"模擬完成：{settings.solver}，步長 {settings.step} 秒，到 {settings.stop_time} 秒")
    if lockstep is not None:
        print(f"控制板計算了 {lockstep.steps} 步，逾時後重送 {lockstep.retries} 次")
    if execution is not None:
        _show_timing(execution, lockstep)
    return 0


def _run_realtime(execution: Execution) -> None:
    """執行到結束；發生的錯誤在這裡丟出，按 Ctrl+C 時先停止再離開。"""
    with execution:
        execution.start()
        while not execution.wait(0.2):  # Windows 上不限時的等待不能以 Ctrl+C 中斷
            pass
    if execution.status.error is not None:
        raise execution.status.error


def _show_timing(execution: Execution, lockstep: Lockstep) -> None:
    timing, response = execution.status.timing, lockstep.response

    def ms(seconds: float | None) -> str:
        return "—" if seconds is None else f"{1000 * seconds:.2f}"

    print(
        f"即時執行（毫秒）：週期設定 {ms(timing.period)}，平均 {ms(timing.mean_period)}，"
        f"最短 {ms(timing.min_period)}，最長 {ms(timing.max_period)}，抖動 {ms(timing.jitter)}"
    )
    if response is not None:
        print(f"控制板的回應（毫秒）：平均 {ms(response[0])}，最長 {ms(response[1])}")
    print(f"逾時 {timing.overruns} 次，略過 {timing.skipped} 個週期")
    if timing.overruns or timing.skipped:
        print(
            f"[注意] 有的週期來不及算完，模擬比實際時間慢 {timing.lag:g} 秒；計算結果不受影響，"
            "但這個取樣週期對這台電腦與控制板太短"
        )


def _subsystem(model: Model, name: str) -> str:
    """名稱對應的子系統路徑。"""
    from labcontrol.core.hierarchy import Subsystem

    systems = {n: path for path, n, node in model.walk() if isinstance(node.block, Subsystem)}
    if name not in systems:
        known = "、".join(f"「{n}」" for n in systems) or "（沒有子系統）"
        raise LabControlError(f"模型中沒有子系統「{name}」", fix=f"可用的名稱：{known}")
    return systems[name]


def _connect_board(args: argparse.Namespace, lockstep: Lockstep) -> Device:
    """連接執行控制器的控制板；不選用任何通道，因此不會驅動腳位。"""
    from labcontrol.io.drivers import load_drivers

    device = load_drivers().get("labcontrol.serial").identify(args.board)
    label = device.verification_label()
    print(visible(f"控制器「{lockstep.code.name}」由 {device.name} 計算（{label}）"))
    if args.realtime:
        print("[注意] 即時模式：時間由作業系統安排，不保證每次都準時；模擬中沒有加入通訊的延遲")
    else:
        print("[注意] 鎖步執行：電腦等控制板算完才前進，結果不代表即時效能")
    if lockstep.code.skipped:
        names = "、".join(lockstep.code.skipped)
        print(visible(f"[注意] 控制板不執行只記錄訊號的模組：{names}，因此沒有它們的資料"))
    lockstep.controller.device = device
    return device.connect()


# --- 遠端節點 ---

NODE_KEY = "LABCONTROL_NODE_KEY"


def _node_key() -> str:
    """節點的金鑰；不可由參數提供，因為同一台電腦的其他使用者看得到執行中的命令。"""
    key = os.environ.get(NODE_KEY, "")
    if not key and sys.stdin is not None and sys.stdin.isatty():
        key = getpass.getpass("節點的金鑰（不顯示）：")
    if not key:
        raise LabControlError(
            "節點需要金鑰",
            fix=f"設定環境變數 {NODE_KEY}，或在終端機執行後輸入；產生的方法見使用說明的「遠端節點」",
        )
    return key


def _node(args: argparse.Namespace) -> int:
    from labcontrol.io.authentication import Key
    from labcontrol.io.deviceconfig import SUFFIX, create_device, load_config
    from labcontrol.io.drivers import load_drivers
    from labcontrol.io.node import Node, NodeServer

    def show(text: str) -> None:
        # 終端機可能已經關閉；顯示失敗不可妨礙送出安全值。
        with contextlib.suppress(OSError, ValueError):
            print(visible(text), flush=True)

    key = Key(_node_key())
    drivers = load_drivers(simulated=True)
    if args.device.lower().endswith(SUFFIX):
        config = load_config(args.device)
        device = create_device(config, drivers.get(config.driver))
    else:
        device = drivers.get("labcontrol.serial").identify(args.device)

    stopping = []

    def stop(*_: object) -> None:
        stopping.append(True)

    # 關閉終端機或 SSH 中斷時（SIGHUP）也要先送出安全值。
    names = ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK")
    signals = [getattr(signal, name) for name in names if hasattr(signal, name)]
    node = Node(device, key, outputs=args.output, log=show)
    with NodeServer(node, host=args.listen, port=args.port, udp=args.udp) as server:
        before = {number: signal.signal(number, stop) for number in signals}
        try:
            show(f"提供 {device.name}（{device.verification_label()}）")
            for channel in node.channels:
                show(f"  {channel.name}：{channel.label}")
            if not args.output:
                show("只能讀取；要提供輸出時，以 --output 逐一指定通道")
            else:
                show(f"看門狗：{device.describe_watchdog()}")
                show("[注意] 這個程式不能取代實體急停；會動作的設備須另有可直接切斷動力的開關")
            if server.local_only:
                show("只接受這台電腦的連線；要讓其他電腦連接，以 --listen 指定這台電腦的 IP 位址")
            else:
                show("[注意] 內容沒有加密，只能用於受信任的網路")
            show(f"等待連線：{server.address}（{'UDP' if args.udp else 'TCP'}），按 Ctrl+C 結束")
            server.serve(lambda: bool(stopping))
            show("正在結束…")
            server.close()
        finally:
            for number, handler in before.items():
                signal.signal(number, handler)
    show("已結束，裝置已關閉")
    return 0


def _controller(args: argparse.Namespace) -> int:
    from labcontrol.apps.controller_code import (
        UNO_MEMORY,
        generate_controller,
        save_controller,
    )

    model = _open(args.model).model
    code = generate_controller(model, _subsystem(model, args.subsystem))
    path = Path(args.output)
    if path.exists() and not args.overwrite:
        raise LabControlError(
            f"檔案已經存在：{path}", fix="加上 --overwrite 覆寫，或以 -o 指定其他檔案"
        )
    save_controller(path, code)
    print(visible(f"已輸出 {path}（識別碼 {code.id:08x}，取樣週期 {code.period} 秒）"))
    for what, symbol, ports in (("輸入", "u", code.inputs), ("輸出", "y", code.outputs)):
        for port in ports:
            count = f"，{port.size} 個數值" if port.size > 1 else ""
            print(visible(f"  {what} {symbol}[{port.offset}]：{port.label}{count}"))
    if code.skipped:
        print(visible(f"[注意] 控制板不執行只記錄訊號的模組：{'、'.join(code.skipped)}"))
    print(f"  記憶體：最多 {code.memory} 個位元組，不含韌體")
    if code.memory > UNO_MEMORY:
        print(
            f"[注意] 超過 Uno 與 Nano 能留給控制器的 {UNO_MEMORY} 個位元組，執行時可能當掉；"
            "改用 ESP32，或減少訊號的長度與模組"
        )
    print("[注意] 尚未實機驗證；把檔案放進 firmware/labcontrol/ 後，和韌體一起燒錄")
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
    gui = commands.add_parser("gui", help="開啟圖形介面（未指定指令時的預設動作）")
    gui.add_argument("model", metavar="模型檔", nargs="?", help="開啟後直接載入")
    commands.add_parser("info", help="顯示版本、套件安裝情形與外掛狀態")

    devices = commands.add_parser("devices", help="列出可以嘗試連線的位置，例如序列埠；不會連線")
    devices.add_argument("config", metavar="設定檔", nargs="?", help="改為檢查裝置設定檔，不會連線")

    check = commands.add_parser("check", help="檢查模型檔，不執行模擬")
    check.add_argument("model", metavar="模型檔")
    check.add_argument("--show-code", action="store_true", help="顯示自訂程式碼的全文")

    check.add_argument("--library", metavar="資料夾", help="比對的使用者模組庫，省略時使用預設的")

    library = commands.add_parser("library", help="列出使用者模組庫的模組")
    library.add_argument("folder", metavar="資料夾", nargs="?", help="省略時使用預設的模組庫")

    parts = commands.add_parser("parts", help="搜尋元件規格庫，並查看數值的來源")
    parts.add_argument("text", metavar="文字", nargs="?", default="", help="省略時列出全部的元件")
    parts.add_argument("--detail", action="store_true", help="列出參數、公差與來源")
    parts.add_argument("--folder", metavar="資料夾", help="使用者的元件，省略時使用預設的")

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
    run.add_argument(
        "--controller", metavar="子系統", help="由控制板計算這個子系統（鎖步執行），須加上 --board"
    )
    run.add_argument("--board", metavar="位置", help="控制板的位置，例如 COM3；見 devices")
    run.add_argument(
        "--realtime",
        action="store_true",
        help="配合實際時間執行，並顯示週期、抖動與逾時；須加上 --controller",
    )

    node = commands.add_parser("node", help="遠端節點：把這台電腦的裝置經由網路提供給另一台電腦")
    node.add_argument(
        "device", metavar="裝置", help="裝置設定檔（.lcdevice），或序列埠控制板的位置，例如 COM3"
    )
    node.add_argument(
        "--output",
        metavar="通道",
        action="append",
        default=[],
        help="允許另一台電腦使用的輸出，可以重複；省略時只能讀取",
    )
    node.add_argument(
        "--listen",
        metavar="IP",
        default="127.0.0.1",
        help="接受連線的位址，預設只接受這台電腦；0.0.0.0 代表全部的網路介面",
    )
    node.add_argument("--port", metavar="號碼", type=int, default=28500, help="預設為 28500")
    node.add_argument("--udp", action="store_true", help="使用 UDP，預設是 TCP")

    controller = commands.add_parser("controller", help="把模型中的子系統轉成控制板的 C++ 程式")
    controller.add_argument("model", metavar="模型檔")
    controller.add_argument("subsystem", metavar="子系統", help="名稱；在內層時寫成「外層 › 內層」")
    controller.add_argument(
        "-o", "--output", metavar="檔案", default="controller.cpp", help="預設為 controller.cpp"
    )
    controller.add_argument("--overwrite", action="store_true", help="覆寫已經存在的檔案")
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
            case "devices":
                return _check_device(args.config) if args.config else _show_devices()
            case "library":
                return _show_user_library(args.folder)
            case "parts":
                return _show_parts(args.text, args.folder, args.detail)
            case "check":
                return _check(args)
            case "node":
                return _node(args)
            case "controller":
                return _controller(args)
            case "run":
                return _run(args)
            case _:
                return _run_gui(getattr(args, "model", None))
    except LabControlError as error:
        print(f"錯誤：{visible(str(error))}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已中斷", file=sys.stderr)
        return 130
