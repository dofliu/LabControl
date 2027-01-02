"""實機測試程式共用的部分：提問的中止、檢查結果、連接控制板與結果檔。"""

from __future__ import annotations

import argparse
import getpass
import io
import json
import os
import platform
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from labcontrol import __version__
from labcontrol.core.errors import LabControlError
from labcontrol.engine.execution import Execution, RunStatus
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction, Fallback, Reading
from labcontrol.io.drivers import load_drivers
from labcontrol.io.node import SIMULATED_LABEL
from labcontrol.io.protocol import NODE
from labcontrol.io.protocol import VERSION as PROTOCOL_VERSION

SERIAL, TCP, UDP = "labcontrol.serial", "labcontrol.tcp", "labcontrol.udp"
RESULTS = Path(__file__).resolve().parents[2] / "docs" / "hw_tests" / "results"
FORMAT_VERSION = 1

COMMAND_TIMEOUT = 0.5
WATCHDOG = 0.75
"""控制板或遠端節點的看門狗：驅動設為命令時限加 0.25 秒。"""

Ask = Callable[[str], str]


class Stopped(Exception):
    """使用者決定不繼續，或輸入的內容不能使用。"""


@dataclass
class Report:
    """每一項檢查的結果，完成一項就印出一項。"""

    checks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str, **data: Any) -> bool:
        self.checks.append({"name": name, "passed": passed, "detail": detail, "data": data})
        print(f"[{'通過' if passed else '不通過'}] {name}：{detail}", flush=True)
        return passed


class Gate(Device):
    """轉交給另一個裝置；``blocked`` 時不送出寫入，用來測試控制板自己的看門狗。

    只會少送命令，不會送出安全管理以外的內容。
    """

    def __init__(self, device: Device) -> None:
        super().__init__(device.name, device.channels, timeout=device.timeout)
        self._device = device
        self.simulated, self.watchdog = device.simulated, device.watchdog
        self.blocked = False

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        self._device.connect(*(c.name for c in channels), fallback=fallback)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        return self._device.read(*(c.name for c in channels))

    def _write(self, values: Mapping[str, float | bool]) -> None:
        if not self.blocked:
            self._device.write(values)

    def _close(self) -> None:
        with self._device:  # 沒有連線時不做任何事
            pass


def open_board(port: str | None) -> Device:
    """讀取控制板的通道，還沒有連線；沒有指定連接埠時列出目前的連接埠。"""
    drivers = load_drivers()
    for problem in drivers.problems:
        print(problem)
    driver = drivers.get(SERIAL)
    if port is None:
        targets = "".join(f"\n  {t.address}  {t.description}" for t in driver.targets())
        raise Stopped(
            f"以 --port 指定控制板的連接埠，或以 --simulate 練習。目前的連接埠：{targets or '沒有'}"
        )
    print(f"正在讀取「{port}」的通道…", flush=True)
    return driver.identify(port)


def open_network_board(address: str, *, udp: bool) -> Device:
    """經由網路讀取控制板的通道，還沒有連線。

    金鑰由環境變數取得，沒有時詢問並且不顯示；不提供引數，因為指令會留在紀錄中。
    """
    driver = load_drivers().get(UDP if udp else TCP)
    (secret,) = driver.secrets
    given = {}
    if not os.environ.get(secret.variable(driver.type_id)):
        given[secret.name] = getpass.getpass("控制板的金鑰（不顯示）：")
    print(f"正在讀取「{address}」的通道…", flush=True)
    device = driver.identify(address, secrets=given)
    if device.welcome.board.startswith(SIMULATED_LABEL):
        raise Stopped("節點使用的是模擬裝置，結果不能當成實機驗證；只要練習時改用 --simulate")
    return device


def is_node(device: Device) -> bool:
    """是否經由遠端節點；此時命令與看門狗先由節點處理，再由節點後方的裝置處理。"""
    welcome = getattr(device, "welcome", None)
    return welcome is not None and welcome.firmware.startswith(NODE)


def choose(ask: Ask, question: str, allowed: Sequence[str]) -> str:
    while (answer := ask(question).strip().lower()) not in allowed:
        print(f"請輸入 {'、'.join(allowed)} 其中一個")
    return answer


def ask_details(ask: Ask) -> tuple[str, str]:
    """控制板的型號與測試人員。"""
    model = ask("控制板的型號，例如 Arduino Uno R3 相容板：").strip()
    return model, ask("測試人員，會寫入結果檔；可以留白：").strip()


def ohms(text: str) -> float:
    """電阻值，例如 4700、4.7k。"""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kK]?)\s*", text)
    if match is None or float(match[1]) == 0:
        raise ValueError
    return float(match[1]) * (1000 if match[2] else 1)


def ask_resistors(
    given: Mapping[str, tuple[str, str | None]],
    problem: Callable[[float, float], str | None],
    ask: Ask,
) -> tuple[float, float]:
    """兩個電阻的值；``given`` 是名稱，以及對應的引數與它的內容，沒有內容時詢問。

    ``problem`` 傳回不能使用的原因。全部由引數指定時不再詢問，直接結束。
    """
    texts = [text for _, text in given.values()]
    fixed = None not in texts
    while True:
        values = []
        for name, text in zip(given, texts, strict=True):
            if text is None:
                text = ask(f"{name}的電阻值，例如 4700 或 4.7k：")
            try:
                values.append(ohms(text))
            except ValueError:
                print(f"「{text}」不是電阻值")
                break
        else:
            first, second = values
            reason = problem(first, second)
            if reason is None:
                return first, second
            print(reason)
        if fixed:
            options = " 與 ".join(option for option, _ in given.values())
            raise Stopped(f"改正 {options} 後重新執行")
        texts = [None, None]


def find_channel(device: Device, name: str, kind: ChannelKind, direction: Direction) -> ChannelSpec:
    """裝置的通道；沒有時列出同一種類可以使用的通道。"""
    for channel in device.channels:
        if channel.name == name and (channel.kind, channel.direction) == (kind, direction):
            return channel
    names = "、".join(c.name for c in device.channels if (c.kind, c.direction) == (kind, direction))
    hint = ""
    if is_node(device) and direction is Direction.OUTPUT:
        hint = f"。節點只提供以 --output 列出的輸出，結束節點後加上 --output {name} 再執行"
    raise Stopped(
        f"沒有{kind.label}{direction.label}「{name}」；可以使用：{names or '（沒有）'}{hint}"
    )


def run_to_end(execution: Execution) -> RunStatus:
    """執行到結束；執行中的錯誤在這裡丟出，按 Ctrl+C 時先停止再離開。"""
    with execution:
        execution.start()
        while not execution.wait(0.2):  # Windows 上不限時的等待不能以 Ctrl+C 中斷
            pass
        status = execution.status
    if status.error is not None:
        raise status.error
    return status


def milliseconds(value: float | None) -> str:
    return "—" if value is None else f"{value * 1000:.2f}"


def attempt(action: Callable[[], None]) -> str | None:
    """執行檢查；沒有完成時傳回原因，包含關閉時的錯誤，例如無法確認安全值。"""
    try:
        action()
    except (Stopped, LabControlError) as error:
        problem, text = error, str(error)
    except (KeyboardInterrupt, EOFError) as error:
        problem, text = error, "使用者中斷"
    else:
        return None
    text = "\n".join([text, *getattr(problem, "__notes__", ())])
    print(f"\n沒有完成：{text}")
    return text


def versions() -> dict[str, Any]:
    try:
        pyserial = version("pyserial")
    except PackageNotFoundError:
        pyserial = None
    return {
        "labcontrol": __version__,
        "protocol": PROTOCOL_VERSION,
        "python": platform.python_version(),
        "pyserial": pyserial,
        "system": f"{platform.system()} {platform.release()}",
    }


PORT = re.compile(r"/dev/[^\s「」（）]*|(?<![A-Za-z0-9])COM\d+")
"""節點後方的連接埠；Linux 依序號命名的連接埠含有控制板的序號。名稱太長時可能只剩前半。"""


def without_place(value: Any, device: Device) -> Any:
    """移除文字中的連接埠或網路位址；錯誤訊息的裝置名稱含有它，但結果檔會公開。"""
    if isinstance(value, Mapping):
        return {key: without_place(item, device) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_place(item, device) for item in value]
    if not isinstance(value, str):
        return value
    place = device.name.removeprefix(f"{device.welcome.board}（").removesuffix("）")
    # 找不到主機等錯誤只寫出主機，不含號碼。
    return PORT.sub("…", value.replace(place, "…").replace(place.rsplit(":", 1)[0], "…"))


def save(path: Path, result: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:  # 不覆寫先前的結果
        json.dump(result, file, ensure_ascii=False, indent=1, allow_nan=False)
        file.write("\n")


def beside(path: Path, name: str) -> Path:
    """和結果檔放在一起的表格，檔名以結果檔開頭。"""
    return path.with_name(f"{path.stem}-{name}.csv")


def finish(
    test: str,
    report: Report,
    *,
    expected: int,
    problem: str | None,
    device: Device,
    details: tuple[str, str],
    started: datetime,
    path: Path | None,
    folder: Path,
    tables: Mapping[str, str] | None = None,
    driver: str = SERIAL,
    **settings: Any,
) -> int:
    """存檔並印出結論；傳回程式的結束代碼。

    全部的 ``expected`` 項都做完才算完成。模擬裝置只有指定 ``path`` 時才存檔。``tables`` 是
    另外存成 CSV 的表格：名稱與內容。
    """
    simulated = device.simulated
    complete = problem is None and len(report.checks) == expected
    passed = complete and all(check["passed"] for check in report.checks)
    board = device.name
    if not simulated:
        welcome = device.welcome
        board = f"{welcome.board}，{'版本' if is_node(device) else '韌體'} {welcome.firmware}"
        if path is None:
            # 檔名同樣會公開，不可含有節點後方的連接埠。
            slug = re.sub(r"[^A-Za-z0-9]+", "-", PORT.sub("", welcome.board)).strip("-") or "board"
            if is_node(device):
                slug = f"node-{slug}"
            path = folder / f"{test}-{slug}-{started:%Y%m%d-%H%M%S}.json"
    if path is not None:
        result = {
            "format": "labcontrol.hw_test",
            "format_version": FORMAT_VERSION,
            "test": test,
            "simulated": simulated,
            "started": started.isoformat(timespec="seconds"),
            "passed": passed,
            "complete": complete,
            "problem": problem,
            "tester": details[1],
            "board_model": details[0],
            "board": board,
            "driver": None if simulated else driver,
            "versions": versions(),
            **settings,
            "checks": report.checks,
        }
        save(path, result if simulated else without_place(result, device))
        print(f"\n結果檔：{path}")
        for name, text in (tables or {}).items():
            table = beside(path, name)
            with table.open("x", encoding="utf-8-sig", newline="") as file:  # Excel 需要 BOM
                file.write(text)
            print(f"表格：{table}")
    print(f"\n結果：{'全部通過' if passed else '沒有通過' if complete else '沒有完成'}")
    if simulated:
        print("這是模擬裝置的結果，不能當成實機驗證。")
    return 0 if passed else 1


def run_program(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    test: Callable[[argparse.Namespace], int],
    check: Callable[[argparse.Namespace], str | None],
) -> int:
    """解析引數並執行。``check`` 傳回引數的問題。"""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # 編碼不支援中文時不中斷
            stream.reconfigure(errors="backslashreplace")
    args = parser.parse_args(argv)
    if (problem := check(args)) is not None:
        parser.error(problem)
    try:
        if args.output is not None and args.output.exists():
            raise Stopped(f"「{args.output}」已經存在，改用其他名稱")
        return test(args)
    except (Stopped, LabControlError, OSError) as error:
        print(error, file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print("\n已取消", file=sys.stderr)
    return 2
