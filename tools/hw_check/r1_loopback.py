"""R1 板子自我迴路：控制板的數位輸出經兩個電阻分壓，接回自己的類比輸入。

    python tools/hw_check/r1_loopback.py --simulate      # 先用模擬裝置練習，不輸出到任何硬體
    python tools/hw_check/r1_loopback.py --port COM3     # 實機

程式逐步提示接線，經使用者確認才啟用輸出，並把結果存成 JSON。接線與判讀見
``docs/hw_tests/R1.md``。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import platform
import random
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from labcontrol import __version__
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceStateError,
    Direction,
    Fallback,
    Reading,
)
from labcontrol.io.drivers import load_drivers
from labcontrol.io.protocol import VERSION as PROTOCOL_VERSION
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "hw_tests" / "results"
FORMAT_VERSION = 1

COMMAND_TIMEOUT = 0.5
WATCHDOG = 0.75
"""控制板的看門狗：序列埠驅動設為命令時限加 0.25 秒。"""
SLACK = 0.3
"""回到安全值最多可以再晚幾秒，包含背景檢查的間隔與通訊時間。"""

TOLERANCE = 0.1
"""電壓的容許誤差，以類比輸入的範圍為 1。只用來判斷接線與腳位，不是準確度的規格。"""
PERIODS = ("0.05", "0.02", "0.01")
PINS = (("DO8", "AI0"), ("DO27", "AI34"), ("DO0", "AI0"))
"""依序是 Uno 與 Nano、ESP32、模擬裝置；使用第一組兩個通道都存在的。"""


class Stopped(Exception):
    """使用者決定不繼續，或輸入的內容不能使用。"""


# --- 裝置 ---


class SimulatedLoop(SimulatedDevice):
    """接好分壓電路的模擬裝置，另外加上看門狗。"""

    def __init__(self) -> None:
        super().__init__()
        self._watchdog = math.inf
        self._safe: Mapping[str, float | bool] = {}
        self._written = 0.0

    def wire(self, output: str, channel: ChannelSpec, ratio: float) -> None:
        high = ratio * channel.maximum
        self.set_input(channel.name, lambda _: high if self._outputs.get(output) else 0.0)

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        super()._open(channels, fallback)
        self._watchdog = fallback.command_timeout + WATCHDOG - COMMAND_TIMEOUT
        self._safe = fallback.values

    def _write(self, values: Mapping[str, float | bool]) -> None:
        super()._write(values)
        self._written = time.monotonic()

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        if time.monotonic() - self._written >= self._watchdog:
            self._outputs.update(self._safe)
        return super()._read(channels)


class Gate(Device):
    """轉交給另一個裝置；``blocked`` 時不送出寫入，用來測試控制板自己的看門狗。

    只會少送命令，不會送出安全管理以外的內容。
    """

    def __init__(self, device: Device) -> None:
        super().__init__(device.name, device.channels, timeout=device.timeout)
        self._device = device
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


# --- 檢查 ---


@dataclass
class Report:
    """每一項檢查的結果，完成一項就印出一項。"""

    checks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str, **data: Any) -> bool:
        self.checks.append({"name": name, "passed": passed, "detail": detail, "data": data})
        print(f"[{'通過' if passed else '不通過'}] {name}：{detail}", flush=True)
        return passed


@dataclass
class Loop:
    """已經連線的迴路。``high`` 是輸出高電位時應有的讀值。"""

    outputs: SafeOutputs
    gate: Gate
    output: ChannelSpec
    input: ChannelSpec
    high: float
    report: Report

    @property
    def tolerance(self) -> float:
        return TOLERANCE * self.input.maximum

    def write(self, value: bool) -> Mapping[str, float | bool] | None:
        return self.outputs.write({self.output.name: value})

    def read(self) -> float:
        return self.outputs.read(self.input.name).values[self.input.name]

    def is_high(self, volts: float) -> bool:
        return volts > self.high / 2

    def level(
        self, name: str, expected: float, *, keep: bool | None = None, valid: bool = True
    ) -> bool:
        """讀取 50 次，全部都要接近 ``expected``。

        ``keep`` 是期間持續送出的命令；``valid`` 是另一個必須成立的條件。
        """
        count = 50
        volts = []
        for _ in range(count):
            if keep is not None:
                self.write(keep)
            volts.append(self.read())
        mean = sum(volts) / count
        return self.report.add(
            name,
            valid and all(abs(v - expected) <= self.tolerance for v in volts),
            f"平均 {mean:.3f} V（{min(volts):.3f} 到 {max(volts):.3f}），"
            f"預期 {expected:.3f} ± {self.tolerance:.2f} V"
            f"{'' if valid else '；命令沒有被擋下'}",
            expected=expected,
            tolerance=self.tolerance,
            volts=volts,
        )

    def falls(self, name: str, earliest: float, *, block: bool = False) -> bool:
        """送出一次高電位後不再送出命令，量測多久之後回到低電位。

        ``block`` 會連電腦自動送出的安全值也擋下，只剩控制板能回到低電位。
        """
        start = time.monotonic()
        self.write(True)
        self.gate.blocked = block
        samples = []
        while True:
            volts = self.read()
            elapsed = time.monotonic() - start
            samples.append((elapsed, volts))
            fell = not self.is_high(volts)
            if fell or elapsed > earliest + 2 * SLACK:
                break
            time.sleep(0.005)
        # 一直沒有回到低電位時，時間會超過上限。控制板的時鐘可能有些微誤差，因此下限放寬 2%。
        passed = 0.98 * earliest <= elapsed <= earliest + SLACK
        return self.report.add(
            name,
            passed,
            f"{elapsed:.3f} 秒後{'回到低電位' if fell else '仍是高電位'}，"
            f"預期 {earliest:g} 到 {earliest + SLACK:g} 秒",
            elapsed=elapsed,
            expected=[earliest, earliest + SLACK],
            samples=samples,
        )


def check_disabled(loop: Loop) -> bool:
    """還沒有啟用時，命令不可到達腳位。"""
    refused = loop.write(True) is None
    return loop.level("輸出關閉時送出命令，腳位不變", 0.0, valid=refused)


def check_sequence(loop: Loop, count: int = 40) -> bool:
    """以固定的亂數順序切換，每次寫入後立即讀取。"""
    rng = random.Random(1)
    samples = []
    for _ in range(count):
        command = rng.random() < 0.5
        start = time.perf_counter()
        loop.write(command)
        volts = loop.read()
        samples.append((command, volts, time.perf_counter() - start))
    wrong = sum(loop.is_high(volts) != command for command, volts, _ in samples)
    mean = sum(s[2] for s in samples) / count * 1000
    return loop.report.add(
        "切換 40 次，讀值跟著改變",
        wrong == 0,
        f"{wrong} 次不符；寫入與讀取各一次平均 {mean:.2f} 毫秒",
        columns=["command", "volts", "seconds"],
        samples=samples,
    )


def _model(loop: Loop, period: str) -> Model:
    """每 3 個取樣週期切換一次數位輸出，並讀取類比輸入。"""
    step = float(Fraction(period))
    model = Model(load_library())
    wave = model.add("labcontrol.sources.square", "方波", {"period": 6 * step})
    positive = model.add("labcontrol.logic.compare", "大於 0", {"operator": ">"})
    zero = model.add("labcontrol.sources.constant", "零", {"value": 0.0})
    writer = model.add(
        "labcontrol.hardware.digital_output",
        "輸出",
        {"channel": loop.output.name, "period": step},
    )
    reader = model.add(
        "labcontrol.hardware.analog_input",
        "讀取",
        {
            "channel": loop.input.name,
            "period": step,
            "minimum": loop.input.minimum,
            "maximum": loop.input.maximum,
        },
    )
    model.connect((wave, "y"), (positive, "u1"))
    model.connect((zero, "y"), (positive, "u2"))
    model.connect((positive, "y"), (writer, "u"))
    for source, name in ((writer, "command"), (reader, "volts")):
        sink = model.add("labcontrol.output.to_workspace", name, {"variable": name})
        model.connect((source, "y"), (sink, "u"))
    return model


def check_period(loop: Loop, period: str, seconds: float) -> bool:
    """以引擎的即時執行量測週期與抖動，並確認讀值是前一個週期的命令。"""
    simulation = Simulation(compile_model(_model(loop, period)), period)
    steps = max(8, round(seconds / float(simulation.step)))
    loop.outputs.enable()
    with Execution(
        simulation, steps * simulation.step, realtime=RealTime(loop.outputs)
    ) as execution:
        execution.start()
        execution.wait()
        status = execution.status
    if status.error is not None:
        raise status.error
    records = simulation.result.variables
    commands = [bool(x) for x in records["command"].values]
    volts = [float(x) for x in records["volts"].values]
    wrong = sum(
        loop.is_high(v) != before for v, before in zip(volts[1:], commands[:-1], strict=True)
    )
    t = status.timing

    def ms(value: float | None) -> str:
        return "—" if value is None else f"{value * 1000:.2f}"

    return loop.report.add(
        f"週期 {float(Fraction(period)) * 1000:g} 毫秒",
        wrong == 0 and len(volts) > steps,
        f"{wrong} 次不符；實際平均 {ms(t.mean_period)}、最長 {ms(t.max_period)}、"
        f"抖動 {ms(t.jitter)}、最長工作 {ms(t.max_work)} 毫秒；"
        f"逾時 {t.overruns} 次、略過 {t.skipped} 個週期",
        period=t.period,
        cycles=t.cycles,
        mean_period=t.mean_period,
        min_period=t.min_period,
        max_period=t.max_period,
        jitter=t.jitter,
        mean_work=t.mean_work,
        max_work=t.max_work,
        overruns=t.overruns,
        skipped=t.skipped,
        commands=commands,
        volts=volts,
    )


def check_watchdog(loop: Loop) -> bool:
    """電腦不再送出任何命令，包含安全值，由控制板自己回到低電位。"""
    loop.outputs.enable()
    try:
        return loop.falls("控制板的看門狗", WATCHDOG, block=True)
    finally:
        loop.gate.blocked = False
        loop.outputs.disable("看門狗測試結束")


def check_stop(loop: Loop) -> bool:
    """緊急停止後回到低電位，而且不能直接啟用。"""
    loop.outputs.enable()
    loop.write(True)
    before = loop.read()
    confirmed = loop.outputs.emergency_stop()
    after = loop.read()
    try:
        loop.outputs.enable()
        refused = False
    except DeviceStateError:
        refused = True
    loop.outputs.reset()
    return loop.report.add(
        "軟體的緊急停止",
        loop.is_high(before)
        and not loop.is_high(after)
        and confirmed
        and refused
        and loop.outputs.state is OutputState.DISABLED,
        f"停止前 {before:.3f} V、停止後 {after:.3f} V；"
        f"{'解除前不能啟用' if refused else '沒有解除就能啟用'}",
        before=before,
        after=after,
        confirmed=confirmed,
        refused=refused,
    )


def run(loop: Loop, confirm: Callable[[], None], seconds: float) -> None:
    """依序檢查。電壓不正確時不繼續，因為之後的結果沒有意義。"""
    if not (loop.level("連線後是低電位", 0.0) and check_disabled(loop)):
        return
    confirm()
    loop.outputs.enable()
    if not loop.level("高電位的分壓", loop.high, keep=True):
        return
    check_sequence(loop)
    loop.falls("電腦的命令時限", COMMAND_TIMEOUT)
    for period in PERIODS:
        check_period(loop, period, seconds)
    check_watchdog(loop)
    check_stop(loop)


# --- 提問與存檔 ---


def ohms(text: str) -> float:
    """電阻值，例如 4700、4.7k。"""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kK]?)\s*", text)
    if match is None or float(match[1]) == 0:
        raise ValueError
    return float(match[1]) * (1000 if match[2] else 1)


def resistor_problem(r1: float, r2: float) -> str | None:
    if r1 + r2 < 1000:
        return "兩個電阻相加至少要 1 kΩ，避免腳位的電流太大"
    if not 0.25 <= r2 / (r1 + r2) <= 0.75:
        return "兩個電阻相差太多，較大的不可超過較小的 3 倍"
    if r1 * r2 / (r1 + r2) > 10_000:
        return "電阻太大，類比讀值會不準確；兩個電阻並聯的值不可超過 10 kΩ"
    return None


def _resistors(args: argparse.Namespace, ask: Callable[[str], str]) -> tuple[float, float]:
    given = [args.r1, args.r2]
    while True:
        values = []
        for name, text in zip(("R1（輸出端）", "R2（接地端）"), given, strict=True):
            if text is None:
                text = ask(f"{name}的電阻值，例如 4700 或 4.7k：")
            try:
                values.append(ohms(text))
            except ValueError:
                print(f"「{text}」不是電阻值")
                break
        else:
            problem = resistor_problem(*values)
            if problem is None:
                return values[0], values[1]
            print(problem)
        if None not in (args.r1, args.r2):
            raise Stopped("改正 --r1 與 --r2 後重新執行")
        given = [None, None]


def _find(device: Device, name: str, kind: ChannelKind, direction: Direction) -> ChannelSpec:
    for channel in device.channels:
        if channel.name == name and (channel.kind, channel.direction) == (kind, direction):
            return channel
    names = "、".join(c.name for c in device.channels if (c.kind, c.direction) == (kind, direction))
    raise Stopped(f"沒有{kind.label}{direction.label}「{name}」；可以使用：{names or '（沒有）'}")


def _channels(device: Device, args: argparse.Namespace) -> tuple[ChannelSpec, ChannelSpec]:
    names = {channel.name for channel in device.channels}
    output, read = next((pair for pair in PINS if names.issuperset(pair)), ("", ""))
    if not (args.output_channel or output) or not (args.input_channel or read):
        raise Stopped("不認得這塊板子，以 --out 與 --in 指定數位輸出與類比輸入的通道")
    return (
        _find(device, args.output_channel or output, ChannelKind.DIGITAL, Direction.OUTPUT),
        _find(device, args.input_channel or read, ChannelKind.ANALOG, Direction.INPUT),
    )


def _open_board(args: argparse.Namespace) -> Device:
    drivers = load_drivers()
    for problem in drivers.problems:
        print(problem)
    driver = drivers.get("labcontrol.serial")
    if args.port is None:
        targets = "".join(f"\n  {t.address}  {t.description}" for t in driver.targets())
        raise Stopped(
            f"以 --port 指定控制板的連接埠，或以 --simulate 練習。目前的連接埠：{targets or '沒有'}"
        )
    print(f"正在讀取「{args.port}」的通道…", flush=True)
    return driver.identify(args.port)


def _wiring(output: ChannelSpec, read: ChannelSpec, r1: float, r2: float) -> str:
    return f"""
先拔除 USB，再依下圖接線。不可接上其他電路。

    {output.pin} ──[ R1 {r1:g} Ω ]──┬──[ R2 {r2:g} Ω ]── GND
                          │
                          └── {read.pin}

{output.pin} 是數位輸出 {output.name}，{read.pin} 是類比輸入 {read.name}。
接好並檢查後再接上 USB。連線時 {output.pin} 會設為低電位。
"""


def _described(error: BaseException, text: str) -> str:
    """附上關閉時的錯誤，例如無法確認安全值。"""
    return "\n".join([text, *getattr(error, "__notes__", ())])


def _package(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _save(path: Path, result: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:  # 不覆寫先前的結果
        json.dump(result, file, ensure_ascii=False, indent=1, allow_nan=False)
        file.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R1 板子自我迴路的測試")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--port", help="控制板的連接埠，例如 COM3 或 /dev/ttyACM0")
    where.add_argument("--simulate", action="store_true", help="使用模擬裝置，不輸出到任何硬體")
    parser.add_argument("--out", dest="output_channel", metavar="通道", help="數位輸出的通道")
    parser.add_argument("--in", dest="input_channel", metavar="通道", help="類比輸入的通道")
    parser.add_argument("--r1", help="輸出端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument("--r2", help="接地端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument("--seconds", type=float, default=5.0, help="每種週期量測的秒數")
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _test(args: argparse.Namespace, ask: Callable[[str], str]) -> int:
    if args.output is not None and args.output.exists():
        raise Stopped(f"「{args.output}」已經存在，改用其他名稱")
    device = SimulatedLoop() if args.simulate else _open_board(args)
    label = device.verification_label()
    print(f"\n裝置：{device.name}（{label}）")
    output, read = _channels(device, args)
    r1, r2 = _resistors(args, ask)
    ratio = r2 / (r1 + r2)
    board = "模擬裝置"
    model = tester = ""
    if isinstance(device, SimulatedLoop):
        device.wire(output.name, read, ratio)
        print("\n以下是實機的步驟；模擬裝置不必接線，直接按 Enter 繼續。")
    else:
        welcome = device.welcome
        board = f"{welcome.board}，韌體 {welcome.firmware}"
        model = ask("控制板的型號，例如 Arduino Uno R3 相容板：").strip()
        tester = ask("測試人員，會寫入結果檔；可以留白：").strip()
    print(_wiring(output, read, r1, r2))
    ask("接好後按 Enter 連線，按 Ctrl+C 取消：")

    def confirm() -> None:
        total = len(PERIODS) * args.seconds + 5
        print(f"\n接下來會讓 {output.pin} 在高低電位之間切換，約需 {total:.0f} 秒。")
        if ask("輸入 ON 啟用輸出，輸入其他內容則結束：").strip().upper() != "ON":
            raise Stopped("沒有啟用輸出")

    started = datetime.now().astimezone()
    report = Report()
    problem: str | None = None
    gate = Gate(device)
    try:
        limits = {output.name: OutputLimit(safe=False)}
        with SafeOutputs(gate, limits, command_timeout=COMMAND_TIMEOUT) as outputs:
            outputs.connect(read.name)
            loop = Loop(outputs, gate, output, read, ratio * read.maximum, report)
            run(loop, confirm, args.seconds)
    except Stopped as error:
        problem = _described(error, str(error))
    except (KeyboardInterrupt, EOFError) as error:
        problem = _described(error, "使用者中斷")
    except LabControlError as error:
        problem = _described(error, str(error))
    # 連線、啟用前 2 項、高電位、切換、時限、各種週期、看門狗、緊急停止
    complete = problem is None and len(report.checks) == 7 + len(PERIODS)
    passed = complete and all(check["passed"] for check in report.checks)
    if problem is not None:
        print(f"\n沒有完成：{problem}")

    path = args.output
    if path is None and not args.simulate:
        slug = re.sub(r"[^A-Za-z0-9]+", "-", device.welcome.board).strip("-") or "board"
        path = RESULTS / f"R1-{slug}-{started:%Y%m%d-%H%M%S}.json"
    if path is not None:
        _save(
            path,
            {
                "format": "labcontrol.hw_test",
                "format_version": FORMAT_VERSION,
                "test": "R1",
                "simulated": args.simulate,
                "started": started.isoformat(timespec="seconds"),
                "passed": passed,
                "complete": complete,
                "problem": problem,
                "tester": tester,
                "board_model": model,
                "board": board,
                "driver": None if args.simulate else "labcontrol.serial",
                "versions": {
                    "labcontrol": __version__,
                    "protocol": PROTOCOL_VERSION,
                    "python": platform.python_version(),
                    "pyserial": _package("pyserial"),
                    "system": f"{platform.system()} {platform.release()}",
                },
                "wiring": {
                    "output": output.name,
                    "output_pin": output.pin,
                    "input": read.name,
                    "input_pin": read.pin,
                    "input_maximum": read.maximum,
                    "r1": r1,
                    "r2": r2,
                },
                "checks": report.checks,
            },
        )
        print(f"\n結果檔：{path}")
    print(f"\n結果：{'全部通過' if passed else '沒有通過' if complete else '沒有完成'}")
    if args.simulate:
        print("這是模擬裝置的結果，不能當成實機驗證。")
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None, ask: Callable[[str], str] = input) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # 編碼不支援中文時不中斷
            stream.reconfigure(errors="backslashreplace")
    parser = _parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.seconds) and 0 < args.seconds <= 3600):
        parser.error("--seconds 須大於 0，且不超過 3600")
    try:
        return _test(args, ask)
    except (Stopped, LabControlError, OSError) as error:
        print(error, file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print("\n已取消", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
