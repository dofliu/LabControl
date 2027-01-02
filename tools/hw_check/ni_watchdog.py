"""NI 裝置的輸出在程式正常結束、停住與被強制結束之後，是否都回到安全值。

    python tools/hw_check/ni_watchdog.py --device Dev1 --out DO0_0 --in AI0

把一個輸出接回輸入，由這個程式量測，由另一個程序輸出；接線與判讀見 ``docs/hw_tests/NI.md``。

原廠驅動可能在程式被強制結束時先清除看門狗，此時輸出會停在最後的命令，因此須由沒有結束的程序量測。
安全值各用一次高與低：只用一種時，裝置重設後的電位可能剛好和安全值相同，看不出問題。
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from hw_common import (
    RESULTS,
    Ask,
    Report,
    Stopped,
    ask_details,
    attempt,
    find_channel,
    finish,
    run_program,
)
from ni_daqmx import DRIVER, ni_driver, require_device, tested

from labcontrol.core.errors import LabControlError
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, DeviceError, Direction
from labcontrol.io.deviceconfig import DeviceConfig, create_device
from labcontrol.io.drivers import Driver
from labcontrol.io.safety import OutputLimit, SafeOutputs

COMMAND_TIMEOUT = 1.0
PERIOD = 0.05  # 每隔幾秒送出一次命令
EARLY = 0.2  # 停住時，輸出可以比看門狗的時間早多少：最後一次命令的時間，加上量測的誤差
LATE = 0.35  # 可以晚多少
HOLD = 1.0  # 回到安全值之後再觀察多久
GAP = 0.2  # 兩次讀取最多相隔多久
SETTLE = 0.1  # 改變輸出後等多久才確認電位
FREEZE = 30.0  # 停住最久幾秒；平常由量測的程式提早結束它
PATIENCE = 30.0  # 等待輸出的程序回應，包含載入原廠驅動

ANALOG_LEVELS = 1.0, 3.0
"""類比輸出的低與高（V）。都不是 0，才能和裝置重設後的 0 V 分辨。"""
TOLERANCE = 0.25
DIGITAL_LOW, DIGITAL_HIGH = 0.8, 2.0
"""數位輸出接到類比輸入時，低於與高於多少伏特算是低與高，和 TTL 的輸入準位相同。"""
LEAST_RANGE = 5.0

WORKER = [sys.executable, str(Path(__file__).resolve()), "--worker"]
CHECKS = 5


# --- 輸出的程序 ---


def _say(event: str, **data: Any) -> None:
    print(json.dumps({"event": event, **data}), flush=True)  # 只有 ASCII，不受主控台的編碼影響


def _freeze(seconds: float) -> None:
    """整個程序停住：不放開直譯器的鎖，背景的安全管理也因此停止。"""
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(int(seconds * 1000))
    else:
        ctypes.PyDLL(None).sleep(math.ceil(seconds))


def _listen(stream: IO[str], inbox: queue.Queue[str]) -> None:
    for line in stream:
        inbox.put(line.strip())
    inbox.put("end")  # 量測的程式已經不在時，照正常的方式結束


def _output(setup: Mapping[str, Any], inbox: queue.Queue[str]) -> None:
    device = create_device(
        DeviceConfig("NI", DRIVER, setup["device"], settings={"wiring": "auto"}), ni_driver()
    )
    name, safe, active = setup["output"], setup["safe"], setup["active"]
    if isinstance(safe, bool):
        limit = OutputLimit(safe)
    else:
        limit = OutputLimit(safe, min(safe, active), max(safe, active), math.inf)
    with SafeOutputs(device, {name: limit}, command_timeout=setup["timeout"]) as outputs:
        outputs.connect()
        _say("connected", pid=os.getpid())
        on = False
        while True:
            try:
                command = inbox.get(timeout=PERIOD)
            except queue.Empty:
                command = ""
            if command == "end":
                break
            if command == "on":
                outputs.enable()
                on = True
            if command == "freeze":
                _freeze(FREEZE)
                break
            if on and outputs.write({name: active}) is None:
                raise Stopped(f"輸出已經停用：{outputs.reason}")
            if command == "on":
                _say("on")
    _say("closed")


def work(text: str) -> int:
    """以 ``text`` 的設定輸出，由標準輸入接受命令，由標準輸出回報。"""
    inbox: queue.Queue[str] = queue.Queue()
    threading.Thread(target=_listen, args=(sys.stdin, inbox), daemon=True).start()
    try:
        _output(json.loads(text), inbox)
    except (Stopped, LabControlError) as error:
        _say("error", text="\n".join([str(error), *getattr(error, "__notes__", ())]))
        return 1
    except KeyboardInterrupt:  # 已經送出安全值
        return 1
    return 0


class Worker:
    """正在輸出的另一個程序。"""

    def __init__(self, setup: Mapping[str, Any]) -> None:
        self._process = subprocess.Popen(
            [*WORKER, json.dumps(setup)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        threading.Thread(target=self._receive, daemon=True).start()
        try:
            self._pid: int = self.expect("connected")["pid"]
        except BaseException:
            self.stop()
            raise

    def _receive(self) -> None:
        for line in self._process.stdout:
            with contextlib.suppress(ValueError):  # 原廠驅動可能自行印出文字
                self._events.put(json.loads(line))
        self._events.put(None)

    def send(self, command: str) -> None:
        try:
            self._process.stdin.write(f"{command}\n")
            self._process.stdin.flush()
        except OSError as error:
            raise Stopped("輸出的程序已經不在") from error

    def expect(self, event: str) -> dict[str, Any]:
        try:
            found = self._events.get(timeout=PATIENCE)
        except queue.Empty:
            raise Stopped(f"輸出的程序超過 {PATIENCE:g} 秒沒有回應") from None
        if found is None:
            raise Stopped("輸出的程序自行結束，沒有說明原因")
        if found["event"] == "error":
            raise Stopped(f"輸出的程序不能繼續：{found['text']}")
        if found["event"] != event:
            raise Stopped(f"輸出的程序回報「{found['event']}」，預期是「{event}」")
        return found

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def kill(self) -> None:
        """強制結束，不讓它執行任何收尾。

        使用它自己回報的程序代號：Windows 的虛擬環境中，``python.exe`` 會另外啟動真正的直譯器。
        """
        with contextlib.suppress(OSError):
            os.kill(self._pid, getattr(signal, "SIGKILL", signal.SIGTERM))

    def wait(self) -> int:
        """等它結束，傳回結束代碼。"""
        try:
            return self._process.wait(PATIENCE)
        except subprocess.TimeoutExpired:
            raise Stopped("輸出的程序沒有結束") from None

    def stop(self) -> None:
        """要求它送出安全值後結束；沒有回應時才強制結束。"""
        with contextlib.suppress(Stopped):
            self.send("end")
        try:
            self._process.wait(5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        for stream in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError):
                stream.close()


# --- 量測 ---


@dataclass(frozen=True)
class Levels:
    """輸出的低與高，以及由讀值判斷是哪一個。"""

    output: ChannelSpec
    input: ChannelSpec

    @property
    def low(self) -> float | bool:
        return False if self.output.kind is ChannelKind.DIGITAL else ANALOG_LEVELS[0]

    @property
    def high(self) -> float | bool:
        return True if self.output.kind is ChannelKind.DIGITAL else ANALOG_LEVELS[1]

    def matches(self, reading: float | bool, level: float | bool) -> bool:
        if self.input.kind is ChannelKind.DIGITAL:
            return reading == level
        if self.output.kind is ChannelKind.DIGITAL:
            return reading >= DIGITAL_HIGH if level else reading <= DIGITAL_LOW
        return abs(reading - level) <= TOLERANCE

    def text(self, level: float | bool) -> str:
        if self.output.kind is ChannelKind.DIGITAL:
            return "高電位" if level else "低電位"
        return f"{level:g} V"


@dataclass(frozen=True)
class Record:
    """由事件開始的讀值。"""

    times: list[float]
    values: list[float | bool]

    def settled(self, levels: Levels, safe: float | bool) -> float | None:
        """從哪個時刻起一直是安全值；最後仍不是時為 None。"""
        since = None
        for when, value in zip(self.times, self.values, strict=True):
            if not levels.matches(value, safe):
                since = None
            elif since is None:
                since = when
        return since


class Steps:
    def __init__(self, device: str, meter: Device, levels: Levels, ask: Ask) -> None:
        self.report = Report()
        self._device, self._meter, self._levels, self._ask = device, meter, levels, ask
        self._watchdog = COMMAND_TIMEOUT + 0.25

    def run(self) -> None:
        low, high = self._levels.low, self._levels.high
        ok = self._scenario("正常結束後回到安全值", low, high, self._end, first=True)
        ok = ok and self._scenario("停住後回到安全值", low, high, self._freeze)
        if not ok:
            return
        # 兩次都做：只有一種安全值沒有作用，也是需要知道的結果。
        self._reset()
        self._scenario("強制結束後回到安全值（安全值是低）", low, high, self._kill)
        self._reset()
        self._scenario("強制結束後回到安全值（安全值是高）", high, low, self._kill)

    def _reset(self) -> None:
        self._ask(
            f"\n看門狗動作後裝置會鎖定。在 NI MAX 選擇「{self._device}」按「Reset Device」"
            "（CompactDAQ 是重設機箱），再按 Enter："
        )

    def _scenario(
        self, name: str, safe: float | bool, active: float | bool, event: Any, first: bool = False
    ) -> bool:
        text = self._levels.text
        print(f"\n【{name}】連線後輸出{text(safe)}，啟用後輸出{text(active)}。")
        if self._ask("輸入 ON 開始輸出，輸入其他內容則結束：").strip().upper() != "ON":
            raise Stopped("沒有同意輸出")
        setup = {
            "device": self._device,
            "output": self._levels.output.name,
            "safe": safe,
            "active": active,
            "timeout": COMMAND_TIMEOUT,
        }
        worker = self._start(setup)
        try:
            # 看門狗須最先開始，因此等它連線之後才開始量測。
            with self._meter.connect(self._levels.input.name):
                before = self._level(safe)
                worker.send("on")
                worker.expect("on")
                after = self._level(active)
                if first:
                    self.report.add(
                        "接線與兩種電位", True, f"安全值讀到 {before}，命令讀到 {after}"
                    )
                return event(name, worker, safe)
        finally:
            worker.stop()

    def _start(self, setup: Mapping[str, Any]) -> Worker:
        while True:
            try:
                return Worker(setup)
            except Stopped as error:
                print(error)
                self._ask("排除原因後按 Enter 再試一次，按 Ctrl+C 結束：")

    def _read(self) -> float | bool:
        try:
            return self._meter.read().values[self._levels.input.name]
        except DeviceError as error:
            raise Stopped(
                f"量測中斷，不能判斷輸出的電位：{error}\n改用另一個裝置量測（--input-device）"
            ) from error

    def _level(self, level: float | bool) -> str:
        """確認目前的電位；不符時不繼續，因為之後的結果沒有意義。"""
        time.sleep(SETTLE)
        value = self._read()
        shown = f"{value:.3f} V" if self._levels.input.kind is ChannelKind.ANALOG else f"{value:d}"
        if not self._levels.matches(value, level):
            raise Stopped(
                f"應該是{self._levels.text(level)}，{self._levels.input.name} 卻讀到 {shown}；"
                "檢查接線、共同的接地，以及輸出的電壓是否合適"
            )
        return shown

    def _watch(self, start: float, seconds: float) -> Record:
        """量測到 ``start`` 之後 ``seconds`` 秒。"""
        record = Record([], [])
        previous = time.monotonic()
        while previous - start < seconds:
            value = self._read()
            now = time.monotonic()
            if now - previous > GAP:
                raise Stopped(f"讀取停頓了 {now - previous:.2f} 秒，不能判斷；關閉其他程式後重做")
            record.times.append(now - start)
            record.values.append(value)
            time.sleep(0.005)
            previous = now
        return record

    def _judge(
        self, name: str, safe: float | bool, record: Record, earliest: float, latest: float
    ) -> bool:
        since = record.settled(self._levels, safe)
        known = f"看門狗是 {self._watchdog:g} 秒"
        if since is None:
            passed = False
            detail = (
                f"{record.times[-1]:.2f} 秒後仍不是安全值（{known}）。輸出可能停在最後的命令："
                "不可用這個裝置的輸出控制會動作的設備，並把結果提供給開發者"
            )
        elif since > latest:
            passed, detail = (
                False,
                f"{since:.2f} 秒才回到安全值，應在 {latest:.2f} 秒以內（{known}）",
            )
        elif since < earliest:
            passed = False
            detail = f"{since:.2f} 秒就回到安全值，比看門狗早（{known}），不能確認是它的作用"
        else:
            passed, detail = True, f"{since:.2f} 秒回到安全值，之後沒有改變（{known}）"
            if earliest == 0 and latest > self._watchdog and since < self._watchdog - EARLY:
                detail += "。比看門狗早，可能是原廠驅動在程式結束時處理"
        return self.report.add(
            name,
            passed,
            detail,
            safe=safe,
            watchdog=self._watchdog,
            settled=since,
            times=[round(t, 4) for t in record.times],
            values=record.values,
        )

    @property
    def _latest(self) -> float:
        return self._watchdog + LATE

    def _end(self, name: str, worker: Worker, safe: float | bool) -> bool:
        start = time.monotonic()
        worker.send("end")
        record = self._watch(start, self._latest + HOLD)
        worker.expect("closed")
        if (code := worker.wait()) != 0:
            raise Stopped(f"輸出的程序沒有正常結束（{code}）")
        # 須比看門狗早，才能確認是由程式送出安全值。
        return self._judge(name, safe, record, 0.0, self._watchdog - EARLY)

    def _freeze(self, name: str, worker: Worker, safe: float | bool) -> bool:
        start = time.monotonic()
        worker.send("freeze")
        record = self._watch(start, self._latest + HOLD)
        if not worker.alive:
            raise Stopped("停住的程序提早結束，不能確認看門狗")
        worker.kill()
        worker.wait()
        return self._judge(name, safe, record, self._watchdog - EARLY, self._latest)

    def _kill(self, name: str, worker: Worker, safe: float | bool) -> bool:
        start = time.monotonic()
        worker.kill()
        worker.wait()  # 確定已經結束，才開始計算觀察的時間
        ended = time.monotonic() - start
        record = self._watch(start, ended + self._latest + HOLD)
        # 原廠驅動先送出安全值也可以接受，因此不限制最早的時間；兩種安全值都要通過。
        return self._judge(name, safe, record, 0.0, self._latest)


# --- 提問與存檔 ---


def _channel(device: Device, name: str | None, direction: Direction) -> ChannelSpec:
    letter, option = ("AO", "--out") if direction is Direction.OUTPUT else ("AI", "--in")
    if name is None:
        known = "、".join(c.name for c in device.channels if c.direction is direction)
        raise Stopped(f"以 {option} 指定接線的通道；可以使用：{known or '（沒有）'}")
    kind = ChannelKind.ANALOG if name.startswith(letter) else ChannelKind.DIGITAL
    return find_channel(device, name, kind, direction)


def _levels(device: Device, meter: Device, output: ChannelSpec, read: ChannelSpec) -> Levels:
    """檢查兩個通道能不能一起使用。"""
    analog = output.kind is ChannelKind.ANALOG
    if analog and not output.minimum <= ANALOG_LEVELS[0] < ANALOG_LEVELS[1] <= output.maximum:
        raise Stopped(f"{output.name} 不能輸出 1 V 到 3 V，改用其他通道")
    if read.kind is ChannelKind.DIGITAL:
        if analog:
            raise Stopped("類比輸出須接到類比輸入，才能量測電壓")
        ports = [c.pin.partition("/")[0] for c in (output, read)]
        if device.address == meter.address and ports[0] == ports[1]:
            raise Stopped(
                f"看門狗保護輸出時，同一個埠（{ports[0]}）不能用於輸入；改用其他埠或類比輸入"
            )
    elif read.maximum < LEAST_RANGE:
        raise Stopped(f"{read.name} 最高只能量測 {read.maximum:g} V，須能量測到 {LEAST_RANGE:g} V")
    return Levels(output, read)


def _wiring(device: Device, meter: Device, levels: Levels) -> str:
    output, read = (
        f"{d.address}/{c.pin}" for d, c in ((device, levels.output), (meter, levels.input))
    )
    return (
        f"\n移除這兩個裝置上會動作或發熱的負載，關閉電源後以一條線連接：\n"
        f"    {output}（{levels.output.name}） ── {read}（{levels.input.name}）\n"
        "兩邊的接地也要相連；差動輸入時，負端接到輸出的接地。腳位的位置見裝置的手冊。\n"
        "輸出的電壓不可超過輸入的範圍：24 V 的數位輸出不可直接接到 10 V 的類比輸入或 5 V 的數位輸入。"
    )


def _open(driver: Driver, address: str, wiring: str) -> Device:
    return create_device(DeviceConfig("NI", DRIVER, address, settings={"wiring": wiring}), driver)


def _test(args: argparse.Namespace, ask: Ask) -> int:
    driver = ni_driver()
    require_device(driver, args.device)
    device = _open(driver, args.device, "auto")
    meter = _open(driver, args.input_device or args.device, args.wiring)
    if device.imitation or meter.imitation:
        raise Stopped("原廠驅動的模擬裝置不會把輸出接回輸入，這個測試須使用實際的裝置")
    device.check_watchdog()
    output = _channel(device, args.output_channel, Direction.OUTPUT)
    read = _channel(meter, args.input_channel, Direction.INPUT)
    levels = _levels(device, meter, output, read)
    products = {t.address: t.description for t in driver.targets()}
    product = products[device.address]
    print(f"{product}：{device.verification_label()}")
    details = ask_details(ask)
    print(_wiring(device, meter, levels))
    ask("接好並核對後按 Enter，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    steps = Steps(device.address, meter, levels, ask)
    problem = attempt(steps.run)
    print("\n測試結束。先切斷電源或在 NI MAX 重設裝置，再拔除接線。")
    return finish(
        "NI-watchdog",
        steps.report,
        expected=CHECKS,
        problem=problem,
        device=tested(device, product, driver),
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        driver=DRIVER,
        ni_daqmx=driver.version,
        wiring={
            "output": output.name,
            "input": read.name,
            "input_device": products[meter.address],
            "same_device": meter.address == device.address,
            "input_wiring": args.wiring,
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NI 裝置的看門狗測試；會輸出，須先接線")
    parser.add_argument("--device", metavar="名稱", help="輸出的裝置，例如 Dev1；省略時列出")
    parser.add_argument("--out", dest="output_channel", metavar="通道", help="例如 DO0_0 或 AO0")
    parser.add_argument("--in", dest="input_channel", metavar="通道", help="例如 AI0 或 P1_0")
    parser.add_argument(
        "--input-device", metavar="名稱", help="量測的裝置；省略時和輸出相同，不同的裝置較可靠"
    )
    parser.add_argument(
        "--wiring", choices=("auto", "diff", "pseudo_diff", "rse", "nrse"), default="auto"
    )
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔")
    return parser


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), lambda args: None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(work(sys.argv[2]))
    sys.exit(main())
