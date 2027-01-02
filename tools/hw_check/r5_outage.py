"""R5 與 R6 的第二部分：中斷網路或停止 MQTT 代理伺服器，確認輸出自行回到安全值，恢復後能重新連線。

    python tools/hw_check/r5_outage.py --simulate                       # 先練習，不輸出到任何硬體
    python tools/hw_check/r5_outage.py --address 192.168.1.50 --udp     # 實機
    python tools/hw_check/r5_outage.py --address 192.168.1.20 --mqtt lab/board1 --stop-broker

使用 R1 的電路，須先經由網路通過 R1。接線與判讀見 ``docs/hw_tests/R5.md``。

中斷之後不再送出任何命令，恢復後先由中斷前的連線讀取腳位的電壓，才重新連線：重新連線會使輸出
回到安全值，先做就無法得知看門狗是否有作用。
"""

from __future__ import annotations

import argparse
import contextlib
import socket
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from hw_common import (
    COMMAND_TIMEOUT,
    RESULTS,
    Ask,
    Gate,
    NetworkBoard,
    Report,
    Stopped,
    add_network_options,
    ask_details,
    ask_resistors,
    attempt,
    driver_of,
    finish,
    is_node,
    network_problem,
    run_program,
)
from r1_loopback import Loop, SimulatedLoop, channels_of, resistor_problem, wiring_text

from labcontrol.core.errors import LabControlError
from labcontrol.io.authentication import new_key
from labcontrol.io.board import ClosableTransport
from labcontrol.io.client import Client, IdentityError
from labcontrol.io.device import (
    ChannelSpec,
    Device,
    DeviceLostError,
    DeviceTimeoutError,
    Reading,
)
from labcontrol.io.network import NetworkDevice, parse_address
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs, UnsafeStateError

PATIENCE = 180.0
"""等待操作者關閉網路，以及網路恢復，各自最長幾秒。"""
CONFIRM = 3.0
"""持續這麼久都無法連線，才算網路已關閉；偶爾遺失資料不算。須比看門狗的時間長。"""
EXTRA = 10.0
"""恢復後等待中斷前的連線，最長是中斷的時間再加幾秒：TCP 重送的間隔會隨中斷的時間變長。"""
CHECKS = 8


# --- 裝置 ---


class Cut(Gate):
    """第一次沒有回應之後不再送出任何命令，包含安全值，因此只有控制板自己能回到安全值。"""

    def __init__(self, device: Device) -> None:
        super().__init__(device)
        self.lost = False

    @contextlib.contextmanager
    def _watch(self):
        try:
            yield
        except (DeviceTimeoutError, DeviceLostError):
            self.lost = True
            raise

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        with self._watch():
            return super()._read(channels)

    def _write(self, values: Mapping[str, float | bool]) -> None:
        if self.lost:
            raise TimeoutError  # 沒有送出，因此也不可當成已確認
        with self._watch():
            super()._write(values)

    def read_again(self, channel: ChannelSpec) -> float:
        """由中斷前的連線讀取。裝置已標示為中斷時仍要嘗試，因此直接使用驅動。"""
        try:
            return self._device._read((channel,)).values[channel.name]
        except (DeviceLostError, ConnectionError):
            if isinstance(self._device, (Practice, NetworkDevice)):
                raise
            resume(self._device)
            return self._device._read((channel,)).values[channel.name]


class Practice(SimulatedLoop):
    """練習用的裝置，由程式自行中斷與恢復網路。"""

    def __init__(self) -> None:
        super().__init__()
        self.timeout = 0.2
        self.offline = False
        self._boot = time.monotonic()

    def _exchange(self, *args) -> None:
        if self.offline:
            time.sleep(self.timeout)
            raise TimeoutError
        super()._exchange(*args)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        return Reading(super()._read(channels).values, time.monotonic() - self._boot)


def resume(device: Device) -> None:
    """MQTT：只重新連到代理伺服器，繼續使用和控制板的同一個連線代碼、序號與主題。

    和代理伺服器的連線中斷後不能恢復，但控制板仍認得先前的連線，因此不必重新證明身分；重新證明會使
    輸出回到安全值。
    """
    link = device._link
    link.transport.close()
    transport = new_transport(device, name=link.transport.name)
    link.client._transport = transport
    device._link = replace(link, transport=transport)


def new_transport(device: Device, **options: str) -> ClosableTransport:
    """另一個到控制板的傳輸，還沒有送出任何要求。"""
    if isinstance(device, NetworkDevice):
        host, port = parse_address(device.address)
        family, _, _, _, place = socket.getaddrinfo(host, port, type=device.transport.kind)[0]
        return device.transport((family, place), device.timeout, device.timeout)
    from labcontrol.io.mqtt_board import MqttTransport  # 只有 MQTT 需要 paho-mqtt

    transport = MqttTransport(device._setup, **options)
    try:
        transport.start()
    except BaseException:
        transport.close()
        raise
    return transport


def reachable(device: Device) -> bool:
    """控制板是否有回應。只詢問名稱，不證明身分，因此不影響中斷前的連線。"""
    if isinstance(device, Practice):
        return not device.offline
    try:
        transport = new_transport(device)
        try:
            return Client(transport, timeout=device.timeout).open() == device.welcome
        finally:
            transport.close()
    except (OSError, LabControlError):
        return False


def until(condition: Callable[[], bool], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


# --- 檢查 ---


class Outage:
    """一次中斷的經過。``last`` 是最後一次成功寫入的時刻，``clock`` 是當時控制板的時間。"""

    event = "網路中斷"
    alive = "仍可連線：只是短暫沒有回應，不是網路已關閉。靠近基地台或檢查網路後重做"

    def __init__(self, loop: Loop, device: Device) -> None:
        self.loop, self.device = loop, device
        self.last = self.clock = self.ended = 0.0

    def hold(self, patience: float) -> bool:
        """持續輸出高電位，直到沒有回應。"""
        loop, gate = self.loop, self.loop.gate
        deadline = time.monotonic() + patience
        while not gate.lost:
            sent = time.monotonic()
            if sent > deadline:
                raise Stopped(f"{patience:g} 秒內沒有發現{self.event}")
            try:
                if loop.write(True) is None and not gate.lost:
                    raise Stopped(f"{self.event}之前輸出就已停用：{loop.outputs.reason}")
                reading = loop.outputs.read(loop.input.name)
            except LabControlError:
                if not gate.lost:
                    raise
                break
            self.last, self.clock = sent, reading.time
            time.sleep(0.05)
        elapsed = time.monotonic() - self.last
        loop.outputs.check()  # 等待背景檢查完成，再查看狀態
        disabled = loop.outputs.state is OutputState.DISABLED
        uncertain = loop.outputs.uncertain
        limit = self.device.timeout + COMMAND_TIMEOUT
        passed = loop.report.add(
            "發現中斷，並回報輸出不明",
            disabled and uncertain and elapsed <= limit,
            f"最後一次成功寫入的 {elapsed:.2f} 秒後發現，預期 {limit:g} 秒以內；"
            f"{'輸出已停用' if disabled else '輸出沒有停用'}，"
            f"{'回報輸出不明' if uncertain else '沒有回報輸出不明'}",
            elapsed=elapsed,
            limit=limit,
            reason=loop.outputs.reason,
        )
        print(f"正在確認{self.event}…", flush=True)
        if until(lambda: reachable(self.device), CONFIRM):
            raise Stopped(self.alive)
        return passed

    def restored(self, patience: float) -> float:
        """等待控制板可以連線，傳回等了幾秒。"""
        start = time.monotonic()
        print(f"等待可以重新連線，最長 {patience:g} 秒…", flush=True)
        if not until(lambda: reachable(self.device), patience):
            raise Stopped(f"{patience:g} 秒內無法重新連線")
        self.ended = time.monotonic()
        return self.ended - start

    def volts(self, count: int = 10) -> list[float]:
        """由中斷前的連線讀取；這個連線已經失效時是空的。"""
        seconds = self.ended - self.last + EXTRA
        print(f"由中斷前的連線讀取電壓，最長等待 {seconds:.0f} 秒…", flush=True)
        found: list[float] = []
        deadline = time.monotonic() + seconds
        while len(found) < count and time.monotonic() < deadline:
            try:
                found.append(self.loop.gate.read_again(self.loop.input))
            except (DeviceLostError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                break
            except OSError:  # 包含逾時與網路還沒有完全恢復
                time.sleep(0.1)
        return found


def ask_level(ask: Ask, pin: str) -> str:
    """操作者看到的電位：``LOW``、``HIGH``，或無法確認時是空的。"""
    while True:
        answer = ask(
            f"以電表量 {pin} 對 GND：0 V 輸入 LOW，有電壓輸入 HIGH，沒有電表直接按 Enter："
        )
        answer = answer.strip().upper()
        if answer in ("LOW", "HIGH", ""):
            return answer
        print(f"「{answer}」不是 LOW 或 HIGH")


def check_safe(outage: Outage, seen: str, ask: Ask) -> bool:
    """重新連線之前是否已是低電位。優先使用讀值，沒有時由操作者確認。"""
    loop = outage.loop
    volts = [] if seen == "HIGH" else outage.volts()
    later = ""
    if not volts and seen != "HIGH":
        print("中斷前的連線已經失效，程式無法讀取。還沒有重新連線，請由你確認。")
        later = ask_level(ask, loop.output.pin)
        if not (seen or later):
            raise Stopped("沒有讀值，也沒有人確認，無法得知輸出是否回到安全值；改用 --udp 再試")
    low = all(abs(v) <= loop.tolerance for v in volts) and "HIGH" not in (seen, later)
    source = "中斷前的連線" if volts else "操作者"
    shown = f"，讀值 {min(volts):.3f} 到 {max(volts):.3f} V" if volts else ""
    return loop.report.add(
        "中斷期間自行回到低電位",
        low,
        f"由{source}確認{shown}"
        + ("" if low else "；仍是高電位，立即切斷控制板的電源，不可用它控制會動作的設備"),
        source="reading" if volts else "operator",
        volts=volts,
        operator=[seen, later],
        tolerance=loop.tolerance,
    )


def check_return(outage: Outage, loop: Loop, waited: float) -> bool:
    """控制板的時間須連續；重新開機也會使輸出回到低電位，那不是看門狗的作用。"""
    reading = loop.outputs.read(loop.input.name)
    board, computer = reading.time - outage.clock, time.monotonic() - outage.last
    continuous = abs(board - computer) <= 1 + 0.02 * computer
    return loop.report.add(
        "恢復後重新連線，控制板沒有重新開機",
        continuous,
        f"恢復後約 {waited:.0f} 秒可以連線；中斷前後相隔 {computer:.1f} 秒，"
        + (f"控制板經過 {board:.1f} 秒" if continuous else "控制板的時間不連續，應該重新開機過"),
        waited=waited,
        outage=outage.ended - outage.last,
        computer=computer,
        board=board,
    )


def check_wrong_key(loop: Loop, refuse: Callable[[], None]) -> bool:
    """以錯誤的金鑰連線，同時繼續使用原本的連線。"""
    outcome = "沒有得到拒絕的回應"

    def intrude() -> None:
        nonlocal outcome
        try:
            refuse()
        except IdentityError:
            outcome = "已拒絕"
        except LabControlError as error:
            outcome += f"：{error}"
        else:
            outcome = "錯誤的金鑰被接受"

    thread = threading.Thread(target=intrude, daemon=True)
    thread.start()
    volts, problem = None, None
    try:
        while thread.is_alive():
            loop.write(True)
            time.sleep(0.02)
        volts = loop.read()
    except LabControlError as error:  # 使用中的連線被取代
        problem = str(error)
        thread.join()
    kept = loop.outputs.state is OutputState.ENABLED and volts is not None and loop.is_high(volts)
    return loop.report.add(
        "錯誤的金鑰被拒絕，使用中的連線不受影響",
        outcome == "已拒絕" and kept,
        f"{outcome}；{'輸出保持高電位' if kept else '使用中的連線受到影響'}",
        volts=volts,
        problem=problem,
    )


class BrokerStop(Outage):
    event = "代理伺服器停止"
    alive = "控制板仍有回應：代理伺服器沒有停止，或由作業系統自動重新啟動。停止它的服務後重做"


# --- 步驟 ---


class Steps:
    """依序執行。``loop`` 以一個連線建立迴路，``refuse`` 以錯誤的金鑰連線。"""

    def __init__(
        self,
        device: Device,
        channels: tuple[ChannelSpec, ChannelSpec],
        high: float,
        ask: Ask,
        refuse: Callable[[], None],
        patience: float,
        stop_broker: bool = False,
    ) -> None:
        self.report = Report()
        self._kind = BrokerStop if stop_broker else Outage
        self._device, self._high = device, high
        self._output, self._input = channels
        self._ask, self._refuse, self._patience = ask, refuse, patience

    def _connected(self) -> Loop:
        gate = Cut(self._device)
        limits = {self._output.name: OutputLimit(safe=False)}
        outputs = SafeOutputs(gate, limits, command_timeout=COMMAND_TIMEOUT)
        outputs.connect(self._input.name)
        return Loop(outputs, gate, self._output, self._input, self._high, self.report)

    def _consent(self, text: str) -> None:
        print(f"\n{text}")
        if self._ask("輸入 ON 啟用輸出，輸入其他內容則結束：").strip().upper() != "ON":
            raise Stopped("沒有啟用輸出")

    def run(self) -> None:
        outage = self._before()
        if outage is not None:
            self._after(*outage)

    def _before(self) -> tuple[Outage, float] | None:
        """到確認中斷期間的電位為止；不能繼續時傳回 None。"""
        loop = self._connected()
        gate = loop.gate
        with loop.outputs as outputs:
            if not loop.level("連線後是低電位", 0.0):
                return None
            self._consent(f"接下來 {self._output.pin} 會保持高電位，直到{self._kind.event}。")
            outputs.enable()
            if not loop.level("高電位的分壓", self._high, keep=True):
                return None
            outage = self._kind(loop, self._device)
            try:
                found = self._interrupt(outage)
            finally:
                gate.lost = False  # 已經確認完畢或中途停止，恢復送出安全值
            if found is None:
                return None
            # 中斷前的連線可能已經失效而送不出安全值，但已確認是低電位。
            with contextlib.suppress(UnsafeStateError):
                outputs.close()
            return outage, found

    def _interrupt(self, outage: Outage) -> float | None:
        pin = self._output.pin
        if self._kind is BrokerStop:
            print("\n現在停止代理伺服器的程式或服務。不可中斷網路，也", end="")
        elif is_node(self._device):
            print("\n現在中斷這台電腦的網路，例如關閉 Wi-Fi 或拔除網路線。不可結束節點，", end="")
        else:
            print("\n現在關閉行動熱點或無線基地台。", end="")
        print("不可拔除控制板的電源，也不必按任何鍵。", flush=True)
        practice = self._device if isinstance(self._device, Practice) else None
        if practice is not None:
            print("（練習：1 秒後由程式中斷）", flush=True)
            threading.Timer(1, setattr, (practice, "offline", True)).start()
        outage.hold(self._patience)
        print(f"\n{outage.event}，先不要恢復。")
        seen = ask_level(self._ask, pin)
        waited = 0.0
        if seen != "HIGH":
            action = "重新啟動代理伺服器" if self._kind is BrokerStop else "恢復網路"
            self._ask(f"{action}，然後立即按 Enter：")
            if practice is not None:
                practice.offline = False
            waited = outage.restored(self._patience)
        return waited if check_safe(outage, seen, self._ask) else None

    def _after(self, outage: Outage, waited: float) -> None:
        loop = self._connected()
        with loop.outputs as outputs:
            if not check_return(outage, loop, waited):
                return
            refused = loop.write(True) is None
            if not loop.level("重新連線後輸出仍是關閉", 0.0, valid=refused):
                return
            self._consent(f"再次啟用，{self._output.pin} 會保持高電位數秒。")
            outputs.enable()
            if loop.level("再次啟用後才輸出", self._high, keep=True):
                check_wrong_key(loop, self._refuse)


# --- 提問與存檔 ---


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R5 無線中斷的測試")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--address", help="控制板或遠端節點的位址，例如 192.168.1.50；金鑰另外詢問")
    where.add_argument("--simulate", action="store_true", help="使用模擬裝置，不輸出到任何硬體")
    add_network_options(parser, mqtt=True)
    parser.add_argument(
        "--stop-broker",
        action="store_true",
        help="和 --mqtt 一起使用：停止代理伺服器，而不是中斷網路",
    )
    parser.add_argument("--out", dest="output_channel", metavar="通道", help="數位輸出的通道")
    parser.add_argument("--in", dest="input_channel", metavar="通道", help="類比輸入的通道")
    parser.add_argument("--r1", help="輸出端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument("--r2", help="接地端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument(
        "--patience", type=float, default=PATIENCE, help="等待網路中斷與恢復，各自最長幾秒"
    )
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _test(args: argparse.Namespace, ask: Ask) -> int:
    board = None if args.simulate else NetworkBoard(args)

    def refuse() -> None:
        if board is None:
            raise IdentityError("裝置不接受這個金鑰", fix="這是練習，不必處理")
        board.identify(key=new_key())

    device = Practice() if board is None else board.open()
    print(f"\n裝置：{device.name}（{device.verification_label()}）")
    output, read = channels_of(device, args)
    r1, r2 = ask_resistors(
        {"R1（輸出端）": ("--r1", args.r1), "R2（接地端）": ("--r2", args.r2)},
        resistor_problem,
        ask,
    )
    ratio = r2 / (r1 + r2)
    details = ("", "")
    if isinstance(device, Practice):
        device.wire(output.name, read, ratio)
        print("\n以下是實機的步驟；模擬裝置不必接線，直接按 Enter 繼續。")
    else:
        details = ask_details(ask)
    print(wiring_text(output, read, r1, r2))
    ask("接好後按 Enter 連線，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    high = ratio * read.maximum
    steps = Steps(device, (output, read), high, ask, refuse, args.patience, args.stop_broker)
    problem = attempt(steps.run)
    return finish(
        "R5",
        steps.report,
        expected=CHECKS,
        problem=problem,
        device=device,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        driver=driver_of(args),
        interrupted="broker" if args.stop_broker else "network",
        wiring={
            "output": output.name,
            "output_pin": output.pin,
            "input": read.name,
            "input_pin": read.pin,
            "input_maximum": read.maximum,
            "r1": r1,
            "r2": r2,
        },
    )


def _problem(args: argparse.Namespace) -> str | None:
    if (problem := network_problem(args)) is not None:
        return problem
    if args.stop_broker and args.mqtt is None:
        return "--stop-broker 須和 --mqtt 一起使用"
    if 1 <= args.patience <= 3600:
        return None
    return "--patience 須在 1 到 3600 之間"


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), _problem)


if __name__ == "__main__":
    sys.exit(main())
