"""R6 第三部分：強制結束遠端節點，確認節點後方的控制板自行關閉輸出，重新執行節點後能再次使用。

    python tools/hw_check/r6_node.py --simulate                   # 先練習，不輸出到任何硬體
    python tools/hw_check/r6_node.py --address 192.168.1.20       # 實機

使用 R1 的電路與控制板上的指示燈，須先經由節點通過 R1 與 R5。接線與判讀見 ``docs/hw_tests/R6.md``。

節點結束後無法讀取，而重新執行節點會開啟控制板並送出安全值，Uno 還會重新開機，都會掩蓋沒有作用的
看門狗。因此由操作者在重新執行之前看指示燈；它和接線的輸出同時亮滅，由同一個看門狗關閉。
"""

from __future__ import annotations

import argparse
import contextlib
import socket
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from hw_common import (
    COMMAND_TIMEOUT,
    RESULTS,
    SERIAL,
    TCP,
    UDP,
    Ask,
    Report,
    Stopped,
    ask_details,
    ask_resistors,
    attempt,
    choose,
    find_channel,
    finish,
    is_node,
    open_network_board,
    run_program,
)
from r1_loopback import Loop, channels_of, resistor_problem, wiring_text
from r5_outage import PATIENCE, Cut, Outage, Practice

from labcontrol.core.errors import LabControlError
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction
from labcontrol.io.network import parse_address
from labcontrol.io.safety import OutputLimit, SafeOutputs, UnsafeStateError

LAMPS = {"DO8": "DO13", "DO27": "DO2", "DO0": "DO1"}
"""輸出的通道與板上的指示燈，依序是 Uno 與 Nano、ESP32、模擬裝置。"""

REFUSAL = 5.0
"""等待拒絕連線最長幾秒；Windows 收到拒絕之後會自行再試，約需 2 秒。"""
CHECKS = 7


@dataclass
class LitLoop(Loop):
    """指示燈和輸出送出相同的命令。"""

    lamp: ChannelSpec

    def write(self, value: bool) -> Mapping[str, float | bool] | None:
        return self.outputs.write({self.output.name: value, self.lamp.name: value})

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """等待操作者回答時，在背景持續輸出高電位，不讓命令逾時。"""
        done = threading.Event()

        def resend() -> None:
            with contextlib.suppress(LabControlError):  # 由之後的檢查說明原因
                while not done.wait(0.1):
                    self.write(True)

        thread = threading.Thread(target=resend, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()


class Ending(Outage):
    event = "節點結束"
    alive = "節點仍可連線：它沒有結束，只是短暫沒有回應。檢查網路後重做"


def refused(device: Device) -> bool:
    """那台電腦是否拒絕連線，也就是電腦與網路都正常，只有節點的程式已經不在。"""
    if isinstance(device, Practice):
        return device.offline
    host, port = parse_address(device.address)
    try:
        family, _, _, _, place = socket.getaddrinfo(host, port, type=device.transport.kind)[0]
        transport = device.transport((family, place), REFUSAL, REFUSAL)
        try:
            transport.send(b"\0")  # UDP 送出之後才會得知；單獨的分隔符號沒有內容
            transport.receive(REFUSAL)
        finally:
            transport.close()
    except ConnectionError:
        return True
    except OSError:
        pass
    return False


# --- 步驟 ---


class Steps:
    def __init__(
        self,
        device: Device,
        channels: tuple[ChannelSpec, ChannelSpec, ChannelSpec],
        high: float,
        ask: Ask,
        patience: float,
    ) -> None:
        self.report = Report()
        self._device, self._high = device, high
        self._output, self._input, self._lamp = channels
        self._ask, self._patience = ask, patience

    def _connected(self) -> LitLoop:
        gate = Cut(self._device)
        limits = {c.name: OutputLimit(safe=False) for c in (self._output, self._lamp)}
        outputs = SafeOutputs(gate, limits, command_timeout=COMMAND_TIMEOUT)
        outputs.connect(self._input.name)
        return LitLoop(
            outputs, gate, self._output, self._input, self._high, self.report, self._lamp
        )

    def _consent(self, text: str) -> None:
        print(f"\n{text}")
        if self._ask("輸入 ON 啟用輸出，輸入其他內容則結束：").strip().upper() != "ON":
            raise Stopped("沒有啟用輸出")

    def run(self) -> None:
        outage = self._before()
        if outage is None:
            return
        if isinstance(self._device, Practice):
            self._device.offline = False
        self._ask("\n以相同的命令重新執行節點，顯示「等待連線」之後按 Enter：")
        try:
            outage.restored(self._patience)
        except Stopped as error:
            raise Stopped(f"{error}；節點的通道與號碼須和先前相同") from None
        self._after()

    def _before(self) -> Ending | None:
        """到確認指示燈為止；不能繼續時傳回 None。"""
        loop = self._connected()
        with loop.outputs as outputs:
            if not loop.level("連線後是低電位", 0.0):
                return None
            pins = f"{self._output.pin} 與指示燈 {self._lamp.pin} "
            self._consent(f"接下來 {pins}會保持高電位，直到節點結束。")
            outputs.enable()
            if not loop.level("高電位的分壓", self._high, keep=True):
                return None
            with loop.held():
                lit = self._answer("控制板上的指示燈亮著嗎", "y", "n") == "y"
            if loop.gate.lost:
                raise Stopped("回答之前就已經沒有回應，無法判斷；重新執行")
            if not self.report.add("指示燈亮起", lit, "使用者確認" if lit else "使用者回答沒有"):
                return None
            outage = Ending(loop, self._device)
            try:
                ended = self._end(outage)
            finally:
                loop.gate.lost = False  # 已經確認完畢或中途停止，恢復送出安全值
            if not ended:
                return None
            # 節點已經不在，送不出安全值，但已由指示燈確認。
            with contextlib.suppress(UnsafeStateError):
                outputs.close()
            return outage

    def _answer(self, question: str, *allowed: str) -> str:
        return choose(self._ask, f"{question}（{'／'.join(allowed)}）：", allowed)

    def _end(self, outage: Ending) -> bool:
        print("\n現在強制結束節點，例如在節點的電腦另開一個終端機執行：")
        print('    pkill -9 -f "labcontrol node"')
        print("不可按 Ctrl+C，也不可中斷網路或拔除控制板。這裡不必按任何鍵。", flush=True)
        if isinstance(self._device, Practice):
            print("（練習：1 秒後由程式代替；沒有實際的指示燈，依序輸入 n、off）", flush=True)
            threading.Timer(1, setattr, (self._device, "offline", True)).start()
        outage.hold(self._patience)
        if not refused(self._device):
            raise Stopped(
                "節點的電腦沒有拒絕連線，可能是網路中斷或電腦關機，而不是只有節點結束；"
                "此時可能由節點送出安全值，不能確認控制板的看門狗"
            )
        print("\n節點已結束，先不要重新執行。")
        question = "節點的畫面最後有顯示「正在結束…」或「已結束」嗎"
        if self._answer(question, "y", "n") == "y":
            raise Stopped("節點是正常結束，由它送出安全值，不能確認控制板的看門狗；以 kill -9 重做")
        lamp = self._answer("控制板上的指示燈現在是亮還是滅，亮輸入 on，滅輸入 off", "on", "off")
        return self.report.add(
            "節點結束後，輸出自行關閉",
            lamp == "off",
            "使用者確認指示燈已熄滅"
            if lamp == "off"
            else "指示燈仍亮著，立即切斷控制板的電源，不可用它控制會動作的設備",
            source="operator",
            operator=lamp,
        )

    def _after(self) -> None:
        loop = self._connected()
        with loop.outputs as outputs:
            blocked = loop.write(True) is None
            if not loop.level("重新連線後輸出仍是關閉", 0.0, valid=blocked):
                return
            self._consent(f"再次啟用，{self._output.pin} 會保持高電位數秒。")
            outputs.enable()
            loop.level("再次啟用後才輸出", self._high, keep=True)


# --- 提問與存檔 ---


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R6 強制結束遠端節點的測試")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--address", help="節點的位址，例如 192.168.1.20；金鑰另外詢問")
    where.add_argument("--simulate", action="store_true", help="使用模擬裝置，不輸出到任何硬體")
    parser.add_argument("--udp", action="store_true", help="和 --address 一起使用，改用 UDP")
    parser.add_argument("--out", dest="output_channel", metavar="通道", help="數位輸出的通道")
    parser.add_argument("--in", dest="input_channel", metavar="通道", help="類比輸入的通道")
    parser.add_argument("--led", metavar="通道", help="板上指示燈的通道，例如 DO13")
    parser.add_argument("--r1", help="輸出端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument("--r2", help="接地端的電阻，例如 4.7k；省略時詢問")
    parser.add_argument(
        "--patience", type=float, default=PATIENCE, help="等待節點結束與恢復，各自最長幾秒"
    )
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _lamp(device: Device, output: ChannelSpec, name: str | None) -> ChannelSpec:
    name = name or LAMPS.get(output.name)
    if name is None:
        raise Stopped("以 --led 指定板上指示燈的通道")
    if name == output.name:
        raise Stopped("指示燈與接線的輸出不可是同一個通道")
    return find_channel(device, name, ChannelKind.DIGITAL, Direction.OUTPUT)


def _test(args: argparse.Namespace, ask: Ask) -> int:
    device = Practice() if args.simulate else open_network_board(args.address, udp=args.udp)
    if not (args.simulate or is_node(device)):
        raise Stopped("這個位址是控制板，不是遠端節點；控制板的無線連線使用 r5_outage.py")
    print(f"\n裝置：{device.name}（{device.verification_label()}）")
    output, read = channels_of(device, args)
    lamp = _lamp(device, output, args.led)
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
    print(f"另外使用板上的指示燈 {lamp.pin}，不必接線。電路和 R1 相同時不必拔除。")
    ask("接好後按 Enter 連線，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    steps = Steps(device, (output, read, lamp), ratio * read.maximum, ask, args.patience)
    problem = attempt(steps.run)
    return finish(
        "R6",
        steps.report,
        expected=CHECKS,
        problem=problem,
        device=device,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        driver=SERIAL if args.simulate else UDP if args.udp else TCP,
        wiring={
            "output": output.name,
            "output_pin": output.pin,
            "input": read.name,
            "input_pin": read.pin,
            "input_maximum": read.maximum,
            "led": lamp.name,
            "led_pin": lamp.pin,
            "r1": r1,
            "r2": r2,
        },
    )


def _problem(args: argparse.Namespace) -> str | None:
    if args.udp and args.address is None:
        return "--udp 須和 --address 一起使用"
    if 1 <= args.patience <= 3600:
        return None
    return "--patience 須在 1 到 3600 之間"


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), _problem)


if __name__ == "__main__":
    sys.exit(main())
