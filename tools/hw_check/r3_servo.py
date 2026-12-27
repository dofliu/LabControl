"""R3 伺服機的位置響應：送出固定的動作並點亮指示燈，由使用者拍攝影片，再以影片量測角度。

    python tools/hw_check/r3_servo.py --simulate      # 先用模擬裝置練習，不輸出到任何硬體
    python tools/hw_check/r3_servo.py --port COM3     # 實機

伺服機不會回報角度，因此程式只能記錄送出的命令，以及使用者看到的情形；命令不是量測到的角度。
等待使用者回答時一律停止脈波。接線、供電、拍攝與分析見 ``docs/hw_tests/R3.md``。
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hw_common import (
    COMMAND_TIMEOUT,
    RESULTS,
    WATCHDOG,
    Ask,
    Gate,
    Report,
    Stopped,
    ask_details,
    attempt,
    beside,
    finish,
    open_board,
    run_program,
)

from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceStateError,
    Direction,
)
from labcontrol.io.safety import OutputLimit, OutputState, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

MICRO = 1e-6
CENTER = 1500
"""開始與死區測試的脈寬（us）。"""
SMALL = 50
"""第一次試轉的幅度（us）。"""
STEP = 4
STEPS = 25
"""死區測試每次改變的脈寬（us），以及往每個方向改變的次數。"""
ROUNDS = 5
"""速度測試來回的次數。"""

HOLD = 1.007
"""每個命令停留的秒數。不是 20 ms 的整數倍，因此每次命令落在脈波週期中不同的位置。"""
SETTLE = 3.0
"""開始動作之前停留的秒數，讓影片包含靜止的部分。"""
PAUSE = 1.0
"""拍攝以外的步驟，每次停留讓使用者觀察的秒數。"""
RESEND = 0.1
"""停留時重送命令的間隔（s），須小於命令的時限。"""
RAMP = 500
"""慢速轉動時每秒改變的脈寬（us）。"""
RAMP_INTERVAL = 0.02

PINS = (("SERVO9", "DO13"), ("SERVO18", "DO2"), ("SERVO0", "DO0"))
"""依序是 Uno 與 Nano、ESP32、模擬裝置；後者是板上的指示燈。使用第一組都存在的。"""

EXTERNAL, BOARD = "外接 5 V 電源", "控制板的 5V 腳位"


@dataclass(frozen=True)
class Command:
    """一次改變。控制板在 ``before`` 與 ``after`` 之間收到，時刻是電腦的時鐘（s）。"""

    before: float
    after: float
    pulse: float
    lit: bool


@dataclass
class Rig:
    """已經連線的伺服機與指示燈。脈寬的單位都是 us。"""

    outputs: SafeOutputs
    gate: Gate
    servo: ChannelSpec
    led: ChannelSpec
    low: float
    high: float
    report: Report
    ask: Ask
    pulse: float = CENTER
    tables: dict[str, str] = field(default_factory=dict)

    # 動作

    def send(self, pulse: float, lit: bool) -> None:
        command = {self.servo.name: pulse * MICRO, self.led.name: lit}
        sent = self.outputs.write(command)
        if sent is None:
            raise Stopped(f"輸出已經停用：{self.outputs.reason}")
        if dict(sent) != command:
            raise Stopped(f"命令 {pulse:g} us 被限制成 {sent[self.servo.name] / MICRO:g} us")
        self.pulse = pulse

    def hold(self, lit: bool, until: float) -> None:
        """停在目前的位置直到 ``until``，並持續重送，不讓命令逾時。"""
        while (left := until - time.monotonic()) > 0:
            time.sleep(min(RESEND, left))
            self.send(self.pulse, lit)

    def glide(self, target: float) -> None:
        """慢速轉到目標。"""
        step = RAMP * RAMP_INTERVAL
        while self.pulse != target:
            self.send(min(max(target, self.pulse - step), self.pulse + step), False)
            time.sleep(RAMP_INTERVAL)

    def start(self) -> None:
        """啟用輸出，並由上次的位置開始，因此不會跳動。"""
        self.outputs.enable()
        self.send(self.pulse, False)

    def rest(self) -> None:
        """停止脈波並熄滅指示燈。等待使用者之前都要呼叫。"""
        self.outputs.disable("這個步驟結束")

    def play(self, pulses: Sequence[float]) -> list[Command]:
        """依序送出，每次同時切換指示燈。第一個是目前的位置，不切換。"""
        assert pulses[0] == self.pulse and len(pulses) % 2 == 1  # 結束時指示燈是熄滅的
        self.start()
        due = time.monotonic() + SETTLE
        self.hold(False, due)
        commands = []
        for lit, pulse in zip(itertools.cycle((True, False)), pulses[1:]):
            before = time.monotonic()
            self.send(pulse, lit)
            commands.append(Command(before, time.monotonic(), pulse, lit))
            due += HOLD
            self.hold(lit, due)
        self.rest()
        return commands

    # 提問

    def seen(self, name: str, question: str, **data: object) -> bool:
        """由使用者觀察並回答。回答之前已經停止脈波，或正在測試看門狗。"""
        answer = choose(self.ask, f"{question}（y／n）：", ("y", "n"))
        return self.report.add(
            name, answer == "y", "使用者確認" if answer == "y" else "使用者回答沒有", **data
        )


def choose(ask: Ask, question: str, allowed: Sequence[str]) -> str:
    while (answer := ask(question).strip().lower()) not in allowed:
        print(f"請輸入 {'、'.join(allowed)} 其中一個")
    return answer


# --- 檢查 ---


def check_disabled(rig: Rig) -> bool:
    refused = rig.outputs.write({rig.servo.name: CENTER * MICRO, rig.led.name: True}) is None
    return rig.report.add(
        "輸出關閉時不送出命令",
        refused and rig.outputs.safe_confirmed,
        "命令被擋下，控制板已確認停止脈波" if refused else "命令沒有被擋下",
    )


def check_small(rig: Rig) -> bool:
    print(f"\n小幅試轉：到 {CENTER} us，再來回 {SMALL} us 三次。")
    rig.start()
    rig.hold(False, time.monotonic() + PAUSE)
    for _ in range(3):
        for target in (CENTER + SMALL, CENTER - SMALL):
            rig.glide(target)
            rig.hold(target > CENTER, time.monotonic() + PAUSE / 2)
    rig.glide(CENTER)
    rig.rest()
    return rig.seen("小幅試轉", "舵臂小幅來回、指示燈跟著亮滅，而且沒有抖動、發燙或控制板重新開機")


def check_watchdog(rig: Rig) -> bool:
    """電腦連安全值也不送，由控制板自己停止。"""
    print("\n看門狗：指示燈會亮起，接著電腦停止送出命令，它應該自己熄滅。")
    rig.start()
    rig.hold(True, time.monotonic() + PAUSE)
    rig.gate.blocked = True
    try:
        time.sleep(WATCHDOG + PAUSE)
        return rig.seen("控制板的看門狗", "指示燈亮起後，已經自己熄滅")
    finally:
        rig.gate.blocked = False
        rig.outputs.disable("看門狗測試結束")


def check_stop(rig: Rig) -> bool:
    print("\n緊急停止：指示燈亮起一秒後，由程式觸發軟體的緊急停止。")
    rig.start()
    rig.hold(True, time.monotonic() + PAUSE)
    confirmed = rig.outputs.emergency_stop()
    try:
        rig.outputs.enable()
        refused = False
    except DeviceStateError:
        refused = True
    blocked = rig.outputs.write({rig.servo.name: CENTER * MICRO, rig.led.name: True}) is None
    rig.outputs.reset()
    if not (confirmed and refused and blocked and rig.outputs.state is OutputState.DISABLED):
        return rig.report.add("軟體的緊急停止", False, "停止後仍能啟用或送出命令，或沒有得到確認")
    return rig.seen("軟體的緊急停止", "指示燈已經熄滅，舵臂沒有轉動")


def check_range(rig: Rig) -> bool:
    print(f"\n慢速轉到 {rig.low:g} us 與 {rig.high:g} us，注意是否碰到端點或接線。")
    rig.start()
    for target in (rig.low, rig.high, CENTER):
        rig.glide(target)
        rig.hold(False, time.monotonic() + PAUSE)
    rig.rest()
    return rig.seen("使用的範圍", "兩端都能到達，沒有頂住、持續發出聲音或碰到東西")


def film(rig: Rig, name: str, table: str, pulses: Sequence[float], video: str) -> bool:
    """送出一組動作並由使用者拍攝；沒有拍好時可以重來。"""
    seconds = SETTLE + HOLD * (len(pulses) - 1)
    for attempts in itertools.count(1):
        print(f"\n{name}：{len(pulses) - 1} 次命令，約 {seconds:.0f} 秒。{video}")
        rig.start()
        rig.glide(pulses[0])
        rig.hold(False, time.monotonic() + PAUSE / 2)
        rig.rest()
        rig.ask(f"開始錄影後按 Enter，{SETTLE:g} 秒後開始動作：")
        commands = rig.play(pulses)
        print("動作結束，可以停止錄影。")
        question = "舵臂與指示燈都清楚入鏡，中途沒有異常（y 是，r 重拍，n 有異常）："
        answer = choose(rig.ask, question, ("y", "r", "n"))
        if answer != "r":
            break
    rig.tables[table] = as_csv(pulses[0], commands)
    slowest = max(c.after - c.before for c in commands)
    return rig.report.add(
        name,
        answer == "y",
        f"{len(commands)} 次命令都已送出，每次最長 {slowest * 1000:.1f} 毫秒；"
        f"{'使用者確認已拍攝' if answer == 'y' else '使用者回答有異常'}",
        attempts=attempts,
        start=pulses[0],
        columns=["before", "after", "pulse_us", "lit"],
        commands=[
            [c.before - origin(commands), c.after - origin(commands), c.pulse, c.lit]
            for c in commands
        ],
    )


def origin(commands: Sequence[Command]) -> float:
    """第一次點亮指示燈的時刻，也是影片量測可以使用的時間起點。"""
    return (commands[0].before + commands[0].after) / 2


def as_csv(start: float, commands: Sequence[Command]) -> str:
    """命令的時間序列。每次改變列出送出之前與得到確認之後，中間就是不確定的時間。"""
    zero = origin(commands)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["時間 (s)", "脈寬 (us)", "指示燈"])

    def row(at: float, pulse: float, lit: bool) -> None:
        writer.writerow([f"{at - zero:.6f}", f"{pulse:g}", "true" if lit else "false"])

    last, lit = start, False
    row(commands[0].before - SETTLE, last, lit)
    for command in commands:
        row(command.before, last, lit)
        last, lit = command.pulse, command.lit
        row(max(command.after, command.before + 2e-6), last, lit)  # 時間不可重複
    row(commands[-1].after + HOLD, last, lit)
    return text.getvalue()


def speed_pulses(low: float, high: float) -> list[float]:
    return [low, *[high, low] * ROUNDS]


def dead_band_pulses() -> list[float]:
    up = [CENTER + STEP * k for k in range(STEPS + 1)]
    return [*up, *up[-2::-1]]


CHECKS = 8


def run(rig: Rig) -> None:
    """依序檢查。使用者看到異常時立即停止，不再啟用輸出。"""
    if not check_disabled(rig):
        return
    print("\n第一次收到脈波時，舵臂會以全速轉到中間，最多約 90 度。手與物品離開舵臂。")
    if rig.ask("輸入 ON 啟用輸出，輸入其他內容則結束：").strip().upper() != "ON":
        raise Stopped("沒有啟用輸出")
    quarter = (rig.high - rig.low) / 4
    slow_motion = "以慢動作拍攝，建議每秒 240 格。"
    if not (check_small(rig) and check_watchdog(rig) and check_stop(rig) and check_range(rig)):
        return
    if not film(rig, "速度與延遲", "speed", speed_pulses(rig.low, rig.high), slow_motion):
        return
    second = speed_pulses(rig.low + quarter, rig.high - quarter)
    if not film(rig, "驗證用的動作", "validation", second, slow_motion):
        return
    film(rig, "死區", "deadband", dead_band_pulses(), "以一般速度拍攝，不可使用慢動作。")


# --- 提問與存檔 ---


def _find(device: Device, name: str, kind: ChannelKind) -> ChannelSpec:
    outputs = [c for c in device.channels if (c.kind, c.direction) == (kind, Direction.OUTPUT)]
    for channel in outputs:
        if channel.name == name:
            return channel
    names = "、".join(c.name for c in outputs) or "（沒有）"
    raise Stopped(f"沒有{kind.label}輸出「{name}」；可以使用：{names}")


def _channels(device: Device, args: argparse.Namespace) -> tuple[ChannelSpec, ChannelSpec]:
    names = {channel.name for channel in device.channels}
    servo, led = next((pair for pair in PINS if names.issuperset(pair)), ("", ""))
    if not (args.servo or servo) or not (args.led or led):
        raise Stopped("這塊板子沒有預設的伺服通道，更新韌體，或以 --servo 與 --led 指定通道")
    return (
        _find(device, args.servo or servo, ChannelKind.SERVO),
        _find(device, args.led or led, ChannelKind.DIGITAL),
    )


def _power(device: Device, ask: Ask) -> str:
    """供電方式。只有 5 V 的板子可以由板上供電，而且限單顆、沒有負載。"""
    print(f"\n舵機的供電：1 {EXTERNAL}，和控制板共地；2 {BOARD}")
    if choose(ask, "輸入 1 或 2：", ("1", "2")) == "1":
        return EXTERNAL
    if "SERVO9" not in {c.name for c in device.channels} and not device.simulated:
        raise Stopped("這塊板子不可由板上供電，改用外接的 5 V 電源並共地")
    question = "只有一顆 SG90、沒有負載，而且控制板由 USB 供電（y／n）："
    if choose(ask, question, ("y", "n")) == "n":
        raise Stopped("不符合由板上供電的條件，改用外接的 5 V 電源並共地")
    return BOARD


def _wiring(servo: ChannelSpec, led: ChannelSpec, power: str) -> str:
    source = "外接電源的 5 V" if power == EXTERNAL else "控制板的 5V"
    ground = "控制板的 GND，並接到外接電源的負極" if power == EXTERNAL else "控制板的 GND"
    return f"""
先拔除 USB 與外接電源，再接線。線的顏色以舵機的說明為準，SG90 通常如下：

    橘色（訊號） ── {servo.pin}
    紅色（電源） ── {source}
    棕色（接地） ── {ground}

不可由 3.3 V 或訊號腳位供電。指示燈使用板上的 {led.pin}，不需要接線。
舵臂不可接上負載，轉動的範圍內不可有東西。固定舵機的外殼。
有任何異常時按 Ctrl+C，或直接拔除舵機的電源；軟體的停止不能取代切斷電源。
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R3 伺服機位置響應的測試")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--port", help="控制板的連接埠，例如 COM3 或 /dev/ttyACM0")
    where.add_argument("--simulate", action="store_true", help="使用模擬裝置，不輸出到任何硬體")
    parser.add_argument("--servo", metavar="通道", help="伺服的通道")
    parser.add_argument("--led", metavar="通道", help="指示燈的數位輸出通道")
    parser.add_argument("--low", type=float, default=1000, help="最短的脈寬（us），預設 1000")
    parser.add_argument("--high", type=float, default=2000, help="最長的脈寬（us），預設 2000")
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _test(args: argparse.Namespace, ask: Ask) -> int:
    for name in ("speed", "validation", "deadband"):
        if args.output is not None and beside(args.output, name).exists():
            raise Stopped(f"「{beside(args.output, name)}」已經存在，改用其他名稱")
    device: Device = SimulatedDevice() if args.simulate else open_board(args.port)
    print(f"\n裝置：{device.name}（{device.verification_label()}）")
    servo, led = _channels(device, args)
    details, model = ("", ""), ""
    if device.simulated:
        print("\n以下是實機的步驟；模擬裝置不必接線，也沒有東西會動，依提示回答即可。")
    else:
        if choose(ask, "這塊控制板已經通過 R1（y／n）：", ("y", "n")) == "n":
            raise Stopped("先完成 R1；看門狗沒有確認之前，不可控制會動作的設備")
        details = ask_details(ask)
        model = ask("舵機的型號與標示，例如 SG90 TowerPro：").strip()
    power = _power(device, ask)
    print(_wiring(servo, led, power))
    ask("接好並檢查後再接上電源與 USB，按 Enter 連線，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    report = Report()
    gate = Gate(device)
    tables: dict[str, str] = {}
    limits = {
        # 步階不可限制變化率，否則量到的是限制而不是舵機的速度。慢速的部分由 glide 處理。
        servo.name: OutputLimit(0.0, args.low * MICRO, args.high * MICRO, float("inf")),
        led.name: OutputLimit(safe=False),
    }

    def check() -> None:
        with SafeOutputs(gate, limits, command_timeout=COMMAND_TIMEOUT) as outputs:
            outputs.connect()
            run(Rig(outputs, gate, servo, led, args.low, args.high, report, ask, tables=tables))

    problem = attempt(check)
    code = finish(
        "R3",
        report,
        expected=CHECKS,
        problem=problem,
        device=device,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        tables=tables,
        servo_model=model,
        power=power,
        low_us=args.low,
        high_us=args.high,
        hold=HOLD,
        wiring={
            "servo": servo.name,
            "servo_pin": servo.pin,
            "led": led.name,
            "led_pin": led.pin,
        },
    )
    if code == 0:
        print("這裡只確認動作已送出並拍攝。角度由影片量測，步驟見 docs/hw_tests/R3.md。")
    return code


def _problem(args: argparse.Namespace) -> str | None:
    # 死區測試須在範圍內；移動太小時，影片中的格數不足以計算速度。
    if 500 <= args.low <= CENTER - 200 and CENTER + 200 <= args.high <= 2500:
        return None
    return (
        f"--low 須在 500 到 {CENTER - 200} 之間，--high 須在 {CENTER + 200} 到 2500 之間，單位是 us"
    )


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), _problem)


if __name__ == "__main__":
    sys.exit(main())
