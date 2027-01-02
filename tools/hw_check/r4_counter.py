"""R4 計數通道：控制板的兩個數位輸出經電阻接到自己的 A、B 相，產生已知的正反轉。

    python tools/hw_check/r4_counter.py --simulate      # 先用模擬裝置練習，不輸出到任何硬體
    python tools/hw_check/r4_counter.py --port COM3     # 實機

不需要編碼器。訊號由電腦逐次送出，因此很慢，不能確認最高頻率。接線與判讀見
``docs/hw_tests/R4.md``。
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from hw_common import (
    COMMAND_TIMEOUT,
    RESULTS,
    Ask,
    Report,
    Stopped,
    ask_details,
    ask_resistors,
    attempt,
    find_channel,
    finish,
    milliseconds,
    open_board,
    run_program,
    run_to_end,
)

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.device import ChannelKind, ChannelSpec, Device, Direction
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import GENERIC_CHANNELS, SimulatedDevice

PERIODS = ("0.05", "0.02")
PINS = (("DO4", "DO5", "CNT0"), ("DO21", "DO22", "CNT0"), ("DO0", "DO1", "CNT0"))
"""依序是 Uno 與 Nano、ESP32、模擬裝置；使用第一組三個通道都存在的。"""

WAVE = ((False, False), (True, False), (True, True), (False, True))
"""正轉時 A、B 的電位：A 領先 B 四分之一個週期，每次只有一個改變，因此每次是一個計數。"""
TURNS = 5
"""檢查每一條線時，重複幾個完整的週期。"""
PULSES = 10
"""「編碼器換算」的每轉脈波數，只用來確認換算。"""
LOWEST, HIGHEST = 330, 5000
"""電阻的範圍。下限：兩支腳位都誤設為輸出時，5 V 的電流約 15 mA。上限：內部上拉電阻最小 20 kΩ
時（ATmega328P 資料手冊），低電位是供電的 1/5，低於辨識的上限 0.3 倍。"""


# --- 裝置 ---


class SimulatedLoop(SimulatedDevice):
    """接好兩條線的模擬裝置；``levels`` 是 A、B 腳位的電位，可以改成接錯的電路。"""

    def __init__(self) -> None:
        counter = ChannelSpec(
            "CNT0", ChannelKind.COUNTER, Direction.INPUT, -(2**15), 2**15 - 1, pin="CNTA+CNTB"
        )
        super().__init__(channels=(*GENERIC_CHANNELS, counter))
        self._wires = ("", "")
        self._seen = (True, True)  # 沒有驅動時由上拉電阻維持高電位
        self.total = 0
        self.set_input("CNT0", lambda _: self.total)

    def wire(self, a: str, b: str) -> None:
        self._wires = (a, b)

    def levels(self, a: bool, b: bool) -> tuple[bool, bool]:
        return a, b

    def _write(self, values: Mapping[str, float | bool]) -> None:
        super()._write(values)
        a, b = (bool(self._outputs.get(name, True)) for name in self._wires)
        new = self.levels(a, b)
        moved = (WAVE.index(new) - WAVE.index(self._seen)) % 4
        self.total += {1: 1, 3: -1}.get(moved, 0)  # 兩相同時改變時無法判斷方向，不計
        self._seen = new


# --- 檢查 ---


@dataclass
class Loop:
    """已經連線的迴路。``position`` 是目前送出的位置，以計數為單位。"""

    outputs: SafeOutputs
    a: ChannelSpec
    b: ChannelSpec
    counter: ChannelSpec
    report: Report
    position: int = 0

    def start(self) -> None:
        """啟用輸出。兩個輸出都由低電位開始。"""
        self.outputs.enable()
        self.position = 0

    def move(self, step: int) -> None:
        self.position += step
        a, b = WAVE[self.position % 4]
        if self.outputs.write({self.a.name: a, self.b.name: b}) is None:
            raise Stopped(f"輸出已經停用：{self.outputs.reason}")

    def read(self) -> int:
        return int(self.outputs.read(self.counter.name).values[self.counter.name])

    def change(self, new: int, old: int) -> int:
        """兩次計數之間的移動量；計數可能在中間溢位。"""
        size = int(self.counter.maximum - self.counter.minimum) + 1
        return (new - old + size // 2) % size - size // 2


def check_idle(loop: Loop, count: int = 50) -> bool:
    """還沒有啟用時，命令不可到達腳位；計數也不可自己改變。"""
    counts = [loop.read()]
    refused = True
    for index in range(count):
        a, b = WAVE[index % 4]
        refused &= loop.outputs.write({loop.a.name: a, loop.b.name: b}) is None
        counts.append(loop.read())
    moved = sum(x != counts[0] for x in counts)
    return loop.report.add(
        "輸出關閉時送出命令，計數不變",
        refused and moved == 0,
        f"計數 {counts[0]}，{count} 次讀取中有 {moved} 次不同"
        f"{'' if refused else '；命令沒有被擋下'}",
        counts=counts,
    )


def diagnose(changes: Sequence[int], loop: Loop) -> str | None:
    """由正轉時每次的移動量判斷接線；正確時傳回 None。第奇數次只改變 A，第偶數次只改變 B。"""
    a, b = loop.a.pin, loop.b.pin
    to_a, to_b = loop.counter.pins
    if all(change == 1 for change in changes):
        return None
    if all(change == -1 for change in changes):
        return f"方向相反，A、B 對調：{a} 應接到 {to_a}，{b} 應接到 {to_b}"
    still = [not any(changes[first::2]) for first in (0, 1)]
    if all(still):
        return f"計數沒有變化：檢查 {a} 到 {to_a}、{b} 到 {to_b} 的線，以及兩條線是否碰在一起"
    if any(still):
        pin, to = (a, to_a) if still[0] else (b, to_b)
        return f"改變 {pin} 時計數沒有變化：檢查 {pin} 經電阻到 {to} 的線，可能斷線或接錯腳位"
    wrong = sum(change != 1 for change in changes)
    return f"{len(changes)} 次中有 {wrong} 次不是增加 1：檢查接線是否鬆動，或受到干擾"


def check_wires(loop: Loop) -> bool:
    """慢慢正轉，每次只改變一條線，確認兩條線都有作用且沒有對調。"""
    changes = []
    last = loop.read()
    for _ in range(4 * TURNS):
        loop.move(1)
        count = loop.read()
        changes.append(loop.change(count, last))
        last = count
    problem = diagnose(changes, loop)
    return loop.report.add(
        "兩條線都有作用，A 領先 B 時增加",
        problem is None,
        problem or f"{len(changes)} 次都增加 1",
        changes=changes,
    )


def check_turning(loop: Loop) -> bool:
    """來回轉動並越過起點，每次改變後立即讀取。"""
    rng = random.Random(1)
    steps = [1] * 60 + [-1] * 120 + [1] * 60 + [rng.choice((-1, 1)) for _ in range(100)]
    counts = [loop.read()]
    for step in steps:
        loop.move(step)
        counts.append(loop.read())
    changes = [loop.change(new, old) for old, new in itertools.pairwise(counts)]
    wrong = [n for n, pair in enumerate(zip(changes, steps, strict=True)) if pair[0] != pair[1]]
    net = loop.change(counts[-1], counts[0])
    detail = f"{len(steps)} 次中有 {len(wrong)} 次不符；共移動 {net}，預期 {sum(steps)}"
    if wrong:
        n = wrong[0]
        detail += f"。第一次不符是第 {n + 1} 次，移動 {changes[n]}，預期 {steps[n]}"
    return loop.report.add("正反轉，每次改變後讀取", not wrong, detail, steps=steps, counts=counts)


def check_bursts(loop: Loop, count: int = 10) -> bool:
    """連續改變多次才讀取一次，計數不可因為沒有讀取而遺失。"""
    rng = random.Random(2)
    samples = []
    last = loop.read()
    for index in range(count):
        size = rng.randrange(10, 41)
        step = -1 if index % 3 == 2 else 1
        for _ in range(size):
            loop.move(step)
        new = loop.read()
        samples.append((step * size, loop.change(new, last)))
        last = new
    wrong = sum(expected != seen for expected, seen in samples)
    lost = sum(abs(expected - seen) for expected, seen in samples)
    return loop.report.add(
        "連續改變多次才讀取",
        wrong == 0,
        f"{count} 次中有 {wrong} 次不符，相差共 {lost} 個計數",
        columns=["expected", "seen"],
        samples=samples,
    )


def _model(loop: Loop, period: str, direction: int) -> Model:
    """每個取樣週期轉動一格，並把計數換算成角度與角速度。"""
    step = float(Fraction(period))
    size = int(loop.counter.maximum - loop.counter.minimum) + 1
    counting = {
        "range": "signed" if loop.counter.minimum < 0 else "unsigned",
        "bits": size.bit_length() - 1,
        "period": step,
    }
    model = Model(load_library())
    zero = model.add("labcontrol.sources.constant", "零", {"value": 0.0})
    for name, channel, delay in (("A", loop.a, 1), ("B", loop.b, 2)):
        delay = delay if direction > 0 else 3 - delay  # 反轉時由 B 領先
        wave = model.add(
            "labcontrol.sources.square",
            f"{name} 相",
            {"period": 4 * step, "start_time": delay * step},
        )
        high = model.add("labcontrol.logic.compare", f"{name} 大於 0", {"operator": ">"})
        writer = model.add(
            "labcontrol.hardware.digital_output",
            f"{name} 輸出",
            {"channel": channel.name, "period": step},
        )
        model.connect((wave, "y"), (high, "u1"))
        model.connect((zero, "y"), (high, "u2"))
        model.connect((high, "y"), (writer, "u"))
    count = model.add(
        "labcontrol.hardware.counter_input", "計數", {"channel": loop.counter.name, **counting}
    )
    reading = model.add(
        "labcontrol.sensors.encoder_reading", "換算", {"pulses": PULSES, **counting}
    )
    model.connect((count, "y"), (reading, "count"))
    for block, port, name in (
        (count, "y", "count"),
        (reading, "angle", "angle"),
        (reading, "w", "speed"),
    ):
        sink = model.add("labcontrol.output.to_workspace", name, {"variable": name})
        model.connect((block, port), (sink, "u"))
    return model


def check_period(loop: Loop, period: str, direction: int, seconds: float) -> bool:
    """以引擎即時執行，確認計數、角度與角速度。讀值是前一個週期的命令，計數 0 是零點。"""
    simulation = Simulation(compile_model(_model(loop, period, direction)), period)
    steps = max(12, round(seconds / float(simulation.step)))
    loop.start()
    status = run_to_end(
        Execution(simulation, steps * simulation.step, realtime=RealTime(loop.outputs))
    )
    records = simulation.result.variables
    counts, angles, speeds = (
        [float(x) for x in records[name].values] for name in ("count", "angle", "speed")
    )
    grid = 2 * math.pi / (4 * PULSES)
    wrong = 0
    for k, (count, angle, speed) in enumerate(zip(counts, angles, speeds, strict=True)):
        moved = direction * max(k - 1, 0)
        rate = direction * grid / float(simulation.step) if k >= 2 else 0.0
        wrong += not (
            loop.change(int(count), int(counts[0])) == moved
            and math.isclose(angle, (counts[0] + moved) * grid, abs_tol=1e-9)
            and math.isclose(speed, rate, rel_tol=1e-9, abs_tol=1e-9)
        )
    t = status.timing
    ms = milliseconds
    return loop.report.add(
        f"{'正轉' if direction > 0 else '反轉'}並換算角度，週期 {float(Fraction(period)) * 1000:g} 毫秒",
        wrong == 0 and len(counts) > steps,
        f"{len(counts)} 次中有 {wrong} 次不符；實際平均 {ms(t.mean_period)}、"
        f"最長 {ms(t.max_period)} 毫秒；逾時 {t.overruns} 次、略過 {t.skipped} 個週期",
        period=t.period,
        cycles=t.cycles,
        mean_period=t.mean_period,
        max_period=t.max_period,
        jitter=t.jitter,
        overruns=t.overruns,
        skipped=t.skipped,
        pulses=PULSES,
        counts=counts,
        angles=angles,
        speeds=speeds,
    )


def run(loop: Loop, confirm: Callable[[], None], seconds: float) -> None:
    """依序檢查。接線不正確時不繼續，因為之後的結果沒有意義。"""
    if not check_idle(loop):
        return
    confirm()
    loop.start()
    if not check_wires(loop):
        return
    check_turning(loop)
    check_bursts(loop)
    loop.outputs.disable("這個步驟結束")
    for period, direction in zip(PERIODS, (1, -1), strict=True):
        check_period(loop, period, direction, seconds)


# --- 提問與存檔 ---


def resistor_problem(ra: float, rb: float) -> str | None:
    if all(LOWEST <= r <= HIGHEST for r in (ra, rb)):
        return None
    return (
        f"兩個電阻都須在 {LOWEST} Ω 到 {HIGHEST / 1000:g} kΩ 之間：太小時接錯的電流太大，"
        "太大時低電位可能無法辨識"
    )


def _channels(
    device: Device, args: argparse.Namespace
) -> tuple[ChannelSpec, ChannelSpec, ChannelSpec]:
    names = {channel.name for channel in device.channels}
    if not any(channel.kind is ChannelKind.COUNTER for channel in device.channels):
        raise Stopped("控制板沒有計數通道：須使用 0.4.0 以上的韌體，重新燒錄後再試")
    found = next((group for group in PINS if names.issuperset(group)), ("", "", ""))
    chosen = [
        given or default
        for given, default in zip((args.a, args.b, args.counter), found, strict=True)
    ]
    if not all(chosen):
        raise Stopped("不認得這塊板子，以 --a、--b 與 --counter 指定兩個數位輸出與計數的通道")
    a, b = (
        find_channel(device, name, ChannelKind.DIGITAL, Direction.OUTPUT) for name in chosen[:2]
    )
    counter = find_channel(device, chosen[2], ChannelKind.COUNTER, Direction.INPUT)
    if len(counter.pins) != 2:
        raise Stopped(f"計數通道「{counter.name}」不是使用 A、B 兩支腳位")
    pins = (a.pin, b.pin, *counter.pins)
    if len(set(pins)) != len(pins):
        raise Stopped(f"同一支腳位不能重複使用：{'、'.join(pins)}")
    return a, b, counter


def _wiring(loop_pins: Sequence[str], ra: float, rb: float) -> str:
    a, b, to_a, to_b = loop_pins
    width = max(len(a), len(b))
    return f"""
先拔除 USB，再依下圖接線。不可接上編碼器或其他電路。

    {a:<{width}} ──[ RA {ra:g} Ω ]── {to_a}（A 相）
    {b:<{width}} ──[ RB {rb:g} Ω ]── {to_b}（B 相）

{a} 與 {b} 是數位輸出，{to_a} 與 {to_b} 是計數的輸入。接好並檢查後再接上 USB。
連線時 {a} 與 {b} 會設為低電位。
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R4 計數通道的測試")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--port", help="控制板的連接埠，例如 COM3 或 /dev/ttyACM0")
    where.add_argument("--simulate", action="store_true", help="使用模擬裝置，不輸出到任何硬體")
    parser.add_argument("--a", metavar="通道", help="接到 A 相的數位輸出")
    parser.add_argument("--b", metavar="通道", help="接到 B 相的數位輸出")
    parser.add_argument("--counter", metavar="通道", help="計數的通道")
    parser.add_argument("--ra", help="A 相的電阻，例如 1k；省略時詢問")
    parser.add_argument("--rb", help="B 相的電阻，例如 1k；省略時詢問")
    parser.add_argument("--seconds", type=float, default=5.0, help="每種週期執行的秒數")
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _test(args: argparse.Namespace, ask: Ask) -> int:
    device = SimulatedLoop() if args.simulate else open_board(args.port)
    print(f"\n裝置：{device.name}（{device.verification_label()}）")
    a, b, counter = _channels(device, args)
    ra, rb = ask_resistors(
        {"RA（A 相）": ("--ra", args.ra), "RB（B 相）": ("--rb", args.rb)}, resistor_problem, ask
    )
    details = ("", "")
    if isinstance(device, SimulatedLoop):
        device.wire(a.name, b.name)
        print("\n以下是實機的步驟；模擬裝置不必接線，直接按 Enter 繼續。")
    else:
        details = ask_details(ask)
    print(_wiring((a.pin, b.pin, *counter.pins), ra, rb))
    ask("接好後按 Enter 連線，按 Ctrl+C 取消：")

    def confirm() -> None:
        total = len(PERIODS) * args.seconds + 10
        print(f"\n接下來會切換 {a.pin} 與 {b.pin}，約需 {total:.0f} 秒。")
        if ask("輸入 ON 啟用輸出，輸入其他內容則結束：").strip().upper() != "ON":
            raise Stopped("沒有啟用輸出")

    started = datetime.now().astimezone()
    report = Report()

    def check() -> None:
        limits = {channel.name: OutputLimit(safe=False) for channel in (a, b)}
        with SafeOutputs(device, limits, command_timeout=COMMAND_TIMEOUT) as outputs:
            outputs.connect(counter.name)
            run(Loop(outputs, a, b, counter, report), confirm, args.seconds)

    problem = attempt(check)
    return finish(
        "R4",
        report,
        expected=4 + len(PERIODS),  # 啟用前、兩條線、正反轉、連續改變
        problem=problem,
        device=device,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        wiring={
            "a": a.name,
            "a_pin": a.pin,
            "b": b.name,
            "b_pin": b.pin,
            "counter": counter.name,
            "counter_pins": list(counter.pins),
            "counter_range": [counter.minimum, counter.maximum],
            "ra": ra,
            "rb": rb,
        },
    )


def _problem(args: argparse.Namespace) -> str | None:
    if math.isfinite(args.seconds) and 0 < args.seconds <= 3600:
        return None
    return "--seconds 須大於 0，且不超過 3600"


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), _problem)


if __name__ == "__main__":
    sys.exit(main())
