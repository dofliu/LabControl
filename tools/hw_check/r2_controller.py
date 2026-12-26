"""R2 控制器在環：電腦模擬受控體，控制板計算控制器，和純模擬逐步比對。

    python tools/hw_check/r2_controller.py --simulate      # 先練習，不連接任何硬體
    python tools/hw_check/r2_controller.py --port COM3     # 實機

不需要接任何電路，也不會驅動腳位。預設使用 ``examples/motor_on_board.lcmodel``，也可以指定其他
模型與子系統。控制板須先燒錄由同一個模型產生的控制器，步驟與判讀見 ``docs/hw_tests/R2.md``。
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from hw_common import (
    RESULTS,
    Ask,
    Report,
    Stopped,
    ask_details,
    attempt,
    finish,
    milliseconds,
    open_board,
    run_program,
    run_to_end,
)

from labcontrol.apps.checking import prepare
from labcontrol.apps.controller_code import ControllerCode
from labcontrol.apps.lockstep import Lockstep
from labcontrol.blocks.library import load_library
from labcontrol.core.hierarchy import SEPARATOR, Subsystem, expand, trace
from labcontrol.core.model import Model, PortRef
from labcontrol.core.modelfile import SimulationSettings, load_model
from labcontrol.core.signals import SignalKind
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation
from labcontrol.io.client import Client
from labcontrol.io.device import ChannelSpec, Device, Fallback, Reading
from labcontrol.io.protocol import ControllerInfo
from labcontrol.io.simulated_firmware import Loopback, SimulatedFirmware

MODEL = Path(__file__).resolve().parents[2] / "examples" / "motor_on_board.lcmodel"

TOLERANCE = 1e-4
"""和純模擬的容許誤差，以每個數值在純模擬中的最大絕對值為 1。

控制板使用單精度，每次計算約有 1e-7 的相對誤差，會在控制器與受控體中累積。"""
FLOOR = 1e-6
"""容許誤差的下限，用於一直接近 0 的數值。"""
REPEAT = 7
"""鎖步執行時，每幾步重送一次相同的要求。"""

Row = tuple[tuple[float, ...], tuple[float, ...]]
"""一個取樣時刻，控制器的全部輸入與輸出。"""


# --- 模擬的控制板 ---


class EngineController:
    """以模擬引擎計算子系統，代替燒錄在控制板的程式；傳送的數值仍是單精度。

    不使用產生的 C++ 程式，因此只能用來練習，不能代替實機的結果。
    """

    def __init__(self, model: Model, code: ControllerCode) -> None:
        self.info = ControllerInfo(
            sum(p.size for p in code.inputs), sum(p.size for p in code.outputs), code.id
        )
        self._code = code
        outer = Model(model.registry)
        system = outer.add_subsystem(model.find(code.path).inner, "控制器")
        self._sources = []
        for port in code.inputs:
            zeros = np.zeros(port.shape).tolist()
            source = outer.add("labcontrol.sources.constant", None, {"value": zeros})
            self._sources.append(source)
            if port.kind is SignalKind.BOOLEAN:
                zero = outer.add("labcontrol.sources.constant", None, {"value": 0.0})
                test = outer.add("labcontrol.logic.compare", None, {"operator": "!="})
                outer.connect((source, "y"), (test, "u1"))
                outer.connect((zero, "y"), (test, "u2"))
                source = test
            outer.connect((source, "y"), (system, port.port))
        self._plan = compile_model(outer)
        _, self._outputs = _positions(outer, self._plan, system, code)
        self._simulation: Simulation | None = None

    def reset(self) -> None:
        self._simulation = None

    def step(self, inputs: Sequence[float]) -> list[float]:
        if self._simulation is None:
            self._simulation = Simulation(self._plan, self._code.period, "euler")
            self._simulation.start()
        else:
            self._simulation.advance()
        for source, port in zip(self._sources, self._code.inputs, strict=True):
            values = np.reshape(inputs[port.offset : port.offset + port.size], port.shape)
            self._simulation.tune(source, {"value": values.tolist()})
        return list(_flat(self._simulation.signals, self._outputs))


class SimulatedBoard(Device):
    """不經過序列埠的控制板：使用模擬的韌體與相同的通訊協定。"""

    simulated = True

    def __init__(self, controller: EngineController) -> None:
        super().__init__("模擬裝置", ())
        self._link = Loopback(SimulatedFirmware(controller=controller))

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        self._client = Client(self._link, timeout=self.timeout)
        self._client.open()

    def _controller(self) -> ControllerInfo | None:
        return self._client.controller()

    def _reset_controller(self, id: int) -> None:
        self._client.reset_controller(id)

    def _step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        return self._client.step_controller(number, inputs, outputs)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        raise NotImplementedError  # 沒有通道

    def _write(self, values: Any) -> None:
        raise NotImplementedError

    def _close(self) -> None:
        pass


# --- 記錄與比對 ---


class Recorder:
    """轉交給控制板，並記下每一步的輸入、輸出與回應時間。

    ``repeat`` 大於 0 時，每隔幾步以相同的內容重送一次，並記下結果不同的步數。
    """

    def __init__(self, device: Device, repeat: int = 0) -> None:
        self._device = device
        self._repeat = repeat
        self.rows: list[Row] = []
        self.seconds: list[float] = []
        self.repeated = 0
        self.changed: list[int] = []
        self.controller = device.controller
        self.reset_controller = device.reset_controller

    def step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        begun = time.perf_counter()
        results = self._device.step_controller(number, inputs, outputs)
        self.seconds.append(time.perf_counter() - begun)
        self.rows.append((tuple(inputs), results))
        if self._repeat and number % self._repeat == self._repeat - 1:
            self.repeated += 1
            if self._device.step_controller(number, inputs, outputs) != results:
                self.changed.append(number)
        return results


def _positions(
    model: Model, plan: Any, path: str, code: ControllerCode
) -> tuple[list[int], list[int]]:
    """子系統的每個輸入與輸出，是 ``plan`` 的第幾個訊號。"""
    tree = expand(model)
    position = {signal.ref: i for i, signal in enumerate(plan.signals)}
    return (
        [position[trace(tree, PortRef(path, p.port))] for p in code.inputs],
        [position[trace(tree, PortRef(f"{path}{SEPARATOR}{p.port}", "u"))] for p in code.outputs],
    )


def _flat(signals: Sequence[Any], positions: Sequence[int]) -> tuple[float, ...]:
    return tuple(float(x) for i in positions for x in np.ravel(signals[i]))


def reference(model: Model, settings: SimulationSettings, code: ControllerCode) -> list[Row]:
    """不使用控制板的純模擬，每個取樣時刻控制器的輸入與輸出。"""
    plan = compile_model(model)
    inputs, outputs = _positions(model, plan, code.path, code)
    rows = []
    with prepare(model, settings, plan) as simulation:
        every = round(code.period / simulation.step)
        steps = simulation.steps_until(settings.stop_time)
        simulation.start()
        for k in range(steps + 1):
            if k % every == 0:
                signals = simulation.signals
                rows.append((_flat(signals, inputs), _flat(signals, outputs)))
            if k < steps:
                simulation.advance()
    return rows


def _labels(code: ControllerCode) -> list[str]:
    return [
        f"{what}「{port.label}」" + (f"第 {n + 1} 個元素" if port.size > 1 else "")
        for what, ports in (("輸入", code.inputs), ("輸出", code.outputs))
        for port in ports
        for n in range(port.size)
    ]


def _table(rows: Sequence[Row]) -> np.ndarray:
    return np.array([[*inputs, *outputs] for inputs, outputs in rows])


# --- 檢查 ---


@dataclasses.dataclass
class Session:
    """已經連線的控制板與要比對的模型。"""

    model: Model
    settings: SimulationSettings
    lockstep: Lockstep
    expected: np.ndarray
    device: Device
    report: Report

    def simulation(self) -> Simulation:
        return prepare(self.model, self.settings, self.lockstep.plan)

    def record(self, repeat: int = 0) -> Recorder:
        recorder = Recorder(self.device, repeat)
        self.lockstep.controller.device = recorder
        return recorder


def check_program(test: Session) -> bool:
    """控制板上的程式須由目前的模型產生。"""
    info, expected = test.device.controller(), test.lockstep.code.id
    found = "沒有控制器程式" if info is None else f"識別碼 {info.id:08x}"
    return test.report.add(
        "控制板上是同一個控制器",
        info is not None and info.id == expected,
        f"控制板：{found}；模型：識別碼 {expected:08x}",
        found=None if info is None else f"{info.id:08x}",
        expected=f"{expected:08x}",
    )


def check_lockstep(test: Session) -> list[Row]:
    """每一步的輸入與輸出都和純模擬接近；期間重送的要求不可重算。傳回控制板的結果。"""
    code = test.lockstep.code
    recorder = test.record(REPEAT)
    with test.simulation() as simulation:
        simulation.run(test.settings.stop_time)
    expected = test.expected
    actual = _table(recorder.rows)
    same_size = actual.shape == expected.shape
    allowed = np.maximum(TOLERANCE * np.abs(expected).max(axis=0), FLOOR)
    detail = f"算了 {len(actual)} 步，純模擬是 {len(expected)} 步"
    data: dict[str, Any] = {}
    passed = False
    if same_size:
        errors = np.abs(actual - expected)
        ratio = errors / allowed
        step, column = np.unravel_index(ratio.argmax(), ratio.shape)
        passed = bool((ratio <= 1).all())
        detail = (
            f"{len(actual)} 步，相差最多的是第 {step} 步的{_labels(code)[column]}："
            f"{errors[step, column]:.2g}，容許 {allowed[column]:.2g}"
        )
        data = {"largest_errors": errors.max(axis=0).tolist()}
    test.report.add(
        "鎖步：控制器的輸入與輸出和純模擬相同",
        passed,
        detail,
        columns=_labels(code),
        **data,
        tolerance=allowed.tolist(),
        retries=test.lockstep.retries,
        expected=expected.tolist(),
        actual=actual.tolist(),
    )
    test.report.add(
        "重送相同的步數時不重算",
        recorder.repeated > 0 and not recorder.changed,
        f"重送 {recorder.repeated} 次，{len(recorder.changed)} 次的結果不同",
        repeated=recorder.repeated,
        changed=recorder.changed,
    )
    return recorder.rows


def check_realtime(test: Session, before: list[Row]) -> bool:
    """配合實際時間再執行一次。結果須和鎖步完全相同，因此也確認重設會回到開始的狀態。"""
    recorder = test.record()
    execution = Execution(
        test.simulation(), test.settings.stop_time, realtime=test.lockstep.realtime()
    )
    t = run_to_end(execution).timing
    same = sum(a == b for a, b in zip(recorder.rows, before, strict=False))
    wrong = max(len(recorder.rows), len(before)) - same
    ms = milliseconds
    mean, longest = test.lockstep.response
    return test.report.add(
        "即時：結果和鎖步完全相同",
        wrong == 0 and same > 0,
        f"{wrong} 步不同；週期設定 {ms(t.period)}，實際平均 {ms(t.mean_period)}、"
        f"最長 {ms(t.max_period)}、抖動 {ms(t.jitter)}，控制板的回應平均 {ms(mean)}、"
        f"最長 {ms(longest)} 毫秒；逾時 {t.overruns} 次、略過 {t.skipped} 個週期",
        steps=len(recorder.rows),
        different=wrong,
        **dataclasses.asdict(t),
        retries=test.lockstep.retries,
        mean_response=mean,
        max_response=longest,
        responses=recorder.seconds,
    )


def run(test: Session) -> None:
    """依序檢查。控制器不同時不繼續，因為之後的結果沒有意義。"""
    if not check_program(test):
        print(
            "由目前的模型重新產生控制器程式，和韌體一起燒錄後再測試；步驟見 docs/hw_tests/R2.md"
        )
        return
    rows = check_lockstep(test)
    seconds = float(Fraction(test.settings.stop_time))
    print(f"接下來配合實際時間執行，約需 {seconds:.0f} 秒。", flush=True)
    check_realtime(test, rows)


# --- 模型與引數 ---


def _subsystem(model: Model, name: str | None) -> str:
    """名稱對應的子系統路徑；省略名稱時，最外層只有一個子系統才能決定。"""
    systems = {n: path for path, n, node in model.walk() if isinstance(node.block, Subsystem)}
    if name is None:
        outer = [node.id for node in model.nodes if isinstance(node.block, Subsystem)]
        if len(outer) == 1:
            return outer[0]
    elif name in systems:
        return systems[name]
    known = "、".join(f"「{n}」" for n in systems) or "（沒有）"
    problem = "以 --controller 指定控制器" if name is None else f"模型中沒有子系統「{name}」"
    raise Stopped(f"{problem}；可以使用的子系統：{known}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R2 控制器在環的測試")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--port", help="控制板的連接埠，例如 COM3 或 /dev/ttyACM0")
    where.add_argument("--simulate", action="store_true", help="使用模擬的控制板練習")
    parser.add_argument(
        "--model", type=Path, default=MODEL, metavar="模型檔", help=f"預設是 {MODEL.name}"
    )
    parser.add_argument(
        "--controller", metavar="子系統", help="由控制板計算的子系統；只有一個時可以省略"
    )
    parser.add_argument("--stop-time", metavar="秒", help="模擬的長度；預設使用模型檔的設定")
    parser.add_argument("--output", type=Path, metavar="檔案", help="結果檔；使用模擬時預設不存檔")
    return parser


def _test(args: argparse.Namespace, ask: Ask) -> int:
    opened = load_model(args.model, load_library())
    model, settings = opened.model, opened.settings
    if args.stop_time is not None:
        settings = dataclasses.replace(settings, stop_time=args.stop_time)
    if model.pending_code:
        raise Stopped("模型含有自訂程式碼，這個測試不執行；改用只有內建模組的模型")
    lockstep = Lockstep(model, _subsystem(model, args.controller))
    code = lockstep.code
    # 連線之前先確認模型與模擬的設定可以使用，包含即時執行。
    Execution(
        prepare(model, settings, lockstep.plan), settings.stop_time, realtime=lockstep.realtime()
    ).stop()
    expected = _table(reference(model, settings, code))

    device = SimulatedBoard(EngineController(model, code)) if args.simulate else None
    if device is None:
        device = open_board(args.port)
    print(f"\n裝置：{device.name}（{device.verification_label()}）")
    print(
        f"模型：{args.model.name}，控制器「{code.name}」，識別碼 {code.id:08x}，"
        f"取樣週期 {milliseconds(float(code.period))} 毫秒"
    )
    details = ("", "")
    if args.simulate:
        print("\n以下是實機的步驟；模擬的控制板直接按 Enter 繼續。")
    else:
        details = ask_details(ask)
    print("\n不需要接任何電路。控制板上若接有電路，先拔除 USB 再移除。這個測試不驅動腳位。")
    ask("準備好後按 Enter 連線，按 Ctrl+C 取消：")

    started = datetime.now().astimezone()
    report = Report()

    def check() -> None:
        with device.connect():
            run(Session(model, settings, lockstep, expected, device, report))

    problem = attempt(check)
    return finish(
        "R2",
        report,
        expected=4,
        problem=problem,
        device=device,
        details=details,
        started=started,
        path=args.output,
        folder=RESULTS,
        controller={
            "model": args.model.name,
            "subsystem": code.name,
            "id": f"{code.id:08x}",
            "period": float(code.period),
            "memory": code.memory,
        },
        simulation={
            "solver": settings.solver,
            "step": str(settings.step),
            "stop_time": str(settings.stop_time),
        },
    )


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    return run_program(_parser(), argv, lambda args: _test(args, ask), lambda args: None)


if __name__ == "__main__":
    sys.exit(main())
