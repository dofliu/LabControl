"""量測這台電腦即時執行的週期、抖動與逾時次數。只使用模擬裝置，不會輸出到任何硬體。

    python tools/realtime_check.py                      # 三種週期各 5 秒
    python tools/realtime_check.py --period 0.02 --seconds 60

結果隨電腦、作業系統與其他程式的負載改變，只代表量測當時；接上實際的裝置後，每個週期還要
加上通訊的時間。``--latency`` 可以加入假設的通訊時間（每次讀取與寫入各一次）。
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from collections.abc import Sequence
from fractions import Fraction

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.pacing import CycleStats
from labcontrol.engine.realtime import RealTime
from labcontrol.engine.simulation import Simulation
from labcontrol.io.safety import OutputLimit, SafeOutputs
from labcontrol.io.simulated import SimulatedDevice

PERIODS = ("0.02", "0.01", "0.002")


def _model(period: float) -> Model:
    """PID 控制一階系統，讀取與輸出各一個類比通道；受控體在電腦中模擬。"""
    model = Model(load_library())
    source = model.add("labcontrol.sources.sine", "目標")
    pid = model.add("labcontrol.control.pid", "控制器", {"kp": 2.0, "ki": 1.0})
    plant = model.add("labcontrol.continuous.transfer_function", "受控體")
    reader = model.add("labcontrol.hardware.analog_input", "量測", {"period": period})
    writer = model.add("labcontrol.hardware.analog_output", "致動", {"period": period})
    model.connect((source, "y"), (pid, "setpoint"))
    model.connect((plant, "y"), (reader, "u"))
    model.connect((reader, "y"), (pid, "measurement"))
    model.connect((pid, "y"), (writer, "u"))
    model.connect((writer, "y"), (plant, "u"))
    return model


def measure(period: str, seconds: float, latency: float = 0.0) -> CycleStats:
    simulation = Simulation(compile_model(_model(float(Fraction(period)))), period)
    steps = max(1, round(seconds / float(simulation.step)))
    limits = {"AO0": OutputLimit(safe=0.0, rate=math.inf)}
    with SafeOutputs(SimulatedDevice(latency=latency), limits) as outputs:
        realtime = RealTime(outputs)
        outputs.connect(*realtime.inputs(simulation.plan))
        execution = Execution(simulation, steps * simulation.step, realtime=realtime)
        outputs.enable()
        with execution:
            execution.start()
            execution.wait()
        status = execution.status
    if status.error is not None:
        raise status.error
    return status.timing


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value * 1000:.3f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="量測即時執行的週期、抖動與逾時次數")
    parser.add_argument("--period", action="append", help="週期（秒），可重複；最長 0.25")
    parser.add_argument("--seconds", type=float, default=5.0, help="每種週期量測的秒數")
    parser.add_argument("--latency", type=float, default=0.0, help="每次讀寫的通訊時間（秒）")
    args = parser.parse_args(argv)
    print(f"{platform.system()} {platform.release()}、Python {platform.python_version()}")
    print("模擬裝置，不是實機的結果。時間單位：毫秒\n")
    print("| 週期 | 次數 | 平均 | 最短 | 最長 | 抖動 | 平均工作 | 最長工作 | 逾時 | 略過 |")
    print(f"|{'---:|' * 10}")
    for period in args.period or PERIODS:
        s = measure(period, args.seconds, args.latency)
        times = (s.mean_period, s.min_period, s.max_period, s.jitter, s.mean_work, s.max_work)
        cells = [f"{float(Fraction(period)) * 1000:g}", str(s.cycles), *map(_ms, times)]
        print(f"| {' | '.join([*cells, str(s.overruns), str(s.skipped)])} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
