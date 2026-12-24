"""效能基準：固定模型每個主要時間步的耗時，以及耗時與模組數的關係。

    python tools/benchmark.py            # 全部，約半分鐘
    python tools/benchmark.py --profile 控制迴路 rk4   # 列出一種情形耗時最多的函數

模型只由內建模組組成。每種情形重複執行並取最短的時間，因為其他程式只會讓時間變長。
不同電腦的數值不能直接比較；修改引擎前後要在同一台電腦、沒有其他負載時各執行一次。
"""

from __future__ import annotations

import argparse
import cProfile
import platform
import pstats
import sys
from collections.abc import Callable, Sequence
from time import perf_counter

import numpy as np
import scipy

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

SOLVERS = ("euler", "rk4", "rk45", "dop853", "radau")
STEP = "0.01"
SIZES = (5, 11, 32, 101)


def _model(blocks: Sequence[tuple[str, dict]], wires: Sequence[tuple[int, str, int, str]]) -> Model:
    model = Model(load_library())
    ids = [model.add(f"labcontrol.{kind}", f"模組 {i}", p) for i, (kind, p) in enumerate(blocks)]
    for source, output, target, port in wires:
        model.connect((ids[source], output), (ids[target], port))
    return model


def chain(size: int) -> Model:
    """正弦輸入依序通過一階落後，每一級由加減、增益、積分組成；共 ``size`` 個模組。"""
    stages, rest = divmod(size - 2, 3)
    if stages < 1 or rest:
        raise ValueError("模組數須是 3 的倍數加 2，且至少 5")
    blocks: list[tuple[str, dict]] = [("sources.sine", {})]
    wires = []
    for k in range(stages):
        first = 1 + 3 * k
        blocks += [
            ("math.sum", {"signs": "+-"}),
            ("math.gain", {"gain": 2.0}),
            ("continuous.integrator", {}),
        ]
        wires += [
            (first - 1, "y", first, "u1"),
            (first + 2, "y", first, "u2"),
            (first, "y", first + 1, "u"),
            (first + 1, "y", first + 2, "u"),
        ]
    blocks.append(("output.scope", {}))
    wires.append((size - 2, "y", size - 1, "u1"))
    return _model(blocks, wires)


def control_loop() -> Model:
    """連續 PID、飽和與二階受控體；穩態時不飽和。"""
    return _model(
        [
            ("sources.step", {"step_time": 0.1}),
            ("control.pid", {"kp": 4.0, "ki": 3.0, "kd": 0.5}),
            ("nonlinear.saturation", {"lower": -5.0, "upper": 5.0}),
            ("continuous.transfer_function", {"numerator": [2.0], "denominator": [1.0, 3.0, 2.0]}),
            ("output.scope", {"inputs": 2}),
        ],
        [
            (0, "y", 1, "setpoint"),
            (3, "y", 1, "measurement"),
            (1, "y", 2, "u"),
            (2, "y", 3, "u"),
            (2, "y", 4, "u1"),
            (3, "y", 4, "u2"),
        ],
    )


def digital_loop() -> Model:
    """0.05 秒取樣的離散控制器，控制連續受控體。"""
    return _model(
        [
            ("sources.constant", {}),
            ("discrete.zero_order_hold", {"period": 0.05}),
            ("math.sum", {"signs": "+-"}),
            (
                "discrete.transfer_function",
                {"numerator": [0.5, -0.45], "denominator": [1.0, -1.0], "period": 0.05},
            ),
            ("continuous.transfer_function", {}),
            ("output.scope", {"inputs": 2}),
        ],
        [
            (4, "y", 1, "u"),
            (0, "y", 2, "u1"),
            (1, "y", 2, "u2"),
            (2, "y", 3, "u"),
            (3, "y", 4, "u"),
            (3, "y", 5, "u1"),
            (4, "y", 5, "u2"),
        ],
    )


def switching() -> Model:
    """方波驅動一階系統，每 5 個主要時間步有一次跳變，且不在主要時間步上。"""
    return _model(
        [
            ("sources.square", {"period": 0.1, "start_time": 0.003}),
            ("continuous.transfer_function", {}),
            ("output.scope", {}),
        ],
        [(0, "y", 1, "u"), (1, "y", 2, "u1")],
    )


MODELS: dict[str, Callable[[], Model]] = {
    **{f"串接 {n} 個模組": lambda n=n: chain(n) for n in SIZES},
    "控制迴路": control_loop,
    "取樣控制": digital_loop,
    "方波驅動": switching,
}


def measure(build: Callable[[], Model], solver: str, seconds: float, repeats: int = 5) -> float:
    """每個主要時間步的秒數（重複 ``repeats`` 次中最短的），總共約執行 ``seconds`` 秒。"""
    with Simulation(compile_model(build()), STEP, solver) as sim:

        def run(steps: int) -> float:
            sim.start()  # 每次都由時刻 0 開始，計算內容才相同
            begin = perf_counter()
            sim.run(steps * sim.step)
            return (perf_counter() - begin) / steps

        steps = max(50, int(seconds / repeats / run(50)))
        return min(run(steps) for _ in range(repeats))


def profile(build: Callable[[], Model], solver: str, steps: int = 3000) -> None:
    with Simulation(compile_model(build()), STEP, solver) as sim:
        sim.start()
        profiler = cProfile.Profile()
        profiler.runcall(sim.run, steps * sim.step)
    pstats.Stats(profiler, stream=sys.stdout).sort_stats("tottime").print_stats(20)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="量測每個主要時間步的耗時")
    parser.add_argument("--seconds", type=float, default=0.7, help="每種情形量測的秒數")
    parser.add_argument("--profile", nargs=2, metavar=("模型", "求解器"), help="分析一種情形")
    args = parser.parse_args(argv)
    if args.profile:
        name, solver = args.profile
        if name not in MODELS or solver not in SOLVERS:
            parser.error(f"模型：{'、'.join(MODELS)}；求解器：{'、'.join(SOLVERS)}")
        profile(MODELS[name], solver)
        return 0
    print(f"Python {platform.python_version()}、NumPy {np.__version__}、SciPy {scipy.__version__}")
    print(f"主要時間步 {STEP} 秒，單位：微秒／步\n")
    print(f"| 模型 | {' | '.join(SOLVERS)} |")
    print(f"|---|{'---:|' * len(SOLVERS)}")
    for name, build in MODELS.items():
        cells = [f"{measure(build, s, args.seconds) * 1e6:.0f}" for s in SOLVERS]
        print(f"| {name} | {' | '.join(cells)} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
