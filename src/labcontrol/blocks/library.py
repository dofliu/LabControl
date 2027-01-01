"""內建模組清單，以及包含外掛的完整模組庫。"""

from __future__ import annotations

from labcontrol.blocks import (
    actuators,
    continuous,
    control,
    custom,
    discrete,
    electrical,
    encoder,
    fluid,
    hardware,
    imu,
    linkage,
    logic,
    math_ops,
    mechanical,
    motors,
    nonlinear,
    output,
    pendulum,
    pneumatic,
    sensors,
    signal_processing,
    sources,
    thermal,
    transducers,
    transforms,
    transmission,
)
from labcontrol.core.block import Block
from labcontrol.core.registry import BlockRegistry

# 只列可以使用的模組；完成情形見 docs/MODULES.md。
BUILTIN_BLOCKS: tuple[type[Block], ...] = (
    *sources.BLOCKS,
    *math_ops.BLOCKS,
    *transforms.BLOCKS,
    *logic.BLOCKS,
    *continuous.BLOCKS,
    *discrete.BLOCKS,
    *nonlinear.BLOCKS,
    *output.BLOCKS,
    *control.BLOCKS,
    *signal_processing.BLOCKS,
    *actuators.BLOCKS,
    *sensors.BLOCKS,
    *encoder.BLOCKS,
    *imu.BLOCKS,
    *transducers.BLOCKS,
    *mechanical.BLOCKS,
    *transmission.BLOCKS,
    *linkage.BLOCKS,
    *pendulum.BLOCKS,
    *electrical.BLOCKS,
    *motors.BLOCKS,
    *fluid.BLOCKS,
    *pneumatic.BLOCKS,
    *thermal.BLOCKS,
    *custom.BLOCKS,
    *hardware.BLOCKS,
)


def load_library() -> BlockRegistry:
    """建立模組庫。外掛有問題時仍會回傳，原因在 ``problems``；內建模組有問題則直接丟出錯誤。"""
    registry = BlockRegistry()
    registry.register(BUILTIN_BLOCKS)
    registry.load_plugins()
    return registry
