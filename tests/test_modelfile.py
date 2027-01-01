"""模型檔的存檔與載入。模擬結果逐點完全相同；舊檔測試資料在 ``data/models``。"""

import json
import math
import os
import random
import re
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from labcontrol import __version__
from labcontrol.blocks.library import BUILTIN_BLOCKS, load_library
from labcontrol.core import modelfile
from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model, ModelError, Severity
from labcontrol.core.modelfile import (
    ModelFileError,
    SimulationSettings,
    dump_model,
    load_model,
    parse_model,
    save_model,
)
from labcontrol.core.registry import BlockRegistry, UnknownBlockError
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.recording import RecordingLimitWarning
from labcontrol.engine.simulation import Simulation

DATA = Path(__file__).parent / "data" / "models"
LIBRARY = load_library()
BUILTIN = {cls.spec.type_id: cls.spec for cls in BUILTIN_BLOCKS}

# 每個內建模組的每個參數，至少有一項使用預設以外的值（由 test_cases_cover_every_parameter 檢查）。
CASES = [
    ("sources.constant", {"value": [[1, 2.5], [1 / 3, -4]]}),
    ("sources.step", {"step_time": Quantity(370, "ms"), "initial_value": 0.1, "final_value": 3}),
    ("sources.ramp", {"start_time": 0.25, "slope": -1.7, "initial_value": 2}),
    (
        "sources.sine",
        {"amplitude": 2, "frequency": 3.3, "phase": Quantity(30, "deg"), "bias": 1e-9},
    ),
    ("sources.square", {"amplitude": 0.7, "period": 0.31, "start_time": 0.05, "bias": -1}),
    (
        "sources.pulse",
        {
            "low": -1,
            "high": 2,
            "period": 0.3,
            "duty": Quantity(20, "%"),
            "start_time": 0.1,
            "count": 2,
        },
    ),
    ("sources.clock", {}),
    *(
        (
            "sources.noise",
            {
                "mean": Quantity(20, "mV"),
                "noise": kind,
                "std": Quantity(3, "mV"),
                "density": Quantity(0.4, "mV/Hz**0.5"),
                "distribution": "uniform",
                "seed": 7,
                "period": 0.05,
                "offset": 0.01,
            },
        )
        for kind in ("std", "density")
    ),
    ("math.sum", {"signs": "+--"}),
    ("math.product", {"operations": "*/"}),
    ("math.gain", {"gain": np.array([0.1, -2.0, 1 / 3])}),
    ("math.abs", {}),
    ("math.minmax", {"function": "min", "inputs": 3}),
    ("math.function", {"function": "atan2"}),
    ("math.rotation", {"direction": "to_rotating", "multiple": 1.7}),
    ("math.abc_to_dq", {"multiple": 4}),
    ("math.dq_to_abc", {"multiple": -3}),
    ("logic.compare", {"operator": "<="}),
    ("logic.logic", {"operator": "xor", "inputs": 3}),
    ("logic.switch", {"kind": "boolean"}),
    ("logic.merge", {"inputs": 3, "kind": "boolean"}),
    ("logic.split", {"sizes": (1, 2)}),
    ("logic.split", {"kind": "boolean"}),
    (
        "continuous.integrator",
        {"initial_value": [0.1, -0.2], "limit": "both", "lower": -0.3, "upper": 0.35},
    ),
    ("continuous.transfer_function", {"numerator": [1, 2], "denominator": [1, 0.7, 9]}),
    (
        "continuous.state_space",
        {
            "a": [[0, 1], [-9, -0.6]],
            "b": [[0], [1]],
            "c": np.eye(2),
            "d": [[0], [0.5]],
            "initial_state": [0.3, 0],
        },
    ),
    ("discrete.unit_delay", {"initial_value": 0.4, "period": 0.2, "offset": 0.05}),
    ("discrete.unit_delay", {"kind": "boolean", "initial_value": 1}),
    ("discrete.zero_order_hold", {"period": Quantity(150, "ms"), "offset": 0.05}),
    ("discrete.zero_order_hold", {"kind": "boolean"}),
    (
        "discrete.transfer_function",
        {"numerator": [0.3, 0.1], "denominator": [1, -1.2, 0.5], "period": 0.05, "offset": 0.01},
    ),
    (
        "discrete.state_space",
        {
            "a": [[0.5, 0.2], [-0.1, 1 / 3]],
            "b": [[1, 0], [0.3, 1]],
            "c": [0.7, -1],
            "d": [[0, 0.1]],
            "initial_state": [0.3, -1],
            "period": 0.05,
            "offset": 0.01,
        },
    ),
    ("nonlinear.saturation", {"limit": "upper", "lower": -0.2, "upper": 0.6}),
    ("nonlinear.dead_zone", {"lower": -0.7, "upper": 0.1}),
    (
        "nonlinear.hysteresis",
        {"lower": -0.8, "upper": 0.9, "low_output": 5, "high_output": -5, "initial": "high"},
    ),
    ("output.scope", {"inputs": 2, "every": 3, "limit": 20, "keep": "first"}),
    ("output.terminator", {}),
    ("output.to_workspace", {"variable": "溫度", "every": 2, "limit": 30, "keep": "first"}),
    (
        "control.pid",
        {
            "kp": 1.7,
            "ki": 2.5,
            "kd": 0.08,
            "filter_time": Quantity(40, "ms"),
            "derivative_on": "measurement",
            "initial_integral": 0.2,
            "limit": "both",
            "lower": -0.9,
            "upper": 1.4,
            "anti_windup": "back_calculation",
            "tracking_time": 0.3,
            "manual_start": "direct",
        },
    ),
    ("control.pid", {"ki": 3, "kd": 0.05, "limit": "upper", "timing": "discrete", "period": 0.05}),
    (
        "control.state_feedback",
        {
            "gain": [[1, 1 / 3], [0.2, -1]],
            "command": "integral",
            "integral_gain": [[2, 0], [0.5, 1]],
            "initial_integral": [0.1, 0],
            "limit": "both",
            "lower": [-0.5, -0.8],
            "upper": 0.7,
            "timing": "discrete",
            "period": 0.05,
        },
    ),
    ("control.state_feedback", {"gain": [2, 0.3], "reference_gain": 1.7}),
    ("control.state_feedback", {"command": "integral", "limit": "upper", "upper": 0.4}),
    (
        "control.state_estimator",
        {
            "a": [[1, 0.05], [0, 0.9]],
            "b": [0, 0.05],
            "c": [1, 0],
            "d": 0.1,
            "initial_state": [0.2, 0],
            "gain": [0.3, 0.7],
            "timing": "discrete",
            "period": 0.05,
        },
    ),
    ("control.state_estimator", {"current": False, "gain": 1 / 3}),
    (
        "signal.filter",
        {
            "band": "bandstop",
            "family": "chebyshev",
            "order": 3,
            "cutoff": Quantity(500, "mHz"),
            "upper": 1.7,
            "ripple": 0.5,
            "initial": "zero",
            "period": 0.05,
            "offset": 0.01,
        },
    ),
    (
        "signal.sections",
        {
            "sections": [[0.1, 0.2, 0.1, 1, -1.1, 0.5], [1, 1 / 3, 0, 2, -0.6, 0]],
            "initial": "zero",
            "period": 0.05,
            "offset": 0.01,
        },
    ),
    (
        "signal.fir",
        {"coefficients": [0.1, 1 / 3, -2], "initial": "zero", "period": 0.05, "offset": 0.01},
    ),
    ("signal.moving_average", {"count": 4, "period": 0.05, "offset": 0.01}),
    ("signal.rms", {"count": 7, "remove_mean": True, "period": 0.05, "offset": 0.01}),
    ("signal.peak", {"count": 3, "kind": "peak_to_peak", "period": 0.05, "offset": 0.01}),
    (
        "actuators.position_servo",
        {
            "pulse_low": Quantity(200, "ms"),
            "angle_low": Quantity(80, "deg"),
            "pulse_high": 1.1,
            "angle_high": -1 / 3,
            "lower": -0.9,
            "upper": 1.2,
            "max_speed": Quantity(100, "deg/s"),
            "dead_band": 0.1,
            "period": 0.05,
            "offset": 0.01,
            "initial_angle": 0.2,
            "signs": "-+",
            "stall_torque": Quantity(20, "kgf*cm"),
        },
    ),
    *(
        (
            "sensors.characteristics",
            {
                "gain_error": Quantity(-2, "%"),
                "bias": 1 / 30,
                "noise": kind,
                "std": 0.03,
                "density": 0.01,
                "seed": 11,
                "delay": Quantity(100, "ms"),
                "resolution": 0.07,
                "origin": 0.2,
                "limit": limit,
                "lower": -0.7,
                "upper": 0.9,
                "period": 0.05,
                "offset": 0.01,
            },
        )
        for kind, limit in (("std", "both"), ("density", "upper"))
    ),
    *(
        (
            "sensors.encoder",
            {
                "pulses": 30,
                "decoding": "2",
                "reversed": True,
                "range": kind,
                "bits": 9,
                "reference": "zero",
                "zero": Quantity(20, "deg"),
                "period": 0.05,
                "offset": 0.01,
            },
        )
        for kind in ("unsigned", "turn")
    ),
    (
        "sensors.encoder_reading",
        {
            "pulses": 3,
            "decoding": "1",
            "reversed": True,
            "range": "turn",
            "bits": 8,
            "zero": Quantity(20, "deg"),
            "span": 4,
            "period": 0.05,
            "offset": 0.01,
        },
    ),
    (
        "sensors.imu",
        {
            "x": Quantity(12, "cm"),
            "y": -0.3,
            "mounting": Quantity(-7, "deg"),
            "direction": "cw",
            "gravity": 9.79,
        },
    ),
    *(
        (
            f"sensors.{name}",
            {
                "low": Quantity(-30, "mbar"),
                "high": Quantity(50, "mbar"),
                "signal": signal,
                "voltage_low": Quantity(-900, "mV"),
                "voltage_high": 1.1,
                "current_low": -0.7,
                "current_high": Quantity(900, "mA"),
                "under": Quantity(1.25, "%"),
                "over": 0.03125,
            },
        )
        for name in ("transmitter", "analog_scaling")
        for signal in ("voltage", "current")
    ),
    (
        "sensors.load_cell",
        {
            "capacity": Quantity(0.2, "kgf"),
            "sensitivity": Quantity(-1.7, "mV/V"),
            "zero": Quantity(0.03, "mV/V"),
            "excitation": 3.3,
            "gain": 128,
            "reference": Quantity(150, "mV"),
            "lower": 0.05,
            "upper": 0.4,
        },
    ),
    *(
        (
            f"sensors.{name}",
            {
                "element": element,
                "resistance": Quantity(4.7, "kohm"),
                "reference_temperature": Quantity(20, "degC"),
                "beta": 3435,
                "a": 1.2e-3,
                "b": 2.2e-4,
                "c": 1e-7,
                "series": Quantity(3.3, "kohm"),
                "supply": 3.3,
                "position": "supply",
                "lower": Quantity(-10, "degC"),
                "upper": Quantity(90, "degC"),
            },
        )
        for name in ("resistance_thermometer", "thermometer_reading")
        for element in ("beta", "steinhart", "platinum")
    ),
    (
        "mechanical.mass",
        {
            "mass": Quantity(700, "g"),
            "signs": "-+",
            "incline": Quantity(35, "deg"),
            "gravity": 9.79,
            "initial_position": Quantity(-20, "cm"),
            "initial_speed": 1 / 3,
            "acceleration": True,
            "viscous": 0.35,
            "static": 0.43,
            "kinetic": 0.29,
            "preload": Quantity(0.6, "N"),
            "outside": True,
        },
    ),
    (
        "mechanical.inertia",
        {
            "inertia": Quantity(3000, "kg*cm**2"),
            "signs": "--+",
            "initial_angle": Quantity(50, "deg"),
            "initial_speed": Quantity(-20, "rpm"),
            "acceleration": True,
            "viscous": 0.07,
            "static": Quantity(60, "N*cm"),
            "kinetic": 0.45,
            "outside": True,
        },
    ),
    ("mechanical.spring", {"stiffness": Quantity(1.7, "N/mm"), "rest": Quantity(-35, "mm")}),
    (
        "mechanical.torsion_spring",
        {"stiffness": Quantity(230, "N*cm/rad"), "rest": Quantity(-8, "deg")},
    ),
    ("mechanical.damper", {"damping": Quantity(4.3, "N*s/m")}),
    ("mechanical.rotary_damper", {"damping": Quantity(70, "N*mm*s/rad")}),
    (
        "mechanical.stop",
        {
            "limit": "upper",
            "lower": Quantity(-70, "cm"),
            "upper": Quantity(45, "cm"),
            "stiffness": Quantity(3, "N/mm"),
            "damping": 6.5,
            "between": True,
        },
    ),
    (
        "mechanical.angle_stop",
        {
            "limit": "lower",
            "lower": Quantity(-25, "deg"),
            "upper": Quantity(50, "deg"),
            "stiffness": 340,
            "damping": Quantity(0.7, "N*m*s/rad"),
            "between": True,
        },
    ),
    (
        "mechanical.gear",
        {
            "ratio": 1 / 3,
            "reversed": True,
            "load": Quantity(900, "g*cm**2"),
            "efficiency": Quantity(93, "%"),
        },
    ),
    (
        "mechanical.belt",
        {
            "driver": Quantity(16, "mm"),
            "driven": Quantity(4.7, "cm"),
            "reversed": True,
            "load": 0.013,
            "efficiency": 0.97,
        },
    ),
    (
        "mechanical.rack",
        {
            "diameter": Quantity(12.7, "mm"),
            "reversed": True,
            "load": Quantity(350, "g"),
            "efficiency": 0.91,
        },
    ),
    (
        "mechanical.screw",
        {
            "lead": Quantity(8, "mm"),
            "reversed": True,
            "load": 2.3,
            "efficiency": 1 / 3,
        },
    ),
    (
        "mechanical.slider_crank",
        {
            "crank": Quantity(31, "mm"),
            "rod": Quantity(9.7, "cm"),
            "offset": Quantity(-7, "mm"),
            "zero": "near",
            "load": Quantity(350, "g"),
            "friction": 1 / 3,
        },
    ),
    (
        "mechanical.pendulum",
        {
            "mass": Quantity(350, "g"),
            "length": Quantity(41, "cm"),
            "inertia": 0.0017,
            "zero": "up",
            "gravity": 9.79,
            "signs": "-+",
            "initial_angle": Quantity(200, "deg"),
            "initial_speed": Quantity(-7, "rpm"),
            "acceleration": True,
            "viscous": 0.013,
            "static": 0.21,
            "kinetic": Quantity(12, "N*cm"),
            "outside": True,
        },
    ),
    (
        "mechanical.cart_pendulum",
        {
            "mass": 1 / 3,
            "bob": Quantity(350, "g"),
            "length": Quantity(41, "cm"),
            "inertia": 0.0017,
            "zero": "up",
            "gravity": 9.79,
            "signs": "-+",
            "torques": "+-",
            "initial_position": Quantity(-12, "mm"),
            "initial_speed": 0.23,
            "initial_angle": Quantity(200, "deg"),
            "initial_angular_speed": Quantity(-7, "rpm"),
            "acceleration": True,
            "viscous": 0.17,
            "static": 0.43,
            "kinetic": 0.29,
            "pivot": 0.013,
            "outside": True,
        },
    ),
    ("electrical.resistor", {"resistance": Quantity(4.7, "kohm"), "heat": True}),
    (
        "electrical.inductor",
        {"inductance": Quantity(470, "uH"), "initial_current": Quantity(-70, "mA")},
    ),
    (
        "electrical.series_rl",
        {
            "resistance": 1 / 3,
            "inductance": Quantity(2.2, "mH"),
            "initial_current": 0.07,
            "heat": True,
        },
    ),
    (
        "electrical.capacitor",
        {"capacitance": Quantity(33, "uF"), "signs": "-+", "initial_voltage": 1 / 7},
    ),
    (
        "electrical.source",
        {
            "voltage": Quantity(48, "V"),
            "resistance": Quantity(70, "mohm"),
            "signs": "+-",
            "external": True,
        },
    ),
    (
        "electrical.h_bridge",
        {"resistance": Quantity(130, "mohm"), "maximum": Quantity(95, "%"), "heat": True},
    ),
    (
        "motors.dc_motor",
        {
            "resistance": 1 / 3,
            "inductance": Quantity(70, "mH"),
            "constant": Quantity(7, "V/krpm"),
            "inertia": Quantity(90000, "g*cm**2"),
            "signs": "-+",
            "initial_angle": Quantity(-70, "deg"),
            "initial_speed": Quantity(11, "rpm"),
            "initial_current": Quantity(-70, "mA"),
            "acceleration": True,
            "viscous": 0.013,
            "static": 0.21,
            "kinetic": Quantity(12, "N*cm"),
            "outside": True,
            "heat": True,
        },
    ),
    (
        "motors.stepper",
        {
            "step_angle": Quantity(0.9, "deg"),
            "microsteps": 16,
            "holding": Quantity(44, "N*cm"),
            "inertia": Quantity(68, "g*cm**2"),
            "signs": "-+",
            "initial_angle": Quantity(-70, "deg"),
            "initial_speed": Quantity(11, "rpm"),
            "acceleration": True,
            "viscous": 0.0013,
            "static": 0.21,
            "kinetic": Quantity(12, "N*cm"),
            "outside": True,
            "torque": True,
        },
    ),
    (
        "motors.stepper_winding",
        {
            "step_angle": Quantity(0.9, "deg"),
            "resistance": Quantity(330, "mohm"),
            "inductance": Quantity(70, "mH"),
            "constant": 0.31,
            "inertia": Quantity(90000, "g*cm**2"),
            "signs": "-+",
            "initial_angle": Quantity(-70, "deg"),
            "initial_speed": Quantity(11, "rpm"),
            "initial_ia": Quantity(-70, "mA"),
            "initial_ib": 0.3,
            "acceleration": True,
            "viscous": 0.013,
            "static": 0.21,
            "kinetic": Quantity(12, "N*cm"),
            "outside": True,
            "heat": True,
            "torque": True,
        },
    ),
    (
        "motors.stepper_driver",
        {
            "microsteps": 8,
            "peak": Quantity(700, "mA"),
            "gain": 7.7,
            "resistance": Quantity(330, "mohm"),
        },
    ),
    (
        "motors.pmsm",
        {
            "resistance": Quantity(330, "mohm"),
            "ld": Quantity(70, "mH"),
            "lq": Quantity(90, "mH"),
            "flux": Quantity(7, "V/krpm"),
            "pole_pairs": 5,
            "inertia": Quantity(90000, "g*cm**2"),
            "signs": "-+",
            "initial_angle": Quantity(-70, "deg"),
            "initial_speed": Quantity(11, "rpm"),
            "initial_id": Quantity(-70, "mA"),
            "initial_iq": 0.3,
            "acceleration": True,
            "viscous": 0.013,
            "static": 0.21,
            "kinetic": Quantity(12, "N*cm"),
            "outside": True,
            "heat": True,
            "torque": True,
        },
    ),
    (
        "fluid.tank",
        {
            "area": Quantity(300, "cm**2"),
            "height": Quantity(77, "cm"),
            "signs": "-+",
            "initial_level": 0.3,
            "density": 1025.0,
            "gravity": 9.79,
        },
    ),
    (
        "fluid.pipe",
        {
            "length": 7.7,
            "diameter": Quantity(13, "mm"),
            "roughness": Quantity(70, "um"),
            "rise": Quantity(-11, "cm"),
            "density": 870.0,
            "viscosity": Quantity(3.3, "mPa*s"),
            "gravity": 9.79,
            "reynolds": True,
        },
    ),
    (
        "fluid.valve",
        {
            "sizing": "kv",
            "area": Quantity(70, "mm**2"),
            "discharge": Quantity(62, "%"),
            "kv": 3.3,
            "density": 870.0,
            "transition": Quantity(0.3, "mbar"),
        },
    ),
    (
        "fluid.pump",
        {
            "drive": "speed",
            "rated_voltage": 24.0,
            "rated_speed": Quantity(2900, "rpm"),
            "max_head": 7.7,
            "max_flow": Quantity(33, "L/min"),
            "half_head": Quantity(66, "%"),
            "line_loss": Quantity(70, "cm"),
            "rise": Quantity(110, "cm"),
            "check_valve": True,
            "density": 870.0,
            "gravity": 9.79,
            "transition": Quantity(0.3, "mbar"),
            "torque": True,
            "shutoff_power": Quantity(0.011, "kW"),
            "full_power": 21.0,
        },
    ),
    (
        "pneumatic.cylinder",
        {
            "bore": Quantity(40, "mm"),
            "rod": Quantity(16, "mm"),
            "stroke": 4,
            "retracted": -2.0,
            "dead1": Quantity(12, "mL"),
            "dead2": 2e-5,
            "signs1": "+-",
            "signs2": "-+",
            "initial_pressure1": Quantity(5, "bar"),
            "initial_pressure2": 3e5,
            "exponent": 1.2,
            "temperature": Quantity(35, "degC"),
            "atmosphere": Quantity(1, "bar"),
        },
    ),
    *(
        (
            f"pneumatic.{kind}",
            {
                "sizing": sizing,
                "conductance": Quantity(2.3, "dm**3/(s*bar)"),
                "critical": 0.42,
                "area": Quantity(7, "mm**2"),
                "discharge": 0.7,
                "temperature": Quantity(35, "degC"),
                "transition": Quantity(5, "mbar"),
                **more,
            },
        )
        for kind, more in (
            ("valve", {}),
            ("directional_valve", {"exhaust": 0.4, "atmosphere": Quantity(1, "bar")}),
        )
        for sizing in ("conductance", "area")
    ),
    *(
        (
            "thermal.capacity",
            {
                "sizing": sizing,
                "capacity": Quantity(0.7, "kJ/K"),
                "mass": Quantity(330, "g"),
                "specific_heat": Quantity(0.46, "J/(g*K)"),
                "signs": "-+",
                "initial_temperature": Quantity(35, "degC"),
            },
        )
        for sizing in ("total", "mass")
    ),
    *(
        (
            "thermal.resistance",
            {
                "sizing": sizing,
                "resistance": Quantity(2.3, "delta_degC/W"),
                "thickness": Quantity(3, "mm"),
                "area": Quantity(70, "cm**2"),
                "conductivity": 0.17,
            },
        )
        for sizing in ("total", "plate")
    ),
    *(
        (
            "thermal.convection",
            {
                "coefficient": 7.7,
                "area": Quantity(70, "cm**2"),
                "emissivity": 0.87,
                "external": external,
            },
        )
        for external in (False, True)
    ),
    *(
        (
            "thermal.heater",
            {
                "mode": mode,
                "rated_power": Quantity(0.3, "kW"),
                "rated_voltage": Quantity(110, "V"),
            },
        )
        for mode in ("ratio", "voltage")
    ),
    (
        "custom.python_function",
        {
            "code": "# 註解\ndef outputs(t, u, p):\n\treturn p[0] * u[0], [t, \"\\\\\" < 'a', u[1]]\n",
            "inputs": 2,
            "sizes": [1, 3],
            "values": [0.1, 1 / 3],
        },
    ),
    *(
        (
            f"hardware.analog_{kind}",
            {
                "channel": "B1",
                "minimum": Quantity(-300, "mV"),
                "maximum": 1.1,
                "period": 0.05,
                "offset": 0.02,
            },
        )
        for kind in ("input", "output")
    ),
    *(
        (
            f"hardware.value_{kind}",
            {
                "channel": "B5",
                "unit": unit,
                "minimum": low,
                "maximum": high,
                "period": 0.05,
                "offset": 0.02,
            },
        )
        for kind in ("input", "output")
        for unit, low, high in (
            ("rad/s", Quantity(-3, "rpm"), 1.1),
            ("K", Quantity(-272.9, "degC"), Quantity(1.1, "K")),
        )
    ),
    *(
        (f"hardware.{kind}", {"channel": channel, "period": 0.05, "offset": 0.02})
        for kind, channel in (
            ("digital_input", "B2"),
            ("digital_output", "B2"),
            ("pwm_output", "B3"),
        )
    ),
    (
        "hardware.servo_output",
        {
            "channel": "B4",
            "minimum": Quantity(200, "ms"),
            "maximum": 1.1,
            "period": 0.05,
            "offset": 0.02,
        },
    ),
    (
        "hardware.counter_input",
        {"channel": "C2", "range": "unsigned", "bits": 9, "period": 0.05, "offset": 0.02},
    ),
]


def attach(model, kind, params, prefix=""):
    """加入一個模組，輸入接上合適的訊號，輸出接到示波器。"""
    block_id = model.add(f"labcontrol.{kind}", f"{prefix}{kind}", params)
    block = model.node(block_id).block
    for i, port in enumerate(block.input_ports):
        name = f"{prefix}{kind} {port.name}"
        wave = {"amplitude": 1.3, "frequency": 0.9 + 0.4 * i, "phase": 0.5 * i}
        # 折算慣量、摩擦、電流比例與驅動器的電源電壓不可小於 0
        if port.name in ("added", "friction", "current", "supply"):
            wave["bias"] = 2.0
        if kind == "pneumatic.cylinder" and port.unit == "kg/s":  # 氣室的空氣不可抽完
            wave["amplitude"] = 1e-4
        elif kind.startswith("pneumatic.") and port.unit == "Pa":  # 絕對壓力
            wave |= {"amplitude": 2e5, "bias": 4e5}
        elif kind.startswith("thermal.") and port.name in ("a", "b", "h"):  # 絕對溫度與對流係數
            wave |= {"amplitude": 20, "bias": 300}
        source = model.add("labcontrol.sources.sine", f"{name} 來源", wave)
        if port.kind is SignalKind.BOOLEAN:
            compare = model.add("labcontrol.logic.compare", f"{name} 比較")
            zero = model.add("labcontrol.sources.constant", f"{name} 零", {"value": 0})
            model.connect((source, "y"), (compare, "u1"))
            model.connect((zero, "y"), (compare, "u2"))
            source = compare
        if port.shape:
            merge = model.add(
                "labcontrol.logic.merge",
                f"{name} 合併",
                {"inputs": port.shape[0], "kind": port.kind.value},
            )
            for k in range(port.shape[0]):
                model.connect((source, "y"), (merge, f"u{k + 1}"))
            source = merge
        model.connect((source, "y"), (block_id, port.name))
    if block.output_ports:
        scope = model.add(
            "labcontrol.output.scope", f"{prefix}{kind} 紀錄", {"inputs": len(block.output_ports)}
        )
        for i, port in enumerate(block.output_ports, 1):
            model.connect((block_id, port.name), (scope, f"u{i}"))
    return block_id


def simulate(model, settings):
    model.approve_code(model.pending_code)
    options = {"rtol": settings.rtol, "atol": settings.atol}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RecordingLimitWarning)
        with Simulation(compile_model(model), settings.step, settings.solver, **options) as sim:
            sim.run(settings.stop_time)
    return sim.result


def assert_same_result(actual, expected):
    assert [r.name for r in actual.records] == [r.name for r in expected.records]
    for a, b in zip(actual.records, expected.records, strict=True):
        assert (a.block_id, a.variable, a.dropped) == (b.block_id, b.variable, b.dropped)
        assert np.array_equal(a.time, b.time)
        for x, y in zip(a.series, b.series, strict=True):
            assert (x.name, x.source, x.unit) == (y.name, y.source, y.unit)
            assert x.values.dtype == y.values.dtype
            assert np.array_equal(x.values, y.values, equal_nan=x.values.dtype.kind == "f")


def reload(model, settings=None):
    return parse_model(dump_model(model, settings), model._registry)


def new_model():
    return Model(LIBRARY)


# --- 每個模組存檔再載入 ---


def test_cases_cover_every_parameter():
    changed = {kind: set() for kind in BUILTIN}
    for kind, params in CASES:
        spec = BUILTIN[f"labcontrol.{kind}"]
        for p in spec.params:
            if p.name in params and not np.array_equal(p.check(params[p.name]), p.default):
                changed[spec.type_id].add(p.name)
    assert changed == {k: {p.name for p in spec.params} for k, spec in BUILTIN.items()}


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize(("kind", "params"), CASES)
def test_block_gives_identical_results_after_reload(kind, params, solver):
    model = new_model()
    block_id = attach(model, kind, params)
    settings = SimulationSettings(solver, "0.01", "1")
    loaded = reload(model, settings)
    assert loaded.settings == settings
    before, after = model.node(block_id).block, loaded.model.node(block_id).block
    for name in before.params:
        assert np.array_equal(before.params[name], after.params[name])
    expected = simulate(model, settings)
    if kind != "output.terminator":
        assert expected.records and len(expected.records[0].time) >= 5
    assert_same_result(simulate(loaded.model, loaded.settings), expected)


# --- 檔案內容 ---

EXPECTED = """\
{
  "format": "labcontrol-model",
  "format_version": 4,
  "app_version": "%s",
  "simulation": {
    "solver": "rk45",
    "step": "1/3",
    "stop_time": "5",
    "rtol": 1e-08,
    "atol": 1e-09
  },
  "last_id": 4,
  "blocks": [
    {
      "id": "b1",
      "type": "labcontrol.sources.step",
      "type_version": 1,
      "name": "目標轉速",
      "position": [-20, 30],
      "params": {
        "final_value": 100,
        "step_time": {"value": 5, "unit": "ms"}
      }
    },
    {
      "id": "b3",
      "type": "labcontrol.math.gain",
      "type_version": 1,
      "name": "增益",
      "position": [180, 0],
      "params": {
        "gain": [[1.0, 2.0], [0.1, -3.0]]
      }
    },
    {
      "id": "b4",
      "type": "labcontrol.output.terminator",
      "type_version": 1,
      "name": "終端",
      "position": null,
      "params": {}
    }
  ],
  "connections": [
    {"from": ["b1", "y"], "to": ["b3", "u"]},
    {"from": ["b3", "y"], "to": ["b4", "u"]}
  ]
}
"""


def example():
    model = new_model()
    a = model.add(
        "labcontrol.sources.step",
        "目標轉速",
        {"step_time": Quantity(5, "ms"), "final_value": 100},
    )
    gone = model.add("labcontrol.sources.clock")
    b = model.add("labcontrol.math.gain", None, {"gain": np.array([[1, 2], [0.1, -3]])})
    c = model.add("labcontrol.output.terminator")
    model.remove(gone)
    model.connect((b, "y"), (c, "u"))
    model.connect((a, "y"), (b, "u"))
    model.place({b: (np.int64(180), 0), a: (-20, 30)})
    return model, SimulationSettings("rk45", Fraction(1, 3), 5, rtol=1e-8)


def test_file_text_is_exactly_as_documented():
    assert dump_model(*example()) == EXPECTED % __version__


def test_reloading_keeps_ids_units_and_text():
    model, settings = example()
    loaded = reload(model, settings)
    assert loaded.upgraded_from is None
    assert dump_model(loaded.model, loaded.settings) == dump_model(model, settings)
    assert [(n.id, n.name) for n in loaded.model.nodes] == [(n.id, n.name) for n in model.nodes]
    assert loaded.model.node("b1").params["step_time"] == Quantity(5, "ms")
    # 已刪除的 b2 不重複使用，下一個是 b5。
    assert loaded.model.add("labcontrol.sources.clock") == "b5"


def test_last_id_survives_deleting_the_newest_block():
    model = new_model()
    model.remove(model.add("labcontrol.sources.clock"))
    assert reload(model).model.add("labcontrol.sources.clock") == "b2"


def test_text_does_not_depend_on_editing_order():
    """參數與連線以不同順序加入，存出的文字相同；u10 排在 u2 之後。"""
    texts = set()
    for seed in range(5):
        shuffle = random.Random(seed).shuffle
        model = new_model()
        params = [("inputs", 11), ("every", 2), ("limit", 50)]
        shuffle(params)
        clock, scope = model.add("labcontrol.sources.clock"), model.add("labcontrol.output.scope")
        for name, value in params:
            model.set_params(scope, {name: value})
        ports = [f"u{i}" for i in range(1, 12)]
        shuffle(ports)
        for port in ports:
            model.connect((clock, "y"), (scope, port))
        texts.add(dump_model(model))
    (text,) = texts
    saved = [x["to"][1] for x in json.loads(text)["connections"]]
    assert saved == [f"u{i}" for i in range(1, 12)]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (np.float64(0.1), "0.1"),
        (np.float32(0.1), repr(float(np.float32(0.1)))),
        (np.int32(7), "7"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (-0.0, "-0.0"),
        ((1, 2.5), "[1, 2.5]"),
        (range(3), "[0, 1, 2]"),
        ([np.float64(1.5), np.int8(2)], "[1.5, 2]"),
        (np.array(2.5), "2.5"),
        (Quantity(np.array([1.0, 2.0]), "ms"), '{"value": [1.0, 2.0], "unit": "ms"}'),
    ],
)
def test_numbers_keep_their_exact_value(value, text):
    class Array(Block):
        spec = BlockSpec(
            "test.array",
            "陣列",
            "測試",
            "測試用",
            params=(ParamSpec("x", "值", 0.0, ParamKind.ARRAY, unit="s", ndim=(0, 1)),),
        )

    registry = BlockRegistry()
    registry.register([Array])
    model = Model(registry)
    block_id = model.add("test.array", params={"x": value})
    assert f'"x": {text}\n' in dump_model(model)
    before, after = model.node(block_id).block, reload(model).model.node(block_id).block
    assert before.params["x"].tobytes() == after.params["x"].tobytes()


@pytest.mark.parametrize("value", [2**80, Fraction(1, 3), np.float64(0.1), 1e300])
def test_scalar_parameters_keep_their_exact_value(value):
    model = new_model()
    block_id = model.add("labcontrol.sources.step", params={"final_value": value})
    saved = reload(model).model.node(block_id).block.params["final_value"]
    assert saved == model.node(block_id).block.params["final_value"] == float(value)


@pytest.mark.parametrize("value", [math.nan, math.inf, None, object(), [1, math.nan], {"a": 1}])
def test_values_that_json_cannot_hold_are_rejected(value):
    with pytest.raises(ModelFileError) as caught:
        modelfile._document().encode(value, "參數「x」", "甲")
    assert caught.value.block == "甲"


@pytest.mark.parametrize(
    "text",
    ["\n", "a\n", "\na", "a\n\n\tb", "a\r\nb\r\n", 'x = "\\n"\ny', "中文\u2028行\n尾"],
)
def test_multiline_text_is_saved_line_by_line(text):
    registry = library(plugin_block(params=(ParamSpec("s", "文字", "", ParamKind.TEXT),)))
    model = Model(registry)
    block_id = model.add("plugin.offset", params={"s": text})
    saved = dump_model(model)
    assert parse_model(saved, registry).model.node(block_id).params["s"] == text
    assert json.loads(saved)["blocks"][0]["params"]["s"] == {"lines": text.split("\n")}


def test_changing_one_line_of_code_changes_one_line_of_the_file():
    texts = []
    for gain in (2, 3):
        model = new_model()
        code = f"def outputs(t, u, p):\n    y = {gain} * u[0]\n    return y\n"
        model.add("labcontrol.custom.python_function", params={"code": code})
        texts.append(dump_model(model).split("\n"))
    assert len(texts[0]) == len(texts[1])
    changed = [(a, b) for a, b in zip(*texts, strict=True) if a != b]
    assert changed == [('          "    y = 2 * u[0]",', '          "    y = 3 * u[0]",')]


# --- 模擬設定 ---


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.001, "0.001"),
        (5, "5"),
        (Fraction(1, 3), "1/3"),
        ("0.10", "0.10"),
        (" 2e-3 ", "2e-3"),
        (np.float64(0.25), "0.25"),
        (0.009000000000000001, "0.009"),
        (".5", ".5"),
    ],
)
def test_times_are_kept_as_exact_text(value, text):
    settings = SimulationSettings(step=value, stop_time=value)
    assert (settings.step, settings.stop_time) == (text, text)
    assert Simulation(compile_model(new_model()), settings.step).step == Fraction(text)


@pytest.mark.parametrize(
    "value",
    ["", "x", "-1", -1, "nan", math.nan, math.inf, "1/0", "1e999", "1e999999999", True, None]
    + ["1_0", "１", "9" * 200, 10**400, "1/3/5", [1]],
)
@pytest.mark.parametrize("name", ["step", "stop_time"])
def test_bad_times_are_rejected(name, value):
    label = {"step": "步長", "stop_time": "結束時間"}[name]
    with pytest.raises(ModelFileError, match=label):
        SimulationSettings(**{name: value})


def test_zero_is_only_valid_for_the_stop_time():
    assert SimulationSettings(stop_time=0).stop_time == "0"
    for zero in (0, "0.0", "1e-400"):
        with pytest.raises(ModelFileError, match="步長必須大於 0"):
            SimulationSettings(step=zero)


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, "1e-6", True, None])
@pytest.mark.parametrize("name", ["rtol", "atol"])
def test_bad_tolerances_are_rejected(name, value):
    with pytest.raises(ModelFileError, match=name):
        SimulationSettings(**{name: value})


@pytest.mark.parametrize("value", ["", "  ", None])
def test_solver_must_be_named(value):
    with pytest.raises(ModelFileError, match="求解器"):
        SimulationSettings(solver=value)


# --- 有問題的模型仍可開啟 ---


def check_errors(model):
    return [(p.error.block, p.error.port, p.error.reason) for p in model.check().errors]


def test_incompatible_and_dangling_links_are_kept():
    """修改參數後留下的不相容連線與消失的埠，載入後仍在，回報的問題相同。"""
    model = new_model()
    clock = model.add("labcontrol.sources.clock")
    switch = model.add("labcontrol.logic.switch", params={"kind": "number"})
    scope = model.add("labcontrol.output.scope", params={"inputs": 2})
    model.connect((clock, "y"), (switch, "u1"))
    model.connect((clock, "y"), (scope, "u2"))
    model.connect((switch, "y"), (scope, "u1"))
    model.set_params(switch, {"kind": "boolean"})
    model.set_params(scope, {"inputs": 1})
    loaded = reload(model).model
    assert set(loaded.connections) == set(model.connections)
    errors = check_errors(model)
    assert len(errors) == 4  # 型別不符、埠消失、兩個輸入沒有連接
    assert check_errors(loaded) == errors
    loaded.set_params(scope, {"inputs": 2})
    loaded.set_params(switch, {"kind": "number"})
    assert len(check_errors(loaded)) == 2


def plugin_block(version=1, upgrade=None, maximum=10.0, prepare=None, params=None):
    class Plugin(Block):
        spec = BlockSpec(
            "plugin.offset",
            "偏移",
            "測試",
            "測試用",
            (PortSpec("u", "輸入"),),
            (PortSpec("y", "輸出"),),
            params or (ParamSpec("offset", "偏移量", 0.0, unit="m", maximum=maximum),),
            version=version,
        )

        def outputs(self, t, u, xc, xd):
            return (u[0] + self.params["offset"],)

    if upgrade is not None:
        Plugin.upgrade_params = classmethod(upgrade)
    if prepare is not None:
        Plugin.prepare = prepare
    return Plugin


def library(*extra):
    registry = BlockRegistry()
    registry.register(BUILTIN_BLOCKS)
    registry.register(extra, "測試外掛")
    return registry


def plugin_model(params=None):
    model = Model(library(plugin_block()))
    clock = model.add("labcontrol.sources.clock")
    offset = model.add("plugin.offset", "甲", {"offset": Quantity(20, "cm")} | (params or {}))
    scope = model.add("labcontrol.output.scope")
    model.connect((clock, "y"), (offset, "u"))
    model.connect((offset, "y"), (scope, "u1"))
    return model, offset


def test_missing_plugin_keeps_the_block_and_reports_once():
    model, offset = plugin_model()
    text = dump_model(model)
    loaded = parse_model(text, LIBRARY).model
    (problem,) = loaded.check().problems
    assert (problem.severity, problem.block_id) == (Severity.ERROR, offset)
    assert isinstance(problem.error, UnknownBlockError)
    assert problem.error.block == "甲"
    assert "plugin.offset" in problem.error.reason and "安裝" in problem.error.fix
    with pytest.raises(CompileError, match="plugin.offset"):
        compile_model(loaded)
    # 沒有外掛的電腦再次存檔，內容不變；裝回外掛後可以執行。
    assert dump_model(loaded) == text
    settings = SimulationSettings(step="0.1", stop_time="1")
    restored = parse_model(dump_model(loaded), library(plugin_block())).model
    assert_same_result(simulate(restored, settings), simulate(model, settings))


def test_editing_around_a_missing_block():
    model, offset = plugin_model()
    loaded = parse_model(dump_model(model), LIBRARY).model
    for action in (
        lambda: loaded.connect((offset, "y"), ("b3", "u1")),
        lambda: loaded.connect(("b1", "y"), (offset, "other")),
        lambda: loaded.set_params(offset, {"offset": 1}),
    ):
        with pytest.raises(UnknownBlockError) as caught:
            action()
        assert caught.value.block == "甲"
    loaded.rename(offset, "乙")
    assert loaded.check().problems[0].error.block == "乙"
    loaded.disconnect((offset, "u"))
    loaded.remove(offset)
    assert [n.id for n in loaded.nodes] == ["b1", "b3"]
    assert loaded.connections == ()


def test_invalid_parameters_can_be_repaired_after_opening():
    model, offset = plugin_model({"offset": 9})
    text = dump_model(model)
    loaded = parse_model(text, library(plugin_block(maximum=5.0))).model
    ((block, _, reason),) = check_errors(loaded)
    assert block == "甲" and "超出範圍" in reason
    assert dump_model(loaded) == text
    with pytest.raises(ParameterError):
        loaded.set_params(offset, {"offset": 6})
    assert len(check_errors(loaded)) == 1
    loaded.set_params(offset, {"offset": 4})
    assert loaded.check().ok
    assert loaded.node(offset).problem is None


def test_plugin_that_crashes_does_not_prevent_opening():
    def prepare(self):
        raise ZeroDivisionError("外掛的錯誤")

    model, _ = plugin_model()
    text = dump_model(model)
    loaded = parse_model(text, library(plugin_block(prepare=prepare))).model
    ((block, _, reason),) = check_errors(loaded)
    assert block == "甲" and "ZeroDivisionError：外掛的錯誤" in reason
    assert isinstance(loaded.check().errors[0].error.__cause__, ZeroDivisionError)
    assert dump_model(loaded) == text


def test_newer_block_version_is_kept_but_not_used():
    model = Model(library(plugin_block(version=3)))
    offset = model.add("plugin.offset", "甲", {"offset": 1})
    text = dump_model(model)
    assert '"type_version": 3' in text
    loaded = parse_model(text, library(plugin_block(version=2))).model
    (error,) = [p.error for p in loaded.check().errors]
    assert "第 3 版" in error.reason and "第 2 版" in error.reason and "更新" in error.fix
    with pytest.raises(ModelError, match="第 3 版"):
        loaded.set_params(offset, {"offset": 2})
    assert dump_model(loaded) == text


def test_older_block_version_is_upgraded():
    """假設第 2 版的偏移量定義改為兩倍。"""
    seen = []

    def upgrade(cls, params, version):
        seen.append((dict(params), version))
        old = params["offset"]
        return {"offset": Quantity(old.value * 2, old.unit)}

    model, offset = plugin_model()
    loaded = parse_model(dump_model(model), library(plugin_block(2, upgrade))).model
    assert seen == [({"offset": Quantity(20, "cm")}, 1)]
    assert loaded.check().ok
    assert loaded.node(offset).params == {"offset": Quantity(40, "cm")}
    assert loaded.node(offset).version == 2
    assert '"type_version": 2' in dump_model(loaded)


def test_block_without_an_upgrade_is_reported():
    model, _ = plugin_model()
    text = dump_model(model)
    loaded = parse_model(text, library(plugin_block(2))).model
    ((_, _, reason),) = check_errors(loaded)
    assert "第 1 版" in reason and "第 2 版" in reason
    assert dump_model(loaded) == text


# --- 損壞或不支援的檔案 ---


def corrupt(change):
    data = json.loads(dump_model(*example()))
    change(data)
    return json.dumps(data)


def put(*path, value):
    def change(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return change


def drop(*path):
    def change(data):
        for key in path[:-1]:
            data = data[key]
        del data[path[-1]]

    return change


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (put("format", value="other"), "不是 LabControl 模型檔"),
        (put("format_version", value="1"), "format_version"),
        (put("format_version", value=True), "format_version"),
        (put("format_version", value=0), "format_version"),
        (put("extra", value=1), "檔案有不認識的欄位「extra」"),
        (drop("blocks"), "檔案缺少欄位「blocks」"),
        (put("blocks", value={}), "blocks"),
        (put("last_id", value=-1), "last_id"),
        (put("last_id", value=1.5), "last_id"),
        (put("last_id", value=True), "last_id"),
        (put("last_id", value=3), "「b4」大於最後使用的編號 3"),
        (drop("simulation", "step"), "simulation缺少欄位「step」"),
        (put("simulation", "step", value=0.01), "step"),
        (put("simulation", "step", value="abc"), "步長「abc」"),
        (put("simulation", "rtol", value="1"), "rtol"),
        (put("blocks", 1, value=5), "第 2 個模組的格式"),
        (drop("blocks", 1, "name"), "第 2 個模組缺少欄位「name」"),
        (put("blocks", 1, "id", value="b1"), "識別碼「b1」重複"),
        (put("blocks", 1, "id", value="b01"), "識別碼「b01」"),
        (put("blocks", 1, "id", value="b3\n"), "不合規定"),
        (put("blocks", 1, "id", value="b0"), "識別碼「b0」"),
        (put("blocks", 1, "name", value="目標轉速"), "「目標轉速」已經使用"),
        (put("blocks", 1, "name", value=" "), "名稱"),
        (put("blocks", 1, "type_version", value=0), "第 2 個模組的欄位「type_version」"),
        (drop("blocks", 1, "position"), "第 2 個模組缺少欄位「position」"),
        (put("blocks", 1, "position", value="0,0"), "第 2 個模組的欄位「position」"),
        (put("blocks", 1, "position", value=[1]), "「增益」：模組的位置「(1,)」"),
        (put("blocks", 1, "position", value=[1, 2.5]), "模組的位置"),
        (put("blocks", 1, "position", value=[True, 2]), "模組的位置"),
        (put("blocks", 1, "position", value=[0, 10_000_001]), "模組的位置"),
        (put("blocks", 1, "params", value=[]), "params"),
        (put("blocks", 1, "params", "gain", value={"lines": []}), "gain"),
        (put("blocks", 1, "params", "gain", value={"lines": "a"}), "gain"),
        (put("blocks", 1, "params", "gain", value={"lines": ["a", 1]}), "gain"),
        (put("blocks", 1, "params", "gain", value=None), "gain"),
        (put("blocks", 1, "params", "gain", value=[[[1]]]), "gain"),
        (put("blocks", 1, "params", "gain", value={"value": 1}), "gain"),
        (put("blocks", 1, "params", "gain", value={"value": 1, "unit": 5}), "gain"),
        (put("blocks", 1, "params", "gain", value={"value": {}, "unit": "m"}), "gain"),
        (put("connections", 0, "to", value=["b9", "u"]), "「b9」"),
        (put("connections", 0, "from", value=["b9", "y"]), "「b9」"),
        (put("connections", 0, "to", value=["b4"]), "第 1 條連線的欄位「to」"),
        (put("connections", 1, "from", value=["b3", 1]), "第 2 條連線的欄位「from」"),
        (put("connections", 0, "to", value=["b4", "u"]), "兩條以上的連線"),
        (put("connections", 0, value="b1"), "第 1 條連線的格式"),
    ],
)
def test_malformed_content_says_where(change, expected):
    text = corrupt(change)
    with pytest.raises(LabControlError) as caught:
        parse_model(text, LIBRARY)
    assert expected in str(caught.value)


GOOD = dump_model(*example())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "第 1 行"),
        ("[]", "不是 LabControl 模型檔"),
        ("null", "不是 LabControl 模型檔"),
        (GOOD[:200], "第 10 行"),
        (GOOD.replace('"last_id"', '<<<<<<< HEAD\n  "last_id"'), "第 12 行"),
        (GOOD.replace('"last_id": 4', '"last_id": 4,\n  "last_id": 5'), "「last_id」重複"),
        (GOOD.replace("100", "NaN"), "「NaN」"),
        (GOOD.replace("100", "-Infinity"), "「-Infinity」"),
        (GOOD.replace("100", "1e999"), "「1e999」"),
        (GOOD.replace("100", "9" * 5000), "過長的數字"),
        ("[" * 200_000, "過深的結構"),
    ],
)
def test_broken_json_is_explained(text, expected):
    with pytest.raises(ModelFileError) as caught:
        parse_model(text, LIBRARY)
    assert expected in str(caught.value)


def test_truncation_at_any_position_is_detected():
    body = GOOD.rstrip()
    for size in range(len(body)):
        with pytest.raises(ModelFileError):
            parse_model(body[:size], LIBRARY)


def test_newer_format_is_refused_before_reading_the_content():
    text = json.dumps({"format": "labcontrol-model", "format_version": 5, "app_version": "9.9"})
    with pytest.raises(ModelFileError) as caught:
        parse_model(text, LIBRARY)
    assert "第 5 版" in caught.value.reason and "9.9" in caught.value.fix


def test_signal_errors_are_reported_by_check_not_by_loading():
    text = corrupt(put("connections", 0, "from", value=["b3", "u"]))  # 由輸入埠接出
    loaded = parse_model(text, LIBRARY).model
    assert ("增益", "u") in {(p.error.block, p.error.port) for p in loaded.check().errors}


# --- 讀寫檔案 ---


def test_save_and_load_a_file(tmp_path):
    path = tmp_path / "測試 模型.lcmodel"
    model, settings = example()
    save_model(path, model, settings)
    assert path.read_bytes() == dump_model(model, settings).encode("utf-8")  # 換行固定為 \n
    loaded = load_model(path, LIBRARY)
    assert dump_model(loaded.model, loaded.settings) == GOOD
    save_model(path, new_model())  # 覆寫
    assert load_model(str(path), LIBRARY).settings == SimulationSettings()
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_editors_may_add_a_bom_and_crlf(tmp_path):
    path = tmp_path / "a.lcmodel"
    path.write_bytes(b"\xef\xbb\xbf" + GOOD.replace("\n", "\r\n").encode())
    loaded = load_model(path, LIBRARY)
    assert dump_model(loaded.model, loaded.settings) == GOOD


def test_failed_save_keeps_the_original_file(tmp_path, monkeypatch):
    path = tmp_path / "a.lcmodel"
    path.write_text("原有內容", "utf-8")

    def fail(*_):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(ModelFileError, match="無法寫入"):
            save_model(path, new_model())
    text_model = Model(library(plugin_block(params=(ParamSpec("s", "文字", "", ParamKind.TEXT),))))
    text_model.add("plugin.offset", params={"s": "\ud800"})
    with pytest.raises(ModelFileError, match="無法編碼"):
        save_model(path, text_model)
    assert path.read_text("utf-8") == "原有內容"
    assert [p.name for p in tmp_path.iterdir()] == ["a.lcmodel"]


@pytest.mark.skipif(os.name == "nt", reason="Windows 建立符號連結需要額外權限")
def test_saving_through_a_link_updates_its_target(tmp_path):
    real, link = tmp_path / "real.lcmodel", tmp_path / "link.lcmodel"
    save_model(real, new_model())
    link.symlink_to(real)
    save_model(link, *example())
    assert link.is_symlink() and real.read_text("utf-8") == GOOD


def test_file_errors_name_the_file(tmp_path):
    with pytest.raises(ModelFileError, match=r"沒有\.lcmodel"):
        load_model(tmp_path / "沒有.lcmodel", LIBRARY)
    with pytest.raises(ModelFileError, match="無法寫入"):
        save_model(tmp_path / "沒有" / "a.lcmodel", new_model())
    path = tmp_path / "壞.lcmodel"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ModelFileError, match=r"「壞\.lcmodel」：檔案不是 UTF-8"):
        load_model(path, LIBRARY)
    path.write_text(corrupt(put("blocks", 1, "name", value="目標轉速")), "utf-8")
    with pytest.raises(ModelFileError, match=r"「壞\.lcmodel」：模組名稱「目標轉速」已經使用"):
        load_model(path, LIBRARY)
    path.write_text(corrupt(put("connections", 0, "to", value=["b4", "u"])), "utf-8")
    with pytest.raises(ModelFileError) as caught:
        load_model(path, LIBRARY)
    assert (caught.value.block, caught.value.port) == ("終端", "u")


def test_user_guide_example(tmp_path, monkeypatch, capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("## 存檔與載入")[1]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    expected = re.search(r"```text\n(.*?)```", section, re.S).group(1)
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == expected


# --- 舊版格式 ---


def test_old_formats_are_upgraded_step_by_step(monkeypatch, tmp_path):
    path = tmp_path / "a.lcmodel"
    save_model(path, *example())
    before = path.read_bytes()

    def rename(data):
        return {("結束" if k == "last_id" else k): v for k, v in data.items()}

    def restore(data):
        return {("last_id" if k == "結束" else k): v for k, v in data.items()}

    monkeypatch.setattr(modelfile, "FORMAT_VERSION", 6)
    monkeypatch.setattr(modelfile, "UPGRADES", {4: rename, 5: restore})
    loaded = load_model(path, LIBRARY)
    assert loaded.upgraded_from == 4
    assert loaded.model.last_id == 4
    assert path.read_bytes() == before
    assert json.loads(dump_model(loaded.model))["format_version"] == 6
    monkeypatch.setattr(modelfile, "UPGRADES", {4: rename, 5: lambda data: data["沒有"]})
    with pytest.raises(ModelFileError, match="第 5 版格式升級"):
        load_model(path, LIBRARY)


def test_version_1_files_have_no_positions():
    """第 1 版升級後，除了位置與多行文字的寫法，內容和原本相同。"""
    for path in DATA.glob("v1/*.lcmodel"):
        old = json.loads(path.read_text("utf-8"))
        loaded = load_model(path, LIBRARY)
        assert loaded.upgraded_from == 1
        new = json.loads(dump_model(loaded.model, loaded.settings))
        assert {b.pop("position") for b in new["blocks"]} == {None}
        for block in new["blocks"]:
            for name, value in block["params"].items():
                if isinstance(value, dict) and "lines" in value:
                    block["params"][name] = "\n".join(value["lines"])
        for key in ("simulation", "last_id", "blocks", "connections"):
            assert new[key] == old[key]


def write_reference(path, model, settings):
    """建立舊檔測試資料：模型檔與當時的模擬結果。已有的檔案不可覆寫。"""
    expected = path.with_suffix(".json")
    if path.exists() or expected.exists():
        raise FileExistsError(path)
    save_model(path, model, settings)
    records = {
        r.name: {"time": r.time.tolist(), "values": [s.values.tolist() for s in r.series]}
        for r in simulate(model, settings).records
    }
    text = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    expected.write_text(text + "\n", "utf-8", newline="\n")


REFERENCES = sorted(DATA.glob("v*/*.lcmodel"))


def test_references_cover_every_version_and_block():
    versions = {int(p.parent.name[1:]) for p in REFERENCES}
    assert versions == set(range(1, modelfile.FORMAT_VERSION + 1))
    assert set(modelfile.UPGRADES) == set(range(1, modelfile.FORMAT_VERSION))
    saved = {x["type"] for p in REFERENCES for x in json.loads(p.read_text("utf-8"))["blocks"]}
    assert set(BUILTIN) <= saved


@pytest.mark.parametrize("path", REFERENCES, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_old_files_still_give_the_same_results(path):
    """容許誤差 1e-9：不同平台的 sin、exp 等函數可能差最後一位。"""
    text = path.read_text("utf-8")
    data = json.loads(text)
    version = int(path.parent.name[1:])
    assert data["format_version"] == version
    loaded = load_model(path, LIBRARY)
    loaded.model.approve_code(loaded.model.pending_code)
    assert loaded.model.check().ok
    expected = json.loads(path.with_suffix(".json").read_text("utf-8"))
    records = simulate(loaded.model, loaded.settings).records
    assert [r.name for r in records] == list(expected)
    for record in records:
        saved = expected[record.name]
        assert record.time == pytest.approx(np.array(saved["time"]), rel=0, abs=1e-9)
        for series, values in zip(record.series, saved["values"], strict=True):
            assert np.allclose(
                series.values.astype(float), np.array(values, float), rtol=0, atol=1e-9
            )
    if version == modelfile.FORMAT_VERSION:
        saved_text = dump_model(loaded.model, loaded.settings)
        ignore = re.compile(r'"app_version": ".*"')
        assert ignore.sub("", saved_text) == ignore.sub("", text)
