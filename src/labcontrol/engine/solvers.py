"""定步長求解器：由 ``t0`` 的狀態算出 ``t1`` 的狀態。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np

Derivative = Callable[[float, np.ndarray], np.ndarray]
# 參數依序為：微分函數、t0、t1、步長、t0 的狀態、t0 的微分（主迴圈已算好，不需重算）。
FixedStepSolver = Callable[[Derivative, float, float, float, np.ndarray, np.ndarray], np.ndarray]


def euler(
    f: Derivative, t0: float, t1: float, h: float, x: np.ndarray, k1: np.ndarray
) -> np.ndarray:
    """顯式 Euler 法，一階準確。"""
    return x + h * k1


def rk4(f: Derivative, t0: float, t1: float, h: float, x: np.ndarray, k1: np.ndarray) -> np.ndarray:
    """古典 Runge-Kutta 法，四階準確。"""
    middle = t0 + h / 2
    k2 = f(middle, x + h / 2 * k1)
    k3 = f(middle, x + h / 2 * k2)
    k4 = f(t1, x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


FIXED_STEP_SOLVERS: Mapping[str, FixedStepSolver] = MappingProxyType({"euler": euler, "rk4": rk4})
