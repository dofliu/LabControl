"""求解器：定步長由 ``t0`` 的狀態算出 ``t1`` 的狀態；變步長使用 SciPy。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np
from scipy.integrate import DOP853, RK45, OdeSolver, Radau

Derivative = Callable[[float, np.ndarray], np.ndarray]
# t1 由主迴圈取終點前一個浮點數，終點若有跳變，不會提前用到跳變後的值；步長仍是完整的一步。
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

# 只收單步法：每個主要時間步都重新開始，多步法（例如 BDF）會一直停在低階。
VARIABLE_STEP_SOLVERS: Mapping[str, type[OdeSolver]] = MappingProxyType(
    {"rk45": RK45, "dop853": DOP853, "radau": Radau}
)

# 供介面選擇求解器時顯示。
SOLVER_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "euler": "euler：定步長，一階",
        "rk4": "rk4：定步長，四階",
        "rk45": "rk45：變步長，五階",
        "dop853": "dop853：變步長，八階，適合很小的容許誤差",
        "radau": "radau：變步長，隱式五階，適合剛性系統",
    }
)
