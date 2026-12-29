"""非線性模組：飽和、死區、遲滯。

都逐元素計算。取樣時間跟隨輸入，因此可以放在連續受控體前，也可以放在離散控制器中。
"""

from __future__ import annotations

import numpy as np

from labcontrol.core.block import Block, BlockState, InitContext, Signals, Units
from labcontrol.core.signalunits import agree, levels, total
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec
from labcontrol.core.units import Temperature

_CATEGORY = "非線性與查表"


def _spec(name: str, label: str, description: str, *params: ParamSpec) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.nonlinear.{name}",
        label,
        _CATEGORY,
        description,
        (PortSpec("u", "輸入", shape=None),),
        (PortSpec("y", "輸出", shape=None),),
        params,
    )


class Saturation(Block):
    """把輸入限制在上下限以內。"""

    spec = _spec(
        "saturation",
        "飽和",
        "輸入超出上下限時，輸出停在上限或下限",
        ParamSpec(
            "limit",
            "限制",
            "both",
            ParamKind.CHOICE,
            choices={"both": "上下限都有", "upper": "只有上限", "lower": "只有下限"},
        ),
        ParamSpec(
            "lower",
            "下限",
            -1.0,
            tunable=True,
            description="限制包含下限時使用",
            temperature=Temperature.ABSOLUTE,
        ),
        ParamSpec(
            "upper",
            "上限",
            1.0,
            tunable=True,
            description="限制包含上限時使用",
            temperature=Temperature.ABSOLUTE,
        ),
    )

    def prepare(self) -> None:
        limit = self.params["limit"]
        self._lower = self.params["lower"] if limit != "upper" else -np.inf
        self._upper = self.params["upper"] if limit != "lower" else np.inf
        self._limits = [x for x in (self._lower, self._upper) if np.isfinite(x)]
        if self._lower > self._upper:
            raise ParameterError(
                f"參數「下限」{self._lower:g} 大於「上限」{self._upper:g}",
                fix="讓下限小於或等於上限",
                block=self.name,
            )

    def infer_units(self, u: Units, p: Units) -> Units:
        limit = self.params["limit"]
        used = [name for name in ("lower", "upper") if limit in (name, "both")]
        return {"y": agree(u["u"], levels(self.spec, p, *used))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.minimum(np.maximum(u[0], self._lower), self._upper),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ravel(u[0] - x) for x in self._limits])  # 斜率在此改變


class DeadZone(Block):
    """輸入在死區內時輸出 0，超出後只輸出超出的部分。"""

    spec = _spec(
        "dead_zone",
        "死區",
        "輸入在死區內時輸出 0，在死區外時輸出超出的部分",
        ParamSpec("lower", "死區下限", -0.5, tunable=True, temperature=Temperature.ABSOLUTE),
        ParamSpec("upper", "死區上限", 0.5, tunable=True, temperature=Temperature.ABSOLUTE),
    )

    def prepare(self) -> None:
        self._lower, self._upper = self.params["lower"], self.params["upper"]
        if self._lower > self._upper:
            raise ParameterError(
                f"參數「死區下限」{self._lower:g} 大於「死區上限」{self._upper:g}",
                fix="讓下限小於或等於上限",
                block=self.name,
            )

    def infer_units(self, u: Units, p: Units) -> Units:
        # 輸出是輸入減去死區的邊界。
        return {"y": total((1, u["u"]), (-1, levels(self.spec, p, "lower", "upper")))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (u[0] - np.minimum(np.maximum(u[0], self._lower), self._upper),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ravel(u[0] - self._lower), np.ravel(u[0] - self._upper)])


class Hysteresis(Block):
    """兩個門檻的開關：升到上門檻切到高位，降到下門檻切回低位，中間保持原狀。

    離散狀態依序是每個元素的位置（1 是高位），以及位置是否固定。以連續方式執行時，位置在
    一個時間步內固定，到主要時間步才切換；否則求解器試算到門檻另一側時就會提前切換，
    使狀態又退回門檻以內，在回授系統中等於沒有遲滯。離散執行沒有試算，因此當下就切換。
    """

    spec = _spec(
        "hysteresis",
        "遲滯",
        "輸入升到上門檻時切到高位，降到下門檻時切回低位，中間保持不變",
        ParamSpec("lower", "下門檻", -0.5, tunable=True, temperature=Temperature.ABSOLUTE),
        ParamSpec("upper", "上門檻", 0.5, tunable=True, temperature=Temperature.ABSOLUTE),
        ParamSpec("low_output", "低位輸出", 0.0, tunable=True, temperature=Temperature.ABSOLUTE),
        ParamSpec("high_output", "高位輸出", 1.0, tunable=True, temperature=Temperature.ABSOLUTE),
        ParamSpec(
            "initial",
            "初始位置",
            "low",
            ParamKind.CHOICE,
            choices={"low": "低位", "high": "高位"},
            description="開始時輸入在兩個門檻之間才使用",
        ),
    )

    def prepare(self) -> None:
        self._lower, self._upper = self.params["lower"], self.params["upper"]
        if self._lower >= self._upper:
            raise ParameterError(
                f"參數「下門檻」{self._lower:g} 沒有小於「上門檻」{self._upper:g}",
                fix="讓下門檻小於上門檻；不需要遲滯時改用比較模組",
                block=self.name,
            )
        self._low, self._high = self.params["low_output"], self.params["high_output"]

    def infer_units(self, u: Units, p: Units) -> Units:
        agree(u["u"], levels(self.spec, p, "lower", "upper"))
        return {"y": levels(self.spec, p, "low_output", "high_output")}

    def initialize(self, context: InitContext) -> BlockState:
        (self._shape,) = context.input_shapes
        self._held = float(context.period is None)
        position = np.full(self._shape, float(self.params["initial"] == "high"))
        # 時刻 0 還沒有固定，因此開始時輸入若已超過門檻，輸出一開始就正確。
        return BlockState(discrete=np.append(position, 0.0))

    def fixed_states(self, size: int) -> np.ndarray:
        return np.ones(size, dtype=bool)

    def _next(self, u: Signals, xd: np.ndarray) -> np.ndarray:
        value = np.ravel(u[0])
        # 輸入是 NaN 時兩個條件都不成立，保持原狀。
        return (value >= self._upper) | ((xd[:-1] > 0) & ~(value <= self._lower))

    def _is_high(self, u: Signals, xd: np.ndarray) -> np.ndarray:
        return xd[:-1] > 0 if xd[-1] else self._next(u, xd)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = np.where(self._is_high(u, xd), self._high, self._low)
        return (y.reshape(self._shape)[()],)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        state = np.append(self._next(u, xd), self._held)
        return xd if np.array_equal(state, xd) else state

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 高位時看下門檻，低位時看上門檻；剛好等於門檻時，update 就會切換。
        value = np.ravel(u[0])
        return np.where(self._is_high(u, xd), value - self._lower, value - self._upper)


BLOCKS: tuple[type[Block], ...] = (Saturation, DeadZone, Hysteresis)
