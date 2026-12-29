"""離散動態模組：單位延遲、零階保持、離散轉移函數、離散狀態空間。

只在取樣時刻（偏移 + 整數 × 取樣週期）計算，兩次取樣之間輸出保持不變。
"""

from __future__ import annotations

import numpy as np

from labcontrol.blocks.linear import StateSpaceBlock, TransferFunctionBlock, state_space_params
from labcontrol.core.block import Block, BlockState, InitContext, Signals, Units
from labcontrol.core.signals import Shape, SignalError, SignalKind, describe_shape
from labcontrol.core.signalunits import agree
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)
from labcontrol.core.units import Temperature

_CATEGORY = "離散動態"
_KIND = ParamSpec(
    "kind",
    "訊號型別",
    "number",
    ParamKind.CHOICE,
    choices={k.value: k.label for k in (SignalKind.NUMBER, SignalKind.BOOLEAN)},
)


TIMING = (
    ParamSpec("period", "取樣週期", 0.1, unit="s", minimum=1e-9),
    ParamSpec("offset", "取樣偏移", 0.0, unit="s", minimum=0.0),
)


def _spec(
    name: str, label: str, description: str, u: PortSpec, y: PortSpec, *params: ParamSpec
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.discrete.{name}",
        label,
        _CATEGORY,
        description,
        (u,),
        (y,),
        (*params, *TIMING),
        SampleTime.discrete("0.1"),
    )


class Sampled(Block):
    """規格的參數須包含 ``TIMING``，以參數 ``period`` 與 ``offset`` 決定取樣時間。"""

    def define_sample_time(self) -> SampleTime:
        period, offset = (exact_seconds(self.params[name]) for name in ("period", "offset"))
        if offset >= period:
            raise ParameterError(
                f"參數「取樣偏移」{float(offset):g} s 沒有小於「取樣週期」{float(period):g} s",
                fix="讓偏移小於週期",
                block=self.name,
            )
        return SampleTime.discrete(period, offset)


class UnitDelay(Sampled):
    """輸出前一個取樣時刻的輸入。"""

    spec = _spec(
        "unit_delay",
        "單位延遲",
        "輸出前一個取樣時刻的輸入，第一次輸出初始值",
        PortSpec("u", "輸入", shape=None, feedthrough=False),
        PortSpec("y", "輸出", shape=None),
        ParamSpec(
            "initial_value",
            "初始值",
            0.0,
            ParamKind.ARRAY,
            ndim=(0, 1, 2),
            temperature=Temperature.ABSOLUTE,
        ),
        _KIND,
    )

    def prepare(self) -> None:
        self._kind = SignalKind(self.params["kind"])
        self._boolean = self._kind is SignalKind.BOOLEAN
        if self._boolean and not np.isin(self.params["initial_value"], (0, 1)).all():
            raise ParameterError(
                "訊號型別是布林，但參數「初始值」不是 0 或 1",
                fix="假填 0、真填 1",
                block=self.name,
            )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", self._kind, shape=None, feedthrough=False),)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("y", "輸出", self._kind, shape=None),)

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        initial, (shape,) = self.params["initial_value"].shape, input_shapes
        if () not in (initial, shape) and initial != shape:
            raise SignalError(
                f"輸入是{describe_shape(shape)}，與初始值的{describe_shape(initial)}不同",
                fix="讓初始值與輸入的維度相同，或其中一個改用純量",
                block=self.name,
                port="u",
            )
        return (initial or shape,)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": agree(u["u"], p["initial_value"])}

    def initialize(self, context: InitContext) -> BlockState:
        (self._shape,) = self.output_shapes(context.input_shapes)
        return BlockState(discrete=self._flatten(self.params["initial_value"]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = xd.reshape(self._shape)
        return ((y != 0 if self._boolean else y)[()],)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._flatten(u[0])

    def fixed_states(self, size: int) -> np.ndarray:
        return np.full(size, self._boolean)

    def _flatten(self, value: np.ndarray) -> np.ndarray:
        return np.broadcast_to(value, self._shape).astype(np.float64).ravel()


class ZeroOrderHold(Sampled):
    """在取樣時刻取得輸入，並保持到下一個取樣時刻；沒有延遲。保持由引擎負責。"""

    spec = _spec(
        "zero_order_hold",
        "零階保持",
        "在取樣時刻輸出目前的輸入，並保持到下一個取樣時刻",
        PortSpec("u", "輸入", shape=None),
        PortSpec("y", "輸出", shape=None),
        _KIND,
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", SignalKind(self.params["kind"]), shape=None),)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("y", "輸出", SignalKind(self.params["kind"]), shape=None),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": u["u"]}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (u[0],)


class DiscreteTransferFunction(Sampled, TransferFunctionBlock):
    """以 z 的多項式表示的單輸入單輸出系統。"""

    _improper_fix = (
        "讓分母的次數不低於分子；係數以 z⁻¹ 表示時，先把分子與分母同乘 z 的次方，再由最高次填起"
    )
    spec = _spec(
        "transfer_function",
        "離散轉移函數",
        "輸出 = 分子(z) / 分母(z) × 輸入，初始狀態為 0",
        PortSpec("u", "輸入", feedthrough=False),
        PortSpec("y", "輸出"),
        ParamSpec(
            "numerator",
            "分子",
            [1.0],
            ParamKind.ARRAY,
            tunable=True,
            description="z 的係數，由最高次排到常數項",
        ),
        ParamSpec(
            "denominator",
            "分母",
            [1.0, -0.5],
            ParamKind.ARRAY,
            tunable=True,
            description="z 的係數，由最高次排到常數項",
        ),
    )

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(discrete=np.zeros(len(self._a)))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._output(u, xd)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._advance(u, xd)


class DiscreteStateSpace(Sampled, StateSpaceBlock):
    """線性差分方程式，可有多個輸入與輸出。"""

    spec = _spec(
        "state_space",
        "離散狀態空間",
        "x[k+1] = A x[k] + B u[k]，y[k] = C x[k] + D u[k]",
        PortSpec("u", "輸入", feedthrough=False),
        PortSpec("y", "輸出"),
        *state_space_params(0.5),
    )

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(discrete=self._initial)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._output(u, xd)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._advance(u, xd)


BLOCKS: tuple[type[Block], ...] = (
    UnitDelay,
    ZeroOrderHold,
    DiscreteTransferFunction,
    DiscreteStateSpace,
)
