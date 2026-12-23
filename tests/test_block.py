"""以測試用模組走完整個生命週期。這裡的迴圈只用來檢查介面，正式引擎在 M1 實作。"""

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from labcontrol.core.block import Block, BlockState, InitContext
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    SpecError,
)
from labcontrol.core.units import Quantity

U = PortSpec("u", "輸入")
Y = PortSpec("y", "輸出")


class Lag(Block):
    """T x' = K u - x，y = x + D u；D 不為 0 時才有直接饋通。"""

    spec = BlockSpec(
        "test.lag",
        "一階落後",
        "測試",
        "連續模組",
        (dataclasses.replace(U, feedthrough=False),),
        (Y,),
        (
            ParamSpec("gain", "增益", 1.0, tunable=True),
            ParamSpec("tau", "時間常數", 1.0, unit="s", minimum=0, tunable=True),
            ParamSpec("direct", "直接增益", 0.0, tunable=True),
            ParamSpec("initial", "初始值", 0.0),
        ),
        SampleTime.continuous(),
    )

    def define_inputs(self):
        return (dataclasses.replace(U, feedthrough=self.params["direct"] != 0),)

    def prepare(self):
        if self.params["tau"] == 0:
            raise ParameterError("時間常數為 0", fix="改用增益模組", block=self.name)
        self.rate = 1 / self.params["tau"]

    def initialize(self, context):
        return BlockState(continuous=[self.params["initial"]])

    def outputs(self, t, u, xc, xd):
        direct = self.params["direct"]
        return (xc[0] + direct * u[0] if direct else xc[0],)

    def derivatives(self, t, u, xc, xd):
        return self.rate * (self.params["gain"] * u[0] - xc)

    def zero_crossings(self, t, u, xc, xd):
        return xc - 0.5


class Accumulator(Block):
    """x[k+1] = x[k] + a u[k]，y[k] = x[k]；狀態大小跟隨輸入。"""

    spec = BlockSpec(
        "test.accumulator",
        "累加",
        "測試",
        "離散模組",
        (dataclasses.replace(U, shape=None, feedthrough=False),),
        (dataclasses.replace(Y, shape=None),),
        (
            ParamSpec("a", "係數", 0.5),
            ParamSpec("period", "週期", 0.1, unit="s", minimum=0, exclusive_minimum=True),
        ),
    )

    def define_sample_time(self):
        return SampleTime.discrete(self.params["period"])

    def initialize(self, context):
        self.closed = False
        return BlockState(discrete=np.zeros(math.prod(context.input_shapes[0])))

    def outputs(self, t, u, xc, xd):
        return (xd,)

    def update(self, t, u, xc, xd):
        return xd + self.params["a"] * u[0]

    def terminate(self):
        self.closed = True


def test_continuous_lifecycle_matches_analytic_solution():
    block = Lag("馬達", {"gain": 2, "tau": Quantity(500, "ms"), "initial": 0.2})
    assert block.params["tau"] == 0.5
    assert not block.input_ports[0].feedthrough
    state = block.initialize(InitContext(((),)))

    def event(t, x):
        return block.zero_crossings(t, (1.0,), x, state.discrete)[0]

    solution = solve_ivp(
        lambda t, x: block.derivatives(t, (1.0,), x, state.discrete),
        (0, 2),
        state.continuous,
        rtol=1e-10,
        atol=1e-12,
        events=event,
    )

    def exact(t):
        return 2 + (0.2 - 2) * np.exp(-t / 0.5)

    measured = [
        block.outputs(t, (None,), x, state.discrete)[0]
        for t, x in zip(solution.t, solution.y.T, strict=True)
    ]
    # 求解器相對誤差設為 1e-10，累積後保守取 1e-8。
    np.testing.assert_allclose(measured, exact(solution.t), atol=1e-8)
    crossing = brentq(lambda t: exact(t) - 0.5, 0, 2, xtol=1e-14)
    assert solution.t_events[0] == pytest.approx([crossing], abs=1e-8)
    assert block.update(0, (1.0,), state.continuous, state.discrete).size == 0
    block.terminate()


def test_discrete_lifecycle_matches_difference_equation():
    block = Accumulator("計數", {"a": 0.25, "period": Quantity(9, "ms")})
    assert block.sample_time == SampleTime.discrete("0.009")
    assert block.output_shapes(((2,),)) == ((2,),)
    xd = block.initialize(InitContext(((2,),), block.sample_time.period)).discrete
    xc = np.zeros(0)
    history = []
    for k in range(5):
        t = float(k * block.sample_time.period)
        history.append(block.outputs(t, (None,), xc, xd)[0])
        xd = block.update(t, (np.array([k, 1.0]),), xc, xd)
    # 解析解：0.25 * k(k-1)/2 與 0.25 * k；係數為 2 的次方，結果應完全相等。
    np.testing.assert_array_equal(history, [[k * (k - 1) / 8, k / 4] for k in range(5)])
    assert block.derivatives(0, (None,), xc, xd).size == 0
    assert block.zero_crossings(0, (None,), xc, xd).size == 0
    block.terminate()
    assert block.closed


class BouncingBall(Block):
    """自由落體與彈跳：觸地時速度反向並乘上恢復係數；離散狀態記錄彈跳次數。"""

    spec = BlockSpec(
        "test.ball",
        "彈跳球",
        "測試",
        "連續狀態跳變",
        outputs=(PortSpec("h", "高度", unit="m"), PortSpec("n", "次數")),
        params=(ParamSpec("e", "恢復係數", 0.5, minimum=0, maximum=1),),
        sample_time=SampleTime.continuous(),
    )

    def initialize(self, context):
        return BlockState([1.0, 0.0], [0.0])

    def outputs(self, t, u, xc, xd):
        return (xc[0], xd[0])

    def derivatives(self, t, u, xc, xd):
        return np.array([xc[1], -9.81])

    def zero_crossings(self, t, u, xc, xd):
        return xc[:1]

    def _landed(self, xc):
        return xc[0] <= 1e-9 and xc[1] < 0

    def reset(self, t, u, xc, xd):
        return np.array([0.0, -self.params["e"] * xc[1]]) if self._landed(xc) else xc

    def update(self, t, u, xc, xd):
        return xd + self._landed(xc)


def test_reset_supports_state_jumps():
    block = BouncingBall("球")
    state = block.initialize(InitContext(()))
    xc, xd, t, hits = state.continuous, state.discrete, 0.0, []

    def event(t, x):
        return block.zero_crossings(t, (), x, xd)[0]

    event.terminal, event.direction = True, -1
    for _ in range(3):
        solution = solve_ivp(
            lambda t, x: block.derivatives(t, (), x, xd),
            (t, t + 2),
            xc,
            events=event,
            rtol=1e-10,
            atol=1e-12,
        )
        t, end = solution.t[-1], solution.y[:, -1]
        xc, xd = block.reset(t, (), end, xd), block.update(t, (), end, xd)
        hits.append(t)
    # 解析解：第一次落地 T = sqrt(2h/g)，之後每次滯空 2T·e^k；e = 0.5 時為 T、2T、2.5T。
    # 求解器相對誤差 1e-10，累積後保守取 1e-8。
    first = math.sqrt(2 / 9.81)
    np.testing.assert_allclose(hits, [first, 2 * first, 2.5 * first], atol=1e-8)
    assert block.outputs(t, (), xc, xd) == (0.0, 3.0)


def test_reset_keeps_state_by_default():
    xc = np.array([1.0])
    assert Lag("甲").reset(0, (1.0,), xc, np.zeros(0)) is xc


def test_feedthrough_depends_on_parameters():
    assert Lag("甲", {"direct": 1.0}).input_ports[0].feedthrough


def test_errors_name_the_block():
    with pytest.raises(ParameterError, match="型別不符") as caught:
        Lag("馬達", {"gain": "大"})
    assert caught.value.block == "馬達"
    with pytest.raises(ParameterError) as caught:
        Lag("馬達", {"speed": 1})
    assert "gain" in caught.value.fix
    with pytest.raises(ParameterError, match="時間常數為 0"):
        Lag("馬達", {"tau": 0})


def test_tune_applies_and_recomputes():
    block = Lag("甲")
    block.tune({"gain": 3, "tau": Quantity(250, "ms")})
    assert block.derivatives(0, (1.0,), np.zeros(1), np.zeros(0)) == pytest.approx([12.0])


@pytest.mark.parametrize(
    ("changes", "clue"),
    [
        ({"gain": 9, "tau": -1}, "超出範圍"),
        ({"gain": 9, "tau": 0}, "時間常數為 0"),
        ({"gain": 9, "initial": 1}, "不能在執行中調整"),
        ({"gain": 9, "direct": 1}, "直接饋通"),
        ({"gain": 9, "other": 1}, "沒有參數"),
    ],
)
def test_failed_tune_changes_nothing(changes, clue):
    block = Lag("甲", {"tau": 2})
    before = dict(block.params)
    with pytest.raises(ParameterError, match=clue):
        block.tune(changes)
    assert dict(block.params) == before
    assert block.rate == 0.5
    assert not block.input_ports[0].feedthrough


def test_params_cannot_be_changed_directly():
    with pytest.raises(TypeError):
        Lag("甲").params["gain"] = 2


class Sum(Block):
    spec = BlockSpec(
        "test.sum",
        "相加",
        "測試",
        "跟隨輸入維度",
        (PortSpec("a", "甲", shape=None), PortSpec("b", "乙", shape=None)),
        (dataclasses.replace(Y, shape=None),),
    )


@pytest.mark.parametrize(
    ("shapes", "expected"),
    [(((), ()), ()), (((), (3,)), (3,)), (((3,), ()), (3,)), (((2, 3), (2, 3)), (2, 3))],
)
def test_output_shape_follows_inputs(shapes, expected):
    assert Sum("和").output_shapes(shapes) == (expected,)


def test_mismatched_shapes_name_the_port():
    with pytest.raises(SignalError) as caught:
        Sum("和").output_shapes(((3,), (2,)))
    assert (caught.value.block, caught.value.port) == ("和", "b")


def test_missing_methods_are_reported():
    block = Sum("和")
    empty, one = np.zeros(0), np.zeros(1)
    for call, method in (
        (lambda: block.outputs(0, (1, 2), empty, empty), "outputs"),
        (lambda: block.derivatives(0, (1, 2), one, empty), "derivatives"),
        (lambda: block.update(0, (1, 2), empty, one), "update"),
    ):
        with pytest.raises(SpecError, match=f"沒有實作 {method}"):
            call()


def test_block_requires_a_valid_spec():
    class NoSpec(Block):
        pass

    with pytest.raises(SpecError, match="沒有規格"):
        NoSpec("甲")
    with pytest.raises(SpecError, match="不是 BlockSpec"):
        type("BadSpec", (Block,), {"spec": "lag"})


@pytest.mark.parametrize("value", [[[1.0]], 1.0, [float("nan")]])
def test_initial_state_must_be_finite_vector(value):
    with pytest.raises(SpecError):
        BlockState(continuous=value)


def test_initial_state_does_not_share_parameter_memory():
    initial = ParamSpec("x", "初始值", [1.0, 2.0], ParamKind.ARRAY).default
    state = BlockState(continuous=initial)
    state.continuous[0] = 5
    assert initial[0] == 1.0
