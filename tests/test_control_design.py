"""離散狀態空間、狀態回授與狀態估計模組：和手寫的逐次計算、矩陣指數及 SciPy 的獨立積分比對。

``Net``、``cart_pole`` 與 ``pendulum_model`` 取自 test_linearization.py；倒單擺只由一般的模組組成。
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.integrate
import scipy.linalg
import scipy.signal
from test_linearization import REGISTRY, G, L, M, Net, cart_pole, m, pendulum_model

from labcontrol.analysis.discretization import discretize
from labcontrol.analysis.estimation import kalman, output_feedback, place_observer, sampled_noise
from labcontrol.analysis.statefeedback import lqr, place_poles
from labcontrol.analysis.systems import state_space, transfer_function
from labcontrol.blocks.control import add_estimator, add_state_feedback
from labcontrol.blocks.linear import add_system
from labcontrol.core.block import Block
from labcontrol.core.model import Model
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)
from labcontrol.engine.compiler import CompileError, compile_model
from labcontrol.engine.linearization import equilibrium, linearize
from labcontrol.engine.simulation import Simulation

T = 0.1
FEEDBACK, ESTIMATOR = "labcontrol.control.state_feedback", "labcontrol.control.state_estimator"
SPACE = "labcontrol.discrete.state_space"


class Rows(Block):
    """每 0.1 秒依序輸出一列；只有一欄時是純量。"""

    spec = BlockSpec(
        "test.rows",
        "數列",
        "測試",
        "測試用",
        outputs=(PortSpec("y", "輸出"),),
        params=(ParamSpec("rows", "數列", [[0.0]], ParamKind.ARRAY, ndim=(2,)),),
        sample_time=SampleTime.discrete("0.1"),
    )

    def define_outputs(self):
        n = self.params["rows"].shape[1]
        return (PortSpec("y", "輸出", shape=() if n == 1 else (n,)),)

    def outputs(self, t, u, xc, xd):
        row = self.params["rows"][round(t / T)]
        return (row[0] if len(row) == 1 else row,)


REGISTRY.register([Rows], "控制設計測試")


def run(model, step, stop, watch, solver="rk4", tune=None, **options):
    """回傳時刻與各模組第一個輸出的紀錄，每筆一列。``tune`` 是 (時刻, 模組, 參數)。"""
    plan = compile_model(model)
    at = {s.ref.block_id: i for i, s in enumerate(plan.signals)}
    times, rows = [], [[] for _ in watch]

    def keep(s):
        times.append(s.time)
        for row, block in zip(rows, watch, strict=True):
            row.append(np.array(s.signals[at[block]], dtype=float).ravel())

    with Simulation(plan, step, solver, **options) as simulation:
        if tune is not None:
            time, block, changes = tune
            simulation.run(time, keep)
            simulation.tune(block, changes)
        simulation.run(stop, keep)
    return np.array(times), [np.array(row) for row in rows]


def rows(net, values):
    return net.add("test.rows", None, {"rows": np.reshape(values, (len(values), -1))})


# --- 離散狀態空間 ---


@pytest.mark.parametrize("inputs, outputs", [(1, 1), (2, 1), (1, 3), (3, 2)])
def test_discrete_state_space_matches_scipy(inputs, outputs):
    rng = np.random.default_rng(10 * inputs + outputs)
    for direct in (False, True):
        n = int(rng.integers(1, 5))
        a = rng.normal(size=(n, n)) / (2 * n)
        b, c = rng.normal(size=(n, inputs)), rng.normal(size=(outputs, n))
        d = rng.normal(size=(outputs, inputs)) * direct
        x0, u = rng.normal(size=n), rng.normal(size=(31, inputs))
        net = Net()
        params = {"a": a, "b": b, "c": c, "d": d, "initial_state": x0, "period": T}
        block, _ = net.add("discrete.state_space", None, params, u=rows(net, u))
        assert net.model.node(block).block.input_ports[0].feedthrough is direct
        _, (y,) = run(net.model, T, 3, [block])
        _, wanted, _ = scipy.signal.dlsim((a, b, c, d, T), u, x0=x0)
        assert y == pytest.approx(wanted, rel=1e-12, abs=1e-13)


def test_discrete_state_space_holds_between_samples_and_keeps_the_state_when_tuned():
    """手算：x[k+1] = 0.5 x[k] + 1；取樣在 0.05、0.25、0.45、0.65 秒，0.5 秒時把 C 改成 2。"""
    net = Net()
    params = {"a": 0.5, "initial_state": 4, "period": 0.2, "offset": 0.05}
    block, _ = net.add("discrete.state_space", None, params, u=net.const(1))
    t, (y,) = run(net.model, 0.05, 0.7, [block], tune=(0.5, block, {"c": 2}))
    at = {round(time, 2): value for time, value in zip(t, y[:, 0], strict=True)}
    assert [at[k] for k in (0.05, 0.2, 0.25, 0.4, 0.45)] == [4, 4, 3, 3, 2.5]
    assert at[0.65] == at[0.7] == 2 * 2.25


# --- 狀態回授 ---


def clip(value, low, high):
    return max(low, min(high, value))


def reference_feedback(k, follow, integral, x, r, y, limits, xi):
    """逐個元素計算，不使用矩陣運算。"""
    found = []
    for xs, rs, ys in zip(x, r, y, strict=True):
        raw = []
        for i in range(len(k)):
            total = -sum(k[i][j] * xs[j] for j in range(len(xs)))
            source = xi if integral else rs
            raw.append(total + sum(follow[i][j] * source[j] for j in range(len(rs))))
        found.append([clip(v, *lim) for v, lim in zip(raw, limits, strict=True)])
        if integral:
            for j in range(len(rs)):
                e = rs[j] - ys[j]
                stop = any(
                    (v >= high and follow[i][j] * e > 0) or (v <= low and follow[i][j] * e < 0)
                    for i, (v, (low, high)) in enumerate(zip(raw, limits, strict=True))
                )
                if not stop:
                    xi[j] += T * e
    return np.array(found)


@pytest.mark.parametrize("limit", ["none", "upper", "lower", "both"])
@pytest.mark.parametrize("integral", [False, True])
@pytest.mark.parametrize("n, inputs, commands", [(1, 1, 1), (3, 1, 1), (2, 2, 1), (4, 2, 2)])
def test_discrete_feedback_matches_the_equations(n, inputs, commands, integral, limit):
    rng = np.random.default_rng([n, inputs, commands, integral, len(limit)])
    k, follow = rng.normal(size=(inputs, n)), 3 * rng.normal(size=(inputs, commands))
    x = 4 * rng.normal(size=(61, n))
    r, y = 2 * rng.normal(size=(61, commands)), rng.normal(size=(61, commands))
    lower, upper = -1 - rng.random(inputs), 1 + rng.random(inputs)
    xi = rng.normal(size=commands)
    params = {"gain": k, "limit": limit, "lower": lower, "upper": upper}
    params |= {"timing": "discrete", "period": T, "initial_integral": xi}
    params |= (
        {"command": "integral", "integral_gain": follow} if integral else {"reference_gain": follow}
    )
    net = Net()
    ports = {"x": rows(net, x), "r": rows(net, r)}
    if integral:
        ports["y"] = rows(net, y)
    block, _ = net.add("control.state_feedback", None, params, **ports)
    _, (u,) = run(net.model, T, 6, [block])
    limits = [
        (a if limit in ("lower", "both") else -np.inf, b if limit in ("upper", "both") else np.inf)
        for a, b in zip(lower, upper, strict=True)
    ]
    wanted = reference_feedback(k, follow, integral, x, r, y, limits, list(xi))
    assert u == pytest.approx(wanted, rel=1e-12, abs=1e-12)
    if limit == "both":
        assert np.any(u == upper) or np.any(u == lower)  # 確實有到達上下限


def test_written_forms_of_the_gains():
    """純量、一維與矩陣的寫法相同；沒有接上命令時是 0。"""
    cases = [
        ({"gain": 2, "reference_gain": 3}, 5, 7, [-10 + 21]),
        ({"gain": [2, 1], "reference_gain": 3}, [5, 1], 7, [-11 + 21]),
        ({"gain": [2, 1], "reference_gain": [3, 4]}, [5, 1], [7, 1], [-11 + 25]),
        ({"gain": [[2], [1]], "reference_gain": [3, 4]}, 5, 7, [-10 + 21, -5 + 28]),
        ({"gain": [[2], [1]]}, 5, 7, [-10, -5]),
        ({"gain": 2, "reference_gain": 3}, 5, None, [-10]),
        ({"gain": [2, 1], "reference_gain": [3, 4]}, [5, 1], None, [-11]),
    ]
    for params, x, r, wanted in cases:
        net = Net()
        ports = {"x": net.const(x)} | ({} if r is None else {"r": net.const(r)})
        block, _ = net.add("control.state_feedback", None, params, **ports)
        _, (u,) = run(net.model, 0.1, 0.1, [block])
        assert u[-1].tolist() == wanted


def test_continuous_feedback_matches_the_matrix_exponential():
    plant = state_space([[0, 1], [2, -0.5]], [0, 1.5], np.eye(2))
    design = lqr(plant, [5, 1], 0.3, tracked=0, integral_weight=8)
    net = Net()
    motion = add_system(net.model, plant, "受控體", initial_state=[0.4, -1])
    place, _ = net.add("logic.split", None, {"sizes": [1, 1]}, u=(motion, "y"))
    control = add_state_feedback(net.model, design, "控制器")
    for source, target in [
        ((motion, "y"), (control, "x")),
        ((place, "y1"), (control, "y")),
        (net.const(0.7), (control, "r")),
        ((control, "u"), (motion, "u")),
    ]:
        net.model.connect(source, target)
    t, (x, u) = run(net.model, 0.01, 4, [motion, control], "rk45", rtol=1e-11, atol=1e-13)
    loop = design.closed_loop
    steady = -np.linalg.solve(loop.a, loop.b[:, 0] * 0.7)
    wanted = [steady + scipy.linalg.expm(loop.a * s) @ ([0.4, -1, 0] - steady) for s in t]
    assert x == pytest.approx(np.array(wanted)[:, :2], abs=1e-8)
    whole = np.append(-design.gain[0], design.integral_gain[0])
    assert u[:, 0] == pytest.approx(np.array(wanted) @ whole, abs=1e-7)


def test_continuous_integral_pauses_at_the_limit_like_piecewise_integration():
    """受控體是積分，命令太大而到達上限。

    到達上限後 u = 1，積分只在不超出上限的範圍內增加，因此 ki xi = 1 + k x；直到 ki e = k u，
    也就是 x = r - k / ki，之後才離開上限。各段以 SciPy 積分，誤差和步長成正比。
    """
    k, ki, high = 1.5, 6.0, 1.0
    net = Net()
    r = net.add("sources.step", None, {"step_time": 3, "initial_value": 1.6, "final_value": 0.3})
    plant = net.integral("水位")
    params = {"gain": k, "command": "integral", "integral_gain": ki}
    params |= {"limit": "both", "lower": -5, "upper": high}
    control = net.add("control.state_feedback", None, params, x=plant, r=r, y=plant)
    net.feed(control, plant)
    options = {"rtol": 1e-11, "atol": 1e-13}

    def free(_, z, target):
        return [-k * z[0] + ki * z[1], target - z[0]]

    def reach(_, z, target):
        return -k * z[0] + ki * z[1] - high

    reach.terminal, reach.direction = True, 1
    first = scipy.integrate.solve_ivp(
        free, (0, 3), [0, 0], args=(1.6,), events=reach, dense_output=True, **options
    )
    start, leave = first.t[-1], 1.6 - k / ki
    end = start + (leave - first.y[0, -1]) / high
    second = scipy.integrate.solve_ivp(
        free, (end, 3), [leave, (high + k * leave) / ki], args=(1.6,), dense_output=True, **options
    )
    third = scipy.integrate.solve_ivp(
        free, (3, 6), second.y[:, -1], args=(0.3,), dense_output=True, **options
    )
    assert 0 < start < end < 2
    for solver in ("rk4", "rk45"):
        errors = []
        for step in ("0.004", "0.002"):
            t, (x, u) = run(net.model, step, 6, [plant[0], control[0]], solver)
            wanted = np.piecewise(
                t,
                [t < start, (t >= start) & (t < end), (t >= end) & (t < 3), t >= 3],
                [
                    lambda v: first.sol(v)[0],
                    lambda v: first.y[0, -1] + (v - start) * high,
                    lambda v: second.sol(v)[0],
                    lambda v: third.sol(v)[0],
                ],
            )
            errors.append(np.abs(x[:, 0] - wanted).max())
            assert u.max() == high
        assert errors[1] < 5e-3 and errors[1] < 0.7 * errors[0]


# --- 狀態估計 ---


@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize("inputs, measured", [(1, [0]), (1, [2, 0]), (2, [1]), (2, [2, 0, 1])])
def test_discrete_estimator_matches_correct_then_predict(inputs, measured, current):
    rng = np.random.default_rng([inputs, *measured, current])
    a = rng.normal(size=(3, 3)) / 2
    b, c, d = rng.normal(size=(3, inputs)), rng.normal(size=(3, 3)), rng.normal(size=(3, inputs))
    plant = state_space(a, b, c, d, T)
    design = place_observer(plant, [0.2, 0.3, 0.4], measured, current)
    u, y = rng.normal(size=(31, inputs)), rng.normal(size=(31, len(measured)))
    net = Net()
    block = add_estimator(net.model, design, "估計", initial_state=[1, 2, 3])
    for port, source in (("u", rows(net, u)), ("y", rows(net, y))):
        net.model.connect(source, (block, port))
    assert [p.feedthrough for p in net.model.node(block).block.input_ports] == [current, current]
    _, (found,) = run(net.model, T, 3, [block])
    predicted, wanted = np.array([1.0, 2, 3]), []
    for uk, yk in zip(u, y, strict=True):
        wrong = yk - c[measured] @ predicted - d[measured] @ uk
        if current:
            estimate = predicted + design.update_gain @ wrong
            predicted = a @ estimate + b @ uk
        else:
            estimate = predicted
            predicted = a @ predicted + b @ uk + design.gain @ wrong
        wanted.append(estimate)
    assert found == pytest.approx(np.array(wanted), rel=1e-10, abs=1e-11)


def test_continuous_estimator_error_vanishes_like_the_matrix_exponential():
    plant = state_space([[0, 1], [-4, 0.2]], [[0, 1], [1, 0]], [[1, 0]], [[0.5, 0]])
    design = kalman(plant, [0.1, 1], 0.01)
    net = Net()
    u = net.add("logic.merge", None, {"inputs": 2}, u1=net.const(0.3),
                u2=net.add("sources.sine", None, {"frequency": 0.7}))  # fmt: skip
    both = state_space(plant.a, plant.b, np.vstack([np.eye(2), plant.c]), np.vstack([np.zeros((2, 2)), plant.d]))  # fmt: skip
    motion = add_system(net.model, both, initial_state=[1, -2])
    apart, _ = net.add("logic.split", None, {"sizes": [2, 1]}, u=(motion, "y"))
    block = add_estimator(net.model, design, initial_state=[0.5, 0])
    for source, target in [(u, (motion, "u")), (u, (block, "u")), ((apart, "y2"), (block, "y"))]:
        net.model.connect(source, target)
    t, (state, estimate) = run(net.model, 0.02, 2, [motion, block], "rk45", rtol=1e-11, atol=1e-13)
    decay = plant.a - design.gain @ plant.c
    wanted = [scipy.linalg.expm(decay * s) @ [0.5, -2] for s in t]
    assert state[:, :2] - estimate == pytest.approx(np.array(wanted), abs=1e-8)


# --- 倒單擺：非線性的受控體由一般的模組組成 ---

UPRIGHT = [[0, 1, 0, 0], [0, 0, -m * G / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * G / (M * L), 0]]
PUSH = [0, 1 / M, 0, -1 / (M * L)]
PLANT = state_space(UPRIGHT, PUSH, [[1, 0, 0, 0], [0, 0, 1, 0]])
START = (0.0, 0.0, 0.12, 0.0)
WEIGHTS = ([25, 0, 100, 0], 0.01)


def balanced(feedback, estimator, target, disturbance=0.0, start=START, **limits):
    """位置與角度 → 狀態估計 → 狀態回授 → 推力；另有加在推力上的固定干擾。"""
    net = Net()
    net.model = pendulum_model(start)
    names = {node.name: path for path, _, node in net.model.walk()}
    force = names["推力"]
    for link in [c for c in net.model.connections if c.source.block_id == force]:
        net.model.disconnect(link.target)
        users = link.target
    net.model.remove(force)
    observer = add_estimator(net.model, estimator, "狀態估計")
    control = add_state_feedback(net.model, feedback, "狀態回授", **limits)
    place, angle = (names["位置"], "y"), (names["角度"], "y")
    seen = net.add("logic.merge", None, {"inputs": 2}, u1=place, u2=angle)
    net.model.connect(seen, (observer, "y"))
    net.model.connect((control, "u"), (observer, "u"))
    net.model.connect((observer, "x"), (control, "x"))
    net.model.connect(net.const(target, "命令"), (control, "r"))
    if feedback.integral_gain is not None:
        net.model.connect(place, (control, "y"))
    net.model.connect(net.sum("++", (control, "u"), net.const(disturbance), name="合力"), users)
    motion = [names[n] for n in ("位置", "速度", "角度", "角速度")]
    return net.model, motion, observer, control


@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize("integral", [False, True])
def test_sampled_controller_balances_the_nonlinear_pendulum(integral, current):
    """推力到達上限並有固定的干擾，每次取樣之間以 SciPy 獨立積分非線性的方程式。"""
    period, high, push = 0.01, 6.0, 0.4
    sampled = discretize(PLANT, period).system
    noise = sampled_noise(PLANT, 0.01, period, noise_input=PLANT.b)
    f = lqr(sampled, *WEIGHTS, tracked=0, integral_weight=50 if integral else None)
    e = kalman(sampled, noise, [1e-6, 2.5e-5], current=current)
    model, motion, observer, control = balanced(f, e, 0.2, push, lower=-high, upper=high)
    t, found = run(model, 0.001, 6, [*motion, observer, control])
    every = slice(None, None, 10)
    assert t[every] == pytest.approx(np.arange(601) * period)

    x, predicted, total = np.array(START), np.zeros(4), 0.0
    states, estimates, forces = [], [], []
    for _ in range(601):
        y = x[[0, 2]]
        wrong = y - predicted[[0, 2]]
        estimate = predicted + e.update_gain @ wrong if current else predicted
        reference = f.integral_gain[0, 0] * total if integral else f.reference_gain[0, 0] * 0.2
        raw = float(-f.gain[0] @ estimate + reference)
        force = clip(raw, -high, high)
        if integral:
            error = 0.2 - y[0]
            rising = f.integral_gain[0, 0] * error
            if not ((raw >= high and rising > 0) or (raw <= -high and rising < 0)):
                total += period * error
        states.append(x)
        estimates.append(estimate)
        forces.append(force)
        predicted = sampled.a @ predicted + sampled.b[:, 0] * force + e.gain @ wrong
        x = scipy.integrate.solve_ivp(
            lambda _, z, f=force: cart_pole(z, f + push),
            (0, period), x, "DOP853", rtol=1e-11, atol=1e-13,
        ).y[:, -1]  # fmt: skip
    states, forces = np.array(states), np.array(forces)
    assert np.hstack(found[:4])[every] == pytest.approx(states, abs=1e-8)
    assert found[4][every] == pytest.approx(np.array(estimates), abs=1e-6)
    assert found[5][every, 0] == pytest.approx(forces, abs=1e-6)
    assert np.abs(forces).max() == high  # 確實有到達上限
    assert abs(states[-1, 2]) < 0.02  # 仍然直立
    if integral:  # 積分消除干擾造成的誤差
        assert states[-1, 0] == pytest.approx(0.2, abs=0.02)


def test_continuous_controller_balances_the_nonlinear_pendulum():
    f = lqr(PLANT, *WEIGHTS, tracked=0, integral_weight=50)
    e = place_observer(PLANT, [-20, -22, -24, -26])
    model, motion, observer, control = balanced(f, e, 0.2)
    t, found = run(model, 0.01, 5, [*motion, observer, control], "rk45", rtol=1e-10, atol=1e-12)

    def slopes(_, z):
        x, estimate, total = z[:4], z[4:8], z[8]
        u = float(-f.gain[0] @ estimate + f.integral_gain[0, 0] * total)
        wrong = x[[0, 2]] - estimate[[0, 2]]
        move = np.array(UPRIGHT) @ estimate + np.array(PUSH) * u + e.gain @ wrong
        return np.concatenate([cart_pole(x, u), move, [0.2 - x[0]]])

    exact = scipy.integrate.solve_ivp(
        slopes, (0, 5), [*START, 0, 0, 0, 0, 0], "DOP853", t_eval=t, rtol=1e-11, atol=1e-13
    ).y.T
    assert np.hstack(found[:4]) == pytest.approx(exact[:, :4], abs=1e-6)
    assert found[4] == pytest.approx(exact[:, 4:8], abs=1e-5)
    # 在平衡點線性化：由推力的干擾到位置與角度，和設計時的預測相同
    whole = output_feedback(f, e).disturbance
    model, *_ = balanced(f, e, 0.0, start=(0.0,) * 4)
    result = linearize(model, "合力", ["位置", "角度"], equilibrium(model), closed=True)
    for at in (0.3j, 1 + 2j, 8j):
        assert result.system.evaluate(at) == pytest.approx(whole.evaluate(at), rel=1e-5)
    assert np.sort(result.system.poles.real) == pytest.approx(np.sort(whole.poles.real), rel=1e-4)


def test_two_blocks_equal_the_single_controller():
    """由狀態估計與狀態回授組成的控制器，和 ``output_feedback`` 的 ``controller`` 相同。"""
    sampled = discretize(PLANT, T / 5).system
    f = lqr(sampled, *WEIGHTS, tracked=0, integral_weight=50)
    e = kalman(sampled, 1e-4, [1e-6, 2.5e-5])
    rng = np.random.default_rng(3)
    r, y = 0.1 * rng.normal(size=(21, 1)), 0.01 * rng.normal(size=(21, 2))
    net = Net()
    command, seen = rows(net, r), rows(net, y)
    apart, _ = net.add("logic.split", None, {"sizes": [1, 1]}, u=seen)
    observer, control = add_estimator(net.model, e), add_state_feedback(net.model, f)
    parts = {"u1": command, "u2": (apart, "y1"), "u3": (apart, "y2")}
    both = net.add("logic.merge", None, {"inputs": 3}, **parts)
    single = add_system(net.model, output_feedback(f, e).controller)
    for source, target in [
        (seen, (observer, "y")),
        ((control, "u"), (observer, "u")),
        ((observer, "x"), (control, "x")),
        (command, (control, "r")),
        ((apart, "y1"), (control, "y")),
        (both, (single, "u")),
    ]:
        net.model.connect(source, target)
    _, (u, wanted) = run(net.model, "0.02", 2, [control, single])
    assert np.abs(wanted).max() > 1
    assert u == pytest.approx(wanted, rel=1e-8, abs=1e-9)


# --- 由設計的結果建立 ---


def test_designs_become_blocks_with_the_same_numbers():
    model = Net().model
    sampled = discretize(PLANT, 0.02).system
    f = place_poles(sampled, [0.9, 0.91, 0.92, 0.93], tracked=0)
    block = model.node(add_state_feedback(model, f, upper=3)).block
    assert np.array_equal(block.params["gain"], f.gain)
    assert np.array_equal(block.params["reference_gain"], f.reference_gain)
    assert (block.params["limit"], block.params["upper"], block.params["period"]) == (
        "upper",
        3,
        0.02,
    )
    assert [p.name for p in block.input_ports] == ["x", "r"]
    both = model.node(add_state_feedback(model, f, lower=-1, upper=3)).block
    assert (both.params["limit"], both.params["lower"]) == ("both", -1)
    # 沒有可以跟隨命令的輸出：命令沒有作用
    speed = state_space([[0, 1], [0, 0]], [0, 1], [0, 1])
    lone = model.node(add_state_feedback(model, lqr(speed, 1, 1), lower=-1)).block
    assert not lone.params["reference_gain"].any() and lone.params["timing"] == "continuous"
    assert lone.params["limit"] == "lower" and not lone.input_ports[1].feedthrough
    # 量測的順序和輸出不同
    e = kalman(sampled, 1e-4, [1, 2], measured=[1, 0], current=False)
    found = model.node(add_estimator(model, e, initial_state=0.1)).block.params
    assert np.array_equal(found["c"], sampled.c[[1, 0]]) and found["current"] is False
    assert np.array_equal(found["gain"], e.gain) and found["initial_state"] == 0.1
    system = model.node(add_system(model, PLANT)).block
    assert system.spec.type_id == "labcontrol.continuous.state_space"


def test_system_without_states_is_refused():
    with pytest.raises(ParameterError, match="沒有狀態"):
        add_system(Net().model, transfer_function([2], [1]))


# --- 執行中調整與錯誤的輸入 ---


def test_gains_can_be_changed_while_running():
    """手算：0.5 秒前後的增益不同，累積的誤差（每次 0.1 × 1）保持不變。"""
    net = Net()
    params = {"command": "integral", "timing": "discrete", "period": T}
    ports = {"x": net.const(1), "r": net.const(1), "y": net.const(0)}
    block, _ = net.add("control.state_feedback", None, params, **ports)
    _, (u,) = run(net.model, T, 1, [block], tune=(0.5, block, {"gain": 2, "integral_gain": 10}))
    wanted = [-1 + 0.1 * k if k <= 5 else -2 + 10 * 0.1 * k for k in range(11)]
    assert u[:, 0] == pytest.approx(wanted)


@pytest.mark.parametrize(
    ("kind", "params", "message"),
    [
        (FEEDBACK, {"gain": [[1, 2], [3, 4]], "reference_gain": [[1, 2]]}, "命令的倍率"),
        (FEEDBACK, {"gain": [[1], [2]], "command": "integral"}, "積分的增益"),
        (FEEDBACK, {"initial_integral": [1, 2]}, "誤差積分的初始值」是長度 2"),
        (FEEDBACK, {"upper": [1, 2]}, "輸出有 1 個"),
        (FEEDBACK, {"limit": "both", "lower": 1}, "沒有小於"),
        (ESTIMATOR, {"gain": [1, 2]}, "估計的增益"),
        (ESTIMATOR, {"b": [1, 2]}, "參數「B」"),
        (ESTIMATOR, {"initial_state": [1, 2]}, "狀態有 1 個"),
        (ESTIMATOR, {"gain": -1}, "愈來愈大"),
        (ESTIMATOR, {"a": 1.5, "timing": "discrete", "gain": 0.1}, "愈來愈大"),
        (ESTIMATOR, {"a": 1e200, "timing": "discrete", "gain": 1e200}, "太大"),
        (SPACE, {"a": [[1, 2]]}, "參數「A」"),
        (SPACE, {"d": [[1, 2]]}, "參數「D」"),
        (SPACE, {"initial_state": [1, 2]}, "狀態有 1 個"),
        (SPACE, {"offset": 0.1}, "取樣偏移"),
    ],
)
def test_wrong_parameters_are_explained(kind, params, message):
    with pytest.raises(ParameterError, match=message) as caught:
        Model(REGISTRY).add(kind, "受測", params)
    assert caught.value.fix and caught.value.block == "受測"


def test_estimator_error_that_never_grows_is_allowed():
    """沒有使用量測的積分：誤差保持不變，可以使用。"""
    for timing, a in (("continuous", 0.0), ("discrete", 1.0)):
        Model(REGISTRY).add(ESTIMATOR, None, {"a": a, "gain": 0, "timing": timing})


def test_wrong_connections_are_explained():
    net = Net()
    with pytest.raises(SignalError, match="長度 2"):
        net.add("control.state_feedback", None, {"gain": [1, 2]}, x=net.const([1, 2, 3]))
    block = net.model.node(net.model.add(ESTIMATOR)).block
    with pytest.raises(ParameterError, match="會改變埠"):
        block.tune({"a": np.zeros((2, 2)), "b": [1, 1], "c": [1, 1], "gain": [1, 1]})
    assert block.params["a"].shape == (1, 1)


def test_direct_effect_with_the_same_measurement_forms_a_loop():
    """輸入立刻影響量測，估計又使用這一次的量測：指出代數迴路，current=False 時可以執行。"""
    for current in (True, False):
        net = Net()
        shared = {"timing": "discrete", "period": T}
        params = {"a": 0.5, "d": 1, "gain": 0.2, "current": current, **shared}
        observer = net.add("control.state_estimator", "估計", params, y=net.const(1))
        control = net.add("control.state_feedback", "控制器", shared, x=observer)
        net.feed(control, observer)
        if current:
            with pytest.raises(CompileError, match="代數迴路"):
                compile_model(net.model)
        else:
            compile_model(net.model)


def test_variable_step_stops_where_the_output_reaches_the_limit():
    """x = 1 - exp(-t)、u = 2x，上限是 1：在 ln 2 秒到達。"""
    net = Net()
    x = net.add("continuous.transfer_function", None, u=net.const(1))
    params = {"gain": -2, "limit": "upper"}
    block, _ = net.add("control.state_feedback", None, params, x=x)
    t, (u,) = run(net.model, 0.5, 2, [block], "rk45", rtol=1e-10, atol=1e-12)
    assert np.abs(t - np.log(2)).min() < 1e-8
    assert u[:, 0] == pytest.approx(np.minimum(1, 2 - 2 * np.exp(-t)), abs=1e-8)


def test_ports_that_do_not_act_at_once_can_close_a_loop():
    block = Model(REGISTRY)
    integral = block.node(block.add(FEEDBACK, None, {"command": "integral"})).block
    assert [p.feedthrough for p in integral.input_ports] == [True, False, False]
    still = block.node(block.add(ESTIMATOR, None, {"gain": 0, "timing": "discrete"})).block
    assert [p.feedthrough for p in still.input_ports] == [False, False]


def test_initial_integral_of_a_continuous_controller():
    net = Net()
    params = {"command": "integral", "integral_gain": [2, 3], "initial_integral": [0.5, 4]}
    ports = {"x": net.const(1), "r": net.const([1, 1]), "y": net.const([1, 1])}
    block, _ = net.add("control.state_feedback", None, params, **ports)
    _, (u,) = run(net.model, 0.1, 0.2, [block])
    assert u[:, 0] == pytest.approx([-1 + 1 + 12] * 3)


def test_one_state_with_two_measurements_accepts_a_plain_list():
    params = {"c": [[1], [2]], "gain": [0.1, 0.2]}
    block = Model(REGISTRY)
    assert block.node(block.add(ESTIMATOR, None, params)).block.input_ports[1].shape == (2,)


@pytest.mark.parametrize("period", [0.01, 0.05, 1 / 3])
def test_sampled_system_keeps_its_period(period):
    model = Net().model
    block = model.node(add_system(model, discretize(PLANT, period).system)).block
    assert block.params["period"] == period


def test_example_in_the_user_guide(capsys):
    text = (Path(__file__).parents[1] / "docs" / "USER_GUIDE.md").read_text("utf-8")
    section = text.split("\n## 把控制器加入模型\n")[1].split("\n## ")[0]
    code = section.split("```python\n")[1].split("```")[0]
    shown = section.split("```text\n")[1].split("```")[0]
    exec(compile(code, "USER_GUIDE.md", "exec"), {})
    assert capsys.readouterr().out == shown
