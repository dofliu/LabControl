"""位置伺服模組。預期值由 SciPy 逐段積分、有理數或手算的時刻取得，不使用被測的算式。"""

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from test_mechanical import Net, tight

from labcontrol.blocks.library import load_library
from labcontrol.core.block import InitContext
from labcontrol.core.model import Model
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import DivergenceError, Simulation

LIBRARY = load_library()
SERVO = "labcontrol.actuators.position_servo"
# 1 ms 對應 0 rad、2 ms 對應 1 rad，因此 1 µs 對應 1 mrad；其餘數值也方便手算。
EASY = {
    "pulse_low": 1e-3,
    "angle_low": 0.0,
    "pulse_high": 2e-3,
    "angle_high": 1.0,
    "lower": -0.5,
    "upper": 1.5,
    "max_speed": 2.0,
}
SOLVERS = ["euler", "rk4", "rk45", "dop853", "radau"]


def steps_model(params, initial, *steps):
    """脈寬由 ``initial`` 開始，在各時刻加上一個變化量；回傳模型與伺服機的識別碼。"""
    model = Model(LIBRARY)
    servo = model.add(SERVO, "伺服", params)
    total = model.add("labcontrol.math.sum", "脈寬", {"signs": "+" * (len(steps) + 1)})
    base = model.add("labcontrol.sources.constant", "開始", {"value": initial})
    model.connect((base, "y"), (total, "u1"))
    for i, (time, change) in enumerate(steps, 2):
        source = model.add(
            "labcontrol.sources.step", f"步階{i}", {"step_time": time, "final_value": change}
        )
        model.connect((source, "y"), (total, f"u{i}"))
    model.connect((total, "y"), (servo, "u"))
    return model, servo


def run(model, servo, step, stop, solver="rk4", on_step=None, **options):
    """回傳時刻與角度的紀錄。"""
    plan = compile_model(model)
    index = next(i for i, s in enumerate(plan.signals) if s.ref.block_id == servo)
    rows = []

    def record(simulation):
        rows.append((simulation.time, simulation.signals[index]))
        if on_step is not None:
            on_step(simulation)

    with Simulation(plan, step, solver, **options) as simulation:
        simulation.run(stop, record)
    return np.array(rows).T


def at(record, time):
    """紀錄中某一時刻的角度；該時刻必須存在。"""
    (index,) = np.flatnonzero(np.isclose(record[0], time, rtol=0, atol=1e-12))[-1:]
    return record[1][index]


# --- 和 SciPy 獨立積分比對 ---


def scipy_reference(p, pulse, times):
    """每個更新週期以 ``solve_ivp`` 積分固定的速度，並以事件找出到達的時刻。"""
    angle = goal = p["initial_angle"]
    found = np.empty(len(times))
    found[times <= p["offset"]] = angle
    count = 0
    while (begin := p["offset"] + count * p["period"]) < times[-1]:
        end = begin + p["period"]
        share = (pulse(begin) - p["pulse_low"]) / (p["pulse_high"] - p["pulse_low"])
        wanted = p["angle_low"] * (1 - share) + p["angle_high"] * share
        wanted = float(np.clip(wanted, p["lower"], p["upper"]))
        band = p["dead_band"] / (p["pulse_high"] - p["pulse_low"])
        band *= abs(p["angle_high"] - p["angle_low"])
        if angle != goal or abs(wanted - angle) > band:
            goal = wanted
        inside = (times > begin) & (times <= end + 1e-12)
        if angle == goal:
            found[inside] = angle
        else:
            direction = np.sign(goal - angle)

            def reached(t, y, goal=goal):
                return y[0] - goal

            reached.terminal = True
            solution = solve_ivp(
                lambda t, y, v=direction * p["max_speed"]: [v],
                (begin, end),
                [angle],
                events=reached,
                dense_output=True,
                rtol=1e-12,
                atol=1e-13,
            )
            stop = solution.t[-1]
            found[inside] = [solution.sol(min(t, stop))[0] for t in times[inside]]
            angle = goal if solution.status == 1 else solution.y[0, -1]
        count += 1
    return found


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize("seed", range(8))
def test_random_servo_follows_scipy(seed, solver):
    rng = np.random.default_rng(seed)
    p = {
        "pulse_low": rng.uniform(0.4e-3, 1e-3),
        "pulse_high": rng.uniform(1.8e-3, 2.6e-3),
        "angle_low": rng.uniform(-2, -0.5),
        "angle_high": rng.uniform(0.5, 2),
        "lower": -1.1,
        "upper": rng.uniform(0.7, 1.2),
        "max_speed": rng.uniform(2, 15),
        "dead_band": rng.uniform(0, 60e-6),
        "period": float(rng.choice([0.01, 0.02, 0.025])),
        "offset": float(rng.choice([0, 0.003, 0.007])),
        "initial_angle": rng.uniform(-0.5, 0.5),
    }
    if seed % 2:  # 轉動方向相反
        p["angle_low"], p["angle_high"] = p["angle_high"], p["angle_low"]
    hertz, phase = rng.uniform(0.3, 2), rng.uniform(0, 6)
    model = Model(LIBRARY)
    wave = {"bias": 1.5e-3, "amplitude": 0.9e-3, "frequency": hertz, "phase": phase}
    source = model.add("labcontrol.sources.sine", "脈寬", wave)
    servo = model.add(SERVO, "伺服", p)
    model.connect((source, "y"), (servo, "u"))
    time, angle = run(model, servo, "0.001", 1, solver)

    def pulse(t):
        return 1.5e-3 + 0.9e-3 * math.sin(math.tau * hertz * t + phase)

    expected = scipy_reference(p, pulse, time)
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-9)
    assert np.ptp(expected) > 0.5
    speed = np.abs(np.diff(angle)[np.diff(time) > 1e-6] / np.diff(time)[np.diff(time) > 1e-6])
    assert speed.max() == pytest.approx(p["max_speed"], rel=1e-6)  # 確實受到速度限制


# --- 解析的時刻 ---


@pytest.mark.parametrize("solver", SOLVERS)
def test_step_waits_for_the_next_update_then_moves_at_constant_speed(solver):
    # 0.105 s 改變脈寬，0.12 s 才讀到；0.6 rad 以 2 rad/s 轉動，0.42 s 到達。
    model, servo = steps_model(EASY, 1e-3, (0.105, 0.6e-3))
    time, angle = run(model, servo, "0.005", "0.6", solver)
    expected = np.interp(time, [0.12, 0.42], [0, 0.6])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("solver", ["rk45", "radau"])
def test_variable_step_stops_at_updates_and_arrival(solver):
    model, servo = steps_model({**EASY, "offset": 0.004}, 1e-3, (0.0, 0.1234e-3))
    time, angle = run(model, servo, "0.5", "0.5", solver)
    updates = [float(Fraction(4, 1000) + n * Fraction(20, 1000)) for n in range(25)]
    assert set(updates) <= set(time)
    arrival = 0.004 + 0.1234 / 2
    np.testing.assert_allclose(np.setdiff1d(time, updates), [0, arrival, 0.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(angle, np.interp(time, [0.004, arrival], [0, 0.1234]), atol=1e-12)


def test_downstream_integration_across_updates_and_arrival():
    """角度的積分是分段的二次式，和手算的面積比對。"""
    model, servo = steps_model(EASY, 1e-3, (0.05, 0.5e-3))
    area = model.add("labcontrol.continuous.integrator", "面積")
    model.connect((servo, "y"), (area, "u"))
    _, value = run(model, area, 1, 1, "dop853", rtol=1e-10, atol=1e-12)
    # 0.06 s 開始，0.31 s 到達 0.5 rad。
    assert value[-1] == pytest.approx(0.5 * 0.25 / 2 + 0.5 * 0.69, abs=1e-10)


def test_update_times_do_not_drift():
    servo = LIBRARY.get(SERVO)("伺服", {"period": 0.003, "offset": 0.001})
    time = 0.0
    for n in range(20000):
        time = servo.next_jump(time)
        assert time == float(Fraction(1, 1000) + n * Fraction(3, 1000))
    late = float(Fraction(1, 1000) + 10**9 * Fraction(3, 1000))
    assert servo.next_jump(math.nextafter(late, 0)) == late < servo.next_jump(late)
    # 時刻很大時，以除法估計的編號會因捨入多一次。
    servo = LIBRARY.get(SERVO)("伺服", {"period": 0.0138, "offset": 0.0016})
    late = float(Fraction(16, 10000) + 293970699566 * Fraction(138, 10000))
    assert servo.next_jump(math.nextafter(late, 0)) == late < servo.next_jump(late)


def test_fixed_step_between_updates_reads_at_the_following_step():
    # 更新在 0.02 s，步長 0.015 s，因此到 0.03 s 才讀取。
    model, servo = steps_model(EASY, 1e-3, (0.001, 0.5e-3))
    time, angle = run(model, servo, "0.015", "0.45")
    np.testing.assert_allclose(angle, np.interp(time, [0.03, 0.28], [0, 0.5]), atol=1e-12)


def test_step_longer_than_the_period_skips_updates():
    model, servo = steps_model({**EASY, "max_speed": 1.0}, 1e-3, (0.1, 0.5e-3))
    time, angle = run(model, servo, "0.1", 1)
    np.testing.assert_allclose(angle, np.interp(time, [0.1, 0.6], [0, 0.5]), atol=1e-12)


# --- 死區、範圍與沒有脈波 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_dead_band_compares_with_the_angle_where_it_stopped(solver):
    params = {**EASY, "dead_band": 10e-6}
    changes = [10e-6, 1e-6, -10e-6, -1e-6, 6e-6, 6e-6]
    steps = [(0.1 * (i + 1), change) for i, change in enumerate(changes)]
    model, servo = steps_model(params, 1e-3, *steps)
    record = run(model, servo, "0.01", "0.7", solver)
    # 剛好等於死區不動；累積超過後，轉到最新的位置，兩個方向相同。
    expected = [0, 0, 0.011, 0.011, 0.0, 0.0, 0.012]
    found = [at(record, 0.1 * i + 0.09) for i in range(7)]
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)


def test_dead_band_does_not_apply_while_moving():
    params = {**EASY, "dead_band": 50e-6}
    # 0.1 s 開始轉向 0.5 rad；0.2 s 時在 0.2 rad，改為 0.23 rad，差距小於死區仍照新的目標。
    model, servo = steps_model(params, 1e-3, (0.1, 0.5e-3), (0.2, -0.27e-3))
    record = run(model, servo, "0.01", "0.5")
    assert at(record, 0.2) == pytest.approx(0.2, abs=1e-12)
    assert at(record, 0.5) == pytest.approx(0.23, abs=1e-12)


def test_arrival_exactly_at_an_update_counts_as_stopped():
    # 0.7 rad 以 7 rad/s 轉動，剛好在更新的時刻到達；之後的小變化在死區內。
    params = {**EASY, "max_speed": 7.0, "dead_band": 10e-6}
    model, servo = steps_model(params, 1e-3, (0.02, 0.7e-3), (0.12, 5e-6))
    record = run(model, servo, "0.01", "0.5")
    assert at(record, 0.5) == pytest.approx(0.7, abs=1e-9)


def test_angle_limits_and_reversed_direction():
    params = {**EASY, "angle_low": 1.0, "angle_high": 0.0, "initial_angle": 0.5}
    model, servo = steps_model(params, 1.5e-3, (0.1, -0.2e-3), (0.6, -1e-3), (1.2, 2.1e-3))
    record = run(model, servo, "0.01", "2.6")
    assert at(record, 0.05) == 0.5
    assert at(record, 0.59) == pytest.approx(0.7, abs=1e-12)  # 脈寬變短，角度變大
    assert at(record, 1.19) == 1.5  # 停在上限
    assert at(record, 2.6) == pytest.approx(-0.4, abs=1e-12)  # 超出兩個脈寬時依同一直線換算


@pytest.mark.parametrize("missing", [0.0, -1e-3])
def test_without_pulses_it_stops_where_it_is(missing):
    model, servo = steps_model(EASY, 1.8e-3, (0.2, missing - 1.8e-3), (0.5, 1.3e-3 - missing))
    record = run(model, servo, "0.01", 1)
    # 0 s 起以 2 rad/s 轉動，0.2 s 沒有脈波時停在 0.4 rad，恢復後轉到 0.3 rad。
    assert at(record, 0.2) == at(record, 0.5) == pytest.approx(0.4, abs=1e-12)
    assert at(record, 1) == pytest.approx(0.3, abs=1e-12)


def test_starts_at_the_initial_angle_without_pulses():
    model, servo = steps_model({**EASY, "initial_angle": 0.3}, 0.0)
    assert set(run(model, servo, "0.01", "0.2")[1]) == {0.3}


# --- 執行中調整 ---


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_tuning_speed_does_not_change_the_past(solver):
    model, servo = steps_model(EASY, 2e-3)
    seen = []

    def tune(simulation):
        if simulation.time == 0.13 and not seen:  # 不在更新的時刻
            before = simulation.signals
            simulation.tune(servo, {"max_speed": 0.5})
            assert simulation.signals == before  # 調整的瞬間角度不跳動
            seen.append(True)

    time, angle = run(model, servo, "0.01", 2, solver, tune)
    expected = np.interp(time, [0, 0.13, 0.13 + 0.74 / 0.5], [0, 0.26, 1])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-12)
    assert seen


def test_tuning_limits_and_calibration_takes_effect_at_the_next_update():
    model, servo = steps_model(EASY, 1.8e-3)

    def tune(simulation):
        if simulation.step_count == 51:  # 0.51 s，已停在 0.8 rad
            simulation.tune(servo, {"upper": 0.6})
        if simulation.step_count == 101:
            simulation.tune(servo, {"upper": 1.5, "angle_high": 0.5})

    record = run(model, servo, "0.01", "1.5", on_step=tune)
    assert at(record, 0.5) == pytest.approx(0.8, abs=1e-12)
    assert at(record, 0.52) == pytest.approx(0.8, abs=1e-12)
    assert at(record, 0.53) == pytest.approx(0.78, abs=1e-12)
    assert at(record, 1.0) == 0.6
    assert at(record, 1.5) == pytest.approx(0.4, abs=1e-12)


def test_structure_parameters_cannot_be_tuned():
    servo = LIBRARY.get(SERVO)("伺服", {})
    for name, value in (("period", 0.01), ("offset", 0.001), ("initial_angle", 0.1)):
        with pytest.raises(ParameterError, match="不能在執行中調整"):
            servo.tune({name: value})
    assert servo.next_jump(0) == 0.02


# --- 回授、單位與錯誤 ---


def test_output_breaks_algebraic_loops():
    """角度直接回授到脈寬：目標 = 0.6 − 0.5 × 角度，穩態是 0.4 rad。"""
    model = Model(LIBRARY)
    servo = model.add(SERVO, "伺服", EASY)
    gain = model.add("labcontrol.math.gain", "回授", {"gain": 0.5e-3})
    base = model.add("labcontrol.sources.constant", "命令", {"value": 1.6e-3})
    total = model.add("labcontrol.math.sum", "脈寬", {"signs": "+-"})
    model.connect((servo, "y"), (gain, "u"))
    model.connect((base, "y"), (total, "u1"))
    model.connect((gain, "y"), (total, "u2"))
    model.connect((total, "y"), (servo, "u"))
    assert run(model, servo, "0.01", 3)[1][-1] == pytest.approx(0.4, abs=1e-6)


def test_units_are_converted():
    servo = LIBRARY.get(SERVO)(
        "伺服",
        {
            "pulse_low": Quantity(500, "us"),
            "angle_low": Quantity(-90, "deg"),
            "max_speed": Quantity(600, "deg/s"),
        },
    )
    assert servo.params["pulse_low"] == pytest.approx(5e-4)
    assert servo.params["angle_low"] == pytest.approx(-math.pi / 2)
    assert servo.params["max_speed"] == pytest.approx(10 * math.pi / 3)
    assert [p.unit for p in (*servo.input_ports, *servo.output_ports)] == ["s", "rad"]


@pytest.mark.parametrize(
    ("params", "text"),
    [
        ({"pulse_low": 2e-3}, "沒有小於「長脈寬」"),
        ({"pulse_low": 3e-3}, "沒有小於「長脈寬」"),
        ({"angle_low": 0.5, "angle_high": 0.5}, "無法換算角度"),
        ({"lower": 0.3, "upper": 0.3}, "沒有小於「角度上限」"),
        ({"period": 0.02, "offset": 0.02}, "沒有小於「更新週期」"),
        ({"max_speed": 0}, "速度上限"),
        ({"dead_band": -1e-6}, "死區"),
        ({"pulse_low": -1e-3}, "短脈寬"),
        ({"period": 0}, "更新週期"),
    ],
)
def test_wrong_parameters_are_explained(params, text):
    with pytest.raises(ParameterError, match=text) as caught:
        LIBRARY.get(SERVO)("伺服", params)
    assert "伺服" in str(caught.value) and caught.value.fix


@pytest.mark.parametrize("angle", [-0.6, 1.6])
def test_initial_angle_must_be_inside_the_limits(angle):
    servo = LIBRARY.get(SERVO)("伺服", {**EASY, "initial_angle": angle})
    with pytest.raises(ParameterError, match="初始角度"):
        servo.initialize(InitContext(((),)))


def test_undefined_pulse_is_reported_with_its_origin():
    model = Model(LIBRARY)
    source = model.add("labcontrol.sources.constant", "負數", {"value": -1.0})
    root = model.add("labcontrol.math.function", "開根號", {"function": "sqrt"})
    servo = model.add(SERVO, "伺服")
    model.connect((source, "y"), (root, "u"))
    model.connect((root, "y"), (servo, "u"))
    with pytest.raises(DivergenceError, match="開根號"):
        run(model, servo, "0.01", "0.1")


# --- 負載力矩 ---

LOADED = {**EASY, "signs": "-", "stall_torque": 0.2}


def loaded_model(params, initial, *steps, torque=0.0, changes=()):
    """在 ``steps_model`` 加上負載力矩：由 ``torque`` 開始，在各時刻加上一個變化量。"""
    model, servo = steps_model(params, initial, *steps)
    total = model.add("labcontrol.math.sum", "負載", {"signs": "+" * (len(changes) + 1)})
    base = model.add("labcontrol.sources.constant", "開始的負載", {"value": torque})
    model.connect((base, "y"), (total, "u1"))
    for i, (time, change) in enumerate(changes, 2):
        source = model.add(
            "labcontrol.sources.step", f"負載{i}", {"step_time": time, "final_value": change}
        )
        model.connect((source, "y"), (total, f"u{i}"))
    model.connect((total, "y"), (servo, "t1"))
    return model, servo


def backward_euler(p, pulse, torque, stop, h=1e-5):
    """獨立的參考解：以隱式 Euler 求解「速度上限 × (sign(目標 − 角度) + 負載比例)」。

    隱式的一步有封閉的解，會自行停在目標，不必判斷停住、被推動或何時切換。
    """
    angle = goal = p["initial_angle"]
    every, first = round(p["period"] / h), round(p["offset"] / h)
    scale = (p["angle_high"] - p["angle_low"]) / (p["pulse_high"] - p["pulse_low"])
    found = [angle]
    for n in range(round(stop / h)):
        if n >= first and (n - first) % every == 0:
            wanted = p["angle_low"] + scale * (pulse(n * h) - p["pulse_low"])
            wanted = min(max(wanted, p["lower"]), p["upper"])
            if angle != goal or abs(wanted - angle) > abs(scale) * p["dead_band"]:
                goal = wanted
        reach = h * p["max_speed"]
        free = angle - reach * torque((n + 1) * h, angle) / p["stall_torque"] - goal
        angle = goal + math.copysign(max(abs(free) - reach, 0), free)
        angle = min(max(angle, p["lower"]), p["upper"])
        found.append(angle)
    return np.array(found)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
@pytest.mark.parametrize("seed", range(8))
def test_random_loads_follow_an_implicit_solution(seed, solver):
    rng = np.random.default_rng(seed)
    p = {
        "pulse_low": 1e-3,
        "pulse_high": 2e-3,
        "angle_low": -1.0,
        "angle_high": rng.uniform(0.5, 1.5),
        "lower": -0.9,
        "upper": rng.uniform(0.6, 1.0),
        "max_speed": rng.uniform(3, 9),
        "dead_band": float(rng.choice([0, 30e-6])),
        "period": 0.02,
        "offset": float(rng.choice([0, 0.003])),
        "initial_angle": 0.1,
        "stall_torque": rng.uniform(0.05, 3),
    }
    if seed % 2:
        p["angle_low"], p["angle_high"] = p["angle_high"], p["angle_low"]
    hertz, load_hertz, phase = rng.uniform(0.3, 2), rng.uniform(0.7, 4), rng.uniform(0, 6)
    size = p["stall_torque"] * rng.uniform(1.2, 2)  # 有時超過堵轉力矩
    model = Model(LIBRARY)
    wave = {"bias": 1.5e-3, "amplitude": 0.6e-3, "frequency": hertz, "phase": phase}
    source = model.add("labcontrol.sources.sine", "脈寬", wave)
    load = model.add(
        "labcontrol.sources.sine", "負載", {"amplitude": size, "frequency": load_hertz}
    )
    servo = model.add(SERVO, "伺服", {**p, "signs": "-"})
    model.connect((source, "y"), (servo, "u"))
    model.connect((load, "y"), (servo, "t1"))
    time, angle = run(model, servo, "0.0005", 1, solver)

    expected = backward_euler(
        p,
        lambda t: 1.5e-3 + 0.6e-3 * math.sin(math.tau * hertz * t + phase),
        lambda t, angle: size * math.sin(math.tau * load_hertz * t),
        1,
    )
    grid = np.arange(len(expected)) * 1e-5
    # 定步長最多晚一步才發現開始被推動或離開上下限；參考解的誤差和它的步長成正比。
    limit = 2e-4 if solver == "rk45" else 2 * 0.0005 * p["max_speed"]
    np.testing.assert_allclose(angle, np.interp(time, grid, expected), rtol=0, atol=limit)
    assert np.ptp(expected) > 0.5


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    ("share", "speed"), [(0, 2), (0.25, 1.5), (0.5, 1), (0.9, 0.2), (-0.5, 3), (-1.5, 5)]
)
def test_speed_follows_the_torque_speed_line(share, speed, solver):
    """堵轉力矩 0.2 N·m、無載 2 rad/s：手算的直線 2 × (1 − 負載 / 0.2)，兩個方向相同。"""
    for direction in (1, -1):
        params = {**LOADED, "initial_angle": 0.5}
        model, servo = loaded_model(
            params,
            1.5e-3,
            (0.05, direction * 0.4e-3),
            changes=[(0.06, direction * share * 0.2), (0.1, -direction * share * 0.2)],
        )
        time, angle = run(model, servo, "0.005", "0.1", solver)
        inside = time >= 0.06
        expected = 0.5 + direction * speed * (time[inside] - 0.06)
        np.testing.assert_allclose(angle[inside], expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_zero_load_equals_the_servo_without_a_load_input(solver):
    steps = [(0.105, 0.6e-3), (0.3, -0.8e-3), (0.55, 20e-6), (0.9, 5e-6)]
    plain = {**EASY, "dead_band": 10e-6}
    first = run(*steps_model(plain, 1e-3, *steps), "0.005", 1, solver)
    second = run(*loaded_model({**plain, "signs": "-"}, 1e-3, *steps), "0.005", 1, solver)
    time = np.linspace(0, 1, 201)
    a, b = (np.interp(time, *record) for record in (first, second))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", SOLVERS)
def test_holds_up_to_the_stall_torque_then_is_pushed_and_returns(solver):
    # 0.1 s 剛好等於堵轉力矩，不動；0.2 s 是 1.5 倍，以 2 × 0.5 = 1 rad/s 被推走；
    # 0.5 s 降為 0.5 倍，以 2 × 0.5 = 1 rad/s 轉回，0.8 s 回到目標後停住。
    model, servo = loaded_model(
        {**LOADED, "initial_angle": 0.5},
        1.5e-3,
        changes=[(0.1, 0.2), (0.2, 0.1), (0.5, -0.2)],
    )
    time, angle = run(model, servo, "0.005", 1, solver)
    expected = np.interp(time, [0.2, 0.5, 0.8], [0.5, 0.2, 0.5])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_load_equal_to_the_stall_torque_stops_it_halfway(solver):
    model, servo = loaded_model(LOADED, 1e-3, (0.1, 0.8e-3), changes=[(0.2, 0.2), (0.4, -0.1)])
    time, angle = run(model, servo, "0.005", 2, solver)
    # 0.2 rad 時堵住；0.4 s 起負載減半，以 1 rad/s 走完其餘的 0.6 rad。
    expected = np.interp(time, [0.1, 0.2, 0.4, 1.0], [0, 0.2, 0.2, 0.8])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", SOLVERS)
def test_helping_load_carries_it_past_the_target(solver):
    # 幫忙的負載是堵轉力矩的 1.5 倍：以 2 × 2.5 = 5 rad/s 到達 0.5 rad，
    # 之後驅動往回，仍以 2 × 0.5 = 1 rad/s 被推著走，到上限 1.5 rad 停住。
    model, servo = loaded_model(LOADED, 1e-3, (0.05, 0.5e-3), torque=-0.1, changes=[(0.06, -0.2)])
    time, angle = run(model, servo, "0.007", "1.4", solver)
    start = math.ceil(0.06 / 0.007) * 0.007 if solver in ("euler", "rk4") else 0.06
    expected = np.interp(time, [start, start + 0.1, start + 1.1], [0, 0.5, 1.5])
    # 定步長在到達的那一步停在目標，下一步才補上之後的部分。
    skip = np.abs(time - start - 0.1) < 0.0071
    np.testing.assert_allclose(angle[~skip], expected[~skip], rtol=0, atol=1e-10)
    np.testing.assert_allclose(angle[skip], expected[skip], rtol=0, atol=0.0071)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_pushed_to_the_limit_and_released(solver):
    # 1 rad/s 推到下限 −0.5 rad（0.7 s），1.0 s 負載反向，以 2 × 1.5 = 3 rad/s 轉回 0.1 rad。
    model, servo = loaded_model(
        {**LOADED, "initial_angle": 0.1}, 1.1e-3, torque=0.0, changes=[(0.1, 0.3), (1.0, -0.4)]
    )
    time, angle = run(model, servo, "0.01", "1.5", solver)
    expected = np.interp(time, [0.1, 0.7, 1.0, 1.2], [0.1, -0.5, -0.5, 0.1])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)
    assert angle.min() == -0.5


@pytest.mark.parametrize(("upper", "first"), [(1.5, 1), (0.5, 0.5)])
def test_events_are_few_and_exact(upper, first):
    """變步長停在開始被推動、碰到上限、離開與回到目標的時刻，不會反覆停下。"""
    params = {**LOADED, "upper": upper, "initial_angle": 0.5, "period": 1.0, "signs": "+"}
    model, servo = loaded_model(params, 1.5e-3, changes=[(0.1, 0.3), (0.6, -0.3)])
    time, angle = run(model, servo, 2, 2, "rk45")
    moved = np.interp(time, [0.1, 0.6, 0.85], [0.5, 1.0, 0.5]) if upper == 1.5 else 0.5
    np.testing.assert_allclose(angle, moved, rtol=0, atol=1e-11)
    assert len(time) < 12 and angle.max() == pytest.approx(first, abs=1e-11)


@pytest.mark.parametrize("direction", [1, -1])
def test_slow_loads_switch_at_the_exact_times(direction):
    """負載是堵轉力矩的 2 sin(πt/2) 倍，主要時間步很長：切換的時刻只能由零交越找到。

    1/3 s 超過堵轉力矩而開始被推動，推到 0.5 rad 外的上下限；5/3 s 降回堵轉力矩以下才離開，
    再轉回目標停住。位置由速度 2 × (2 sin(πt/2) − 1) 積分取得。
    """
    limits = {"lower": -0.5, "upper": 2.0} if direction == 1 else {"lower": -2.0, "upper": 0.5}
    params = {**LOADED, **limits, "period": 10.0}
    model, servo = steps_model(params, 1e-3)
    load = model.add(
        "labcontrol.sources.sine", "負載", {"amplitude": direction * 0.4, "frequency": 0.25}
    )
    model.connect((load, "y"), (servo, "t1"))
    time, angle = run(model, servo, "2.2", "2.2", "rk45", rtol=1e-10, atol=1e-12)

    def moved(begin, t):
        cosines = math.cos(math.pi / 2 * begin) - math.cos(math.pi / 2 * t)
        return 2 * (4 / math.pi * cosines - (t - begin))

    touch = brentq(lambda t: moved(1 / 3, t) - 0.5, 1 / 3, 5 / 3, xtol=1e-14)
    arrive = brentq(lambda t: moved(5 / 3, t) + 0.5, 5 / 3, 3, xtol=1e-14)
    # 剛停下的時刻各只出現一次，沒有多餘的事件。
    np.testing.assert_allclose(time, [0, 1 / 3, touch, 5 / 3, arrive, 2.2], atol=1e-8)
    angle = -direction * angle
    np.testing.assert_allclose(angle, [0, 0, 0.5, 0.5, 0, 0], rtol=0, atol=1e-8)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_a_limit_changed_while_running_also_stops_a_pushed_servo(solver):
    model, servo = loaded_model(LOADED, 1e-3, torque=-0.3)  # 以 1 rad/s 往正方向推

    def tune(simulation):
        if simulation.time == 0.2:
            simulation.tune(servo, {"upper": 0.7})
        if simulation.time == 1.0:
            simulation.tune(servo, {"upper": 0.9})

    time, angle = run(model, servo, "0.01", "1.5", solver, tune)
    expected = np.interp(time, [0, 0.7, 1.0, 1.2], [0, 0.7, 0.7, 0.9])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=0.0101)
    np.testing.assert_allclose(angle[-1], 0.9, atol=1e-12)


@pytest.mark.parametrize(("goal", "stalled"), [(0.5, False), (1.2, True)])
@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_spring_load_gives_an_exponential(goal, stalled, solver):
    """彈簧的力矩 kθ：θ = (T/k)(1 − exp(−ω k t / T))，最遠只能轉到 T/k = 0.8 rad。"""
    model, servo = steps_model({**LOADED, "upper": 2.0}, 1e-3 + goal * 1e-3)
    spring = model.add("labcontrol.math.gain", "彈簧", {"gain": 0.25})
    model.connect((servo, "y"), (spring, "u"))
    model.connect((spring, "y"), (servo, "t1"))  # 角度只由狀態決定，不是代數迴路
    time, angle = run(model, servo, "0.005", 4, solver, rtol=1e-10, atol=1e-12)
    expected = np.minimum(0.8 * (1 - np.exp(-2 * 0.25 * time / 0.2)), goal)
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-8)
    assert (angle[-1] < 0.8 < goal) if stalled else angle[-1] == goal


def test_lifting_an_arm_follows_scipy():
    """水平伸出的臂：重力矩 m g l cos θ。和 SciPy 的獨立積分比對，包含往下轉時較快。"""
    weight = 0.1
    model, servo = steps_model({**LOADED, "upper": 2.0}, 2.2e-3, (1.5, -1.2e-3))
    angle_of = model.add("labcontrol.math.function", "餘弦", {"function": "cos"})
    load = model.add("labcontrol.math.gain", "重力矩", {"gain": weight})
    model.connect((servo, "y"), (angle_of, "u"))
    model.connect((angle_of, "y"), (load, "u"))
    model.connect((load, "y"), (servo, "t1"))
    time, angle = run(model, servo, "0.01", "2.5", "rk45", rtol=1e-10, atol=1e-12)

    def travel(direction, begin, first, goal):
        def reached(t, y):
            return y[0] - goal

        reached.terminal = True
        return solve_ivp(
            lambda t, y: [2 * (direction - weight * math.cos(y[0]) / 0.2)],
            (begin, 10),
            [first],
            events=reached,
            dense_output=True,
            rtol=1e-12,
            atol=1e-13,
        )

    up, down = travel(1, 0, 0, 1.2), travel(-1, 1.5, 1.2, 0.0)
    assert up.t[-1] < 1.5 and down.t[-1] - 1.5 < 0.6 < up.t[-1]
    expected = [
        up.sol(min(t, up.t[-1]))[0] if t < 1.5 else down.sol(min(t, down.t[-1]))[0] for t in time
    ]
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_without_pulses_the_pushed_angle_becomes_the_new_position(solver):
    # 沒有脈波時仍承受堵轉力矩以內的負載；被推開後不會轉回。
    model, servo = loaded_model(
        {**LOADED, "initial_angle": 0.5}, 0.0, changes=[(0.1, 0.1), (0.2, 0.2), (0.4, -0.3)]
    )
    time, angle = run(model, servo, "0.01", "0.6", solver)
    expected = np.interp(time, [0.2, 0.4], [0.5, 0.3])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_signs_add_up_and_can_be_tuned(solver):
    model = Model(LIBRARY)
    servo = model.add(SERVO, "伺服", {**LOADED, "signs": "+-", "initial_angle": 0.5})
    for port, value in (("u", 1.5e-3), ("t1", 0.25), ("t2", 0.05)):
        model.connect(
            (model.add("labcontrol.sources.constant", port, {"value": value}), "y"), (servo, port)
        )

    def tune(simulation):
        if simulation.time == 0.1:
            simulation.tune(servo, {"stall_torque": 0.1})  # 0.2 N·m 是 2 倍：往正方向 2 rad/s
        if simulation.time == 0.2:
            simulation.tune(servo, {"max_speed": 1.0})
        if simulation.time == 0.3:
            simulation.tune(servo, {"signs": "-+"})  # 改為往負方向，先以 3 rad/s 通過目標

    time, angle = run(model, servo, "0.01", "0.6", solver, tune)
    expected = np.interp(time, [0.1, 0.2, 0.3, 0.4, 0.6], [0.5, 0.7, 0.8, 0.5, 0.3])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_narrowing_the_limits_does_not_make_the_angle_jump(solver):
    # 停在 0.8 rad 時把上限改成 0.6：下一次更新（0.52 s）才往回；負載是一半，往下轉是 3 rad/s。
    model, servo = loaded_model(LOADED, 1.8e-3, torque=0.1)
    seen = []

    def tune(simulation):
        if simulation.time == 1.01:
            before = simulation.signals
            simulation.tune(servo, {"upper": 0.6})
            assert simulation.signals == before
            seen.append(True)

    time, angle = run(model, servo, "0.01", "1.5", solver, tune)
    expected = np.interp(time, [0, 0.8, 1.02, 1.02 + 0.2 / 3], [0, 0.8, 0.8, 0.6])
    np.testing.assert_allclose(angle, expected, rtol=0, atol=1e-11)
    assert seen


def test_load_ports_units_and_marks():
    servo = LIBRARY.get(SERVO)("伺服", {"signs": "-+", "stall_torque": Quantity(1.8, "kgf*cm")})
    assert servo.params["stall_torque"] == pytest.approx(1.8 * 9.80665 / 100)
    assert [(p.name, p.unit) for p in servo.input_ports] == [
        ("u", "s"),
        ("t1", "N*m"),
        ("t2", "N*m"),
    ]
    assert [servo.port_mark(p) for p in ("u", "t1", "t2", "y")] == ["", "T−", "T+", ""]
    assert LIBRARY.get(SERVO)("伺服", {}).port_mark("u") == ""
    for params, text in (({"signs": "x"}, "正負號"), ({"stall_torque": 0}, "堵轉力矩")):
        with pytest.raises(ParameterError, match=text) as caught:
            LIBRARY.get(SERVO)("伺服", params)
        assert caught.value.fix
    with pytest.raises(ParameterError, match="會改變埠"):
        servo.tune({"signs": "-"})


@pytest.mark.parametrize("solver", ["rk45", "dop853", "radau"])
@pytest.mark.parametrize(
    ("stall", "step"), [(0.25, "0.125"), (0.3, "0.1"), (0.2, "0.1"), (0.25, "0.1")]
)
def test_load_that_passes_exactly_through_the_stall_torque(stall, step, solver):
    """負載以 1 N·m/s 增加，剛好在某一步或零交越的時刻等於堵轉力矩，之後立刻開始被推動。

    推動的速度是 ``2 (負載 / 堵轉力矩 − 1)`` rad/s，因此角度是 ``(t − t₀)² / t₀``。
    """
    params = {"signs": "+", "stall_torque": stall, "max_speed": 2.0, "period": 10}
    net = Net()
    load = net.add("sources.ramp", "負載", {"slope": 1.0})
    servo = net.add("actuators.position_servo", "伺服", params, u=1.5e-3, t1=(load, "y"))
    t, angle = net.run((servo, "y"), stop=0.5, step=step, solver=solver, **tight(solver))
    assert angle == pytest.approx(np.maximum(t - stall, 0) ** 2 / stall, abs=1e-12)


@pytest.mark.parametrize("pulse", [1e-3, 1.8e-3])
@pytest.mark.parametrize("solver", ["rk4", "rk45"])
def test_undefined_load_is_reported_with_its_origin(pulse, solver):
    """停住與轉動時都不可以把 NaN 當成沒有負載。"""
    model, servo = steps_model(LOADED, pulse)
    source = model.add("labcontrol.sources.constant", "負數", {"value": -1.0})
    root = model.add("labcontrol.math.function", "開根號", {"function": "sqrt"})
    model.connect((source, "y"), (root, "u"))
    model.connect((root, "y"), (servo, "t1"))
    with pytest.raises(DivergenceError, match="開根號"):
        run(model, servo, "0.01", "0.1", solver)
