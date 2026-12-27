"""位置伺服模組。預期值由 SciPy 逐段積分、有理數或手算的時刻取得，不使用被測的算式。"""

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import solve_ivp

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
