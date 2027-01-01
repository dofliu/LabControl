"""平面 IMU。

預期的加速度由安裝點的位置對時間的數值微分得到，或由能量守恆、等加速度與等速圓周運動手算，
不使用被測的算式。"""

import cmath
import math

import numpy as np
import pytest
from test_mechanical import LIBRARY, Net

from labcontrol.blocks.imu import PlanarImu
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Severity
from labcontrol.core.modelfile import dump_model, parse_model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import CompileError
from labcontrol.engine.linearization import linearize, operating_point

IMU = "sensors.imu"
Q = Quantity
G = 9.80665
EMPTY = np.empty(0)


def read(angle=0.0, w=0.0, alpha=0.0, ax=0.0, ay=0.0, **params):
    values = tuple(np.float64(v) for v in (angle, w, alpha, ax, ay))
    return PlanarImu("甲", params).outputs(0.0, values, EMPTY, EMPTY)


def problems(net):
    return [str(p.error) for p in net.model.check().problems if p.severity is Severity.ERROR]


# --- 靜止、自由落下與旋轉 ---


@pytest.mark.parametrize(
    ("degrees", "x", "y"),
    [(0, 0, 1), (30, 0.5, math.sqrt(3) / 2), (90, 1, 0), (180, 0, -1), (-90, -1, 0)],
)
def test_at_rest_it_reads_one_g_upwards(degrees, x, y):
    """逆時針轉 90° 時，IMU 的 x 軸朝上，因此 x 軸讀到 +1 g。和安裝位置無關。"""
    for place in ({}, {"x": 0.4, "y": -0.7}):
        assert read(math.radians(degrees), **place) == pytest.approx((G * x, G * y, 0), abs=1e-12)


def test_free_fall_reads_zero():
    for degrees in range(0, 360, 25):
        assert read(math.radians(degrees), ay=-G) == pytest.approx((0, 0, 0), abs=1e-14)


def test_pushing_to_the_right_and_lifting():
    assert read(ax=2.0) == pytest.approx((2, G, 0))
    assert read(ay=3.0) == pytest.approx((0, G + 3, 0))
    # 轉 90° 後，水平向右是 IMU 的 −y
    assert read(math.pi / 2, ax=2.0) == pytest.approx((G, -2, 0))


def test_turntable_reads_the_centripetal_acceleration():
    """水平的轉盤，300 rpm、半徑 5 cm：向心加速度 v²/r，朝向圓心，即 −x。"""
    w = Q(300, "rpm")
    speed = 300 / 60 * math.tau * 0.05
    net = Net()
    angle = net.add("sources.ramp", "角度", {"slope": w})
    sensor = net.add(
        IMU,
        "IMU",
        {"x": Q(5, "cm"), "gravity": 0},
        angle=(angle, "y"),
        w=w,
        angular_acceleration=0,
    )
    _, fx, fy, gyro = net.run(*((sensor, name) for name in ("fx", "fy", "gyro")), stop=0.5)
    assert fx == pytest.approx(np.full(len(fx), -(speed**2) / 0.05), rel=1e-12)
    assert np.abs(fy).max() < 1e-12
    assert gyro == pytest.approx(np.full(len(gyro), 10 * math.pi), rel=1e-14)


def test_starting_to_turn_reads_the_tangential_acceleration():
    """還沒有轉動時只有切線加速度：在右方 0.2 m，逆時針加速時向上；在上方則向左。"""
    assert read(alpha=5, x=0.2, gravity=0) == pytest.approx((0, 1, 0))
    assert read(alpha=5, y=0.2, gravity=0) == pytest.approx((-1, 0, 0))


@pytest.mark.parametrize("direction", ["ccw", "cw"])
@pytest.mark.parametrize("seed", range(10))
def test_any_motion_agrees_with_differentiating_the_position(seed, direction):
    """參考點與角度都隨時間任意改變；位置以複數表示，以六階的中央差分微分兩次。"""
    rng = np.random.default_rng(seed)
    size, rate, phase = (
        rng.uniform(0.2, 1.5, 3),
        rng.uniform(0.5, 3, 3),
        rng.uniform(0, 6, 3),
    )
    x, y, mounting, gravity = (
        *rng.uniform(-0.5, 0.5, 2),
        rng.uniform(-3, 3),
        rng.uniform(1, 12),
    )
    sign = 1 if direction == "ccw" else -1

    def curve(k, t, order=0):
        return size[k] * rate[k] ** order * math.sin(rate[k] * t + phase[k] + order * math.pi / 2)

    def position(t):
        return complex(curve(0, t), curve(1, t)) + complex(x, y) * cmath.exp(
            1j * sign * curve(2, t)
        )

    t, h = 1.3, 0.01
    weights = (2 / 180, -27 / 180, 270 / 180, -490 / 180, 270 / 180, -27 / 180, 2 / 180)
    a = sum(c * position(t + k * h) for k, c in zip(range(-3, 4), weights, strict=True)) / h**2
    axis = cmath.exp(1j * (sign * curve(2, t) + mounting))  # IMU 的 x 軸的方向
    exact = (a + 1j * gravity) * axis.conjugate()
    got = read(
        curve(2, t),
        curve(2, t, 1),
        curve(2, t, 2),
        curve(0, t, 2),
        curve(1, t, 2),
        x=x,
        y=y,
        mounting=mounting,
        gravity=gravity,
        direction=direction,
    )
    assert got[:2] == pytest.approx((exact.real, exact.imag), abs=1e-7)
    assert got[2] == sign * curve(2, t, 1)


# --- 和機械元件相接 ---


def on_pendulum(pendulum, **params):
    net = Net()
    swing = net.add("mechanical.pendulum", "擺", {"acceleration": True, **pendulum})
    wires = {"angle": "angle", "w": "w", "angular_acceleration": "acceleration"}
    sensor = net.add(IMU, "IMU", params, **{port: (swing, out) for port, out in wires.items()})
    return net, swing, sensor


@pytest.mark.parametrize("solver", ["rk4", "rk45", "radau"])
def test_on_the_bob_of_a_free_pendulum(solver):
    """由 90° 放開的點質量：只有桿子的張力，沿桿方向 3 g cos θ，切線方向一直是 0。"""
    start = {"length": 0.3, "initial_angle": Q(90, "deg")}
    net, swing, sensor = on_pendulum(start, y=-0.3)
    options = {"rtol": 1e-10, "atol": 1e-12} if solver != "rk4" else {}
    wanted = (swing, "angle"), (sensor, "fx"), (sensor, "fy")
    _, angle, fx, fy = net.run(*wanted, stop=2, step="0.001", solver=solver, **options)
    assert np.abs(fx).max() < 1e-12  # 因此擺動時不能由加速度計求得角度
    assert fy == pytest.approx(3 * G * np.cos(angle), abs=1e-6)
    assert fy.max() == pytest.approx(3 * G, rel=1e-4)


def test_upright_pendulum_turns_clockwise():
    """同一個擺由直立起算（順時針為正）與由垂下起算（逆時針為正），同一個 IMU 的讀值相同。"""
    tilt = 0.7
    up, _, first = on_pendulum({"zero": "up", "initial_angle": tilt}, y=0.3, x=0.1, direction="cw")
    # 垂下的物體轉了半圈：安裝位置與 IMU 的方向都反過來
    down = {"initial_angle": math.pi - tilt}
    other, _, second = on_pendulum(down, y=-0.3, x=-0.1, mounting=math.pi)
    names = ("fx", "fy", "gyro")
    a = up.run(*((first, n) for n in names), stop=1, step="0.001")
    b = other.run(*((second, n) for n in names), stop=1, step="0.001")
    assert a == pytest.approx(b, abs=1e-9)
    assert a[3][0] == 0 and a[3][100] < -1  # 往右倒下：陀螺儀是負值


def test_cart_pendulum_momentum():
    """擺錘上的 IMU 乘以擺的質量，等於擺錘受到的力；水平的反作用力使滑車加速。"""
    M, m, length = 0.5, 0.2, 0.3
    net = Net()
    cart = net.add(
        "mechanical.cart_pendulum",
        "滑車",
        {
            "mass": M,
            "bob": m,
            "length": length,
            "initial_angle": 1.0,
            "acceleration": True,
        },
        f1=1.5,
    )
    sensor = net.add(
        IMU,
        "IMU",
        {"y": -length},
        angle=(cart, "angle"),
        w=(cart, "w"),
        angular_acceleration=(cart, "angular_acceleration"),
        ax=(cart, "acceleration"),
    )
    _, angle, a, fx, fy = net.run(
        (cart, "angle"), (cart, "acceleration"), (sensor, "fx"), (sensor, "fy"), stop=2
    )
    across = fx * np.cos(angle) - fy * np.sin(angle)  # 換回水平方向
    assert M * a + m * across == pytest.approx(np.full(len(a), 1.5), abs=1e-12)


def test_tilt_from_the_two_sensors():
    """atan2(fx, fy) 是靜止時逆時針的傾角；陀螺儀積分得到同一個方向的角度。"""
    for direction, sign in (("ccw", 1), ("cw", -1)):
        for tilt in (-2.5, -0.4, 0.0, 0.6, 3.0):
            fx, fy, gyro = read(tilt, 0.3, direction=direction)
            assert math.atan2(fx, fy) == pytest.approx(sign * tilt)
            assert gyro == sign * 0.3


def test_sensor_errors_are_added_by_the_characteristics_block():
    """±2 g、16 位元（每 g 16384 格）：靜止時讀 1 g 加上 30 mg 的偏移，向上 2 g 時飽和。"""
    for lift, exact, full in (
        (0, 1 + round(0.03 * 16384) / 16384, 0),
        (G, 32767 / 16384, 1),
    ):
        net = Net()
        sensor = net.add(IMU, "IMU", angle=0, w=0, ay=lift)
        params = {
            "bias": Q(30, "mg_0"),
            "resolution": Q(1 / 16384, "g_0"),
            "limit": "both",
            "lower": Q(-2, "g_0"),
            "upper": Q(32767 / 16384, "g_0"),
            "period": 0.01,
        }
        chip = net.add("sensors.characteristics", "加速度計", params, u=(sensor, "fy"))
        assert not [
            p
            for p in net.model.check().problems
            if p.severity is Severity.WARNING and "單位" in str(p.error)
        ]
        _, y, outside = net.run((chip, "y"), (chip, "outside"), stop=0.1)
        assert y / G == pytest.approx(np.full(len(y), exact), abs=1e-12)
        assert set(outside) == {full}


# --- 在模型中 ---


def test_gyro_feedback_is_not_an_algebraic_loop_but_acceleration_is():
    def closed(port):
        net, swing, sensor = on_pendulum({"signs": "-", "initial_angle": 1.0}, y=-0.3)
        gain = net.add("math.gain", "增益", {"gain": 0.05}, u=(sensor, port))
        net.join(swing, t1=(gain, "y"))
        return net, swing

    net, swing = closed("gyro")
    _, w = net.run((swing, "w"), stop=20)
    viscous = Net()
    same = viscous.add("mechanical.pendulum", "擺", {"initial_angle": 1.0, "viscous": 0.05})
    _, exact = viscous.run((same, "w"), stop=20)
    assert w == pytest.approx(exact, abs=1e-12)  # 和角速度成正比的阻力矩
    net, swing = closed("fx")
    with pytest.raises(CompileError, match="代數迴路"):
        net.run((swing, "w"), stop=1)


def test_missing_angular_acceleration_is_an_error_only_away_from_the_axis():
    for place, count in (({}, 0), ({"x": 0.1}, 1), ({"y": -0.1}, 1)):
        net = Net()
        net.add(IMU, "IMU", place, angle=0, w=0)
        found = problems(net)
        assert len(found) == count and all("angular_acceleration" in text for text in found)
    net = Net()
    net.add(IMU, "IMU")
    assert len(problems(net)) == 2  # 角度與角速度


def test_saved_model_gives_identical_results():
    net, _, sensor = on_pendulum({"initial_angle": 2.0}, x=0.02, y=-0.25, mounting=Q(3, "deg"))
    wanted = [(sensor, name) for name in ("fx", "fy", "gyro")]
    first = net.run(*wanted, stop=2)
    net.model = parse_model(dump_model(net.model), LIBRARY).model
    assert np.array_equal(first, net.run(*wanted, stop=2))


def test_linearization_around_the_hanging_position():
    """垂下的點質量受到力矩 T：角度的穩態是 T/(m g l)，加速度計的 x 軸讀到 T/(m l)。

    角加速度為 0 時在任何位置都相同；高頻時轉軸處讀到 0，擺錘處讀到切線加速度 T/(m l)。
    """
    m, length = 0.2, 0.3
    for place, fast in ((0.0, 0.0), (-length, 1 / (m * length))):
        net, swing, sensor = on_pendulum({"mass": m, "length": length, "signs": "+"}, y=place)
        torque = net.add("sources.constant", "力矩", {"value": 0})
        gain = net.add("math.gain", "增益", u=(torque, "y"))
        net.join(swing, t1=(gain, "y"))
        point = operating_point(net.model, 0.1)
        system = linearize(net.model, (gain, "y"), [(sensor, "fx")], point).system
        a, b, c, d = system.a, system.b, system.c, system.d
        still = (d - c @ np.linalg.solve(a, b))[0, 0]
        assert still == pytest.approx(1 / (m * length), rel=1e-6)
        assert d[0, 0] == pytest.approx(fast, abs=1e-6)


def test_tuning_during_a_run():
    net = Net()
    sensor = net.add(IMU, "IMU", angle=0, w=0)
    change = {"mounting": Q(90, "deg"), "gravity": 1.62}
    _, fx, fy = net.run(
        (sensor, "fx"), (sensor, "fy"), stop=0.1, then=lambda s: s.tune(sensor, change)
    )
    assert (fx[0], fy[0]) == (0, G)
    assert (fx[-1], fy[-1]) == pytest.approx((1.62, 0), abs=1e-12)
    block = PlanarImu("甲")
    for name in ("x", "y"):
        with pytest.raises(LabControlError, match="不能在執行中調整"):
            block.tune({name: 0.1})


def test_units_are_checked():
    net = Net()
    net.add(IMU, "IMU", angle=Q(3, "deg"), w=Q(3, "m/s"), ax=Q(1, "g_0"))
    found = [p for p in net.model.check().problems if "單位" in str(p.error)]
    assert len(found) == 1 and "rad/s" in str(found[0].error)


@pytest.mark.parametrize(
    ("params", "word"),
    [
        ({"gravity": -1}, "重力加速度"),
        ({"direction": "left"}, "輸入角度的方向"),
        ({"x": math.inf}, "安裝位置 x"),
        ({"y": Q(1, "s")}, "安裝位置 y"),
        ({"mounting": math.nan}, "安裝角度"),
    ],
)
def test_wrong_parameters_are_explained(params, word):
    with pytest.raises(LabControlError) as error:
        PlanarImu("甲", params)
    assert word in str(error.value)


def test_only_the_gyro_is_calculated_before_the_acceleration_is_known():
    some = np.float64(0.5)
    got = PlanarImu("甲").outputs(0.0, (some, some, None, some, some), EMPTY, EMPTY)
    assert got == (None, None, 0.5)


def test_complementary_filter_from_basic_blocks():
    """靜止在 20°、陀螺儀偏移 b：估計的傾角多 b / k，不會隨時間增加。"""
    tilt, bias, k = math.radians(20), 0.01, 0.5
    net = Net()
    sensor = net.add(IMU, "IMU", angle=tilt, w=0)
    gyro = net.add("math.sum", "陀螺儀", {"signs": "++"}, u1=(sensor, "gyro"), u2=bias)
    still = net.add(
        "math.function", "傾角", {"function": "atan2"}, u1=(sensor, "fx"), u2=(sensor, "fy")
    )
    angle = net.add("continuous.integrator", "估計")
    error = net.add("math.sum", "差", {"signs": "+-"}, u1=(still, "y"), u2=(angle, "y"))
    gain = net.add("math.gain", "k", {"gain": k}, u=(error, "y"))
    rate = net.add("math.sum", "合計", {"signs": "++"}, u1=(gyro, "y"), u2=(gain, "y"))
    net.join(angle, u=(rate, "y"))
    t, seen = net.run((angle, "y"), stop=20)
    assert seen == pytest.approx((tilt + bias / k) * (1 - np.exp(-k * t)), abs=1e-8)
